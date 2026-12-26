"""Robustness check for the patch-model baseline: the knitting definition uses LCN-normalised luminance windows,
which throw colour away, and colour is much of what tells emoji apart. This refits the patch model on RGB windows,
on the same training, validation and test boards (rebuilt from the seeds; no classifier is needed), and combines it
with the per-cell max logit and leftover scores saved by the kaggle4 runs.

    .venv/bin/python emoji_osr/patch_rgb_check.py emoji_runs/kaggle4/runs/main emoji_osr/configs/main_slim.json
"""
import json
import os
import sys
import tempfile

import numpy as np

run_dir, cfg_path = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'board_osr.py')).read()
src = src[:src.index('# 7. ALL SEEDS')]                              # definitions only; nothing is trained
sys.argv = ['board_osr.py', '--config', cfg_path, '--out', tempfile.mkdtemp()]
ns = {'__file__': os.path.join(HERE, 'board_osr.py'), '__name__': 'board_osr_defs'}
exec(compile(src, 'board_osr.py', 'exec'), ns)
torch, F, CFG = ns['torch'], ns['F'], ns['CFG']
from sklearn.metrics import roc_auc_score  # noqa: E402

KS = CFG['PATCH_K']


def rgb_feats(x):
    """(B,3,H,W) -> (B,G,G,768): each cell's 16x16 RGB window (cell averaged 2x2)"""
    G, C = ns['G'], ns['C']
    u = F.unfold(F.avg_pool2d(x, 2), C // 2, stride=C // 2)          # (B, 3*16*16, G*G)
    return u.transpose(1, 2).reshape(len(x), G, G, -1)


@torch.no_grad()
def fit(X):
    f = torch.cat([rgb_feats(X[i:i + 64]).reshape(-1, rgb_feats(X[:1]).shape[-1]) for i in range(0, len(X), 64)])
    mu = f.mean(0)
    _, _, Vh = torch.linalg.svd(f - mu, full_matrices=False)
    return mu, Vh[:max(KS)].T.contiguous()


@torch.no_grad()
def score(pm, x):
    mu, V = pm
    out = {k: [] for k in KS}
    for i in range(0, len(x), 64):
        f = rgb_feats(x[i:i + 64]) - mu
        c, tot = f @ V, (f ** 2).sum(-1)
        for k in KS:
            out[k].append((tot - (c[..., :k] ** 2).sum(-1)) / f.shape[-1])
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def win(s, unk, obj):
    w = [roc_auc_score(unk[i][obj[i]], s[i][obj[i]]) for i in range(len(s)) if 0 < unk[i][obj[i]].sum() < obj[i].sum()]
    return float(np.mean(w))


res = {}
for seed in CFG['SEEDS']:
    known, near, far = ns['make_split'](seed)
    rng = np.random.default_rng(seed)
    ptr, _ = ns['make_programs'](rng, CFG['N_TRAIN'], known, None, 0)
    xp = ns['to_t'](ns['render_many'](ptr[:CFG['PATCH_BOARDS']], 'noto', rng))
    with torch.no_grad():
        xa = torch.cat([ns['T_natural'](ns['sample_nat'](len(xp[i:i + 64]), CFG['TRAIN_AUG'], np.random.default_rng(seed + 9 + i)),
                                        xp[i:i + 64], 3, rb=ns['shift_r'](CFG['TRAIN_AUG'])).clamp(0, 1) for i in range(0, len(xp), 64)])
    pms = {'rgb': fit(xp), 'rgbA': fit(xa)}
    pva, _ = ns['make_programs'](np.random.default_rng(seed + 50), CFG['N_VAL'], known, None, 0)
    xva = ns['apply_condition']('clean', pva, seed + 51)
    ck = torch.load(os.path.join(run_dir, f'ckpt_seed{seed}.pt'), map_location='cpu', weights_only=False)
    ZS = dict(ck['ZS'])
    ov = pva >= 0
    for t, pm in pms.items():
        for k, sv in score(pm, xva).items():
            ZS[f'{t}{k}'] = (float(sv[ov].mean()), float(sv[ov].std() + 1e-8))
    z = lambda k, sv: (sv - ZS[k][0]) / ZS[k][1]
    for kind, unk in (('near', near), ('far', far)):
        pte, unk_m = ns['make_programs'](np.random.default_rng(seed + (100 if kind == 'near' else 200)), CFG['N_TEST'],
                                         known, unk, CFG['POS_FRAC'])
        for cond in CFG['CONDITIONS']:
            d = dict(np.load(os.path.join(run_dir, 'scores', f'seed{seed}_{kind}_{cond}.npz')))
            assert (d['prog'] == pte).all(), 'rebuilt test boards differ from the saved ones'
            x = ns['apply_condition'](cond, pte, seed * 1000 + 7)
            u, o = d['unk'], d['obj']
            r = {}
            for t, pm in pms.items():
                sc = score(pm, x)
                for k in KS:
                    r[f'{t}{k}'] = win(sc[k], u, o)
                s8 = z(f'{t}8', sc[8])
                r[f'maxlogit+{t}8'] = win(z('maxlogit', d['maxlogit']) + s8, u, o)
                for dist in ('L1', 'ORIENT'):
                    r[f'maxlogit+{t}8+{dist}'] = win(z('maxlogit', d['maxlogit']) + s8 + z(dist, d[dist]), u, o)
            r['maxlogit'] = win(d['maxlogit'], u, o)
            # check against the saved run: the LCN patch model recomputed here must match the saved one
            lcn8 = ns['patch_scores'](ns['fit_patch_model'](xp), x, 'p')['p8']
            r['_lcn_patch8_max_abs_diff_vs_saved'] = float(np.abs(lcn8 - d['patch8']).max())
            res.setdefault(f'{kind}/{cond}', {})[seed] = r
            print(seed, kind, cond, ' '.join(f'{k} {r[k]:.3f}' for k in ('maxlogit', 'rgb8', 'rgbA8', 'maxlogit+rgb8',
                                                                         'maxlogit+rgb8+ORIENT', 'maxlogit+rgbA8+ORIENT')),
                  f'| lcn check {r["_lcn_patch8_max_abs_diff_vs_saved"]:.2e}', flush=True)
json.dump(res, open(os.path.join(run_dir, 'patch_rgb_check.json'), 'w'), indent=0)
