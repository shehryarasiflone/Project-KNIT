"""End-to-end test on real photos: predictor (never saw Cross) -> patch renderer -> fit T -> leftover -> search.
Compares our scores against max-logit / MSP / energy from the same predictor."""
import json, time, numpy as np, jax, jax.numpy as jnp
from scipy.ndimage import binary_dilation
from sklearn.metrics import roc_auc_score, average_precision_score
from common import *
from patchdb import *
from tfit import *
rng = np.random.default_rng(3); t0 = time.time()
HELD = [12, 13, 14, 15]
KNOWN = [k for k in range(17) if k not in HELD]

Z = np.load('pred_nocross_real_logits.npz')
names, LOGITS = list(Z['names']), Z['logits']
labs = np.stack([label(n) for n in names])
inner = np.zeros((20, 20), bool); inner[1:19, 1:19] = True
pos = [i for i in range(len(names)) if np.isin(labs[i][inner], HELD).any()]
neg = [i for i in range(len(names)) if not np.isin(labs[i], HELD).any()]
rng.shuffle(neg)
sel = pos + neg[:len(pos)]
print('positives', len(pos), 'negatives', len(sel) - len(pos), flush=True)

db = DB([s for s in split('train_synt')][:5000], s=0.0)
idx = Index(db, ~np.isin(db.ctx, HELD).any(1))
print('db ready', f'{time.time()-t0:.0f}s', flush=True)


def ctx_full(a):
    p = np.pad(a, 1, mode='edge')
    return np.stack([p[dy:dy + 20, dx:dx + 20] for dy in range(3) for dx in range(3)], -1)


def composite(a):
    r, _ = idx.lookup(ctx_full(a).reshape(-1, 9), rng)
    blocks = db.win[r][:, 4:12, 4:12].reshape(20, 20, 8, 8).astype(np.float32) / 255.
    return blocks.transpose(0, 2, 1, 3).reshape(160, 160)


# ---- distances (JAX) ----
def lcn(x):
    m = gauss_blur(x, 4.0); v = gauss_blur((x - m) ** 2, 4.0)
    return (x - m) / jnp.sqrt(v + 1e-4)


def tensor(x):
    g = gauss_blur(x, 1.5)
    gy, gx = jnp.gradient(g)
    jxx, jxy, jyy = gauss_blur(gx * gx, 2.0), gauss_blur(gx * gy, 2.0), gauss_blur(gy * gy, 2.0)
    tr = jxx + jyy + 1e-5
    return jnp.stack([(jxx - jyy) / tr, 2 * jxy / tr])


def pooled(d):
    pad = jnp.pad(d, 4, mode='edge')
    return jax.lax.reduce_window(pad, 0., jax.lax.add, (16, 16), (8, 8), 'VALID') / 256.


def dists(p, ren, photo):
    out = apply(p, ren, 4)
    d_l1 = cell_leftover(out, photo, 1.0)
    d_lcn = pooled(jnp.abs(gauss_blur(lcn(out), 1.0) - gauss_blur(lcn(photo), 1.0)))
    d_ten = pooled(jnp.abs(tensor(out) - tensor(photo)).sum(0))
    return jnp.stack([d_l1, d_lcn, d_ten])


dists_b = jax.jit(jax.vmap(dists, in_axes=(None, 0, None)))    # many renders, one photo
fit = make_fitter(4, steps=100)
DN = ['blurred L1', 'local-contrast L1', 'orientation']

S = {k: np.zeros((len(sel), 20, 20)) for k in
     ['maxlogit', 'msp', 'energy'] + [f'{d}|{s}' for d in DN for s in ('top1', 'top3', 'all')]}
for bi in range(0, len(sel), 16):
    batch = sel[bi:bi + 16]
    lo = LOGITS[batch][..., KNOWN]
    grids = np.array(KNOWN)[lo.argmax(-1)]
    renders = np.stack([composite(g) for g in grids])
    photos = np.stack([real(names[i]) for i in batch])
    P, _ = fit(jnp.array(renders), jnp.array(photos))
    for j, i in enumerate(batch):
        l = lo[j]; pr = np.exp(l - l.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
        S['maxlogit'][bi + j] = -l.max(-1); S['msp'][bi + j] = -pr.max(-1)
        S['energy'][bi + j] = -np.log(np.exp(l - l.max(-1, keepdims=True)).sum(-1)) - l.max(-1)
        p = jax.tree_util.tree_map(lambda x: x[j], P)
        base = np.array(dists_b(p, jnp.array(renders[j:j + 1]), jnp.array(photos[j])))[0]   # (3,20,20)
        top3 = np.array(KNOWN)[np.argsort(-l, -1)[..., :3]]
        cand = []
        for k in KNOWN:                           # set every flagged cell to k at once
            g2 = grids[j].copy(); flag = base[0] >= np.quantile(base[0], 0.75)
            g2[flag] = k; cand.append(composite(g2))
        D = np.array(dists_b(p, jnp.array(np.stack(cand)), jnp.array(photos[j])))   # (13,3,20,20)
        flag = base[0] >= np.quantile(base[0], 0.75)
        for di, dn in enumerate(DN):
            S[f'{dn}|top1'][bi + j] = base[di]
            allk = np.minimum(base[di], np.where(flag, D[:, di].min(0), np.inf))
            S[f'{dn}|all'][bi + j] = allk
            m3 = np.stack([(np.array(KNOWN)[ki] == top3).any(-1) for ki in range(len(KNOWN))])  # (13,20,20)
            d3 = np.where(m3, D[:, di], np.inf).min(0)
            S[f'{dn}|top3'][bi + j] = np.minimum(base[di], np.where(flag, d3, np.inf))
    print(bi + len(batch), '/', len(sel), f'{time.time()-t0:.0f}s', flush=True)

# ---- metrics ----
A = labs[sel]
unk = np.isin(A, HELD) & inner
near = np.stack([binary_dilation(u, np.ones((3, 3))) for u in unk]) & ~unk & inner
far = ~np.isin(A, HELD) & ~near & inner
is_pos = np.array([i in set(pos) for i in sel])


def rz(x):  # label-free robust standardisation over the whole pool
    v = x[:, 1:19, 1:19]; return (x - np.median(v)) / (np.median(np.abs(v - np.median(v))) + 1e-8)


S['maxlogit + blurred L1|all'] = rz(S['maxlogit']) + rz(S['blurred L1|all'])
S['maxlogit + orientation|all'] = rz(S['maxlogit']) + rz(S['orientation|all'])
res = {}
for k, v in S.items():
    pu, pf, pn = v[unk], v[far], v[near]
    y = np.r_[np.ones(len(pu)), np.zeros(len(pf))]
    img = v[:, 1:19, 1:19].reshape(len(v), -1)
    img_score = np.sort(img, 1)[:, -3:].mean(1)
    res[k] = dict(auroc_far=roc_auc_score(y, np.r_[pu, pf]),
                  auprc_far=average_precision_score(y, np.r_[pu, pf]),
                  auroc_farnear=roc_auc_score(np.r_[np.ones(len(pu)), np.zeros(len(pf) + len(pn))], np.r_[pu, pf, pn]),
                  auroc_image=roc_auc_score(is_pos, img_score))
print(f"\n{'score':34s} {'AUROC cell':>10s} {'AUPRC cell':>10s} {'AUROC +near':>11s} {'AUROC image':>11s}")
for k, r in res.items():
    print(f"{k:34s} {r['auroc_far']:10.3f} {r['auprc_far']:10.3f} {r['auroc_farnear']:11.3f} {r['auroc_image']:11.3f}")
print('unknown cells', unk.sum(), 'far known', far.sum(), 'near', near.sum(), 'base rate', unk.sum() / (unk.sum() + far.sum()))
json.dump(res, open('pipeline.json', 'w'), indent=1)
print('done', f'{time.time()-t0:.0f}s')
