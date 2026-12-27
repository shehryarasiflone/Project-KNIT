"""Scene twins: a separate alarm threshold for every board, simulated under that board's own fitted conditions.

Question: "does this board hold an unknown object?" A fixed threshold fails under shift because each board's
lighting, blur and warp move all of its scores together. Here every test board gets its own null distribution:

    1. predict the board and fit the allowed changes T to it (fit_T_sharp: board_osr.py's own fit never moves the blur)
    2. draw M random boards that hold only KNOWN objects ("twins") and apply the fitted T to each of them
    3. score the twins with the same classifier; the board statistic is its most suspicious cell
    4. p = (1 + number of twins at least as suspicious as the test board) / (M + 1);  alarm if p <= ALPHA

No labels and no unknown objects are used to set the alarm. board_osr.py is imported, not modified.

Thresholds compared (all on the same boards, classifier and scores)
    clean_val   one threshold from clean known-only validation boards (what you would really have)
    same_shift  one threshold from the unknown-free TEST boards of the same condition (board_miss5 in board_osr.py).
                Uses test labels, so it is a reference and not a usable method
    random_T    one threshold from twins with RANDOM T at the condition's own severity: the key ablation.
                It is told the true severity, which favours it
    selfnorm    (max - median) / MAD over the board's own cells, threshold from the random_T twins: no renderer needed
    twin_fit    OURS: twins with the T fitted to this board
    twin_true   ceiling: twins with the true T of this board (inT conditions only)

Cells that count: 'pred' = cells the classifier calls non-empty (usable in practice, PRIMARY);
'obj' = cells that truly hold an object (the convention of board_osr.py, for comparison with its tables).

Background check: "can T model this board's conditions at all?" Where four cells meet, a board shows plain background
whatever objects it holds, so what is left there after fitting T is not caused by an object, known or unknown. Boards
with more left than 99% of simulated known-only boards (random T, severity from 0 to the fit limit) are FLAGGED as
"do not trust the alarm". It never changes the numbers of the methods above; it is reported in its own table.

Success bar, fixed before running (max logit, 'pred' cells, far unknowns; main/inT3 and beyond/inT7):
    a) twin_fit false alarms within 2 to 8% on average   b) misses at least 0.20 below random_T
    c) twin_fit beats random_T on board AUROC on every seed
Pilot on seed 0 (first pilot: FIT='board', missed the bar; FIT='sharp' was tuned on other boards of seed 0's
classifier). The test proper uses new seeds (3, 4, 5) with nothing changed.

    python twin_calib.py --config configs/twin_main.json --seeds 0 --out ../emoji_runs/twins/main
    python twin_calib.py --config configs/twin_main.json --out ../emoji_runs/twins/quick --quick      # smoke test
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
TW = dict(
    BASE='main.json',             # board_osr.py config: classifier, fit bounds, split
    SEEDS=[0],
    KINDS=['far', 'near'],
    CONDITIONS=['clean', 'inT3', 'inT5', 'outT3'],
    M=99,                         # twins per test board
    BANK=2000,                    # known-only boards the twins are drawn from
    ALPHA=0.05,
    N_RANDOM=2000,                # random_T twins (one shared null distribution)
    FIT='sharp',                  # how T is fitted: 'sharp' = fit_T_sharp() below, 'board' = fit_T() of board_osr.py
    N_CHECK=400,                  # known-only boards with random T that set the limit of the background check
    ALPHA_CHECK=0.01,             # share of those boards it may flag
    LEFTOVER_M=0,                 # >0: also calibrate ORIENT and max logit + ORIENT, refitting T on this many twins
    THREADS=4,
)

ap = argparse.ArgumentParser()
ap.add_argument('--config', default=None)
ap.add_argument('--out', required=True)
ap.add_argument('--seeds', default=None, help='comma separated, overrides the config')
ap.add_argument('--conditions', default=None, help='comma separated, overrides the config')
ap.add_argument('--data', default=None, help='emoji_data folder (default: next to emoji_osr)')
ap.add_argument('--quick', action='store_true', help='tiny run: checks the code, numbers are meaningless')
args = ap.parse_args()
if args.config:
    over = json.load(open(args.config, encoding='utf-8'))
    bad = [k for k in over if k not in TW]
    if bad:
        raise KeyError(f'unknown config keys: {bad}')
    TW.update(over)
if args.seeds:
    TW['SEEDS'] = [int(s) for s in args.seeds.split(',')]
if args.conditions:
    TW['CONDITIONS'] = args.conditions.split(',')
if args.quick:
    TW.update(M=19, BANK=60, N_RANDOM=60, N_CHECK=24, SEEDS=TW['SEEDS'][:1], KINDS=TW['KINDS'][:1],
              LEFTOVER_M=min(TW['LEFTOVER_M'], 19))
for m in [TW['M']] + ([TW['LEFTOVER_M']] if TW['LEFTOVER_M'] else []):
    assert TW['ALPHA'] * (m + 1) >= 1 - 1e-9, f'{m} twins are too few: the smallest possible p is above ALPHA'
assert TW['FIT'] in ('sharp', 'board')
OUT = os.path.abspath(args.out)
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*a):
    s = f'[{time.time() - T0:6.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    with open(os.path.join(OUT, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(s + '\n')


def ensure_sprites(data):
    """Download missing Noto 2D sprites. pool.json is only read: the splits depend on it."""
    pool = json.load(open(os.path.join(data, 'meta', 'pool.json'), encoding='utf-8'))
    os.makedirs(os.path.join(data, 'noto'), exist_ok=True)

    def get(e):
        cp = e['cp'].lower()
        p = os.path.join(data, 'noto', cp + '.png')
        if not (os.path.exists(p) and os.path.getsize(p)):
            b = urllib.request.urlopen('https://raw.githubusercontent.com/googlefonts/noto-emoji/main/2D/png/128/'
                                       f'emoji_u{cp}.png', timeout=60).read()
            with open(p, 'wb') as f:
                f.write(b)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(get, pool))


def import_board(data):
    """board_osr.py runs on import, so load it with an empty seed list: definitions only, no experiment."""
    cfg = json.load(open(os.path.join(HERE, 'configs', TW['BASE']), encoding='utf-8'))
    cfg.update(SEEDS=[], DATA=data, FIGURE=False, SAVE_SCORES=False, THREADS=TW['THREADS'])
    base = os.path.join(OUT, '_board_osr')
    os.makedirs(base, exist_ok=True)
    cp = os.path.join(base, 'config.json')
    json.dump(cfg, open(cp, 'w'))
    argv, so = sys.argv, sys.stdout
    sys.argv = ['board_osr.py', '--config', cp, '--out', base] + (['--quick'] if args.quick else [])
    try:
        sys.stdout = open(os.devnull, 'w', encoding='utf-8')
        spec = importlib.util.spec_from_file_location('board_osr', os.path.join(HERE, 'board_osr.py'))
        mod = importlib.util.module_from_spec(spec)
        with np.errstate(all='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                spec.loader.exec_module(mod)
    finally:
        sys.argv, sys.stdout = argv, so
    return mod


DATA = os.path.abspath(args.data or os.path.join(HERE, '..', 'emoji_data'))
ensure_sprites(DATA)
B = import_board(DATA)
DEV, CFG = B.DEV, B.CFG
if args.quick:
    CFG.update(N_TEST=12, N_VAL=12)
CHUNK = 64 if DEV == 'cuda' else 16                              # boards scored at once
json.dump(dict(twin=TW, board=CFG, torch=torch.__version__, device=DEV, python=sys.version),
          open(os.path.join(OUT, 'run_config.json'), 'w'), indent=1)
FAM = CFG['MAIN_FAMILY']


# =====================================================================================
# 1. CLASSIFIER AND TEST BOARDS: same recipe and random streams as run_seed() in board_osr.py
# =====================================================================================
def prepare(seed):
    known, near, far = B.make_split(seed)
    assert not (set(known) & (set(near) | set(far))), 'leak: an unknown emoji is in the known list'
    rng = np.random.default_rng(seed)
    to_cls = {e: j + 1 for j, e in enumerate(known)}
    to_cls[-1] = 0
    ptr, _ = B.make_programs(rng, CFG['N_TRAIN'], known, None, 0)
    path = os.path.join(OUT, f'clf_seed{seed}.pt')
    sig = json.dumps({k: CFG[k] for k in ('N_TRAIN', 'EPOCHS', 'TRAIN_AUG', 'WIDTH', 'SPLIT', 'LR', 'BATCH_BOARDS',
                                          'TRAIN_STYLES', 'JITTER_PX', 'JITTER_SCALE')}, sort_keys=True)
    ck = torch.load(path, map_location=DEV, weights_only=False) if os.path.exists(path) else None
    if ck and ck['sig'] == sig and ck['known'] == known:
        net = B.CellNet(len(known) + 1).to(DEV)
        net.load_state_dict(ck['net'])
        net.eval()
        ref = ck['ref'].to(DEV)
        log(f'seed {seed}: classifier reloaded')
    else:
        Xtr = B.render_many(ptr, 'noto', rng)
        Ytr = np.vectorize(lambda e: to_cls[int(e)])(ptr)
        net = B.train_classifier(Xtr, Ytr, len(known) + 1, seed)
        _, f = B.logits_feats(net, B.to_t(Xtr[:400]))
        ref = f[torch.from_numpy(ptr[:400] >= 0).to(DEV)]
        ref = ref[torch.randperm(len(ref), generator=torch.Generator().manual_seed(seed))[:CFG['KNN_REF']].to(DEV)]
        torch.save(dict(net=net.state_dict(), ref=ref.cpu(), known=known, sig=sig), path)
        log(f'seed {seed}: classifier trained, {len(known)} known, {len(near)} near, {len(far)} far')
    return net, ref, known, {'near': near, 'far': far}, to_cls


def test_boards(cond, progs, seed):
    """apply_condition() of board_osr.py, plus the true T when the condition has one."""
    x = B.apply_condition(cond, progs, seed)
    if not cond.startswith('inT'):
        return x, None
    sev = B.SEV[int(cond[3:])]
    rng = np.random.default_rng(seed)
    x0 = B.to_t(B.render_many(progs, 'noto', rng))                  # same random stream -> same jitter, then same T
    nat = B.sample_nat(len(x0), sev, rng)
    chk = apply_T(slice_nat(nat, 0, 4), x0[:4], B.shift_r(sev))
    assert (chk - x[:4]).abs().max() < 1e-3, 'the recovered true T does not reproduce the test boards'
    return x, nat


def slice_nat(nat, i, j):
    return {k: v[i:j] for k, v in nat.items()}


@torch.no_grad()
def apply_T(nat, x, rb):
    return B.T_natural(nat, x, FAM, rb=rb).clamp(0, 1)


# =====================================================================================
# 2. SCORES AND BOARD STATISTICS
# =====================================================================================
@torch.no_grad()
def fast_scores(net, ref, x):
    """max logit and kNN per cell, and the predicted class grid. x (n,3,H,W)."""
    S, lo = B.base_scores(net, ref, x)
    return {'maxlogit': S['maxlogit'], 'knn': S['knn']}, lo.argmax(-1)


SIGMAS = np.concatenate([[0.0], np.geomspace(0.25, B.MAX_SIGMA, 22)])   # blur candidates, full-resolution pixels


def warp_px(aff):
    """Largest movement of a board corner under the affine part, in pixels."""
    c = torch.tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]], device=aff.device)
    dx = aff[:, 0:1] * c[:, 0] + aff[:, 1:2] * c[:, 1] + aff[:, 4:5]
    dy = aff[:, 2:3] * c[:, 0] + aff[:, 3:4] * c[:, 1] + aff[:, 5:6]
    return (dx ** 2 + dy ** 2).sqrt().amax(1) * B.H / 2


@torch.no_grad()
def cell_detail(x):
    """(n, cells): energy of the finest details in each cell. Unlike a pixel difference, it does not depend on
    where exactly the sprite sits."""
    return B.pool_cells(((x - B.gblur(x, 1.0, 4)) ** 2).mean(1, keepdim=True)).flatten(1)


def fit_T_sharp(r, x):
    """fit_T() of board_osr.py with three repairs, needed because twins must be as sharp as the real board:
      * blur: fit_T starts it where its gradient is exactly zero, so it never moves. Here it starts at 1 pixel, and
        the final value is the one that gives the render the board's own sharpness (median over cells). The pixel
        loss alone overestimates it, because it blurs the sprites to hide their unknown jitter
      * the render is clipped to [0,1] during the fit, as every real board is
      * an affine smaller than the sprite jitter is dropped: applying it only softens the image"""
    rs, xs = F.avg_pool2d(r, CFG['FIT_DOWN']), F.avg_pool2d(x, CFG['FIT_DOWN'])
    n, q = len(r), 1.0 / B.MAX_SIGMA
    p = dict(lg=torch.log(xs.std((2, 3)) / (rs.std((2, 3)) + 1e-4) + 1e-4), light=torch.zeros(n, 5, device=DEV),
             sigma=torch.full((n,), float(np.log(q / (1 - q))), device=DEV), aff=torch.zeros(n, 6, device=DEV))
    p['off'] = xs.mean((2, 3)) - 0.5 - p['lg'].exp() * (rs.mean((2, 3)) - 0.5)
    for v in p.values():
        v.requires_grad_(True)
    opt = torch.optim.Adam(list(p.values()), lr=0.05)
    for it in range(CFG['FIT_STEPS']):
        c = B.leftover_l1(B.T_natural(B.nat_from_raw(p), rs, FAM).clamp(0, 1), xs, 2.0 if it < CFG['FIT_STEPS'] // 2 else 1.0)
        scale = (c.flatten(1).median(1).values.detach() * 3 + 1e-4)[:, None, None]
        loss = (scale ** 2 * (c / scale) ** 2 / (1 + (c / scale) ** 2)).mean((1, 2)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    nat = {k: v.detach() for k, v in B.nat_from_raw(p).items()}
    with torch.no_grad():
        nat['aff'] = torch.where(warp_px(nat['aff'])[:, None] < CFG['JITTER_PX'], torch.zeros_like(nat['aff']), nat['aff'])
        goal = cell_detail(x)
        gap = torch.stack([torch.log((cell_detail(apply_T({**nat, 'sigma': torch.full((n,), float(s), device=DEV)}, r, B.R_FIT))
                                      + 1e-6) / (goal + 1e-6)).median(1).values for s in SIGMAS])
        nat['sigma'] = torch.tensor(SIGMAS, dtype=torch.float32, device=DEV)[gap.abs().argmin(0)]
    return nat


def fit_board(x, cls, known, bs=32):
    """T fitted to each board on its predicted render; also the ORIENT leftover."""
    nats, ori = [], []
    for i in range(0, len(x), bs):
        r = B.to_t(np.stack([B.render_board(B.grid_to_prog(g, known), 'noto') for g in cls[i:i + bs]]))
        nat = fit_T_sharp(r, x[i:i + bs]) if TW['FIT'] == 'sharp' else B.fit_T(r, x[i:i + bs], FAM, CFG['FIT_STEPS'])
        nats.append(nat)
        with torch.no_grad():
            ori.append(B.distances(B.T_natural(nat, r, FAM), x[i:i + bs])['ORIENT'].cpu().numpy())
    return {k: torch.cat([n[k] for n in nats]) for k in nats[0]}, np.concatenate(ori)


def corner_labels():
    """(1,1,H,H): 1..K on the 4x4 pixels around each inner point where four cells meet, 0 elsewhere."""
    lab = torch.zeros(1, 1, B.H, B.H, device=DEV)
    for i in range(1, B.G):
        for j in range(1, B.G):
            lab[0, 0, i * B.C - 2:i * B.C + 2, j * B.C - 2:j * B.C + 2] = (i - 1) * (B.G - 1) + j
    return lab


@torch.no_grad()
def background_misfit(x, cls, known, nat, bs=64):
    """(n,): RMS luminance error left at the corner points after fitting T, in units of the board's own contrast."""
    lab, K, out = corner_labels(), (B.G - 1) ** 2, []
    for i in range(0, len(x), bs):
        xb, nb = x[i:i + bs], slice_nat(nat, i, i + bs)
        r = B.to_t(np.stack([B.render_board(B.grid_to_prog(g, known), 'noto') for g in cls[i:i + bs]]))
        d = B.lum(xb - apply_T(nb, r, B.R_FIT)).flatten(1) / nb['lg'].exp().mean(1, keepdim=True)
        a = nb['aff']                                                # the corner points move with the fitted warp
        theta = torch.stack([torch.stack([1 + a[:, 0], a[:, 1], a[:, 4]], 1),
                             torch.stack([a[:, 2], 1 + a[:, 3], a[:, 5]], 1)], 1)
        L = F.grid_sample(lab.expand(len(xb), 1, B.H, B.H), F.affine_grid(theta, (len(xb), 1, B.H, B.H), align_corners=False),
                          mode='nearest', align_corners=False).long().flatten(1)
        total = lambda v: torch.zeros(len(xb), K + 1, device=DEV).scatter_add(1, L, v)[:, 1:]
        out.append((total(d * d) / total(torch.ones_like(d)).clamp(min=1)).sqrt().mean(1).cpu().numpy())
    return np.concatenate(out)


def check_limit(net, ref, known, seed):
    """Largest misfit accepted by the background check. Uses no test board and is not told the test severity."""
    n, rng = TW['N_CHECK'], np.random.default_rng(seed + 9401)
    cp, _ = B.make_programs(np.random.default_rng(seed + 9400), n, known, None, 0)
    x = B.to_t(B.render_many(cp, 'noto', rng))
    top = CFG['FIT_BOUND'] / 1.1
    sev = torch.tensor(rng.uniform(0, top, n), dtype=torch.float32, device=DEV)
    nat = {k: v * (sev if v.dim() == 1 else sev[:, None]) for k, v in B.sample_nat(n, 1.0, rng).items()}
    x = torch.cat([apply_T(slice_nat(nat, i, i + 64), x[i:i + 64], B.shift_r(top)) for i in range(0, n, 64)])
    cls = np.concatenate([fast_scores(net, ref, x[i:i + 64])[1] for i in range(0, n, 64)])
    return float(np.quantile(background_misfit(x, cls, known, fit_board(x, cls, known)[0]), 1 - TW['ALPHA_CHECK']))


def board_max(s, mask):
    """(...,G,G) -> (...): most suspicious counted cell. A board on which no cell counts (the classifier sees only
    empty holes) gets its LEAST suspicious cell: nothing on it looks like an object, so it should not alarm."""
    m = np.where(mask, s, -np.inf).max((-2, -1))
    return np.where(np.isfinite(m), m, s.min((-2, -1)))


def board_selfnorm(s, mask):
    out = np.zeros(len(s))
    for i in range(len(s)):
        v = s[i][mask[i]]
        if len(v) > 1:
            med = np.median(v)
            out[i] = (v.max() - med) / (np.median(np.abs(v - med)) + 1e-6)
    return out


# =====================================================================================
# 3. TWINS
# =====================================================================================
def twin_scores(net, ref, bank_x, nat, rb, pick):
    """Applies board i's T to its own twins bank_x[pick[i]]. Returns scores (N,M,G,G) and predicted classes."""
    N, M = pick.shape
    S, C = {}, []
    flat = pick.reshape(-1)
    owner = np.repeat(np.arange(N), M)
    for a in range(0, len(flat), CHUNK):
        o = torch.from_numpy(owner[a:a + CHUNK]).to(DEV)
        x = apply_T({k: v[o] for k, v in nat.items()}, bank_x[torch.from_numpy(flat[a:a + CHUNK]).to(DEV)], rb)
        s, c = fast_scores(net, ref, x)
        for k, v in s.items():
            S.setdefault(k, []).append(v)
        C.append(c)
    G = B.G
    return {k: np.concatenate(v).reshape(N, M, G, G) for k, v in S.items()}, np.concatenate(C).reshape(N, M, G, G)


def twin_orient(bank_x, nat, rb, pick, cls, known, bs=32):
    """ORIENT on the twins. T is refitted on every twin, because the test board's leftover also contains fit error."""
    N, M = pick.shape
    out = []
    flat, owner = pick.reshape(-1), np.repeat(np.arange(N), M)
    cl = cls.reshape(N * M, B.G, B.G)
    for a in range(0, len(flat), bs):
        o = torch.from_numpy(owner[a:a + bs]).to(DEV)
        x = apply_T({k: v[o] for k, v in nat.items()}, bank_x[torch.from_numpy(flat[a:a + bs]).to(DEV)], rb)
        out.append(fit_board(x, cl[a:a + bs], known)[1])
    return np.concatenate(out).reshape(N, M, B.G, B.G)


def p_values(obs, null):
    """obs (N,), null (N,M) or (M,). Smallest possible p is 1/(M+1)."""
    null = np.broadcast_to(null, (len(obs), null.shape[-1]))
    return (1 + (null >= obs[:, None]).sum(1)) / (null.shape[1] + 1)


def summarise(alarm, stat, pos):
    """alarm (N,) bool, stat (N,) higher = more suspicious, pos (N,) board holds an unknown."""
    assert np.isfinite(stat).all()
    thr = np.quantile(stat[~pos], 0.95)
    return dict(false_alarm=float(alarm[~pos].mean()), miss=float((~alarm[pos]).mean()),
                auroc=float(roc_auc_score(pos, stat)), miss_at_5fa=float((stat[pos] <= thr).mean()))


# =====================================================================================
# 4. ONE SEED
# =====================================================================================
def run_seed(seed):
    net, ref, known, unk, to_cls = prepare(seed)
    A = TW['ALPHA']
    rb_fit = B.R_FIT
    # known-only boards: twins, random_T and clean validation each have their own random stream
    bp, _ = B.make_programs(np.random.default_rng(seed + 9000), TW['BANK'], known, None, 0)
    bank_x = B.to_t(B.render_many(bp, 'noto', np.random.default_rng(seed + 9001)))
    rp, _ = B.make_programs(np.random.default_rng(seed + 9100), TW['N_RANDOM'], known, None, 0)
    rand_x = B.to_t(B.render_many(rp, 'noto', np.random.default_rng(seed + 9101)))
    pva, _ = B.make_programs(np.random.default_rng(seed + 50), CFG['N_VAL'], known, None, 0)
    xva = B.apply_condition('clean', pva, seed + 51)
    Sva, cva = fast_scores(net, ref, xva)
    if TW['LEFTOVER_M']:
        _, Sva['ORIENT'] = fit_board(xva, cva, known)
        ov = pva >= 0
        zs = {k: (Sva[k][ov].mean(), Sva[k][ov].std() + 1e-8) for k in ('maxlogit', 'ORIENT')}
        combo = lambda S: sum((S[k] - zs[k][0]) / zs[k][1] for k in ('maxlogit', 'ORIENT'))
        Sva['maxlogit+ORIENT'] = combo(Sva)
    limit = check_limit(net, ref, known, seed)
    log(f'seed {seed}: background check flags a board above {limit:.4f}')
    res = {}
    for cond in TW['CONDITIONS']:
        sev = B.SEV[int(cond[3:])] if cond.startswith('inT') else None
        # random_T: at the condition's own severity (clean: no shift; outT3: severity 3, the closest in-family one)
        rs = sev if sev is not None else (0.0 if cond == 'clean' else B.SEV[3])
        rnat = B.sample_nat(len(rand_x), rs, np.random.default_rng(seed + 9200))
        Sr, Cr = {}, []
        for a in range(0, len(rand_x), 64):
            s, c = fast_scores(net, ref, apply_T(slice_nat(rnat, a, a + 64), rand_x[a:a + 64], B.shift_r(rs)))
            for k, v in s.items():
                Sr.setdefault(k, []).append(v)
            Cr.append(c)
        Sr, Cr = {k: np.concatenate(v) for k, v in Sr.items()}, np.concatenate(Cr)
        for kind in TW['KINDS']:
            t0 = time.time()
            pte, um = B.make_programs(np.random.default_rng(seed + (100 if kind == 'near' else 200)), CFG['N_TEST'],
                                      known, unk[kind], CFG['POS_FRAC'])
            pos, obj = um.any((1, 2)), pte >= 0
            x, nat_true = test_boards(cond, pte, seed * 1000 + 7)
            S, cls = fast_scores(net, ref, x)
            tc = np.vectorize(lambda e: to_cls.get(int(e), -100))(pte)
            acc = float((cls == tc)[obj & ~um].mean())
            nat_fit, ori = fit_board(x, cls, known)
            pick = np.stack([np.random.default_rng([seed, i, 9300]).choice(len(bank_x), TW['M'], replace=False)
                             for i in range(len(x))])
            twins = {'twin_fit': twin_scores(net, ref, bank_x, nat_fit, rb_fit, pick)}
            if nat_true is not None:
                twins['twin_true'] = twin_scores(net, ref, bank_x, nat_true, B.shift_r(sev), pick)
            r = {'_acc': acc, '_n_pos': int(pos.sum()), '_n_neg': int((~pos).sum()),
                 '_unknown_called_empty': float((cls[um] == 0).mean())}
            misfit = background_misfit(x, cls, known, nat_fit)
            flag = misfit > limit
            r['_check'] = dict(limit=limit, median=float(np.median(misfit)), flag_neg=float(flag[~pos].mean()),
                               flag_pos=float(flag[pos].mean()))
            if nat_true is not None:                                 # how close the fitted T is to the true one
                r['_T_error'] = {k: float((nat_fit[k] - nat_true[k]).abs().mean()) for k in nat_true}
            for cells in ('pred', 'obj'):
                mask = (cls > 0) if cells == 'pred' else obj
                mr = (Cr > 0) if cells == 'pred' else rp >= 0
                mv = (cva > 0) if cells == 'pred' else pva >= 0
                for k in ('maxlogit', 'knn'):
                    obs = board_max(S[k], mask)
                    out = {}
                    out['clean_val'] = summarise(obs > np.quantile(board_max(Sva[k], mv), 1 - A), obs, pos)
                    out['same_shift'] = summarise(obs > np.quantile(obs[~pos], 1 - A), obs, pos)
                    out['random_T'] = summarise(p_values(obs, board_max(Sr[k], mr)) <= A, obs, pos)
                    sn = board_selfnorm(S[k], mask)
                    out['selfnorm'] = summarise(p_values(sn, board_selfnorm(Sr[k], mr)) <= A, sn, pos)
                    for name, (St, Ct) in twins.items():
                        mt = (Ct > 0) if cells == 'pred' else bp[pick] >= 0
                        out[name] = twin_result(obs, St[k], mt, pos)
                        if name == 'twin_fit':                       # what is left when flagged boards raise no alarm
                            al = p_values(obs, board_max(St[k], mt)) <= A
                            r['_check'][f'{cells}/{k}'] = dict(false_alarm=float((al & ~flag)[~pos].mean()),
                                                               caught=float((al & ~flag)[pos].mean()))
                    r[f'{cells}/{k}'] = out
            if TW['LEFTOVER_M']:
                M2 = TW['LEFTOVER_M']
                S['ORIENT'] = ori
                S['maxlogit+ORIENT'] = combo(S)
                St, Ct = twins['twin_fit']
                St2 = {'maxlogit': St['maxlogit'][:, :M2],
                       'ORIENT': twin_orient(bank_x, nat_fit, rb_fit, pick[:, :M2], Ct[:, :M2], known)}
                St2['maxlogit+ORIENT'] = combo(St2)
                for cells in ('pred', 'obj'):
                    mask = (cls > 0) if cells == 'pred' else obj
                    mv = (cva > 0) if cells == 'pred' else pva >= 0
                    mt = (Ct[:, :M2] > 0) if cells == 'pred' else bp[pick[:, :M2]] >= 0
                    for k in ('ORIENT', 'maxlogit+ORIENT'):
                        obs = board_max(S[k], mask)
                        r[f'{cells}/{k}'] = dict(
                            clean_val=summarise(obs > np.quantile(board_max(Sva[k], mv), 1 - A), obs, pos),
                            same_shift=summarise(obs > np.quantile(obs[~pos], 1 - A), obs, pos),
                            twin_fit=twin_result(obs, St2[k], mt, pos))
            res[f'{kind}/{cond}'] = r
            q = r['pred/maxlogit']
            log(f'  seed {seed} {kind:4s} {cond:6s} acc {acc:.3f} | false alarm / miss: '
                + '  '.join(f'{n} {v["false_alarm"]:.2f}/{v["miss"]:.2f}' for n, v in q.items())
                + f' | {time.time() - t0:.0f}s')
    return res


def twin_result(obs, twin_s, twin_mask, pos):
    """Alarm from the p-value; the ranking statistic is the board's z-score against its own twins (p has only
    M+1 values, so it would tie most boards that hold an unknown)."""
    null = board_max(twin_s, twin_mask)                              # (N,M)
    z = (obs - null.mean(1)) / (null.std(1) + 1e-6)
    return summarise(p_values(obs, null) <= TW['ALPHA'], z, pos)


# =====================================================================================
# 5. ALL SEEDS + SUMMARY
# =====================================================================================
rpath = os.path.join(OUT, 'results.json')
sig = json.dumps(dict({k: v for k, v in TW.items() if k not in ('SEEDS', 'THREADS')}, quick=args.quick,
                      board={k: v for k, v in CFG.items() if k not in ('DATA', 'THREADS')}), sort_keys=True)
ALL = {}
if os.path.exists(rpath):
    old = json.load(open(rpath))
    if old['sig'] != sig:
        sys.exit(f'{rpath} was made with different settings: use another --out folder')
    ALL = {int(k): v for k, v in old['seeds'].items()}
log(f'device {DEV} | base {TW["BASE"]} | seeds {TW["SEEDS"]} | conditions {TW["CONDITIONS"]} | {TW["M"]} twins per board')
for sd in TW['SEEDS']:
    if sd in ALL:
        log(f'seed {sd}: already done, reusing')
        continue
    ALL[sd] = run_seed(sd)
    json.dump(dict(sig=sig, seeds=ALL), open(rpath, 'w'), indent=0)

lines = []
METHODS = ['clean_val', 'same_shift', 'random_T', 'selfnorm', 'twin_fit', 'twin_true']
used = sorted(ALL)
for kind in TW['KINDS']:
    r0 = ALL[used[0]][f'{kind}/{TW["CONDITIONS"][0]}']
    for sk in [k for k in r0 if not k.startswith('_')]:
        lines.append(f'\n=== {kind} unknowns | score and cells: {sk} | seeds {used} ===\n'
                     'each entry: false alarms / missed boards (at the method\'s own threshold) / board AUROC')
        lines.append(f'{"condition":10s} {"acc":>5s} ' + ' '.join(f'{m:>18s}' for m in METHODS))
        for cond in TW['CONDITIONS']:
            rs = [ALL[s][f'{kind}/{cond}'] for s in used]
            row = f'{cond:10s} {np.mean([r["_acc"] for r in rs]):5.2f} '
            for m in METHODS:
                if m in rs[0][sk]:
                    row += ' ' + f'{" / ".join(f"{np.mean([r[sk][m][q] for r in rs]):.2f}" for q in ("false_alarm", "miss", "auroc")):>18s}'
                else:
                    row += ' ' + f'{"-":>18s}'
            lines.append(row)
lines.append(f'\n=== background check on twin_fit | pred/maxlogit | seeds {used} ===\n'
             'flagged = "conditions cannot be modelled, do not trust the alarm"; a flagged board raises no alarm')
lines.append(f'{"kind":5s} {"condition":10s} {"flagged, no unknown":>20s} {"flagged, unknown":>17s} {"false alarms left":>18s} {"caught":>7s}')
for kind in TW['KINDS']:
    for cond in TW['CONDITIONS']:
        ck = [ALL[s][f'{kind}/{cond}']['_check'] for s in used]
        v = [np.mean([c[q] for c in ck]) for q in ('flag_neg', 'flag_pos')]
        v += [np.mean([c['pred/maxlogit'][q] for c in ck]) for q in ('false_alarm', 'caught')]
        lines.append(f'{kind:5s} {cond:10s} {v[0]:20.2f} {v[1]:17.2f} {v[2]:18.2f} {v[3]:7.2f}')
txt = '\n'.join(lines)
open(os.path.join(OUT, 'summary.txt'), 'w', encoding='utf-8').write(txt)
log(txt)
log('done')
