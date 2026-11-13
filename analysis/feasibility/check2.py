import numpy as np, json, time
from common import *
from patchdb import *
rng = np.random.default_rng(0)
t0 = time.time()
train = [s for s in split('train_synt')]
rng.shuffle(train)
db_names, ev_names = train[:5000], split('val_synt') + train[5000:6500]
db = DB(db_names)
print('DB rows', len(db.k9), f'{time.time()-t0:.0f}s')
# eval windows
EC, EW = [], []
for n in ev_names:
    a = label(n); EC.append(contexts(a).reshape(-1, 9)); EW.append(windows(blur(render(n))).reshape(-1, W, W))
EC = np.concatenate(EC); EW = np.concatenate(EW)
print('eval cells', len(EC), f'{time.time()-t0:.0f}s')
dist = lambda q, rows: np.abs(q - db.win[rows].astype(np.float32) / 255.).mean((1, 2))

full = Index(db)
# 1) noise floor: same full 3x3 context from a different image
r, lv = full.lookup(EC, rng, max_level=0)
ok = r >= 0
d_same = np.full(len(EC), np.nan); d_same[ok] = dist(EW[ok], r[ok])
print('\nNOISE FLOOR (same 3x3 context, different image): median blurred L1 per type, k9 coverage')
noise = {}
for k in range(17):
    m = EC[:, 4] == k
    if m.sum() == 0: continue
    noise[N[k]] = float(np.nanmedian(d_same[m]))
    print(f'{N[k]:5s} n={m.sum():7d} cover={ok[m].mean()*100:5.1f}%  median={np.nanmedian(d_same[m]):.4f}  p90={np.nanpercentile(d_same[m],90):.4f}')

# 2) lookalike matrix: replace centre with each other type (exact 3x3 context match only)
print('\nLOOKALIKES: median d(true -> substitute) / median noise floor of true type (exact context only, n>=30)')
sel = np.nonzero(EC[:, 4] != 0)[0]
selK = rng.choice(np.nonzero(EC[:, 4] == 0)[0], 20000, replace=False)
sel = np.concatenate([sel, selK])
ratio = np.full((17, 17), np.nan)
for k in range(17):
    q = EC[sel].copy(); q[:, 4] = k
    r, lv = full.lookup(q, rng, max_level=0)
    ok = (r >= 0) & (EC[sel, 4] != k)
    d = np.full(len(sel), np.nan); d[ok] = dist(EW[sel][ok], r[ok])
    for a in range(17):
        m = (EC[sel, 4] == a) & ok
        if m.sum() >= 30 and a != k:
            ratio[a, k] = np.median(d[m]) / noise[N[a]]
pairs = sorted([(ratio[a, b], N[a], N[b]) for a in range(17) for b in range(17) if not np.isnan(ratio[a, b])])
for v, a, b in pairs[:15]:
    print(f'  {a:4s} -> {b:4s}  ratio {v:.2f}')

# 3) detectability per held-out group, with a renderer that never saw the group
print('\nDETECTABILITY (oracle predictor, perfect T, patch renderer without the group)')
from sklearn.metrics import roc_auc_score
res = {}
for g, ids in GROUPS.items():
    clean = ~np.isin(db.ctx, ids).any(1)
    idx = Index(db, clean)
    has = np.isin(EC, ids)
    unk = np.nonzero(has[:, 4])[0]
    near = np.nonzero(has.any(1) & ~has[:, 4])[0]          # known cells next to an unknown
    far = np.nonzero(~has.any(1))[0]
    far = rng.choice(far, min(len(far), 40000), replace=False)
    def score(cells, substitute):
        q = EC[cells].copy()
        best = np.full(len(cells), np.inf)
        cands = [k for k in range(17) if k not in ids] if substitute else [None]
        for k in cands:
            qq = q.copy()
            nb = np.isin(qq, ids); qq[nb] = 0          # unknown neighbours -> K
            if k is not None: qq[:, 4] = k
            r, lv = idx.lookup(qq, rng)
            ok = r >= 0
            d = np.full(len(cells), np.inf); d[ok] = dist(EW[cells][ok], r[ok])
            best = np.minimum(best, d)
        return best
    s_unk = score(unk, True)
    s_near = score(near, False)
    s_far = score(far, False)
    def auc(pos, neg):
        pos = pos[np.isfinite(pos)]; neg = neg[np.isfinite(neg)]
        return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
    a1 = auc(s_unk, s_far); a2 = auc(s_unk, np.r_[s_far, s_near])
    res[g] = dict(n_unk=len(unk), med_unk=float(np.median(s_unk[np.isfinite(s_unk)])),
                  med_far=float(np.median(s_far)), med_near=float(np.median(s_near[np.isfinite(s_near)])),
                  auc_far=a1, auc_all=a2)
    print(f'{g:26s} n_unk={len(unk):6d} median unk={res[g]["med_unk"]:.4f} near={res[g]["med_near"]:.4f} far={res[g]["med_far"]:.4f}  AUROC vs far={a1:.3f}  vs far+near={a2:.3f}')
json.dump(dict(noise=noise, detect=res, lookalike=[(float(v), a, b) for v, a, b in pairs[:30]]), open('check2.json', 'w'), indent=1)
print(f'done {time.time()-t0:.0f}s')
