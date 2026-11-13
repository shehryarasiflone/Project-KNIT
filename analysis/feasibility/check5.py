import json, time, numpy as np, jax.numpy as jnp
from sklearn.metrics import roc_auc_score
from common import *
from patchdb import *
from tfit import *
rng = np.random.default_rng(1)
t0 = time.time()
pairs = json.load(open('pairs.json'))
bases = {r.replace('_front', '') for r in pairs}
train = [s for s in split('train_synt') if s not in bases]
rng.shuffle(train)
db = DB(train[:5000], s=0.0)          # unblurred windows for compositing
print('db', len(db.k9), f'{time.time()-t0:.0f}s', flush=True)
use = {'Tuck (T)': 100, 'Cross (XR,XL)': 999, 'Back transfers (BR,BL)': 999, 'Miss (M)': 100}
labs = {r: real_render_pair(r)[1] for r in pairs}

def substitute(ren, a, ids, idx):
    """Replace held-out cells by best known substitute; re-composite affected interior cells."""
    ctx = contexts(a)                                   # (18,18,9)
    unk = np.isin(a, ids)
    a2 = a.copy(); a2[unk] = 0
    known = [k for k in range(17) if k not in ids]
    wins = windows(ren)
    for (y, x) in zip(*np.nonzero(unk[1:19, 1:19])):
        q = ctx[y, x].copy(); q[np.isin(q, ids)] = 0
        best, bk = np.inf, 0
        for k in known:
            q[4] = k
            r, lv = idx.lookup(q[None], rng)
            if r[0] < 0: continue
            d = np.abs(wins[y, x] - db.win[r[0]] / 255.).mean()
            if d < best: best, bk = d, k
        a2[y + 1, x + 1] = bk
    out = ren.copy()
    ctx2 = contexts(a2)
    changed = (ctx2 != ctx).any(-1)
    for (y, x) in zip(*np.nonzero(changed)):
        r, lv = idx.lookup(ctx2[y, x][None], rng)
        if r[0] >= 0:
            out[(y + 1) * 8:(y + 2) * 8, (x + 1) * 8:(x + 2) * 8] = db.win[r[0]][4:12, 4:12] / 255.
    return out, a2

jobs = []   # (group, name, render_used, photo, label)
for g, nmax in use.items():
    ids = GROUPS[g]
    idx = Index(db, ~np.isin(db.ctx, ids).any(1))
    pos = [r for r in pairs if np.isin(labs[r][1:19, 1:19], ids).any()]
    rng.shuffle(pos); pos = pos[:nmax]
    for r in pos:
        ren, a = real_render_pair(r)
        sub, _ = substitute(ren, a, ids, idx)
        jobs.append((g, r, sub, a))
neg = [r for r in pairs if not np.isin(labs[r], [2, 3, 8, 9, 10, 11, 12, 13, 14, 15]).any()]
rng.shuffle(neg)
for r in neg[:150]:
    ren, a = real_render_pair(r); jobs.append(('neg', r, ren, a))
print('jobs', len(jobs), f'{time.time()-t0:.0f}s', flush=True)
R = np.stack([j[2] for j in jobs]).astype(np.float32)
Q = np.stack([real(j[1]) for j in jobs]).astype(np.float32)
A = np.stack([j[3] for j in jobs])
G = np.array([j[0] for j in jobs])
np.savez_compressed('check5_inputs.npz', R=R, Q=Q, A=A, G=G)
results = {}
for fam in [0, 1, 2, 3, 4]:
    f = make_fitter(fam, steps=100)
    C = []
    for i in range(0, len(R), 32):
        _, c = f(jnp.array(R[i:i + 32]), jnp.array(Q[i:i + 32])); C.append(np.array(c))
    C = np.concatenate(C)
    np.save(f'check5_leftover_fam{fam}.npy', C)
    results[fam] = {}
    inner = np.zeros((20, 20), bool); inner[1:19, 1:19] = True
    for g in use:
        ids = GROUPS[g]
        m = G == g
        unk = np.isin(A[m], ids) & inner
        from scipy.ndimage import binary_dilation
        near = np.stack([binary_dilation(u, np.ones((3, 3))) for u in unk]) & ~unk & inner
        mneg = G == 'neg'
        far_pos = ~np.isin(A[m], ids) & ~near & inner
        su, sn, sf = C[m][unk], C[m][near], np.r_[C[m][far_pos], C[mneg][np.broadcast_to(inner, C[mneg].shape)]]
        auc = lambda p, n: roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n])
        img_pos = C[m][:, 1:19, 1:19].reshape(m.sum(), -1).max(1)
        img_neg = C[mneg][:, 1:19, 1:19].reshape(mneg.sum(), -1).max(1)
        results[fam][g] = dict(med_unk=float(np.median(su)), med_near=float(np.median(sn)), med_far=float(np.median(sf)),
                               auc_far=auc(su, sf), auc_farnear=auc(su, np.r_[sf, sn]), auc_image=auc(img_pos, img_neg))
    results[fam]['neg_median_known'] = float(np.median(C[G == 'neg'][:, 1:19, 1:19]))
    print('family', fam, f'{time.time()-t0:.0f}s', json.dumps(results[fam], indent=None), flush=True)
json.dump(results, open('check5.json', 'w'), indent=1)
print('done', flush=True)
