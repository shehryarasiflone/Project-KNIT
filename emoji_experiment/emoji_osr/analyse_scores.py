"""Offline analysis of the per-cell score dumps (runs/<config>/scores/*.npz, written by board_osr.py v3).

    .venv/bin/python emoji_osr/analyse_scores.py emoji_runs/kaggle3/runs/main [more run dirs]
        -> combination table (why knn+ORIENT ~ knn, and per-board standardisation as the fix)
    .venv/bin/python emoji_osr/analyse_scores.py --gallery emoji_runs/kaggle3/runs/main
        -> gallery.png in the run folder: one example of each success / failure kind (seed 0, far unknowns)
"""
import glob, json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'emoji_data')


def load(run, seed, kind, cond):
    return dict(np.load(os.path.join(run, 'scores', f'seed{seed}_{kind}_{cond}.npz')))


def zs(run, seed):
    import torch
    return torch.load(os.path.join(run, f'ckpt_seed{seed}.pt'), map_location='cpu', weights_only=False)


def win(score, unk, obj):
    w = []
    for i in range(len(score)):
        y = unk[i][obj[i]]
        if 0 < y.sum() < len(y):
            w.append(roc_auc_score(y, score[i][obj[i]]))
    return float(np.mean(w))


def board_z(v, obj):
    """standardise each score within each board, over its object cells (unsupervised, test-time)"""
    out = np.zeros_like(v)
    for i in range(len(v)):
        m = obj[i]
        out[i][m] = (v[i][m] - v[i][m].mean()) / (v[i][m].std() + 1e-8)
    return out


def combos(runs):
    for run in runs:
        files = sorted(glob.glob(os.path.join(run, 'scores', 'seed*_far_*.npz')))
        seeds = sorted({int(os.path.basename(f).split('_')[0][4:]) for f in files})
        conds = []
        for f in files:
            c = os.path.basename(f)[:-4].split('_', 2)[2]
            if c not in conds:
                conds.append(c)
        ck = {s: zs(run, s)['ZS'] for s in seeds}
        print(f'\n##### {os.path.basename(run.rstrip("/"))} (seeds {seeds}) -- WIN; vz = standardised on clean validation '
              f'(as in results.json), bz = standardised within each board')
        for kind in ('far', 'near'):
            cols = ['knn', 'ml+ORI vz', 'knn+ORI vz', 'ml+ORI bz', 'knn+ORI bz', 'ml+knn+ORI bz', 'spread knn/ORI']
            print(f'--- {kind} ---\n{"condition":14s}' + ''.join(f'{c:>15s}' for c in cols))
            for c in conds:
                rows = []
                for s in seeds:
                    d, Z = load(run, s, kind, c), ck[s]
                    vz = lambda k: (d[k] - Z[k][0]) / Z[k][1]
                    bz = lambda k: board_z(d[k], d['obj'])
                    u, o = d['unk'], d['obj']
                    kn = o & ~u
                    spread = vz('knn')[kn].std() / vz('ORIENT')[kn].std()   # >1: knn dominates the vz sum
                    rows.append([win(d['knn'], u, o), win(vz('maxlogit') + vz('ORIENT'), u, o),
                                 win(vz('knn') + vz('ORIENT'), u, o), win(bz('maxlogit') + bz('ORIENT'), u, o),
                                 win(bz('knn') + bz('ORIENT'), u, o), win(bz('maxlogit') + bz('knn') + bz('ORIENT'), u, o),
                                 spread])
                m = np.mean(rows, 0)
                print(f'{c:14s}' + ''.join(f'{v:15.3f}' for v in m))


# ------------------------------------------------------------------------------------------------ gallery
def sprite_on_hole(cp, size=24, cell=32):
    from PIL import Image
    cellim = np.empty((cell, cell, 3), np.float32)
    cellim[:] = (0.36, 0.58, 0.34)
    yy, xx = np.mgrid[0:cell, 0:cell].astype(np.float32) + 0.5
    r = ((yy - cell / 2) / 13.5) ** 2 + ((xx - cell / 2) / 12.0) ** 2
    hole = np.clip((1.0 - r) * 6, 0, 1)[..., None]
    cellim = cellim * (1 - hole) + np.array((0.16, 0.24, 0.15), np.float32) * hole
    if cp is None:
        return cellim
    im = Image.open(os.path.join(DATA, 'noto', cp.lower() + '.png')).convert('RGBA')
    im = im.crop(im.getchannel('A').point(lambda v: 255 if v > 8 else 0).getbbox())
    w, h = im.size
    s = size / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32) / 255
    y0, x0 = (cell - a.shape[0]) // 2, (cell - a.shape[1]) // 2
    sl = (slice(y0, y0 + a.shape[0]), slice(x0, x0 + a.shape[1]))
    cellim[sl] = cellim[sl] * (1 - a[..., 3:]) + a[..., :3] * a[..., 3:]
    return cellim


def rank_in_board(v, obj, i, gy, gx):
    """1 = most suspicious object cell of board i"""
    vals = v[i][obj[i]]
    return int((vals > v[i, gy, gx]).sum() + 1), int(obj[i].sum())


def gallery(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pool = json.load(open(os.path.join(DATA, 'meta', 'pool.json')))
    known = zs(run, 0)['known']
    cpof = lambda c: None if c <= 0 else pool[known[c - 1]]['cp']
    conds = [os.path.basename(f)[:-4].split('_', 2)[2] for f in sorted(glob.glob(os.path.join(run, 'scores', 'seed0_far_*.npz')))]
    pick = lambda *cs: next((c for c in cs if c in conds), None)
    cases = []

    def find(cond, test, title):
        if cond is None:
            return
        d = load(run, 0, 'far', cond)
        n = len(d['img'])
        best = None
        for i in range(n):
            for gy, gx in zip(*np.where(d['obj'][i])):
                k = test(d, i, gy, gx)
                if k is not None and (best is None or k > best[0]):
                    best = (k, i, gy, gx)
        if best:
            cases.append((title + f'  [{cond}]', d, best[1], best[2], best[3]))

    rk = lambda d, k, i, gy, gx: rank_in_board(d[k], d['obj'], i, gy, gx)
    # 1. caught by ours, missed by max logit: unknown, ORIENT ranks it first, max logit ranks it low
    find(pick('inT5', 'inT9', 'inT3'), lambda d, i, gy, gx: (rk(d, 'maxlogit', i, gy, gx)[0] - rk(d, 'ORIENT', i, gy, gx)[0])
         if d['unk'][i, gy, gx] and rk(d, 'ORIENT', i, gy, gx)[0] == 1 else None,
         'caught by leftover, missed by max logit')
    # 2. unknown predicted as an empty hole: the render shows a hole, so a dark object leaves little leftover
    for c in ['clean', 'inT1', 'inT3', 'noto3d', 'outT3', 'inT5', 'twemoji'] + conds:    # first condition that has one
        n0 = len(cases)
        find(c if c in conds else None, lambda d, i, gy, gx: rk(d, 'ORIENT', i, gy, gx)[0]
             if d['unk'][i, gy, gx] and d['cls'][i, gy, gx] == 0 else None,
             'missed: unknown predicted as empty hole')
        if len(cases) > n0:
            break
    # 3. known object misclassified under strong shift -> wrong render -> false alarm
    find(pick('inT5', 'inT9'), lambda d, i, gy, gx: -rk(d, 'ORIENT', i, gy, gx)[0]
         if (not d['unk'][i, gy, gx]) and d['cls'][i, gy, gx] != d['true_cls'][i, gy, gx] else None,
         'false alarm: known object misclassified, wrong render')
    # 4. style shift: a correctly classified known object still leaves leftover (renderer only knows Noto)
    find(pick('twemoji', 'openmoji'), lambda d, i, gy, gx: -rk(d, 'ORIENT', i, gy, gx)[0]
         if (not d['unk'][i, gy, gx]) and d['cls'][i, gy, gx] == d['true_cls'][i, gy, gx] else None,
         'false alarm: right class, other artist\'s drawing')

    fig, ax = plt.subplots(len(cases), 3, figsize=(11, 3.4 * len(cases)), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    ax = np.atleast_2d(ax)
    for row, (title, d, i, gy, gx) in enumerate(cases):
        img = d['img'][i]
        C = img.shape[0] // d['obj'].shape[1]
        ax[row, 0].imshow(img)
        ax[row, 0].add_patch(plt.Rectangle((gx * C - .5, gy * C - .5), C, C, fill=False, ec='#ff00ff', lw=2.5))
        for uy, ux in zip(*np.where(d['unk'][i])):
            if (uy, ux) != (gy, gx):
                ax[row, 0].add_patch(plt.Rectangle((ux * C - .5, uy * C - .5), C, C, fill=False, ec='cyan', lw=1.2))
        ax[row, 0].set_title(title, fontsize=9.5, loc='left')
        ax[row, 1].imshow(img[gy * C:(gy + 1) * C, gx * C:(gx + 1) * C])
        ax[row, 1].set_title('cell (magenta box)', fontsize=9)
        ax[row, 2].imshow(sprite_on_hole(cpof(int(d['cls'][i, gy, gx]))))
        ml, ori = rk(d, 'maxlogit', i, gy, gx), rk(d, 'ORIENT', i, gy, gx)
        ax[row, 2].set_title(f'render of prediction\nrank in board: max logit {ml[0]}/{ml[1]}, ORIENT {ori[0]}/{ori[1]}',
                             fontsize=8.5)
        for a in ax[row]:
            a.axis('off')
    fig.text(0.01, 0.003, 'cyan: other unknown cells. Rank 1 = most suspicious object cell on the board.', fontsize=8,
             color='#666666')
    plt.tight_layout(rect=(0, 0.01, 1, 1))
    out = os.path.join(run, 'gallery.png')
    plt.savefig(out, dpi=110)
    print('wrote', out)


if __name__ == '__main__':
    if sys.argv[1] == '--gallery':
        gallery(sys.argv[2])
    else:
        combos(sys.argv[1:])
