"""Patch-copy renderer database: synthetic render windows keyed by local label context."""
import numpy as np
from scipy.ndimage import gaussian_filter
from common import *

W = 16          # window size in pixels around a cell (cell 8px + 4px margin each side)
P = 17 ** np.arange(9, dtype=np.int64)
PLUS = np.array([1, 3, 4, 5, 7])          # centre + 4-neighbours in 3x3 order
P5 = 17 ** np.arange(5, dtype=np.int64)


def contexts(a):
    """3x3 label context for every interior cell -> (18,18,9)."""
    out = np.zeros((18, 18, 9), np.int64)
    k = 0
    for dy in range(3):
        for dx in range(3):
            out[:, :, k] = a[dy:dy + 18, dx:dx + 18]
            k += 1
    return out


def windows(img):
    """16x16 windows centred on every interior cell -> (18,18,16,16)."""
    out = np.zeros((18, 18, W, W), np.float32)
    for y in range(18):
        for x in range(18):
            cy, cx = (y + 1) * 8 + 4, (x + 1) * 8 + 4
            out[y, x] = img[cy - 8:cy + 8, cx - 8:cx + 8]
    return out


def blur(img, s=1.0):
    return gaussian_filter(img, s) if s > 0 else img


class DB:
    def __init__(self, names, s=1.0):
        ctx, win, src = [], [], []
        for i, n in enumerate(names):
            a = label(n)
            img = blur(render(n), s)
            ctx.append(contexts(a).reshape(-1, 9))
            win.append((windows(img).reshape(-1, W, W) * 255).astype(np.uint8))
            src.append(np.full(18 * 18, i))
        self.ctx = np.concatenate(ctx)
        self.win = np.concatenate(win)
        self.src = np.concatenate(src)
        self.k9 = self.ctx @ P
        self.k5 = self.ctx[:, PLUS] @ P5
        self.k1 = self.ctx[:, 4]
        self.idx = {}
        for name, keys in (('k9', self.k9), ('k5', self.k5), ('k1', self.k1)):
            order = np.argsort(keys, kind='stable')
            sk = keys[order]
            self.idx[name] = (order, sk)

    def lookup(self, ctx9, rng, level='auto'):
        """Return (window float, level used) for a 3x3 context, or (None, None)."""
        for lv, key in (('k9', ctx9 @ P), ('k5', ctx9[PLUS] @ P5), ('k1', ctx9[4])):
            if level != 'auto' and lv != level:
                continue
            order, sk = self.idx[lv]
            lo, hi = np.searchsorted(sk, key, 'left'), np.searchsorted(sk, key, 'right')
            if hi > lo:
                j = order[rng.integers(lo, hi)]
                return self.win[j].astype(np.float32) / 255., lv
        return None, None


class Index:
    """Vectorised hierarchical lookup over a subset of DB rows."""
    def __init__(self, db, mask=None):
        self.db = db
        rows = np.nonzero(mask)[0] if mask is not None else np.arange(len(db.k9))
        self.levels = []
        for keys in (db.k9[rows], db.k5[rows], db.k1[rows]):
            o = np.argsort(keys, kind='stable')
            self.levels.append((rows[o], keys[o]))

    def lookup(self, ctx9, rng, max_level=2):
        """ctx9: (n,9). Returns (rows (n,) or -1, level (n,) 0/1/2 or -1)."""
        n = len(ctx9)
        qk = [ctx9 @ P, ctx9[:, PLUS] @ P5, ctx9[:, 4]]
        res = np.full(n, -1); lev = np.full(n, -1)
        todo = np.arange(n)
        for L in range(max_level + 1):
            if len(todo) == 0:
                break
            rows, sk = self.levels[L]
            lo = np.searchsorted(sk, qk[L][todo], 'left'); hi = np.searchsorted(sk, qk[L][todo], 'right')
            ok = hi > lo
            pick = lo[ok] + (rng.random(ok.sum()) * (hi[ok] - lo[ok])).astype(int)
            res[todo[ok]] = rows[pick]; lev[todo[ok]] = L
            todo = todo[~ok]
        return res, lev
