"""Open set recognition under domain shift on an emoji "whack-a-mole" board.

The knitting pipeline on a board of slots:
    knitting                              emoji board
    20x20 stitch grid                     6x6 grid of holes, each empty or holding one object
    17 stitch types, some held out        ~60 known emoji (+ empty), near and far unknowns held out
    synthetic render -> real photo        Noto 2D drawing -> photometric shift / other artists' styles
    patch-copy renderer                   exact renderer: canonical Noto sprites on the canonical board
    allowed changes T fitted per photo    colour (per channel), lighting field, blur, affine; robust fit
    leftover per stitch                   leftover per cell after fitting T

Split (fixed per seed, decided before any result): 10 random Unicode subgroups, at most 8 emoji each;
75% of each subgroup known, 25% NEAR unknowns (known siblings in the same subgroup). FAR unknowns come from
subgroups with no known member.

Test conditions (same board programs in every condition, so comparisons are paired):
    clean                  Noto 2D, no shift
    inT<s>                 Noto 2D + a random change drawn from inside the allowed family, severity 1/3/5
    outT3                  Noto 2D + sensor noise, JPEG and a cast shadow (outside the family)
    noto3d/twemoji/openmoji  the same objects drawn in another style (outside the family)
    twemoji+inT3           both

PRIMARY comparison, fixed before running: max logit vs ours = L1 leftover (RGB) with T family 3 and the
top-1 render, and their sum (each standardised with clean known validation cells). Metric: WIN.

    python board_osr.py --config configs/main.json --out ../emoji_runs/main [--quick]
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = dict(
    DATA=os.path.join(HERE, '..', 'emoji_data'),
    SEEDS=[0, 1, 2],
    SPLIT='random',               # 'random' (subgroup split above) or 'lab' (hand-written allowlist, figure only)
    N_KNOWN_SUBS=10, SUB_CAP=8, NEAR_FRAC=0.25, N_FAR=20, MIN_SUB=5,
    GRID=6, CELL=32, SPRITE=24, JITTER_PX=2, JITTER_SCALE=0.08, EMPTY_P=0.25,
    N_TRAIN=2000, N_VAL=200, N_TEST=200, POS_FRAC=0.5, UNK_MIN=2, UNK_MAX=4,
    EPOCHS=4, BATCH_BOARDS=16, LR=2e-3, WIDTH=16, TRAIN_AUG=0.25,   # TRAIN_AUG = severity of allowed changes used as augmentation
    FAMILIES=[0, 1, 2, 3], MAIN_FAMILY=3, FIT_STEPS=60, FIT_DOWN=2,
    FIT_BOUND=1.2,                # limit on fitted lighting/warp (in units of the severity-5 range); blur scales with it
    FIT_BLUR_START=1.0,           # blur the fit starts from, in full-resolution pixels. Runs before 28 Dec 2026 started at
                                  # 0.12 (FIT_BOUND 1.2) or 0.22 (2.2), where the gradient is zero: the blur never moved
    CONDITIONS=['clean', 'inT1', 'inT3', 'inT5', 'outT3', 'noto3d', 'twemoji', 'openmoji', 'twemoji+inT3'],
    SWEEP_CONDITIONS=['inT3', 'outT3', 'twemoji'],
    TOPK=3, KNN_K=50, KNN_REF=20000, ORACLE=True,   # ORACLE: also score renders of the true classes (diagnostic)
    PATCH_K=[2, 4, 8, 16, 32], PATCH_MAIN=8, PATCH_BOARDS=400,   # PCA patch-model baseline (as in knitting): capacities, main one
    TRAIN_STYLES=['noto'],        # styles the classifier is trained on AND the renderer can draw (per cell: best style)
    SAVE_SCORES=True, N_SAVE_IMG=24,   # per-cell score dumps (all seeds) + first N test boards as images (first seed)
    FIGURE=True, QUICK=False, THREADS=4,
)
SEV = {1: 0.33, 3: 0.67, 5: 1.0, 7: 1.5, 9: 2.0}        # 7 and 9 go beyond the strongest training augmentation

ap = argparse.ArgumentParser()
ap.add_argument('--config', default=None)
ap.add_argument('--out', required=True)
ap.add_argument('--quick', action='store_true')
ap.add_argument('--preview', action='store_true', help='save a picture of one board in every condition and stop')
ap.add_argument('--make-photo-boards', action='store_true', help='write marker-framed boards to --out for photographing')
ap.add_argument('--photos', default=None, help='folder of photos of the boards from --make-photo-boards: score them')
ap.add_argument('--boards', default=None, help='with --photos: the folder --make-photo-boards wrote')
ap.add_argument('--ckpt', default=None, help='with --photos: run folder holding ckpt_seed0.pt')
args = ap.parse_args()
if args.config:
    over = json.load(open(args.config))
    bad = [k for k in over if k not in CFG]
    if bad:
        raise KeyError(f'unknown config keys: {bad}')
    CFG.update(over)
if args.quick or CFG['QUICK']:
    CFG.update(QUICK=True, SEEDS=CFG['SEEDS'][:1], N_TRAIN=150, N_VAL=30, N_TEST=40, EPOCHS=1, FIT_STEPS=15,
               KNN_REF=2000, CONDITIONS=['clean', 'inT3', 'twemoji'], SWEEP_CONDITIONS=['inT3'])
OUT = os.path.abspath(args.out)
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(CFG['THREADS'])
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
G, C = CFG['GRID'], CFG['CELL']
H = G * C
T0 = time.time()


def log(*a):
    s = f'[{time.time() - T0:7.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    with open(os.path.join(OUT, 'run_log.txt'), 'a') as f:
        f.write(s + '\n')


json.dump(dict(config=CFG, torch=torch.__version__, python=sys.version), open(os.path.join(OUT, 'run_config.json'), 'w'),
          indent=1)

# =====================================================================================
# 1. EMOJI POOL, SPLIT, SPRITES
# =====================================================================================
POOL = json.load(open(os.path.join(CFG['DATA'], 'meta', 'pool.json')))
STYLES = ['noto', 'noto3d', 'twemoji', 'openmoji']
LAB_KNOWN = ['⚗️', '🧪', '🧫', '🧬', '🔬', '🔭', '💉', '💊', '🥼', '🥽', '🧤', '🔋', '🔌', '💻', '🖥️', '⌨️', '🖱️',
             '🖨️', '🧮', '📓', '📒', '📖', '📄', '📋', '📌', '📎', '📏', '📐', '✂️', '🗑️', '✏️', '🖊️', '📝',
             '🔍', '💡', '🔦', '🧯', '🧴', '🧻', '🧼', '🧽', '🧹', '🔧', '🔩', '⚙️', '🧲', '⚖️', '🧰']
LAB_NEAR = ['🔨', '🔑', '📕', '📘', '🖍️', '📦', '💾', '📷', '🔪', '🧷']      # plausible in a lab, not on the list
LAB_FAR = ['🐕', '🐈', '🐹', '☕', '🍔', '🍕', '🍩', '🍺', '📱', '🎮', '⚽', '🎸', '🌸', '🍎', '🧸', '🚬', '👟',
           '🎁', '🍦', '🐍']


def make_split(seed):
    if CFG['SPLIT'] == 'lab':
        idx = {e['char']: i for i, e in enumerate(POOL)}
        return [idx[c] for c in LAB_KNOWN], [idx[c] for c in LAB_NEAR], [idx[c] for c in LAB_FAR]
    rng = np.random.default_rng(1000 + seed)
    subs = defaultdict(list)
    for i, e in enumerate(POOL):
        subs[(e['group'], e['subgroup'])].append(i)
    elig = sorted(k for k, v in subs.items() if len(v) >= CFG['MIN_SUB'])
    order = rng.permutation(len(elig))
    known_subs = [elig[j] for j in order[:CFG['N_KNOWN_SUBS']]]
    far_subs = [elig[j] for j in order[CFG['N_KNOWN_SUBS']:]]
    known, near = [], []
    for k in known_subs:
        m = list(rng.permutation(subs[k])[:CFG['SUB_CAP']])
        nn_ = max(1, int(round(len(m) * CFG['NEAR_FRAC'])))
        near += m[:nn_]
        known += m[nn_:]
    far_all = [i for k in far_subs for i in subs[k]]
    far = list(rng.choice(far_all, CFG['N_FAR'], replace=False))
    return sorted(int(i) for i in known), sorted(int(i) for i in near), sorted(int(i) for i in far)


def load_sprite(style, e, size):
    """RGBA float sprite cropped to its alpha bounding box and fitted into a size x size square."""
    im = Image.open(os.path.join(CFG['DATA'], style, POOL[e]['cp'].lower() + '.png')).convert('RGBA')
    bb = im.getchannel('A').point(lambda v: 255 if v > 8 else 0).getbbox()
    im = im.crop(bb)
    w, h = im.size
    s = size / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32) / 255
    out = np.zeros((size, size, 4), np.float32)
    y0, x0 = (size - a.shape[0]) // 2, (size - a.shape[1]) // 2
    out[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
    return out


_SPR = {}


def sprite(style, e, size):
    k = (style, e, size)
    if k not in _SPR:
        _SPR[k] = load_sprite(style, e, size)
    return _SPR[k]


def base_board():
    img = np.empty((H, H, 3), np.float32)
    img[:] = (0.36, 0.58, 0.34)                       # green felt
    yy, xx = np.mgrid[0:H, 0:H].astype(np.float32) + 0.5
    for gy in range(G):
        for gx in range(G):
            cy, cx = gy * C + C / 2, gx * C + C / 2
            r = ((yy - cy) / 13.5) ** 2 + ((xx - cx) / 12.0) ** 2
            hole = np.clip((1.0 - r) * 6, 0, 1)[..., None]       # soft-edged hole
            img = img * (1 - hole) + np.array((0.16, 0.24, 0.15), np.float32) * hole
    return img


BASE = base_board()


def render_board(prog, style='noto', rng=None):
    """prog (G,G) int: -1 empty, else pool index. rng=None: canonical (no jitter), else jittered placement."""
    img = BASE.copy()
    S = CFG['SPRITE']
    for gy in range(G):
        for gx in range(G):
            e = int(prog[gy, gx])
            if e < 0:
                continue
            if rng is None:
                size, dy, dx = S, 0, 0
            else:
                size = int(round(S * (1 + rng.uniform(-1, 1) * CFG['JITTER_SCALE'])))
                dy, dx = rng.integers(-CFG['JITTER_PX'], CFG['JITTER_PX'] + 1, 2)
            sp = sprite(style, e, size)
            y0 = gy * C + (C - size) // 2 + dy
            x0 = gx * C + (C - size) // 2 + dx
            ys, xs = slice(max(0, y0), min(H, y0 + size)), slice(max(0, x0), min(H, x0 + size))
            sp = sp[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
            a = sp[..., 3:]
            img[ys, xs] = img[ys, xs] * (1 - a) + sp[..., :3] * a
    return img


def make_programs(rng, n, known, unk, pos_frac):
    """(n,G,G) pool indices (-1 empty) and (n,G,G) bool unknown mask."""
    progs = np.where(rng.random((n, G, G)) < CFG['EMPTY_P'], -1, rng.choice(known, (n, G, G)))
    unk_m = np.zeros((n, G, G), bool)
    if unk is not None:
        for i in np.where(rng.random(n) < pos_frac)[0]:
            k = rng.integers(CFG['UNK_MIN'], CFG['UNK_MAX'] + 1)
            cells = rng.choice(G * G, k, replace=False)
            progs[i].flat[cells] = rng.choice(unk, k)
            unk_m[i].flat[cells] = True
    return progs, unk_m


def render_many(progs, style, rng):
    """style: one style, or a list (each board drawn in a random one of them)."""
    if isinstance(style, (list, tuple)):
        return np.stack([render_board(p, style[rng.integers(len(style))], rng) for p in progs])
    return np.stack([render_board(p, style, rng) for p in progs])


# =====================================================================================
# 2. ALLOWED CHANGES T (natural parameters), SHIFTS
# =====================================================================================
_GRIDS = {}


def grid_xy(h):
    if h not in _GRIDS:
        _GRIDS[h] = torch.meshgrid(torch.linspace(-1, 1, h, device=DEV), torch.linspace(-1, 1, h, device=DEV), indexing='ij')
    return _GRIDS[h]


_yy, _xx = grid_xy(H)
AFF_SCALE = torch.tensor([0.06, 0.06, 0.06, 0.06, 0.04, 0.04], device=DEV)
MAX_SIGMA = 2.5 * CFG['FIT_BOUND'] / 1.2
R_FIT = max(6, math.ceil(2 * MAX_SIGMA))                     # blur radius used when fitting (6 with the defaults)


def shift_r(m):
    """blur radius used to GENERATE a shift of severity m: independent of the fit limits, so every config sees
    the same test images (6 for severities up to 5, as before)"""
    return max(6, math.ceil(3.6 * m))


def gblur(x, sigma, r=6):
    """x (B,C,H,W); sigma scalar or (B,) tensor; separable Gaussian, replicate padding."""
    B, Ch, Hh, Ww = x.shape
    s = torch.as_tensor(sigma, dtype=x.dtype, device=x.device).reshape(-1, 1).expand(B, 1)
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-t ** 2 / (2 * s ** 2 + 1e-6))
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(Ch, 0)
    y = F.conv2d(F.pad(x.reshape(1, B * Ch, Hh, Ww), (r, r, 0, 0), mode='replicate'), k[:, None, None, :], groups=B * Ch)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode='replicate'), k[:, None, :, None], groups=B * Ch)
    return y.reshape(B, Ch, Hh, Ww)


def T_natural(nat, x, fam, rb=None):
    """nat: dict of natural parameters; x (B,3,h,h) in [0,1], any resolution h (blur is given in full-resolution
    pixels and scaled). Family 0 none, 1 colour, 2 +light+blur, 3 +affine."""
    out = x
    sc = x.shape[-1] / H
    yy, xx = grid_xy(x.shape[-1])
    if fam >= 3:
        a = nat['aff']
        theta = torch.stack([torch.stack([1 + a[:, 0], a[:, 1], a[:, 4]], 1),
                             torch.stack([a[:, 2], 1 + a[:, 3], a[:, 5]], 1)], 1)
        grid = F.affine_grid(theta, out.shape, align_corners=False)
        out = F.grid_sample(out, grid, mode='bilinear', padding_mode='border', align_corners=False)
    if fam >= 2:
        out = gblur(out, nat['sigma'] * sc, r=max(2, round((rb or R_FIT) * sc)))
        L = nat['light'][:, :, None, None]
        field = torch.exp(L[:, 0] * 0.5 * xx + L[:, 1] * 0.5 * yy + L[:, 2] * 0.3 * xx ** 2
                          + L[:, 3] * 0.3 * yy ** 2 + L[:, 4] * 0.3 * xx * yy)
        out = out * field[:, None]
    if fam >= 1:
        out = torch.exp(nat['lg'])[:, :, None, None] * (out - 0.5) + 0.5 + nat['off'][:, :, None, None]
    return out


def sample_nat(B, m, rng):
    u = lambda *s: torch.tensor(rng.uniform(-1, 1, (B,) + s), dtype=torch.float32, device=DEV)
    return dict(lg=u(3) * 0.5 * m, off=u(3) * 0.12 * m, light=u(5) * m,
                sigma=torch.tensor(rng.uniform(0, 1.8 * m, B), dtype=torch.float32, device=DEV), aff=u(6) * AFF_SCALE * m)


def nat_from_raw(p):
    return dict(lg=p['lg'], off=p['off'], light=torch.tanh(p['light']) * CFG['FIT_BOUND'],
                sigma=MAX_SIGMA * torch.sigmoid(p['sigma']), aff=torch.tanh(p['aff']) * AFF_SCALE * CFG['FIT_BOUND'])


def to_t(x_np):
    return torch.from_numpy(np.ascontiguousarray(x_np)).to(DEV).permute(0, 3, 1, 2).float()


def jpeg(x_t, q):
    out = []
    for im in (x_t.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8):
        import io
        b = io.BytesIO()
        Image.fromarray(im).save(b, 'JPEG', quality=q)
        out.append(np.asarray(Image.open(b)).astype(np.float32) / 255)
    return to_t(np.stack(out))


def apply_condition(cond, progs, seed):
    """Renders the boards of one test condition. Same seed -> same jitter and same shift parameters."""
    rng = np.random.default_rng(seed)
    parts = cond.split('+')
    style = next((p for p in parts if p in STYLES), 'noto')
    x = to_t(render_many(progs, style, rng))
    for p in parts:
        if p.startswith('inT'):
            nat = sample_nat(len(x), SEV[int(p[3:])], rng)
            with torch.no_grad():
                x = torch.cat([T_natural({k: v[i:i + 64] for k, v in nat.items()}, x[i:i + 64], 3, rb=shift_r(SEV[int(p[3:])]))
                               for i in range(0, len(x), 64)])
        elif p == 'outT3':
            B = len(x)
            cy, cx = rng.uniform(-0.6, 0.6, (2, B))
            ry, rx = rng.uniform(0.35, 0.6, (2, B))
            tt = lambda v: torch.tensor(v, dtype=torch.float32, device=DEV)[:, None, None]
            d = ((_yy[None] - tt(cy)) / tt(ry)) ** 2 + ((_xx[None] - tt(cx)) / tt(rx)) ** 2
            shadow = 1 - 0.45 * torch.sigmoid((1 - d) * 8)
            x = x * shadow[:, None]
            x = x + torch.tensor(rng.normal(0, 0.05, tuple(x.shape)), dtype=torch.float32, device=DEV)
            x = jpeg(x, 25)
    return x.clamp(0, 1)


if args.preview:                                                   # contact sheet of one board per condition
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    kn, ne, fa = make_split(0)
    pr, um = make_programs(np.random.default_rng(3), 2, kn, fa, 1.0)
    conds = ['clean', 'inT1', 'inT3', 'inT5', 'outT3', 'noto3d', 'twemoji', 'openmoji', 'twemoji+inT3']
    fig, ax = plt.subplots(2, len(conds) + 1, figsize=(3 * (len(conds) + 1), 6.4))
    for row in range(2):
        ax[row, 0].imshow(render_board(pr[row])); ax[row, 0].set_title('canonical render')
        for j, cd in enumerate(conds):
            ax[row, j + 1].imshow(apply_condition(cd, pr[row:row + 1], 11 + row)[0].permute(1, 2, 0).cpu().numpy())
            ax[row, j + 1].set_title(cd)
        for gy, gx in zip(*np.where(um[row])):
            for a_ in ax[row]:
                a_.add_patch(plt.Rectangle((gx * C, gy * C), C, C, fill=False, ec='cyan', lw=1.5))
    for a_ in ax.flat:
        a_.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'preview.png'), dpi=70)
    log('preview saved')
    sys.exit(0)


# ---- photo boards: each board sits in a 1600x1000 sheet framed by 4 ArUco markers whose ids also name the board
PH_W, PH_H, PH_SQ0, PH_BOARD, PH_MK = 1600, 1000, 300, 720, 90
PH_MK_POS = [(320, 20), (1190, 20), (1190, 890), (320, 890)]          # top-left corners of markers 0..3 (x, y)
PH_B0 = (PH_SQ0 + (1000 - PH_BOARD) // 2, (1000 - PH_BOARD) // 2)         # board top-left (x, y)


def aruco_dict():
    import cv2
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)


if args.make_photo_boards:
    import cv2
    kn, ne, fa = make_split(0)
    rng = np.random.default_rng(777)
    kinds = ['far'] * 16 + ['near'] * 16 + ['none'] * 8
    progs, unks = [], []
    for kd in kinds:
        pr, um = make_programs(rng, 1, kn, {'far': fa, 'near': ne}.get(kd), 0.0 if kd == 'none' else 1.0)
        progs.append(pr[0]); unks.append(um[0])
    progs, unks = np.stack(progs), np.stack(unks)
    imgs = render_many(progs, 'noto', np.random.default_rng(778))
    for b, im in enumerate(imgs):
        sheet = np.full((PH_H, PH_W, 3), 255, np.uint8)
        big = np.asarray(Image.fromarray((im * 255).astype(np.uint8)).resize((PH_BOARD, PH_BOARD), Image.LANCZOS))
        sheet[PH_B0[1]:PH_B0[1] + PH_BOARD, PH_B0[0]:PH_B0[0] + PH_BOARD] = big
        for k, (mx, my) in enumerate(PH_MK_POS):
            mk = cv2.aruco.generateImageMarker(aruco_dict(), 4 * b + k, PH_MK)
            sheet[my:my + PH_MK, mx:mx + PH_MK] = mk[..., None]
        cv2.putText(sheet, f'board {b:02d}', (40, 980), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 120, 120), 2)
        Image.fromarray(sheet).save(os.path.join(OUT, f'board_{b:02d}.png'))
    np.savez_compressed(os.path.join(OUT, 'boards.npz'), prog=progs, unk=unks, kind=np.array(kinds),
                        img=(imgs * 255).astype(np.uint8))
    log(f'wrote {len(imgs)} photo boards to {OUT}')
    sys.exit(0)

# =====================================================================================
# 3. CELL CLASSIFIER (empty + known emoji), trained on Noto 2D boards with mild allowed changes
# =====================================================================================
PAD = 4


def cells_of(x):
    """(B,3,H,W) -> (B*G*G, 3, C+2*PAD, C+2*PAD), row-major cell order."""
    xp = F.pad(x, (PAD,) * 4, mode='replicate')
    u = F.unfold(xp, C + 2 * PAD, stride=C)                         # (B, 3*K*K, G*G)
    B = x.shape[0]
    return u.transpose(1, 2).reshape(B * G * G, 3, C + 2 * PAD, C + 2 * PAD)


class CellNet(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        w = CFG['WIDTH']
        self.f = nn.Sequential(blk(3, w), nn.MaxPool2d(2), blk(w, 2 * w), nn.MaxPool2d(2), blk(2 * w, 4 * w),
                               nn.MaxPool2d(2), blk(4 * w, 8 * w), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(8 * w, n_cls)

    def forward(self, x, feats=False):
        h = self.f((x - 0.5) / 0.25)
        return (self.head(h), h) if feats else self.head(h)


def train_classifier(Xtr, Ytr, n_cls, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 7)
    net = CellNet(n_cls).to(DEV)
    steps = CFG['EPOCHS'] * max(1, len(Xtr) // CFG['BATCH_BOARDS'])
    opt = torch.optim.AdamW(net.parameters(), CFG['LR'], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, CFG['LR'], total_steps=steps)
    net.train()
    for it in range(steps):
        b = rng.choice(len(Xtr), CFG['BATCH_BOARDS'], replace=False)
        x = to_t(Xtr[b])
        with torch.no_grad():
            x = T_natural(sample_nat(len(b), CFG['TRAIN_AUG'], rng), x, 3, rb=shift_r(CFG['TRAIN_AUG'])).clamp(0, 1)
        loss = F.cross_entropy(net(cells_of(x)), torch.from_numpy(Ytr[b].reshape(-1)).to(DEV))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if it % 200 == 0 or it == steps - 1:
            log(f'  step {it}/{steps} loss {loss.item():.3f}')
    return net.eval()


@torch.no_grad()
def logits_feats(net, x, bs=32):
    L, Fe = [], []
    for i in range(0, len(x), bs):
        lo, fe = net(cells_of(x[i:i + bs]), feats=True)
        L.append(lo)
        Fe.append(F.normalize(fe, dim=1))
    n = len(x)
    return torch.cat(L).reshape(n, G, G, -1).cpu().numpy(), torch.cat(Fe).reshape(n, G, G, -1)


# =====================================================================================
# 4. FIT T PER BOARD, DISTANCES
# =====================================================================================
def pool_cells(d):
    return F.avg_pool2d(d, d.shape[-1] // G)[:, 0]                    # (B,1,h,h) -> (B,G,G)


def lum(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def lcn(x, s=3.0):
    m = gblur(x, s)
    d = x - m
    return d / torch.sqrt(gblur(d * d, s) + 1e-3)


def orient(x):
    g = gblur(x, 1.0)
    gx = F.pad(g[..., :, 1:] - g[..., :, :-1], (0, 1, 0, 0))
    gy = F.pad(g[..., 1:, :] - g[..., :-1, :], (0, 0, 0, 1))
    jxx, jxy, jyy = gblur(gx * gx, 1.5), gblur(gx * gy, 1.5), gblur(gy * gy, 1.5)
    tr = jxx + jyy + 1e-4
    return torch.cat([(jxx - jyy) / tr, 2 * jxy / tr], 1)


def leftover_l1(a, b, s=1.0):
    sc = a.shape[-1] / H                                              # s is in full-resolution pixels
    r = max(2, round(6 * sc))
    return pool_cells((gblur(a, s * sc, r) - gblur(b, s * sc, r)).abs().mean(1, keepdim=True))


def fit_T(r, x, fam, steps):
    """Robust per-board fit at 1/FIT_DOWN resolution (the parameters do not depend on resolution)."""
    if CFG['FIT_DOWN'] > 1:
        r, x = F.avg_pool2d(r, CFG['FIT_DOWN']), F.avg_pool2d(x, CFG['FIT_DOWN'])
    B = len(r)
    z = lambda *sh: torch.zeros(*sh, device=DEV)
    q = CFG['FIT_BLUR_START'] / MAX_SIGMA                             # inverse of nat_from_raw()'s sigmoid
    p = dict(lg=z(B, 3), off=z(B, 3), light=z(B, 5), sigma=torch.full((B,), math.log(q / (1 - q)), device=DEV), aff=z(B, 6))
    if fam == 0:
        return nat_from_raw(p)
    with torch.no_grad():                                             # moment-matched colour start
        p['lg'] = torch.log(x.std((2, 3)) / (r.std((2, 3)) + 1e-4) + 1e-4)
        p['off'] = x.mean((2, 3)) - 0.5 - p['lg'].exp() * (r.mean((2, 3)) - 0.5)
    for v in p.values():
        v.requires_grad_(True)
    opt = torch.optim.Adam(list(p.values()), lr=0.05)
    for it in range(steps):
        s = 2.0 if it < steps // 2 else 1.0
        c = leftover_l1(T_natural(nat_from_raw(p), r, fam), x, s)                 # (B,G,G)
        scale = (c.flatten(1).median(1).values.detach() * 3 + 1e-4)[:, None, None]
        loss = (scale ** 2 * (c / scale) ** 2 / (1 + (c / scale) ** 2)).mean((1, 2)).sum()   # Geman-McClure
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.detach() for k, v in nat_from_raw(p).items()}


@torch.no_grad()
def distances(adj, x):
    la, lx = lum(adj), lum(x)
    return {'L1': leftover_l1(adj, x),
            'LCN': pool_cells((gblur(lcn(la), 1.0) - gblur(lcn(lx), 1.0)).abs()),
            'ORIENT': pool_cells((orient(la) - orient(lx)).abs().sum(1, keepdim=True))}


def grid_to_prog(cls_grid, known):
    """classifier class grid (0 empty, j -> known[j-1]) -> pool-index program (-1 empty)."""
    kn = np.array([-1] + list(known))
    return kn[cls_grid]


def leftover_scores(x, cls_grids, known, fam, topk_cls=None, bs=32):
    """With several TRAIN_STYLES the renderer draws the prediction in each style (T fitted per style) and every
    cell keeps its smallest leftover: the renderer's vocabulary is the set of styles."""
    out = None
    for st in CFG['TRAIN_STYLES']:
        S = _leftover_one_style(x, cls_grids, known, fam, topk_cls, bs, st)
        out = S if out is None else {k: np.minimum(out[k], v) for k, v in S.items()}
    return out


def _leftover_one_style(x, cls_grids, known, fam, topk_cls, bs, style):
    """x (N,3,H,W). Returns {dist: (N,G,G)} for the top-1 render, and with topk_cls (N,G,G,K) also
    {dist|topK: min over the K candidate renders, T fitted on the top-1 render}."""
    N = len(x)
    S = {}
    for i0 in range(0, N, bs):
        sl = slice(i0, min(N, i0 + bs))
        r = to_t(np.stack([render_board(grid_to_prog(g, known), style) for g in cls_grids[sl]]))
        nat = fit_T(r, x[sl], fam, CFG['FIT_STEPS'])
        with torch.no_grad():
            d = distances(T_natural(nat, r, fam), x[sl])
            for k, v in d.items():
                S.setdefault(k, np.zeros((N, G, G)))[sl] = v.cpu().numpy()
            if topk_cls is not None:
                best = {k: v.cpu().numpy() for k, v in d.items()}
                for j in range(1, topk_cls.shape[-1]):
                    rj = to_t(np.stack([render_board(grid_to_prog(g, known), style) for g in topk_cls[sl, ..., j]]))
                    dj = distances(T_natural(nat, rj, fam), x[sl])
                    for k, v in dj.items():
                        best[k] = np.minimum(best[k], v.cpu().numpy())
                for k, v in best.items():
                    S.setdefault(f'{k}|top{topk_cls.shape[-1]}', np.zeros((N, G, G)))[sl] = v
    return S


# =====================================================================================
# 5. METRICS
# =====================================================================================
def fpr_at_95(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    return float(fpr[np.searchsorted(tpr, 0.95)])


def metrics(score, unk, obj):
    """score, unk, obj: (N,G,G). Cells scored: those holding an object (known or unknown)."""
    y, s = unk[obj], score[obj]
    wins = []
    for i in range(len(score)):
        m = obj[i]
        yi = unk[i][m]
        if 0 < yi.sum() < len(yi):
            wins.append(roc_auc_score(yi, score[i][m]))
    bs = np.array([score[i][obj[i]].max() for i in range(len(score))])
    bl = unk.any((1, 2))
    # alarm on a board if its most suspicious cell passes a threshold set for 5% false alarms on clean-of-unknown boards
    thr = np.quantile(bs[~bl], 0.95) if (~bl).sum() else np.inf
    return dict(win=float(np.mean(wins)), auroc=float(roc_auc_score(y, s)), aupr=float(average_precision_score(y, s)),
                fpr95=fpr_at_95(y, s), board_auroc=float(roc_auc_score(bl, bs)),
                board_miss5=float((bs[bl] <= thr).mean()))


# =====================================================================================
# 6. ONE SEED
# =====================================================================================
def patch_feats(x):
    """(B,3,H,W) -> (B,G,G,256): each cell's 16x16 window of LCN-normalised luminance (cell averaged 2x2), as the
    knitting patch model's 16x16 LCN windows."""
    l = F.avg_pool2d(lcn(lum(x)), 2)
    w = C // 2
    u = F.unfold(l, w, stride=w)                                       # (B, w*w, G*G)
    return u.transpose(1, 2).reshape(len(x), G, G, w * w)


@torch.no_grad()
def fit_patch_model(X):
    """PCA of the windows of all cells (empty holes included) of boards X (N,3,H,W): mean and top components."""
    f = torch.cat([patch_feats(X[i:i + 64]).reshape(-1, (C // 2) ** 2) for i in range(0, len(X), 64)])
    mu = f.mean(0)
    _, _, Vh = torch.linalg.svd(f - mu, full_matrices=False)
    return dict(mu=mu, V=Vh[:max(CFG['PATCH_K'])].T.contiguous())


@torch.no_grad()
def patch_scores(pm, x, tag):
    """reconstruction error of each cell's window with k components, for every k in PATCH_K"""
    out = {k: [] for k in CFG['PATCH_K']}
    for i in range(0, len(x), 64):
        f = patch_feats(x[i:i + 64]) - pm['mu']
        c = f @ pm['V']                                                 # coefficients, (b,G,G,Kmax)
        tot = (f ** 2).sum(-1)
        for k in CFG['PATCH_K']:
            out[k].append((tot - (c[..., :k] ** 2).sum(-1)) / f.shape[-1])
    return {f'{tag}{k}': torch.cat(v).cpu().numpy() for k, v in out.items()}


def base_scores(net, ref, x, pms=None):
    lo, fe = logits_feats(net, x)
    mx = lo.max(-1)
    S = {'maxlogit': -mx,
         'msp': -1 / np.exp(lo - mx[..., None]).sum(-1),
         'energy': -(mx + np.log(np.exp(lo - mx[..., None]).sum(-1)))}
    f = fe.reshape(-1, fe.shape[-1])
    kth = torch.cat([(f[i:i + 4096] @ ref.T).topk(CFG['KNN_K'], 1).values[:, -1] for i in range(0, len(f), 4096)])
    S['knn'] = -kth.reshape(fe.shape[:3]).cpu().numpy()
    for tag, pm in (pms or {}).items():
        S.update(patch_scores(pm, x, tag))
    return S, lo


def run_seed(seed):
    known, near, far = make_split(seed)
    log(f'device {DEV} | seed {seed}: {len(known)} known, {len(near)} near, {len(far)} far')
    log('  known', ''.join(POOL[i]['char'] for i in known))
    log('  near ', ''.join(POOL[i]['char'] for i in near))
    log('  far  ', ''.join(POOL[i]['char'] for i in far))
    assert not (set(known) & (set(near) | set(far))), 'leak: an unknown emoji is in the known list'
    rng = np.random.default_rng(seed)
    to_cls = {e: j + 1 for j, e in enumerate(known)}
    to_cls[-1] = 0
    lab = lambda pr: np.vectorize(lambda e: to_cls.get(int(e), -100))(pr)

    ptr, _ = make_programs(rng, CFG['N_TRAIN'], known, None, 0)
    Xtr = render_many(ptr, CFG['TRAIN_STYLES'] if len(CFG['TRAIN_STYLES']) > 1 else 'noto', rng)
    log(f'  rendered {len(Xtr)} training boards in {CFG["TRAIN_STYLES"]}')
    net = train_classifier(Xtr, lab(ptr), len(known) + 1, seed)

    # kNN reference: penultimate features of known object cells of (unshifted) training boards
    _, ftr = logits_feats(net, to_t(Xtr[:400]))
    ref = ftr[torch.from_numpy(ptr[:400] >= 0).to(DEV)]
    ref = ref[torch.randperm(len(ref), generator=torch.Generator().manual_seed(seed))[:CFG['KNN_REF']].to(DEV)]
    # patch-model baseline: PCA of cell windows of training boards, as rendered ('patch') and with the classifier's
    # training augmentation applied ('patchA', the analogue of the knitting patch model fitted on real photos)
    xp = to_t(Xtr[:CFG['PATCH_BOARDS']])
    with torch.no_grad():
        xa = torch.cat([T_natural(sample_nat(len(xp[i:i + 64]), CFG['TRAIN_AUG'], np.random.default_rng(seed + 9 + i)),
                                  xp[i:i + 64], 3, rb=shift_r(CFG['TRAIN_AUG'])).clamp(0, 1) for i in range(0, len(xp), 64)])
    pms = {'patch': fit_patch_model(xp), 'patchA': fit_patch_model(xa)}
    del Xtr, xp, xa

    # validation: clean known-only boards -> standardisation statistics for sums (no test data used)
    pva, _ = make_programs(np.random.default_rng(seed + 50), CFG['N_VAL'], known, None, 0)
    xva = apply_condition('clean', pva, seed + 51)
    Sva, lova = base_scores(net, ref, xva, pms)
    Sva.update(leftover_scores(xva, lova.argmax(-1), known, CFG['MAIN_FAMILY']))
    ov = pva >= 0
    ZS = {k: (float(v[ov].mean()), float(v[ov].std() + 1e-8)) for k, v in Sva.items()}
    z = lambda k, v: (v - ZS[k][0]) / ZS[k][1]
    torch.save(dict(net=net.state_dict(), n_cls=len(known) + 1, known=known, near=near, far=far, ZS=ZS,
                    ref=ref.half().cpu(), patch={t: {k: v.cpu() for k, v in pm.items()} for t, pm in pms.items()}, cfg=CFG),
               os.path.join(OUT, f'ckpt_seed{seed}.pt'))
    sdir = os.path.join(OUT, 'scores')
    os.makedirs(sdir, exist_ok=True)

    res = {}
    for kind, unk in (('near', near), ('far', far)):
        pte, unk_m = make_programs(np.random.default_rng(seed + (100 if kind == 'near' else 200)), CFG['N_TEST'],
                                   known, unk, CFG['POS_FRAC'])
        obj = pte >= 0
        true_cls = lab(pte)
        for cond in CFG['CONDITIONS']:
            x = apply_condition(cond, pte, seed * 1000 + 7)
            S, lo = base_scores(net, ref, x, pms)
            cls = lo.argmax(-1)
            known_obj = obj & ~unk_m
            acc = float((cls[known_obj] == true_cls[known_obj]).mean())
            topk = np.argsort(-lo, -1)[..., :CFG['TOPK']]
            S.update(leftover_scores(x, cls, known, CFG['MAIN_FAMILY'], topk_cls=topk))
            if CFG['ORACLE']:
                ora = np.where(known_obj, true_cls, cls)
                S.update({f'{k}|oracle': v for k, v in leftover_scores(x, ora, known, CFG['MAIN_FAMILY']).items()})
            if cond in CFG['SWEEP_CONDITIONS']:
                for fam in CFG['FAMILIES']:
                    if fam != CFG['MAIN_FAMILY']:
                        S.update({f'{k}|fam{fam}': v for k, v in leftover_scores(x, cls, known, fam).items()})
            for d in ('L1', 'LCN', 'ORIENT'):
                for b in ('maxlogit', 'knn'):
                    S[f'{b}+{d}'] = z(b, S[b]) + z(d, S[d])
                if CFG['ORACLE']:
                    S[f'maxlogit+{d}|oracle'] = z('maxlogit', S['maxlogit']) + z(d, S[f'{d}|oracle'])
            # combinations with the patch model (the bar: the best combination without the leftover)
            pk = CFG['PATCH_MAIN']
            S['maxlogit+knn'] = z('maxlogit', S['maxlogit']) + z('knn', S['knn'])
            for t in ('patch', 'patchA'):
                S[f'maxlogit+{t}{pk}'] = z('maxlogit', S['maxlogit']) + z(f'{t}{pk}', S[f'{t}{pk}'])
                for d in ('L1', 'ORIENT'):
                    S[f'maxlogit+{t}{pk}+{d}'] = S[f'maxlogit+{t}{pk}'] + z(d, S[d])
                    S[f'{t}{pk}+{d}'] = z(f'{t}{pk}', S[f'{t}{pk}']) + z(d, S[d])
            r = {k: metrics(v, unk_m, obj) for k, v in S.items()}
            r['_acc'] = acc
            if CFG['SAVE_SCORES']:                                     # raw per-cell scores for offline analysis
                keep = ('maxlogit', 'msp', 'energy', 'knn', 'L1', 'LCN', 'ORIENT', 'L1|oracle', 'ORIENT|oracle',
                        *[f'{t}{k}' for t in ('patch', 'patchA') for k in CFG['PATCH_K']])
                extra = {}
                if seed == CFG['SEEDS'][0]:
                    extra['img'] = (x[:CFG['N_SAVE_IMG']].clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                np.savez_compressed(os.path.join(sdir, f'seed{seed}_{kind}_{cond}.npz'), unk=unk_m, obj=obj, prog=pte,
                                    cls=cls, true_cls=true_cls, **{k: S[k].astype(np.float32) for k in keep if k in S},
                                    **extra)
            res[f'{kind}/{cond}'] = r
            log(f'  {kind:4s} {cond:13s} acc {acc:.3f} | WIN maxlogit {r["maxlogit"]["win"]:.3f} knn {r["knn"]["win"]:.3f} '
                f'L1 {r["L1"]["win"]:.3f} ml+L1 {r["maxlogit+L1"]["win"]:.3f} | '
                f'patch {r[f"patch{pk}"]["win"]:.3f} ml+patch {r[f"maxlogit+patch{pk}"]["win"]:.3f} '
                f'ml+patch+ORI {r[f"maxlogit+patch{pk}+ORIENT"]["win"]:.3f}')
            if CFG['FIGURE'] and seed == CFG['SEEDS'][0] and cond in ('inT3', 'twemoji') and kind == 'far':
                figure(x, cls, known, S, unk_m, obj, f'example_{kind}_{cond}.png')
    return res


def figure(x, cls, known, S, unk_m, obj, name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    i = int(np.argmax(unk_m.sum((1, 2))))
    r = to_t(render_board(grid_to_prog(cls[i], known))[None])
    nat = fit_T(r, x[i:i + 1], CFG['MAIN_FAMILY'], CFG['FIT_STEPS'])
    with torch.no_grad():
        adj = T_natural(nat, r, CFG['MAIN_FAMILY']).clamp(0, 1)
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.6))
    show = lambda t: t[0].permute(1, 2, 0).cpu().numpy()
    for a_, im, t in zip(ax[:3], [x[i:i + 1], r, adj], ['test board', 'render of prediction', 'render after fitted T']):
        a_.imshow(show(im)); a_.set_title(t)
    for a_, k, t in zip(ax[3:], ['maxlogit', 'L1'], ['max logit (higher = unknown)', 'leftover L1 (ours)']):
        m = np.where(obj[i], S[k][i], np.nan)
        a_.imshow(m, cmap='magma'); a_.set_title(t)
    for a_ in ax:
        for gy, gx in zip(*np.where(unk_m[i])):
            sc = C if a_ in ax[:3] else 1
            off = 0 if a_ in ax[:3] else -0.5
            a_.add_patch(plt.Rectangle((gx * sc + off, gy * sc + off), sc, sc, fill=False, ec='cyan', lw=2))
        a_.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=90)
    plt.close()



# =====================================================================================
# 6b. REAL PHOTOS of the boards from --make-photo-boards, scored with a saved classifier (seed 0)
# =====================================================================================
def rectify(path):
    """photo -> (board id, (H,H,3) float board) via the 4 markers; None if the markers are not found."""
    import cv2
    im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    det = cv2.aruco.ArucoDetector(aruco_dict(), cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY))
    if ids is None:
        return None
    ids = ids.ravel()
    b = np.bincount(ids // 4).argmax()
    src, dst = [], []
    for c, i in zip(corners, ids):
        if i // 4 != b:
            continue
        mx, my = PH_MK_POS[i % 4]
        src += list(c.reshape(4, 2))
        dst += [(mx, my), (mx + PH_MK, my), (mx + PH_MK, my + PH_MK), (mx, my + PH_MK)]
    if len(src) < 8:                                                  # need at least 2 markers
        return None
    Hm, _ = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 5.0)
    sheet = cv2.warpPerspective(im, Hm, (PH_W, PH_H), flags=cv2.INTER_AREA)
    crop = sheet[PH_B0[1]:PH_B0[1] + PH_BOARD, PH_B0[0]:PH_B0[0] + PH_BOARD]
    return int(b), cv2.resize(crop, (H, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


if args.photos:
    ck = torch.load(os.path.join(args.ckpt, 'ckpt_seed0.pt'), map_location=DEV, weights_only=False)
    for k in ('FIT_BOUND', 'WIDTH', 'TRAIN_STYLES', 'SPLIT'):
        assert ck['cfg'][k] == CFG[k], f'--config must match the checkpoint run: {k} {ck["cfg"][k]} vs {CFG[k]}'
    assert ck['cfg'].get('FIT_BLUR_START') == CFG['FIT_BLUR_START'], 'checkpoint made before the blur fix: its ZS do not match'
    known = ck['known']
    assert list(known) == list(make_split(0)[0])
    net = CellNet(ck['n_cls']).to(DEV)
    net.load_state_dict(ck['net'])
    net.eval()
    ref, ZS = ck['ref'].float().to(DEV), ck['ZS']
    z = lambda k, v: (v - ZS[k][0]) / ZS[k][1]
    BD = np.load(os.path.join(args.boards, 'boards.npz'))
    to_cls = {e: j + 1 for j, e in enumerate(known)}
    to_cls[-1] = 0
    files = sorted(f for f in os.listdir(args.photos) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    got, xs, bad = [], [], []
    os.makedirs(os.path.join(OUT, 'rectified'), exist_ok=True)
    for f in files:
        r = rectify(os.path.join(args.photos, f))
        if r is None:
            bad.append(f)
            continue
        got.append(r[0]); xs.append(r[1])
        Image.fromarray((r[1] * 255).astype(np.uint8)).save(os.path.join(OUT, 'rectified', f'{os.path.splitext(f)[0]}_b{r[0]:02d}.png'))
    log(f'{len(files)} photos, {len(got)} rectified, markers not found in: {bad}')
    bid = np.array(got)
    prog, unk_all, kind = BD['prog'][bid], BD['unk'][bid], BD['kind'][bid]
    obj = prog >= 0
    true_cls = np.vectorize(lambda e: to_cls.get(int(e), -100))(prog)
    res = {}
    for cond, X in (('digital', BD['img'][bid].astype(np.float32) / 255), ('photo', np.stack(xs))):
        x = to_t(X)
        S, lo = base_scores(net, ref, x)
        cls = lo.argmax(-1)
        kmask = obj & ~unk_all
        acc = float((cls[kmask] == true_cls[kmask]).mean())
        S.update(leftover_scores(x, cls, known, CFG['MAIN_FAMILY']))
        ora = np.where(kmask, true_cls, cls)
        S.update({f'{k}|oracle': v for k, v in leftover_scores(x, ora, known, CFG['MAIN_FAMILY']).items()})
        for d in ('L1', 'LCN', 'ORIENT'):
            for b in ('maxlogit', 'knn'):
                S[f'{b}+{d}'] = z(b, S[b]) + z(d, S[d])
        np.savez_compressed(os.path.join(OUT, f'scores_{cond}.npz'), board=bid, unk=unk_all, obj=obj, kind=kind, cls=cls,
                            true_cls=true_cls, **{k: v.astype(np.float32) for k, v in S.items()})
        for kd in ('far', 'near'):
            sel = (kind == kd) | (kind == 'none')
            r = {k: metrics(v[sel], unk_all[sel], obj[sel]) for k, v in S.items()}
            r['_acc'] = acc
            res[f'{kd}/{cond}'] = r
            log(f'{kd:4s} {cond:8s} acc {acc:.3f} n={sel.sum()} | WIN ml {r["maxlogit"]["win"]:.3f} knn {r["knn"]["win"]:.3f} '
                f'ORI {r["ORIENT"]["win"]:.3f} ml+L1 {r["maxlogit+L1"]["win"]:.3f} ml+ORI {r["maxlogit+ORIENT"]["win"]:.3f} | '
                f'board_auroc ml {r["maxlogit"]["board_auroc"]:.3f} ml+ORI {r["maxlogit+ORIENT"]["board_auroc"]:.3f}')
        if cond == 'photo':
            for kd in ('far', 'near'):
                sel = np.where(kind == kd)[0]
                if len(sel):
                    figure(x[sel], cls[sel], known, {k: v[sel] for k, v in S.items()}, unk_all[sel], obj[sel],
                           f'example_photo_{kd}.png')
    json.dump(res, open(os.path.join(OUT, 'photo_results.json'), 'w'), indent=0)
    log('done')
    sys.exit(0)

# =====================================================================================
# 7. ALL SEEDS + SUMMARY
# =====================================================================================
ALL = {}
rpath = os.path.join(OUT, 'results.json')
if os.path.exists(rpath):
    ALL = {int(k): v for k, v in json.load(open(rpath)).items()}
for sd in CFG['SEEDS']:
    if sd in ALL:
        log(f'seed {sd}: already done, reusing')
        continue
    ALL[sd] = run_seed(sd)
    json.dump(ALL, open(rpath, 'w'), indent=0)


def ms(key, score, metric):
    v = [ALL[s][key][score][metric] for s in CFG['SEEDS'] if score in ALL[s].get(key, {})]
    return f'{np.mean(v):.3f}±{np.std(v):.3f}' if v else '   -   '


lines = []
P = lines.append
for kind in ('far', 'near'):
    P(f'\n=== PRIMARY: WIN ({kind} unknowns), mean±std over seeds {CFG["SEEDS"]} ===')
    cols = ['maxlogit', 'knn', 'energy', 'L1', 'maxlogit+L1', 'knn+L1', 'L1|top3', 'maxlogit+L1|oracle']
    P(f'{"condition":14s} {"acc":>6s} ' + ' '.join(f'{c:>18s}' for c in cols))
    for cond in CFG['CONDITIONS']:
        key = f'{kind}/{cond}'
        acc = np.mean([ALL[s][key]['_acc'] for s in CFG['SEEDS']])
        P(f'{cond:14s} {acc:6.3f} ' + ' '.join(f'{ms(key, c, "win"):>18s}' for c in cols))
    for metric in ('auroc', 'fpr95', 'board_auroc', 'board_miss5'):
        P(f'\n--- {metric} ({kind}) ---')
        cols2 = ['maxlogit', 'knn', 'L1', 'LCN', 'ORIENT', 'maxlogit+L1', 'maxlogit+LCN', 'maxlogit+ORIENT']
        P(f'{"condition":14s} ' + ' '.join(f'{c:>16s}' for c in cols2))
        for cond in CFG['CONDITIONS']:
            P(f'{cond:14s} ' + ' '.join(f'{ms(f"{kind}/{cond}", c, metric):>16s}' for c in cols2))
    P(f'\n--- WIN by distance ({kind}) ---')
    cols3 = ['L1', 'LCN', 'ORIENT', 'maxlogit+L1', 'maxlogit+LCN', 'maxlogit+ORIENT', 'knn+LCN']
    P(f'{"condition":14s} ' + ' '.join(f'{c:>16s}' for c in cols3))
    for cond in CFG['CONDITIONS']:
        P(f'{cond:14s} ' + ' '.join(f'{ms(f"{kind}/{cond}", c, "win"):>16s}' for c in cols3))
    pk = CFG['PATCH_MAIN']
    P(f'\n--- patch model ({kind}), WIN: is the leftover worth adding to max logit + patch model? ---')
    cols4 = ['maxlogit', 'knn', f'patch{pk}', f'patchA{pk}', 'maxlogit+knn', f'maxlogit+patch{pk}', f'maxlogit+patch{pk}+L1',
             f'maxlogit+patch{pk}+ORIENT', f'maxlogit+patchA{pk}', f'maxlogit+patchA{pk}+ORIENT']
    P(f'{"condition":14s} ' + ' '.join(f'{c:>20s}' for c in cols4))
    for cond in CFG['CONDITIONS']:
        P(f'{cond:14s} ' + ' '.join(f'{ms(f"{kind}/{cond}", c, "win"):>20s}' for c in cols4))
    P(f'--- patch capacity sweep ({kind}), WIN of the patch model alone (synthetic / augmented) ---')
    P(f'{"condition":14s} ' + ' '.join(f'{"k=" + str(k):>14s}' for k in CFG['PATCH_K']))
    for cond in CFG['CONDITIONS']:
        P(f'{cond:14s} ' + ' '.join(f'{ms(f"{kind}/{cond}", f"patch{k}", "win")[:5]}/{ms(f"{kind}/{cond}", f"patchA{k}", "win")[:5]:>8s}'
                                    for k in CFG['PATCH_K']))
    P(f'\n--- family sweep, WIN of L1 ({kind}); family {CFG["MAIN_FAMILY"]} is the main one ---')
    P(f'{"condition":14s} ' + ' '.join(f'{"fam" + str(f):>14s}' for f in CFG['FAMILIES']))
    for cond in CFG['SWEEP_CONDITIONS']:
        key = f'{kind}/{cond}'
        P(f'{cond:14s} ' + ' '.join(f'{ms(key, "L1" if f == CFG["MAIN_FAMILY"] else f"L1|fam{f}", "win"):>14s}'
                                    for f in CFG['FAMILIES']))
txt = '\n'.join(lines)
open(os.path.join(OUT, 'summary.txt'), 'w').write(txt)
log(txt)
log('done')
