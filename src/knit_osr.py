# =====================================================================================
#  Open set recognition under domain shift for inverse knitting  (Kaggle, PyTorch, GPU)
#
#  Pipeline
#    1. Load the Neural Inverse Knitting dataset (synthetic renders, real photos, label grids)
#    2. Train a predictor (photo -> 20x20 grid over KNOWN stitch types). Held-out types and
#       their 5x5 neighbourhood never contribute to the loss.
#    3. Optional (setting B): train a real -> synthetic refiner on paired photos/renders
#    4. Patch-copy renderer built from synthetic renders that never contain held-out types
#    5. For every evaluation photo: predicted grid -> render -> fit allowed changes T ->
#       leftover per stitch (several distances) -> optional search over alternatives
#    6. Baselines from the same predictor: max logit, MSP, energy. Combinations.
#    7. Metrics per stitch and per photo, sweep over T families, H score with a threshold
#       taken from a calibration set, figures and JSON/CSV results in /kaggle/working
#
#  Version 2 changes (after run 1)
#    * WITHIN-PHOTO metrics: unknown stitches are compared only with known stitches of the
#      same photo, so a score cannot win just by being high on whole "difficult" photos
#    * every table is also reported on FRONT-VIEW photos only (back views are absent from
#      the synthetic training data)
#    * family 5 = family 4 + a monotone tone curve (lets black render holes become grey)
#    * search, LPIPS and per-type calibration removed from the defaults (they hurt in run 1)
#    * the example figure now shows exactly what was scored
#
#  Version 3 changes (after the setting B run)
#    * STRICT pattern-level split. Real photos come in families (front/back of one fabric,
#      several crops of one design) and synthetic renders share those designs. Evaluation
#      patterns (every design containing a held-out stitch + a random 20% of the others)
#      are now removed from predictor training, from the renderer's patch library and, in
#      setting B, from the real training/validation photos. Settings A and B use the same
#      evaluation photos, so they can be compared directly.
#    * Combination that uses max logit for "which photo" and our leftover only for "where in
#      the photo": maxlogit + per-photo normalised leftover (suffix |pn). No tuning needed.
#    * Weight sensitivity table for the combination. It is computed on the test photos and is
#      an analysis only: the weight cannot be tuned without unknown examples.
#
#  Version 4: SELF-TRAINING EXPERIMENT (section 13, setting A with STRICT_SPLIT only)
#    Step 1, gate check: at the same keep rate, does the leftover pick cleaner pseudo-labels than
#            confidence? (true labels are used only to MEASURE this, never to choose anything)
#    Step 2, self-training: the designs containing held-out stitches are split in half.
#            Unlabelled pool U = real photos of the training/validation designs + half A
#            (so U contains unknown stitches, as in real open-set adaptation).
#            Test set T = half B + the other evaluation designs.
#            Each round: predict U -> gate keeps the best ST_KEEP of stitches as pseudo-labels ->
#            fine-tune on synthetic + kept real stitches -> evaluate on T.
#            Gates compared: confidence (standard), leftover (ours), combined, true labels (upper bound).
#
#  Version 5: self-training made more rigorous
#    * per-type selection (suffix _pt): the best ST_KEEP of stitches is kept WITHIN each predicted
#      stitch type, so the pseudo-labels are not almost all plain knit
#    * stronger baseline: consistency_pt keeps a label only if the prediction agrees across
#      ST_CONS_AUG mildly augmented copies of the photo
#    * several keep rates (ST_KEEPS) and several seeds (ST_SEEDS). Each seed retrains the base
#      predictor and redraws the half A / half B split, then the summary reports mean and std
#    * RUN_MAIN=False skips the main evaluation (already done in earlier runs) to save time
#    * environment overrides KNIT_HELD (e.g. "T,M") and KNIT_SEEDS (e.g. "0,1,2")
#
#  Version 6: robust long runs
#    * RESUME: trained predictors (predictor.pt, base_seed*.pt) and every finished self-training run
#      (st_progress.json) are saved in /kaggle/working. Re-running the script skips everything already
#      done. Files from a previous Kaggle version attached as an input are found and reused too.
#    * every log line is also written to /kaggle/working/run_log.txt (readable even if the browser
#      output freezes) and shows RAM and GPU memory
#    * memory is freed after every run
#    * RECOMMENDED for runs over ~1 hour: "Save Version" -> "Save & Run All (Commit)". It runs in the
#      background without the browser, up to 12 hours, and keeps /kaggle/working as the output.
#
#  Version 7: repository support
#    * KNIT_CONFIG=<file.json> overrides any CFG entry (the repo's run.py and configs/ use this)
#    * every run writes run_config.json (final CFG, library versions, git commit if known)
#    * CHECKPOINT_SEEDS: train and save base predictors for extra seeds, without any evaluation
#    * DETERMINISTIC: optional deterministic cuDNN (slower; GPU results can still differ slightly)
#
#  Version 8: two new scores (section 11b, RUN_BKS / RUN_LR, inside the main evaluation)
#    * BEST-KNOWN SEARCH (RUN_BKS). The flagged cells (highest leftover, BKS_FRAC per photo) each try the
#      predictor's other top-BKS_K stitch types. Only the changed cell and its 8 neighbours are re-rendered
#      (deterministic patch choice, so nothing else moves). A swap is kept if it lowers the summed 3x3
#      leftover by more than the relative margin. Swaps are applied greedily (best first, at least 3
#      cells apart), BKS_PASSES times, with the allowed changes T held fixed; T is refitted once at the
#      end (BKS_REFIT). Reports the leftover after search and the predictor accuracy before and after
#      (fixed, broken, and how many unknown stitches were "explained away") for every margin.
#    * LIKELIHOOD-RATIO SCORE (RUN_LR). Alternative hypothesis = a generic patch model of limited
#      capacity: PCA with LR_DIMS components, fitted on 16x16 feature windows (LCN or orientation) of
#      LR_SOURCE images ('synthetic' renders of training designs, or 'real' unlabelled photos of
#      training designs). alt = reconstruction error of the photo window. Score = leftover - alt.
#      Hard-to-render stitches (eyelets) should be hard for both, so the difference stays small.
#    * PER_CLASS_NORM: every new score is also standardised within each predicted stitch type
#      (median/MAD over the unlabelled evaluation photos, suffix |pc). No labels are used.
#
#  Version 9: after the search / likelihood-ratio run
#    * the PCA patch model alone ("alt") was the strongest localiser, so it is now treated as a score of
#      its own: LR_SOURCE may be a list (synthetic keys 'alt<d>', real keys 'altR<d>'), LR_DIFF turns the
#      differences off, LR_SUMS adds leftover + alt and max logit + leftover + alt (equal weights, each
#      standardised with pool statistics), and max logit + alt is always reported
#    * a short PRIMARY table with the comparisons fixed in advance is printed before the long table
#    * SAVE_SCORES: per-stitch scores, labels and front-view flags saved to scores_11b.npz, so new
#      combinations can be computed without rerunning
#
#  How to run on Kaggle
#    * Add the dataset: upload dataset.zip as a Kaggle Dataset (Kaggle unzips it) or attach it.
#      The script searches /kaggle/input for a folder holding  rendering/  instruction/  real/
#      and falls back to extracting the needed parts of any dataset.zip it finds.
#    * Accelerator: GPU (T4 or P100).  Internet ON if you want ImageNet weights and LPIPS.
#    * Edit CFG below, then run all.  A full run (40 epochs + evaluation) takes roughly
#      30 to 60 minutes on a T4.  Set QUICK=True first for a 5 minute smoke test.
# =====================================================================================
import os, sys, json, time, math, zipfile, random, subprocess
import numpy as np
from PIL import Image

CFG = dict(
    QUICK=False,                  # True = tiny run to check that everything works
    DATA_ROOT=None,               # set to the folder containing rendering/ instruction/ real/ to skip search
    WORK='/kaggle/working',
    HELD=['XR+', 'XR-', 'XL+', 'XL-'],   # held-out (unknown) group. Alternative: ['M']
    SETTING='A',                  # 'A' = synthetic only, real photos are test only
                                  # 'B' = also use real photos of KNOWN stitches (train/val splits)
    USE_REFINER=False,            # setting B only: real -> synthetic image translator
    INPUT_LCN=True,               # add a local contrast normalised input channel
    PRETRAINED=True,              # ImageNet weights for ResNet18 (needs internet)
    EPOCHS=40, BATCH=32, LR=1e-3, WD=1e-4,
    REAL_FRAC=0.25,               # setting B: fraction of each batch taken from real photos
    T_FAMILIES=[0, 1, 2, 3, 4, 5],  # 0 none, 1 colour, 2 +light+blur, 3 +affine, 4 +displacement, 5 = 4 + tone curve
    MAIN_FAMILY=4,
    FIT_STEPS=150,
    SEARCH=['none'],              # 'none', 'top3', 'all'. Search hurt in run 1, so it is off by default
    FLAG_FRAC=0.25,
    USE_LPIPS=False,              # LPIPS was the worst distance in run 1
    ORACLE=False,                 # also score with true labels on known stitches (ceiling). Done in v3 runs
    RUN_SWEEP=False,              # family sweep. Done in v3 runs; off to save time for self-training
    MAX_POS=400, NEG_PER_POS=1.0,
    N_CALIB=150,
    SEED=0,
    STRICT_SPLIT=True,            # pattern-level split (see version 3 notes). False = old behaviour
    NEG_PATTERN_FRAC=0.2,         # share of designs without held-out stitches kept for evaluation
    VAL_PATTERN_FRAC=0.1,         # setting B: share of the remaining designs used as real validation
    COMBO_WEIGHTS=[0.25, 0.5, 1, 2, 4],
    RUN_MAIN=False,               # sections 10 to 12 (main evaluation, figure). Done in earlier runs
    RESUME=True,                  # reuse saved models and finished self-training runs (see version 6 notes)
    RUN_SELFTRAIN=True,           # section 13 (needs SETTING='A' and STRICT_SPLIT=True)
    ST_GATES=['confidence', 'confidence_pt', 'consistency_pt', 'combined_pt', 'combined_lcn_pt'],
    ST_SEEDS=[0, 1, 2],
    ST_KEEPS=[0.2, 0.4],
    ST_CONS_AUG=4,                # augmented copies for the consistency baseline
    ST_FRONT_ONLY=True,           # adapt on front-view photos only (back views give badly wrong pseudo-labels)
    ST_TRUE_LABELS=True,          # also run the upper bound that uses true labels of known stitches in U
    ST_ROUNDS=3, ST_STEPS=1500, ST_LR=3e-4,
    ST_DIST='ORIENT',             # leftover distance used by the gate (best within-photo distance so far)
    ST_FAMILY=1,                  # allowed changes for the gate: colour only (best for ORIENT, and fast)
    CHECKPOINT_SEEDS=[],          # section 14: extra seeds whose base predictor is trained and saved only
    DETERMINISTIC=False,
    # version 8, section 11b (runs inside the main evaluation, so RUN_MAIN must be True)
    RUN_BKS=False,                # best-known search
    BKS_K=3,                      # alternatives = predictor's top BKS_K types (13 = all known types)
    BKS_MARGINS=[0.0, 0.1, 0.25], # relative drop in 3x3 leftover needed to accept a swap
    BKS_PASSES=2,
    BKS_FRAC=0.25,                # share of cells per photo that are searched (highest leftover)
    BKS_DIST='LCN',               # leftover used to decide swaps
    BKS_REFIT=True,               # refit T once on the corrected render
    RUN_LR=False,                 # likelihood-ratio score against a limited-capacity patch model
    LR_SOURCE='synthetic',        # 'synthetic' (stays in setting A) or 'real' (unlabelled real photos of training designs)
    LR_DIMS=[8, 32],              # PCA components = capacity of the alternative
    LR_DISTS=['LCN', 'ORIENT'],
    PER_CLASS_NORM=True,
    LR_DIFF=True,                 # version 9: leftover - alt (the likelihood ratio). Off when it is not needed
    LR_SUMS=False,                # version 9: leftover + alt and max logit + leftover + alt
    SAVE_SCORES=True,             # version 9: save section 11b per-stitch scores to scores_11b.npz
)
if os.environ.get('KNIT_CONFIG'):
    _over = json.load(open(os.environ['KNIT_CONFIG']))
    _bad = [k for k in _over if k not in CFG]
    if _bad:
        raise KeyError(f'unknown config keys in {os.environ["KNIT_CONFIG"]}: {_bad}')
    CFG.update(_over)
# environment overrides (handy for local testing)
CFG['QUICK'] = os.environ.get('KNIT_QUICK', str(CFG['QUICK'])) in ('1', 'True', 'true')
CFG['DATA_ROOT'] = os.environ.get('KNIT_DATA', CFG['DATA_ROOT'])
CFG['WORK'] = os.environ.get('KNIT_WORK', CFG['WORK'])
CFG['SETTING'] = os.environ.get('KNIT_SETTING', CFG['SETTING'])
if CFG['QUICK']:
    CFG.update(EPOCHS=1, MAX_POS=24, N_CALIB=16, FIT_STEPS=20, T_FAMILIES=[0, 5], USE_LPIPS=False,
               ST_ROUNDS=1, ST_STEPS=10, ST_SEEDS=[0, 1], ST_KEEPS=[0.2])
if os.environ.get('KNIT_HELD'):
    CFG['HELD'] = os.environ['KNIT_HELD'].split(',')
if os.environ.get('KNIT_SEEDS'):
    CFG['ST_SEEDS'] = [int(v) for v in os.environ['KNIT_SEEDS'].split(',')]

import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from scipy.ndimage import binary_dilation
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(CFG['SEED']); np.random.seed(CFG['SEED']); random.seed(CFG['SEED'])
RNG = np.random.default_rng(CFG['SEED'])
os.makedirs(CFG['WORK'], exist_ok=True)
T0 = time.time()
import gc
def mem_str():
    try:
        import psutil
        ram = psutil.Process().memory_info().rss / 1e9
    except Exception:
        ram = float('nan')
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6      # kB -> GB on Linux
    except Exception:
        peak = float('nan')
    gpu = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    gpu_peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    return f'RAM {ram:.1f} GB (peak {peak:.1f}), GPU {gpu:.1f} GB (peak {gpu_peak:.1f})'


def log(*a):
    msg = f'[{time.time() - T0:7.0f}s] ' + ' '.join(str(x) for x in a)
    print(msg, flush=True)
    try:
        with open(os.path.join(CFG['WORK'], 'run_log.txt'), 'a') as f_:
            f_.write(msg + '\n')
    except Exception:
        pass


def find_saved(name):
    """A saved file in /kaggle/working, or in an attached input (e.g. a previous version's output)."""
    p_ = os.path.join(CFG['WORK'], name)
    if os.path.exists(p_):
        return p_
    if os.path.isdir('/kaggle/input'):
        for dp, dn, fn in os.walk('/kaggle/input'):
            if name in fn:
                return os.path.join(dp, name)
    return None


def write_json(obj, name):
    tmp = os.path.join(CFG['WORK'], name + '.tmp')
    json.dump(obj, open(tmp, 'w'), indent=1)
    os.replace(tmp, os.path.join(CFG['WORK'], name))
log('device', DEV, 'torch', torch.__version__)
if CFG['DETERMINISTIC']:
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
try:
    import sklearn, scipy
    _versions = dict(python=sys.version.split()[0], torch=torch.__version__, torchvision=torchvision.__version__,
                     numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)
except Exception:
    _versions = {}
json.dump(dict(cfg=CFG, versions=_versions, device=DEV, git_commit=os.environ.get('KNIT_GIT_SHA', 'unknown'),
               config_file=os.environ.get('KNIT_CONFIG')),
          open(os.path.join(CFG['WORK'], 'run_config.json'), 'w'), indent=1, default=str)

# =====================================================================================
# 1. DATA
# =====================================================================================
NAMES = ['K', 'P', 'T', 'M', 'FR1', 'FR2', 'FL1', 'FL2', 'BR1', 'BR2', 'BL1', 'BL2',
         'XR+', 'XR-', 'XL+', 'XL-', 'S']
HELD = [NAMES.index(n) for n in CFG['HELD']]
KNOWN = [k for k in range(17) if k not in HELD]
NK = len(KNOWN)
TO_KNOWN = np.full(17, -100, np.int64)
TO_KNOWN[KNOWN] = np.arange(NK)


def find_root():
    if CFG['DATA_ROOT']:
        return CFG['DATA_ROOT']
    for base in ['/kaggle/input', CFG['WORK']]:
        for dp, dn, fn in os.walk(base):
            if 'rendering' in dn and 'instruction' in dn and 'real' in dn:
                return dp
    for dp, dn, fn in os.walk('/kaggle/input'):
        for f in fn:
            if f.endswith('.zip'):
                out = os.path.join(CFG['WORK'], 'data')
                log('extracting needed parts of', f)
                z = zipfile.ZipFile(os.path.join(dp, f))
                keep = ('dataset/rendering/', 'dataset/real/160x160/rgb/')
                for m in z.namelist():
                    if m.endswith('/'):
                        continue
                    if m.startswith(keep) or (m.startswith('dataset/instruction/') and m.count('/') == 2) \
                            or (m.count('/') == 1 and m.endswith('.txt')):
                        z.extract(m, out)
                return os.path.join(out, 'dataset')
    raise FileNotFoundError('Could not find the dataset. Set CFG["DATA_ROOT"].')


D = find_root()
log('data root', D)
split = lambda s: open(f'{D}/{s}.txt').read().split()
lab = lambda n: np.array(Image.open(f'{D}/instruction/{n}.png')).astype(np.int64)
gray = lambda p: np.asarray(Image.open(p).convert('L'))

import re
from concurrent.futures import ThreadPoolExecutor
_POOL = ThreadPoolExecutor(32)          # Kaggle's input disk is slow for many small files: read with threads
load_many = lambda fn, items: list(_POOL.map(fn, items))
INNER = np.zeros((20, 20), bool); INNER[1:19, 1:19] = True
has_held = lambda y: np.isin(y[INNER], HELD).any()


def pattern_id(n):
    """Design name shared by all crops and both sides of one fabric, e.g. Cable1_004_0_12_back -> Cable1_004."""
    m = re.match(r'(.+?)_(\d+)_(\d+)(_b)?(_front|_back)?$', n)
    return m.group(1) if m else n


log('loading real photos')
_inst = set(f[:-4] for f in os.listdir(f'{D}/instruction') if f.endswith('.png'))
real_all = sorted(f[:-4] for f in os.listdir(f'{D}/real/160x160/rgb') if f[:-4] in _inst)
REAL_X = dict(zip(real_all, load_many(lambda n: gray(f'{D}/real/160x160/rgb/{n}.jpg'), real_all)))
REAL_Y = dict(zip(real_all, load_many(lab, real_all)))

if CFG['STRICT_SPLIT']:
    _rng = np.random.default_rng(CFG['SEED'] + 100)
    pats = sorted(set(pattern_id(n) for n in real_all))
    pos_pats = set(pattern_id(n) for n in real_all if np.isin(REAL_Y[n], HELD).any())
    others = [p for p in pats if p not in pos_pats]; _rng.shuffle(others)
    n_neg = int(round(len(others) * CFG['NEG_PATTERN_FRAC'])); n_val = int(round(len(others) * CFG['VAL_PATTERN_FRAC']))
    neg_pats = set(others[:n_neg]); val_pats = set(others[n_neg:n_neg + n_val]); train_pats = set(others[n_neg + n_val:])
    EVAL_PATS = pos_pats | neg_pats
    eval_names = [n for n in real_all if pattern_id(n) in EVAL_PATS]
    if CFG['SETTING'] == 'B':
        real_train = [n for n in real_all if pattern_id(n) in train_pats]
        real_val = [n for n in real_all if pattern_id(n) in val_pats]
    else:
        real_train, real_val = [], []
    log(f'pattern split: {len(pos_pats)} designs with held-out stitches, {len(neg_pats)} other evaluation designs, '
        f'{len(val_pats)} validation, {len(train_pats)} training')
else:
    EVAL_PATS = set()
    if CFG['SETTING'] == 'A':
        real_train, real_val = [], []
        eval_names = real_all
    else:
        tr, va, te = set(split('train_real')), set(split('val_real')), set(split('test_real'))
        real_train = [n for n in real_all if n in tr and not np.isin(REAL_Y[n], HELD).any()]
        real_val = [n for n in real_all if n in va and not np.isin(REAL_Y[n], HELD).any()]
        eval_names = [n for n in real_all if n in te or (n not in set(real_train) | set(real_val) and has_held(REAL_Y[n]))]
# safety: no training/validation photo may contain a held-out stitch
real_train = [n for n in real_train if not np.isin(REAL_Y[n], HELD).any()]
real_val = [n for n in real_val if not np.isin(REAL_Y[n], HELD).any()]

_rend = set(f[:-4] for f in os.listdir(f'{D}/rendering'))        # one directory listing instead of 12k file checks
syn_train = [n for n in split('train_synt') if n in _rend and pattern_id(n) not in EVAL_PATS]
syn_val = [n for n in split('val_synt') if n in _rend and pattern_id(n) not in EVAL_PATS]
if CFG['QUICK']:
    syn_train, syn_val = syn_train[:600], syn_val[:60]
log('loading synthetic renders and labels (I/O bound, a few minutes the first time)')
SYN_X = np.stack(load_many(lambda n: gray(f'{D}/rendering/{n}.jpg'), syn_train))   # uint8 (N,160,160)
SYN_Y = np.stack(load_many(lab, syn_train))                                         # (N,20,20) 0..16
SYNV_X = np.stack(load_many(lambda n: gray(f'{D}/rendering/{n}.jpg'), syn_val))
SYNV_Y = np.stack(load_many(lab, syn_val))
log(f'synthetic train {len(syn_train)} val {len(syn_val)}  real {len(real_all)}')
log(f'setting {CFG["SETTING"]}: real train {len(real_train)} val {len(real_val)} eval photos {len(eval_names)}')
if CFG['STRICT_SPLIT']:
    _tp = set(pattern_id(n) for n in syn_train + syn_val + real_train + real_val)
    assert not (_tp & EVAL_PATS), 'leak: an evaluation design is in training'
    log('check passed: no evaluation design appears in any training or validation data')


def loss_targets(y):
    """Map 17-way labels to known indices; held-out cells and their 5x5 neighbourhood -> ignore."""
    t = TO_KNOWN[y].copy()
    bad = np.stack([binary_dilation(np.isin(a, HELD), np.ones((5, 5))) for a in y.reshape(-1, 20, 20)])
    t[bad.reshape(t.shape)] = -100
    return t


SYN_T = loss_targets(SYN_Y)
SYNV_T = loss_targets(SYNV_Y)

# =====================================================================================
# 2. IMAGE OPS (torch)
# =====================================================================================
def gblur(x, sigma, r=6):
    """Gaussian blur with per-sample sigma. x (B,C,H,W), sigma (B,) tensor or float."""
    B, C, H, W = x.shape
    if not torch.is_tensor(sigma):
        sigma = torch.full((B,), float(sigma), device=x.device)
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t[None] / sigma[:, None].clamp(min=1e-3)) ** 2)
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(C, 0)                    # (B*C,K)
    y = x.reshape(1, B * C, H, W)
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode='replicate'), k[:, None, None, :], groups=B * C)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode='replicate'), k[:, None, :, None], groups=B * C)
    return y.reshape(B, C, H, W)


def lcn(x, s=4.0):
    m = gblur(x, s); v = gblur((x - m) ** 2, s)
    return (x - m) / torch.sqrt(v + 1e-4)


def std_norm(x):
    m = x.mean((2, 3), keepdim=True); s = x.std((2, 3), keepdim=True)
    return (x - m) / (s + 1e-3)


def net_input(x):
    """x (B,1,160,160) in [0,1] -> predictor input channels."""
    xs = [std_norm(x)]
    if CFG['INPUT_LCN']:
        xs.append(lcn(x))
    return torch.cat(xs, 1)


def augment(x):
    """Photo-like augmentation of synthetic renders. x (B,1,H,W) in [0,1]."""
    B, _, H, W = x.shape
    u = lambda a, b: torch.empty(B, 1, 1, 1, device=x.device).uniform_(a, b)
    x = (x - 0.5) * u(0.3, 1.3) + 0.5 + u(-0.25, 0.25)
    g = torch.where(torch.rand(B, 1, 1, 1, device=x.device) < 0.5, u(0.6, 1.6), torch.ones_like(u(0, 1)))
    x = x.clamp(1e-3, 1) ** g
    x = gblur(x, torch.empty(B, device=x.device).uniform_(0.0, 2.0))
    fuzz = gblur(torch.randn_like(x), torch.empty(B, device=x.device).uniform_(0.5, 1.2))
    x = x + fuzz * u(0, 0.12) * 3 + torch.randn_like(x) * u(0, 0.05)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H, device=x.device), torch.linspace(0, 1, W, device=x.device), indexing='ij')
    x = x * torch.exp(u(-0.4, 0.4) * xx + u(-0.4, 0.4) * yy)
    # small image-only jitter: teaches tolerance to the imperfect alignment of real labels
    ang = torch.empty(B, device=x.device).uniform_(-0.05, 0.05)
    sc = torch.empty(B, device=x.device).uniform_(0.95, 1.05)
    tx, ty = [torch.empty(B, device=x.device).uniform_(-0.04, 0.04) for _ in range(2)]
    theta = torch.stack([torch.stack([sc * torch.cos(ang), -sc * torch.sin(ang), tx], 1),
                         torch.stack([sc * torch.sin(ang), sc * torch.cos(ang), ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode='border', align_corners=False)


# =====================================================================================
# 3. PREDICTOR  (ResNet18, output stride 8 -> 20x20 grid)
# =====================================================================================
class Predictor(nn.Module):
    def __init__(self, n_out, in_ch, pretrained):
        super().__init__()
        w = None
        try:
            r = torchvision.models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        except Exception as e:
            log('could not load ImageNet weights, training from scratch:', e)
            r = torchvision.models.resnet18(weights=None)
        stem_w = r.conv1.weight.data.sum(1, keepdim=True) / in_ch
        self.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        self.conv1.weight.data = stem_w.repeat(1, in_ch, 1, 1)
        self.bn1, self.relu, self.maxpool = r.bn1, r.relu, r.maxpool
        self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3
        self.layer3[0].conv1.stride = (1, 1)                  # keep 20x20 in layer3
        self.layer3[0].downsample[0].stride = (1, 1)
        self.head = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                                  nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                                  nn.Conv2d(128, n_out, 1))

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.head(x)                                   # (B,n_out,20,20)


# =====================================================================================
# 4. OPTIONAL REFINER (setting B): real photo -> synthetic-looking image
# =====================================================================================
class SmallUNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.e1, self.e2, self.e3 = blk(1, c), blk(c, 2 * c), blk(2 * c, 4 * c)
        self.d2, self.d1 = blk(6 * c, 2 * c), blk(3 * c, c)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([F.interpolate(e3, scale_factor=2), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2), e1], 1))
        return torch.sigmoid(self.out(d1))


def real_render_pair(n):
    base = n.replace('_front', '').replace('_back', '')
    if n.endswith('_back') or not os.path.exists(f'{D}/rendering/{base}.jpg'):
        return None
    a, Bl = REAL_Y[n], lab(base)
    img = gray(f'{D}/rendering/{base}.jpg')
    if (a == Bl).all():
        return img
    if (a == Bl[:, ::-1]).all():
        return img[:, ::-1].copy()
    return None


refiner = None
if CFG['SETTING'] == 'B' and CFG['USE_REFINER']:
    pairs = [(n, real_render_pair(n)) for n in real_train]
    pairs = [(n, r) for n, r in pairs if r is not None]
    log('refiner pairs', len(pairs))
    PX = torch.tensor(np.stack([REAL_X[n] for n, _ in pairs]), dtype=torch.float32, device=DEV)[:, None] / 255
    PY = torch.tensor(np.stack([r for _, r in pairs]), dtype=torch.float32, device=DEV)[:, None] / 255
    refiner = SmallUNet().to(DEV)
    opt = torch.optim.Adam(refiner.parameters(), 1e-3)
    for it in range(300 if CFG['QUICK'] else 4000):
        i = torch.randint(0, len(PX), (16,), device=DEV)
        out = refiner(PX[i])
        # blurred L1: real labels are only roughly aligned, so do not force pixel-exact detail
        loss = (gblur(out, 1.5) - gblur(PY[i], 1.5)).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 500 == 0:
            log('refiner', it, float(loss))
    refiner.eval()


def prep_real(x):
    """x (B,1,H,W) real photo in [0,1] -> what the predictor sees."""
    if refiner is not None:
        with torch.no_grad():
            x = refiner(x)
    return x


# =====================================================================================
# 5. TRAIN THE PREDICTOR
# =====================================================================================
freq = np.bincount(SYN_Y.ravel(), minlength=17)[KNOWN] + 1
cls_w = torch.tensor((freq / freq.sum()) ** -0.5, dtype=torch.float32, device=DEV)
cls_w = cls_w / cls_w.mean()
model = Predictor(NK, 2 if CFG['INPUT_LCN'] else 1, CFG['PRETRAINED']).to(DEV)
opt = torch.optim.AdamW(model.parameters(), CFG['LR'], weight_decay=CFG['WD'])
steps_per_epoch = max(1, len(SYN_X) // CFG['BATCH'])
total = CFG['EPOCHS'] * steps_per_epoch
sched = torch.optim.lr_scheduler.OneCycleLR(opt, CFG['LR'], total_steps=total, pct_start=0.1)
scaler = torch.amp.GradScaler('cuda', enabled=DEV == 'cuda') if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler') \
    else torch.cuda.amp.GradScaler(enabled=DEV == 'cuda')
gX = torch.tensor(SYN_X, device=DEV); gT = torch.tensor(SYN_T, device=DEV)
if real_train:
    rX = torch.tensor(np.stack([REAL_X[n] for n in real_train]), device=DEV)
    rT = torch.tensor(loss_targets(np.stack([REAL_Y[n] for n in real_train])), device=DEV)
PRED_SIG = json.dumps(dict(held=CFG['HELD'], seed=CFG['SEED'], epochs=CFG['EPOCHS'], setting=CFG['SETTING'],
                           strict=CFG['STRICT_SPLIT'], quick=CFG['QUICK'], refiner=CFG['USE_REFINER']), sort_keys=True)


def try_load_model(m, name):
    """Load saved weights if they were trained with the same settings. Returns True on success."""
    if not CFG['RESUME']:
        return False
    w, meta = find_saved(name), find_saved(name + '.meta.json')
    if not (w and meta):
        return False
    try:
        if json.load(open(meta))['sig'] != PRED_SIG:
            return False
        m.load_state_dict(torch.load(w, map_location=DEV))
        if os.path.dirname(w) != CFG['WORK']:
            torch.save(m.state_dict(), os.path.join(CFG['WORK'], name))
            write_json({'sig': PRED_SIG}, name + '.meta.json')
        log('resumed', name, 'from', w)
        return True
    except Exception as e:
        log('could not resume', name, e)
        return False


def save_model(m, name):
    torch.save(m.state_dict(), os.path.join(CFG['WORK'], name))
    write_json({'sig': PRED_SIG}, name + '.meta.json')


_resumed = try_load_model(model, 'predictor.pt')
log('training predictor', 0 if _resumed else total, 'steps')
model.train()
for step in range(0 if _resumed else total):
    nb_real = int(CFG['BATCH'] * CFG['REAL_FRAC']) if real_train else 0
    i = torch.randint(0, len(gX), (CFG['BATCH'] - nb_real,), device=DEV)
    x = augment(gX[i][:, None].float() / 255); t = gT[i]
    if nb_real:
        j = torch.randint(0, len(rX), (nb_real,), device=DEV)
        xr = prep_real(rX[j][:, None].float() / 255)
        x = torch.cat([x, xr]); t = torch.cat([t, rT[j]])
    with torch.autocast(DEV, enabled=DEV == 'cuda'):
        out = model(net_input(x))
        loss = F.cross_entropy(out.float(), t, weight=cls_w, ignore_index=-100)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    if step % 200 == 0:
        log(f'step {step}/{total} loss {loss.item():.3f}')
model.eval()
if not _resumed:
    save_model(model, 'predictor.pt')


@torch.no_grad()
def logits_of(xs_uint8, real=False, bs=64):
    out = []
    for i in range(0, len(xs_uint8), bs):
        x = torch.tensor(np.stack(xs_uint8[i:i + bs]), device=DEV)[:, None].float() / 255
        if real:
            x = prep_real(x)
        out.append(model(net_input(x)).float().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


# temperature scaling on a validation set of known stitches
if real_val:
    vl = logits_of([REAL_X[n] for n in real_val], real=True)
    vt = loss_targets(np.stack([REAL_Y[n] for n in real_val]))
else:
    with torch.no_grad():
        xv = augment(torch.tensor(SYNV_X, device=DEV)[:, None].float() / 255)
        vl = np.concatenate([model(net_input(xv[i:i + 64])).float().permute(0, 2, 3, 1).cpu().numpy()
                             for i in range(0, len(xv), 64)])
    vt = SYNV_T
m = vt.reshape(-1) >= 0
VL = torch.tensor(vl.reshape(-1, NK)[m]); VT = torch.tensor(vt.reshape(-1)[m])
logT = torch.zeros(1, requires_grad=True)
o = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)
def closure():
    o.zero_grad(); l = F.cross_entropy(VL / logT.exp(), VT); l.backward(); return l
o.step(closure)
TEMP = float(logT.detach().exp())
log(f'temperature {TEMP:.3f}')

# ---- predictor accuracy on real photos (known stitches) ----
EV_LOG = logits_of([REAL_X[n] for n in eval_names], real=True) / TEMP
EV_Y = np.stack([REAL_Y[n] for n in eval_names])
def recall_table(logits, Y, names, title):
    known = np.isin(Y, KNOWN)
    pred = np.array(KNOWN)[np.argsort(-logits, -1)[..., :3]]
    t1 = pred[..., 0] == Y; t3 = (pred == Y[..., None]).any(-1)
    res = dict(top1=float(t1[known].mean()), top3=float(t3[known].mean()))
    front = np.array([not n.endswith('_back') for n in names])
    res.update(top1_front=float(t1[front][known[front]].mean()), top3_front=float(t3[front][known[front]].mean()))
    per = {NAMES[k]: (int((Y == k).sum()), float(t1[Y == k].mean()), float(t3[Y == k].mean())) for k in KNOWN if (Y == k).sum()}
    log(title, json.dumps(res))
    for k, v in per.items():
        print(f'    {k:5s} n={v[0]:7d} top1={v[1]:.3f} top3={v[2]:.3f}')
    return res, per
PRED_RES = recall_table(EV_LOG, EV_Y, eval_names, 'REAL predictor recall on known stitches')
sv_log = logits_of(list(SYNV_X)) / TEMP
recall_table(sv_log, SYNV_Y, syn_val, 'SYNTHETIC val recall')

# =====================================================================================
# 6. PATCH-COPY RENDERER (never sees held-out types)
# =====================================================================================
P9 = 17 ** np.arange(9, dtype=np.int64); PLUS = np.array([1, 3, 4, 5, 7]); P5 = 17 ** np.arange(5, dtype=np.int64)


def ctx_full(a):
    p = np.pad(a, 1, mode='edge')
    return np.stack([p[dy:dy + 20, dx:dx + 20] for dy in range(3) for dx in range(3)], -1)


class PatchRenderer:
    def __init__(self, X, Y, max_imgs=6000):
        sel = RNG.permutation(len(X))[:max_imgs]
        ctx, win = [], []
        for i in sel:
            c = ctx_full(Y[i]).reshape(-1, 9)
            p = np.pad(X[i], 4, mode='edge')
            w = np.stack([p[y * 8:y * 8 + 16, x * 8:x * 8 + 16] for y in range(20) for x in range(20)])
            ok = ~np.isin(c, HELD).any(1)
            ctx.append(c[ok]); win.append(w[ok])
        self.ctx = np.concatenate(ctx); self.win = np.concatenate(win)          # uint8 windows
        self.levels = []
        for keys in (self.ctx @ P9, self.ctx[:, PLUS] @ P5, self.ctx[:, 4]):
            o = np.argsort(keys, kind='stable'); self.levels.append((o, keys[o]))
        del self.ctx                                           # not needed after indexing; frees ~170 MB
        gc.collect()

    def lookup(self, q, det=False):
        """det=True picks the middle match instead of a random one (used by the search, so that
        re-rendering one cell does not change any other cell)."""
        qk = [q @ P9, q[:, PLUS] @ P5, q[:, 4]]
        res = np.full(len(q), -1); todo = np.arange(len(q))
        for L in range(3):
            o, sk = self.levels[L]
            lo = np.searchsorted(sk, qk[L][todo], 'left'); hi = np.searchsorted(sk, qk[L][todo], 'right')
            ok = hi > lo
            pick = (hi[ok] - lo[ok]) // 2 if det else (RNG.random(ok.sum()) * (hi[ok] - lo[ok])).astype(int)
            res[todo[ok]] = o[lo[ok] + pick]
            todo = todo[~ok]
        res[res < 0] = 0
        return res

    def render(self, a):
        return self.compose(self.lookup(ctx_full(a).reshape(-1, 9)))

    def compose(self, r):
        """r: (400,) window indices -> (160,160) uint8 render."""
        b = self.win[np.asarray(r).ravel()][:, 4:12, 4:12].reshape(20, 20, 8, 8)
        return b.transpose(0, 2, 1, 3).reshape(160, 160)


RENDERER = PatchRenderer(SYN_X, SYN_Y)
log('patch renderer windows', len(RENDERER.win), '|', mem_str())

# =====================================================================================
# 7. ALLOWED CHANGES T, FITTING, DISTANCES
# =====================================================================================
H = 160
_yy, _xx = torch.meshgrid(torch.linspace(-1, 1, H, device=DEV), torch.linspace(-1, 1, H, device=DEV), indexing='ij')
AFF_SCALE = torch.tensor([0.08, 0.08, 0.08, 0.08, 0.06, 0.06], device=DEV)


def new_params(B):
    z = lambda *s: torch.zeros(B, *s, device=DEV, requires_grad=True)
    return dict(gain=z(), off=z(), light=z(5), blur=z(), aff=z(6), disp=z(2, 4, 4), tone=z(N_TONE))


N_TONE = 6


def tone_curve(img, t):
    """Monotone piecewise-linear map of [0,1] onto [0,1] with N_TONE segments; t=0 is the identity."""
    inc = F.softplus(t + 0.5413) + 1e-3                     # softplus(0.5413) = 1 -> equal steps at t=0
    c = torch.cat([torch.zeros_like(inc[:, :1]), torch.cumsum(inc, 1)], 1)
    c = c / c[:, -1:]                                         # (B, N_TONE+1), c[0]=0, c[-1]=1
    x = img.clamp(0, 1) * N_TONE
    i0 = x.floor().clamp(max=N_TONE - 1)
    fr = x - i0
    i0 = i0.long().flatten(1)
    lo_ = torch.gather(c, 1, i0).view_as(img); hi_ = torch.gather(c, 1, i0 + 1).view_as(img)
    return lo_ + fr * (hi_ - lo_)


def T_apply(p, img, fam):
    """img (B,1,H,W) render in [0,1]."""
    B = img.shape[0]; out = img
    if fam >= 5:
        out = tone_curve(out, p['tone'])        # applied to the clean render: global, monotone
    if fam >= 3:
        a = torch.tanh(p['aff']) * AFF_SCALE
        theta = torch.stack([torch.stack([1 + a[:, 0], a[:, 1], a[:, 4]], 1),
                             torch.stack([a[:, 2], 1 + a[:, 3], a[:, 5]], 1)], 1)
        grid = F.affine_grid(theta, out.shape, align_corners=True)
        if fam >= 4:
            d = F.interpolate(torch.tanh(p['disp']) * 0.03, size=(H, H), mode='bilinear', align_corners=True)
            grid = grid + d.permute(0, 2, 3, 1)
        out = F.grid_sample(out, grid, mode='bilinear', padding_mode='border', align_corners=True)
    if fam >= 2:
        out = gblur(out, 0.3 + 2.5 * torch.sigmoid(p['blur']))
        L = torch.tanh(p['light'])[:, :, None, None]
        field = torch.exp(L[:, 0] * 0.5 * _xx + L[:, 1] * 0.5 * _yy + L[:, 2] * 0.3 * _xx ** 2
                          + L[:, 3] * 0.3 * _yy ** 2 + L[:, 4] * 0.3 * _xx * _yy)
        out = out * field[:, None]
    if fam >= 1:
        out = torch.exp(p['gain'])[:, None, None, None] * (out - 0.5) + 0.5 + p['off'][:, None, None, None]
    return out


def pool_cells(d):
    """(B,1,160,160) -> (B,20,20) mean over 16x16 windows centred on each stitch."""
    return F.avg_pool2d(F.pad(d, (4, 4, 4, 4), mode='replicate'), 16, 8)[:, 0]


def leftover_l1(a, b, s=1.0):
    return pool_cells((gblur(a, s) - gblur(b, s)).abs())


def fit_T(renders, photos, fam, steps):
    """renders, photos (B,1,H,W). Robust (Geman-McClure) per-image fit. Returns detached params."""
    B = renders.shape[0]; p = new_params(B)
    if fam == 0:
        return {k: v.detach() for k, v in p.items()}
    with torch.no_grad():
        p['gain'].copy_(torch.log(photos.std((1, 2, 3)) / (renders.std((1, 2, 3)) + 1e-4) + 1e-4))
        p['off'].copy_(photos.mean((1, 2, 3)) - 0.5 - p['gain'].exp() * (renders.mean((1, 2, 3)) - 0.5))
    opt = torch.optim.Adam(list(p.values()), lr=0.05)
    for it in range(steps):
        s = 2.0 if it < steps // 2 else 1.0
        c = leftover_l1(T_apply(p, renders, fam), photos, s)                 # (B,20,20)
        scale = (c.flatten(1).median(1).values.detach() * 3 + 1e-4)[:, None, None]
        loss = (scale ** 2 * (c / scale) ** 2 / (1 + (c / scale) ** 2)).mean((1, 2)).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return {k: v.detach() for k, v in p.items()}


def orient_tensor(x):
    g = gblur(x, 1.5)
    gx = F.pad(g[..., :, 1:] - g[..., :, :-1], (0, 1, 0, 0)); gy = F.pad(g[..., 1:, :] - g[..., :-1, :], (0, 0, 0, 1))
    jxx, jxy, jyy = gblur(gx * gx, 2.0), gblur(gx * gy, 2.0), gblur(gy * gy, 2.0)
    tr = jxx + jyy + 1e-5
    return torch.cat([(jxx - jyy) / tr, 2 * jxy / tr], 1)


LPIPS = None
if CFG['USE_LPIPS']:
    try:
        try:
            import lpips
        except ImportError:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'lpips'], check=True)
            import lpips
        LPIPS = lpips.LPIPS(net='alex', spatial=True, verbose=False).to(DEV).eval()
        log('LPIPS ready')
    except Exception as e:
        log('LPIPS unavailable (internet off?):', e)


@torch.no_grad()
def distances(adj, photo):
    """adj, photo (B,1,H,W) -> dict of (B,20,20) per-stitch distances."""
    d = {'L1': leftover_l1(adj, photo),
         'LCN': pool_cells((gblur(lcn(adj), 1.0) - gblur(lcn(photo), 1.0)).abs()),
         'ORIENT': pool_cells((orient_tensor(adj) - orient_tensor(photo)).abs().sum(1, keepdim=True))}
    if LPIPS is not None:
        a3 = (adj.clamp(0, 1) * 2 - 1).repeat(1, 3, 1, 1); p3 = (photo * 2 - 1).repeat(1, 3, 1, 1)
        d['LPIPS'] = pool_cells(LPIPS(a3, p3))
    return d


# =====================================================================================
# 8. SCORE A SET OF PHOTOS
# =====================================================================================
def score_photos(photos_u8, logits, fam, search_modes, oracle_labels=None, bs=32, keep_adj=False):
    """Returns dict score_name -> (N,20,20) and the final grids. Higher score = more unknown."""
    N = len(photos_u8)
    ADJ = np.zeros((N, 160, 160), np.float16) if keep_adj else None
    lo = logits
    pr = np.exp(lo - lo.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
    S = {'maxlogit': -lo.max(-1), 'msp': -pr.max(-1),
         'energy': -(lo.max(-1) + np.log(np.exp(lo - lo.max(-1, keepdims=True)).sum(-1)))}
    grids = np.array(KNOWN)[lo.argmax(-1)]
    if oracle_labels is not None:                          # true label wherever it is known
        known = np.isin(oracle_labels, KNOWN)
        grids = np.where(known, oracle_labels, grids)
    top3 = np.array(KNOWN)[np.argsort(-lo, -1)[..., :3]]
    for i0 in range(0, N, bs):
        sl = slice(i0, min(N, i0 + bs))
        ph = torch.tensor(np.stack(photos_u8[sl]), device=DEV)[:, None].float() / 255
        rn = torch.tensor(np.stack([RENDERER.render(g) for g in grids[sl]]), device=DEV)[:, None].float() / 255
        p = fit_T(rn, ph, fam, CFG['FIT_STEPS'])
        with torch.no_grad():
            adj_b = T_apply(p, rn, fam)
            base = distances(adj_b, ph)
        if ADJ is not None:
            ADJ[sl] = adj_b[:, 0].clamp(0, 1).cpu().numpy().astype(np.float16)
        for dn, v in base.items():
            S.setdefault(f'{dn}|none', np.zeros((N, 20, 20)))[sl] = v.cpu().numpy()
        if any(m != 'none' for m in search_modes):
            for b in range(sl.stop - sl.start):
                i = i0 + b
                flag = base['L1'][b].cpu().numpy() >= np.quantile(base['L1'][b].cpu().numpy(), 1 - CFG['FLAG_FRAC'])
                cand = []
                for k in KNOWN:
                    g2 = grids[i].copy(); g2[flag] = k; cand.append(RENDERER.render(g2))
                cr = torch.tensor(np.stack(cand), device=DEV)[:, None].float() / 255
                pb = {kk: vv[b:b + 1].expand(len(KNOWN), *vv.shape[1:]) for kk, vv in p.items()}
                with torch.no_grad():
                    dc = distances(T_apply(pb, cr, fam), ph[b:b + 1].expand(len(KNOWN), -1, -1, -1))
                for dn, v in dc.items():
                    v = v.cpu().numpy(); b0 = base[dn][b].cpu().numpy()
                    if 'all' in search_modes:
                        S.setdefault(f'{dn}|all', np.zeros((N, 20, 20)))[i] = np.minimum(b0, np.where(flag, v.min(0), np.inf))
                    if 'top3' in search_modes:
                        m3 = np.stack([(top3[i] == k).any(-1) for k in KNOWN])
                        S.setdefault(f'{dn}|top3', np.zeros((N, 20, 20)))[i] = np.minimum(b0, np.where(flag & m3, v, np.inf).min(0))
    return (S, grids, ADJ) if keep_adj else (S, grids)


# =====================================================================================
# 9. METRICS
# =====================================================================================
def rz(x, ref=None):
    ref = x if ref is None else ref
    v = ref[:, 1:19, 1:19]; med = np.median(v); mad = np.median(np.abs(v - med)) + 1e-8
    return (x - med) / mad


def per_image_norm(x):
    v = x[:, 1:19, 1:19].reshape(len(x), -1)
    med = np.median(v, 1)[:, None, None]; mad = np.median(np.abs(v - np.median(v, 1, keepdims=True)), 1)[:, None, None] + 1e-8
    return (x - med) / mad


def oscr(score_known, correct_known, score_unk):
    """Area under CCR (known: correct and accepted) vs FPR (unknown accepted)."""
    thr = np.unique(np.r_[score_known, score_unk])[::max(1, len(np.unique(np.r_[score_known, score_unk])) // 2000)]
    ccr = [(correct_known & (score_known <= t)).mean() for t in thr]
    fpr = [(score_unk <= t).mean() for t in thr]
    o = np.argsort(fpr)
    trap = getattr(np, 'trapezoid', None) or np.trapz
    return float(trap(np.array(ccr)[o], np.array(fpr)[o]))


def metrics(S, Y, grids, thresholds=None):
    unk = np.isin(Y, HELD) & INNER
    near = np.stack([binary_dilation(u, np.ones((3, 3))) for u in unk]) & ~unk & INNER
    far = ~np.isin(Y, HELD) & ~near & INNER
    known_all = ~np.isin(Y, HELD) & INNER
    correct = (grids == Y)
    is_pos = unk.reshape(len(Y), -1).any(1)
    out = {}
    for k, v in S.items():
        pu, pf, pn = v[unk], v[far], v[near]
        y = np.r_[np.ones(len(pu)), np.zeros(len(pf))]; s = np.r_[pu, pf]
        fpr, tpr, _ = roc_curve(y, s)
        r = dict(auroc_far=roc_auc_score(y, s), auprc_far=average_precision_score(y, s),
                 fpr95=float(fpr[min(np.searchsorted(tpr, 0.95), len(fpr) - 1)]),
                 auroc_with_near=roc_auc_score(np.r_[np.ones(len(pu)), np.zeros(len(pf) + len(pn))], np.r_[pu, pf, pn]))
        if is_pos.any() and (~is_pos).any():
            img = np.sort(v[:, 1:19, 1:19].reshape(len(v), -1), 1)[:, -3:].mean(1)
            imgn = np.sort(per_image_norm(v)[:, 1:19, 1:19].reshape(len(v), -1), 1)[:, -3:].mean(1)
            r.update(auroc_image=roc_auc_score(is_pos, img), auroc_image_pernorm=roc_auc_score(is_pos, imgn))
        # WITHIN-PHOTO: only photos that contain unknown stitches; unknown vs far-known stitches of the SAME photo
        per = []
        for i in np.nonzero(is_pos)[0]:
            u, f = unk[i], far[i]
            if u.sum() >= 1 and f.sum() >= 5:
                per.append(roc_auc_score(np.r_[np.ones(u.sum()), np.zeros(f.sum())], np.r_[v[i][u], v[i][f]]))
        r['auroc_within'] = float(np.mean(per)) if per else float('nan')
        vn = per_image_norm(v)[is_pos]
        up, fp = unk[is_pos], far[is_pos]
        r['auroc_within_pooled'] = roc_auc_score(np.r_[np.ones(up.sum()), np.zeros(fp.sum())], np.r_[vn[up], vn[fp]])
        r['oscr'] = oscr(v[known_all], correct[known_all], pu)
        if thresholds is not None and k in thresholds:
            t = thresholds[k]
            acc_known = float((correct[known_all] & (v[known_all] <= t)).mean())
            rej_unk = float((pu > t).mean())
            r.update(h_score=2 * acc_known * rej_unk / (acc_known + rej_unk + 1e-8), acc_known=acc_known, rej_unk=rej_unk)
        out[k] = r
    out['_counts'] = dict(unknown=int(unk.sum()), far_known=int(far.sum()), near_known=int(near.sum()),
                          photos_pos=int(is_pos.sum()), photos_neg=int((~is_pos).sum()))
    return out


def add_combos(S, ref=None, w=1.0):
    """maxlogit+X    : both standardised with one median/MAD (pool or calibration statistics)
       maxlogit+X|pn : max logit standardised globally + X standardised INSIDE each photo, so the leftover
                       only says where in the photo, while max logit also carries which photo"""
    ml = rz(S['maxlogit'], None if ref is None else ref['maxlogit'])
    for dn in ['L1', 'LCN', 'ORIENT', 'LPIPS']:
        for mode in ['none', 'all', 'top3']:
            k = f'{dn}|{mode}'
            if k in S:
                S[f'maxlogit+{k}'] = ml + w * rz(S[k], None if ref is None or k not in ref else ref[k])
                S[f'maxlogit+{k}|pn'] = ml + w * per_image_norm(S[k])
    return S


def print_table(res, title):
    print(f'\n==== {title} ====')
    print('AUROC/AUPRC/FPR95/+near: pooled over all stitches | WIN: mean AUROC inside each photo with unknowns | '
          'WINp: pooled after per-photo normalisation | img/imgN: photo level')
    print(f"{'score':31s} {'AUROC':>6s} {'AUPRC':>6s} {'FPR95':>6s} {'+near':>6s} {'WIN':>6s} {'WINp':>6s} {'img':>6s} {'imgN':>6s} {'OSCR':>6s} {'H':>6s}")
    for k, r in res.items():
        if k.startswith('_'):
            continue
        g = lambda key: f"{r[key]:6.3f}" if key in r else '     -'
        print(f"{k:31s} {g('auroc_far')} {g('auprc_far')} {g('fpr95')} {g('auroc_with_near')} {g('auroc_within')} "
              f"{g('auroc_within_pooled')} {g('auroc_image')} {g('auroc_image_pernorm')} {g('oscr')} {g('h_score')}")
    print('counts', res['_counts'])


def to_py(o):
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


ALL_RES = dict(config=CFG, predictor=PRED_RES[0], predictor_per_type=PRED_RES[1], temperature=TEMP)
if not CFG['RUN_MAIN']:
    log('main evaluation skipped (RUN_MAIN=False)')
    json.dump(to_py(ALL_RES), open(f'{CFG["WORK"]}/results.json', 'w'), indent=1)
if CFG['RUN_MAIN']:
    # =====================================================================================
    # 10. EVALUATION POOL AND CALIBRATION SET
    # =====================================================================================
    pos_idx = [i for i, n in enumerate(eval_names) if has_held(EV_Y[i])]
    neg_idx = [i for i, n in enumerate(eval_names) if not np.isin(EV_Y[i], HELD).any()]
    RNG.shuffle(pos_idx); RNG.shuffle(neg_idx)
    pos_idx = pos_idx[:CFG['MAX_POS']]
    neg_idx = neg_idx[:int(len(pos_idx) * CFG['NEG_PER_POS'])]
    pool = pos_idx + neg_idx
    POOL_PH = [REAL_X[eval_names[i]] for i in pool]
    POOL_LOG = EV_LOG[pool]; POOL_Y = EV_Y[pool]
    log(f'eval pool: {len(pos_idx)} photos with held-out stitches, {len(neg_idx)} without')

    # calibration: known-only images in the setting's own validation data
    if real_val:
        cal_names = real_val[:CFG['N_CALIB']]
        CAL_PH = [REAL_X[n] for n in cal_names]
        CAL_LOG = logits_of(CAL_PH, real=True) / TEMP
        CAL_Y = np.stack([REAL_Y[n] for n in cal_names])
    else:   # setting A: synthetic validation renders made photo-like with the training augmentation
        ci = [i for i in range(len(SYNV_X)) if not np.isin(SYNV_Y[i], HELD).any()][:CFG['N_CALIB']]
        with torch.no_grad():
            xa = augment(torch.tensor(SYNV_X[ci], device=DEV)[:, None].float() / 255).clamp(0, 1)
        CAL_PH = list((xa[:, 0].cpu().numpy() * 255).astype(np.uint8))
        CAL_LOG = logits_of(CAL_PH) / TEMP
        CAL_Y = SYNV_Y[ci]

    # =====================================================================================
    # 11. RUN: main family with search, sweep over families, oracle ceiling
    # =====================================================================================
    ALL_RES = dict(config=CFG, predictor=PRED_RES[0], predictor_per_type=PRED_RES[1], temperature=TEMP)

    log('scoring calibration set')
    CS_base, _ = score_photos(CAL_PH, CAL_LOG, CFG['MAIN_FAMILY'], CFG['SEARCH'])
    cal_known = np.isin(CAL_Y, KNOWN) & INNER
    CS = add_combos(dict(CS_base), ref=CS_base)            # combos standardised with calibration statistics
    THR = {k: float(np.quantile(v[cal_known], 0.95)) for k, v in CS.items()}   # accept 95% of known stitches

    FRONT = np.array([not eval_names[i].endswith('_back') for i in pool])
    sub = lambda S, idx: {k: v[idx] for k, v in S.items()}


    def evaluate(S, G, title, thresholds=None):
        """Metrics on all pool photos and on front-view photos only."""
        out = {'all': metrics(S, POOL_Y, G, thresholds)}
        print_table(out['all'], title + ' | ALL photos')
        fi = np.nonzero(FRONT)[0]
        out['front'] = metrics(sub(S, fi), POOL_Y[fi], G[fi], thresholds)
        print_table(out['front'], title + ' | FRONT-VIEW photos only')
        return out


    log('scoring evaluation pool, main family', CFG['MAIN_FAMILY'])
    S_main, G_main, ADJ_main = score_photos(POOL_PH, POOL_LOG, CFG['MAIN_FAMILY'], CFG['SEARCH'], keep_adj=True)
    S_main_raw = dict(S_main)
    S_main = add_combos(S_main, ref=CS_base)
    res_main = evaluate(S_main, G_main, f'MAIN: family {CFG["MAIN_FAMILY"]}, predicted labels, setting {CFG["SETTING"]}, '
                        f'held-out {CFG["HELD"]}', THR)
    ALL_RES['main'] = res_main

    # weight sensitivity (ANALYSIS ONLY: uses test labels, so it cannot be used to pick the weight)
    print('\n==== COMBINATION WEIGHT SENSITIVITY (analysis only, computed on the test photos) ====')
    print(f"{'combination':30s} {'w':>5s} {'AUROC':>7s} {'AUPRC':>7s} {'FPR95':>7s} {'WIN':>7s} {'img':>7s}   (front-view photos)")
    fi_ = np.nonzero(np.array([not eval_names[i].endswith('_back') for i in pool]))[0]
    ALL_RES['weights'] = {}
    for base_k in ['LCN|none', 'ORIENT|none']:
        for suffix in ['', '|pn']:
            for w in CFG['COMBO_WEIGHTS']:
                Sw = add_combos({'maxlogit': S_main_raw['maxlogit'], base_k: S_main_raw[base_k]},
                                ref={'maxlogit': CS_base['maxlogit'], base_k: CS_base[base_k]}, w=w)
                key = f'maxlogit+{base_k}{suffix}'
                r = metrics({key: Sw[key][fi_]}, POOL_Y[fi_], G_main[fi_])[key]
                ALL_RES['weights'][f'{key}|w={w}'] = r
                print(f"{key:30s} {w:5.2f} {r['auroc_far']:7.3f} {r['auprc_far']:7.3f} {r['fpr95']:7.3f} "
                      f"{r['auroc_within']:7.3f} {r.get('auroc_image', float('nan')):7.3f}")

    ALL_RES['family_sweep'] = {}
    for fam in (CFG['T_FAMILIES'] if CFG['RUN_SWEEP'] else []):
        log('family sweep', fam)
        if fam == CFG['MAIN_FAMILY']:
            S_f, G_f = dict(S_main_raw), G_main
        else:
            S_f, G_f = score_photos(POOL_PH, POOL_LOG, fam, ['none'])
        S_f = add_combos(S_f)          # sweep: every family standardised the same way (pool statistics)
        fi = np.nonzero(FRONT)[0]
        ALL_RES['family_sweep'][fam] = {'all': metrics(S_f, POOL_Y, G_f), 'front': metrics(sub(S_f, fi), POOL_Y[fi], G_f[fi])}
    fam_names = {0: 'none', 1: 'colour', 2: '+light+blur', 3: '+affine', 4: '+displacement', 5: '+tone curve'}
    sweep_keys = ['L1|none', 'LCN|none', 'ORIENT|none', 'maxlogit', 'maxlogit+L1|none', 'maxlogit+LCN|none',
                  'maxlogit+ORIENT|none', 'maxlogit+LCN|none|pn', 'maxlogit+ORIENT|none|pn']
    for part in (['all', 'front'] if CFG['RUN_SWEEP'] else []):
        for metric, label in [('auroc_within', 'WITHIN-PHOTO AUROC (mean per photo)'), ('auroc_far', 'POOLED AUROC')]:
            print(f'\n==== FAMILY SWEEP: {label}, {part} photos ====')
            print(f"{'family':15s}" + ''.join(f'{k:>24s}' for k in sweep_keys))
            for fam in CFG['T_FAMILIES']:
                r = ALL_RES['family_sweep'][fam][part]
                print(f'{fam_names[fam]:15s}' + ''.join(f"{r[k][metric]:24.3f}" if k in r else ' ' * 24 for k in sweep_keys))

    if CFG['ORACLE']:
        log('oracle ceiling: true labels on known stitches')
        S_o, G_o = score_photos(POOL_PH, POOL_LOG, CFG['MAIN_FAMILY'], ['none'], oracle_labels=POOL_Y)
        ALL_RES['oracle'] = evaluate(add_combos(S_o), G_o, 'ORACLE (true labels where known)')

    # =====================================================================================
    # 11b. BEST-KNOWN SEARCH AND LIKELIHOOD-RATIO SCORE (version 8)
    # =====================================================================================
    if CFG['RUN_BKS'] or CFG['RUN_LR']:
        log('section 11b: best-known search', CFG['RUN_BKS'], '| likelihood ratio', CFG['RUN_LR'], '|', mem_str())
        FAM = CFG['MAIN_FAMILY']
        N_P = len(POOL_PH)

        @torch.no_grad()
        def dist_one(adj, photo, dn):
            if dn == 'L1':
                return leftover_l1(adj, photo)
            if dn == 'LCN':
                return pool_cells((gblur(lcn(adj), 1.0) - gblur(lcn(photo), 1.0)).abs())
            return pool_cells((orient_tensor(adj) - orient_tensor(photo)).abs().sum(1, keepdim=True))

        def to_t(u8):
            return torch.tensor(np.asarray(u8), device=DEV).float().div(255)

        top_order = np.argsort(-POOL_LOG, -1)
        G0 = np.array(KNOWN)[top_order[..., 0]]                       # predicted grid
        CAND = np.array(KNOWN)[top_order[..., :max(1, CFG['BKS_K'])]]  # (N,20,20,K)
        R0 = np.stack([RENDERER.lookup(ctx_full(g).reshape(-1, 9), det=True) for g in G0])   # (N,400)

        def fit_and_score(R, bs=32):
            """Fit T on the renders given by window indices R, return distances and params per photo."""
            out = {dn: np.zeros((N_P, 20, 20)) for dn in ['L1', 'LCN', 'ORIENT']}
            P = []
            for i0 in range(0, N_P, bs):
                sl = slice(i0, min(N_P, i0 + bs))
                ph = to_t(np.stack(POOL_PH[sl]))[:, None]
                rn = to_t(np.stack([RENDERER.compose(r) for r in R[sl]]))[:, None]
                p = fit_T(rn, ph, FAM, CFG['FIT_STEPS'])
                with torch.no_grad():
                    d = distances(T_apply(p, rn, FAM), ph)
                for dn in out:
                    out[dn][sl] = d[dn].cpu().numpy()
                P += [{k: v[b:b + 1] for k, v in p.items()} for b in range(sl.stop - sl.start)]
            return out, P

        log('11b: base scores (deterministic render)')
        D_BASE, P_BASE = fit_and_score(R0)
        S11 = {'maxlogit': S_main_raw['maxlogit']}
        GRIDS = {'base': G0}
        for dn in D_BASE:
            S11[f'{dn}|base'] = D_BASE[dn]

        # ---------- best-known search ----------
        def search_photo(i, margin):
            g = G0[i].copy(); R2 = R0[i].reshape(20, 20).copy()
            pb = P_BASE[i]; ph = to_t(POOL_PH[i])[None, None]
            for _ in range(CFG['BKS_PASSES']):
                img = to_t(RENDERER.compose(R2))[None, None]
                d0 = dist_one(T_apply(pb, img, FAM), ph, CFG['BKS_DIST'])[0].cpu().numpy()
                ys, xs = np.nonzero(d0 >= np.quantile(d0, 1 - CFG['BKS_FRAC']))
                ctx0 = None
                meta, imgs = [], []
                for y, x in zip(ys, xs):
                    for k in CAND[i, y, x]:
                        if k == g[y, x]:
                            continue
                        g2 = g.copy(); g2[y, x] = k
                        y0, y1, x0, x1 = max(0, y - 1), min(20, y + 2), max(0, x - 1), min(20, x + 2)
                        q = ctx_full(g2)[y0:y1, x0:x1].reshape(-1, 9)
                        loc = RENDERER.lookup(q, det=True).reshape(y1 - y0, x1 - x0)
                        r2 = R2.copy(); r2[y0:y1, x0:x1] = loc
                        meta.append((y, x, k, (y0, y1, x0, x1), loc)); imgs.append(RENDERER.compose(r2))
                if not meta:
                    break
                gains = np.empty(len(meta))
                for c0 in range(0, len(meta), 256):
                    C = to_t(np.stack(imgs[c0:c0 + 256]))[:, None]; M = len(C)
                    pe = {kk: vv.expand(M, *vv.shape[1:]) for kk, vv in pb.items()}
                    dc = dist_one(T_apply(pe, C, FAM), ph.expand(M, -1, -1, -1), CFG['BKS_DIST']).cpu().numpy()
                    for j in range(M):
                        y0, y1, x0, x1 = meta[c0 + j][3]
                        old = d0[y0:y1, x0:x1].sum(); new = dc[j, y0:y1, x0:x1].sum()
                        gains[c0 + j] = (old - new) / (old + 1e-8)
                best = {}
                for j, m in enumerate(meta):
                    if gains[j] > margin and (m[:2] not in best or gains[j] > gains[best[m[:2]]]):
                        best[m[:2]] = j
                taken = []
                for j in sorted(best.values(), key=lambda j: -gains[j]):
                    y, x, k, (y0, y1, x0, x1), loc = meta[j]
                    if any(max(abs(y - a), abs(x - b)) < 3 for a, b in taken):
                        continue
                    taken.append((y, x)); g[y, x] = k; R2[y0:y1, x0:x1] = loc
                if not taken:
                    break
            return g, R2.ravel()

        known_in = np.isin(POOL_Y, KNOWN) & INNER
        unk_in = np.isin(POOL_Y, HELD) & INNER
        FRONT_MASK = FRONT[:, None, None] & np.ones((1, 20, 20), bool)
        BKS_STATS = {}

        def acc_stats(G, mask_extra=None):
            kn = known_in if mask_extra is None else known_in & mask_extra
            un = unk_in if mask_extra is None else unk_in & mask_extra
            before, after = (G0 == POOL_Y)[kn], (G == POOL_Y)[kn]
            return dict(acc_before=float(before.mean()), acc_after=float(after.mean()),
                        fixed=float((~before & after).mean()), broken=float((before & ~after).mean()),
                        known_changed=float((G != G0)[kn].mean()), unknown_changed=float((G != G0)[un].mean()))

        if CFG['RUN_BKS']:
            for m in CFG['BKS_MARGINS']:
                t0 = time.time()
                res = [search_photo(i, m) for i in range(N_P)]
                Gm = np.stack([a for a, _ in res]); Rm = np.stack([b for _, b in res])
                if CFG['BKS_REFIT']:
                    Dm, _ = fit_and_score(Rm)
                else:
                    Dm = {dn: np.zeros((N_P, 20, 20)) for dn in ['L1', 'LCN', 'ORIENT']}
                    for i in range(N_P):
                        with torch.no_grad():
                            d = distances(T_apply(P_BASE[i], to_t(RENDERER.compose(Rm[i]))[None, None], FAM),
                                          to_t(POOL_PH[i])[None, None])
                        for dn in Dm:
                            Dm[dn][i] = d[dn][0].cpu().numpy()
                tag = f'bks{m:g}'
                GRIDS[tag] = Gm
                for dn in Dm:
                    S11[f'{dn}|{tag}'] = Dm[dn]
                BKS_STATS[tag] = {'all': acc_stats(Gm), 'front': acc_stats(Gm, FRONT_MASK)}
                log(f'11b: search margin {m:g} done in {time.time() - t0:.0f}s |', BKS_STATS[tag]['all'], '|', mem_str())
            print('\n==== BEST-KNOWN SEARCH: predictor labels before and after (known stitches, inner cells) ====')
            print('fixed = wrong before, right after; broken = right before, wrong after; '
                  'unknown_changed = unknown stitches that found a known stitch to swap to')
            print(f"{'margin':10s} {'photos':7s} {'acc before':>11s} {'acc after':>10s} {'fixed':>7s} {'broken':>7s} "
                  f"{'known chg':>10s} {'unknown chg':>12s}")
            for tag, st in BKS_STATS.items():
                for part in ['all', 'front']:
                    r = st[part]
                    print(f"{tag:10s} {part:7s} {r['acc_before']:11.3f} {r['acc_after']:10.3f} {r['fixed']:7.3f} "
                          f"{r['broken']:7.3f} {r['known_changed']:10.3f} {r['unknown_changed']:12.3f}")

        # ---------- limited-capacity alternative (PCA patch model) ----------
        def feat(x, dn):
            return gblur(lcn(x), 1.0) if dn == 'LCN' else orient_tensor(x)

        def windows(f):
            """(B,C,160,160) -> (B,400,C*256), same 16x16 windows as pool_cells."""
            u = F.unfold(F.pad(f, (4, 4, 4, 4), mode='replicate'), 16, stride=8)
            return u.transpose(1, 2)

        ALT = {}
        if CFG['RUN_LR']:
            sources = CFG['LR_SOURCE'] if isinstance(CFG['LR_SOURCE'], list) else [CFG['LR_SOURCE']]
            for src in sources:
                if src == 'real':
                    src_names = [n for n in real_all if pattern_id(n) not in EVAL_PATS]
                    assert CFG['STRICT_SPLIT'] and not (set(pattern_id(n) for n in src_names) & EVAL_PATS), \
                        'leak: LR source contains an evaluation design'
                    assert not any(np.isin(REAL_Y[n], HELD).any() for n in src_names), \
                        'leak: LR source contains a held-out stitch'
                    src_imgs = [REAL_X[n] for n in src_names]
                else:
                    src_imgs = list(SYN_X[RNG.permutation(len(SYN_X))[:1500]])
                tagp = 'altR' if src == 'real' else 'alt'
                log(f'11b: PCA patch model from {len(src_imgs)} {src} images')
                for dn in CFG['LR_DISTS']:
                    W = []
                    for i0 in range(0, len(src_imgs), 64):
                        with torch.no_grad():
                            w = windows(feat(to_t(np.stack(src_imgs[i0:i0 + 64]))[:, None], dn))
                        W.append(w.reshape(-1, w.shape[-1])[torch.randperm(w.shape[0] * w.shape[1], device=DEV)[:2000]])
                    W = torch.cat(W).double()
                    mu = W.mean(0)
                    evals, evecs = torch.linalg.eigh(((W - mu).T @ (W - mu)) / len(W))
                    evecs = evecs.flip(1).float(); mu = mu.float()
                    C = 2 if dn == 'ORIENT' else 1
                    for dims in CFG['LR_DIMS']:
                        U = evecs[:, :dims]
                        alt = np.zeros((N_P, 20, 20))
                        for i0 in range(0, N_P, 64):
                            sl = slice(i0, min(N_P, i0 + 64))
                            with torch.no_grad():
                                w = windows(feat(to_t(np.stack(POOL_PH[sl]))[:, None], dn)) - mu
                                r = (w - (w @ U) @ U.T).abs()                       # (B,400,C*256)
                                r = r.view(r.shape[0], 400, C, 256).sum(2).mean(-1)  # same units as the leftover
                            alt[sl] = r.view(-1, 20, 20).cpu().numpy()
                        ak = f'{dn}|{tagp}{dims}'
                        ALT[ak] = alt
                        S11[ak] = alt
                        log(f'11b: {ak}: explained variance {float(evals.flip(0)[:dims].sum() / evals.sum()):.3f}')
            if CFG['LR_DIFF']:
                for key in [k for k in list(S11) if '|' in k and '|alt' not in k]:
                    dn, tag = key.split('|')
                    for ak, alt in ALT.items():
                        if ak.split('|')[0] == dn:
                            S11[f'{dn}|{tag}-{ak.split("|")[1]}'] = S11[key] - alt

        # ---------- per-class normalisation (label free, uses predicted / searched labels) ----------
        def per_class(v, G):
            out = rz(v)
            for c in KNOWN:
                m = (G == c) & INNER
                if m.sum() >= 50:
                    med = np.median(v[m]); mad = np.median(np.abs(v[m] - med)) + 1e-8
                    out[G == c] = (v[G == c] - med) / mad
            return out
        if CFG['PER_CLASS_NORM']:
            for key in [k for k in list(S11) if '|' in k and '|alt' not in k.split('-')[0] and not k.endswith('|pc')]:
                tag = key.split('|')[1].split('-')[0]
                S11[key + '|pc'] = per_class(S11[key], GRIDS.get(tag, G0))
        for key in [k for k in list(S11) if k != 'maxlogit']:
            S11['maxlogit+' + key] = rz(S11['maxlogit']) + rz(S11[key])
        if CFG['LR_SUMS']:
            for lk in [f'{dn}|base' for dn in ['LCN', 'ORIENT']]:
                for ak, alt in ALT.items():
                    S11[f'{lk} + {ak}'] = rz(S11[lk]) + rz(alt)
                    S11[f'maxlogit + {lk} + {ak}'] = rz(S11['maxlogit']) + rz(S11[lk]) + rz(alt)
        if CFG['SAVE_SCORES']:
            np.savez_compressed(f'{CFG["WORK"]}/scores_11b.npz', keys=np.array(list(S11)),
                                scores=np.stack([S11[k] for k in S11]).astype(np.float16),
                                labels=POOL_Y, front=FRONT, pred=G0)
            log('saved scores_11b.npz')

        res11 = {'all': metrics(S11, POOL_Y, G0), 'front': metrics(sub(S11, np.nonzero(FRONT)[0]), POOL_Y[FRONT], G0[FRONT])}
        ALL_RES['bks_lr'] = dict(results=res11, search=BKS_STATS)
        primary = ['maxlogit', 'LCN|base', 'ORIENT|base', 'maxlogit+ORIENT|base', 'maxlogit+LCN|base',
                   'LCN|alt8', 'LCN|altR8', 'maxlogit+LCN|alt8', 'maxlogit+LCN|altR8',
                   'ORIENT|base + LCN|alt8', 'ORIENT|base + LCN|altR8',
                   'maxlogit + ORIENT|base + LCN|alt8', 'maxlogit + ORIENT|base + LCN|altR8']
        print('\n==== PRIMARY COMPARISONS (fixed in advance; alt = PCA patch model from synthetic renders, '
              'altR = from real photos of training designs) ====')
        print(f"{'score':40s} {'WIN all':>8s} {'WIN fr':>8s} {'AUROC':>7s} {'FPR95':>7s} {'img':>7s}")
        for k in primary:
            if k in res11['all']:
                a, f_ = res11['all'][k], res11['front'][k]
                print(f"{k:40s} {a['auroc_within']:8.3f} {f_['auroc_within']:8.3f} {a['auroc_far']:7.3f} "
                      f"{a['fpr95']:7.3f} {a.get('auroc_image', float('nan')):7.3f}")
        for part in ['all', 'front']:
            print(f'\n==== SECTION 11b: {part.upper()} photos (all scores standardised with pool statistics; '
                  f'base = deterministic render, no search) ====')
            print(f"{'score':40s} {'WIN':>6s} {'AUROC':>6s} {'AUPRC':>6s} {'FPR95':>6s} {'img':>6s} {'imgN':>6s}")
            for k, r in res11[part].items():
                if k.startswith('_'):
                    continue
                g_ = lambda key: f"{r[key]:6.3f}" if key in r else '     -'
                print(f"{k:40s} {g_('auroc_within')} {g_('auroc_far')} {g_('auprc_far')} {g_('fpr95')} "
                      f"{g_('auroc_image')} {g_('auroc_image_pernorm')}")
        write_json(to_py(ALL_RES), 'results.json')
        log('11b done |', mem_str())

    # =====================================================================================
    # 12. SAVE RESULTS AND FIGURES
    # =====================================================================================
    def to_py(o):
        if isinstance(o, dict):
            return {str(k): to_py(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [to_py(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    json.dump(to_py(ALL_RES), open(f'{CFG["WORK"]}/results.json', 'w'), indent=1)
    with open(f'{CFG["WORK"]}/results_main.csv', 'w') as f:
        cols = ['auroc_far', 'auprc_far', 'fpr95', 'auroc_with_near', 'auroc_within', 'auroc_within_pooled',
                'auroc_image', 'auroc_image_pernorm', 'oscr', 'h_score']
        f.write('score,' + ','.join(cols) + '\n')
        for part in ['all', 'front']:
            for k, r in res_main[part].items():
                if not k.startswith('_'):
                    f.write(f'{part}:{k},' + ','.join(f"{r.get(c, float('nan')):.4f}" for c in cols) + '\n')

    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        cand = [i for i in range(len(pool)) if np.isin(POOL_Y[i][INNER], HELD).any()]
        show = ([i for i in cand if FRONT[i]] + [i for i in cand if not FRONT[i]])[:8]
        comb = 'maxlogit+ORIENT|none' if 'maxlogit+ORIENT|none' in S_main else 'maxlogit'
        fig, ax = plt.subplots(len(show), 5, figsize=(12.5, 2.6 * len(show)))
        for r_, i in enumerate(show):
            panels = [(POOL_PH[i], 'real photo' + ('' if FRONT[i] else ' (back view)'), 'gray'),
                      (ADJ_main[i].astype(np.float32), 'adjusted render (scored)', 'gray'),
                      (per_image_norm(S_main['ORIENT|none'][i:i + 1])[0], 'orientation leftover', 'magma'),
                      (per_image_norm(S_main[comb][i:i + 1])[0], comb, 'magma'),
                      (np.isin(POOL_Y[i], HELD), 'held-out stitches', 'magma')]
            for c_, (im, t, cm) in enumerate(panels):
                kw = dict(vmin=-2, vmax=6) if c_ in (2, 3) else {}
                ax[r_, c_].imshow(im, cmap=cm, **kw); ax[r_, c_].set_title(t, fontsize=8); ax[r_, c_].axis('off')
        plt.tight_layout(); plt.savefig(f'{CFG["WORK"]}/examples.png', dpi=120)
        log('saved examples.png')
    except Exception as e:
        log('figure failed:', e)
    log('done. Results in', CFG['WORK'])


# =====================================================================================
# 13. SELF-TRAINING WITH A REGENERATION GATE (open-set adaptation experiment)
# =====================================================================================
if CFG['RUN_SELFTRAIN'] and not (CFG['STRICT_SPLIT'] and CFG['SETTING'] == 'A'):
    log('self-training skipped: it needs SETTING="A" and STRICT_SPLIT=True')
if CFG['RUN_SELFTRAIN'] and CFG['STRICT_SPLIT'] and CFG['SETTING'] == 'A':
    import copy
    D_KEY = CFG['ST_DIST'] + '|none'

    # ---------------- step 1: gate check on the main pool (only if the main evaluation ran) ----------------
    if CFG['RUN_MAIN']:
        inner_p = np.broadcast_to(INNER, POOL_Y.shape)
        unk_p = np.isin(POOL_Y, HELD) & inner_p
        gate_check = {}
        gates_p = {'confidence': -S_main['maxlogit'], f'leftover ({CFG["ST_DIST"]})': -S_main[D_KEY],
                   'leftover (LCN)': -S_main['LCN|none'], f'combined ({CFG["ST_DIST"]})': -S_main[f'maxlogit+{D_KEY}'],
                   'combined (LCN)': -S_main['maxlogit+LCN|none']}
        for part, sel in [('ALL photos', np.ones(len(POOL_Y), bool)), ('FRONT-VIEW photos', FRONT)]:
            print(f'\n==== STEP 1: GATE CHECK, {part} (labels used only to measure) ====')
            print(f"{'gate':22s} {'keep':>5s} {'labels correct':>15s} {'unknown among kept':>19s} {'unknowns kept':>14s}")
            Yp, Gp, ip, up = POOL_Y[sel], G_main[sel], inner_p[sel], unk_p[sel]
            for name, sc_all in gates_p.items():
                sc = sc_all[sel]
                for keep in [0.2, 0.4, 0.6]:
                    acc_ = (sc >= np.quantile(sc[ip], 1 - keep)) & ip
                    row = dict(correct=float((Gp[acc_] == Yp[acc_]).mean()), unk_share=float(up[acc_].mean()),
                               unk_kept=float(acc_[up].mean()))
                    gate_check[f'{part}|{name}|{keep}'] = row
                    print(f"{name:22s} {keep:5.0%} {row['correct']:15.3f} {row['unk_share']:19.4f} {row['unk_kept']:14.3f}")
        ALL_RES['gate_check'] = gate_check

    # ---------------- helpers ----------------
    def train_base(seed):
        """Train a fresh predictor exactly as in section 5 (synthetic only, setting A)."""
        torch.manual_seed(seed); np.random.seed(seed)
        m = Predictor(NK, 2 if CFG['INPUT_LCN'] else 1, CFG['PRETRAINED']).to(DEV)
        if try_load_model(m, f'base_seed{seed}.pt'):
            m.eval()
            return m
        o = torch.optim.AdamW(m.parameters(), CFG['LR'], weight_decay=CFG['WD'])
        sch = torch.optim.lr_scheduler.OneCycleLR(o, CFG['LR'], total_steps=total, pct_start=0.1)
        m.train()
        for st in range(total):
            i = torch.randint(0, len(gX), (CFG['BATCH'],), device=DEV)
            with torch.autocast(DEV, enabled=DEV == 'cuda'):
                loss = F.cross_entropy(m(net_input(augment(gX[i][:, None].float() / 255))).float(), gT[i],
                                       weight=cls_w, ignore_index=-100)
            o.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(o); scaler.update(); sch.step()
            if st % 2000 == 0:
                log(f'  seed {seed} base training step {st}/{total} loss {loss.item():.3f} | {mem_str()}')
        m.eval()
        save_model(m, f'base_seed{seed}.pt')
        return m

    def mild_aug(x):
        """Mild photometric jitter for the consistency baseline. x (B,1,H,W) in [0,1]."""
        B = x.shape[0]
        u = lambda a, b: torch.empty(B, 1, 1, 1, device=x.device).uniform_(a, b)
        x = (x - 0.5) * u(0.85, 1.15) + 0.5 + u(-0.05, 0.05)
        x = gblur(x, torch.empty(B, device=x.device).uniform_(0.0, 0.8))
        return (x + torch.randn_like(x) * 0.02).clamp(0, 1)

    @torch.no_grad()
    def consistency_score(Xs, lo):
        """Number of augmented copies whose prediction agrees with the clean one (+ tiny confidence tie-break)."""
        base_pred = lo.argmax(-1); agree = np.zeros(base_pred.shape, np.float32)
        for a_ in range(CFG['ST_CONS_AUG']):
            outs = []
            for i in range(0, len(Xs), 64):
                x = torch.tensor(np.stack(Xs[i:i + 64]), device=DEV)[:, None].float() / 255
                outs.append(model(net_input(mild_aug(prep_real(x)))).float().argmax(1).cpu().numpy())
            agree += (np.concatenate(outs) == base_pred)
        z = lo.max(-1); z = (z - z.min()) / (z.max() - z.min() + 1e-8)
        return agree + 0.5 * z

    def select(sc, lab, keep, per_type, inner):
        """Keep the best `keep` share of inner stitches, globally or within each predicted type."""
        if not per_type:
            return (sc >= np.quantile(sc[inner], 1 - keep)) & inner
        out = np.zeros(sc.shape, bool)
        for k in KNOWN:
            m = inner & (lab == k)
            if m.sum() >= 5:
                out |= m & (sc >= np.quantile(sc[m], 1 - keep))
        return out

    def evaluate_T(T_X, T_Y, T_front):
        lo = logits_of(T_X, real=True) / TEMP
        S, G = score_photos(T_X, lo, CFG['ST_FAMILY'], ['none'])
        S = add_combos(S)
        known = np.isin(T_Y, KNOWN)
        pred1 = np.array(KNOWN)[lo.argmax(-1)]
        kf = known & T_front[:, None, None]
        keys = ['maxlogit', D_KEY, f'maxlogit+{D_KEY}']
        r_all = metrics({k: S[k] for k in keys}, T_Y, G)
        fi = np.nonzero(T_front)[0]
        r_fr = metrics({k: S[k][fi] for k in keys}, T_Y[fi], G[fi])
        row = dict(acc=float((pred1 == T_Y)[known].mean()), acc_front=float((pred1 == T_Y)[kf].mean()))
        for k in keys:
            short = {'maxlogit': 'ML', D_KEY: 'OURS', f'maxlogit+{D_KEY}': 'ML+OURS'}[k]
            row[f'{short}_win'] = r_all[k]['auroc_within']; row[f'{short}_auroc'] = r_all[k]['auroc_far']
            row[f'{short}_fpr95'] = r_all[k]['fpr95']; row[f'{short}_auprc'] = r_all[k]['auprc_far']
            row[f'{short}_win_front'] = r_fr[k]['auroc_within']
        return row

    def finetune(gU, targets, steps):
        tU = torch.tensor(targets, device=DEV)
        ok = torch.tensor(np.nonzero((targets.reshape(len(targets), -1) >= 0).any(1))[0], device=DEV)
        opt_ = torch.optim.AdamW(model.parameters(), CFG['ST_LR'], weight_decay=CFG['WD'])
        sch_ = torch.optim.lr_scheduler.CosineAnnealingLR(opt_, max(1, steps))
        model.train()
        for st in range(steps):
            nb = CFG['BATCH'] // 2
            i = torch.randint(0, len(gX), (CFG['BATCH'] - nb,), device=DEV)
            j = ok[torch.randint(0, len(ok), (nb,), device=DEV)]
            x = torch.cat([augment(gX[i][:, None].float() / 255), prep_real(gU[j][:, None].float() / 255)])
            t = torch.cat([gT[i], tU[j]])
            with torch.autocast(DEV, enabled=DEV == 'cuda'):
                loss = F.cross_entropy(model(net_input(x)).float(), t, weight=cls_w, ignore_index=-100)
            opt_.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt_); scaler.update(); sch_.step()
        model.eval()

    def gate_scores(g, U_X, lo_u, cache):
        """Per-stitch gate score for U under the CURRENT model (higher = more trustworthy)."""
        base = g.replace('_pt', '')
        if base == 'confidence':
            return lo_u.max(-1)
        if base == 'consistency':
            return consistency_score(U_X, lo_u)
        if 'S_u' not in cache:
            cache['S_u'], _ = score_photos(U_X, lo_u, CFG['ST_FAMILY'], ['none'])
        S_u = cache['S_u']
        return {'leftover': lambda: -S_u[D_KEY],
                'combined': lambda: -(rz(S_u['maxlogit']) + rz(S_u[D_KEY])),
                'combined_lcn': lambda: -(rz(S_u['maxlogit']) + rz(S_u['LCN|none']))}[base]()

    # ---------------- step 2: seeds x gates x keep rates x rounds ----------------
    main_state = copy.deepcopy(model.state_dict())
    ST_SIG = json.dumps(dict(pred=PRED_SIG, rounds=CFG['ST_ROUNDS'], steps=CFG['ST_STEPS'], lr=CFG['ST_LR'],
                             family=CFG['ST_FAMILY'], dist=CFG['ST_DIST'], front=CFG['ST_FRONT_ONLY'],
                             cons=CFG['ST_CONS_AUG'], fit=CFG['FIT_STEPS']), sort_keys=True)
    ST = {}
    _prog = find_saved('st_progress.json') if CFG['RESUME'] else None
    if _prog:
        try:
            _pj = json.load(open(_prog))
            if _pj.get('sig') == ST_SIG:
                ST = {int(sd): runs_ for sd, runs_ in _pj['runs'].items()}
                log(f'resumed {sum(len(v) for v in ST.values())} finished self-training runs from {_prog}')
            else:
                log('saved self-training progress has different settings; starting fresh')
        except Exception as e:
            log('could not read saved progress:', e)

    def save_progress():
        write_json({'sig': ST_SIG, 'runs': to_py(ST)}, 'st_progress.json')

    for seed in CFG['ST_SEEDS']:
        runs = [(g, k) for g in CFG['ST_GATES'] for k in CFG['ST_KEEPS']] + \
               ([('true labels', 1.0)] if CFG['ST_TRUE_LABELS'] else [])
        todo = [(g, k) for g, k in runs if f'{g}|{k}' not in ST.get(seed, {})]
        if not todo:
            log(f'seed {seed}: all runs already finished, skipping')
            continue
        log(f'==== SELF-TRAINING, seed {seed} ====')
        if seed == CFG['SEED']:
            model.load_state_dict(main_state)            # the predictor trained in section 5
        else:
            model = train_base(seed)
        base_state = copy.deepcopy(model.state_dict())
        _r = np.random.default_rng(seed + 200)
        pp = sorted(pos_pats); _r.shuffle(pp)
        posA, posB = set(pp[:len(pp) // 2]), set(pp[len(pp) // 2:])
        U_names = [n for n in real_all if pattern_id(n) in (train_pats | val_pats | posA)]
        if CFG['ST_FRONT_ONLY']:
            U_names = [n for n in U_names if not n.endswith('_back')]
        T_names = [n for n in real_all if pattern_id(n) in (posB | neg_pats)]
        if CFG['QUICK']:
            U_names = U_names[:120]
        T_pos = [n for n in T_names if has_held(REAL_Y[n])]
        T_neg = [n for n in T_names if not np.isin(REAL_Y[n], HELD).any()]
        _r.shuffle(T_pos); _r.shuffle(T_neg)
        if CFG['QUICK']:
            T_pos = T_pos[:16]
        T_neg = T_neg[:len(T_pos)]
        T_eval = T_pos + T_neg
        U_X = [REAL_X[n] for n in U_names]; U_Y = np.stack([REAL_Y[n] for n in U_names])   # U_Y: diagnostics only
        T_X = [REAL_X[n] for n in T_eval]; T_Y = np.stack([REAL_Y[n] for n in T_eval])
        T_front = np.array([not n.endswith('_back') for n in T_eval])
        inner_u = np.broadcast_to(INNER, U_Y.shape)
        unk_u = np.isin(U_Y, HELD) & inner_u
        gU = torch.tensor(np.stack(U_X), device=DEV)
        log(f'seed {seed}: U {len(U_names)} photos ({int(sum(has_held(y) for y in U_Y))} with unknowns), '
            f'T {len(T_pos)} + {len(T_neg)} photos')
        start_row = evaluate_T(T_X, T_Y, T_front)
        round1 = {'lo': logits_of(U_X, real=True) / TEMP}     # round 1 starts from the same model for every gate
        ST.setdefault(seed, {})
        for g, keep in todo:
            model.load_state_dict(base_state)
            rows = [dict(start_row, round=0)]
            for rd in range(1, CFG['ST_ROUNDS'] + 1):
                cache = round1 if rd == 1 else {'lo': logits_of(U_X, real=True) / TEMP}
                lo_u = cache['lo']
                grid_u = np.array(KNOWN)[lo_u.argmax(-1)]
                if g == 'true labels':
                    kept, lab = inner_u & np.isin(U_Y, KNOWN), U_Y
                else:
                    sc = gate_scores(g, U_X, lo_u, cache)
                    kept, lab = select(sc, grid_u, keep, g.endswith('_pt'), inner_u), grid_u
                targets = np.where(kept, TO_KNOWN[lab], -100)
                diag = dict(kept_correct=float((lab[kept] == U_Y[kept]).mean()),
                            unknowns_kept=float(kept[unk_u].mean()) if unk_u.any() else float('nan'),
                            kept_not_knit=float((lab[kept] != 0).mean()))
                finetune(gU, targets, CFG['ST_STEPS'])
                row = evaluate_T(T_X, T_Y, T_front); row.update(diag); row['round'] = rd
                rows.append(row)
                log(f"seed {seed} [{g} keep {keep:.0%}] round {rd}: kept correct {diag['kept_correct']:.3f}, "
                    f"unknowns kept {diag['unknowns_kept']:.3f}, not knit {diag['kept_not_knit']:.2f} | "
                    f"acc front {row['acc_front']:.3f} | WIN ML {row['ML_win']:.3f} ML+OURS {row['ML+OURS_win']:.3f}")
            ST[seed][f'{g}|{keep}'] = rows
            save_progress()
            del cache
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log(f'seed {seed} [{g} keep {keep:.0%}] saved | {mem_str()}')
        del gU, round1
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ALL_RES['selftrain'] = ST
        write_json(to_py(ALL_RES), 'results.json')
    model.load_state_dict(main_state)
    ALL_RES['selftrain'] = ST

    # ---------------- summary ----------------
    cols = [('acc', 'acc'), ('acc_front', 'acc front'), ('ML_win', 'WIN ML'), ('ML+OURS_win', 'WIN ML+O'),
            ('ML_auroc', 'AUROC ML'), ('ML+OURS_fpr95', 'FPR95 ML+O'), ('kept_correct', 'kept corr'),
            ('unknowns_kept', 'unk kept'), ('kept_not_knit', 'not knit')]
    print(f"\n==== STEP 2 SUMMARY: after round {CFG['ST_ROUNDS']}, mean (std) over seeds {CFG['ST_SEEDS']}, "
          f"held-out {CFG['HELD']} ====")
    print('acc: top-1 on known stitches of T | WIN: within-photo AUROC | ML = max logit, ML+O = max logit + leftover')
    print('kept corr / unk kept / not knit: pseudo-labels of the last round (share correct, share of unknowns kept, share not plain knit)')
    print(f"{'method':24s}" + ''.join(f'{c[1]:>16s}' for c in cols))
    def fmt(vals):
        vals = [v for v in vals if v == v]
        return f'{np.mean(vals):7.3f} ({np.std(vals):.3f})' if vals else ' ' * 15
    ST = {sd: ST[sd] for sd in CFG['ST_SEEDS'] if sd in ST and ST[sd]}
    starts = [ST[sd][next(iter(ST[sd]))][0] for sd in ST]
    print(f"{'start (no adaptation)':24s}" + ''.join(f'{fmt([r.get(c[0], np.nan) for r in starts]):>16s}' for c in cols))
    method_keys = [mk for mk in next(iter(ST.values())).keys() if all(mk in ST[sd] for sd in ST)]
    for mk in method_keys:
        finals = [ST[sd][mk][-1] for sd in ST]
        print(f'{mk:24s}' + ''.join(f'{fmt([r.get(c[0], np.nan) for r in finals]):>16s}' for c in cols))
    print('\n==== CHANGE FROM START (paired per seed), mean (std) ====')
    dcols = [('acc', 'd acc'), ('acc_front', 'd acc front'), ('ML_win', 'd WIN ML'), ('ML+OURS_win', 'd WIN ML+O'),
             ('ML+OURS_fpr95', 'd FPR95 ML+O')]
    print(f"{'method':24s}" + ''.join(f'{c[1]:>16s}' for c in dcols))
    for mk in method_keys:
        print(f'{mk:24s}' + ''.join(
            f"{fmt([ST[sd][mk][-1][c[0]] - ST[sd][mk][0][c[0]] for sd in ST]):>16s}" for c in dcols))
    log('self-training done; results.json updated')


# =====================================================================================
# 14. CHECKPOINTS ONLY: base predictors for extra seeds (no evaluation)
# =====================================================================================
for _seed in CFG['CHECKPOINT_SEEDS']:
    if _seed == CFG['SEED']:
        log(f'seed {_seed}: this is the main predictor, already saved as predictor.pt')
        continue
    _name = f'base_seed{_seed}.pt'
    torch.manual_seed(_seed); np.random.seed(_seed)
    _m = Predictor(NK, 2 if CFG['INPUT_LCN'] else 1, CFG['PRETRAINED']).to(DEV)
    if try_load_model(_m, _name):
        continue
    _o = torch.optim.AdamW(_m.parameters(), CFG['LR'], weight_decay=CFG['WD'])
    _sch = torch.optim.lr_scheduler.OneCycleLR(_o, CFG['LR'], total_steps=total, pct_start=0.1)
    _m.train()
    for _st in range(total):
        _i = torch.randint(0, len(gX), (CFG['BATCH'],), device=DEV)
        with torch.autocast(DEV, enabled=DEV == 'cuda'):
            _loss = F.cross_entropy(_m(net_input(augment(gX[_i][:, None].float() / 255))).float(), gT[_i],
                                    weight=cls_w, ignore_index=-100)
        _o.zero_grad(set_to_none=True)
        scaler.scale(_loss).backward(); scaler.step(_o); scaler.update(); _sch.step()
        if _st % 2000 == 0:
            log(f'checkpoint seed {_seed}: step {_st}/{total} loss {_loss.item():.3f}')
    _m.eval()
    save_model(_m, _name)
    log(f'saved {_name}')
    del _m, _o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
