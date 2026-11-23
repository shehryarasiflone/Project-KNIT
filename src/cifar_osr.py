# =====================================================================================
#  Open set recognition under corruption shift on CIFAR-100 with a VQ-VAE "renderer"
#
#  The knitting pipeline, carried over:
#    knitting                               CIFAR-100
#    stitch predictor (ResNet18)            classifier on the 80 known classes (ResNet18)
#    stitch grid (discrete program)         VQ-VAE code grid
#    known-stitch vocabulary                codes that the predicted class actually uses
#    patch-copy renderer                    VQ-VAE decoder
#    synthetic -> real shift                clean -> corrupted (CIFAR-100-C style)
#    allowed changes T (colour, light,      the same idea: colour, blur, lighting, fitted per image
#      blur, warp) fitted per photo
#    leftover after fitting T               residual after fitting T
#
#  Lessons from the knitting runs that shape this script
#    * capacity decides it: a low-capacity patch model beat the renderer, and too much capacity let it
#      reproduce unknowns. So the VQ-VAE codebook size is SWEPT (VQ_CODEBOOKS) and code usage is reported
#    * strong simple baselines from the start: max logit, MSP, energy, kNN on features
#    * sums, not differences: the likelihood-ratio difference failed, sums with max logit helped
#    * a fixed PRIMARY table printed first, several seeds, and an explicit leak check
#    * combinations are standardised with statistics of CLEAN KNOWN VALIDATION images only
#      (not the test pool), so nothing is fitted on test data
#    * two splits mirroring Cross (visually novel) and Tuck/Miss (look-alike):
#        far : 4 whole superclasses are unknown (20 classes)
#        near: one class from every superclass is unknown (20 classes, each has 4 known siblings)
#
#  Scores (higher = more likely unknown)
#    msp, maxlogit, energy, knn                    baselines
#    vq_free@K      residual after full-codebook reconstruction and fitting T
#    vq_cls1@K      residual when the codes are restricted to the top-1 class vocabulary
#    vq_cls3@K      minimum residual over the top-3 class vocabularies ("best known program")
#    a+b            sum of standardised scores
#  Each VQ score is also computed without T (suffix |noT) and over T families on the primary model.
#
#  Run with the repo's run.py:  python run.py --config configs/cifar_near.json
# =====================================================================================
import os, sys, io, json, time, math, pickle, tarfile, gc
import numpy as np

CFG = dict(
    SCRIPT='cifar_osr',
    QUICK=False,
    WORK='/kaggle/working/cifar',
    DATA_DIR=None,                 # where CIFAR-100 is (or will be downloaded); default WORK/../cifar_data
    CIFAR_C_DIR=None,              # optional folder with the official CIFAR-100-C .npy files
    FAKE_DATA=False,               # testing only: random images with the CIFAR-100 structure
    SPLIT='near',                  # 'near' or 'far' (see header)
    SPLIT_SEED=0,
    SEEDS=[0, 1, 2],
    VAL_PER_CLASS=50,              # known training images per class held out as clean validation
    # classifier
    EPOCHS=60, BATCH=128, LR=0.1, WD=5e-4,
    # VQ-VAE
    VQ_CODEBOOKS=[8, 32, 128, 512],
    VQ_GRID=8,                     # latent grid size (8 -> 8x8 codes for a 32x32 image)
    VQ_DIM=64, VQ_EPOCHS=30, VQ_BATCH=256, VQ_LR=2e-3,
    PRIMARY_K=32,                  # fixed in advance; every K is still reported
    CLASS_COVER=0.95,              # class vocabulary: codes covering this share of the class's code uses
    TOPK=3,
    # allowed changes T
    T_FAMILY=2,                    # 0 none, 1 colour, 2 colour + blur, 3 + lighting
    T_SWEEP=True,                  # families 0..3 on the primary model, first seed only
    FIT_STEPS=60,
    # evaluation
    EVAL_N_KNOWN=2000, EVAL_N_UNK=2000,
    CORRUPTIONS=['gaussian_noise', 'gaussian_blur', 'contrast', 'brightness', 'jpeg_compression', 'pixelate'],
    SEVERITIES=[1, 3, 5],
    KNN_K=50,
)
if os.environ.get('KNIT_CONFIG'):
    _over = json.load(open(os.environ['KNIT_CONFIG']))
    _bad = [k for k in _over if k not in CFG]
    if _bad:
        raise KeyError(f'unknown config keys in {os.environ["KNIT_CONFIG"]}: {_bad}')
    CFG.update(_over)
CFG['QUICK'] = os.environ.get('KNIT_QUICK', str(CFG['QUICK'])) in ('1', 'True', 'true')
CFG['WORK'] = os.environ.get('KNIT_WORK', CFG['WORK'])
if os.environ.get('KNIT_DATA'):
    CFG['DATA_DIR'] = os.environ['KNIT_DATA']
if CFG['QUICK']:
    CFG.update(EPOCHS=1, VQ_EPOCHS=1, SEEDS=CFG['SEEDS'][:1], VQ_CODEBOOKS=[8, 32], PRIMARY_K=32, FIT_STEPS=10,
               EVAL_N_KNOWN=200, EVAL_N_UNK=200, CORRUPTIONS=CFG['CORRUPTIONS'][:2], SEVERITIES=[3], VAL_PER_CLASS=5)
os.makedirs(CFG['WORK'], exist_ok=True)
CFG['DATA_DIR'] = CFG['DATA_DIR'] or os.path.join(os.path.dirname(CFG['WORK'].rstrip('/')), 'cifar_data')

import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
T0 = time.time()


def log(*a):
    s = f'[{time.time() - T0:8.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    with open(os.path.join(CFG['WORK'], 'run_log.txt'), 'a') as f:
        f.write(s + '\n')


def write_json(obj, name):
    tmp = os.path.join(CFG['WORK'], name + '.tmp')
    json.dump(obj, open(tmp, 'w'), indent=1)
    os.replace(tmp, os.path.join(CFG['WORK'], name))


def mem_str():
    s = ''
    if DEV == 'cuda':
        s = f'GPU {torch.cuda.memory_allocated() / 1e9:.1f} GB (peak {torch.cuda.max_memory_allocated() / 1e9:.1f})'
    return s


write_json(dict(config=CFG, torch=torch.__version__, torchvision=torchvision.__version__,
                git=os.environ.get('KNIT_GIT_SHA', 'unknown')), 'run_config.json')
log('device', DEV, '| config', json.dumps({k: CFG[k] for k in ['SPLIT', 'SEEDS', 'VQ_CODEBOOKS', 'PRIMARY_K', 'QUICK']}))


# =====================================================================================
# 1. DATA AND SPLIT
# =====================================================================================
def load_cifar100():
    """Returns (x_train uint8 N,32,32,3, fine, coarse), (x_test, fine, coarse)."""
    if CFG['FAKE_DATA']:
        rng = np.random.default_rng(0)
        coarse_of = np.repeat(np.arange(20), 5)
        def make(n):
            fine = rng.integers(0, 100, n)
            base = (rng.random((100, 1, 1, 3)) * 255)[fine]
            x = np.clip(base + rng.normal(0, 40, (n, 32, 32, 3)), 0, 255).astype(np.uint8)
            return x, fine, coarse_of[fine]
        return make(6000), make(2000)
    root = CFG['DATA_DIR']
    os.makedirs(root, exist_ok=True)
    folder = os.path.join(root, 'cifar-100-python')
    if not os.path.exists(os.path.join(folder, 'train')):
        found = None                                   # an attached Kaggle dataset may already have it
        for base in ['/kaggle/input']:
            for dp, dn, fn in os.walk(base) if os.path.exists(base) else []:
                if 'train' in fn and 'test' in fn and 'meta' in fn and 'cifar-100' in dp:
                    found = dp; break
        if found:
            folder = found
        else:
            log('downloading CIFAR-100')
            torchvision.datasets.CIFAR100(root, train=True, download=True)
    def read(name):
        d = pickle.load(open(os.path.join(folder, name), 'rb'), encoding='latin1')
        x = np.asarray(d['data'], np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        return x, np.asarray(d['fine_labels']), np.asarray(d['coarse_labels'])
    return read('train'), read('test')


(XTR, YTR, CTR), (XTE, YTE, CTE) = load_cifar100()
coarse_of = np.zeros(100, int)
coarse_of[YTR] = CTR
rng_split = np.random.default_rng(1000 + CFG['SPLIT_SEED'])
if CFG['SPLIT'] == 'near':
    UNK = sorted(int(rng_split.choice(np.nonzero(coarse_of == c)[0])) for c in range(20))
elif CFG['SPLIT'] == 'far':
    sup = rng_split.choice(20, 4, replace=False)
    UNK = sorted(int(k) for k in np.nonzero(np.isin(coarse_of, sup))[0])
else:
    raise ValueError(CFG['SPLIT'])
KNOWN = [k for k in range(100) if k not in UNK]
TO_K = np.full(100, -1); TO_K[KNOWN] = np.arange(len(KNOWN))
NK = len(KNOWN)

rng = np.random.default_rng(CFG['SPLIT_SEED'])
tr_known = np.nonzero(np.isin(YTR, KNOWN))[0]
val_idx = np.concatenate([rng.choice(np.nonzero(YTR == k)[0], CFG['VAL_PER_CLASS'], replace=False) for k in KNOWN])
train_idx = np.setdiff1d(tr_known, val_idx)
te_known = np.nonzero(np.isin(YTE, KNOWN))[0]; te_unk = np.nonzero(np.isin(YTE, UNK))[0]
eval_idx = np.concatenate([rng.choice(te_known, min(CFG['EVAL_N_KNOWN'], len(te_known)), replace=False),
                           rng.choice(te_unk, min(CFG['EVAL_N_UNK'], len(te_unk)), replace=False)])
# leak check: no unknown class in anything used for training, validation or statistics
assert not np.isin(YTR[train_idx], UNK).any() and not np.isin(YTR[val_idx], UNK).any(), 'leak: unknown class in training'
assert not set(train_idx) & set(val_idx)
log(f'split {CFG["SPLIT"]}: unknown classes {UNK}')
log(f'train {len(train_idx)} | clean validation {len(val_idx)} | eval {len(eval_idx)} '
    f'({int(np.isin(YTE[eval_idx], UNK).sum())} unknown) | leak check passed')

MEAN = torch.tensor([0.507, 0.487, 0.441], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.267, 0.256, 0.276], device=DEV).view(1, 3, 1, 1)


def to_t(x_u8):
    """uint8 (N,32,32,3) -> float (N,3,32,32) in [0,1] on DEV."""
    return torch.tensor(np.ascontiguousarray(x_u8), device=DEV).permute(0, 3, 1, 2).float().div(255)


# =====================================================================================
# 2. CORRUPTIONS (CIFAR-100-C style; or the official files if CIFAR_C_DIR is set)
# =====================================================================================
def corrupt(x_u8, name, s):
    """Our implementation, following the CIFAR parameters of Hendrycks & Dietterich (2019)."""
    x = x_u8.astype(np.float32) / 255
    if name == 'gaussian_noise':
        c = [0.04, 0.06, .08, .09, .10][s - 1]
        x = x + np.random.default_rng(s).normal(size=x.shape) * c
    elif name == 'gaussian_blur':
        from skimage.filters import gaussian
        c = [.4, .6, 0.7, .8, 1][s - 1]
        x = np.stack([gaussian(im, sigma=c, channel_axis=-1) for im in x])
    elif name == 'contrast':
        c = [.75, .5, .4, .3, 0.15][s - 1]
        m = x.mean(axis=(1, 2), keepdims=True)
        x = (x - m) * c + m
    elif name == 'brightness':
        from skimage.color import rgb2hsv, hsv2rgb
        c = [.05, .1, .15, .2, .3][s - 1]
        h = rgb2hsv(x); h[..., 2] = np.clip(h[..., 2] + c, 0, 1); x = hsv2rgb(h)
    elif name == 'jpeg_compression':
        from PIL import Image
        c = [80, 65, 58, 50, 40][s - 1]
        out = []
        for im in x_u8:
            b = io.BytesIO(); Image.fromarray(im).save(b, 'JPEG', quality=c)
            out.append(np.asarray(Image.open(b)).astype(np.float32) / 255)
        x = np.stack(out)
    elif name == 'pixelate':
        from PIL import Image
        c = [0.95, 0.9, 0.85, 0.75, 0.65][s - 1]
        out = []
        for im in x_u8:
            p = Image.fromarray(im).resize((int(32 * c), int(32 * c)), Image.BOX).resize((32, 32), Image.BOX)
            out.append(np.asarray(p).astype(np.float32) / 255)
        x = np.stack(out)
    else:
        raise ValueError(f'corruption {name} is not implemented here; set CIFAR_C_DIR to use the official files')
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)


def condition_images(name, s):
    if name == 'clean':
        return XTE[eval_idx]
    if CFG['CIFAR_C_DIR']:
        arr = np.load(os.path.join(CFG['CIFAR_C_DIR'], f'{name}.npy'), mmap_mode='r')
        return np.asarray(arr[(s - 1) * 10000 + eval_idx])
    return corrupt(XTE[eval_idx], name, s)


CONDS = [('clean', 0)] + [(c, s) for c in CFG['CORRUPTIONS'] for s in CFG['SEVERITIES']]
COND_X = {}
for c, s in CONDS:
    COND_X[(c, s)] = condition_images(c, s)
log(f'{len(CONDS)} test conditions prepared (' + ('official CIFAR-100-C' if CFG['CIFAR_C_DIR'] else 'our corruptions') + ')')
Y_EVAL = YTE[eval_idx]; IS_UNK = np.isin(Y_EVAL, UNK)


# =====================================================================================
# 3. CLASSIFIER (ResNet18, CIFAR stem) trained on clean known classes
# =====================================================================================
def make_classifier():
    m = torchvision.models.resnet18(num_classes=NK)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False); m.maxpool = nn.Identity()
    return m.to(DEV).to(memory_format=torch.channels_last)


def gpu_aug(x):
    """random crop (pad 4) + horizontal flip, on GPU."""
    B = x.shape[0]
    x = F.pad(x, (4, 4, 4, 4), mode='reflect')
    i, j = torch.randint(0, 9, (2,))
    x = x[:, :, i:i + 32, j:j + 32]
    flip = torch.rand(B, device=DEV) < 0.5
    return torch.where(flip[:, None, None, None], x.flip(3), x)


def train_classifier(seed):
    path = os.path.join(CFG['WORK'], f'classifier_seed{seed}.pt')
    m = make_classifier()
    if os.path.exists(path):
        m.load_state_dict(torch.load(path, map_location=DEV)); log('resumed', os.path.basename(path)); return m.eval()
    torch.manual_seed(seed)
    X = to_t(XTR[train_idx]); Y = torch.tensor(TO_K[YTR[train_idx]], device=DEV)
    steps = CFG['EPOCHS'] * math.ceil(len(X) / CFG['BATCH'])
    opt = torch.optim.SGD(m.parameters(), lr=CFG['LR'], momentum=0.9, nesterov=True, weight_decay=CFG['WD'])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, CFG['LR'], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=DEV == 'cuda')
    m.train(); st = 0
    for ep in range(CFG['EPOCHS']):
        perm = torch.randperm(len(X), device=DEV)
        for b in range(0, len(X), CFG['BATCH']):
            idx = perm[b:b + CFG['BATCH']]
            xb = ((gpu_aug(X[idx]) - MEAN) / STD).contiguous(memory_format=torch.channels_last)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
                loss = F.cross_entropy(m(xb), Y[idx])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            st += 1
        if ep % 10 == 0 or ep == CFG['EPOCHS'] - 1:
            log(f'classifier seed {seed} epoch {ep + 1}/{CFG["EPOCHS"]} loss {loss.item():.3f}')
    torch.save(m.state_dict(), path)
    return m.eval()


@torch.no_grad()
def logits_feats(m, x_u8, bs=500):
    L, Fe = [], []
    feat = {}
    h = m.avgpool.register_forward_hook(lambda mod, i, o: feat.__setitem__('f', o.flatten(1)))
    for b in range(0, len(x_u8), bs):
        xb = ((to_t(x_u8[b:b + bs]) - MEAN) / STD).contiguous(memory_format=torch.channels_last)
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
            L.append(m(xb).float()); Fe.append(feat['f'].float())
    h.remove()
    return torch.cat(L), F.normalize(torch.cat(Fe), dim=1)


# =====================================================================================
# 4. VQ-VAE (EMA codebook with dead-code restarts) trained on clean known classes
# =====================================================================================
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b = nn.Sequential(nn.ReLU(), nn.Conv2d(c, c, 3, 1, 1), nn.ReLU(), nn.Conv2d(c, c, 1))

    def forward(self, x):
        return x + self.b(x)


class VQVAE(nn.Module):
    def __init__(self, K, D, grid, ch=128):
        super().__init__()
        n_down = int(round(math.log2(32 // grid)))
        enc = [nn.Conv2d(3, ch // 2, 4, 2, 1), nn.ReLU()]
        c = ch // 2
        for _ in range(n_down - 1):
            enc += [nn.Conv2d(c, ch, 4, 2, 1), nn.ReLU()]; c = ch
        enc += [nn.Conv2d(c, ch, 3, 1, 1), ResBlock(ch), ResBlock(ch), nn.ReLU(), nn.Conv2d(ch, D, 1)]
        self.enc = nn.Sequential(*enc)
        dec = [nn.Conv2d(D, ch, 3, 1, 1), ResBlock(ch), ResBlock(ch), nn.ReLU()]
        for _ in range(n_down - 1):
            dec += [nn.ConvTranspose2d(ch, ch, 4, 2, 1), nn.ReLU()]
        dec += [nn.ConvTranspose2d(ch, 3, 4, 2, 1)]
        self.dec = nn.Sequential(*dec)
        self.K, self.D = K, D
        self.register_buffer('emb', torch.randn(K, D) * 0.1)
        self.register_buffer('ema_n', torch.ones(K))
        self.register_buffer('ema_w', self.emb.clone())

    def codes(self, ze, mask=None):
        """ze (B,D,g,g) -> code indices (B,g,g); mask (B,K) bool restricts the allowed codes."""
        z = ze.permute(0, 2, 3, 1)
        d = (z ** 2).sum(-1, keepdim=True) - 2 * z @ self.emb.T + (self.emb ** 2).sum(1)
        if mask is not None:
            d = d.masked_fill(~mask[:, None, None, :], float('inf'))
        return d.argmin(-1)

    def decode_codes(self, idx):
        return self.dec(self.emb[idx].permute(0, 3, 1, 2))

    def forward(self, x, decay=0.99):
        ze = self.enc(x)
        idx = self.codes(ze)
        zq = self.emb[idx].permute(0, 3, 1, 2)
        if self.training:
            with torch.no_grad():
                oh = F.one_hot(idx.flatten(), self.K).float()
                zf = ze.permute(0, 2, 3, 1).reshape(-1, self.D)
                self.ema_n.mul_(decay).add_(oh.sum(0), alpha=1 - decay)
                self.ema_w.mul_(decay).add_(oh.T @ zf, alpha=1 - decay)
                n = (self.ema_n + 1e-5) / (self.ema_n.sum() + self.K * 1e-5) * self.ema_n.sum()
                self.emb.copy_(self.ema_w / n[:, None])
        commit = F.mse_loss(ze, zq.detach())
        xr = self.dec(ze + (zq - ze).detach())
        return xr, commit, idx, ze


def train_vq(K, seed):
    path = os.path.join(CFG['WORK'], f'vq_K{K}_g{CFG["VQ_GRID"]}_seed{seed}.pt')
    vq = VQVAE(K, CFG['VQ_DIM'], CFG['VQ_GRID']).to(DEV)
    if os.path.exists(path):
        vq.load_state_dict(torch.load(path, map_location=DEV)); log('resumed', os.path.basename(path)); return vq.eval()
    torch.manual_seed(seed)
    X = to_t(XTR[train_idx])
    opt = torch.optim.Adam(vq.parameters(), lr=CFG['VQ_LR'])
    steps = CFG['VQ_EPOCHS'] * math.ceil(len(X) / CFG['VQ_BATCH'])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    with torch.no_grad():                               # initialise the codebook from encoder outputs
        ze = vq.enc(X[:2048]).permute(0, 2, 3, 1).reshape(-1, CFG['VQ_DIM'])
        vq.emb.copy_(ze[torch.randperm(len(ze), device=DEV)[:K]]); vq.ema_w.copy_(vq.emb)
    vq.train(); st = 0; window = torch.zeros(K, device=DEV); n_restart = 0
    for ep in range(CFG['VQ_EPOCHS']):
        perm = torch.randperm(len(X), device=DEV); used = torch.zeros(K, device=DEV)
        for b in range(0, len(X), CFG['VQ_BATCH']):
            xb = gpu_aug(X[perm[b:b + CFG['VQ_BATCH']]])
            xr, commit, idx, ze = vq(xb)
            loss = F.mse_loss(xr, xb) + 0.25 * commit
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            cnt = torch.bincount(idx.flatten(), minlength=K).float(); used += cnt; window += cnt; st += 1
            # every 50 steps (not in the last 20% of training): restart codes that were (almost) never used,
            # from random encoder outputs of the current batch. Prevents codebook collapse, so K is the real capacity
            if st % 50 == 0 and st < 0.8 * steps:
                dead = (window < 1e-3 * window.sum()).nonzero().flatten()
                if len(dead):
                    with torch.no_grad():
                        zf = ze.detach().permute(0, 2, 3, 1).reshape(-1, CFG['VQ_DIM'])
                        new = zf[torch.randint(0, len(zf), (len(dead),), device=DEV)]
                        vq.emb[dead] = new; vq.ema_w[dead] = new; vq.ema_n[dead] = 1.0
                    n_restart += len(dead)
                window.zero_()
        dead = (used == 0).nonzero().flatten()
        if ep % 10 == 0 or ep == CFG['VQ_EPOCHS'] - 1:
            p = used / used.sum(); perp = torch.exp(-(p * (p + 1e-12).log()).sum()).item()
            log(f'VQ K={K} seed {seed} epoch {ep + 1}/{CFG["VQ_EPOCHS"]} recon {F.mse_loss(xr, xb).item():.4f} '
                f'perplexity {perp:.1f} unused this epoch {len(dead)} | restarts so far {n_restart}')
    torch.save(vq.state_dict(), path)
    return vq.eval()


@torch.no_grad()
def class_vocab(vq, bs=1000):
    """(NK, K) bool: codes covering CLASS_COVER of each known class's code uses on clean training images."""
    H = torch.zeros(NK, vq.K, device=DEV)
    for b in range(0, len(train_idx), bs):
        ib = train_idx[b:b + bs]
        idx = vq.codes(vq.enc(to_t(XTR[ib])))
        y = torch.tensor(TO_K[YTR[ib]], device=DEV)
        H.index_add_(0, y, F.one_hot(idx.flatten(1), vq.K).float().sum(1))
    Hs, order = H.sort(1, descending=True)
    cum = Hs.cumsum(1) / Hs.sum(1, keepdim=True)
    keep_sorted = torch.cat([torch.ones(NK, 1, dtype=torch.bool, device=DEV), cum[:, :-1] < CFG['CLASS_COVER']], 1)
    V = torch.zeros_like(keep_sorted); V.scatter_(1, order, keep_sorted)
    p = H.sum(0) / H.sum(); perp = torch.exp(-(p * (p + 1e-12).log()).sum()).item()
    return V, dict(perplexity=perp, codes_used=int((H.sum(0) > 0).sum()), mean_class_vocab=float(V.sum(1).float().mean()))


# =====================================================================================
# 5. ALLOWED CHANGES T, FITTED PER IMAGE (robust loss), AND RESIDUALS
# =====================================================================================
_g = torch.linspace(-1, 1, 32, device=DEV)
YY, XX = torch.meshgrid(_g, _g, indexing='ij')


def gblur(x, sigma, r=3):
    """separable Gaussian blur, sigma per sample (B,) or float."""
    B, C = x.shape[:2]
    s = torch.as_tensor(sigma, device=x.device, dtype=x.dtype).reshape(-1)
    s = s.expand(B) if s.numel() == 1 else s
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t[None] ** 2 / (2 * s[:, None] ** 2 + 1e-6)); k = k / k.sum(1, keepdim=True)   # (B,2r+1)
    xp = F.pad(x, (r, r, r, r), mode='replicate')
    kx = k[:, None, None, :].repeat_interleave(C, 0)
    y = F.conv2d(xp.reshape(1, B * C, *xp.shape[2:]), kx, groups=B * C)
    ky = k[:, None, :, None].repeat_interleave(C, 0)
    y = F.conv2d(y, ky, groups=B * C)
    return y.reshape(B, C, 32, 32)


def T_apply(p, x, fam):
    out = x
    if fam >= 2:
        out = gblur(out, 0.05 + 1.5 * torch.sigmoid(p['blur']))
    if fam >= 3:
        L = torch.tanh(p['light'])
        out = out * torch.exp(0.5 * (L[:, 0, None, None] * XX + L[:, 1, None, None] * YY) +
                              0.3 * L[:, 2, None, None] * (XX ** 2 + YY ** 2))[:, None]
    if fam >= 1:
        out = torch.exp(p['gain'])[:, :, None, None] * (out - 0.5) + 0.5 + p['off'][:, :, None, None]
    return out


def resid_map(a, b):
    return (gblur(a, 0.7) - gblur(b, 0.7)).abs().mean(1)          # (B,32,32), blur damps pixel noise


def fit_T(r, x, fam, steps):
    B = len(r)
    p = dict(gain=torch.zeros(B, 3, device=DEV), off=torch.zeros(B, 3, device=DEV),
             blur=torch.full((B,), -3.0, device=DEV), light=torch.zeros(B, 3, device=DEV))
    if fam == 0:
        return p
    with torch.no_grad():
        p['gain'].copy_(torch.log(x.std((2, 3)) / (r.std((2, 3)) + 1e-3) + 1e-3).clamp(-2, 2))
        p['off'].copy_(x.mean((2, 3)) - 0.5 - p['gain'].exp() * (r.mean((2, 3)) - 0.5))
    for v in p.values():
        v.requires_grad_(True)
    opt = torch.optim.Adam(list(p.values()), lr=0.05)
    for _ in range(steps):
        c = resid_map(T_apply(p, r, fam), x)
        sc = (c.flatten(1).median(1).values.detach() * 3 + 1e-4)[:, None, None]
        loss = (sc ** 2 * (c / sc) ** 2 / (1 + (c / sc) ** 2)).mean((1, 2)).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return {k: v.detach() for k, v in p.items()}


def residual_score(r, x, fam):
    """image-level residual after fitting T: mean over pixels."""
    p = fit_T(r, x, fam, CFG['FIT_STEPS'])
    with torch.no_grad():
        return resid_map(T_apply(p, r, fam).clamp(-0.5, 1.5), x).mean((1, 2))


def vq_scores(vq, V, x_u8, logits, fams, bs=500):
    """Returns dict name -> (N,) for free, class top-1, class top-k, each for every family in fams."""
    out = {}
    topk = logits.topk(CFG['TOPK'], 1).indices
    for b in range(0, len(x_u8), bs):
        x = to_t(x_u8[b:b + bs])
        with torch.no_grad():
            ze = vq.enc(x)
            recs = {'free': vq.decode_codes(vq.codes(ze))}
            for j in range(CFG['TOPK']):
                recs[f'c{j}'] = vq.decode_codes(vq.codes(ze, V[topk[b:b + bs, j]]))
        for fam in fams:
            res = {k: residual_score(r, x, fam) for k, r in recs.items()}
            cls = torch.stack([res[f'c{j}'] for j in range(CFG['TOPK'])], 1)
            for name, v in [('vq_free', res['free']), ('vq_cls1', res['c0']), (f'vq_cls{CFG["TOPK"]}', cls.min(1).values)]:
                out.setdefault(f'{name}|T{fam}', []).append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


# =====================================================================================
# 6. METRICS
# =====================================================================================
def osr_metrics(score, is_unk, correct_known):
    y = is_unk.astype(int)
    fpr, tpr, _ = roc_curve(y, score)
    r = dict(auroc=float(roc_auc_score(y, score)), aupr=float(average_precision_score(y, score)),
             fpr95=float(fpr[min(np.searchsorted(tpr, 0.95), len(fpr) - 1)]))
    sk, su = score[~is_unk], score[is_unk]
    thr = np.quantile(np.r_[sk, su], np.linspace(0, 1, 400))
    ccr = np.array([(correct_known & (sk <= t)).mean() for t in thr]); fp = np.array([(su <= t).mean() for t in thr])
    o = np.argsort(fp)
    trap = getattr(np, 'trapezoid', None) or np.trapz
    r['oscr'] = float(trap(ccr[o], fp[o]))
    return r


def zstats(v):
    med = float(np.median(v)); mad = float(np.median(np.abs(v - med))) + 1e-8
    return med, mad


# =====================================================================================
# 7. RUN: every seed -> classifier, VQ-VAEs, scores on every condition
# =====================================================================================
def run_seed(seed):
    done_path = os.path.join(CFG['WORK'], f'results_seed{seed}.json')
    if os.path.exists(done_path):
        log(f'seed {seed} already done, loading'); return json.load(open(done_path))
    clf = train_classifier(seed)
    tr_logits, tr_feat = logits_feats(clf, XTR[train_idx])
    va_logits, va_feat = logits_feats(clf, XTR[val_idx])
    va_acc = float((va_logits.argmax(1).cpu().numpy() == TO_K[YTR[val_idx]]).mean())
    log(f'seed {seed}: clean validation accuracy {va_acc:.3f} | {mem_str()}')

    def base_scores(logits, feats):
        pr = logits.softmax(1)
        s = {'msp': -pr.max(1).values, 'maxlogit': -logits.max(1).values, 'energy': -torch.logsumexp(logits, 1)}
        sims = []
        for b in range(0, len(feats), 1000):
            sims.append((feats[b:b + 1000] @ tr_feat.T).topk(CFG['KNN_K'], 1).values[:, -1])
        s['knn'] = -torch.cat(sims)
        return {k: v.cpu().numpy() for k, v in s.items()}

    VQS = {K: train_vq(K, seed) for K in CFG['VQ_CODEBOOKS']}
    VOC = {}
    usage = {}
    for K, vq in VQS.items():
        VOC[K], usage[K] = class_vocab(vq)
        log(f'VQ K={K}: {usage[K]}')
    fams_main = [0, CFG['T_FAMILY']]
    fams_primary = sorted(set([0, 1, 2, 3])) if (CFG['T_SWEEP'] and seed == CFG['SEEDS'][0]) else fams_main

    def all_scores(x_u8, logits, feats):
        S = base_scores(logits, feats)
        for K, vq in VQS.items():
            fams = fams_primary if K == CFG['PRIMARY_K'] else fams_main
            for k, v in vq_scores(vq, VOC[K], x_u8, logits, fams).items():
                S[f'{k.split("|")[0]}@{K}|{k.split("|")[1]}'] = v
        return S

    # standardisation statistics from CLEAN KNOWN VALIDATION images only
    S_val = all_scores(XTR[val_idx], va_logits, va_feat)
    Z = {k: zstats(v) for k, v in S_val.items()}

    def add_sums(S):
        z = {k: (v - Z[k][0]) / Z[k][1] for k, v in S.items()}
        TF = CFG['T_FAMILY']
        for K in CFG['VQ_CODEBOOKS']:
            for vqn in ['vq_free', f'vq_cls{CFG["TOPK"]}', 'vq_cls1']:
                key = f'{vqn}@{K}|T{TF}'
                for b in ['maxlogit', 'knn', 'energy']:
                    S[f'{b} + {key}'] = z[b] + z[key]
        S['maxlogit + knn'] = z['maxlogit'] + z['knn']
        return S

    out = {'val_acc': va_acc, 'usage': usage, 'conditions': {}}
    for c, s in CONDS:
        x = COND_X[(c, s)]
        lg, fe = logits_feats(clf, x)
        pred = lg.argmax(1).cpu().numpy()
        correct = (pred == TO_K[Y_EVAL])[~IS_UNK]
        S = add_sums(all_scores(x, lg, fe))
        out['conditions'][f'{c}@{s}'] = dict(acc=float(correct.mean()),
                                             scores={k: osr_metrics(v, IS_UNK, correct) for k, v in S.items()})
        log(f'seed {seed} {c}@{s}: acc {correct.mean():.3f} | AUROC maxlogit '
            f'{out["conditions"][f"{c}@{s}"]["scores"]["maxlogit"]["auroc"]:.3f} | {mem_str()}')
    write_json(out, f'results_seed{seed}.json')
    del VQS, clf; gc.collect()
    if DEV == 'cuda':
        torch.cuda.empty_cache()
    return out


RES = {seed: run_seed(seed) for seed in CFG['SEEDS']}


# =====================================================================================
# 8. SUMMARY TABLES (mean over seeds; +- is the std over seeds)
# =====================================================================================
def group_mean(res, key, metric, sev):
    conds = ['clean@0'] if sev == 0 else [f'{c}@{sev}' for c in CFG['CORRUPTIONS']]
    return float(np.mean([res['conditions'][cd]['scores'][key][metric] for cd in conds]))


def has(s, key):
    return key in RES[s]['conditions']['clean@0']['scores']


def cell(key, metric, sev):
    v = [group_mean(RES[s], key, metric, sev) for s in RES if has(s, key)]
    return f'{np.mean(v):.3f}' + (f'±{np.std(v):.3f}' if len(v) > 1 else '      ')


SEVS = [0] + CFG['SEVERITIES']
hdr = ''.join(f'{("clean" if s == 0 else f"sev {s}"):>14s}' for s in SEVS)
TF, PK, TK = CFG['T_FAMILY'], CFG['PRIMARY_K'], CFG['TOPK']
summary = {}


def table(title, keys, metric='auroc'):
    print(f'\n==== {title} | {metric.upper()} (corruptions averaged within each severity; seeds {list(RES)}) ====')
    print(f'{"score":42s}{hdr}')
    for k in keys:
        if any(has(s, k) for s in RES):
            print(f'{k:42s}' + ''.join(f'{cell(k, metric, sv):>14s}' for sv in SEVS))
            summary.setdefault(metric, {})[k] = {sv: [group_mean(RES[s], k, metric, sv) for s in RES if has(s, k)]
                                                 for sv in SEVS}


print(f'\n==== split {CFG["SPLIT"]} | unknown classes {UNK} ====')
print('closed-set accuracy on known classes:', '  '.join(
    f'{("clean" if sv == 0 else f"sev {sv}")}: ' + f"{np.mean([np.mean([RES[s]['conditions'][cd]['acc'] for cd in (['clean@0'] if sv == 0 else [f'{c}@{sv}' for c in CFG['CORRUPTIONS']])]) for s in RES]):.3f}"
    for sv in SEVS))
for s in RES:
    print(f'seed {s} code usage:', {K: RES[s]['usage'][str(K)] if str(K) in RES[s]['usage'] else RES[s]['usage'][K] for K in CFG['VQ_CODEBOOKS']})

PRIMARY = ['msp', 'maxlogit', 'energy', 'knn',
           f'vq_free@{PK}|T{TF}', f'vq_cls{TK}@{PK}|T{TF}',
           f'maxlogit + vq_cls{TK}@{PK}|T{TF}', f'knn + vq_cls{TK}@{PK}|T{TF}', 'maxlogit + knn']
table('PRIMARY COMPARISONS (fixed in advance)', PRIMARY)
table('PRIMARY COMPARISONS (fixed in advance)', PRIMARY, 'fpr95')
cap = []
for K in CFG['VQ_CODEBOOKS']:
    cap += [f'vq_free@{K}|T{TF}', f'vq_cls1@{K}|T{TF}', f'vq_cls{TK}@{K}|T{TF}', f'vq_free@{K}|T0', f'vq_cls{TK}@{K}|T0',
            f'maxlogit + vq_cls{TK}@{K}|T{TF}', f'knn + vq_cls{TK}@{K}|T{TF}']
table('CAPACITY SWEEP (codebook size K; T0 = no allowed changes)', cap)
fam = [f'{n}@{PK}|T{f}' for n in ['vq_free', f'vq_cls{TK}'] for f in range(4)]
table(f'ALLOWED CHANGES T (K={PK}, first seed only where T_SWEEP)', fam)
table('OSCR (open-set classification rate)', PRIMARY, 'oscr')
write_json(dict(config=CFG, unknown_classes=UNK, summary=summary), 'results.json')
log('done. Results in', CFG['WORK'])
