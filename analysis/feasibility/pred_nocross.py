"""Quick CPU predictor: per-cell patch classifier trained on synthetic renders only (with augmentation)."""
import time, json, numpy as np, jax, jax.numpy as jnp, optax, flax.linen as nn
from scipy.ndimage import gaussian_filter
from common import *
rng = np.random.default_rng(0); t0 = time.time()
HELD = [12, 13, 14, 15]
PAD, C = 16, 40                       # 40x40 window = cell +- 2 cells of context
train = split('train_synt')
REN = np.stack([np.asarray(Image.open(f'{D}/rendering/{n}.jpg').convert('L')) for n in train])
LAB = np.stack([label(n) for n in train]).astype(np.int32)
print('loaded', REN.shape, f'{time.time()-t0:.0f}s', flush=True)

def norm(img):
    return (img - img.mean()) / (img.std() + 1e-3)

def augment(img):
    img = img.astype(np.float32) / 255.
    g = rng.uniform(0.3, 1.3); img = (img - 0.5) * g + 0.5 + rng.uniform(-0.25, 0.25)
    if rng.random() < 0.5: img = np.clip(img, 1e-3, 1) ** rng.uniform(0.6, 1.6)
    img = gaussian_filter(img, rng.uniform(0, 2.0))
    fuzz = gaussian_filter(rng.normal(0, 1, img.shape), rng.uniform(0.5, 1.2))
    img = img + fuzz * rng.uniform(0, 0.12) + rng.normal(0, rng.uniform(0, 0.05), img.shape)
    yy, xx = np.mgrid[0:160, 0:160] / 160.
    img = img * np.exp(rng.uniform(-0.4, 0.4) * xx + rng.uniform(-0.4, 0.4) * yy)
    return norm(img)

def crops(img, cells):
    p = np.pad(img, PAD, mode='reflect')
    return np.stack([p[y * 8:y * 8 + C, x * 8:x * 8 + C] for y, x in cells])

# class-balanced-ish sampling weights (sqrt inverse frequency)
freq = np.bincount(LAB.ravel(), minlength=17) + 1
w_cls = 1 / np.sqrt(freq); w_cls[HELD] = 0

class Net(nn.Module):
    @nn.compact
    def __call__(self, x, train=True):
        x = x[..., None]
        for ch in (16, 32, 64):
            x = nn.relu(nn.Conv(ch, (3, 3))(x)); x = nn.relu(nn.Conv(ch, (3, 3))(x))
            x = nn.max_pool(x, (2, 2), (2, 2))
        x = x.mean((1, 2))
        return nn.Dense(17)(nn.relu(nn.Dense(128)(x)))

net = Net(); params = net.init(jax.random.PRNGKey(0), jnp.zeros((1, C, C)))
steps = 1500; sched = optax.cosine_decay_schedule(2e-3, steps)
opt = optax.adam(sched); st = opt.init(params)

@jax.jit
def step(params, st, x, y):
    def loss(p):
        lo = net.apply(p, x)
        return optax.softmax_cross_entropy_with_integer_labels(lo, y).mean()
    l, g = jax.value_and_grad(loss)(params)
    u, st = opt.update(g, st, params)
    return optax.apply_updates(params, u), st, l

B = 256
for it in range(steps):
    xs, ys = [], []
    for _ in range(8):                                   # 8 images x 32 cells per batch
        i = rng.integers(len(REN)); img = augment(REN[i]); a = LAB[i]
        from scipy.ndimage import binary_dilation
        bad = binary_dilation(np.isin(a, HELD), np.ones((5, 5)))
        pw = w_cls[a].ravel() * (~bad).ravel()
        if pw.sum() == 0: continue
        pw /= pw.sum()
        cells = rng.choice(400, 32, p=pw)
        cells = np.stack([cells // 20, cells % 20], 1)
        xs.append(crops(img, cells)); ys.append(a[cells[:, 0], cells[:, 1]])
    params, st, l = step(params, st, jnp.array(np.concatenate(xs)), jnp.array(np.concatenate(ys)))
    if it % 100 == 0: print(it, float(l), f'{time.time()-t0:.0f}s', flush=True)

pred = jax.jit(lambda x: net.apply(params, x))
def evaluate(names, loader):
    T1 = T3 = TOL = 0; n = 0; per = np.zeros((17, 3)); 
    for nm in names:
        img = norm(loader(nm)); a = label(nm)
        cells = np.stack(np.mgrid[0:20, 0:20], -1).reshape(-1, 2)
        lo = np.array(pred(jnp.array(crops(img, cells)))).reshape(20, 20, 17)
        top = np.argsort(-lo, -1)
        t1 = top[..., 0] == a; t3 = (top[..., :3] == a[..., None]).any(-1)
        pa = np.pad(a, 1, mode='edge')
        tol = np.zeros_like(t1)
        for dy in range(3):
            for dx in range(3):
                tol |= top[..., 0] == pa[dy:dy + 20, dx:dx + 20]
        for k in range(17):
            m = a == k; per[k] += [m.sum(), t1[m].sum(), t3[m].sum()]
        T1 += t1.sum(); T3 += t3.sum(); TOL += tol.sum(); n += a.size
    return T1 / n, T3 / n, TOL / n, per

import pickle
pickle.dump(jax.device_get(params), open('pred_nocross_params.pkl', 'wb'))
real_all = sorted(f[:-4] for f in os.listdir(f'{D}/real/160x160/rgb') if os.path.exists(f'{D}/instruction/{f[:-4]}.png'))
LOG = []
for nm in real_all:
    img = norm(real(nm)); cells = np.stack(np.mgrid[0:20, 0:20], -1).reshape(-1, 2)
    LOG.append(np.array(pred(jnp.array(crops(img, cells)))).reshape(20, 20, 17))
np.savez_compressed('pred_nocross_real_logits.npz', names=np.array(real_all), logits=np.stack(LOG).astype(np.float32))
print('saved logits', f'{time.time()-t0:.0f}s', flush=True)
res = {}
s1, s3, stol, sper = evaluate(split('val_synt'), lambda n: render(n))
real_names = sorted(f[:-4] for f in os.listdir(f'{D}/real/160x160/rgb') if os.path.exists(f'{D}/instruction/{f[:-4]}.png'))
r1, r3, rtol, rper = evaluate(real_names, lambda n: real(n))
print(f'\nSYNTHETIC val: top1 {s1:.3f} top3 {s3:.3f} top1 within 1 cell {stol:.3f}')
print(f'REAL (all {len(real_names)} photos): top1 {r1:.3f} top3 {r3:.3f} top1 within 1 cell {rtol:.3f}')
print(f"{'type':5s} {'n real':>8s} {'real top1':>9s} {'real top3':>9s} {'syn top1':>9s}")
for k in range(17):
    if rper[k, 0] > 0:
        print(f'{N[k]:5s} {int(rper[k,0]):8d} {rper[k,1]/rper[k,0]:9.3f} {rper[k,2]/rper[k,0]:9.3f} {sper[k,1]/max(sper[k,0],1):9.3f}')
bal = lambda per: np.mean([per[k, 1] / per[k, 0] for k in range(17) if per[k, 0] > 50])
print(f'balanced top1: synthetic {bal(sper):.3f} real {bal(rper):.3f}')
json.dump(dict(syn=[s1, s3, stol], real=[r1, r3, rtol], real_per=rper.tolist(), syn_per=sper.tolist()), open('pred_nocross.json', 'w'))
print(f'done {time.time()-t0:.0f}s')
