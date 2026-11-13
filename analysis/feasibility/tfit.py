"""Fit the allowed changes T (render -> real photo) per image, in JAX."""
import jax, jax.numpy as jnp, optax
import numpy as np

H = 160
yy, xx = jnp.meshgrid(jnp.linspace(-1, 1, H), jnp.linspace(-1, 1, H), indexing='ij')


def gauss_blur(img, s):
    s = jnp.maximum(s, 1e-3)
    r = jnp.arange(-6, 7, dtype=jnp.float32)
    k = jnp.exp(-0.5 * (r / s) ** 2); k = k / k.sum()
    img = jax.vmap(lambda row: jnp.convolve(row, k, mode='same'))(img)
    img = jax.vmap(lambda col: jnp.convolve(col, k, mode='same'), in_axes=1, out_axes=1)(img)
    return img


def init_params():
    return dict(gain=jnp.zeros(()), off=jnp.zeros(()), light=jnp.zeros(5), blur=jnp.zeros(()),
                aff=jnp.zeros(6), disp=jnp.zeros((2, 4, 4)))


def apply(p, img, fam):
    """fam: 0 none, 1 colour, 2 +light+blur, 3 +affine, 4 +displacement field."""
    out = img
    if fam >= 3:
        a = jnp.tanh(p['aff']) * jnp.array([0.08, 0.08, 0.08, 0.08, 0.06, 0.06])  # +-8% scale/shear, +-5px shift
        X = (1 + a[0]) * xx + a[1] * yy + a[4]
        Y = a[2] * xx + (1 + a[3]) * yy + a[5]
        if fam >= 4:
            d = jax.image.resize(jnp.tanh(p['disp']) * 0.03, (2, H, H), 'linear')  # +-2.4px
            X = X + d[0]; Y = Y + d[1]
        coords = jnp.stack([(Y + 1) * (H - 1) / 2, (X + 1) * (H - 1) / 2])
        out = jax.scipy.ndimage.map_coordinates(out, coords, order=1, mode='nearest')
    if fam >= 2:
        out = gauss_blur(out, 0.3 + 2.5 * jax.nn.sigmoid(p['blur']))
        L = p['light']
        field = jnp.exp(jnp.tanh(L[0]) * 0.5 * xx + jnp.tanh(L[1]) * 0.5 * yy + jnp.tanh(L[2]) * 0.3 * xx ** 2
                        + jnp.tanh(L[3]) * 0.3 * yy ** 2 + jnp.tanh(L[4]) * 0.3 * xx * yy)
        out = out * field
    if fam >= 1:
        out = jnp.exp(p['gain']) * (out - 0.5) + 0.5 + p['off']
    return out


def cell_leftover(a, b, s=1.0):
    """Blurred L1 per cell over 16x16 windows -> (20,20) (edges use available pixels)."""
    d = jnp.abs(gauss_blur(a, s) - gauss_blur(b, s))
    pad = jnp.pad(d, 4, mode='edge')
    win = jax.lax.reduce_window(pad, 0., jax.lax.add, (16, 16), (8, 8), 'VALID') / 256.
    return win


def make_fitter(fam, steps=150, robust=True):
    opt = optax.adam(0.05)

    def loss(p, ren, photo, s):
        c = cell_leftover(apply(p, ren, fam), photo, s)
        if robust:
            scale = jax.lax.stop_gradient(jnp.median(c)) * 3 + 1e-4
            return jnp.mean(scale ** 2 * (c / scale) ** 2 / (1 + (c / scale) ** 2))   # Geman-McClure
        return jnp.mean(c)

    def fit_one(ren, photo):
        p = init_params()
        # closed-form colour init: match mean and std
        p['gain'] = jnp.log(jnp.std(photo) / (jnp.std(ren) + 1e-4) + 1e-4) if fam >= 1 else p['gain']
        p['off'] = (jnp.mean(photo) - 0.5 - jnp.exp(p['gain']) * (jnp.mean(ren) - 0.5)) if fam >= 1 else p['off']
        st = opt.init(p)

        def step(carry, i):
            p, st = carry
            s = jnp.where(i < steps // 2, 2.0, 1.0)   # coarse to fine
            g = jax.grad(loss)(p, ren, photo, s)
            u, st = opt.update(g, st, p)
            return (optax.apply_updates(p, u), st), None
        if fam >= 1:
            (p, st), _ = jax.lax.scan(step, (p, st), jnp.arange(steps))
        return p, cell_leftover(apply(p, ren, fam), photo, 1.0)

    return jax.jit(jax.vmap(fit_one))
