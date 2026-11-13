import os
import numpy as np
from PIL import Image

D = '/home/claude/knit/data/dataset'
N = ['K', 'P', 'T', 'M', 'FR1', 'FR2', 'FL1', 'FL2', 'BR1', 'BR2', 'BL1', 'BL2',
     'XR+', 'XR-', 'XL+', 'XL-', 'S']
GROUPS = {
    'Tuck (T)': [2],
    'Miss (M)': [3],
    'Front transfers (FR,FL)': [4, 5, 6, 7],
    'Back transfers (BR,BL)': [8, 9, 10, 11],
    'Cross (XR,XL)': [12, 13, 14, 15],
    'Stack (S)': [16],
}


def split(name):
    return open(f'{D}/{name}.txt').read().split()


def label(n):
    return np.array(Image.open(f'{D}/instruction/{n}.png')).astype(np.int64)


def render(n):
    return np.asarray(Image.open(f'{D}/rendering/{n}.jpg').convert('L'), np.float32) / 255.


def real(n, gray=True):
    im = Image.open(f'{D}/real/160x160/rgb/{n}.jpg')
    im = im.convert('L') if gray else im.convert('RGB')
    return np.asarray(im, np.float32) / 255.


def real_render_pair(r):
    """Return (render aligned to real r's label orientation, label) or None."""
    base = r.replace('_front', '').replace('_back', '')
    if r.endswith('_back') or not os.path.exists(f'{D}/rendering/{base}.jpg'):
        return None
    if not os.path.exists(f'{D}/instruction/{r}.png'):
        return None
    a, B = label(r), label(base)
    img = render(base)
    if (a == B).all():
        return img, a
    if (a == B[:, ::-1]).all():
        return img[:, ::-1].copy(), a
    return None
