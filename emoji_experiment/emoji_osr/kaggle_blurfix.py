"""Kaggle runner for the re-run with the repaired blur fit. Needs a GPU and Internet On (it downloads the emoji images).

    python kaggle_blurfix.py a      main, beyond (+ RGB patch model), style_nt, style_no
    python kaggle_blurfix.py b      strong_aug, no_jitter, lab, beyond_mild, beyond_narrow

First blur_check.py (stops the job if the blur is not recovered) and the quick test. Outputs go to
/kaggle/working/blurfix/; checkpoints and per-cell scores are kept, since the photo scoring needs them."""
import json
import os
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'emoji_data')
W = os.environ.get('BLURFIX_OUT', '/kaggle/working/blurfix')
PARTS = {'a': ['main', 'beyond', 'style_nt', 'style_no'],
         'b': ['strong_aug', 'no_jitter', 'lab', 'beyond_mild', 'beyond_narrow']}
SOURCES = {'noto': 'https://raw.githubusercontent.com/googlefonts/noto-emoji/main/2D/png/128/emoji_u{}.png',
           'noto3d': 'https://raw.githubusercontent.com/googlefonts/noto-emoji/main/3D/png/128/emoji_u{}.png',
           'twemoji': 'https://raw.githubusercontent.com/jdecked/twemoji/main/assets/72x72/{}.png',
           'openmoji': 'https://raw.githubusercontent.com/hfg-gmuend/openmoji/master/color/72x72/{}.png'}


def get_images():
    """The images of fetch_emoji.py for the committed pool.json, which is only read: the splits depend on it."""
    pool = json.load(open(os.path.join(DATA, 'meta', 'pool.json'), encoding='utf-8'))
    jobs = [(s, e['cp']) for s in SOURCES for e in pool if s != 'noto3d' or e.get('has_noto3d')]

    def get(job):
        s, cp = job
        p = os.path.join(DATA, s, cp.lower() + '.png')
        if os.path.exists(p) and os.path.getsize(p):
            return
        for t in range(4):
            try:
                b = urllib.request.urlopen(SOURCES[s].format(cp.upper() if s == 'openmoji' else cp.lower()), timeout=60).read()
                break
            except OSError:
                if t == 3:
                    raise
        with open(p, 'wb') as f:
            f.write(b)
    for s in SOURCES:
        os.makedirs(os.path.join(DATA, s), exist_ok=True)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(get, jobs))
    print('images', len(jobs), 'for a pool of', len(pool), flush=True)


def run(*cmd):
    print('===', *[os.path.basename(c) for c in cmd], flush=True)
    return subprocess.run([sys.executable, *cmd]).returncode


def board(name, out, *extra):
    cfg = json.load(open(os.path.join(HERE, 'configs', name + '.json'), encoding='utf-8'))
    cfg['DATA'] = os.path.abspath(DATA)
    cp = os.path.join(W, out + '_config.json')
    json.dump(cfg, open(cp, 'w'))
    return run(os.path.join(HERE, 'board_osr.py'), '--config', cp, '--out', os.path.join(W, out), *extra), cp


if __name__ == '__main__':
    names = PARTS[sys.argv[1]]
    os.makedirs(W, exist_ok=True)
    get_images()
    if run(os.path.join(HERE, 'blur_check.py'), '--data', DATA, '--out', os.path.join(W, 'blur_check.json')):
        sys.exit('the blur is not recovered: not starting the runs')
    if board('main', 'quick', '--quick')[0]:
        sys.exit('quick test failed: not starting the runs')
    failed = []
    for n in names:
        rc, cp = board(n, n)
        if rc == 0 and n in ('main', 'beyond'):
            rc = run(os.path.join(HERE, 'patch_rgb_check.py'), os.path.join(W, n), cp)
        if rc:
            failed.append(n)
    sys.exit(f'failed: {failed}' if failed else 0)
