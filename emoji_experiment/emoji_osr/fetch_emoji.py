"""Build the emoji candidate pool from Unicode's emoji-test.txt and download each one in three artists' styles.

Pool: single-codepoint, fully-qualified emoji (Unicode emoji version <= 11, so every set draws them) from
object-like groups. Styles: Google Noto 2D (training + renderer); Noto 3D (shaded), Twemoji and OpenMoji (style-shift tests).
Only emoji that all three sets provide are kept.

    python fetch_emoji.py --data ../emoji_data
"""
import argparse
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

GROUPS = {'Animals & Nature', 'Food & Drink', 'Objects', 'Activities'}
MAX_VERSION = 11.0
SOURCES = {
    # style: (url template, filename case)
    'noto': ('https://raw.githubusercontent.com/googlefonts/noto-emoji/main/2D/png/128/emoji_u{cp}.png', str.lower),
    'noto3d': ('https://raw.githubusercontent.com/googlefonts/noto-emoji/main/3D/png/128/emoji_u{cp}.png', str.lower),
    'twemoji': ('https://raw.githubusercontent.com/jdecked/twemoji/main/assets/72x72/{cp}.png', str.lower),
    'openmoji': ('https://raw.githubusercontent.com/hfg-gmuend/openmoji/master/color/72x72/{cp}.png', str.upper),
}

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
a = ap.parse_args()

pool, group, sub = [], None, None
for line in open(os.path.join(a.data, 'meta', 'emoji-test.txt'), encoding='utf-8'):
    if line.startswith('# group:'):
        group = line.split(':', 1)[1].strip()
    elif line.startswith('# subgroup:'):
        sub = line.split(':', 1)[1].strip()
    elif not line.startswith('#') and 'fully-qualified' in line and group in GROUPS:
        cps = line.split(';')[0].split()
        cps = [c for c in cps if c != 'FE0F']
        m = re.search(r'# (\S+) E(\d+\.\d+) (.+)$', line.strip())
        if len(cps) == 1 and float(m.group(2)) <= MAX_VERSION:
            pool.append(dict(cp=cps[0], char=m.group(1), name=m.group(3), group=group, subgroup=sub,
                             version=float(m.group(2))))
print('candidates', len(pool))


def fetch(job):
    style, e = job
    url, case = SOURCES[style]
    out = os.path.join(a.data, style, e['cp'].lower() + '.png')
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return True
    r = subprocess.run(['curl', '-sSfL', '--retry', '2', '-o', out, url.format(cp=case(e['cp']))],
                       capture_output=True)
    if r.returncode != 0 and os.path.exists(out):
        os.remove(out)
    return r.returncode == 0


for s in SOURCES:
    os.makedirs(os.path.join(a.data, s), exist_ok=True)
jobs = [(s, e) for e in pool for s in SOURCES]
with ThreadPoolExecutor(16) as ex:
    ok = list(ex.map(fetch, jobs))
have = {(s, e['cp']) for (s, e), k in zip(jobs, ok) if k}
for s in SOURCES:
    print(s, sum(1 for e in pool if (s, e['cp']) in have))
REQUIRED = ['noto', 'twemoji', 'openmoji']          # noto3d is used where available
pool = [e for e in pool if all((s, e['cp']) in have for s in REQUIRED)]
for e in pool:
    e['has_noto3d'] = ('noto3d', e['cp']) in have
json.dump(pool, open(os.path.join(a.data, 'meta', 'pool.json'), 'w'), indent=1, ensure_ascii=False)
print('in all three sets', len(pool), '| with noto3d', sum(e['has_noto3d'] for e in pool))
