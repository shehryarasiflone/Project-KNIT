"""Kaggle notebook entry point: finds the code and emoji data under /kaggle/input, runs the quick test, then
every config in RUNS. Outputs go to /kaggle/working/runs/<config>/ (finished seeds are skipped on re-run)."""
import glob
import json
import os
import subprocess
import sys
import zipfile

W = '/kaggle/working'


def find(name):
    for dp, dn, fn in os.walk('/kaggle/input'):
        if name in fn:
            return os.path.join(dp, name)


code, pool = find('board_osr.py'), find('pool.json')
if not (code and pool):                     # dataset uploaded as zip archives that were not extracted
    for z in glob.glob('/kaggle/input/**/*.zip', recursive=True):
        zipfile.ZipFile(z).extractall(os.path.join(W, 'src', os.path.splitext(os.path.basename(z))[0]))
    for dp, dn, fn in os.walk(os.path.join(W, 'src')):
        code = code or (os.path.join(dp, 'board_osr.py') if 'board_osr.py' in fn else None)
        pool = pool or (os.path.join(dp, 'pool.json') if 'pool.json' in fn else None)
print('code', code, '| pool', pool, flush=True)
data = os.path.dirname(os.path.dirname(pool))
cfg_dir = os.path.join(os.path.dirname(code), 'configs')

RUNS = os.environ.get('EMOJI_RUNS', '').split(',') if os.environ.get('EMOJI_RUNS') else ['beyond', 'main']      # v4: patch-model baseline; earlier: strong_aug, no_jitter, lab, beyond_mild, beyond_narrow, style_nt, style_no
os.makedirs(os.path.join(W, 'runs'), exist_ok=True)
for name in ['quick'] + RUNS:
    cfg = json.load(open(os.path.join(cfg_dir, 'main.json' if name == 'quick' else name + '.json')))
    cfg['DATA'] = data
    cp = os.path.join(W, 'runs', name + '_config.json')
    json.dump(cfg, open(cp, 'w'))
    cmd = [sys.executable, code, '--config', cp, '--out', os.path.join(W, 'runs', name)] + (['--quick'] if name == 'quick' else [])
    print('=== running', name, flush=True)
    r = subprocess.run(cmd)
    print('=== finished', name, 'exit', r.returncode, flush=True)
    if r.returncode != 0 and name == 'quick':
        sys.exit('quick test failed: not starting the full runs')
