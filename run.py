#!/usr/bin/env python3
"""Run one experiment from a config file.

Examples
    python run.py --config configs/quick.json --data /path/to/dataset
    python run.py --config configs/main_setting_a.json --data /path/to/dataset --checkpoints checkpoints/
    # on Kaggle, --data can be omitted: the dataset is found under /kaggle/input

Everything the run produces (logs, results.json, run_config.json, checkpoints, figures) goes to --out
(default: outputs/<config name>). Re-running with the same --out resumes from what is already there.
"""
import argparse
import os
import runpy
import shutil
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--config', required=True, help='JSON file in configs/ (any CFG key of src/knit_osr.py)')
p.add_argument('--data', default=None,
               help='folder that contains rendering/, instruction/ and real/ (default: search /kaggle/input)')
p.add_argument('--out', default=None, help='output folder (default: outputs/<config name>)')
p.add_argument('--checkpoints', default=None,
               help='folder with predictor.pt / base_seed*.pt and their .meta.json files; they are reused when '
                    'their settings match the config, otherwise ignored')
p.add_argument('--quick', action='store_true', help='tiny smoke test, a few minutes on CPU')
a = p.parse_args()

name = os.path.splitext(os.path.basename(a.config))[0] + ('_quick' if a.quick else '')
out = os.path.abspath(a.out or os.path.join(ROOT, 'outputs', name))
os.makedirs(out, exist_ok=True)

if a.checkpoints:
    for f in sorted(os.listdir(a.checkpoints)):
        if f.endswith('.pt') or f.endswith('.pt.meta.json'):
            dst = os.path.join(out, f)
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(a.checkpoints, f), dst)
                print('using checkpoint', f)

try:
    sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    sha += '-dirty' if dirty else ''
except Exception:
    sha = 'unknown'

os.environ['KNIT_CONFIG'] = os.path.abspath(a.config)
os.environ['KNIT_WORK'] = out
os.environ['KNIT_GIT_SHA'] = sha
if a.data:
    os.environ['KNIT_DATA'] = os.path.abspath(a.data)
if a.quick:
    os.environ['KNIT_QUICK'] = '1'

print(f'config {a.config} | output {out} | git {sha}')
import json
script = json.load(open(a.config)).get('SCRIPT', 'knit_osr')     # cifar configs set "SCRIPT": "cifar_osr"
runpy.run_path(os.path.join(ROOT, 'src', script + '.py'), run_name='__main__')
