"""Kaggle runner for twin_calib.py. Needs a GPU and Internet On (it downloads the emoji sprites once).

    python kaggle_twins.py pilot      quick test, then seed 0 on both configs
    python kaggle_twins.py pilot2     the same with the repaired fit of T (the first pilot used FIT='board')
    python kaggle_twins.py test       seeds 3, 4, 5 on both configs: run once, after the pilot settings are frozen

Outputs go to /kaggle/working/twins/<pilot|pilot2|test>/<config>/; finished seeds are reused on a re-run."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
W = '/kaggle/working/twins'
stage = sys.argv[1]
seeds = {'pilot': '0', 'pilot2': '0', 'test': '3,4,5'}[stage]


def run(cfg, out, *extra):
    cmd = [sys.executable, os.path.join(HERE, 'twin_calib.py'), '--config', os.path.join(HERE, 'configs', cfg + '.json'),
           '--out', os.path.join(W, out), *extra]
    print('===', ' '.join(cmd[1:]), flush=True)
    if subprocess.run(cmd).returncode:
        sys.exit(f'{out} failed')


if stage != 'test':
    run('twin_main', 'quick', '--quick')
for c in ('twin_main', 'twin_beyond'):
    run(c, f'{stage}/{c}', '--seeds', seeds)
