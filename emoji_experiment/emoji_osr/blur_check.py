"""Does fit_T() recover the blur? Fits boards of known objects whose true blur is known, with the old starting point
(where the gradient is zero) and the new one, and compares the fitted blur with the true one. It uses no classifier and
no unknown objects, so it says nothing about, and cannot be tuned on, the open set results.

    python blur_check.py --data ../emoji_data --out ../emoji_runs/blurfix/blur_check.json

Exit code 1 if the new start does not follow the true blur (see PASS below)."""
import argparse
import json
import math
import os
import sys
import tempfile

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--n', type=int, default=128)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'board_osr.py'), encoding='utf-8').read()
src = src[:src.index('# 7. ALL SEEDS')]                              # definitions only; nothing is trained
res = {}
for name, sevs in (('main', (0, 3, 5)), ('beyond', (5, 7, 9))):
    tmp = tempfile.mkdtemp()
    cfg = json.load(open(os.path.join(HERE, 'configs', name + '.json'), encoding='utf-8'))
    cfg['DATA'] = os.path.abspath(a.data)
    cp = os.path.join(tmp, 'config.json')
    json.dump(cfg, open(cp, 'w'))
    sys.argv = ['board_osr.py', '--config', cp, '--out', tmp]
    ns = {'__file__': os.path.join(HERE, 'board_osr.py'), '__name__': 'board_osr_defs'}
    exec(compile(src, 'board_osr.py', 'exec'), ns)
    torch, CFG = ns['torch'], ns['CFG']
    starts = {'old': ns['MAX_SIGMA'] / (1 + math.exp(3)), 'new': CFG['FIT_BLUR_START']}
    known = ns['make_split'](0)[0]
    for sev in sevs:
        m = ns['SEV'].get(sev, 0.0)
        rng = np.random.default_rng(9100 + sev)                      # streams not used by any experiment
        progs, _ = ns['make_programs'](rng, a.n, known, None, 0)
        x0 = ns['to_t'](ns['render_many'](progs, 'noto', rng))
        nat = ns['sample_nat'](a.n, m, rng)
        with torch.no_grad():
            x = ns['T_natural'](nat, x0, 3, rb=ns['shift_r'](m)).clamp(0, 1)
        r = ns['to_t'](np.stack([ns['render_board'](p) for p in progs]))
        true = nat['sigma'].cpu().numpy()
        for k, s0 in starts.items():
            CFG['FIT_BLUR_START'] = s0
            fits = [ns['fit_T'](r[i:i + 32], x[i:i + 32], 3, CFG['FIT_STEPS']) for i in range(0, a.n, 32)]
            fit = {q: torch.cat([f[q] for f in fits]) for q in fits[0]}
            with torch.no_grad():
                left = ns['distances'](ns['T_natural'](fit, r, 3), x)
            s = fit['sigma'].cpu().numpy()
            obj = progs >= 0
            res[f'{name}/{sev}/{k}'] = v = dict(
                start=float(s0), moved=float(np.abs(s - s0).max()), median_abs_error=float(np.median(np.abs(s - true))),
                corr=float(np.corrcoef(s, true)[0, 1]) if true.std() > 0 and s.std() > 1e-4 else 0.0,
                mean_true=float(true.mean()), mean_fit=float(s.mean()),
                known_leftover={d: float(l.cpu().numpy()[obj].mean()) for d, l in left.items()})
            print(f'{name:7s} severity {sev} {k}: start {s0:.2f} | largest move {v["moved"]:.3f} | mean true {v["mean_true"]:.2f} '
                  f'fitted {v["mean_fit"]:.2f} | median error {v["median_abs_error"]:.2f} px | corr {v["corr"]:.2f} | leftover on '
                  'known ' + ' '.join(f'{d} {q:.4f}' for d, q in v['known_leftover'].items()), flush=True)
# PASS, fixed before running: at the strongest shift of each config the new fit follows the true blur and is closer to it
ok = all(res[f'{c}/new']['corr'] >= 0.7 and res[f'{c}/new']['median_abs_error'] < res[f'{c}/old']['median_abs_error']
         for c in ('main/5', 'beyond/9'))
res['pass'] = ok
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(res, open(a.out, 'w'), indent=1)
print('BLUR CHECK', 'PASSED' if ok else 'FAILED', flush=True)
sys.exit(0 if ok else 1)
