"""Compact comparison across runs: max logit vs max logit + ours (L1 primary, ORIENT secondary), with the
gain computed per seed (paired: same boards, same classifier) and counted over seeds."""
import json, sys, os
import numpy as np
runs = sys.argv[1:]
for path in runs:
    R = json.load(open(os.path.join(path, 'results.json')))
    seeds = sorted(R)
    print(f'\n##### {os.path.basename(path.rstrip("/"))}  (seeds {",".join(seeds)}; WIN; gain = combined - max logit, per seed)')
    for kind in ('far', 'near'):
        print(f'--- {kind} ---')
        print(f'{"condition":14s} {"acc":>5s} {"maxlogit":>9s} {"knn":>6s} {"ml+L1":>6s} {"gain L1 [per seed]":>26s} {"ml+ORI":>7s} {"gain ORI":>9s} {"ORI":>6s}')
        conds = [k.split('/', 1)[1] for k in R[seeds[0]] if k.startswith(kind + '/')]
        for c in conds:
            g = lambda s: np.array([R[sd][f'{kind}/{c}'][s]['win'] for sd in seeds])
            acc = np.mean([R[sd][f'{kind}/{c}']['_acc'] for sd in seeds])
            ml, l1, ori = g('maxlogit'), g('maxlogit+L1'), g('maxlogit+ORIENT')
            d1, d2 = l1 - ml, ori - ml
            per = ' '.join(f'{v:+.3f}' for v in d1)
            print(f'{c:14s} {acc:5.2f} {ml.mean():9.3f} {g("knn").mean():6.3f} {l1.mean():6.3f} {d1.mean():+7.3f} [{per}] '
                  f'{ori.mean():7.3f} {d2.mean():+6.3f}{"*" if (d2 > 0).all() else " "}{"" } {g("ORIENT").mean():6.3f}')
