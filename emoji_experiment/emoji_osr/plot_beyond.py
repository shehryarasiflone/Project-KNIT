"""Headline figure for the beyond-training-severity runs: gain of (max logit + ours) over max logit,
against severity of the in-family shift. Usage:
    .venv/bin/python emoji_osr/plot_beyond.py emoji_runs/kaggle2/runs emoji_runs/kaggle2/gain_vs_severity.png
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root, out = sys.argv[1], sys.argv[2]
RUNS = [  # (folder, legend label, colour) -- categorical slots 1-3, fixed order
    ('beyond',        'strong-aug classifier, wide fit bounds', '#257de0'),
    ('beyond_narrow', 'strong-aug classifier, old fit bounds',  '#f47230'),
    ('beyond_mild',   'mild-aug classifier, wide fit bounds',   '#00b894'),
]
CONDS = [('clean', 0), ('inT5', 5), ('inT7', 7), ('inT9', 9)]
SCORES = [('maxlogit+ORIENT', 'max logit + ORIENT'), ('maxlogit+L1', 'max logit + L1 (pre-registered)')]
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'

R = {name: json.load(open(os.path.join(root, name, 'results.json'))) for name, _, _ in RUNS}

plt.rcParams.update({'font.size': 10, 'text.color': TEXT, 'axes.labelcolor': TEXT2,
                     'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.edgecolor': '#bbbbbb'})
fig, axes = plt.subplots(2, 2, figsize=(10, 7.3), sharex=True, sharey=True)
xs = np.arange(len(CONDS))          # equal spacing: severities are ordinal steps
for i, (score, slabel) in enumerate(SCORES):
    for j, kind in enumerate(('far', 'near')):
        ax = axes[i, j]
        ax.axvspan(1.5, 3.6, color='#f3f3f3', zorder=0, lw=0)
        ax.axhline(0, color='#999999', lw=1, zorder=1)
        for name, label, col in RUNS:
            res = R[name]
            seeds = sorted(res)
            g = np.array([[res[s][f'{kind}/{c}'][score]['win'] - res[s][f'{kind}/{c}']['maxlogit']['win']
                           for c, _ in CONDS] for s in seeds])          # seeds x conditions
            for row in g:                                               # per-seed values, faint
                ax.scatter(xs, row, s=14, color=col, alpha=0.35, lw=0, zorder=2)
            ax.plot(xs, g.mean(0), color=col, lw=2, marker='o', ms=8, mec='white', mew=2,
                    label=label, zorder=3)
        ax.set_title(f'{slabel}  ·  {kind} unknowns', fontsize=10, loc='left', color=TEXT)
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlim(-0.3, 3.6)
        ax.set_xticks(xs, ['clean', '5', '7', '9'])
        if i == 0:
            ax.text(2.55, 0.087, 'past strong-aug training range',
                    ha='center', va='top', fontsize=8.5, color=TEXT2)
        if i == 1:
            ax.set_xlabel('severity of in-family shift (colour, lighting, blur, affine)')
        if j == 0:
            ax.set_ylabel('gain in within-board AUROC\nover max logit alone')
axes[0, 0].set_ylim(-0.02, 0.09)

h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.935))
fig.suptitle('Past the strong-aug training range, the gain grows while the classifier stays accurate,\n'
             'and roughly halves without fit bounds that cover the shift', y=0.99, fontsize=11.5, color=TEXT)
fig.text(0.5, 0.005, 'Lines: mean of 3 seeds; dots: individual seeds. Strong-aug classifier accuracy 1.00 / 0.94 / 0.71 '
         'at severity 5 / 7 / 9; mild-aug classifier 0.61 / 0.28 / 0.14.', ha='center', fontsize=8.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.025, 1, 0.915))
fig.savefig(out, dpi=180, facecolor='white')
print('wrote', out)
