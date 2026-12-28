# Emoji board: open set recognition under domain shift

The knitting method on a 6x6 board of holes. Each hole is empty or holds one emoji. A classifier trained on
Google Noto 2D drawings labels each hole. Our score renders the predicted board with the canonical Noto
sprites, fits global photo changes T (per-channel colour, lighting field, blur, affine) with a robust loss,
and takes the leftover per hole. Unknown objects are emoji the classifier never saw.

| Knitting | Emoji board |
|---|---|
| 20x20 stitch grid | 6x6 holes |
| 13 known stitch types | about 58 known emoji + empty |
| Cross (novel) / Tuck-Miss (lookalike) held out | far unknowns (other Unicode subgroups) / near unknowns (siblings of known emoji) |
| synthetic render -> real photo | Noto 2D -> photometric shift, cast shadow + noise + JPEG, other artists' styles |
| patch-copy renderer | exact renderer (canonical sprites, no placement jitter) |

## Files

| Path | Contents |
|---|---|
| `fetch_emoji.py` | Builds the pool (single-codepoint emoji, Unicode <= 11, from Animals & Nature, Food & Drink, Objects, Activities) and downloads Noto 2D, Noto 3D, Twemoji and OpenMoji PNGs |
| `board_osr.py` | The whole experiment: split, boards, shifts, classifier, T fit, scores, metrics, summary |
| `configs/` | `main.json` (defaults), `strong_aug.json`, `no_jitter.json`, `lab.json` |

## Running

```bash
python3 -I fetch_emoji.py --data ../emoji_data                     # once, about 1 minute
python board_osr.py --out ../emoji_runs/preview --preview          # one board in every condition
python board_osr.py --out ../emoji_runs/quick --quick               # smoke test, about 2 minutes
python board_osr.py --config configs/main.json --out ../emoji_runs/main   # 3 seeds, about 2.5 hours on 4 CPU cores
```

Outputs: `run_log.txt`, `results.json` (every score and metric per seed, unknown type and condition),
`summary.txt` (mean ± std over seeds), `run_config.json`, example figures. Re-running with the same output
folder skips finished seeds.

## Design decisions fixed before any result

* **Split** (per seed): 10 random Unicode subgroups, at most 8 emoji each; 75% known, 25% near unknowns.
  Far unknowns: 20 emoji from subgroups with no known member. A check stops the run if an unknown is known.
* **Test boards**: half contain 2 to 4 unknown objects. The same board programs are rendered in every
  condition, so conditions are compared on identical boards.
* **Scored cells**: holes that contain an object (empty holes are excluded).
* **Primary comparison**: max logit vs ours = L1 leftover (RGB), T family 3, top-1 render, and their sum.
  Metric: WIN (within-board AUROC). Sums standardise each score with clean known validation cells only.
* **Training augmentation**: allowed changes at severity 0.25 (test severities 1/3/5 are 0.33/0.67/1.0).
  `strong_aug.json` trains on the full range instead, to check that the gain is not only a weak classifier.

## Scores

`maxlogit`, `msp`, `energy`, `knn` (distance to the 50th neighbour in penultimate features) are baselines.
`L1`, `LCN`, `ORIENT` are leftovers after fitting T. `|top3`: minimum leftover over the classifier's top 3
candidates per hole. `|oracle`: rendered with the true labels of known objects (ceiling). `|famK`: T family K
(0 none, 1 colour, 2 + lighting and blur, 3 + affine). `a+b`: sum of standardised scores.

## Patch-model baseline (added 2026-12-26, before its results were seen)

The knitting handover found that a low-capacity PCA patch model, with no predictor and no renderer, matched or beat
the leftover there, and asked for it in any paper. Here it is PCA of each cell's 16x16 window of LCN-normalised
luminance, fitted on 400 training boards as rendered (`patch<k>`) or with the classifier's training augmentation
applied (`patchA<k>`), scored by reconstruction error, for k in 2, 4, 8, 16, 32 (main: k = 8).

**Bar, fixed before running:** the leftover is worth adding if max logit + patch model (k = 8) + leftover beats
max logit + patch model (k = 8) by at least 0.02 WIN, for L1 (the pre-registered distance) and ORIENT. Also reported:
the best combination without the leftover in each condition (max logit, kNN, max logit + kNN, max logit + patch).

## Blur fix (28 Dec 2026)

Until this date `fit_T()` never fitted the blur: it started at 0.12 pixels (0.22 with `FIT_BOUND` 2.2), where the gradient
is zero, and stayed there. It now starts at 1 pixel (`FIT_BLUR_START`); nothing else in the fit changed. `blur_check.py`
compares the fitted blur with the true one on boards of known objects, and `kaggle_blurfix.py` repeats all nine
configurations. Results in `kaggle/` to `kaggle4/` and `photo_scores*/` were made before the fix. Max logit, kNN and the
patch model do not use the fit, so they should come out as before. The photos need re-scoring with the new checkpoints.

Results after the fix: `../emoji_runs/blurfix/runs/` (seeds 0-2, one T4 session per half; `blur_check.json` is the blur
check). Fitted against true blur: correlation 0.94 at severity 5 (`main`), 0.81 at severity 9 (`beyond`). On boards without
blur the fit still settles near 0.7 pixels. Far unknowns, WIN gain of max logit + ORIENT over max logit, before and after:
`main` inT3 0.035 / 0.037, inT5 0.070 / 0.072; `beyond` inT5 0.016 / 0.017, inT7 0.040 / 0.047, inT9 0.056 / 0.071.
