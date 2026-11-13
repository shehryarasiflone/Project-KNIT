# Results

All numbers below come from leak-free runs (design-level split, `STRICT_SPLIT=true`), setting A
(predictor trained on synthetic renders only), Cross stitches (XR+, XR-, XL+, XL-) held out as unknown,
config `configs/main_setting_a.json`, one T4 GPU. The run folders are listed in `results/README.md`.
These runs predate the repo: their numbers were transcribed from the printed output and the raw logs
were not kept. Re-running the configs with `run.py` produces full logs.

Test pool: 572 real photos from designs never used in training: all 286 photos that contain unknown
stitches and 286 randomly chosen photos without any. About 5% of stitches are unknown.

**Measures.** WIN: within-photo AUROC (unknown against known stitches of the same photo, averaged over
photos with unknowns), so a score cannot win by flagging whole difficult photos. AUROC, AUPRC, FPR95
(false alarms on known stitches at 95% recall of unknowns), OSCR and H score: all stitches pooled. "img":
photo-level detection of "contains an unknown stitch". "Ours" is the leftover after fitting the allowed
changes (family 4: colour, lighting, blur, affine warp, displacement field).

## 1. Locating unknown stitches (WIN)

| Score | All photos | Front views |
|---|---|---|
| Max logit (baseline) | 0.751 | 0.692 |
| Ours alone, LCN distance | 0.809 | 0.776 |
| Ours alone, orientation distance | 0.802 | 0.736 |
| Max logit + ours (orientation) | 0.827 | 0.768 |
| Max logit + ours (LCN) | 0.822 | 0.778 |
| Ceiling: max logit + ours with true labels | 0.895 | 0.885 |

## 2. All stitches pooled (all photos)

| Measure | Max logit | Max logit + ours (orientation) |
|---|---|---|
| AUROC | 0.750 | 0.806 |
| AUPRC | 0.116 | 0.135 |
| FPR95 (lower is better) | 0.717 | 0.534 |
| OSCR | 0.336 | 0.375 |
| H score | 0.436 | 0.446 |
| Photo-level AUROC | 0.712 | 0.569 |

A second run of the same config gave max logit WIN 0.751 and combined WIN 0.829, FPR95 0.538: the
results repeat to within about 0.01.

## 3. Combination weight (front views, analysis only: computed on the test photos)

| Weight on our score | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| WIN | 0.724 | 0.749 | 0.778 | 0.797 | 0.798 |
| FPR95 | 0.778 | 0.723 | 0.651 | 0.581 | 0.567 |
| Photo-level AUROC | 0.764 | 0.717 | 0.647 | 0.587 | 0.546 |

(max logit + ours, LCN distance.) More weight on our score improves localisation and lowers photo-level
detection. Equal weight (1) is used everywhere else; it was fixed before looking at these numbers.

## 4. Effect of the allowed changes (WIN, all photos)

| Allowed changes | L1 | LCN | Orientation | Max logit + L1 |
|---|---|---|---|---|
| None | 0.736 | 0.734 | 0.817 | 0.801 |
| Colour | 0.796 | 0.769 | 0.828 | 0.835 |
| + lighting and blur | 0.808 | 0.811 | 0.799 | 0.842 |
| + affine warp | 0.807 | 0.814 | 0.798 | 0.841 |
| + displacement field | 0.804 | 0.809 | 0.802 | 0.839 |
| + tone curve | 0.803 | 0.805 | 0.800 | 0.839 |

Fitting the photo conditions helps the brightness-based distances (L1, LCN) by 0.07 to 0.08, almost all
from colour, lighting and blur. The orientation distance is already brightness invariant and is best with
a colour fit only. The same pattern appeared in three separate runs (including two earlier runs that had
the data leak).

## 5. Ruled out: self-training with a regeneration gate

Idea: use the leftover to choose which predicted labels on unlabelled real photos to train on, and keep
unknown stitches out. Config `configs/selftrain_ruled_out.json`, front-view photos, 3 rounds.

* **What held.** The regeneration gate keeps fewer unknown stitches as training labels than confidence or
  consistency filters (21% to 23% against 29% to 33% of unknown stitches kept at a 40% keep rate, three seeds).
* **What failed.** No self-training variant improved on no adaptation across three seeds. Confidence-based
  self-training lost about 0.07 front-view accuracy. Per-type selection made every method worse and our
  gate the worst (about 0.16 lost): the fitted photo changes let renders with invented holes match dark
  yarn, so the gate approved wrong labels and the model learned more of them.
* **Single run with global selection (seed 0, not repeated).** Combined gate: accuracy roughly unchanged,
  WIN with max logit 0.730 to 0.763, while confidence gating lost accuracy. Not confirmed across seeds.

## 6. Predictor (setting A, seed 0)

Top-1 / top-3 on real known stitches: 46% / 87% on all photos, 62% / 93% on front views (back views of the
fabric never appear in the synthetic data). Synthetic validation: 98% / 99.8%.

## Caveats

* One held-out group (Cross). Main tables: one seed, repeated once. Differences under about 0.02 may be noise.
* Photo-level detection: max logit is better than our score.
* Precision stays low (AUPRC about 0.13); at 95% recall about half of known stitches are still flagged.
* Eyelet holes and rope-like stitches are often flagged although they are known.
* The H score threshold comes from synthetic calibration images.
* Prior work combined resynthesis with classifier uncertainty for road scenes (SynBoost, CVPR 2021). Ours
  differs in the synthetic-to-real setting and the explicit fitted model of photo conditions.

## Not yet run (leak-free)

Setting B (`main_setting_b.json`), a second held-out group (`heldout_tuck_miss_setting_a.json`), and the
best-known search and likelihood-ratio score (`search_lr_setting_a.json`, `search_lr_real_setting_a.json`).
