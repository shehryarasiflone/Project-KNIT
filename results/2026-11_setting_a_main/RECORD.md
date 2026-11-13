# Leak-free setting A, main run (script version 3)

**Source.** Transcribed from the printed output that was pasted into the project chat. The raw log,
`results.json` and figure were not kept (interactive Kaggle session). Re-run `configs/main_setting_a.json`
to regenerate a full record.

Config: setting A, Cross held out, strict design-level split, seed 0, 40 epochs, family 4 for the main
score, families 0 to 5 in the sweep, no LPIPS, one T4 GPU.
Test pool: 572 photos (286 with unknown stitches, 286 without).

## WIN (within-photo AUROC)

| Score | All photos | Front views |
|---|---|---|
| Max logit | 0.751 | 0.692 |
| Ours, LCN | 0.809 | 0.776 |
| Ours, orientation | 0.802 | 0.736 |
| Max logit + ours (orientation) | 0.827 | 0.768 |
| Max logit + ours (LCN) | 0.822 | 0.778 |
| Oracle labels, max logit + ours | 0.895 | 0.885 |

## Pooled, all photos

| Measure | Max logit | Max logit + ours (orientation) |
|---|---|---|
| AUROC | 0.750 | 0.806 |
| AUPRC | 0.116 | 0.135 |
| FPR95 | 0.717 | 0.534 |
| OSCR | 0.336 | 0.375 |
| H score | 0.436 | 0.446 |
| Photo-level AUROC | 0.712 | 0.569 |

## Weight sensitivity (front views, max logit + ours LCN)

| Weight | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| WIN | 0.724 | 0.749 | 0.778 | 0.797 | 0.798 |
| FPR95 | 0.778 | 0.723 | 0.651 | 0.581 | 0.567 |
| Photo-level AUROC | 0.764 | 0.717 | 0.647 | 0.587 | 0.546 |

## Family sweep (WIN, all photos)

| Family | L1 | LCN | Orientation | Max logit + L1 |
|---|---|---|---|---|
| 0 none | 0.736 | 0.734 | 0.817 | 0.801 |
| 1 colour | 0.796 | 0.769 | 0.828 | 0.835 |
| 2 + lighting, blur | 0.808 | 0.811 | 0.799 | 0.842 |
| 3 + affine | 0.807 | 0.814 | 0.798 | 0.841 |
| 4 + displacement | 0.804 | 0.809 | 0.802 | 0.839 |
| 5 + tone curve | 0.803 | 0.805 | 0.800 | 0.839 |

## Predictor

Real known stitches, top-1 / top-3: 46% / 87% all photos, 62% / 93% front views.
Synthetic validation: 98% / 99.8%.
