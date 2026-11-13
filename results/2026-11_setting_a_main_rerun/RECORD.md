# Leak-free setting A, repeat run with gate check (script version 4)

**Source.** Transcribed from the printed output pasted into the project chat. Raw log not kept.

Same config as `2026-11_setting_a_main`, run again with the self-training gate check added.

## Repeat of the main result (all photos)

| Measure | Max logit | Max logit + ours (orientation) |
|---|---|---|
| WIN | 0.751 | 0.829 |
| FPR95 | | 0.538 |

Matches the first run to within about 0.01.

## Self-training, single seed (seed 0), global selection

Combined gate: front-view accuracy roughly unchanged; WIN with max logit 0.730 to 0.763.
Confidence gating lost accuracy. Not confirmed across seeds (see `2026-11_selftrain_3seeds`).
