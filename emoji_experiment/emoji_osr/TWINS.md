# Scene twins: a separate alarm threshold for every board

**Problem.** The scores rank suspicious cells well inside a board, but no fixed threshold says reliably whether a
board holds an unknown object: each board's lighting, blur and warp move all of its scores together.

**Method.** For each test board, fit the allowed changes T as usual, apply the same T to 99 random boards that hold
only known objects (its "twins"), and score them with the same classifier. The board raises an alarm if its most
suspicious cell beats about 95% of its twins. No labels and no unknown objects are used to set the alarm.

**Compared with** (same boards, classifier and scores): a clean-validation threshold, the same-shift threshold behind
`board_miss5`, twins with random T (the key ablation), a per-board normalisation that needs no renderer, and twins
with the true T (ceiling). Definitions are at the top of `twin_calib.py`.

**Success bar, fixed before any result** (max logit, predicted-object cells, far unknowns, `main` inT3 and `beyond` inT7):
1. false alarms between 2% and 8% on average
2. missed boards at least 20 points below random T
3. higher board AUROC than random T on every seed

Seed 0 is the pilot. Seeds 3, 4 and 5 are the test, run once with nothing changed.

**Known risks.** Shifts T cannot model (cast shadow, other drawing styles) make the twins too clean and should raise
false alarms; `outT3` measures this. A poor fit of T does the same.

**Running.** `python kaggle_twins.py pilot`, then `python kaggle_twins.py test`. `board_osr.py` is imported, not changed.

## Pilot result (seed 0, 27 Dec 2026): bar not met

Max logit, predicted-object cells, far unknowns. 107 boards without and 93 with unknowns, one seed.

| | main inT3 | beyond inT7 | bar |
|---|---|---|---|
| false alarms, twins | 0.140 | 0.093 | mean 0.02-0.08: **failed** (0.117) |
| missed boards, random T -> twins | 0.89 -> 0.62 | 0.90 -> 0.59 | 0.20 lower: met |
| board AUROC, random T -> twins | 0.63 -> 0.70 | 0.70 -> 0.76 | higher: met on this seed |
| missed boards with both at 5% false alarms (uses labels) | 0.92 -> 0.84 | 0.90 -> 0.67 | not part of the bar |

- On `main`, most of the drop in misses comes from the extra false alarms: at matched false alarms it is 8 points, not 27.
- `outT3` (shadow, noise, JPEG): twins alarm on 96-100% of the boards without unknowns, and AUROC is below random T.
- Clean boards: 24-32% false alarms. A local check (96 boards, `main` classifier) traced this to the affine part of T:
  the fitted warp is almost zero, but resampling softens the twins and lowers their scores. Affine alone gives 33%
  against 8% with no shift; every other part of T alone gives 8%.
- Seeds 3, 4 and 5 have not been run.

Files: `emoji_runs/twins/pilot/`.

## Repair of the fit (27 Dec 2026)

`fit_T()` in `board_osr.py` never fits the blur: it starts at 0.12 pixels (`main`) or 0.22 (`beyond`), where the
gradient is exactly zero, and stays there even when the true blur is 2 pixels. The twins were therefore too sharp and
too unsuspicious. `fit_T_sharp()` in `twin_calib.py` sets the blur by matching the board's sharpness, clips the render
to [0,1] during the fit, and drops an affine smaller than the sprite jitter (the clean-board problem above).

Mean score of the twins minus twins with the true T (64 boards that are not in the pilot, seed 0 classifier):

| | clean | main inT3 | beyond inT7 |
|---|---|---|---|
| old fit | -0.32 | -0.40 | -0.42 |
| new fit | -0.02 | +0.02 | -0.03 |

The success bar is unchanged. `python kaggle_twins.py pilot2` repeats the pilot; its result is not known yet.
`board_osr.py` is not changed, so its own leftover scores still use the unfitted blur.
