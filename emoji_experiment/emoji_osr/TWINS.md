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

The success bar is unchanged. `python kaggle_twins.py pilot2` repeats the pilot (result below).
`board_osr.py` is not changed, so its own leftover scores still use the unfitted blur.

## Second pilot (seed 0, repaired fit, 27 Dec 2026): bar still not met

Max logit, predicted-object cells, far unknowns, same boards as the first pilot.

| | main inT3 | beyond inT7 | bar |
|---|---|---|---|
| false alarms, twins | 0.056 | 0.037 | mean 0.02-0.08: met (0.047) |
| missed boards, random T -> twins | 0.892 -> 0.742 | 0.914 -> 0.720 | 0.20 lower: **failed** (0.151 and 0.194) |
| missed boards, twins with the true T | 0.742 | 0.710 | ceiling |
| board AUROC, random T -> twins | 0.626 -> 0.710 | 0.690 -> 0.747 | higher: met on this seed |

- The fitted T now does as well as the true T, so a better fit cannot reach the bar. What limits the result is the score.
- Clean boards: 4% false alarms (were 24-32%).
- `outT3` is not fixed: 96-100% false alarms. On `beyond`, random T also alarms on every board there.
- The classifier is retrained in each run and GPU training is not exactly repeatable: random T's own numbers moved by
  up to 0.04 in false alarms and AUROC, and up to 0.09 in misses at matched false alarms, between the two pilots.
- Seeds 3, 4 and 5 have not been run.

Files: `emoji_runs/twins/pilot2/`.

## Background check and frozen test (written before the test ran, 27 Dec 2026)

Where four cells meet, a board shows plain background whatever objects it holds. If much is left there after fitting T,
the conditions cannot be modelled and the board is flagged: "do not trust the alarm". The limit is the 99th percentile
over 400 simulated known-only boards with random T. The check was developed with the seed 0 classifiers on boards that
are not in the pilots. `outT3` is the shift it was developed for, so it is not evidence about other unmodelled shifts.

**Targets for the check:** at most 5% of boards flagged on average over clean and `inT` conditions, at least 90% on `outT3`.

The three points of the success bar are unchanged and are judged **without** the check. After the second pilot we expect
point 2 (misses 20 points lower) to fail. Seeds 3, 4 and 5 are run once with this code, and reported whatever they show.

**Known limits.** The check only sees the background: other drawing styles leave it unchanged, so it would not flag them.
The simulated background is exact, so the check is very sensitive and would probably flag most real photos. A flagged
board is not solved, only declared unreliable.

## Test result (seeds 3, 4, 5, run once on 27 Dec 2026): bar not met, two of three points

Code frozen at commit `9be4739`. Max logit, predicted-object cells, far unknowns, mean of three seeds, 200 boards per seed.

| | main inT3 | beyond inT7 | bar |
|---|---|---|---|
| false alarms, twins | 0.047 | 0.050 | mean 0.02-0.08: **met** (0.048) |
| missed boards, random T -> twins | 0.806 -> 0.598 | 0.857 -> 0.683 | 0.20 lower: **failed** (0.208 and 0.174, mean 0.191) |
| missed boards, twins with the true T | 0.608 | 0.670 | ceiling |
| board AUROC, random T -> twins | 0.782 -> 0.803 | 0.713 -> 0.765 | higher on every seed: **met** |
| missed boards with both at 5% false alarms (uses labels) | 0.743 -> 0.581 | 0.870 -> 0.659 | not part of the bar |

Per seed (3, 4, 5):

| | main inT3 | beyond inT7 |
|---|---|---|
| drop in missed boards | 0.236, 0.204, 0.185 | 0.160, 0.133, 0.228 |
| gain in board AUROC | 0.014, 0.004, 0.044 | 0.039, 0.079, 0.037 |

- Misses fall on every seed in both setups, without extra false alarms, but most boards with unknowns are still missed.
- The AUROC gain on `main` is small, and close to zero on seed 4.
- The fitted T does as well as the true T, as in the second pilot: the score is the limit, not the fit.
- The strongest shifts gain little: misses 0.92 -> 0.87 on `main` inT5 and 0.90 -> 0.87 on `beyond` inT9.
- `outT3` is not solved: without the check, twins alarm on 97-100% of the boards without unknowns.

**Background check: both targets met.** Flagged on average over clean and `inT` conditions: 2.9% (target at most 5%).
Flagged on `outT3`: 100% (target at least 90%). The average hides the strongest shifts: 12% (far) and 9% (near) on
`beyond` inT9, 6.5% and 4.7% on `main` inT5. A flagged board raises no alarm, so no unknowns are caught on `outT3`.

Files: `emoji_runs/twins/test/`.
