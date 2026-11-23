# Open Set Recognition Under Domain Shift for Inverse Knitting

ATML course project. A model reads the 20 x 20 grid of knitting instructions from a photo of
knitted fabric. It is trained on synthetic renders and tested on real photos, where some stitch
types were never seen in training. The goal is to flag those unknown stitches without flagging
known stitches just because real yarn looks different from a render.

**Our score.** Render the predicted stitch grid, fit a small set of global photo changes
(colour, lighting, blur, warps), and measure per stitch how badly the adjusted render still fails
to match the photo. Combined with the classifier's max logit, this locates unknown stitches better
than max logit alone. See [RESULTS.md](RESULTS.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/knit_osr.py` | The whole pipeline in one file (data, predictor, renderer, fitting, scores, metrics, self-training). Every CFG key is documented at the top. |
| `run.py` | Runs `src/knit_osr.py` with a config file, output folder and optional checkpoints. |
| `configs/` | One JSON file per experiment. Only the keys that differ from the defaults in `src/knit_osr.py`. |
| `checkpoints/` | Trained predictors (Git LFS) and `MANIFEST.json`. See [checkpoints/README.md](checkpoints/README.md). |
| `results/` | Logs and `results.json` of the runs reported in RESULTS.md. See [results/README.md](results/README.md). |
| `analysis/feasibility/` | The early CPU feasibility checks (stitch statistics, lookalikes, renderer go/no-go, coverage). |
| `docs/` | Project idea, proposal and results update documents. |
| `kaggle/` | How to run on Kaggle (recommended: free T4 GPU). |

## Setup

**Data.** The Neural Inverse Knitting dataset (Kaspar et al., ICML 2019), about 1.5 GB:
<http://deepknitting.csail.mit.edu/dataset/dataset.zip>. Unzip it anywhere; `--data` must point to the
folder that contains `rendering/`, `instruction/` and `real/`. On Kaggle, attach the team's copy of the
dataset instead and omit `--data`.

**Environment.** Kaggle GPU notebooks need nothing extra. Locally: `pip install -r requirements.txt`.
A GPU is needed for full runs; `--quick` runs on a CPU in a few minutes.

**Checkpoints.** Not added yet: see [checkpoints/README.md](checkpoints/README.md) to generate them. Once
they are in: `git lfs install` once, then `git lfs pull` (or `scripts/fetch_checkpoints.sh` from Kaggle).

## Running

```bash
# smoke test (CPU, about 5 minutes; numbers are meaningless, it only checks that everything runs)
python run.py --config configs/quick.json --data /path/to/dataset --quick

# main result: leak-free setting A, Cross stitches held out (about 15 minutes on a T4 with checkpoints)
python run.py --config configs/main_setting_a.json --data /path/to/dataset --checkpoints checkpoints/
```

Outputs go to `outputs/<config name>/`: `run_log.txt`, `results.json`, `run_config.json` (final settings,
library versions, git commit), `examples.png`, and any trained checkpoints. Re-running with the same
output folder resumes: saved predictors and finished self-training runs are reused.

## Experiments

| Config | What it reproduces | Time on a T4 |
|---|---|---|
| `quick.json` | Smoke test only | about 5 min (CPU) |
| `main_setting_a.json` | Main score results, family sweep, oracle ceiling (RESULTS.md, tables 1 to 4) | 15 min with checkpoints, 25 min without |
| `main_setting_b.json` | Same with real photos of known stitches in training. **Not yet run leak-free.** | about 30 min |
| `heldout_tuck_miss_setting_a.json` | Second held-out group (Tuck and Miss together). **Not yet run.** | about 25 min |
| `checkpoints_setting_a.json` | Trains and saves the predictors for seeds 0, 1, 2 only | about 30 min |
| `selftrain_ruled_out.json` | The self-training study we ruled out (RESULTS.md, section 5) | about 4 hours |
| `search_lr_setting_a.json` | **New.** Best-known search and likelihood-ratio score, patch model from synthetic renders. See below. **Not yet run.** | about 1 hour (estimate) |
| `search_lr_real_setting_a.json` | Same, patch model from unlabelled real photos of training designs | about 1 hour (estimate) |
| `quick_search_lr.json` | Smoke test of the two new scores | about 3 min (CPU) |
| `patch_tuck_miss.json` | **New.** Tuck and Miss held out: leftover against the PCA patch model (synthetic and real), capacity sweep, sums | about 25 min |
| `patch_cross.json` | Same comparison with Cross held out (control, same code) | about 25 min |
| `quick_patch.json` | Smoke test of the two configs above | about 2 min (CPU) |
| `cifar_near.json` | **CIFAR-100.** Near split (one class per superclass unknown), 3 seeds. See below | about 2.5 h (estimate) |
| `cifar_far.json` | **CIFAR-100.** Far split (4 whole superclasses unknown), 3 seeds | about 2.5 h (estimate) |
| `quick_cifar.json` | Smoke test of the CIFAR-100 pipeline (downloads CIFAR-100) | about 5 min |

Runs longer than about an hour should be committed on Kaggle ("Save Version" then "Save & Run All"),
see [kaggle/README.md](kaggle/README.md).

## Best-known search and likelihood-ratio score (section 11b of the script)

**Best-known search** (`RUN_BKS`). After the normal fit, the cells with the highest leftover (`BKS_FRAC`,
25% per photo) each try the predictor's other top-`BKS_K` stitch types. Only that cell and its 8
neighbours are re-rendered. A swap is kept if the leftover summed over the 3x3 neighbourhood drops by more
than the margin (`BKS_MARGINS`, relative). Swaps are applied best first, at least 3 cells apart, for
`BKS_PASSES` rounds, with the photo changes T held fixed; T is refitted once at the end. If a known stitch
explains the cell, it was a predictor error and is corrected; if none does, the leftover stays high.
The run prints predictor accuracy before and after the search, how many labels were fixed or broken, and
how many unknown stitches found a known stitch to swap to (the cost of the search). Rows `X|bks<margin>`.

**Likelihood-ratio score** (`RUN_LR`). The alternative hypothesis is a generic patch model with limited
capacity: PCA with `LR_DIMS` components, fitted on 16x16 feature windows (LCN or orientation) of
`LR_SOURCE` images. `alt` = how badly that model reconstructs the photo window. Score = leftover minus
alt (rows `X|<render>-alt<dims>`). A stitch that is hard to reproduce for any model (eyelets) should score
high on both, so the difference stays small. `LR_SOURCE='synthetic'` stays strictly in setting A;
`'real'` uses unlabelled real photos of training designs (none contain held-out stitches).

**Per-class normalisation** (`PER_CLASS_NORM`, suffix `|pc`). Each score standardised within each
predicted stitch type over the evaluation photos. Uses no labels, but it is transductive (it sees the
whole test batch); say so when reporting it.

**Reading the output.** The 11b tables compare everything against `X|base`: the same pipeline with a
deterministic render and no search. `base` is close to, but not identical to, the main table's `X|none`
(random against deterministic patch choice). Use `base` rows as the baseline for 11b. All 11b scores are
standardised with pool statistics, so no calibration set is involved.

## CIFAR-100 (`src/cifar_osr.py`)

The knitting pipeline carried to CIFAR-100, with what the knitting runs taught us built in.

| Knitting | CIFAR-100 |
|---|---|
| stitch predictor | ResNet18 classifier on the 80 known classes, trained on clean images |
| stitch grid (discrete program) | VQ-VAE code grid (8x8) |
| known-stitch vocabulary | the codes each known class uses (95% coverage on its training images) |
| patch-copy renderer | VQ-VAE decoder, trained on clean known-class images only |
| synthetic to real shift | clean to corrupted: 6 CIFAR-100-C style corruptions at severities 1, 3, 5 |
| allowed changes T | colour, blur (and lighting) fitted per image with a robust loss |
| leftover | image residual after fitting T |

**Scores.** Baselines: MSP, max logit, energy, kNN on penultimate features (k=50). Ours:
`vq_free@K` (full codebook), `vq_cls1@K` (codes restricted to the top-1 class vocabulary), `vq_cls3@K`
(best of the top-3 class vocabularies: the "best known program"). Sums with max logit, kNN and energy.

**Built in from the knitting results.** Codebook size K is swept (8, 32, 128, 512) and code usage
(perplexity) is reported, because capacity decided the knitting results. Sums, not differences. Strong
baselines from the start. A PRIMARY table fixed in advance (K=32). Three seeds, mean and std. Score
standardisation for sums uses clean known validation images only, never the test pool. A leak check stops
the run if an unknown class reaches training. Two splits that mirror Cross (far: visually novel classes)
and Tuck/Miss (near: unknowns with four known siblings in the same superclass).

**Corruptions.** By default our implementation of six CIFAR-100-C corruptions (following the parameters of
Hendrycks & Dietterich). Set `CIFAR_C_DIR` to a folder with the official `.npy` files to use those instead.

**What to expect.** Reconstruction scores are known to be weak on CIFAR (Nalisnick et al.), and kNN and
max logit are strong. The result worth reporting is the capacity curve and whether the class-restricted
score adds to the baselines under corruption.

## Reproducibility

* Every run records its final settings, library versions and git commit in `run_config.json`.
* The train/test split is by fabric design (`STRICT_SPLIT=true`). No design used for testing appears in
  predictor training, the renderer's patch library or validation; the run stops if this check fails.
* Seeds are fixed (`SEED`, `ST_SEEDS`). GPU training is not bit-exact, so repeated runs differ slightly
  (about 0.01 in our metrics); `DETERMINISTIC=true` reduces this at some speed cost.
* Results from before the design-level split (the earliest runs) contained a data leak and are not used.

## Next directions

1. CIFAR-100 under corruptions (CIFAR-100-C) with a VQ-VAE as the renderer and a class-conditional prior.
2. A larger localisation task (for example segmentation) using the same score and pipeline.

New experiments should start as a new config file, or as a new module next to `src/knit_osr.py`; see
[CONTRIBUTING.md](CONTRIBUTING.md).
