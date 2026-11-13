# Checkpoints

Trained stitch predictors (ResNet18 up to layer 3 plus a small head, about 13 MB each). The renderer
has no weights: it is rebuilt from the synthetic renders on every run.

| File | Trained with | Used for |
|---|---|---|
| `predictor.pt` | setting A, Cross held out, strict split, seed 0, 40 epochs | Main score results, self-training seed 0 |
| `base_seed1.pt` | same, seed 1 | Self-training seed 1 |
| `base_seed2.pt` | same, seed 2 | Self-training seed 2 |

Each `.pt` has a `.pt.meta.json` with the exact training settings. The pipeline reuses a checkpoint
only when those settings match the current config, so a wrong checkpoint is ignored, never misused.
`MANIFEST.json` lists sizes and SHA-256 hashes (`python scripts/hash_checkpoints.py --verify`).

**Status: not added yet.** The files below still have to be generated (see the next section).
Until then every run trains its predictor from scratch, which adds about 10 minutes per seed.

## Getting the files into this folder

The original runs were interactive Kaggle sessions, so their checkpoints are gone. Regenerate them
with a committed Kaggle run (see `kaggle/README.md`) or locally on a GPU:

```bash
python run.py --config configs/checkpoints_setting_a.json --out outputs/checkpoints
cp outputs/checkpoints/*.pt outputs/checkpoints/*.pt.meta.json checkpoints/
```

## Storing them

* **Git LFS (default).** `.gitattributes` already routes `checkpoints/*.pt` to LFS. Run `git lfs install`
  once, then add and commit as usual. Total size is about 40 MB.
* **Kaggle Dataset (for Kaggle notebooks).** Create a private dataset, for example
  `knit-osr-checkpoints`, upload the six files, and share it with the group. Attach it to a notebook
  and the pipeline finds the checkpoints automatically. `scripts/fetch_checkpoints.sh` downloads it
  locally.

After adding or replacing checkpoints: `python scripts/hash_checkpoints.py` and commit `MANIFEST.json`.
