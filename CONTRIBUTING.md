# Working on this repo as a group

* **Branches.** One branch per experiment or feature (`exp/cifar100-vqvae`, `exp/segmentation`,
  `fix/renderer-context`). Merge into `main` through a pull request that someone else has read.
* **Configs, not edits.** To change settings, add a file to `configs/` instead of editing defaults in
  `src/knit_osr.py`. Change defaults only when the change should apply to every experiment, and say
  so in the pull request.
* **New domains go in new modules.** CIFAR-100 or segmentation code goes in its own file under `src/`
  with its own config(s). Reuse the scoring and metric functions rather than copying them.
* **Never commit** data, `outputs/`, or zip files. Checkpoints go through Git LFS
  (`checkpoints/`) and must be listed in `MANIFEST.json` (`python scripts/hash_checkpoints.py`).
* **Recording a result.** Copy the run's `run_log.txt`, `results.json` and `run_config.json` into
  `results/<date>_<config name>/`, add a line to `results/README.md`, and only then quote the numbers
  in RESULTS.md. A number without its run folder does not go into RESULTS.md.
* **Before a long run.** Run the same config with `--quick` first; it catches most mistakes in minutes.
* **Leakage.** Any new split must keep test designs (or test images, classes, scenes) out of every
  training input, including renderer or generator training data. Add an explicit check like the one in
  `src/knit_osr.py` that stops the run if it fails.
