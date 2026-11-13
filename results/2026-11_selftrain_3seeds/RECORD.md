# Self-training, three seeds (script version 6) — ruled out

**Source.** Transcribed from the printed summary pasted into the project chat. The committed run's
`run_log.txt`, `st_progress.json` and `results.json` were not kept. Regenerate with
`configs/selftrain_ruled_out.json` (about 2.5 hours on a T4, use commit mode).

Setup: front-view unlabelled photos, 3 rounds, keep rates 20% and 40%, seeds 0, 1, 2,
gates: confidence, consistency, leftover (ours), combined; global and per-type selection.

## Findings

* Unknown stitches kept as training labels at a 40% keep rate: 21% to 23% for the leftover gate,
  against 29% to 33% for confidence or consistency (all three seeds).
* No variant improved on no adaptation across three seeds.
* Confidence-based self-training lost about 0.07 front-view accuracy.
* Per-type selection made every method worse; the leftover gate the most (about 0.16 lost).
  Cause: the fitted photo changes let renders with invented holes match dark yarn, so the gate approved
  wrong labels.

Decision: direction ruled out.
