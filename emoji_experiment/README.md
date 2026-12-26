# Emoji board experiment

Extension of the knitting OSR method to a 6x6 "whack-a-mole" board of emoji: flag every object that is not on an
allowlist, under photometric, geometric and style shift, and on real phone photos of the boards.

- `emoji_osr/` - code and configs (`board_osr.py` runs everything; see `emoji_osr/README.md`)
- `emoji_runs/` - results: `kaggle/` (main, strong_aug, no_jitter, lab), `kaggle2/` (beyond-training-range runs),
  `kaggle3/` (re-runs with score dumps, two-style runs), `photo_scores*/` (real photos)
- `emoji_data/meta/` - the emoji list; the images are re-downloaded with `emoji_osr/fetch_emoji.py`

Checkpoints, per-cell score dumps, emoji images and the board photos are not in git (see `.gitignore`).

Quick test, from this folder: `python emoji_osr/board_osr.py --quick --out emoji_runs/quick`
