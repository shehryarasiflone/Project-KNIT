# Emoji board experiment

Extension of the knitting OSR method to a 6x6 "whack-a-mole" board of emoji: flag every object that is not on an
allowlist, under photometric, geometric and style shift, and on real phone photos of the boards.

- `emoji_osr/` - code and configs (`board_osr.py` runs everything; see `emoji_osr/README.md`)
- `emoji_runs/` - results: `blurfix/runs/` (all nine configurations after the blur fix of 28 Dec 2026; the report uses
  only these), `blurfix/photo_scores*/` (real photos re-scored with the blur-fix classifiers), `twins/` (scene twins);
  `kaggle/` to `kaggle4/` and `photo_scores*/` are the runs from before the fix
- `report_tools/` - `make_report.py`, `make_teaser.py` and `check_numbers.py` build the report's tables, figures and
  number check from `emoji_runs/` (the report itself, `paper/`, is kept out of git)
- `emoji_data/meta/` - the emoji list; the images are re-downloaded with `emoji_osr/fetch_emoji.py`

Checkpoints, per-cell score dumps, emoji images and the board photos are not in git (see `.gitignore`).

Quick test, from this folder: `python emoji_osr/board_osr.py --quick --out emoji_runs/quick`
