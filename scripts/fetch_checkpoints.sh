#!/usr/bin/env bash
# Download the trained predictors from the team's Kaggle dataset into checkpoints/.
# Needs the Kaggle CLI (pip install kaggle) and an API token in ~/.kaggle/kaggle.json.
# Set KAGGLE_CKPT_DATASET to the dataset slug, e.g.  export KAGGLE_CKPT_DATASET=<owner>/knit-osr-checkpoints
set -euo pipefail
cd "$(dirname "$0")/.."
: "${KAGGLE_CKPT_DATASET:?set KAGGLE_CKPT_DATASET=<owner>/knit-osr-checkpoints}"
kaggle datasets download -d "$KAGGLE_CKPT_DATASET" -p checkpoints --unzip
python scripts/hash_checkpoints.py --verify
