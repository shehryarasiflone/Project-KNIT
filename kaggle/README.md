# Running on Kaggle

## One-time setup

1. **Dataset.** Upload `dataset.zip` as a Kaggle Dataset (Kaggle unzips it) or use the team's existing
   copy. Share it with the group (Dataset, Settings, Sharing).
2. **Checkpoints.** Create a dataset `knit-osr-checkpoints` with the six files from `checkpoints/`
   and share it too.
3. **Private repo access (only if the GitHub repo is private).** Create a GitHub fine-grained token with
   read access to the repo, then in the notebook: Add-ons, Secrets, add it as `GITHUB_TOKEN`.

## Notebook settings

Accelerator: GPU T4. Internet: On. Add both datasets with "Add Input".

## The notebook cell

```python
import os, subprocess
REPO = 'github.com/<org-or-user>/knit-osr.git'          # edit
token = ''
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret('GITHUB_TOKEN') + '@'
except Exception:
    pass                                                 # public repo: no token needed
if not os.path.exists('knit-osr'):
    subprocess.run(['git', 'clone', '--depth', '1', f'https://{token}{REPO}'], check=True)
%cd knit-osr
!python run.py --config configs/main_setting_a.json --out /kaggle/working/main_setting_a
```

Checkpoints and data are found automatically under `/kaggle/input`. Everything the run writes ends
up in `/kaggle/working`, which becomes the notebook's Output.

## Long runs

Interactive sessions can disconnect and lose their output. For anything over about an hour:
"Save Version", then "Save & Run All (Commit)". It runs in the background for up to 12 hours.
Progress is in the version's Logs tab and in `run_log.txt` in the Output.

If a committed run is cut short, add its Output as an input to the next version ("Add Input",
"Notebook Output Files") and commit again with the same config: it continues where it stopped.

## Without git

Paste `src/knit_osr.py` into a cell, edit the `CFG` block at the top, and run it. Results are the same.
