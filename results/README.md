# Run records

One folder per reported run. RESULTS.md quotes only runs listed here.

The three runs below were made in interactive Kaggle sessions before this repo existed, so their raw
logs are gone. Each folder has a `RECORD.md` with the numbers transcribed from the printed output at the
time. New runs made with `run.py` should commit `run_log.txt`, `results.json` and `run_config.json`.

| Folder | Config | Used in RESULTS.md | Contents |
|---|---|---|---|
| `2026-11_setting_a_main/` | `main_setting_a.json` (script version 3) | Sections 1 to 4, 6 | RECORD.md (transcribed) |
| `2026-11_setting_a_main_rerun/` | same, with the gate check (script version 4) | Section 2 (repeat), section 5 (single-seed global gate) | RECORD.md (transcribed) |
| `2026-11_selftrain_3seeds/` | `selftrain_ruled_out.json` subset: per-type gates and global confidence (script version 6) | Section 5 | RECORD.md (transcribed) |

Runs made with `run.py` write `run_config.json` with the exact settings and git commit, which makes
future records complete automatically.
