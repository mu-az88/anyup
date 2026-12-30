# T25 — Save Kaggle Training Runs to Google Drive, Auto-Resume

| Field | Value |
|---|---|
| Task ID | T25 |
| Plan | P2 Optimization (`plan.md`) |
| Branch | `t25-drive-sync` |
| Status | in progress (Kaggle check left) |
| Depends on | T15, T23 (`training/Train_3D_crop.ipynb`) |
| Blocks | — |

## Goal

A Kaggle run started in the browser loses `/kaggle/working` when the session ends. Upload each run's folder to Google Drive during training, and continue from it automatically in the next session.

## Scope

- In scope: a Drive module with a test, targeted edits to cells 2, 4, 5, 6, 8 and the intro of `Train_3D_crop.ipynb`.
- Out of scope: `crop_train.py` / `train_crop.py` (unchanged), the Exp 3 selection notebook, Colab (already writes to the mounted Drive).

## Q&A (decisions agreed before implementation)

| # | Question | Answer |
|---|---|---|
| 1 | Drive login on Kaggle (Drive can't be mounted there)? | rclone token in a Kaggle Secret |
| 2 | Upload when? | Every 500 steps |
| 3 | Drive already has checkpoints for this run? | Auto-resume from the newest, after a config check; `RUN_TAG` starts over in a new folder _(was `FRESH`, see log)_ |

Defaults proposed with this file (not asked separately; confirmed by Monzir's OK):

| # | Default |
|---|---|
| 4 | rclone scope `drive.file`: the token only reaches files rclone itself created, not the rest of the Drive. The secret `RCLONE_CONF` holds the whole rclone config section |
| 5 | Drive unreachable at the start → stop before training. An upload that fails during training → warning, training continues, retried at the next upload |
| 6 | The local save interval stays 250 steps; each upload takes both new checkpoints |
| 7 | On resume, the tests and the smoke test (≈ 10 min) are skipped |

## Design

- **`anyup/drive_sync.py`** (new; standard library + the rclone binary):
  - `DriveSync.from_conf(conf_text)`: installs rclone if missing (pinned version + SHA-256), writes the config to `/tmp` with mode 600 (never `/kaggle/working`, which is saved with the version), then checks Drive with a small write + read.
  - `DriveSync.pull(out_dir)`: downloads an existing run folder; newer local files are kept; a network error raises instead of looking like a new run.
  - `find_resume(out_dir, cfg)`: newest `anyup3d_step*.pth`; compares its stored `cfg` with the new one and raises with the list of differing fields. Ignored: paths and fields that do not change the training (`run_name`, `out_dir`, `data_root`, `resume`, `teacher_weights`, `model_ckpt_2d`, `stop_at_step`, `save_every`, `val_every`, `log_every`, `num_workers`, `monitor`).
  - `DriveSync.push(out_dir)`: `rclone copy` (adds and updates, never deletes on Drive); skips `smoke/` and `*.part`.
  - `run_and_sync(cmd, out_dir, drive, every=500)`: runs torchrun, prints and **appends** to `train.log` (today `tee` would overwrite it on resume), and starts a background `push` when validation at a multiple of `every` is printed, so its results are included. A last blocking `push` runs at the end, also after a crash or an interrupt.
- **Drive layout** (D-037): `anyup3d_kaggle/<RUN_NAME>/{checkpoints,logs,report,train.log,cfg.json,cfg_in.json,env.json}`.
- **Notebook:** cell 2 `USE_DRIVE`, `SYNC_EVERY`, `RUN_TAG`, secret + Drive check, pull, auto `RESUME`; cells 4 and 5 skipped on resume; cell 6 `run_and_sync`; cell 8 pushes the report.
- **Cost:** no GPU memory. Disk and upload ≈ 220 MB per 3000-step run (12 × 18.5 MB).

**Limit:** this does not keep a browser session alive. If Kaggle stops it, at most ≈ 500 steps are lost (≈ 1 h at 7–7.7 s/step), plus whatever an unfinished upload held.

## Steps

1. `anyup/drive_sync.py` + `tests/test_drive_sync.py`.
2. Notebook edits (targeted).
3. Local tests; then a Kaggle check by Monzir.
4. D-entry in `docs/DECISIONS.md`, plan index, log.

## Tests / Regression Checks

- With a local folder standing in for Drive: push → delete local → pull gives identical files; `.part` and `smoke/` are not uploaded; nothing is deleted on the remote.
- `find_resume`: picks step 1000 over 750 (numeric order); changed `lr` raises and names `lr`; changed paths pass.
- `run_and_sync`: a fake training script triggers a push at 500 and 1000, not 250; the log is appended; a failing push does not stop the script; a crashing script still gets the last push.
- Kaggle: stop a run after the first upload, start again, check that it resumes at that step.

## Done When

- Local tests pass, and one Kaggle session has been stopped and resumed from Drive.

## Implementation Log

- 2026-12-28 — Task file written; Q1–Q3 answered by Monzir. Waiting for OK. No code yet.
- 2026-12-28 — Monzir: plan OK. Only the `r1_fps15` outputs were lost (`r1_base`: zip in Downloads, step-3000 checkpoint present), so `r1_fps15` must be run again for T24.
- 2026-12-28 — **Steps 1–2 done** (uncommitted, working tree on `main`): `anyup/drive_sync.py`, `tests/test_drive_sync.py`, `training/Train_3D_crop.ipynb`. Changes to the design: `FRESH` (True/False) → `RUN_TAG` (a folder suffix), because a fresh run could not be resumed by name in the next session; Drive setup in cell 2 instead of cell 1 (it needs the run name); cell 6 is skipped if the run already reached `stop_at_step`.
- 2026-12-28 — **Step 3, local (CPU, torch 2.16, rclone v1.76.1, a local folder as Drive):** `test_drive_sync.py` 9 passed; `test_crop_train.py` + `test_tuning.py` pass (one first failed only because cv2 was missing locally). End to end with the notebook's own cell 2 / 6 code, 2 processes, tiny teacher: stop at step 2, local folder deleted, pulled, resumed to step 4: max weight difference to an uninterrupted run **0.0**. `find_resume` on the real `r1_lr4e-4` step-3000 checkpoint: accepted with its settings, refused with `lr` 2e-4. Bug found: rclone's server answers 403 to Python's default user agent (fixed).
- 2026-12-28 — Monzir: "commit and push". Committed on the new branch `t25-drive-sync`; the notebook's `REPO_BRANCH` points to it (back to `main` after the merge).
- 2026-12-28 — **Kaggle:** `r1_fps15` ran to step 3000 in one session; all 12 checkpoints, logs and the report are on Drive (login, secret and uploads work).
- Not tested yet: a stop + resume on Kaggle (it works locally).
