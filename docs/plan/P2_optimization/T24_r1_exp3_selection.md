# T24 — Exp 3 Selection of the R1 Checkpoints

| Field | Value |
|---|---|
| Task ID | T24 |
| Plan | P2 Optimization (`plan.md`), follow-up of T23 |
| Branch | `t24-exp3-selection` (from `t25-drive-sync`: uses its Drive module) |
| Status | in progress (Kaggle run left) |
| Depends on | T23 (six R1 runs, 3000 steps; their Kaggle outputs must still exist) |
| Blocks | `R1_WINNERS`, R2 / R3, the long run |

## Goal

Score the six T23 R1 checkpoints on Exp 3 (V-JEPA 2.1 480p → 120×216, 20 DAVIS-2017 *train* clips) against bilinear and AnyUp 2D. This confirms or replaces T23's provisional picks (lr 4e-4, `data_fps` 30, `lambda_sc` 0.1; `docs/experiments/T23_r1_tuning_report.md`) and shows whether any R1 checkpoint beats AnyUp 2D. Closes S35.

## Scope

- In scope: one run of `training/tuning/t23_select_exp3.ipynb`, the round table, the R1 winner choice, `R1_WINNERS` in `anyup/tuning.py`.
- Out of scope: R2 / R3 runs (S36) and the long run: decided after this task.

## Q&A (to ask before running)

| # | Question | Answer |
|---|---|---|
| 1 | How many checkpoints and clips? (a) 4 runs (base, lr4e-4, fps15, sc1) × 20 clips, ≈ 3–5 h; (b) 4 runs × 10 clips, ≈ 1.5–2.5 h; (c) all 6 × 20 clips, ≈ 5–8 h (the T23 plan) | **(c)** all 6 runs × 20 clips |
| 2 | Fix the report's `motion` metric first (`crop_report.py:183`, mean of per-clip ratios explodes on a static clip)? (a) ratio of sums; (b) median; (c) leave it | **(b)** median over clips, in the round summary only (`tuning.train_metrics`); reports already written keep their mean |
| 3 | If the Exp 3 ranking disagrees with the training-side one, which wins? (T23 Q4 says Exp 3) | **Exp 3**; a run wins only above the noise floor and with more clips better than worse, else the baseline value stays |
| 4 | How do the runs get to Kaggle? | Private Drive with rclone (T25's secret), not a public folder; each clip's result is saved to Drive too |

## Design

_(Changed 2026-12-28: was "no new code, add the six notebook outputs as inputs".)_ `t23_select_exp3.ipynb` cell 2 downloads the four files it needs per run (step-3000 checkpoint, `report.json`, `steps.csv`, `train.log`) from Drive `anyup3d_kaggle/<run>/`. Cell 4 uploads the per-clip results to `anyup3d_kaggle/t23_select_r1/` after every score; a new session downloads them and skips finished pairs. `tuning.check_store` refuses to continue results made with other checkpoints, clips or Exp 3 settings. The Exp 3 protocol itself is unchanged. Kaggle: *GPU T4 x2*, Internet on, secret `RCLONE_CONF`, dataset `vjepa21_vitl_encoder`. No change in GPU memory.

## Steps

1. Answer Q1–Q4. _(done)_
2. Run the selection notebook; save it and `round_summary.csv` / `.json` to `results/T23/select_r1/`.
3. Compare the round table with the T23 report; record the winners with Monzir's decision; set `R1_WINNERS`.
4. Decide R2 / R3 or the long run.

## Tests / Regression Checks

- `native` J&F on the train clips within V-JEPA's range (≈ 0.6–0.75), as in T23.
- Every checkpoint's step = 3000 (cell 3 checks it).

## Done When

- The round table is saved in `results/T23/select_r1/`, the R1 winners are recorded with Monzir's decision, `R1_WINNERS` is set, and S35 is closed.

## Implementation Log

- 2026-12-26 — Task file written when T23 closed (D-079).
- 2026-12-28 — Monzir answered Q1–Q4 (D-081). `r1_fps15` was run again (T25, saved to Drive): step 3000, final validation rec 0.2384, equal to the lost run's. All six step-3000 checkpoints checked: right settings, all weights finite.
- 2026-12-28 — Code (`anyup/drive_sync.py`: `pull(include=)`, `push(timeout=)`; `anyup/tuning.py`: motion median, `check_store`; the notebook's cells 0–5). Local tests: `test_tuning.py` + `test_drive_sync.py` 20 passed.
- 2026-12-28 — The five other runs uploaded to Drive (30 files, checksums match). Notebook cell 2 run locally against the real Drive: 6 checkpoints found. Cells 3 (store) / 4 / 5 with fake random scores: stopped after 1 clip (9 scores), local folder deleted, pulled, only the other 171 of 180 scored, summary table written. The GPU part was not run locally.
- 2026-12-28 — Seen in that check: with purely random scores, 2 of 4 runs still got `win = True`. The rule (dJF above one base-vs-seed2 difference, more clips better than worse) is easy to pass by luck, so read `wilcoxon_p` next to `win`. Rule not changed (Monzir's decision).
