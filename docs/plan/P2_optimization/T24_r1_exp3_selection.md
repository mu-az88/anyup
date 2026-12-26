# T24 — Exp 3 Selection of the R1 Checkpoints

| Field | Value |
|---|---|
| Task ID | T24 |
| Plan | P2 Optimization (`plan.md`), follow-up of T23 |
| Branch | — (to be created by Monzir) |
| Status | todo |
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
| 1 | How many checkpoints and clips? (a) 4 runs (base, lr4e-4, fps15, sc1) × 20 clips, ≈ 3–5 h; (b) 4 runs × 10 clips, ≈ 1.5–2.5 h; (c) all 6 × 20 clips, ≈ 5–8 h (the T23 plan) | — |
| 2 | Fix the report's `motion` metric first (`crop_report.py:183`, mean of per-clip ratios explodes on a static clip)? (a) ratio of sums; (b) median; (c) leave it | — |
| 3 | If the Exp 3 ranking disagrees with the training-side one, which wins? (T23 Q4 says Exp 3) | — |

## Design

No new code expected. Kaggle: *GPU T4 x2*, Internet on. Inputs: the six R1 run notebooks' outputs (*Add Input → Notebook Output*; each holds `<run>/checkpoints/anyup3d_step3000.pth`) and the dataset `vjepa21_vitl_encoder`. For Q1 (a) / (b): drop inputs and set `N_CLIPS` in cell 2. `NOISE = None` if `r1_seed2` is dropped.

## Steps

1. Answer Q1–Q3.
2. Run the selection notebook; save it and `round_summary.csv` / `.json` to `results/T23/select_r1/`.
3. Compare the round table with the T23 report; record the winners with Monzir's decision; set `R1_WINNERS`.
4. Decide R2 / R3 or the long run.

## Tests / Regression Checks

- `native` J&F on the train clips within V-JEPA's range (≈ 0.6–0.75), as in T23.
- Every checkpoint's step = 3000 (cell 3 checks it).

## Done When

- The round table is saved in `results/T23/select_r1/`, the R1 winners are recorded with Monzir's decision, `R1_WINNERS` is set, and S35 is closed.

## Implementation Log

- 2026-12-26 — Task file written when T23 closed (D-079). Not started.
