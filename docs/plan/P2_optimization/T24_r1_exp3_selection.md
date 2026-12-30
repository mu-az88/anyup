# T24 — Exp 3 Selection of the R1 Checkpoints

| Field | Value |
|---|---|
| Task ID | T24 |
| Plan | P2 Optimization (`plan.md`), follow-up of T23 |
| Branch | `t24-exp3-selection` (from `t25-drive-sync`: uses its Drive module) |
| Status | done (2026-12-30, D-086: no trained run beats step 0 or AnyUp 2D; report `docs/reports/2026-12-30_milestone/`; next step to be planned) |
| Depends on | T23 (six R1 runs, 3000 steps; their Kaggle outputs must still exist) |
| Blocks | `R1_WINNERS`, R2 / R3, the long run |

## Goal

Score the six T23 R1 checkpoints on Exp 3 (V-JEPA 2.1 480p → 120×216, 20 DAVIS-2017 *train* clips) against bilinear and AnyUp 2D. This confirms or replaces T23's provisional picks (lr 4e-4, `data_fps` 30, `lambda_sc` 0.1; `docs/reports/T23_r1_tuning_report.md`) and shows whether any R1 checkpoint beats AnyUp 2D. Closes S35.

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
| 5 | R1 winner? | **`lambda_sc` 1.0** (highest J&F of the six; Monzir, 2026-12-29). lr stays 2e-4, `data_fps` 30 |
| 6 | Next? | Step-0 test (AnyUp3D before training) on the same clips, then R2 |
| 7 | R2: which scores to compute? (a) the two new runs, reuse the saved `r1_sc1`, step 0 and reference scores, ≈ 2 h; (b) everything again, ≥ 5 h | **(a)** (Monzir, 2026-12-29) |
| 8 | R2: noise floor, without a seed-2 run? (a) R1's 0.0007 **and** Wilcoxon p < 0.05; (b) R1's 0.0007 only | **(a)** |
| 9 | Tidy `results/T23/r2/` like R1 (unpack, keep step 3000 only, delete the zips)? | Yes |

## Design

_(Changed 2026-12-28: was "no new code, add the six notebook outputs as inputs".)_ `t23_select_exp3.ipynb` cell 2 downloads the four files it needs per run (step-3000 checkpoint, `report.json`, `steps.csv`, `train.log`) from Drive `anyup3d_kaggle/<run>/`. Cell 4 uploads the per-clip results to `anyup3d_kaggle/t23_select_r1/` after every score; a new session downloads them and skips finished pairs. `tuning.check_store` refuses to continue results made with other checkpoints, clips or Exp 3 settings. The Exp 3 protocol itself is unchanged. Kaggle: *GPU T4 x2*, Internet on, secret `RCLONE_CONF`, dataset `vjepa21_vitl_encoder`. No change in GPU memory.

## Steps

1. Answer Q1–Q4. _(done)_
2. Run the selection notebook; save it and `round_summary.csv` / `.json` to `results/T23/r1/exp3_select/`.
3. Compare the round table with the T23 report; record the winners with Monzir's decision; set `R1_WINNERS`.
4. Decide R2 / R3 or the long run.

## Tests / Regression Checks

- `native` J&F on the train clips within V-JEPA's range (≈ 0.6–0.75), as in T23.
- Every checkpoint's step = 3000 (cell 3 checks it).

## Done When

- The round table is saved in `results/T23/r1/exp3_select/`, the R1 winners are recorded with Monzir's decision, `R1_WINNERS` is set, and S35 is closed.

## Implementation Log

- 2026-12-26 — Task file written when T23 closed (D-079).
- 2026-12-28 — Monzir answered Q1–Q4 (D-081). `r1_fps15` was run again (T25, saved to Drive): step 3000, final validation rec 0.2384, equal to the lost run's. All six step-3000 checkpoints checked: right settings, all weights finite.
- 2026-12-28 — Code (`anyup/drive_sync.py`: `pull(include=)`, `push(timeout=)`; `anyup/tuning.py`: motion median, `check_store`; the notebook's cells 0–5). Local tests: `test_tuning.py` + `test_drive_sync.py` 20 passed.
- 2026-12-28 — The five other runs uploaded to Drive (30 files, checksums match). Notebook cell 2 run locally against the real Drive: 6 checkpoints found. Cells 3 (store) / 4 / 5 with fake random scores: stopped after 1 clip (9 scores), local folder deleted, pulled, only the other 171 of 180 scored, summary table written. The GPU part was not run locally.
- 2026-12-28 — Seen in that check: with purely random scores, 2 of 4 runs still got `win = True`. The rule (dJF above one base-vs-seed2 difference, more clips better than worse) is easy to pass by luck, so read `wilcoxon_p` next to `win`. Rule not changed (Monzir's decision).
- 2026-12-29 — **Kaggle run done:** 180 / 180 scores (9 methods × 20 clips; ≈ 1 h per checkpoint), on Drive `anyup3d_kaggle/t23_select_r1/` and `results/T23/r1/exp3_select/`. Mean J&F: anyup2d 0.7721, sc1 0.7678, fps15 0.7650, lr1e-4 0.7599, lr4e-4 0.7597, base 0.7585, seed2 0.7578, native 0.7140, bilinear 0.7130.
  - vs base (Δ, better/worse, Wilcoxon p): sc1 +0.0093, 15/5, 0.048; fps15 +0.0065, 14/6, 0.083; lr1e-4 +0.0014, 9/11, 0.87; lr4e-4 +0.0012, 10/10, 0.84. Noise floor (base vs seed2) 0.0007. The T23 rule marks sc1 and fps15 as wins. Not corrected for 4 comparisons; against the mean of base and seed2, sc1 gives p 0.053 and fps15 0.133.
  - vs AnyUp 2D: no run is ahead on the mean (sc1 −0.0043, 10/10, p 1.0; base −0.0136, 7/13, p 0.15). None of the differences is significant. All six runs beat bilinear (p ≤ 0.012).
  - T23's provisional lr 4e-4 is not confirmed. Winners not set yet (Monzir decides).
- 2026-12-29 — Monzir: `lambda_sc` 1.0 is the R1 winner → `R1_WINNERS = {"lambda_sc": 1.0}` (D-082). `r2_base` is then `r1_sc1`'s config exactly (tested), so that run is reused.
- 2026-12-29 — **Step-0 test prepared.** `crop_train.save_init_checkpoint`; the checkpoint is on Drive (`anyup3d_kaggle/step0/`, SHA-256 `5409acd5…5fa69`). On one frame it equals AnyUp 2D (tested, atol 1e-4), and Exp 3's AnyUp 2D uses the same `anyup_paper.pth`, so any gap in Exp 3 comes from the multi-frame path. Notebook: `EXTRA = {"step0": 0}` (20 new scores, the 180 finished ones are kept), last lines compare step0 with AnyUp 2D and every run with step0. `check_store` accepts added runs, refuses a changed checkpoint. Tests: `test_tuning.py` + `test_drive_sync.py` 23 passed, `test_crop_train.py` 9 passed.
- 2026-12-29 — Notebook checked locally on the real Drive results with fake step-0 scores: 20 new scores, 180 kept, table and step-0 comparison printed. Fixed there: the comparison crashed when two methods tie on every clip (p = None).
- 2026-12-29 — `results/T23/` organized by round (D-083): `r1/<run>/`, `r1/exp3_select/` (first scoring), `r1/exp3_step0/` (step-0 run goes here). Files only renamed / moved, checksums unchanged. Zips ignored by git.
- 2026-12-29 — R1 zips unpacked into their run folders and deleted (Monzir); only the step-3000 checkpoints kept (SHA-256 equal to Drive), every other file checked against the zip by CRC. `results/T23/` ≈ 1.2 GB → 124 MB.
- 2026-12-29 — Step-0 notebook downloaded to `r1/exp3_step0/`, but it is **not finished**: cells 1–2 ran (7 checkpoints found, earlier results found), cells 3–4 have no output, and Drive has no `step0` scores. Still to run.
- 2026-12-29 — **Step-0 run done** (second Kaggle session, 20 / 20 clips; the unfinished notebook in `r1/exp3_step0/` was replaced by the finished one, scores added there; the 180 earlier scores are unchanged). Step 0 J&F **0.7695** (AnyUp 2D 0.7721, sc1 0.7678, base 0.7585).
  - step 0 vs AnyUp 2D: −0.0025, 14 better / 6 worse, p 0.65, 95 % CI [−0.023, +0.016] (bootstrap over clips). The mean hides large losses on kid-football −0.093, drone −0.087, tuk-tuk −0.084, dogs-scale −0.071, koala −0.034.
  - Trained runs vs step 0: all six are lower on the mean (−0.0017 sc1 … −0.0118 seed2), none significant (p ≥ 0.14). Mean of the six: −0.0081, 5 / 15, p 0.15, CI [−0.021, +0.006].
  - Reading: 3000 steps of training show no gain in Exp 3 and may cost a little. A loss cannot be claimed: 20 clips do not resolve differences below ≈ 0.015–0.02. Next (proposed): R2, temporal loss first.
- 2026-12-29 — Monzir: prepare R2 with `r2_lt0` and `r2_tgm` (D-084). `R2_TGM_LAMBDAS` set; `Train_3D_crop.ipynb`: `RUN = "r2_lt0"` (second copy: `"r2_tgm"`), `REPO_BRANCH = "t24-exp3-selection"`. Checks (CPU): the notebook's test list passes (81 tests); both configs trained 4 tiny steps through the notebook's cell 2 / 6 code with a stop, wipe and resume at step 2; logged λs 0 / 0 and 0.1 / 0.091 after warm-up, weights finite. Not measured: `r2_tgm`'s GPU memory (est. +30 MB on 9.97 GiB allocated; the smoke test stops above 13 GiB). Left: the two Kaggle runs, then the selection notebook for round r2.
- 2026-12-29 — **`r2_lt0` and `r2_tgm` finished** (Kaggle, commit `c4e925c`): step 3000, 0 skipped steps, 0 bad chunks; configs differ from `r1_sc1` only in the temporal λs. Peak alloc 9.97 GiB for both, as `r1_sc1`, so A′'s memory cost does not show in the peak. Report means over 100 val clips at step 3000 (motion = median):

  | run | rec | tmp | motion | s/step |
  |---|---|---|---|---|
  | `r1_sc1` | 0.2428 | 0.3743 | 0.30 | 7.51 |
  | `r2_lt0` | 0.2434 | 0.3824 | 0.33 | 7.09 |
  | `r2_tgm` | 0.2443 | 0.4010 | 0.56 | 7.23 |

  One seed each. Without the temporal loss, rec does not improve and motion barely changes. A′ nearly doubles motion, but tmp stays at its starting value (0.4021). No winner before Exp 3.
- 2026-12-29 — Q7–Q9 answered (D-085). `results/T23/r2/` tidied: every kept file checked against its zip by CRC; the 22 intermediate checkpoints (11 per run) and the zips deleted locally (both logs report the final Drive upload as done; Drive itself was not listed from this PC).
- 2026-12-29 — Selection notebook set to round r2: `RUNS` = `r1_sc1`, `r2_lt0`, `r2_tgm`; baseline `r1_sc1`; results in `t23_select_r2/`. New `tuning.reuse_scores` (copies R1's scores with their checkpoint hashes and settings, so `check_store` refuses a mismatch); `summarize_round` got `noise_floor` and `max_p` (R1's rule is unchanged when they are not given). The Exp 3 protocol and GPU memory are unchanged.
  - Tests (CPU): `test_tuning` 16, `test_drive_sync` 10, `test_vjepa21_adapter` 5, `test_exp3_highres` 17, `test_davis` 18, all passed. Dry run of cells 2, 3 (store) and 5 with a local folder as Drive, real R1 scores and made-up R2 scores: 100 scores reused, 40 to do; after a stop and wipe 33 to do; table printed. The GPU part was not run.
  - Left: commit and push (Kaggle clones the branch), run the notebook, decide.
- 2026-12-30 — **R2 Exp 3 run done** (Kaggle, commit `d2c2f7d`, 20 / 20 clips; `results/T23/r2/exp3_select/`, summary files only so far). Mean J&F: AnyUp 2D 0.7721, step 0 0.7695, `r1_sc1` 0.7678, `r2_lt0` 0.7603, `r2_tgm` 0.7555, native 0.7140, bilinear 0.7130.
  - vs `r1_sc1` (Δ, better/worse, Wilcoxon p): `r2_lt0` −0.0074, 6/14, 0.0073; `r2_tgm` −0.0123, 3/17, 0.00008. No win. J and F both fall.
  - vs step 0 (means): `r2_lt0` −0.0092, `r2_tgm` −0.0140. All eight trained runs are now below step 0 on the mean.
  - Reading: removing the temporal loss or adding A′ does not help. A′'s extra motion (0.56 vs 0.30) does not turn into better Exp 3. Limits: one seed per run (p covers clips, not training seeds), and `r1_sc1` was picked as the best of six on these same clips, so its score is probably a little high.
  - Missing: the finished notebook and the per-clip scores (on Drive, `anyup3d_kaggle/t23_select_r2/`). Next step not decided (Monzir).
- 2026-12-30 — **Closed (D-086).** Monzir: stop and investigate before acting; milestone report for the supervisor. The long run and more λ tuning are on hold. Not done, logged as S37: scoring checkpoints 750 / 1500, a training run at r = 4 (estimated ≈ 11 GiB peak, OOM risk medium), frame-by-frame scoring of the failing clips, measuring the noise of the crop target.
  - New from the report (computed from the saved files): before training AnyUp3D beats AnyUp 2D on 14 / 20 clips but loses 0.07–0.09 on kid-football, drone, tuk-tuk, dogs-scale; validation rec does not rank the seven comparable trained runs by J&F (Spearman −0.07, p 0.88); without the temporal loss motion still reaches 0.33 by step 3000, only later; error maps of bilinear and trained correlate 0.91–0.94 per clip (4 clips, read from the figure).
  - Selection notebook and `Train_3D_crop.ipynb`: `REPO_BRANCH` back to `main`. The notebook copy saved mid-run is kept as `results/T23/r2/exp3_select/t23_select_exp3_partial.ipynb`; the finished notebook and per-clip R2 scores are still only on Kaggle / Drive (S38).
