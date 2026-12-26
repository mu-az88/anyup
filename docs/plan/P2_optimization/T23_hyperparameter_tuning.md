# T23 — Hyperparameter Tuning (V-JEPA teacher, Kaggle, parallel runs)

| Field | Value |
|---|---|
| Task ID | T23 |
| Plan | P2 Optimization (`plan.md`), follow-up "Hyperparameter tuning" |
| Branch | `t22-vjepa-teacher` (Monzir, 2026-12-23: T23 is done on the T22 branch, one branch for both) |
| Status | done (2026-12-26: R1 only; Exp 3 selection → T24, S35; R2 / R3 not run, S36) |
| Depends on | T22 (V-JEPA teacher, A′) |
| Blocks | the long training run (≈ 50,000 steps) |

## Goal

Choose the training hyperparameters for the long run with the V-JEPA 2.1 teacher. Use up to 6 Kaggle sessions in parallel (2 × T4 each, ≤ 12 h per notebook), and pick by Exp 3 on clips that are **not** the reported benchmark clips. Takes over T09_training (λ tuning) and T08_training's runs E0 / E−1 / E1.

## Scope

- In scope: the run grid (3 rounds × 6 runs), one training notebook driven by a run name, one Exp 3 selection notebook for several checkpoints, the per-round summary, the winner choice per round, and the final settings.
- Out of scope: the long run itself; values kept at AnyUp 2D's (weight decay 1e-4, grad clip 1.0, `aug_strength` 1.0, K 4, T 4, batch 2/GPU, `windows_per_clip` 1); teacher px (224, T14).

## Q&A (decisions agreed before implementation)

| # | Question | Answer |
|---|---|---|
| 1 | Method | **One factor at a time (OFAT), full-length runs, one seed; the winner of each round becomes the next baseline; a final run combines all winners** (Monzir: "the standard option", 2026-12-23). No short screening runs. |
| 2 | Budget | **At most 6 Kaggle sessions at once; ≤ 12 h per notebook, lower is better** (Monzir, 2026-12-23). |
| 3 | Run length | **3000 steps** (T15 protocol, so runs compare with T15's numbers). If cell 5 of the first R1 runs prints > ≈ 13.5 s/step (T22 estimate 11–13), 3000 steps do not fit in 12 h: the run saves and resumes in a second session (exact resume, T15), or this answer is revisited. `max_steps` stays 50,000 (cosine `T_max`), so every run is a prefix of the long run. |
| 4 | Selection metric | **Exp 3 J&F on V-JEPA 2.1 480p → 120×216 (F also reported); guardrails: rec, motion ratio and temporal error not worse** (T08 Q6, kept). A difference smaller than the seed-2 gap of round 1 counts as a tie. |
| 5 | Selection clips | **20 clips from the DAVIS-2017 *train* split** (fixed list, seeded draw), not the 30 *val* clips reported in the paper (Monzir: recommendation accepted, 2026-12-23). The val clips are scored once, for the final settings only. |
| 7 | Branch | **`t22-vjepa-teacher`, shared with T22** (Monzir, 2026-12-23), not a separate `run/t23-tuning`. |
| 8 | Student precision | **bf16, as T15** (Monzir, 2026-12-23). The T4 check (T22) showed bf16 slower than fp32 and fp16; student fp16 is a later, separate task, so the tuning runs stay comparable. Teacher fp16 (D-077). |
| 6 | Where T08 / T09 go | **Here** (Monzir, 2026-12-23): E0 = R1 baseline, E−1 = R2 `lt0`, E1 = R2 `tgm`. λ tuning (T09) = R2. |

## Design

### Run grid

Baseline (`base`): T15 values + V-JEPA teacher: lr 2e-4, λ rec 1.0 / inp 0.1 / sc 0.1 / temporal 0.2, warm-up 1000, `data_fps` 30, r 2, `lambda_tgm_mag` 0, seed 42. Each run changes **one** value from the current round's baseline.

| Round | Run name | Change | GPU memory vs base |
|---|---|---|---|
| R1 | `r1_base` | — (= T08's E0) | — |
| R1 | `r1_seed2` | seed 43 (noise floor) | none |
| R1 | `r1_lr1e-4` | lr 1e-4 | none |
| R1 | `r1_lr4e-4` | lr 4e-4 | none |
| R1 | `r1_fps15` | `data_fps` 15 (v2 B5: 2× motion per pair) | none |
| R1 | `r1_sc1` | λ_sc 1.0 (v2 B3: sc is 0.1 % of the loss) | none |
| R2 | `r2_base` | R1 winners combined (the baseline of R2) | — |
| R2 | `r2_lt0` | λ_temporal 0 (= T08's E−1) | none |
| R2 | `r2_lt2x` | λ_temporal × 2 | none |
| R2 | `r2_tgm` | A′ on, λ_temporal and λ_tgm_mag calibrated on `r1_base` (T08 Design 6; = T08's E1) | ≈ +30 MB |
| R2 | `r2_wu250` | temporal warm-up 250 | none |
| R2 | `r2_inp0` | λ_inp 0 (AnyUp 2D's value) | none |
| R3 | `r3_final` | R2 winners combined | — |
| R3 | `r3_final_seed2` | same, seed 43 | none |
| R3 | up to 4 more | runners-up within the noise floor, or **r = 3** (v2 B7) if R1's peak memory leaves room; OOM estimate shown before it runs | r = 3: memory ∝ r² of the output-sized part, estimate from R1's logged peak |

- `r2_base` is needed because R1's winners are combined: the R2 runs compare with it, not with `r1_base`.
- A round's winner: best selection J&F, guardrails not worse, margin above the noise floor. Otherwise the baseline value stays.
- Cost: 6 runs × ≈ 10–12 h per round (T22 estimate) = ≈ 66 GPU-h per round, ≈ 200 for three rounds, plus selection runs. The weekly Kaggle GPU quota (≈ 30 h per account, to check) means the 6 sessions need several accounts.

### Notebooks

- **Run table: `anyup/tuning.py`** (_changed 2026-12-23: in a tested module, not a notebook table_): `R1` (overrides per run), `R1_WINNERS` and `R2_TGM_LAMBDAS` (None until decided: an R2 run then raises instead of starting on a guess), `R2_CHANGES`, `run_overrides(name, base)`, `apply_overrides` (unknown field → error), `config_diff`, `calibrate_tgm` (T08 Design 6), `select_clips`, `summarize_round`, `train_metrics` (guardrails from a run's `report/report.json`, `logs/steps.csv`, `train.log`). Test: `tests/test_tuning.py`.
- **Training: `training/Train_3D_crop.ipynb`, one notebook for every run.** Cell 2 gets `RUN = "r1_base"`; the notebook applies `tuning.run_overrides(RUN)` to the cell's base config, writes `cfg_in.json` and prints the diff vs base. Six Kaggle copies differ only in `RUN`. `run_name` = `RUN`, so outputs never mix (D-037). Resume: point `resume` at the last checkpoint of the same run (Kaggle input).
- **Selection: `training/tuning/t23_select_exp3.ipynb`** (new, based on `exp3_vjepa_upsampling.ipynb`, same settings): the 20 train clips (`select_clips`, seed 0; refused if any is a val clip), every checkpoint found as `/kaggle/input/**/checkpoints/anyup3d_step3000.pth` (run name = its folder; step checked), V-JEPA features once per clip, then `native`, `bilinear`, `anyup2d` and one AnyUp3D per checkpoint (2 guide frames per feature frame, `window_t` 4 = 3 at 4 feature frames per call). One JSON per (run, clip), so a stopped session resumes (`RESUME_DIR`). Uses the encoder dataset via a symlink under the official file name (the builder reads both formats). Estimate: ≈ 4 min per clip per checkpoint → 6 checkpoints × 20 clips ≈ 8 h (one session, two if needed).
- **Summary:** `summarize_round` (cell 5 of the selection notebook): one row per run, best first: J&F, J, F, ΔJ&F / ΔF vs the baseline, clips better / worse, Wilcoxon p, noise floor, `win` (Δ > floor and more clips better than worse), and the guardrails rec / motion / tmp / s/step / peak GiB. Saved as `round_summary_per_item.csv` / `_summary.json`.

## Steps

1. After T22 is merged: when R1 starts, read s/step and peak GiB from cell 5 of the first notebook; log them here; confirm 3000 steps fit in 12 h (Q3).
2. Fix the 20 train clips (seeded draw, listed here) and `summarize_round` + test.
3. Training notebook: `RUN` / `RUNS` cell + diff print.
4. Selection notebook. _(Changed: no separate val-split check; the notebook calls the same functions as T16, which reproduced the paper. Sanity check instead: `native` on the train clips should be in V-JEPA's range, ≈ 0.6–0.75.)_
5. **R1:** Monzir starts 6 sessions; then the selection notebook; summary → R1 winners (Monzir decides). Then calibrate `r2_tgm` from `r1_base` (T08 Design 6).
6. **R2**, same; **R3**, same.
7. Final settings: score the winner once on the 30 DAVIS val clips (the reported benchmark). Record the settings and D-xxx.

## Tests / Regression Checks

- `RUNS` overrides: every override key exists in `CropTrainConfig` (error otherwise); `r1_base` gives exactly the default config.
- Selection notebook: `native` J&F on the 20 train clips in V-JEPA's range (≈ 0.6–0.75); every checkpoint's step = 3000 (checked in cell 3).
- `summarize_round` unit test.

## Done When

- _(Changed 2026-12-26, Monzir: closed after R1.)_ R1 ran (6 runs, notebooks in `results/T23/`); provisional picks from the training-side numbers, report `docs/experiments/T23_r1_tuning_report.md`.
- _(Moved to T24.)_ Exp 3 selection of the R1 checkpoints, `R1_WINNERS`, then R2 / R3 and the final DAVIS val score.

## Implementation Log

- 2026-12-23 — Task file written. Monzir: V-JEPA teacher, ≤ 6 sessions × ≤ 12 h, "the standard option" (full-length OFAT), all recommendations accepted (train-split selection clips, A′ as a run, T22 / T23 split). Takes over T08_training's runs and T09_training. D-076.
- 2026-12-23 — No separate smoke session (T22 Q8): s/step and peak come from cell 5 of the first R1 runs (Q3, Step 1, R3 row updated).
- 2026-12-23 — Q7 (branch: shared with T22) and Q8 (student stays bf16) answered by Monzir. Q3 expectation: with the fp16 teacher (D-077) 3000 steps are estimated at ≈ 6.5–7.5 h, inside 12 h. The encoder is on Kaggle as dataset `vjepa21_vitl_encoder` (Monzir). Status → in progress.
- 2026-12-23 — **Steps 2–4 written (no local run: no torch here; all files compile).**
  - `anyup/tuning.py` + `tests/test_tuning.py` (8 tests: r1_base = default config; every R1 run changes exactly one field; unknown run / field refused; R2 refuses until `R1_WINNERS` / `R2_TGM_LAMBDAS` are set, then `2x` doubles the base value; `calibrate_tgm` gives each temporal term half of the share and λ_temporal 0.1 on T08's example; `select_clips` fixed and seeded; `summarize_round` deltas / noise floor / win; `train_metrics` reads the three files).
  - `training/Train_3D_crop.ipynb`: cell 2 `RUN` → overrides + printed diff; cell 4 also runs `test_tuning.py`.
  - `training/tuning/t23_select_exp3.ipynb` (5 code cells: setup + tests, config, clips / models / memory check / store, loop, summary).
  - Checked: the evaluation wrapper's `window_t` 4 equals training's 3 at 4 feature frames per call (all |Δt| ≤ 3), so the selection is not affected by S13.
  - Design changed: run table in `tuning.py` instead of the notebook; `train_metrics` added; Step 4's val check replaced by the `native` range check (Design, Steps, Tests updated).
- 2026-12-26 — **r1_base finished** (Kaggle 2 × T4, 3000 steps): 7.69 s/step median (smoke 6.9), peak alloc 9.97 / reserved 13.57 GiB (93 %), 0 skipped steps; val rec 0.2496 (step 500) → 0.2426 (step 3000), still falling; report verdict WORKING (rec vs init −7.6 %, vs bilinear 0.2725 → 0.2421, 100 % of val clips; motion 0.36× the teacher's; sc 0.2 % of the loss). Notebook: `results/T23/r1_base/r1_base.ipynb`.
- 2026-12-26 — **Folders reorganized (Monzir's choices):** run outputs go to `results/T23/<run>/` (committed, no `.pth`; `results/T23/README.md`); `experiments/t23_select_exp3.ipynb` → `training/tuning/t23_select_exp3.ipynb`; `training/upload_inter4k_kaggle.ipynb` → `training/data_prep/`. `train_crop.py`, `crop_report.py`, `Train_3D_crop.ipynb` stay (called by path). Path references updated in `anyup/tuning.py`, this file, `Train_3D_crop.ipynb`, T15 task file. D-078.
- 2026-12-26 — **All six R1 training runs finished** (notebooks in `results/T23/<run>/`; `r1+15fps.ipynb` renamed to `r1_fps15/r1_fps15.ipynb`). All: 65 tests pass, peak alloc 9.97 GiB, 0 skipped steps, verdict WORKING. Final val rec (training validation, 100 clips): base 0.2426, seed2 0.2421, lr1e-4 0.2454, lr4e-4 0.2420, fps15 0.2384, sc1 0.2433; median s/step 7.05–7.69. Report motion at step 3000: base 0.36, lr1e-4 0.20, lr4e-4 0.36, fps15 0.38, sc1 0.34. fps15's val numbers are on 15 fps clips (its bilinear rec 0.2668 vs 0.2725), so its rec is not comparable with the others. The Exp 3 selection (`t23_select_exp3.ipynb`) has not run yet: R1 winners wait for it.
- 2026-12-26 — **Bug found in the report's `motion` metric** (`anyup/data/training/crop_report.py:183`, from T15): per-clip ratio `|Δpred| / |Δteacher|.clamp_min(1e-8)`, then a mean over clips. In `r1_seed2`'s report one near-static clip makes it explode (bilinear 42 242, step 3000 33 670), so its mean is meaningless. Training is not affected (report only); `tuning.train_metrics` copies this value into the round summary. Fix not decided yet (Monzir).
- 2026-12-26 — **Selection run deferred (S35, Monzir: no time now; it is the next step).** Provisional R1 picks from the training-side numbers only (report val means at step 3000; noise = base vs seed2: rec 0.0010, tmp 0.0002): **lr 4e-4** (rec 0.2416 vs 0.2421, inside noise; tmp 0.3722 vs 0.3741, about 10× the noise; ahead at every checkpoint, e.g. step 1500 0.2435 vs 0.2458); **data_fps 30** (fps15 ties on relative gains: rec vs its own bilinear −11.0 % vs −11.2 %, tmp vs init −7.4 % vs −7.0 %); **lambda_sc 0.1** (sc1: rec 0.2428, tmp 0.3743, a tie); **lr 1e-4 rejected** (rec 0.2449, tmp 0.3873, motion 0.20×). Not yet written to `R1_WINNERS` in `anyup/tuning.py`: needs Monzir's OK.
- 2026-12-26 — **T23 closed (Monzir: "close t23 now").** Report: `docs/experiments/T23_r1_tuning_report.md`. Done When changed in place (R1 only). Exp 3 selection → T24 (S35). R2 / R3 not run (S36). `R1_WINNERS` in `anyup/tuning.py` left `None`: set in T24 after the selection. D-079.
- 2026-12-26 — Report updated to the current situation (findings, R2 explained, what is left, risks); `r2_tgm` λs computed from `r1_base` with `calibrate_tgm`: λ_temporal 0.100, λ_tgm_mag 0.091 (not written to `R2_TGM_LAMBDAS`). T22 / T23 are on `main` (merged by Monzir), so `REPO_BRANCH` → `"main"` in `Train_3D_crop.ipynb` and `t23_select_exp3.ipynb`.
