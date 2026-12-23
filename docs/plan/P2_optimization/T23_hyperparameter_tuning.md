# T23 — Hyperparameter Tuning (V-JEPA teacher, Kaggle, parallel runs)

| Field | Value |
|---|---|
| Task ID | T23 |
| Plan | P2 Optimization (`plan.md`), follow-up "Hyperparameter tuning" |
| Branch | `run/t23-tuning` (planned; Monzir creates it from `main` after T22 is merged) |
| Status | Q&A (task file written 2026-12-23, waiting for Monzir's OK) |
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

- **Training: `training/Train_3D_crop.ipynb`, one notebook for every run.** Cell 2 gets `RUN = "r1_base"` and a table `RUNS = {name: overrides}` holding the whole grid above. The notebook applies the overrides to the base config, writes `cfg_in.json` and prints the diff vs base. Six Kaggle copies differ only in `RUN`. `run_name` = `RUN`, so outputs never mix (D-037). Resume: point `resume` at the last checkpoint of the same run (Kaggle input).
- **Selection: `experiments/t23_select_exp3.ipynb`** (new, based on `exp3_vjepa_upsampling.ipynb`): `SPLIT = "train"`, the fixed 20-clip list, `CHECKPOINTS = [...]` (all of a round), runs `anyup3d` only per checkpoint; `native`, `bilinear`, `anyup2d` once per clip list, cached. Per-clip and per-checkpoint results saved to disk, resumes over sessions. Estimate: ≈ 4 min per clip per checkpoint → 6 checkpoints × 20 clips ≈ 8 h (one session, two if needed).
- **Summary:** `anyup/tuning.py` (`summarize_round`): reads the selection results + each run's last validation + report metrics → one table per round (J&F, F, Δ vs round baseline, noise floor, guardrails, s/step, peak GiB), saved as CSV / JSON. Unit test on made-up results.

## Steps

1. After T22 is merged: when R1 starts, read s/step and peak GiB from cell 5 of the first notebook; log them here; confirm 3000 steps fit in 12 h (Q3).
2. Fix the 20 train clips (seeded draw, listed here) and `summarize_round` + test.
3. Training notebook: `RUN` / `RUNS` cell + diff print.
4. Selection notebook; check on 2 clips × 1 checkpoint that `anyup2d` / `native` agree with T16's numbers on the val split (same code path, other split).
5. **R1:** Monzir starts 6 sessions; then the selection notebook; summary → R1 winners (Monzir decides). Then calibrate `r2_tgm` from `r1_base` (T08 Design 6).
6. **R2**, same; **R3**, same.
7. Final settings: score the winner once on the 30 DAVIS val clips (the reported benchmark). Record the settings and D-xxx.

## Tests / Regression Checks

- `RUNS` overrides: every override key exists in `CropTrainConfig` (error otherwise); `r1_base` gives exactly the default config.
- Selection notebook on val clips gives T16's numbers for `native` / `anyup2d` (same code, split changed only).
- `summarize_round` unit test.

## Done When

- R1–R3 ran, each round's table is saved and its winner is recorded here with Monzir's decision.
- The final settings are scored once on DAVIS val and written into `crop_train.py` defaults (or the long-run notebook), with a D-entry.

## Implementation Log

- 2026-12-23 — Task file written. Monzir: V-JEPA teacher, ≤ 6 sessions × ≤ 12 h, "the standard option" (full-length OFAT), all recommendations accepted (train-split selection clips, A′ as a run, T22 / T23 split). Takes over T08_training's runs and T09_training. D-076.
- 2026-12-23 — No separate smoke session (T22 Q8): s/step and peak come from cell 5 of the first R1 runs (Q3, Step 1, R3 row updated).
