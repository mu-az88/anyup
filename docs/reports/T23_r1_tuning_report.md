# T23 — Tuning Report: Round 1 Results, Findings, and the Way Forward

**Updated:** 2026-12-26 · **Branch:** `main` · **Task:** `docs/plan/P2_optimization/T23_hyperparameter_tuning.md` (closed after R1, D-079)
**Run notebooks:** `results/T23/r1/<run>/<run>.ipynb` · **Next task:** T24 (`T24_r1_exp3_selection.md`)

## 1. Current situation

Six one-factor training runs (3000 steps each, V-JEPA 2.1 ViT-L teacher, crop-as-target, Kaggle 2 × T4) all trained cleanly and all improved over the AnyUp 2D initialisation (validation reconstruction −7.6 %) and over bilinear on every validation clip. A learning rate of 4×10⁻⁴ gave the lowest reconstruction and temporal error; frame rate and self-consistency weight had no measurable effect. These picks rest on training-side numbers only: the downstream test (Exp 3 J&F, the paper's target) has not run yet (T24). Rounds R2 and R3 were not run (S36).

## 2. Setup

One factor at a time from `r1_base` (`CropTrainConfig` defaults: lr 2e-4, `data_fps` 30, λ rec 1.0 / inp 0.1 / sc 0.1 / temporal 0.2, temporal warm-up 1000 steps, seed 42). Inter4K 1080p, view 448, T 4, K 4, zoom r 2, batch 2 per GPU, 3000 steps (cosine `T_max` 50,000, so the LR is nearly constant over a run). Metrics: the training report (`crop_report.py`) on 100 Inter4K val clips at step 3000.

- `rec`: reconstruction loss against the teacher's crop features (lower is better).
- `tmp`: temporal dynamics loss: how far the output's frame-to-frame change is from the teacher's (lower is better).
- `motion`: size of the output's change over time divided by the teacher's (1 = same; below 1 = too static).

## 3. Results

| run | change | rec | tmp | motion | s/step | peak alloc GiB |
|---|---|---|---|---|---|---|
| bilinear | reference | 0.2725 | 0.4780 | 0.77× | – | – |
| init (AnyUp 2D weights) | reference | 0.2621 | 0.4021 | 0.09× | – | – |
| r1_base | — | 0.2421 | 0.3741 | 0.36× | 7.69 | 9.97 |
| r1_seed2 | seed 43 (noise) | 0.2431 | 0.3739 | invalid¹ | 7.25 | 9.97 |
| **r1_lr4e-4** | lr 4e-4 | **0.2416** | **0.3722** | 0.36× | 7.23 | 9.97 |
| r1_lr1e-4 | lr 1e-4 | 0.2449 | 0.3873 | 0.20× | 7.51 | 9.97 |
| r1_sc1 | λ_sc 1.0 | 0.2428 | 0.3743 | 0.34× | 7.49 | 9.97 |
| r1_fps15 | data_fps 15 | 0.2375² | 0.4233² | 0.38× | 7.05 | 9.97 |

¹ The report's `motion` metric is a mean of per-clip ratios; one near-static clip makes it explode in this run (bilinear 42 242×). Report bug, training not affected (`crop_report.py:183`).
² Validated on 15 fps clips (bilinear rec 0.2668), so only its relative gains compare: rec vs bilinear −11.0 % (base −11.2 %), tmp vs init −7.4 % (base −7.0 %).

All six runs: 65/65 tests passed, 0 skipped steps, 0 bad chunks, 0 % of steps gradient-clipped, report verdict WORKING. Noise floor (base vs seed2): rec 0.0010, tmp 0.0002.

## 4. What we learned from R1

1. **The pipeline is sound on Kaggle.** V-JEPA teacher in fp16 (D-077), DDP on 2 × T4, checkpointing and validation all ran 3000 steps with identical memory (9.97 GiB allocated, 13.57 GiB reserved, 93 % of a T4) and no data waiting (0.01 s per 7.7 s step). This closes T22's open Kaggle check in practice.
2. **Training is faster than estimated:** 7.05–7.69 s/step against the 11–13 s/step estimate, so 3000 steps take about 6.4 h.
3. **The model learns, and does not overfit:** rec falls on train and val clips alike (−7.5 % / −7.6 %), and every part of the model receives gradient (10–19 % of the update each).
4. **The settings tested barely matter.** Every R1 change moves rec by under 0.3 %, mostly within the seed noise. Only lr 1e-4 is clearly worse (slower: rec 0.2449, motion 0.20×).
5. **Training is not finished at 3000 steps.** Validation rec is still falling at step 3000 in every run (base: 0.2496 → 0.2426 from step 500 to 3000). Training length is likely a larger lever than any R1 value.
6. **The output is still too static.** It changes over time at about 0.36× the teacher's rate (0.09× before training). No R1 setting fixed this, including 15 fps (0.38×). This is AnyUp3D's main known weakness.
7. **The self-consistency term is almost unused** (0.2 % of the loss at λ 0.1); raising it to 1.0 changed nothing measurable.

## 5. Provisional choice (training-side numbers only)

| value | choice | reason |
|---|---|---|
| lr | **4e-4** | best rec (inside noise) and tmp (≈ 10× noise); ahead at every checkpoint (step 1500: rec 0.2435 vs 0.2458) |
| data_fps | **30** (keep) | fps15 ties on relative gains |
| λ_sc | **0.1** (keep) | sc1 ties |
| lr 1e-4 | rejected | worse on rec, tmp and motion |

Not yet written to `R1_WINNERS` in `anyup/tuning.py`: T24 sets it after the Exp 3 test.

## 6. The R2 runs (planned, not run)

R2 starts from the R1 winners combined (`r2_base`) and changes one value per run. Its focus is the temporal loss, the part of training aimed at finding 6 (output too static). All runs cost the same as R1 (about 7 h, 2 × T4), except `r2_tgm` (≈ +30 MB GPU memory). Definitions: `anyup/tuning.py`, `R2_CHANGES`.

| run | what changes | question it answers |
|---|---|---|
| `r2_base` | nothing (R1 winners) | the reference the other R2 runs compare with |
| `r2_lt0` | temporal loss off (λ_temporal 0) | what the temporal term actually buys or costs; the control for `r2_tgm` |
| `r2_lt2x` | temporal loss ×2 (λ 0.4) | does a stronger temporal term raise motion without hurting rec? |
| `r2_tgm` | adds the A′ term (`tgm_mag`, after Video Depth Anything's temporal gradient matching): it penalises a *smaller* frame-to-frame change than the teacher's, i.e. it pushes directly against a static output. λs calibrated on `r1_base` so the two temporal terms share the temporal part of the loss equally | does a loss that targets motion size fix the 0.36× motion? |
| `r2_wu250` | temporal warm-up 250 steps instead of 1000 | does the temporal term help if it starts earlier? |
| `r2_inp0` | input-consistency loss off (λ_inp 0, AnyUp 2D's value) | is this extra term (2 % of the loss) needed? |

**`r2_tgm` calibration from `r1_base`** (`tuning.calibrate_tgm`; val total 0.3234, val temporal 0.0743, λ_temporal 0.2, A′ raw 0.4094 at step 3000): temporal share s = 0.230 → **λ_temporal 0.100, λ_tgm_mag 0.091**. Computed here, not yet written to `R2_TGM_LAMBDAS`.

**R3** (after R2): `r3_final` (R2 winners combined) and `r3_final_seed2` (its noise repeat), plus up to 4 runners-up or zoom r = 3.

If time is short, the two runs that matter most are `r2_tgm` and `r2_lt0`: they test the one known weakness, and the rest of R2 tests terms that R1 suggests matter little.

## 7. What is left

**Before the long run:**
1. **T24: Exp 3 test of the R1 checkpoints** (`training/tuning/t23_select_exp3.ipynb`, 20 DAVIS-2017 *train* clips, about 1.5–8 h depending on how many runs and clips). It checks the provisional picks on the paper's target and shows whether any R1 checkpoint beats AnyUp 2D (S35). Three questions wait in the T24 task file.
2. **Temporal loss (R2):** at least `r2_tgm` + `r2_lt0`, which can run in parallel with T24 if the provisional `R1_WINNERS` is accepted. Otherwise the long run starts with an output known to be too static.
3. **Close T22** (its Kaggle check passed in R1, finding 1; the encoder dataset's SHA-256 still has to be logged).
4. **Fix the `motion` metric** (`crop_report.py:183`: ratio of sums or median instead of a mean of ratios), so the long run's report is reliable.

**The long run:** ≈ 50,000 steps × 7.7 s ≈ 107 h, about 9–10 Kaggle sessions of 12 h chained by resume. Resume is exact in the local test (`test_resume_is_exact`) but has never been chained across real Kaggle sessions; the weekly Kaggle GPU quota may stretch it over several weeks.

**After the long run:** Exp 3 on the 30 DAVIS val clips (does AnyUp3D beat AnyUp 2D on V-JEPA 2.1 480p → 120×216?), re-runs of Exp 0–2 with the new checkpoint, then writing.

**Open scope question:** the paused P3 benchmarks (T19–T21: VideoMAE, CogVideoX, 4DS) wait for AnyUp3D trained on those backbones. The long run trains on V-JEPA only, so it does not unblock them. Decide whether the paper is V-JEPA-only, or whether multi-backbone training follows the long run.

## 8. Risks

- The T15 check run also improved rec but lost to AnyUp 2D on 26/28 Exp 3 clips. Lower training loss has not yet translated into a better downstream result; T24 is the first check of that for the V-JEPA teacher.
- Picks within the noise floor (lr 4e-4) may not hold on Exp 3.
