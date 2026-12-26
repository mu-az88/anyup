# T23 — Round 1 tuning report (V-JEPA 2.1 teacher, Kaggle 2 × T4)

**Date:** 2026-12-26 · **Branch:** `t22-vjepa-teacher` · **Task:** `docs/plan/P2_optimization/T23_hyperparameter_tuning.md`
**Run notebooks:** `results/T23/<run>/<run>.ipynb` · **Next step:** T24 (Exp 3 selection of these checkpoints)

## Summary

Six one-factor training runs (3000 steps each, V-JEPA 2.1 ViT-L teacher, crop-as-target) all improved over the AnyUp 2D initialisation (validation reconstruction −7.6 %) and over bilinear on every validation clip. A learning rate of 4×10⁻⁴ gave the lowest reconstruction and temporal error; frame rate and self-consistency weight had no measurable effect. Selection on the downstream benchmark (Exp 3) has not run yet (T24), so the values below are provisional.

## Setup

One factor at a time from `r1_base` (`CropTrainConfig` defaults: lr 2e-4, `data_fps` 30, `lambda_sc` 0.1, seed 42). Inter4K 1080p, view 448, T 4, K 4, batch 2 per GPU, 3000 steps. Metrics: the training report (`crop_report.py`) on 100 Inter4K val clips at step 3000. `rec` = reconstruction loss, `tmp` = temporal dynamics loss (both lower is better), `motion` = output change over time / teacher's (1 = same).

## Results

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

All six runs: 65/65 tests passed, 0 skipped steps, 0 bad chunks, report verdict WORKING. Noise floor (base vs seed2): rec 0.0010, tmp 0.0002.

## Provisional choice (training-side numbers only)

| value | choice | reason |
|---|---|---|
| lr | **4e-4** | best rec (inside noise) and tmp (≈ 10× noise); ahead at every checkpoint (step 1500: rec 0.2435 vs 0.2458) |
| data_fps | **30** (keep) | fps15 ties on relative gains |
| λ_sc | **0.1** (keep) | sc1 ties |
| lr 1e-4 | rejected | worse on rec, tmp and motion |

## Expectations

- Every R1 change moves rec by under 0.3 %, so Exp 3 differences between these checkpoints are likely small.
- Validation rec is still falling at step 3000 in every run: training length is likely a larger lever than any R1 value.
- Motion stays at 0.36× the teacher's: the output is still too static. The temporal term (`r2_tgm`, R2) targets this.
- Risk: the T15 check run also improved rec but lost to AnyUp 2D on 26/28 Exp 3 clips. Whether any R1 checkpoint beats AnyUp 2D is unknown until T24 (S35).
