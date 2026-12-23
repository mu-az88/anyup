# P1_training — Training Pipeline Fixes: Big Picture Plan

## Where We Are

- **Numbering:** Muaaz's plans are `P1_training`, `P2_training`, … and his tasks `T01_training`, `T02_training`, …, kept separate from Munther's `P1, P2, …` / `T01, T02, …` (D-009). Munther's P1 (experiments) closed on 2026-11-10 (`docs/plan/P1_experiments/plan.md`).
- This plan fixes the training pipeline (`Train_3D_full.ipynb` + `anyup/data/training/`) before any retraining for the paper.
- **Branches:** `main` is the base. Each fix gets its own `fix/...` branch from `main`, is tested and committed there, and is merged into `main` only after its Colab debug pass (D-008).
- **Logging:** each task has a file here (from `docs/plan/_templates/task_template.md`) with its Q&A and Implementation Log. Cross-task decisions also go in `docs/DECISIONS.md`. Skipped checks go in `docs/skipped_and_future_concerns.md` (D-009).
- **This file is a stub.** Scope, phases and the order of the remaining work in this plan are still to be planned. Known candidates are in the "Issues for P2 (training pipeline)" section of Munther's P1 plan. That plan also names his next phase "P2, training-pipeline fixes", so agree with him who fixes what.
- **Status update (2026-12-17, D-057).** Monzir took over the training pipeline (D-044, D-045). Training now runs in his P2 (`docs/plan/P2_optimization/`): crop-as-target (AnyUp 2D scheme) as a DDP script on Kaggle 2 × T4 (T14, T15; `training/Train_3D_crop.ipynb`, `anyup/data/training/crop_train.py`). `Train_3D_full.ipynb` is kept only as the old 2×-blur baseline (D-048, overrides D-034's "one entry point"). The UCF-101 loader is deleted; Inter4K is the only training set (D-043). The run order R1 → R2 → R3 (D-036) no longer applies: T15 went straight to the crop-as-target scheme on Inter4K. The T15 check run (3000 steps) trains, but the step-3000 checkpoint is below AnyUp 2D on the trusted Exp 3 benchmark (D-056).
- **Update (2026-12-17, D-059).** Muaaz reviewed T15's code; T06_training is closed. Muaaz is handling: the DDP bad-batch hang and the stale `REPO_BRANCH` in three notebooks (review findings 1 and 3, issues v2 C8 / C9); **T08_training**, a review of the temporal loss against related work (only one tubelet pair per window at T = 4; motion 0.37× the teacher's); **T09_training**, λ tuning, last, after T08. Their task files come from Muaaz. R1 (T01_training Step 6) is cancelled. _(2026-12-17, D-064: λ tuning is for later and not assigned to anyone, so T09_training has no Task Index row for now.)_ _(Superseded 2026-12-21, D-063; confirmed by Monzir 2026-12-23, D-075: Monzir owns λ tuning and T09_training.)_
- **Current issue list:** `docs/issues & improvements/training_pipeline_issues_v2.md` (status of every v1 item, open issues, which questions in the task files are still valid). It replaces the v1 list and its triage.

## Done Before This Template

- **Teacher 16-frame fix**, branch `fix/teacher-full-16frame-clips` (D-001, D-004–D-006). It was planned in the older format and kept as is: `teacher_16frame_plan.md` (this folder). Local work and tests are done (commit `c6d1036`). Colab Step 0 passed (D-019); debug run T=2/4 pass, validation ≈ 6.4 min per pass (D-021, D-023); T=8 moved to T04_training (S14), where it passes on a T4 (D-031). Done; merged into `main` (`f05ea4d`, D-026).

## Task Index

Task IDs run across all of Muaaz's plans (`P2_training` continues from the last `T…_training` number). Status: `todo` → `Q&A` → `in progress` → `done` (or `blocked`).

| ID | Task | Phase | Status | File |
|---|---|---|---|---|
| — | Teacher always sees 16 native-stride frames (pre-template) | — | done (D-023; T=8 → T04_training / S14); merged (D-026) | `teacher_16frame_plan.md` |
| T01_training | Temporal loss matches teacher dynamics | — | done (D-032; T4 debug run passes, ratio 0.36–0.76 at full λ); merged (`f8136d6`). Step 6 (R1 λ tuning on UCF-101) never ran and no longer applies (UCF loader deleted, D-043; λ tuning moved to the P2 tuning list, D-048). T15 data point: ratio 0.31 at λ 0.2 (D-057) | `T01_training_temporal_dynamics_loss.md` |
| T02_training | Pass `window_t` from the config to the model (S13) | — | done (D-033; Colab print `window_t=3`); merged (`dfb14dc`) | `T02_training_window_t_passthrough.md` |
| T03_training | Retire `train_3d.py`; `Train_3D_full.ipynb` is the training entry point | — | done (D-034; pytest 415 → 341 passed, −74 as planned); merged (`7820013`) | `T03_training_retire_train_3d_script.md` |
| T04_training | Compute the image half once per training step, so T=8 fits on a T4 (S14) | — | done (D-031; T=8 10.26 GiB on a T4); merged (`726dd0c`) | `T04_training_shared_image_encoding.md` |
| T05_training | Training monitor module: speed, memory, validation time, NaN and out-of-memory checks in every run (before T04) | — | done (D-028; merged, `547977c`) | `T05_training_train_monitor.md` |
| T06_training | Crop-as-target training: input = sharp full frame, target = zoomed crop (issues file A4) | — | done (2026-12-17, D-059): implemented by Monzir's T15 (D-048; settings D-047); check run done (D-056); reviewed by Muaaz (findings in the T15 log). Final values in the task file (D-057) | `T06_training_crop_as_target.md` |
| T07_training | Training data: aspect-correct resize, clip-consistent flip + colour jitter, random temporal stride, decode-failure logging, Inter4K dataset (issue A5) | — | done (D-038–D-043; Inter4K 1080p 30 fps, chunk loader; Colab check skipped → S24, partly checked by T15 on Kaggle: data wait 0.01 s/step, D-057) | `T07_training_data_and_augmentation.md` (briefing: `T07a_training_briefing.md`) |
| T08_training | Temporal loss review: temporal losses in related work vs ours (T01); keep or change. First related work: TGM (Video Depth Anything) | — | closed → moved (2026-12-23, D-076): A′ code → Monzir's T22, runs E0 / E−1 / E1 → T23 (`r1_base`, `r2_lt0`, `r2_tgm`). Its blocker (B2 row) was dropped by D-066 | `T08_training_temporal_loss_review.md` |
| T09_training | λ tuning for the temporal loss (replaces T01 Step 6 / R1); after T08; owner: Monzir (handed over 2026-12-21, D-063) | — | closed → moved to Monzir's T23 (2026-12-23, D-076) | `T09_training_lambda_tuning.md` |
| T10_training | T15 review fixes: bad-chunk logging on every GPU (C8: the hang was a false alarm) + stale `REPO_BRANCH` in 3 notebooks (C9), assigned by Monzir (D-059) | — | done (D-061; local tests; Kaggle check skipped → S31); merged (`55ea74d`) | `T10_training_t15_review_fixes.md` |
