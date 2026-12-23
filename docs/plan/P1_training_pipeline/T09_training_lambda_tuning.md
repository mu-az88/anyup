# T09_training — Temporal Loss Weight (λ) Tuning

| Field | Value |
|---|---|
| Task ID | T09_training |
| Plan | P1_training Training pipeline (`plan.md`) |
| Branch | — (not created) |
| Status | closed → moved to Monzir's T22 / T23 (2026-12-23, D-076) |
| Owner | Monzir (handed over 2026-12-21, D-063) |
| Depends on | T08_training (the temporal loss may change, so λ is tuned last); T15 (Monzir: the crop-as-target training it runs on) |
| Blocks | — |

## Goal

Choose `lambda_temporal` (and the warm-up length, if agreed) for the crop-as-target training, once the temporal loss itself is settled by T08_training.

## Scope

- In scope: the temporal weight λ and, if agreed, its warm-up.
- Out of scope: the loss definition (T08_training); other hyperparameters.

## Starting point (2026-12-17)

- **Replaces T01_training Step 6 (R1), cancelled on 2026-12-17.** R1 tuned λ on the old pipeline (UCF-101, synthetic blur-2× targets, `Train_3D_full.ipynb`). That pipeline has since been replaced by Inter4K + crop-as-target (D-043, D-045, D-048), so a λ from R1 would not transfer. Branch `run/t01-lambda-tune` was deleted; Muaaz reports the Colab run had already stopped. Its Drive files (`lambda_tuning_run/`) are left as they are.
- **Current values** (`anyup/data/training/crop_train.py`): `lambda_temporal = 0.2`, `temporal_warmup_steps = 1000`.
- **T15 check run (3000 steps):** temporal 24.1 % vs rec 73.8 % of the loss, so the ratio is ≈ 0.33. T01_training aimed for 0.1–0.3. This is one run at one λ; it shows where λ sits now, not what it should be.
- **D-059 (Monzir, 2026-12-17):** records R1 cancelled and T08 / T09 opened; "who owns the temporal λ (his T09 or the P2 tuning list) is not decided yet". The T15 ratio is 0.31 as a median over steps 1000–3000 (issues v2 B4). The next run starts from `anyup_paper.pth` (D-058), so T15 numbers are from a different init.
- **Overlap with Monzir:** his P2 follow-up "Hyperparameter tuning" (`docs/plan/P2_optimization/plan.md`, not started) already lists "temporal 0.2" and the temporal warm-up (T15 O3). Who tunes λ must be agreed with him before this task starts.

## Q&A (decisions agreed before implementation)

_Not started. Questions to ask (draft):_

| # | Question | Answer |
|---|---|---|
| 1 | Owner: this task, or Monzir's P2 tuning follow-up? | **Monzir** (Muaaz, 2026-12-21, D-063): he owns the temporal λ; T09 stays open as a task and is handed to him. |
| 2 | Criterion: the temporal / rec ratio target (T01: 0.1–0.3), Exp 3 J&F on V-JEPA 2.1, the motion ratio, or a mix? | — |
| 3 | Method: one run read off the logged ratio (as R1 planned), or a sweep of several λ values? Hardware (Kaggle 2 × T4 / paid GPU)? | — |
| 4 | Tune the warm-up length too? | — |

## Design

_After Q&A._

## Steps

_After Q&A._

## Tests / Regression Checks

_After Q&A._

## Done When

_After Q&A._

## Implementation Log

- 2026-12-17 — Task created (status todo), at Muaaz's request: "we will see about lambda later, add it as a task, cancel the old lambda run … lambda tuning comes last". It takes over T01_training Step 6 (R1), which is cancelled. D-060.
- 2026-12-21 — Q1 answered: Monzir owns the temporal λ; T09 is kept and handed to him (Muaaz). D-063.
- 2026-12-23 — **Closed, moved (Monzir, D-076).** Monzir does the remaining work alone until training starts. λ tuning is round R2 of T23 (`docs/plan/P2_optimization/T23_hyperparameter_tuning.md`), with the V-JEPA 2.1 teacher; criterion and method answered there (Q2–Q4 of this file).
