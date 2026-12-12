# T14 — Training-Step Memory and Time Diagnosis (Kaggle 2 × T4)

| Field | Value |
|---|---|
| Task ID | T14 |
| Plan | P2 Optimization (`plan.md`) |
| Branch | `optimization` |
| Status | in progress |
| Depends on | T04_training (shared image encoding, its T4 numbers are the reference) |
| Blocks | the choice of target grid / guide / T / batch / memory method for the next training run |

## Goal

Measure, on random video, the largest target grid, guide, frames and batch the real AnyUp3D training step fits on a T4 (Kaggle has two), for each memory method, with time per step and per-phase memory. Monzir runs the notebook and sends the results; the maximum settings are chosen from them.

## Scope

- In scope:
  - `anyup/data/training/step_profiler.py`: the training step of `Train_3D_full.ipynb` cell 25 at full λ, phase timing / memory, the memory methods, the OOM-safe sweep, summary tables.
  - `tests/test_step_profiler.py` (CPU, tiny random VideoMAE).
  - `training/diagnostics/T14_step_memory_diag.ipynb` (Kaggle + Colab) and `training/diagnostics/ddp_step.py` (DDP, `torchrun`).
- Out of scope:
  - Changes to `anyup/model.py` or the training notebook: the methods live only in the profiler.
  - Data loading (the video is generated on the GPU), validation, checkpoint saving.
  - Precision changes and the attention rewrite (deferred, see `plan.md`).

## Q&A (decisions agreed before implementation)

| # | Question | Answer |
|---|---|---|
| A | Geometry | Monzir: get the maximum target grid N; input always N/2; the guide only has to fit memory and stay bigger than the target. Teacher at 16·N px (VideoMAE position table resized, as T12). |
| A1 | Guide sizes | G = k·N, k ∈ {1, 2, 4, 8} (k = 1 as the floor). |
| B/C | Upsampling ratio, evaluation | Real-world cases are 4× and 14–16×. The diagnostic sweeps 2× (worst case for memory: what fits at 2× fits at 4×). 4× training belongs to the training change (T06_training). |
| D | Owner | Monzir. At close-out, Muaaz's T06_training becomes "review what Monzir did". |
| 1 | Plan / ID | `docs/plan/P2_optimization/`, T14. |
| 2 | Folder | `training/diagnostics/` (new); measurement code in `anyup/data/training/step_profiler.py` + tests. |
| 3 | Branch | `optimization`. |
| 4 | Platform | Kaggle and Colab, detected; GPU-1 methods are skipped with one GPU. |
| 5 | Teacher | Real VideoMAE-B (`MCG-NJU/videomae-base`, SDPA attention when available), random video. |
| 7 | Precision | bf16 autocast, as training. |
| 8 | Frames / batch | T ∈ {2, 4, 8, 16}; batch sweep {2, 4, 8, 16} at G = 2·N (Monzir: "increase the batch depending on the number of frames"). |
| 9 | Methods | normal, ckpt, teacher_gpu1, ckpt_teacher_gpu1, cpu_offload, gpu1_offload. |
| 10 | DDP | Yes: `torchrun` script, best single-GPU normal/ckpt config per N, up to 4 runs. |
| 11 | Steps | 2 warm-up + 5 timed, median. |
| 12 | CUDA OOM | Caught and recorded; larger guide / batch / T / N are pruned after a failure. |
| 13 | CPU RAM | `cpu_offload` stops itself at 20 GiB offloaded (Kaggle; Colab 6) or when free RAM would drop below 4 GiB. |
| 14 | Results | `sweep_results.csv` (one row per config, written as it goes, resumable), `ddp_results.csv`, `summary.json`, summary tables, zip. |

Answers 1–14 are the recommended defaults. Monzir did not answer them one by one; his reply was "do this and then generate the notebook right away" (2026-12-12). The same reply skipped the step of approving this task file before implementation.

## Design

**One step (`StepRunner._step`)**, as cell 25 with the student window at tubelet 0. Shapes: B batch, S = 16·N.
1. `teacher_main`: teacher on the sharp crop (B, 16, 3, S, S) → gt (B, 768, T/2, N, N); teacher on the half-size crop → bilinear to N/2 → (B, 768, T/2, N/2, N/2); guide = first T frames resized to G → (B, 3, T, G, G).
2. `encode`, `decode_main`, `teacher_aug` (noise 0.05), `decode_aug`: `StudentStep.forward`, one module so DDP can wrap it.
3. `loss`: rec + 0.1 · input consistency + 0.1 · self-consistency + 0.2 · temporal (copied from cell 15 / `temporal_dynamics_loss`).
4. `backward` (GradScaler), `optim` (unscale, clip 1.0, AdamW).

Each phase boundary synchronizes the GPUs and records time and the peak allocated memory per GPU since the last boundary, plus process RSS.

**Methods:**
- `ckpt` wraps every layer of the 5 encoders (`image`, `query`, `key`, `key_features`, `aggregation`) and the cross-attention block in non-reentrant `torch.utils.checkpoint`.
- `cpu_offload` / `gpu1_offload` use `saved_tensors_hooks` around the student forward and the losses. Tensors ≥ 1 MiB are copied to pinned RAM or GPU 1 and back in backward.
- The teacher methods move the teacher (and the video) to GPU 1.

**Sweep:** guide sweep at batch 1, batch sweep at G = 2·N, pruning after the first failure, resume from the CSV.

## Steps

1. Profiler module + tests. 
2. DDP script, tested on CPU (gloo, 2 processes). 
3. Notebook; summary cell dry-run on a synthetic sweep. 
4. Monzir runs it on Kaggle (T4 × 2) and sends `sweep_results.csv`, `ddp_results.csv`, `summary.json`.
5. Analysis: maximum target grid per T and method, guide and batch limits, time per step, recommendation for the next run.
6. Close-out: update T06_training to "review what Monzir did".

## Tests / Regression Checks

- `ckpt` gives the same forward output (`torch.equal`) and gradients (rtol 1e-5) as `normal`, on CPU fp32.
- `ckpt` saves < 50 % of the bytes autograd keeps (`saved_tensors_hooks` count).
- OOM caught with the GPU named; GPU-1 methods skipped without GPU 1; RAM budget raises before allocating.
- Sweep pruning and resume (fake runner).
- Smoke step in the notebook (Cell 3): the current geometry (N=14, guide 224, T=8, batch 1) against T04_training's T4 numbers (10.05 GiB, 2.85 s/step).

## Done When

- The Kaggle run's CSVs are analysed, and the maximum settings per method are reported to Monzir with time per step.
- T06_training is marked "review what Monzir did".

## Implementation Log

- **2026-12-12, Step 1:**
  - Added `anyup/data/training/step_profiler.py` and `tests/test_step_profiler.py`.
  - Local CPU env: torch 2.15.0+cpu, transformers 5.27.1 (scratch venv).
  - pytest: 8 passed. With the neighbouring suites (`test_shared_image_encoding`, `test_temporal_dynamics_loss`): 30 passed.
  - Checkpointing: output equal, grads within tolerance. Saved bytes 513.4 → 128.6 MiB (25 %), measured at guide 64², T=4, fp32 CPU.
  - Fix: `Teacher.to` also moves the position table (a plain attribute, not moved by `.to()`).
- **2026-12-12, Step 2:**
  - Added `training/diagnostics/ddp_step.py`.
  - `torchrun --nproc_per_node=2 … --tiny --method ckpt` on CPU (gloo): OK, 0.55 s/step on both ranks, row written.
  - DDP needs `find_unused_parameters=True`: the attention `out_proj` is never used, because the block returns the averaged attention weights, not the layer output.
- **2026-12-12, Step 3:**
  - Added `training/diagnostics/T14_step_memory_diag.ipynb` (8 cells), generated by a script.
  - Dry run of Cell 2 + Cell 5 on a synthetic sweep with a fake memory model: 768 rows (176 OK, 17 OOM, 572 PRUNED, 3 SKIP_NO_GPU1), all tables print.
  - Not run on a GPU yet: that is Step 4.
