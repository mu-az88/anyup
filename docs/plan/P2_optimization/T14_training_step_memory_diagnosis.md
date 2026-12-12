# T14 — Training-Step Memory and Time Diagnosis: Crop-as-Target Pipeline (Kaggle 2 × T4)

| Field | Value |
|---|---|
| Task ID | T14 |
| Plan | P2 Optimization (`plan.md`) |
| Branch | `optimization` |
| Status | done |
| Depends on | T04_training (shared image encoding); T06_training's design (crop-as-target), now Monzir's |
| Blocks | the choice of r / guide / T / batch / K / self-consistency variant / memory method for the next training run |

## Goal

Agree on the right training pipeline, the AnyUp 2D crop-as-target scheme. Then measure on random video the largest zoom r, guide, frames and batch its training step fits on a T4 (Kaggle has two), for each memory method, with time per step and per-phase memory. Monzir runs the notebook and sends the results. The training settings are then agreed from them.

## Scope

- In scope:
  - `anyup/data/training/step_profiler.py`:
    - the crop-as-target training step;
    - phase timing and memory;
    - the memory methods;
    - the OOM-safe sweep and the K sweep;
    - the summary tables;
    - crop geometry helpers (`sample_offsets`, `cut_crops`, `slice_pred`) that the training code can reuse.
  - `tests/test_step_profiler.py` (CPU, tiny random VideoMAE).
  - `training/diagnostics/T14_step_memory_diag.ipynb` (Kaggle + Colab) and `training/diagnostics/ddp_step.py` (DDP, `torchrun`).
- Out of scope:
  - The training notebook itself: T06's implementation comes after the numbers are agreed.
  - Data loading (the video is generated on the GPU), validation, checkpoint saving.
  - Multi-backbone training and photometric data augmentation (Q7: later tasks).
  - Precision changes and the attention rewrite (deferred, `plan.md`).

## Q&A (decisions agreed before implementation)

**Round 2: the pipeline (Monzir, 2026-12-12, MCQ).** Replaces round 1's geometry (teacher at 16·N px, input = N/2), which was built on a misunderstanding of the training scheme. Round 1 is kept below for the record.

| # | Question | Answer |
|---|---|---|
| Q1 | How a training example is built | **AnyUp 2D scheme.** A big view of `tp·r` px. Input = teacher on the view shrunk to `tp` (real, sharp g×g features, g = tp/16). Targets = K crops of `tp` px cut from the view at full detail → teacher → g×g each. Compared with the output window at the crop's place. Output (g·r)². One output cell = 16 view px. |
| Q2 | Zoom factors to test | r ∈ {2, 3, 4} (output 28² / 42² / 56² at tp 224). |
| Q3 | Guide size to test | **224 and 448** px. |
| Q4 | Crops K to test | K ∈ {1, 2, 4}. The memory sweep runs at K = 4 (worst case); K = 1 and 2 are timed in a K sweep. |
| Q5 | Self-consistency | **Test both:** `feat` (ours: noisy view → teacher → other features, shared encoding) and `guide` (AnyUp 2D: colour-changed guide, same features, second guide pass). Both compare with `pred.detach()` at the training output grid. 2D compares at 224², but its target pass has the same inputs as `pred`. |
| Q6 | Teacher size | **224 and 448.** Data limit found on reading the answers: Inter4K is 1080p, so teacher 448 is tested at r = 2 only (an 896 px view; r = 3 would need 1344 px). |
| Q7 | Multi-backbone training, photometric data augmentation | Later, as separate tasks. |
| Q8 | Records | T14 holds the memory test. T06_training gets Monzir's answers written in (old → new) and becomes "review what Monzir did". |

**Round 3: AnyUp 2D first (Monzir, 2026-12-12).** "We should treat their work as the best possible results, and then try to downgrade things only if we couldn't make it to them."

| # | Question | Answer |
|---|---|---|
| R3.1 | What "exact AnyUp 2D" means | **Resolutions and comparison sizes only:** view 448, input 224 → 14×14, 4 crops of 224 → 14×14 GT, output 28×28, guide 224, self-consistency compared at 224×224 (with a separate no-grad target pass, as `train.py`), batch 4. Our augmentation, bf16, GradScaler, grad clip, weight decay and AdamW stay. Patch size: AnyUp 2D's patch-16 backbones (CLIP, SigLIP, ViT-B) give exactly these sizes, so nothing changes for VideoMAE. |
| R3.2 | Downgrade order when it doesn't fit | Memory methods first (no training change). Then **batch** 4 → 2 → 1 (batch = clips per step; mainly speed), then **K** 4 → 2 → 1, then **resolution**. Resolution, my reading of "resolution": the self-consistency size 224² → 112² → 56² → 28², then guide 224 → 112. To confirm with the results. |
| R3.3 | Settings beyond AnyUp 2D | Tested **after** the exact ones: r = 3, r = 4, guide 448, teacher 448, each on top of the configuration that fit. |
| R3.4 | Image augmentation | Not matched to AnyUp 2D. The test keeps a cheap GPU stand-in (brightness / contrast / noise) for the `guide` variant. |

**Kept from round 1 (defaults, 2026-12-12):**
- Plan P2_optimization / T14.
- Folder `training/diagnostics/` + module + tests.
- Branch `optimization`.
- Kaggle and Colab both.
- Real VideoMAE-B (SDPA attention).
- bf16 autocast.
- T ∈ {2, 4, 8, 16}; batch sweep {2, 4, 8, 16} at guide 224.
- Methods normal, ckpt, teacher_gpu1, ckpt_teacher_gpu1, cpu_offload, gpu1_offload.
- DDP via `torchrun`.
- 2 warm-up + 5 timed steps.
- OOM caught, larger settings pruned.
- CPU-offload RAM budget 20 GiB (Kaggle) / 6 GiB (Colab), 4 GiB reserve.
- CSV + JSON results, resumable.

These were my recommended defaults. Monzir's reply was "do this and then generate the notebook right away", which also skipped approving this task file before implementation.

**Round 1 (superseded):** A geometry target grid N with the teacher at 16·N px, input N/2, guide k·N. B/C sweep 2× only. D Monzir owns the work.

## Design

**One step (`StepRunner._step`).** Shapes: B batch, S = tp·r, g = tp/16, Go = g·r.
1. `teacher` phase (no grad):
   - `full_in` = view (B, 16, 3, S, S) resized to tp → feats (B, C, t_tok, g, g).
   - K crops `cut_crops(view, offsets[k], tp)` → targets (B, C, t_tok, g, g).
   - Guide = first T frames of the view resized to G → (B, 3, T, G, G).
2. `encode` (once) and `decode_main` → pred (B, C, t_tok, Go, Go).
3. `sc_prep` + `sc_pass`:
   - `feat`: teacher on the noisy view → `decode(encoded, other_feats)`.
   - `guide`: `photometric_augment(guide)` (brightness / contrast / noise, a stand-in for 2D's list, same cost class) → `decode(encode_image(aug_guide), feats)`.
4. `loss`:
   - rec: mean over K of `cosine_mse_3d(slice_pred(pred, off_k), target_k)`;
   - + 0.1 input consistency (pred pooled to g vs feats);
   - + 0.1 sc vs `pred.detach()`;
   - + 0.2 temporal (mean over K, on the slices).
5. `backward` (GradScaler), `optim` (unscale, clip 1.0, AdamW lr 2e-4, wd 1e-4).

Teacher passes per step: 1 + K (+ 1 for `feat`). Offsets are on whole output cells (16 view px), so the slice is exact.

**Self-consistency size (round 3):**
- `sc_out` = 224 (AnyUp 2D): target = `AnyUp(guide, feats, 224²)` under no_grad. Prediction = `AnyUp(guide, other feats)` (`feat`) or `AnyUp(changed guide, feats)` (`guide`), at 224² with grad.
- `sc_out` = the training grid: the cheap path above (`pred.detach()`, shared encoding).

**Ladder sweep (round 3, replaces the round-2 grid sweep):** per method × sc variant × T (ascending), start at `EXACT_2D` and walk `ladder()`, stopping at the first configuration that fits. The rungs, best first:
- (batch, K) ∈ (4, 4), (2, 4), (1, 4), (1, 2), (1, 1), at sc 224;
- the same at sc 112, then at sc 56, then at sc 28 (the training grid);
- then the same at guide 112.

25 rungs. A T where nothing fits prunes the larger T. `upgrade_sweep` then tries r = 3, r = 4, guide 448 and teacher 448 on top of each result (normal and ckpt). The time per K is estimated from the measured teacher time per pass, so there is no separate K sweep any more.

**Methods, sweep and measurement:**
- `ckpt` checkpoints every encoder / decode layer and the cross-attention.
- The offload methods use `saved_tensors_hooks` (tensors ≥ 1 MiB) to pinned RAM or GPU 1.
- The teacher methods put the teacher and the view on GPU 1.
- Main sweep per method × (tp, sc, r) × T: guide 224 → 448 at batch 1, then batch 2 … 16 at guide 224, K = 4. Pruning after the first failure; resume from the CSV.
- The K sweep times K = 1, 2 at the largest T that fit (normal, else ckpt).
- DDP runs the best normal / ckpt config per (tp, sc, r).

## Steps

1. Profiler module + tests. 
2. DDP script, tested on CPU (gloo, 2 processes). 
3. Notebook; dry run of the sweep and summary cells on a fake memory model. 
4. Monzir runs it on Kaggle (T4 × 2) and sends `sweep_results.csv`, `ddp_results.csv`, `summary.json`.
5. Analysis: limits and times per method; a proposal of r / guide / T / batch / K / sc / method, to agree with Monzir.
6. Close-out: T06_training "review what Monzir did" (written in Step 3b, see the log); Task Index rows.

## Tests / Regression Checks

- **Crop alignment (key test):** a stand-in teacher (16 px average pooling) on each crop equals the window of the view's pooled grid at the crop's offset, exactly, for r = 1…4. Out-of-range offsets raise `ValueError` naming the function.
- `ckpt` gives the same forward output (`torch.equal`) and gradients (rtol 1e-5) as `normal`, for both sc variants, CPU fp32.
- `ckpt` saves < 50 % of the bytes autograd keeps.
- OOM caught with the GPU named; GPU-1 methods skipped without GPU 1; RAM budget raises before allocating.
- Sweep pruning, resume, K sweep and summary (fake runner).
- Smoke step in the notebook (Cell 3): teacher 224, r = 2, guide 224, T = 8, batch 1, K = 4, `feat`. No earlier reference exists for this pipeline.

## Done When

- The Kaggle run's CSVs are analysed, the settings for the next training run are agreed with Monzir, and recorded here and in DECISIONS.
- T06_training updated (done in Step 3b), Task Index rows in sync.

## Implementation Log

- **2026-12-12, Step 1 (round-1 geometry):**
  - Added `anyup/data/training/step_profiler.py` and `tests/test_step_profiler.py`.
  - Local CPU env: torch 2.15.0+cpu, transformers 5.27.1 (scratch venv).
  - pytest: 8 passed (30 with `test_shared_image_encoding`, `test_temporal_dynamics_loss`).
  - Checkpointing saved bytes 513.4 → 128.6 MiB (25 %) at guide 64², T=4, fp32 CPU.
- **2026-12-12, Step 2:**
  - Added `training/diagnostics/ddp_step.py`; CPU gloo, 2 processes: OK.
  - DDP needs `find_unused_parameters=True`: the attention `out_proj` is never used.
- **2026-12-12, Step 3:** added the notebook (8 cells). Dry run on a fake memory model: all tables print.
- **2026-12-12, pipeline change (round 2):** Monzir: "I was getting the training pipeline a little wrong". Read T06_training and AnyUp 2D's code (`train.py:178–236`, `post_collate.py` `BatchMultiCrop`, `utils/training.py`, `config/`). The 2D scheme is confirmed as T06 describes it. Two further 2D details:
  - Self-consistency perturbs the guide photometrically and compares at 224².
  - Training uses 5 backbones.

  Changes:
  - Old → new geometry: teacher at 16·N px with a blurred input N/2 → crop-as-target (Q1–Q6 round 2).
  - `step_profiler.py` rewritten for the new step: `StepConfig` fields `teacher_px`, `sc`, `r`, `guide`, `T`, `batch`, `K`. Added crop helpers, the `sc` variants, `k_sweep`, a new `summarize`. Teacher, offload, checkpointing and meter are unchanged.
  - `LR` / `WEIGHT_DECAY` set to cell 3's values (2e-4 / 1e-4; no effect on memory or time).
  - Tests rewritten: 11 passed, 33 with the neighbouring suites.
  - DDP script: new arguments; CPU gloo run OK (`ckpt`, `sc=guide`, 2.42 s/step per rank).
  - Notebook regenerated (8 cells, all parse). Dry run on a fake memory model: 1,168 rows (113 OK, 104 OOM, 939 PRUNED, 12 SKIP_NO_GPU1); all tables and the DDP candidate selection print.
  - The round-1 notebook was never run (Monzir was told not to).
- **2026-12-12, Step 3b:** T06_training updated with Monzir's answers (old → new) and marked "review what Monzir did"; Muaaz's Task Index row updated. D-045.
- **2026-12-12, round 3: AnyUp 2D first.** Monzir saw too many differences from AnyUp 2D in the round-2 test. Cause:
  - I had mixed T06's provisional options and our own goals (r = 3 / 4, guide 448, teacher 448) into the main sweep.
  - Part of the apparent gap was only patch size (DINOv2 14 vs VideoMAE 16).

  The real differences left:
  - self-consistency compared at the training grid instead of 224²;
  - batch starting at 1 instead of 4.

  Changes:
  - `StepConfig` gets `sc_out`.
  - `StudentStep` runs the 2D self-consistency path when `sc_out` is not the training grid.
  - `sweep` / `k_sweep` replaced by `ladder_sweep` / `upgrade_sweep`, with `EXACT_2D`, `LADDER_BK`, `ladder()`, `describe_rung()`, `chosen_configs()`; new `summarize`.
  - CSV gets `stage` / `rung` / `sc_out`.
  - DDP script gets `--sc-out`.
  - Notebook regenerated (`RUN_NAME` `T14_anyup2d_res_run1`).

  Tests:
  - pytest 16 passed (38 with the neighbouring suites).
  - Checkpointing equality also holds on the 2D self-consistency path (both variants).
  - DDP on CPU OK with `--sc-out 8`.
  - Notebook dry run on a fake memory model: 270 configs run; the ladder downgrades in the agreed order, prunes and resumes; the upgrades and tables print.
- **2026-12-12, results via the Kaggle API (Monzir: "Kaggle API, pull locally").**
  - New: `training/diagnostics/KAGGLE.md` (setup, run, pull, resume) and `kernel-metadata.json` (username placeholder `KAGGLE_USERNAME`).
  - The notebook intro's run line now says Save Version + `kaggle kernels output`.
  - Not verified: whether `kaggle kernels push` selects T4 ×2 (check in the UI).
- **2026-12-12, push from this machine (Monzir).**
  - New: `training/diagnostics/kaggle_run.sh`. It pushes the notebook with `--accelerator NvidiaTeslaT4` (T4 ×2, per `kaggle kernels push --help`, CLI 2.2.5), polls every 5 min, and downloads the output into `results/T14/kaggle_<time>/`.
  - `kernel-metadata.json` is no longer a repo file: the script writes it with the user's Kaggle username.
  - `KAGGLE.md` rewritten for this flow.
  - Checked: script syntax only. Not run yet: no Kaggle token on this machine.
- **2026-12-12, run 1 launched from this machine.**
  - `kaggle_run.sh` pushed version 1 of `monzirhafez/t14-step-memory-diag` (private, T4 ×2).
  - Outputs will download to `results/T14/kaggle_<time>/`.
  - Monzir: the results are committed to the repo (`results/T14/` stays tracked, not gitignored).
- **2026-12-12, Kaggle run 1 failed (invalid results).**
  - The smoke step ran OK: normal, sc `feat`, sc 224², batch 1, T=2, K=4 → **6.77 GiB peak, 2.47 s/step** (teacher 0.90 s, backward 0.98 s).
  - The first ladder rung (batch 4) went OOM correctly.
  - Every later rung then went OOM too, down to batch 1 and K=1: the failed step's autograd graph was never freed.
  - The kernel finally crashed with an OOM while moving the teacher (14.38 GiB still allocated on GPU 0). Status ERROR.
  - Files: `results/T14/kaggle_20261212_1419/`. The rows in `sweep_results.csv` after the first one are **not valid**.
  - Cause, reproduced on CPU with a faked OOM after the forward: 20.3 M tensor values stayed alive, and the extra objects were the graph's activations plus copies of the weights.
    - The identity `saved_tensors_hooks(lambda t: t, …)` used for the non-offload methods keeps each saved tensor as a Python object inside its own graph.
    - That cycle passes through C++, so Python's gc cannot see it; only `backward()` breaks it.
  - Fix:
    - no hooks for the non-offload methods (`contextlib.nullcontext()`);
    - `Offloader.pack` returns `t.detach()` for the tensors it keeps.
  - After the fix the faked OOM leaks 0 values.
  - New tests: `test_oom_mid_step_frees_the_graph` (normal and cpu_offload) and `test_offloader_hooks_same_grads` (bit-identical grads).
  - `test_offloader_budget_and_passthrough` now checks for a detached alias instead of the same object.
  - pytest 41 passed; DDP CPU check OK.
  - Next: Monzir commits and pushes, then run 2.
- **2026-12-12, runs 2–3 never started; switched to manual runs.**
  - Run 2 (version 2): Monzir cancelled it ("I think it lagged"). Status CANCEL_ACKNOWLEDGED, no output.
  - Run 3 (version 3), pushed 17:20: still `QUEUED` at 17:29, while Monzir got a GPU in the Kaggle editor right away. So the queue for scheduled runs was slow, not the GPU pool. The CLI has no cancel command; I stopped the local polling script.
  - Monzir now runs the notebook by hand in the Kaggle editor. If it is saved as a version ("Save & Run All"), `kaggle kernels output monzirhafez/t14-step-memory-diag` pulls it into `results/T14/`. If it is run interactively, Monzir downloads the zip from cell 7.
- **2026-12-12, run 4 (manual, Kaggle editor, T4 ×2, commit `1d9a59a`): results in `results/T14/kaggle_manual_20261212/`** (from Monzir's zip: `sweep_results.csv` 501 rows, `table_chosen.csv`, `table_upgrades.csv`, `ddp_results.csv`, `summary.json`). Monzir also saved the executed notebook over `training/diagnostics/T14_step_memory_diag.ipynb`.
  - **Leak fix works:** after an OOM, smaller rungs fit (normal 19 OK / 111 OOM, ckpt 24 / 54).
  - **Exact AnyUp 2D (batch 4)** fits only with ckpt, T=2: 10.50 s/step, 7.6 GiB. Without ckpt, batch 4 never fits.
  - **normal (fastest), sc=feat, first fitting rung per T:** T=2 b2 K4 sc224: 4.64 s, 12.9 GiB · T=4 b1 K2 sc224: 3.57 s, 13.5 GiB · T=8 b1 K4 sc28: 3.55 s, 11.2 GiB · T=16 b1 K4 sc28 guide112: 2.99 s, 8.2 GiB.
  - **ckpt, sc=feat:** T=2 b4 sc224: 10.50 s · T=4 b2 sc224: 8.33 s · T=8 b2 sc112: 12.88 s · T=16 b1 sc56: 11.85 s. That is 2.3–4× slower per step than normal; it keeps a larger sc size and batch.
  - **teacher_gpu1:** ≈ same speed as normal, ≤ 0.5 GiB saved; changes one rung (feat T=4: K 2→4). **gpu1_offload:** 1.5–2× slower than normal and lower clips/s than ckpt.
  - **cpu_offload: no data.** Every rung (even b1 K1 sc28 guide112) returned RAM_BUDGET within 0.4–4 s; the first rung (b4) took 18.5 s. gpu1_offload rows show the process at 25.8 GiB host RSS (of 31.3). Likely cause (not yet verified): the first rung filled PyTorch's pinned host-memory cache, which is never given back, so `available` stayed under the 4 GiB reserve for all later rungs.
  - **Upgrades:** r3 and r4 cost ≤ 1.7 GiB and no time, except at the edge for normal (guide T=4 r3/r4, guide T=16 r3/r4, feat T=4 r4 OOM). guide448 and teacher448 OOM for every config, ckpt included. Note: ckpt feat T=16 r4 is faster (6.76 s) because out grid 56 = sc 56, so it uses the cheap shared sc path, which is not a like-for-like comparison.
  - **Time split (normal T=2 b2):** teacher 1.82 s of 4.64 (39 %), backward 1.64 s, sc pass 0.55 s.
  - **DDP (2 GPUs):** step time +3–4 % vs one GPU (T=16 feat: 3.07 vs 2.99 s), so total throughput ≈ 2×.
- **2026-12-12, close-out (Monzir: "lets go with the frames = 4 with checkpoints").**
  - **Result:** the next training run uses AnyUp 2D's resolutions (view 448, crops 224 → 14², output 28², guide 224, sc 224², teacher 224, r 2), **T = 4, gradient checkpointing, batch 2 per GPU, K = 4**: 8.33 s/step, 8.5 GiB on a T4 (sc = feat; sc = guide 7.93 s). Purpose: check the loss and monitor progress on Kaggle T4s; if nothing looks wrong, move to a paid GPU for the real run. D-047.
  - Table of all options kept in `results/T14/kaggle_manual_20261212/README.md`, to change course later.
  - Not measured, closed without: DDP for ckpt T = 4, and CPU offload (no data, profiler pinned-memory bug likely). S25.
  - Still open (for the training task, not T14): self-consistency variant feat vs guide; what happens to the executed notebook saved over `training/diagnostics/T14_step_memory_diag.ipynb`.
