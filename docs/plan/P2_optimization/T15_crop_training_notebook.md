# T15 — Crop-as-Target Training Notebook (Kaggle 2 × T4, DDP)

| Field | Value |
|---|---|
| Task ID | T15 |
| Plan | P2 Optimization (`plan.md`) |
| Branch | `training_notebook` |
| Status | done (2026-12-17, D-067) |
| Depends on | T14 (D-047: settings), T07_training (Inter4K chunk loader), T05_training (monitor), T01_training (temporal dynamics loss) |
| Blocks | the paid-GPU training run; the hyperparameter tuning follow-up (P2 plan) |

## Goal

Train AnyUp3D with the crop-as-target scheme (AnyUp 2D's, D-045) at the settings agreed in T14 (D-047), on Kaggle's 2 × T4 with DDP. First a ~3000-step check run: judge the loss terms and watch progress. If nothing looks wrong, the real run moves to a paid GPU with the same script.

## Scope

- In scope:
  - `anyup/data/training/crop_step.py` (new): the crop-as-target training step, moved out of the profiler. Covers crop sampling, `StudentStep`, checkpointing, the guide augmentation and the loss.
  - `training/train_crop.py` (new): the training loop as a script, launched with `torchrun` (DDP, one process per GPU). It also runs on 1 GPU or CPU.
  - `training/Train_3D_crop.ipynb` (new): Kaggle notebook. It handles setup, config, data check, a smoke test, the `torchrun` launch, and showing the monitor's results.
  - `training/upload_inter4k_kaggle.ipynb` (moved to `training/data_prep/` on 2026-12-26, T23) (new, Colab, run once): uploads Inter4K from Drive as a private Kaggle Dataset.
  - `anyup/data/training/clip_dataset.py`: optional student-window choice and guide augmentation in the loader workers. The default behaviour stays unchanged, so `Train_3D_full.ipynb` is not affected.
  - `anyup/data/training/step_profiler.py`: imports the moved pieces from `crop_step.py`, so the step code is not duplicated.
  - Tests for all of the above.
  - Moving the T14 executed notebook into results (Q12).
- Out of scope:
  - Hyperparameter tuning: a P2 plan follow-up, listed there.
  - Multi-backbone training.
  - Precision changes and the attention rewrite: deferred (P2 plan).
  - DAVIS probes during training.
  - The paid-GPU run itself.
  - `Train_3D_full.ipynb`: untouched, kept as the old 2×-blur baseline.

## Q&A (decisions agreed before implementation)

| # | Question | Answer |
|---|---|---|
| Q1 | New notebook, or edit `Train_3D_full.ipynb`? | **New notebook + module.** The step moves into an importable module with tests. `Train_3D_crop.ipynb` reuses the Inter4K loader, monitor and checkpoint format. `Train_3D_full.ipynb` stays untouched. |
| Q2 | One GPU or DDP for the check run? | **DDP script from the start.** The loop lives in `training/train_crop.py`, and the notebook launches it with `torchrun` on both T4s. The paid-GPU run uses the same script. DDP with checkpointing is unmeasured (S25); the first steps of the run measure it. |
| Q3 | Platform, checkpoints, logs | **Kaggle; outputs in the run.** Checkpoints and logs go to `/kaggle/working/<run name>/` (D-037 layout: `checkpoints/`, `logs/`). To resume, attach the previous version's output as input and set `resume`. A path switch keeps it runnable on Colab with Drive. |
| Q4 | Self-consistency variant | **Configurable, default `guide`.** `guide` = AnyUp 2D's method on our model: change the RGB guide frames, keep the features, and the output must stay the same. AnyUp 2D's weights are not involved. `feat` = the thesis method: noise on the video before VideoMAE, features change, guide stays. Both paths exist and are tested in the T14 profiler. |
| Q5 | Guide augmentation for `sc=guide` | **AnyUp 2D's list, copied exactly** (`anyup/utils/training.py:48–80`, `strength` 1.0, `config/base.yaml`): ColorJitter(0.2, 0.2, 0.3, 0.05) + RandomPhotometricDistort (together p 0.5), Grayscale p 0.1, GaussianBlur(5, σ 0.3–1.5) p 0.35, JPEG quality 95 / 80 / 60 / 40 (p 0.25 / 0.35 / 0.25 / 0.15), Autocontrast p 0.2, Equalize p 0.15, Sharpness(1.5) p 0.2, Posterize(5 bits) p 0.1, Solarize p 0.05, Invert p 0.02, GaussianNoise(σ 0.03) p 0.6. **One random draw per clip,** applied to all T frames, so there is no fake flicker. As in 2D, it is applied to the view (448) before resizing to the guide size (224), in uint8. |
| Q6 | Teacher frames and windows per clip | The teacher always encodes 16 frames per clip (D-001). **Configurable `windows_per_clip`:** (A) 1 = one random 4-frame window per clip, batch 2 = 2 clips. This is the measured setup (8.33 s/step). (B) 2 = two 4-frame windows from one clip, so the teacher encodes half as many clips (≈ 7.3 s/step, estimated). Monzir: both are to be compared and reported as a result (P2 plan follow-up). Default A (O1). |
| Q7 | Loss weights | **The current ones for the check run:** reconstruction 1.0, input consistency 0.1, self-consistency 0.1, temporal 0.2. Monzir: "note all the hyperparameters that need tuning in the next plan, after we know the training is actually working". The list is in the P2 plan's follow-ups. |
| Q8 | Initialisation | **From AnyUp 2D's weights** (`model_ckpt_2d`, converted by `scripts/load_2d_weights.py`), as in the thesis runs. |
| Q9 | Getting Inter4K to Kaggle | **A private Kaggle Dataset uploaded from Colab** (one-time notebook): mount Drive, then run `kaggle datasets create` on `anyup3d/inter4k/1080p_30fps` (1000 clips, 9.7 GB) with Monzir's `kaggle.json`. The training notebook attaches it read-only at `/kaggle/input/<dataset>/`. |
| Q10 | Check-run length | **About 3000 steps (≈ 7 h).** Checkpoint every 250 steps, validation every 500. Fits one 12-h Kaggle session with margin. |
| Q11 | Validation loss | **The same loss on fixed validation crops:** Inter4K val split (seeded 10 %, `inter4k_split`), center view, no flip and no augmentation, K = 4 crops at seeded fixed positions, the first window of each chunk, no grad. It reports the reconstruction loss (and each term). |
| Q12 | The T14 executed notebook (saved over the source in `e88cd69`) | **Move it to results:** copy it to `results/T14/kaggle_manual_20261212/`, and restore the clean notebook from `1d9a59a`. |
| Q13 | What happens to Muaaz's T06_training | **T15 implements T06.** T06_training points here and is closed when T15 is done. |

**Confirmed by Monzir with this file (2026-12-12, "ok, go ahead"):**

| # | Question | Answer |
|---|---|---|
| O1 | Default for `windows_per_clip` (Q6) | A (1 window per clip): the measured setup. |
| O2 | LR schedule length. `max_steps` is also the cosine scheduler's `T_max` (50,000). A 3000-step run with `T_max` 3000 would decay the LR to 1 % within the check run. | Keep `max_steps = 50_000` for the scheduler and stop at `stop_at_step = 3000`, as R1 did (T01_training Q8). The check run then sees the LR the real run sees at its start. |
| O3 | Temporal-loss warm-up. It is currently 5000 steps, starting at the T=4 stage. There is no T-curriculum any more (T=4 from step 0), so with 5000 steps the temporal term would stay below 60 % for the whole check run. | `temporal_lambda_warmup_steps = 1000`, starting at step 0. Full weight from step 1000, so 2000 steps of the check run see the full loss. |
| O4 | Validation size. The val split is 100 videos × 9 chunks = 900 clips, ≈ 10 min per validation (estimate: ≈ 1.3 s per clip, i.e. T14's teacher time of 1.0 s per clip + a no-grad student pass, split over 2 GPUs). | The first chunk of each val video: 100 clips, ≈ 1–2 min per validation. |

## Design

**Settings (D-047).** View 448 (`source_size` 448: short side to 448, random 448² crop), guide 224, teacher 224, r = 2 → input 14², output 28², K = 4 crops of 224 → 14² targets each, self-consistency compared at 224² (separate no-grad target pass, as AnyUp 2D `train.py:221–228`), T = 4 (2 tubelets), batch 2 per GPU, gradient checkpointing, bf16 autocast, AdamW lr 2e-4, wd 1e-4, grad clip 1.0, `window_t` 3.

**Data flow per step (per GPU):**
1. Loader worker (CPU): a 16-frame chunk at view 448, ImageNet-normalized. With `windows_per_clip = 1`:
   - it draws the student window `f0`;
   - for `sc=guide`, it also builds the augmented guide frames: AnyUp 2D's list on the uint8 view of the window frames, then resized to 224 and normalized.
   - Output: `video (B, 16, 3, 448, 448)`, `win_f0 (B,)`, `aug_guide (B, 3, T, 224, 224)`.
2. Teacher (no grad, bf16), always 16 frames:
   - the view at 224 → `feats (B, 768, 8, 14, 14)`, the window's tubelets → `(B, 768, 2, 14, 14)`;
   - K crops of 224 from the 448 view → K × `(B, 768, 2, 14, 14)` targets.
3. Student (`StudentStep`, checkpointed, DDP-wrapped): `guide (B, 3, 4, 224, 224)`, `feats` → `pred (B, 768, 2, 28, 28)`. Self-consistency: target `AnyUp(guide, feats, 224²)` with no grad, prediction `AnyUp(aug_guide, feats, 224²)`.
4. Loss = 1.0 · mean over K of `cos_mse(slice_pred(pred, crop k), target k)` + 0.1 · input consistency + 0.1 · self-consistency + λ_temp(step) · temporal dynamics loss (K-averaged, T01_training).
5. Backward, unscale, clip, AdamW step, scheduler step. Rank 0 logs, validates, saves.

**`crop_step.py`** (moved from `step_profiler.py`, same code): `sample_offsets`, `cut_crops`, `slice_pred`, `_resize_frames`, `StudentStep`, `apply_checkpointing`, `cosine_mse_3d`, `input_consistency_loss`. New:
- `guide_augment_2d(frames_uint8, gen)`: AnyUp 2D's list (Q5), one parameter draw per clip;
- `crop_loss(...)`: returns the total and each term as a dict.

`step_profiler.py` imports these, so T14's tests are the regression check of the move.

**`train_crop.py`:**
- `--config <json>` (written by the notebook) plus `--tiny` (CPU tests).
- DDP with NCCL (gloo on CPU). Each rank has its own loader shard (`DistributedSampler`, seed + epoch) and its own teacher.
- Rank 0 alone runs `TrainMonitor` (history CSV, dashboards, NaN/OOM checks), TensorBoard, validation and checkpoints.
- Checkpoint format: as `Train_3D_full.ipynb` (`"anyup"`, `optimizer`, `scheduler`, `global_step`, `data_epoch`, `cfg`), plus the RNG states for an exact resume.
- If a rank fails, a process-group timeout ends the job, so one rank never waits forever at the all-reduce (as `ddp_step.py`).

**`Train_3D_crop.ipynb` (Kaggle), cells:**
1. Repo clone of `REPO_BRANCH` (fetch + checkout if it already exists) and pip installs.
2. Config. Every compute-cost line carries its comment and the lines that depend on it. It writes `cfg.json` into the run folder.
3. Data check: the dataset is attached, the clip count, the split.
4. Smoke test: `pytest tests/test_crop_step.py`, then `torchrun` with `stop_at_step = 3`, printing s/step and peak GiB per GPU.
5. The run: `torchrun --nproc_per_node=2 training/train_crop.py --config ...`, log streamed to the cell and to a file.
6. Results: the monitor dashboard and the history CSV, plus resume instructions.

**GPU memory (CLAUDE.md warning).**
- The setup is the T14-measured one: 8.5 GiB peak per T4 (ckpt, T=4, batch 2), with 6.0 GiB headroom on a 14.56 GiB T4.
- DDP adds its gradient buckets: 1.54 M params × 4 B × 2 ≈ 12 MB.
- Validation runs without grad on the same sizes, so it needs less than training.
- The guide augmentation runs on the CPU.
- **Risk of a CUDA OOM: low.** The only unmeasured part is DDP combined with checkpointing (S25), which is why the smoke test (cell 4) prints the peak per GPU before the long run.

## Steps

1. Move the step code into `crop_step.py`; `step_profiler.py` imports it. T14 tests must still pass.
2. `guide_augment_2d`, plus the window and augmentation option in the loader, with tests.
3. `crop_loss` and the validation function, with tests.
4. `train_crop.py`: DDP loop, checkpoint and resume, monitor on rank 0. CPU gloo test with 2 processes.
5. `Train_3D_crop.ipynb` and `upload_inter4k_kaggle.ipynb`.
6. The T14 notebook into results (Q12). T06_training and both Task Index rows updated; P2 plan follow-ups (tuning list) added.
7. Monzir: upload Inter4K (Colab), then the Kaggle smoke test (cell 4) and the 3000-step check run. Results are pulled into `results/T15/`.

## Tests / Regression Checks

- **The move (Step 1):** the existing `tests/test_step_profiler.py` passes unchanged (41 tests with the neighbouring suites), and `crop_loss` gives the same total as the profiler's `_step` loss on the same seeded inputs (tolerance 0, same ops).
- **Guide augmentation:** output shape and dtype; reproducible with a seed; the same draw on every frame. For example, with identical input frames all output frames are identical apart from the per-pixel Gaussian noise (checked with noise switched off). With the augmentations switched off it gives the plain resized and normalized guide.
- **Loader:** with the option off, the items are identical to today's `InterChunkDataset` (so `Train_3D_full.ipynb` is unchanged); with it on, `win_f0` stays within 0 … 16 − T and is even (tubelet-aligned).
- **Validation:** two calls on the same weights give the same loss.
- **Val split (review finding 5):** with world > 1, an odd val split is refused at startup.
- **DDP (CPU, gloo, tiny teacher, 2 processes):** weights are identical on both ranks after 3 steps.
- **Resume:** 4 steps straight equals 2 steps + save + resume + 2 steps (same loss at step 4, max |Δ weights| = 0 on CPU).
- **Kaggle smoke (cell 4):** s/step and peak GiB per GPU, compared with T14's 8.33 s and 8.5 GiB.

## Done When

- Steps 1–6 are done, all tests pass, and the CPU DDP run is OK.
- Kaggle smoke test: both GPUs run, the peak is ≤ 13 GiB per GPU, and no NaN.
- The ~3000-step check run is done, its results are in `results/T15/`, and the loss curves have been judged with Monzir (each term goes down, validation follows, no NaN or OOM). _(2026-12-17, D-065: judged; the loss function is too random, training is repeated after it is fixed.)_
- `pytest tests/test_crop_step.py tests/test_crop_train.py tests/test_clip_dataset.py` passes on Kaggle on the commit with the D-067 test fix (added 2026-12-17). _(Done: 35 passed on `ab027b7`.)_
- T06_training is closed, both Task Index rows are in sync, and the DECISIONS entry is written. _(2026-12-17: Muaaz's review done, T06_training closed, D-059.)_

## Implementation Log

- **2026-12-12, Q&A round** (branch `training_notebook`, made by Monzir). Q1–Q13 answered (above); O1–O4 proposed, waiting for Monzir's OK with this file.
  - Clarification for Q4: Monzir asked whether AnyUp 2D was used as the guide. No: "guide" is our model's RGB input; `sc=guide` only copies AnyUp 2D's *method*.
  - Q6 explained with an example (A: 2 clips × 1 window; B: 1 clip × 2 windows).
- **2026-12-12, Step 1 (moved the step into `crop_step.py`).**
  - New `anyup/data/training/crop_step.py`. Moved from the profiler unchanged: `MODEL_KWARGS`, `LAMBDAS`, `AUG_NOISE`, `SC_VARIANTS`, the two losses, `sample_offsets`, `cut_crops`, `slice_pred`, `resize_frames` (alias `_resize_frames`), `Teacher`, `_Ckpt`, `apply_checkpointing`, `StudentStep`.
  - New in it:
    - `crop_losses(...)`: the step's losses as a dict, with per-item windows (`f0`, `clip_idx`) and an optional `student_ctx`;
    - `plain_state_dict` (checkpoint keys without the DDP, `StudentStep` and `_Ckpt` wrappers);
    - `build_guide_augment` / `augment_guide_frames` (Q5).
  - `step_profiler.py` imports and re-exports these names. Its `_step` now calls `crop_losses` (windows at frame 0, as before). Unused imports removed.
  - `tests/test_step_profiler.py`: the OOM-leak test now patches `crop_step.cosine_mse_3d`, the place the loss now lives. No other test change.
  - **Regression:** 32 profiler configs (normal / ckpt × feat / guide × sc_out 4 / 8 × T 2 / 4 × K 1 / 2; tiny teacher, CPU), last-step loss old vs new: **max |diff| 0.0, 32 / 32 equal**. pytest: 41 passed (profiler + shared encoding + temporal loss).
- **2026-12-12, Step 2 (guide augmentation and loader options).**
  - `crop_step.build_guide_augment(strength=1.0, noise=True)`: AnyUp 2D's list, copied from `anyup/utils/training.py:48–80`. `noise=False` exists only for the same-draw test.
  - `augment_guide_frames(frames01, aug, guide_px)`: uint8 → augment at view size → resize (antialias) → ImageNet-normalize.
  - `InterChunkDataset` gained `student_T`, `windows`, `tubelet`, `guide_aug`, `guide_px`, `max_chunks_per_video`; all are off by default, so the items are unchanged for `Train_3D_full.ipynb`. Train mode draws distinct tubelet-aligned window starts; val uses fixed starts 0, 2, …. New item keys: `win_f0 (W,)`, `aug_guide (W, T, 3, G, G)`; `collate_chunks` stacks them.
  - `build_chunk_loader(..., ddp=(rank, world))` gives each rank its own share (`DistributedSampler`, seed + epoch).
  - Tests:
    - `tests/test_crop_step.py`, 8 passed: window picking; two windows of one clip = the same windows from two copies (allclose; the sc term differs by ~2e-10 from teacher batch-size rounding); window changes the loss; bad windows refused; 1 tubelet gives temporal 0; `plain_state_dict` loads strictly into a plain AnyUp; augmentation gives the same draw on every frame (20 seeds, ≥ 10 of them change the guide); seeded; identity path = plain normalize.
    - `tests/test_clip_dataset.py`: 16 passed (11 old + 5 new: default items unchanged, windows aligned and distinct, augmented-guide frames = the window's frames, first chunk only, DDP shares disjoint).
  - The test venv needed PyAV (`pip install av`).
- **2026-12-12, Steps 3–4 (training loop and DDP script).**
  - New `anyup/data/training/crop_train.py`:
    - `CropTrainConfig`: every setting, with cost comments; `from_json` refuses unknown keys; `lambdas(step)` (O3 warm-up).
    - `run(cfg, rank, world, ...)`: DDP, rank-0 monitor, TensorBoard and checkpoints.
    - `validate` (Q11, O4); `save_checkpoint` (written to `.part`, then renamed).
    - Exact resume: items are seeded by (seed, epoch, index); a skip sampler continues inside the epoch; each rank's RNG and epoch position are stored.
    - Debug check: at every checkpoint, each rank's weight checksum is compared, so a DDP desync raises an error.
  - New `training/train_crop.py`: the `torchrun` launcher, with `--tiny` for CPU tests, a process-group timeout, and an OOM report per rank.
  - `InterChunkDataset`: new `item_seed` option (off by default).
  - **Found by the DDP test:** `nn.MultiheadAttention.out_proj` (weight, bias) never gets a gradient, because AnyUp uses only the attention weights (`_, attn = self.attention(...)`, `anyup/modules/cross_attention3d.py:47`; same in AnyUp 2D). DDP refuses unused parameters by default.
    - Fix: `crop_step.freeze_unused` freezes exactly those 2 tensors. This changes nothing in training, since AdamW already skips parameters without a gradient.
    - A test locks it in: after a full step's backward, exactly those 2 have no gradient (sc guide / feat, sc_out 8 / 4).
    - T14's `ddp_step.py` had used `find_unused_parameters=True` for the same reason.
  - The 2D init loads with `torch.load(weights_only=True)` (checked on `weights/anyup_2d.pth`); so does resume.
  - Tests:
    - `tests/test_crop_train.py`, 7 passed: λ warm-up; unknown config keys refused; train + save + validate for (guide, 1 window, ckpt) and (feat, 2 windows, no ckpt); validation deterministic; **resume exact** (4 steps = 2 + resume + 2: max |Δ weight| 0, same losses); **DDP 2 processes, gloo, CPU** (trains, checksums agree, both ranks report peaks).
    - All affected suites: **93 passed** (crop_step 11, crop_train 7, clip_dataset 16, step_profiler, shared encoding, temporal loss, monitor).
    - The test venv also needed matplotlib and tensorboard. Without matplotlib, 3 monitor tests fail on the old code too.
- **2026-12-12, Steps 5–6 (notebooks and housekeeping).**
  - New `training/Train_3D_crop.ipynb` (8 cells): intro (how to run and resume); 1 platform + clone of `training_notebook` (fetch + checkout of an existing clone) into `/tmp/anyup`, not saved as output; 2 config (`CropTrainConfig` with cost comments, `cfg_in.json`, `env.json`; the Kaggle data folder is found under `/kaggle/input`); 3 data check (split sizes, one chunk's shapes and decode time vs the step time); 4 pytest (crop_step, crop_train, clip_dataset); 5 smoke test on both GPUs (3 steps + 1 checkpoint + 1 validation; s/step and peak GiB per rank); 6 the run (`torchrun`, log tee'd to `train.log`; raises if `[train] done` is missing); 7 results (history tail, dashboard, checkpoints).
  - New `training/upload_inter4k_kaggle.ipynb` (Colab, 6 cells): Drive mount; Kaggle credentials from Colab secrets (never printed); source check (1000 clips, duplicate names); copy to local disk + `dataset-metadata.json`; `kaggle datasets create --dir-mode skip` (private by default); status.
  - Both notebooks are generated by scratch scripts; every code cell parses. The notebook's config round-trips through `CropTrainConfig.from_json` (also the smoke config).
  - Q12: the executed T14 notebook was copied to `results/T14/kaggle_manual_20261212/T14_step_memory_diag_executed.ipynb` (17 outputs). The clean notebook was restored from `1d9a59a` (8 cells, 0 outputs). The T14 zip was moved (`git mv`) into the same results folder, not deleted.
  - Q13: T06_training's status and banner, and Muaaz's Task Index row, now point to T15.
  - Not run here: the notebooks themselves (they need Kaggle / Colab). Step 7 is Monzir's.
- **2026-12-13, logging fixes before the first Kaggle run** (found when re-checking the smoke test's claims):
  - The monitor's history and dashboard only know the self-consistency term as `aug`, so our `sc` term was missing from both. It is now passed as `aug`; a test checks that every loss term reaches `monitor_history.csv`.
  - Peak memory was "reserved", read on rank 0 after the monitor had reset the counter. Now: peak **allocated** (T14's metric), read before the reset, per rank.
  - The log line now gives s/step and the loader wait per rank (the loader wait was not measured at all).
  - pytest: 93 passed (test venv rebuilt; `/tmp` had been cleared). The real `weights/anyup_2d.pth` loads into AnyUp3D (73 tensors). Full-size loader item on this machine (synthetic 1080p video, 1 thread): video (16, 3, 448, 448), augmented guide (1, 4, 3, 224, 224), 0.8–1.0 s per chunk.
  - **Open (Monzir):** which 2D weights to start from. `weights/anyup_2d.pth` is byte-identical to `anyup_multi_backbone.pth`; `anyup_paper.pth` (the AnyUp 2D of Exp 0–3) is a different file. The config uses `anyup_2d.pth`, the file name the old notebook used.
- **2026-12-13, Inter4K upload (Colab) failed at the end.** All clips were sent, then `CreateDataset` returned 499 and no dataset was created (checked with `kaggle datasets list --mine`). Likely cause: registering 1000 files in one request times out. Old → new in `training/upload_inter4k_kaggle.ipynb` cell 4: 1000 files → one uncompressed zip (Kaggle unpacks it), with live progress. Tested here with 3 small files and a fake `kaggle` command; not yet run on Colab.
- **2026-12-13, Inter4K is on Kaggle:** private dataset `monzirhafez/inter4k-1080p-30fps`, uploaded by Monzir with the one-zip cell 4; status `ready`, unpacked by Kaggle into separate `.mp4` files.
- **2026-12-13, Inter4K count check:** 1000 clips, 9.68 GB, names 1–1000 all present, one folder.
- **2026-12-13, loader freeze in the tests: cause found and fixed (Monzir approved).**
  - Symptom: `test_loader_with_workers_is_deterministic` hung forever when workers start by `fork` (the default before Python 3.14, so on Kaggle). Found while looking into Monzir's "cell 4 is stuck", which was the upload notebook's cell 4, a different problem.
  - Cause, isolated on the real training loader at view 448: it freezes only if the same process has already decoded a video itself (PyAV) before forking; the worker then hangs in `frame.to_ndarray`. No freeze after model init, a CPU resize, a backward pass or encoding a video.
  - **Training was not affected:** its main process never decodes. (I first told Monzir that training would freeze; that was an assumption and wrong.) The notebook's test cell was affected and would have hung on Kaggle without output.
  - Fix: `clip_dataset.worker_context` → workers start by `forkserver` in `build_chunk_loader` (so also in `Train_3D_full.ipynb`) and `crop_train._loader`. Same data; ≈ 1 s more per loader start (2.1 → 3.3 s for a tiny epoch).
  - Notebook cell 4: CPU only (GPUs hidden), prints each test live, reports where a test is stuck after 2 min, stops after 10 min.
  - Tests: new regression test (decode, then a fork-default loader, in its own process with a timeout); the 2-process DDP test now uses 2 real loader workers. The three suites of cell 4: 35 passed, also with `fork` forced on 4 cores, the condition that hung.
- **2026-12-13, Kaggle smoke test passed (Monzir, cell 5, 2 × T4, 4.7 min).** First GPU run of the real pipeline: DDP + checkpointing, real Inter4K, 800 train / 100 val videos.
  - **7.1 s/step** on both GPUs (T14, 1 GPU: 8.33 s with sc = feat, 7.93 s with sc = guide); first step 8.9 / 11.3 s.
  - Peak allocated **7.88 GiB** per GPU (T14: 8.5); peak reserved 10.63 of 14.56 GiB. Risk of OOM in the long run: low, every step has the same sizes.
  - Data wait 9.1 / 6.7 s for the first batch, then 0.0 s. Only 3 steps, which prefetched batches can cover, so the sustained data wait is still to be read from the long run.
  - Validation: 100 clips in 1.8 min. At step 3 (≈ the 2D init, so the baseline for the run): rec 0.1172, inp 0.0041, temporal 0.0378 (full weight), sc 0 by design.
  - Training sc is ≈ 0.0001 after its weight 0.1, ≈ 0.1 % of rec: to look at when judging the loss.
  - Estimate for 3000 steps: 5.9 h of training + 6 validations (≈ 11 min) ≈ **6.1–6.3 h**.
- **2026-12-13, after-training report added (Monzir asked for graphs and tests that tell whether to keep the setup).**
  - New `anyup/data/training/crop_report.py`, launcher `training/crop_report.py`, notebook **cell 8** (cell 7's dashboard stays), `tests/test_crop_report.py` (5 tests). Writes `<run>/report/`: `1_curves.png`, `2_checkpoints.png`, `3_features.png`, `report.md`, `report.json`.
  - Tests up to 7 checkpoints on fixed clips (100 val, 50 train) against two references: the AnyUp 2D start and bilinear. Metrics: rec, cosine, temporal loss, motion relative to the teacher, robustness to guide changes, wrong-guide test, weight change per module. Up to 13 checks (PASS / LOOK / FAIL) and one overall line. **The limits are rules of thumb I chose, not tuned.**
  - `crop_train.py` now also writes every step to `logs/steps.csv` (before: 1 step in 50, too noisy). No change to the training step. Runs without this file fall back to the monitor history.
  - Checked: report rec = training validation rec (within 0.2 %) on the toy run. Real VideoMAE + real 2D weights at full size on CPU, synthetic clips: an untouched checkpoint scores exactly as the start, a damaged one (10 % noise on the weights) is flagged FAIL. Not yet run on a GPU.
  - GPU memory: one clip at a time without gradients, in its own process after training; OOM risk low (estimate). A failed report does not fail the notebook.
- **2026-12-13, Step 7: the 3000-step check run is done** (`t15_check_01`, Kaggle 2 × T4, commit `25a290c`, notebook `monzirhafez/notebook5611c98a83`). Pulled with the Kaggle CLI into `results/T15/kaggle_20261213/`; explained for Muaaz in `REPORT.md` there (two extra graphs from `figures/make_figures.py`).
  - **Run:** 3000 / 3000 steps, 0 NaN, 7.77 s/step, peak allocated 7.88 GiB / reserved 10.63 GiB per GPU, mean data wait 0.01 s (one 40 s pause near step 1800). Whole notebook 7.0 h. DDP with checkpointing therefore works at these settings (the part (1) that S25 left unmeasured).
  - **100 val clips, bilinear / before training / step 3000:** rec 0.1286 / 0.1183 / **0.1100** (−7.1 %, 99 of 100 clips better); cos 0.8718 / 0.8820 / **0.8903**; temporal loss 0.2257 / 0.1889 / **0.1673**; motion vs teacher 0.80 / 0.06 / **0.37**.
  - 85 % of the rec gain was reached by step 1000. Report verdict "WORKING", 12 PASS, 3 LOOK: sc is 0.1 % of the loss; motion 0.37; robustness to guide changes not improved (0.0005 → 0.0006).
  - **Finding:** "before training" is not AnyUp 2D per frame. With T = 4 there are 2 tubelets and `window_t` 3 lets every query see both; the 2D weights most likely mix them about equally (motion 0.06). This nearly frozen start already beats bilinear on the temporal loss, so that loss must be read together with motion. A per-frame AnyUp 2D baseline on the same clips is missing.
  - Saved: logs, report, cfg, the notebook (no cell outputs) and `anyup3d_step3000.pth` (SHA-256 `b9690bfb…d313bd7`). The checkpoint is gitignored (new rule `results/T15/**/*.pth`), as are the `.log` files. The other 11 checkpoints of the run stay on Kaggle.
  - **Open:** judging the loss curves with Monzir (Done When), Muaaz's review for closing T06_training, the 50,000-step run (≈ 108 h at this speed).
- **2026-12-14, Exp 3 notebook prepared for Kaggle (D-051)**, to test the step-3000 checkpoint. `experiments/exp3_label_propagation.ipynb`: Kaggle / Colab path switch, checkpoint path checked before the DAVIS download, checkpoint step and SHA printed, VideoMAE only. Protocol unchanged.
  - Checked on CPU: all cells run at the real settings (448 input, 112² grid) on `blackswan`, first 16 frames, with the real checkpoint (step 3000, `b9690bfb`); CSV, summary and `masks.zip` written. J&F bilinear 0.845 / AnyUp 2D 0.925 / AnyUp3D 0.909: one short clip, not a result.
  - Not verified: GPU memory and time of the full 30-clip run; the visuals cell (off).
- **2026-12-15, Exp 3 result for the step-3000 checkpoint (from T16, D-056):** on V-JEPA 2.1 480p → 120×216 (28 DAVIS clips, mean of per-clip J&F), AnyUp3D 0.680 vs AnyUp 2D 0.766 and the backbone alone 0.751; AnyUp3D is better than AnyUp 2D on 2/28 clips and loses most at boundaries (F). The evaluation itself now reproduces published scores (label bug fixed, D-055), so the gap is the model. Input for judging the loss curves and the next run.
- **2026-12-17, 2D weights decided (D-058, the open question of 2026-12-13).** Monzir: use the original paper checkpoint only. `CropTrainConfig.model_ckpt_2d` and notebook cell 2 → `weights/anyup_paper.pth`; `weights/anyup_2d.pth`, `anyup_multi_backbone.pth` and `anyup3d_init.pth` deleted (`git rm`). Checked without torch (pickle read): paper and multi-backbone have the same 73 tensor names and shapes, so `load_init` works unchanged. Not run: the init load and the tests (no torch on this machine). `t15_check_01` started from the multi-backbone weights (its `cfg.json`), so the next run's init differs from it.
- **2026-12-17, Muaaz's code review of T15 (at `main` `d03152e`; D-059).** He read `crop_step.py`, `crop_train.py`, `clip_dataset.py`, `train_crop.py` and `Train_3D_crop.ipynb` (code only, not the run results). **Checked and correct:** crop offsets move in 16 px steps (one output cell), so each target lines up with its output slice; windows, clips and augmented guides keep the same order, and the guide augmentation comes after the flip; the augmentation list is identical to AnyUp 2D's `build_augmentation_transform`; the `out_proj` freeze; gradient clipping after `unscale_`, resume, checkpoint key `"anyup"`. Tests: 44 pass on his CPU; 5 fail on Windows only (console encoding, forkserver, torchrun without libuv). Findings, and what was done (Monzir's answers):
  1. **DDP hang when one rank's whole batch fails to decode** (`crop_train.py`, the `batch["video"] is None` → `continue`): that rank skips the step, and the other waits in the gradient all-reduce until the 30-min timeout. **Muaaz fixes it** (one-value "batch OK" all-reduce per step, all ranks skip together; plus a DDP test case). Must be in before the long run.
  2. **Init weights ≠ the AnyUp 2D baseline:** already resolved by D-058 (`anyup_paper.pth` for both), which came after the reviewed commit. His suggested comparison of the two 2D files was not run → **S30**. `t15_check_01` (started from the multi-backbone weights) counts as a development / debug run only, not a valid training run; the next training run starts from the paper weights.
  3. **Stale `REPO_BRANCH = "training_notebook"`** in `Train_3D_crop.ipynb`, `exp3_label_propagation.ipynb`, `exp3_vjepa_upsampling.ipynb` → `main`. **Muaaz fixes it.**
  4. Per-item re-seed with `num_workers=0`: **not applicable**, training never runs without loader workers (Monzir). No change.
  5. **Odd val count on 2 GPUs:** `DistributedSampler` (`drop_last=False`) pads by repeating clips, so the val mean is slightly biased. 100 / 2 is even now. **Fixed here:** `run` raises at startup if `len(split["val"]) % world`; `validate` warns (rank 0) if the loaded val clips are uneven (videos skipped at load).
  6. **`RandomSolarize(threshold=0.9)` on uint8** inverts nearly every pixel (p 0.05). Copied faithfully from AnyUp 2D; **kept as is** (Monzir), so the guide augmentation stays identical to AnyUp 2D's. Noted in the issues list v2 (C11).
  - Files: `anyup/data/training/crop_train.py` (startup check in `run`, warning in `validate`).
  - **Not run:** pytest (no torch on this machine); the file compiles. To run: `pytest tests/test_crop_train.py`.
- **2026-12-17, Kaggle CPU test of `main` `4a962ba`** (Monzir; before the finding-5 change, which is not pushed yet): `test_crop_step.py`, `test_crop_train.py`, `test_clip_dataset.py` **35 passed** in 100 s (Python 3.13, pytest 8.4.2). This is the first pytest run after D-058: the tests pass with `anyup_paper.pth` as the 2D file (init regenerated by `tests/conftest.py`).
  - Also from Muaaz: R1 (T01_training Step 6) is cancelled; he opens T08_training (temporal loss review) and T09_training (λ tuning, after T08). λ tuning stays for later (Monzir); who owns the temporal λ is not decided yet. T06_training is closed (Monzir: "we are all set up").
- **2026-12-17, Muaaz's fixes for review findings 1 and 3 (T10_training, D-061):** finding 1 was a false alarm (no hang: the skipping rank takes its next batch and stays paired, checked by the new `tests/test_crop_train.py::test_ddp_bad_batch_on_one_rank`); what was missing is logging: bad chunks are now printed by the rank that had them and summed over ranks at log points (`bad chunks [r0, r1]`, `data/bad_chunks_all_ranks`). Finding 3: `REPO_BRANCH = "main"` in `Train_3D_crop.ipynb` and both Exp 3 notebooks. Local CPU tests only; Kaggle check skipped (S31). Branch `fix/t15-review-fixes`.
- **2026-12-17, loss curves judged; T15 closed (Monzir, D-065).** Verdict: the loss function is too random; we train again after it is fixed. The fix is the new temporal loss from Muaaz's T08_training. The pipeline itself (DDP on Kaggle 2 × T4, resume, validation, report) stays as built; `t15_check_01` is a development / debug run only (D-059). Status → done.
  - **Left open:** pytest of the finding-5 change (`9a13a37`, `crop_train.py`) has not been run; the 35-passed Kaggle test above was on `4a962ba`, before it. To run: `pytest tests/test_crop_train.py` on `9a13a37` or later. _(Run the same day, see the next entry.)_
- **2026-12-17, Kaggle CPU test of `new-experiments` `12fa1e8` (Monzir): 34 passed, 1 failed; T15 reopened (D-067).** `test_ddp_two_processes_cpu` failed: its shared 10-video fixture splits 8 / 1 / 1, so 1 val video over 2 processes hits the new finding-5 startup check (`ValueError: 1 val videos do not split evenly over 2 GPUs`, `crop_train.py:377`, both ranks exit, no hang). The check was right; the test setup was not. Monzir's answers: own fixture for the DDP test only; test the check itself in the same test; reopen T15.
  - **Fix** (`tests/test_crop_train.py`): new module fixture `videos_even_val` (20 videos → split 16 / 2 / 2); helper `_torchrun_2(cfg, out, port)`; `test_ddp_two_processes_cpu` first runs torchrun on the 10-video set and asserts it fails with "do not split evenly over 2 GPUs" (port 29532), then trains on the 20-video set as before (port 29531, same asserts). Other tests unchanged.
  - **Checked here:** the file compiles. **Not run here** (no torch on this machine). Est. extra test time: 10 more tiny videos + one short torchrun that stops at startup, ≈ +10 s on CPU (not measured). To close T15: run the three test files on Kaggle on the commit with this fix.
- **2026-12-17, Kaggle CPU test of `new-experiments` `ab027b7` (Monzir): 35 passed** in 122 s (Python 3.13, pytest 8.4.2), `test_ddp_two_processes_cpu` included (the odd-split refusal and the 20-video DDP training both pass). `ab027b7` contains the D-067 fix. Run time 100 s (`4a962ba`) → 122 s, so the fix adds ≈ 20 s (estimate was ≈ 10 s). All Done When items met; T15 → done.
