# T06_training — Crop-as-Target Training (A4: Train Task Matches the Inference Task)

| Field | Value |
|---|---|
| Task ID | T06_training |
| Plan | P1_training Training pipeline (`plan.md`) |
| Branch | `feat/t06-crop-as-target` (from `main` `f6b3527`) |
| Status | done (2026-12-17, D-059): implemented by Monzir's T15 (`docs/plan/P2_optimization/T15_crop_training_notebook.md`, D-048), check run done (D-056), reviewed by Muaaz |
| Depends on | A higher-resolution video source (see "Minimum source size"; ties into A5). The md's order: after validation is fixed (B5) and after T01 Step 6, so the effect can be measured. D-036 (2026-12-02): one change per run; the real T06 run is R3, after R1 (T01 Step 6) and R2 (new data, 2× scheme, also the ablation baseline). Implementing and testing T06 needs neither. |
| Blocks | — |

> **2026-12-17: status (D-057).** The Q&A below is Muaaz's provisional design from 2026-12-03; it was **not** built as written. What T15 built and ran (final values):
> - Geometry: view 448 (short side → 448, random 448² crop; 1080p Inter4K), input = the view shrunk to 224 → VideoMAE → 14², output 28² (**r = 2 fixed**), **K = 4** grid-aligned crops of 224 → 14² targets, guide 224, teacher 224, T = 4, batch 2 per GPU × 2 GPUs, gradient checkpointing (D-047).
> - Losses: reconstruction 1.0, input consistency 0.1, self-consistency 0.1 (`sc = "guide"`, AnyUp 2D's method and augmentation list), temporal dynamics 0.2 with a 1000-step warm-up (D-048, T15 O3). Init from the 2D weights.
> - Validation: same losses on fixed crops of the Inter4K val split (first chunk of 100 videos), r = 2. No r = 4 validation set, no synthetic-2× switch (the old notebook is the 2× baseline instead).
> - Check run (3000 steps): val rec 0.1183 → 0.1100 (99/100 clips better). But on Exp 3 (V-JEPA 2.1, 28 clips) the checkpoint is below AnyUp 2D (0.680 vs 0.766, D-056).
> - Which questions still apply: see the last log entry and `docs/issues & improvements/training_pipeline_issues_v2.md` section D.

> **2026-12-12: implemented by T15 (D-048).** T14 fixed the settings (D-047: AnyUp 2D resolutions, T = 4, gradient checkpointing, batch 2 per GPU, K = 4). T15 builds the training: `anyup/data/training/crop_step.py` + `crop_train.py`, `training/train_crop.py` (DDP), `training/Train_3D_crop.ipynb` (Kaggle). Self-consistency `guide` with AnyUp 2D's augmentation list. This task closes when T15 is done.

> **2026-12-12: Monzir took this task over (D-045).** He confirmed the crop-as-target scheme (AnyUp 2D) and changed Q2–Q5 and Q7 below: the values are now chosen from the measured limits of `docs/plan/P2_optimization/T14_training_step_memory_diagnosis.md`. Muaaz: review what Monzir did.

> **Before Q&A / execution, remind Muaaz of the four "Read first" sections below:** the memory notes, what AnyUp 2D does, the tunable hyperparameters (r and the others), and the minimum source video size per ratio. They were discussed on 2026-11-26 and are not yet decisions.

## Goal

Train AnyUp3D on the same kind of job it does at inference: real teacher features of a sharp full frame as input, supervised by the teacher features of a zoomed-in crop (the AnyUp 2D scheme). Source: item A4 of `docs/issues & improvements/training_pipeline_issues.md` (an unverified list; this task is the place to verify it).

## Scope

- In scope:
  - New module `anyup/data/training/crop_target.py` (pure torch): r sampling, crop offsets, full frame + K crops from a loaded clip, slicing the prediction, centre offsets for validation, the square-frame transform. With pytest.
  - New module `anyup/data/training/video_folder.py`: a label-free dataset over a folder of videos (for the ≥ 720p training data and the ≥ 1080p r = 4 validation set). With pytest.
  - `Train_3D_full.ipynb`: config switch `cfg.train_mode` (`"synthetic_2x"` = today, the default; `"crop_target"` = T06), cell 9 loader frame mode, cell 13 crop_target training branch and r = 4 validation, a commented T06 debug block in cell 3.
  - A Colab debug run on UCF-101 (Q15): r = 1 identity check, VRAM at T = 8 / r = 3 and r = 4 validation.
- Out of scope:
  - Choosing/downloading the real datasets (A5; Q1, Q8b), and the real run R3 (Q12: agree with Munther first).
  - Frames per call and guide density (Q11), teacher-feature caching (C2), gradient accumulation (A6).
  - The old `anyup/data/crop_sampler.py` (old `dataloader.py` path): it crops coarse *input* features at a feature-space ratio, not a native-pixel target crop; not reused, not changed.

## Read first (1): what the current training does (checked 2026-11-26, `main` `c4e6fcf`)

- Frames are loaded at 256×256 (`source_size`, cell 3), and a 224×224 tube is cut out (`sample_tube_crop`, cell 12).
- **Target:** teacher (VideoMAE, 16 frames) on the 224 crop gives 14×14 features (`gt_full`, cell 13).
- **Input:** the same crop shrunk to 112 px (`img_size`), upscaled back to 224 inside `extract_teacher_features`, through the teacher, then bilinearly shrunk to 7×7 (`guidance_feats_low`).
- **Guide:** the sharp 224 crop (`crop_high_5d`). Output 14×14 (`out_size`). So training is a fixed **2×** (7 → 14) on a blurred input.
- The evaluation ratios:
  - Exp 3: Swin-T 7×7 → 56×56, i.e. 8× (`anyup/backbones.py:237`, `PROP_SIZE: 56` in `exp3_summary.json`).
  - Exp 2 and the figures: VideoMAE 14×14 → 224×224, i.e. 16×.

## Read first (2): what AnyUp 2D does (`train.py:178–236`, `anyup/utils/dataloader/post_collate.py` `BatchMultiCrop`, `config/base.yaml`)

```
source image resized to 448×448 (crop_size: 448)
 ├─ resize to 224 (img_size) ──► backbone ──► 16×16 lr feats ──► AnyUp (guide = the same 224 image) ──► 32×32
 │                                                                         slice 16×16 at each crop's position
 └─ 4 random 224×224 crops (num_local_crops: 4, native pixels) ──► backbone ──► 16×16 hr feats ───┘ compare
```

- **Both images enter the backbone at the normal input size (224).** The crop isn't upscaled. It covers a smaller part of the scene with its own real pixels, so its features are finer per scene area.
- **The ratio is fixed at r = 2** (448 / 224). The output size is `H // patch_size` = 32, and crop positions are patch-aligned, so the slice is exact (`guidance_crop` in patch units).
- **The guide is the full image at 224 px**, not 448.
- **One AnyUp pass per image serves all 4 crops.** The output is `repeat_interleave`d to the 4 crops and sliced, so extra crops cost only extra backbone passes.
- Regularizers:
  - Self-consistency (`augmentation_regularization: 0.1`) is computed at a 224×224 output on the lr features.
  - Downsampling consistency (`downsampling_regularization: 0.1`) compares the area-downsampled output with the lr features.
- Optional `global_view_random_resize` randomly rescales the guide and lr image. It's not set in `base.yaml`.
- **Flag (weakens part of A4):** AnyUp 2D trains only at r = 2, yet it's used at 8× and 16× (the paper's resolution-agnostic claim). So the "different ratio" half of A4 is weaker than the md says. The stronger half is the **different input**: we feed features of a blurred, downsampled image, whereas AnyUp 2D feeds a real, sharp full frame. The md's r ∈ {2, 4} is a design option, not what AnyUp 2D does.

## Read first (3): hyperparameters to tune / play with

- **r, the zoom factor:** full-frame size ÷ crop size, per side. The full frame's 14×14 map is upsampled to (14r)×(14r), and the crop is a 14×14 window of that grid. Options:
  - fixed r = 2 (AnyUp 2D);
  - a set such as {2, 4} (the md);
  - a continuous range.
  Non-integer r works if 14r is an integer and the crop offset falls on whole output cells; for example r = 3 gives a 42×42 output.
- **How r is sampled:** per step or per batch, uniform or weighted; and whether r grows with the T curriculum.
- **Guide resolution:** the full frame at 224 px (AnyUp 2D; cheap) or at 224·r px (more pixel detail per output cell; much more memory, see below).
- **K, crops per full frame:** AnyUp 2D uses 4. Each extra crop costs one more teacher pass (16 frames, no grad) and one more slice, but no extra AnyUp pass.
- **Crop position:** random and aligned to the output grid (AnyUp 2D) or free. In time, the same box is used in every frame (a tube).
- **Validation r and crop:** the md says a fixed r = 4 with a center crop. r = 4 is the largest training ratio, not Exp 3's 8×.
- **Regularizers:**
  - Input consistency on `pred_full` (the md).
  - Self-consistency: the md says off at first; AnyUp 2D keeps it at 0.1.
  - The temporal loss (T01): on the crop slices against the crop targets.
  - If an RGB gate is kept, it uses the zoomed crop.
- **Ablation:** fixed synthetic 2× (current) vs crop-as-target (the md). The md also suggests retraining from the 2D initialization rather than resuming old checkpoints.

## Read first (4): minimum source video size per ratio

The crop gives a sharp, real target only if it has its own 224 native pixels per side. So the region used as the full frame needs at least 224·r px. Taking the full frame as a square on the short side, the short side must be at least 224·r.

| r | Output grid | Min. source short side | Note |
|---|---|---|---|
| 1 | 14×14 | 224 px | identity check: loss should go to about 0 (md step 7) |
| 2 | 28×28 | 448 px | AnyUp 2D's ratio |
| 3 | 42×42 | 672 px | |
| 4 | 56×56 | 896 px | md's upper ratio |
| 8 | 112×112 | 1792 px | Exp 3's ratio |
| 16 | 224×224 | 3584 px | Exp 2's ratio |

What each source allows, from its short side (max r = short side ÷ 224):
- UCF-101 (240 px): r ≤ 1.07, so the scheme is not possible.
- DAVIS 480p: r ≤ 2.1.
- **720p (YouTube-VOS, as the md says; not checked): r ≤ 3.2, so r = 4 is not possible.** The md's "YouTube-VOS can" holds only for r = 2 and 3. r = 4 needs 1080p or more.
- 1080p: r ≤ 4.8.

## Read first (5): memory notes (paper estimates, 2026-11-26; nothing measured)

- **Setup:** T=8 stage (4 tubelets), batch 1, 4 heads.
- **Keys** go from 7×7 to 14×14 per tubelet (4×) at every r, because the input is now native 14×14 features.
- **Queries** grow with r².
- `nn.MultiheadAttention` builds the full query × key matrix (`average_attn_weights=True`, `anyup/modules/cross_attention3d.py:48, 63`). The window mask doesn't shrink it.

| | Now (2×) | r = 2 | r = 4 | r = 8 |
|---|---|---|---|---|
| Queries (output cells) | 784 | 3,136 | 12,544 | 50,176 |
| Keys | 196 | 784 | 784 | 784 |
| Attention, 4 heads | 0.6 M | 9.8 M | 39 M (≈ 80 MB bf16 / 160 MB fp32 per copy) | 157 M (≈ 315 / 630 MB per copy) |
| Output features (768 ch, fp32) | 2.4 MB | 9.6 MB | 38 MB | 154 MB |

- **Guide kept at 224 px (AnyUp 2D):**
  - The image encoder runs at the guide's resolution (`encode_image` → `self.image_encoder(image)`); the queries are pooled to the output size only afterwards. So that cost doesn't change, and the teacher passes stay at 224.
  - Estimate at r = 4: roughly **+0.5–1.5 GiB** over the measured 10.26 GiB at T=8 on a T4 (D-031). Backward keeps a few attention copies, and there are two decodes per step (main + self-consistency).
  - Headroom ≈ 4.7 GiB, so OOM risk **low to medium**. It's uncertain because the split of the 10.26 GiB was never measured.
- **Guide at 224·r px:** the image encoder's activations grow about r² (16× at r = 4). OOM risk on a T4 is **high**.
- **K crops:**
  - Each crop is one more 16-frame teacher pass (no grad: transient memory, but more time).
  - If the output is `repeat_interleave`d as in 2D, the output features grow ×K. Slicing per crop without repeating avoids that.
- **Not GPU memory:** higher-resolution video means slower decoding and more disk (C1). Each step is also slower.
- **OOM rule:** before any run at r ≥ 2, show the estimate and wait for Muaaz's OK. Measure with the T05 monitor (peak memory per stage) at the largest r and T=8 first, which is also md step 7.

## Q&A (decisions agreed before implementation)

In progress (Q1–Q12 posted 2026-12-02; Q1–Q6 answered 2026-12-03).

**Status of an answer:** `provisional` = Muaaz's answer, open to change before implementation ends. A change edits the answer here in place and adds an old → new line (with the reason) to the Implementation Log. `final` = locked (set when the task file is approved). `open` = not answered.

| # | Question | Answer | Status |
|---|---|---|---|
| 1 | Data for building and testing T06: (a) a small high-res sample now, real dataset chosen separately (A5); (b) real dataset first; (c) DAVIS train 480p (r = 2 only) | **(a)**: build and test on a small high-res sample. Its short side must be ≥ 672 px (r = 3, Q2), so 720p or more. The real training dataset is decided under A5. | provisional (2026-12-03) |
| 2 | r: (a) fixed 2; (b) {2, 4} (needs 1080p); (c) {2, 3} (720p); (d) continuous range | **Monzir 2026-12-12: r ∈ {2, 3, 4} measured in T14; the training set is chosen from its numbers** (Inter4K is 1080p, so r = 4 is possible). Was: **(c) r ∈ {2, 3}**: output grids 28×28 and 42×42 from 14×14. Munther's benchmark ratio r = 4 (VideoMAE 448 → 112²) is **not trained**, so it is reached by extrapolation (as AnyUp 2D trains at 2 and is used at 8/16). | provisional (2026-12-03) |
| 2b | How r is sampled: (a) per step, uniform over {2, 3}; (b) per step, weighted toward 3; (c) tied to the T curriculum | **(a) per step, uniform** (one r per step: all clips of a batch share the output size). | provisional (2026-12-03) |
| 3 | Guide resolution: (a) 224 px; (b) 224·r (high OOM risk) | **Monzir 2026-12-12: 224 and 448 measured in T14; chosen from its numbers.** Was: **(a) 224 px** (AnyUp 2D). | provisional (2026-12-03) |
| 4 | Teacher input size, full frame and crop: (a) 224 → 14² tokens; (b) 448 + `interpolate_pos` → 28² tokens | **Monzir 2026-12-12: 224 and 448 measured in T14 (448 only at r = 2: 1080p data); chosen from its numbers.** Was: **(a) 224**: the full frame (224·r px) is resized to 224; the crop is a native 224 crop. | provisional (2026-12-03) |
| 5 | K crops per full frame (each = one more 16-frame teacher pass, no grad): 1 / 2 / 4 | **Monzir 2026-12-12: K ∈ {1, 2, 4} timed in T14; chosen from its numbers.** Was: **K = 2**: 3 teacher passes per step (full + 2 crops), vs 2 now (target + blurred input). | provisional (2026-12-03) |
| 6 | Crop position: (a) aligned to the output grid (exact slice); (b) free (interpolated slicing) | **(a) grid-aligned**: one output cell = 16 px of the 224·r full frame at both r, so crop offsets are multiples of 16 px (0…224·(r−1)), and the slice `[oy:oy+14, ox:ox+14]` is exact. Same box in every frame (a tube). | provisional (2026-12-03) |
| 7 | Regularizers: input consistency, self-consistency (0.1, as in 2D), temporal loss on the slices: each on/off | **Monzir 2026-12-12: self-consistency variant measured in T14, either ours (noisy view → other features) or AnyUp 2D's (colour-changed guide, same features, second guide pass); chosen from its numbers. The rest unchanged.** Was: **All on**, at the current cell 3 weights: `lambda_input_consistency` 0.1, `lambda_self_consistency` 0.1, `lambda_temporal_consistency` = the value chosen from R1 (now 0.2). The temporal loss is applied to the crop slices against the crop targets. | provisional (2026-12-03) |
| 8 | Validation: fixed center crop at which r? | **r = 4** (Munther's benchmark ratio; untrained under Q2, so validation measures extrapolation). **Conflict:** a sharp r = 4 target needs a full frame ≥ 896 px short side; 720p data (Q2) can't provide it → Q8b. | provisional (2026-12-03) |
| 8b | How to get r = 4 validation with 720p training data: (a) a separate small ≥ 1080p validation set; (b) both data sets ≥ 1080p; (c) validate at r = 3 instead (Q8 change) | **(a) a separate small ≥ 1080p validation set**; training data may stay 720p. | provisional (2026-12-03) |
| 9 | Current 2× scheme: (a) keep as a config switch (ablation baseline, R2's mode); (b) replace | **(a) keep as a config switch.** | provisional (2026-12-03) |
| 10 | Initialization: (a) 2D weights; (b) continue from a checkpoint | **(a) 2D weights** (confirms D-036). | provisional (2026-12-03) |
| 11 | (Rebuilt; the 2026-12-02 text was not recorded.) Does T06 also address frames per call (eval 8, training ≤ 4) or guide density (S18)? (a) neither; (b) frames per call; (c) S18; (d) both | **(a) neither**: T06 is crop-as-target only (one change per run, D-036). | provisional (2026-12-03) |
| 12 | Ownership: start the code now and agree with Munther before any real run, or wait for Munther? | **Start the code now; wait (agree with Munther) before any real run.** | provisional (2026-12-03) |
| 13 | Frames are loaded at 672 px (224 · max r). At r = 2 the full frame is 448 px: (a) resize 672 → 448; (b) a random 448 window of the 672 frame | **(a) resize**: the same whole scene at both r (as AnyUp 2D: source resized to the full size, then native crops). | provisional (2026-12-03) |
| 14 | Square frames from non-square video (cell 9 now squashes to 256×256): (a) random square on the short side, then resize; (b) centre square; (c) squash | **(a) random square on the short side, then resize to 672**, the same box for all 16 frames. (Validation uses the centre square: it must be deterministic.) | provisional (2026-12-03) |
| 15 | Data for the first Colab debug run: (a) UCF-101 now (r = 1 identity check at native 224; shapes and VRAM at r = 3 / 4 on upscaled frames); (b) wait for the high-res sample | **(a) UCF-101 now.** The high-res sample (Q1) is needed only for quality checks. | provisional (2026-12-03) |
| 16 | Validation in crop_target mode: (a) both: the current synthetic-2× validation (`loss/val_rec`, comparable across R1/R2/R3) plus r = 4 (`loss/val_r4`) once the ≥ 1080p set exists; (b) only r = 4 | **(a) both.** | provisional (2026-12-03) |

## Design

_Draft, 2026-12-03, from the code at `main` `f6b3527` (notebook cells 3, 9, 11, 12, 13; `teacher.py`; `AnyUp.encode_image`). Waiting for Muaaz's OK._

### Geometry (one step, crop_target mode)

```
clip (B, 16, 3, 672, 672)          loaded: random square on the short side → resize to 672 (Q14); 672 = 224·max(r)
 │  r ~ uniform{2, 3} per step (Q2, Q2b)
 ├─ full_r  = resize to 224·r       r = 3: as loaded; r = 2: 672 → 448 (Q13)
 │   ├─ full_in = resize to 224 ──► teacher ──► feats (B, 768, T_tok, 14, 14)   input (real, sharp, Q4)
 │   │          └─ guide (B, 3, T, 224, 224) (Q3)
 │   │   AnyUp(guide, feats, output_size = (14r, 14r)) ──► pred_full (B, 768, T_tok, 14r, 14r)
 │   └─ K = 2 crops (Q5): full_r[..., 16·oy : 16·oy+224, 16·ox : 16·ox+224]   native pixels, same box all frames
 │        offsets (oy, ox) in output cells, 0 … 14·(r−1), per clip and per crop (Q6)
 │        crop_k ──► teacher ──► gt_k (B, 768, T_tok, 14, 14)
 └─ pred_k = pred_full[..., oy:oy+14, ox:ox+14]  vs  gt_k
```

One output cell = 16 px of `full_r` at every r (224·r / 14·r), so grid-aligned offsets make the slice exact. At r = 1 there is one crop position (0, 0), the crop equals `full_in`, and the input and target features are the same tensor: the identity check.

### Losses (Q7, current cell 3 weights)

- `loss_rec` = mean over the K crops of `cosine_mse_3d(pred_k, gt_k)` × `lambda_cos_mse`.
- `loss_temp` = mean over the K crops of `temporal_dynamics_loss(pred_k, gt_k)` × λ(step) (λ from R1; unchanged warmup).
- `loss_inp` = `input_consistency_loss(pred_full, feats)` × 0.1. It pools 14r → 14 and compares with the real input features (not a 7×7 blurred copy any more).
- `loss_aug` (self-consistency, × 0.1): noise (0.05) on `full_in` → teacher → `gt_aug` (14×14, same grid as `feats`, so the T04 shared encoding and its assert still hold) → `decode(encoded, gt_aug)` vs `pred_full.detach()`.
- Teacher passes per step: 1 (full) + K (crops) + 1 (aug) = **4**, against 3 now (crop_high, crop_low, aug). All under `no_grad`.

### Code layout

- **`anyup/data/training/crop_target.py`** (new; pure torch, no notebook globals):
  - `sample_r(ratios, rng)` → int (Q2b).
  - `sample_offsets(r, k, batch, rng, grid=14)` → LongTensor (B, K, 2), output cells, each in [0, grid·(r−1)].
  - `center_offset(r, grid=14)` → `grid·(r−1)//2` (r = 4 → 21) for validation.
  - `full_and_crops(clip, r, offsets, patch=16, grid=14)`: clip (B, 16, 3, S, S) → `full_in` (B, 16, 3, 224, 224), list of K crops (B, 16, 3, 224, 224). Resizes `S → 224·r` only when they differ (bilinear, antialias).
  - `slice_pred(pred_full, offsets_k, grid=14)`: (B, C, T, 14r, 14r) → (B, C, T, 14, 14), per clip.
  - `square_box(h, w, rng, center=False)` and `square_resize(frames, box, size)` for the loader (Q14).
  - Checks with clear `ValueError` messages naming the function and the values: `S % 224 == 0`-style size checks, offset range and integer type, `pred_full` size = 14r, K ≥ 1. CPU-side only; no GPU memory.
- **`anyup/data/training/video_folder.py`** (new): `VideoFolderDataset(root, t=16, stride, size, square="random"|"center")`. It globs `*.mp4` / `*.avi` / `*.mkv` / `*.webm`, decodes with PyAV like cell 9 (`sample_clip_indices`, `assemble_clip`), squares + resizes with `square_resize`, and normalizes with ImageNet mean/std. It returns `{"video": (16, 3, size, size), "path": str}`. Failed decodes are **counted and named** (not silent zero clips; A5's silent-failure note), via a counter the notebook prints.
- **`Train_3D_full.ipynb`:**
  - **Cell 3:** `train_mode: str = "synthetic_2x"` (default keeps R1/R2 unchanged); `crop_ratios: List[int] = [2, 3]`, `crop_k: int = 2`, `val_ratio: int = 4`, `crop_train_root: Optional[str] = None` (None → UCF-101 train split, as in the debug run, Q15), `val_r4_root: Optional[str] = None` (None → r = 4 validation skipped with a printed note, Q16). Compute-cost lines carry comments naming their dependants (`crop_ratios` → loaded size 672, output grid, VRAM; `crop_k` → teacher passes; `val_ratio` → validation frame size 896 and output 56²). Plus a commented "T06 debug run" block.
  - **Cell 9:** `build_loader(..., frame_mode="synthetic_2x"|"crop_target")`. Synthetic mode keeps the 256-squash transform exactly. Crop mode loads 672 px squares. The synthetic validation (`loss/val_rec`) always uses synthetic mode, so it stays comparable to R1/R2 (Q16).
  - **Cell 13:** `if cfg.train_mode == "crop_target": … else: <today's code, unchanged>`. Extra CPU-only logging: `train/r`, `loss/rec_r{r}`. After the synthetic validation, if `cfg.val_r4_root`: r = 4 validation on `VideoFolderDataset(square="center", size=896)`, the fixed centred window (`VAL_TOK0`, `VAL_N_TOK`), centre crop (21, 21) → `loss/val_r4`.
  - Batch: one r per step; offsets per clip (B ≤ 2: a loop over the batch, no extra memory).

### Memory (paper estimate; the OOM rule applies before each Colab run)

| | Now, T = 8 (measured) | crop_target r = 3, T = 8 (train) | r = 4 validation, T = 8 (no grad) |
|---|---|---|---|
| Queries × keys | 784 × 196 | 7,056 × 784 | 12,544 × 784 |
| Attention, 4 heads | 0.6 M | 22 M (≈ 44 MB bf16 / 88 MB fp32 per copy) | 39 M (≈ 80 / 160 MB per copy) |
| Clip on GPU (B = 1, fp32) | 16·3·256² ≈ 13 MB | 16·3·672² ≈ 87 MB (+ the resized copies) | 16·3·896² ≈ 154 MB |
| Peak reserved | **10.26 GiB** (D-031) | est. **+0.3–1.0 GiB → ≈ 10.6–11.3 GiB** | est. at or below the training peak |

Estimated from the attention sizes (a few copies kept for backward, two decodes per step) and the clip tensors. The split of the 10.26 GiB was never measured, so this is uncertain. T4 = 14.6 GiB, so OOM risk is **low to medium**. Measured in the debug run (Step 5) before anything longer.

## Steps

0. Branch `feat/t06-crop-as-target` from `main` (Muaaz creates it, or tells me to). Fill the `Branch` field.
1. `crop_target.py` + `tests/test_crop_target.py` (CPU). Report test counts and times.
2. `video_folder.py` + `tests/test_video_folder.py` (CPU; tiny videos written with PyAV in a temp dir). Report counts.
3. Notebook cells 3, 9, 12, 13 (crop_target branch + r = 4 validation; synthetic path unchanged). Check: notebook valid JSON, every edited cell parses, and the diff of the synthetic path is indentation only.
4. Full local `pytest`: no new failures against 347 passed / 5 skipped / 3 `cv2` errors.
5. **Colab debug run on UCF-101** (Q15), as a commented cell 3 block. OOM estimate shown and OK'd first.
   - (a) Synthetic regression: 10 steps in `synthetic_2x` with seed 42, before and after the change (old notebook from `main`), same losses.
   - (b) r = 1 identity: `crop_ratios = [1]`, about 200 steps at T = 2: `loss/rec` at step 0 and at the end.
   - (c) Memory: `crop_ratios = [3]`, T = 8, about 30 steps, plus one r = 4 validation with `val_r4_root` = UCF test (upscaled; content doesn't matter for memory). Peak reserved per stage from the T05 monitor.
6. Docs: task file, `plan.md` Task Index, DECISIONS (D-038 follow-up or new entry), `project_context.md` if a gotcha comes up.

## Tests / Regression Checks

- **Offset alignment (the key test):** a synthetic clip whose pixel values encode their 16-px block index, and a stand-in "teacher" = 16×16 average pooling. `slice_pred(pool(full_r → 14r grid), offsets)` must equal `pool(crop)` exactly, for r ∈ {1, 2, 3, 4} and random offsets.
- r = 1: one crop position (0, 0); crop == `full_in` exactly.
- Shapes: r = 2 → `full_r` 448, output grid 28; r = 3 → 672, 42; crops always 224.
- `sample_offsets`: in range, integer, per-clip independent; seeded rng is reproducible. `sample_r`: both values occur, about 50/50 over 2,000 draws.
- `center_offset(4) == 21`, `center_offset(3) == 14`, `center_offset(2) == 7`.
- `square_box`: side = short side, inside the frame; `center=True` is deterministic; landscape and portrait.
- Error paths: out-of-range offset, wrong `pred_full` size, `S` not a multiple of 224 → `ValueError` with the function name.
- `VideoFolderDataset`: output shape and dtype; a corrupt file is counted and named, not returned as silent zeros.
- Notebook: the synthetic path's diff is indentation only; Colab regression (Step 5a): equal losses for 10 steps.
- Overhead of the new checks: timed on CPU in the tests (target < 1 ms per step).

## Done When

- All new tests pass; the full local `pytest` has no new failures.
- The Colab debug run (Step 5) shows: (a) synthetic mode unchanged (the same 10 losses); (b) the r = 1 loss reported (start, end) and decreasing; (c) peak reserved at T = 8 / r = 3 and at r = 4 validation measured and under 13.5 GiB on a T4 (T04's margin).
- Task file, Task Index and DECISIONS updated; nothing committed without "commit".
- Not part of done: the real datasets (A5 / Q1 / Q8b), the quality check on high-res data, and R3 (after Munther agrees, Q12).

## Implementation Log

_Updated live during implementation. Per step: what changed, files touched, test results (actual numbers/shapes). Also log mid-implementation questions and answers, changed decisions (old → new, why), and anything added or removed. Sections above are edited in place to match, so the finished file is a report of what was actually done._

- **2026-11-26: task file written** (D-035) from the issues-file triage and the chat discussion. Code was read only; nothing was run. Also corrected two lines of A4 in the issues file:
  - Exp 3 is 8×, not 4×.
  - "r = 4 matching Exp 3" was wrong.
  - Added a Notes bullet pointing here.
  Status `todo`; Q&A not started.
- **2026-12-02: run order set (D-036).** Discussed while starting T06's Q&A: R1 (T01 Step 6) → R2 (new data, 2× scheme) → R3 (this task's mode), one change per run, λ fixed after R1. "Depends on" updated. T06's Q&A (Q1–Q12 posted in chat on 2026-12-02, incl. the new benchmark ratio r = 4 from Munther's T12/T13) is paused while R1 is set up; no answers yet.
- **2026-12-03: Q&A resumed (D-038).** "Read first" recap given again (still valid at `main` `f6b3527`: only cell 3 run name/paths changed since `aabe057`). The 8 draft questions above were replaced by the Q1–Q12 posted on 2026-12-02 (rebuilt from the session summary; Q11's text was not recorded). Muaaz answered Q1 (a), Q2 (c) r ∈ {2, 3}, Q3 (a) guide 224, Q4 (a) teacher 224, Q5 K = 2, Q6 (a) grid-aligned, all marked **provisional** at his request ("mark these decisions so if we want to change them later"). Follow-ups from Q2: added Q2b (r sampling); Q8's earlier recommendation (r = 4) no longer fits, to re-ask. Status todo → Q&A. No code; branch not created yet.
- **2026-12-03: Q7–Q10, Q12 answered (D-038 follow-up), provisional.** Q7 all on (weights checked in `Train_3D_full.ipynb` cell 5: input 0.1, self 0.1, temporal 0.2 → R1's value); Q8 r = 4; Q9 (a); Q10 (a); Q12 start now, wait before a real run. Found: Q8 (r = 4) conflicts with Q2's 720p data (r = 4 needs ≥ 896 px), added Q8b. Still open: Q2b, Q8b, Q11.
- **2026-12-03: Q2b, Q8b, Q11 answered; Q13–Q16 asked and answered** (all provisional). Q2b (a) uniform per step; Q8b (a) separate ≥ 1080p validation set; Q11 (a) neither. New questions from reading cells 3/9/11/12/13, `teacher.py` and `AnyUp.encode_image`: Q13 (a) resize 672 → 448 at r = 2; Q14 (a) random square + resize; Q15 (a) debug on UCF-101; Q16 (a) both validations. (Asked as "Q17" in chat; renumbered Q16 here, no gap.) Checked: `encode_image` pools the 224 guide to any output size (`adaptive_avg_pool3d`), so 28² / 42² / 56² outputs work. Found: the old `anyup/data/crop_sampler.py` crops coarse input features, not reused. Scope, Design, Steps, Tests, Done When written (draft); waiting for Muaaz's OK.
- **2026-12-12: branch created (Step 0).** `feat/t06-crop-as-target` from `main` `f6b3527`, created and pushed at Muaaz's request so Munther can read the draft. Docs only (this file, `plan.md`, D-038); no code. The design still waits for Muaaz's OK.
- **2026-12-12: taken over by Monzir (D-045).** Monzir confirmed the crop-as-target scheme after comparing it with AnyUp 2D's code, in his T14 chat. Changed answers (old → new):
  - Q2: r {2, 3} → {2, 3, 4} measured.
  - Q3: guide 224 → 224 / 448 measured.
  - Q4: teacher 224 → 224 / 448 measured (448 at r = 2 only).
  - Q5: K = 2 → {1, 2, 4} timed.
  - Q7: self-consistency → both variants measured.

  Final values come from T14's Kaggle run (`docs/plan/P2_optimization/T14_training_step_memory_diagnosis.md`). Status → "review what Monzir did". No code here yet; the profiler's `sample_offsets` / `cut_crops` / `slice_pred` (`anyup/data/training/step_profiler.py`) implement this design's geometry and its alignment test.
- **2026-12-17: Q&A checked against what T15 built (D-057, docs only).** Answers are not edited in place (they were Muaaz's provisional design, and T15 has its own Q&A); this entry records which still apply:
  - **Kept as built:** Q6 grid-aligned crops, same box in every frame; Q7 all regularizers on (sc as `guide`); Q10 2D init; Q11 neither frames per call nor guide density; Q12 (Monzir owns the run now).
  - **Replaced by T14 / T15 values:** Q1 (data: Inter4K 1080p, not a small sample); Q2 r {2, 3} → **r = 2 fixed** (r = 3 / 4 fit with checkpointing, on the P2 tuning list); Q3 guide 224 (as answered); Q4 teacher 224 (as answered); Q5 K = 2 → **K = 4**; Q8 / Q8b / Q16 validation at r = 4 on a separate ≥ 1080p set → **r = 2 on the Inter4K val split, one validation only**; Q9 config switch in `Train_3D_full.ipynb` → **a new script** (`crop_train.py`), the old notebook stays as the 2× baseline; Q15 UCF-101 debug run → Kaggle smoke test on Inter4K.
  - **No longer apply:** Q2b (one r only); Q13 / Q14 (672 px frames: the loader now gives a 448 view, aspect kept, random square crop); the planned modules `crop_target.py` / `video_folder.py` (built instead as `crop_step.py` and the Inter4K loader).
  - **Still open for Muaaz:** the review of T15's code (`anyup/data/training/crop_step.py`, `crop_train.py`, `training/train_crop.py`); then this task closes with T15.
- **2026-12-17: Muaaz's review of T15 done; task closed (D-059).** Reviewed at `main` `d03152e`: geometry, ordering, augmentation list, `out_proj` freeze and the training loop check out. Six findings; outcomes in the T15 log (2026-12-17): Muaaz fixes the DDP bad-batch hang (1) and the stale `REPO_BRANCH` (3); (2) already resolved by D-058 (S30); (4) not applicable; (5) fixed in T15's code; (6) kept as is. Status → done (Monzir).
