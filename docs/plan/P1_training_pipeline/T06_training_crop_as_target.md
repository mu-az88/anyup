# T06_training — Crop-as-Target Training (A4: Train Task Matches the Inference Task)

| Field | Value |
|---|---|
| Task ID | T06_training |
| Plan | P1_training Training pipeline (`plan.md`) |
| Branch | — (not created yet; from `main` when the task starts) |
| Status | todo |
| Depends on | A higher-resolution video source (see "Minimum source size"; ties into A5). The md's order: after validation is fixed (B5) and after T01 Step 6, so the effect can be measured. D-036 (2026-12-02): one change per run; the real T06 run is R3, after R1 (T01 Step 6) and R2 (new data, 2× scheme, also the ablation baseline). Implementing and testing T06 needs neither. |
| Blocks | — |

> **Before Q&A / execution, remind Muaaz of the four "Read first" sections below:** the memory notes, what AnyUp 2D does, the tunable hyperparameters (r and the others), and the minimum source video size per ratio. They were discussed on 2026-11-26 and are not yet decisions.

## Goal

Train AnyUp3D on the same kind of job it does at inference: real teacher features of a sharp full frame as input, supervised by the teacher features of a zoomed-in crop (the AnyUp 2D scheme). Source: item A4 of `docs/issues & improvements/training_pipeline_issues.md` (an unverified list; this task is the place to verify it).

## Scope

- In scope (draft, to be settled in Q&A):
  - A pair sampler for video: a full frame and a zoomed crop tube (same spatial box in every frame), plus the crop offset in output cells.
  - The training step in `Train_3D_full.ipynb` cell 13: upsample the full frame to (14r)×(14r), slice the crop region, compare with the teacher features of the crop.
  - Validation at a fixed r with a fixed center crop.
  - A VRAM measurement at the largest r and T=8 before any real run (OOM rule).
- Out of scope (draft):
  - Choosing/downloading the new dataset itself (A5), unless Q&A pulls it in.
  - Teacher-feature caching (C2), gradient accumulation (A6).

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

Not started. Questions to ask when the task starts (draft):

| # | Question | Answer |
|---|---|---|
| 1 | Which source video, at what resolution (sets the max r, table above)? | — |
| 2 | r: fixed 2 (AnyUp 2D), a set ({2, 3} on 720p; {2, 4} needs 1080p), or a range? How is it sampled? | — |
| 3 | Guide at 224 px (AnyUp 2D, cheap) or 224·r? | — |
| 4 | K crops per full frame (AnyUp 2D: 4)? | — |
| 5 | Regularizers: input consistency, self-consistency (on/off), temporal loss on the slices? | — |
| 6 | Validation: fixed r and a center crop, which r? | — |
| 7 | Keep the current 2× scheme as the ablation baseline (a config switch) or replace it? | — |
| 8 | Retrain from the 2D initialization (md) or continue from a checkpoint? | — |

## Design

To be written after Q&A. The md's outline (steps 3–7 of A4):
- Pair sampler → `full`, `zoom`, crop offset in output cells.
- `pred_full = anyup(full, teacher(full), output_size=(14r, 14r))`, then `pred_feats = pred_full[..., oy:oy+14, ox:ox+14]` vs `teacher(zoom)`.
- Checks:
  - At r = 1 the task becomes identity, so the loss should go to about 0.
  - PCA of prediction vs target, for alignment.
  - VRAM at the largest r, T = 8.

## Steps

To be written after Q&A.

## Tests / Regression Checks

To be written after Q&A. Candidates:
- The r = 1 identity check.
- A sampler offset test: the slice of a known synthetic map equals the crop's map.
- The VRAM measurement.

## Done When

To be written after Q&A.

## Implementation Log

_Updated live during implementation. Per step: what changed, files touched, test results (actual numbers/shapes). Also log mid-implementation questions and answers, changed decisions (old → new, why), and anything added or removed. Sections above are edited in place to match, so the finished file is a report of what was actually done._

- **2026-11-26: task file written** (D-035) from the issues-file triage and the chat discussion. Code was read only; nothing was run. Also corrected two lines of A4 in the issues file:
  - Exp 3 is 8×, not 4×.
  - "r = 4 matching Exp 3" was wrong.
  - Added a Notes bullet pointing here.
  Status `todo`; Q&A not started.
- **2026-12-02: run order set (D-036).** Discussed while starting T06's Q&A: R1 (T01 Step 6) → R2 (new data, 2× scheme) → R3 (this task's mode), one change per run, λ fixed after R1. "Depends on" updated. T06's Q&A (Q1–Q12 posted in chat on 2026-12-02, incl. the new benchmark ratio r = 4 from Munther's T12/T13) is paused while R1 is set up; no answers yet.
