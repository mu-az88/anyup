# Briefing: T06_training (issue A5, training data and augmentation)

_Self-contained context for a design discussion outside the repo. Bring the decisions back as answers to Q1–Q13 at the end._

## 1. The project in one paragraph

AnyUp3D extends AnyUp (a resolution-agnostic 2D feature upsampler: it takes low-resolution backbone features plus the high-resolution RGB image as a "guide" and produces high-resolution features) to video. It adds temporal components: 3D convolutions with temporal kernel `t_k = 3` and windowed 3D cross-attention (`window_t = 3` tubelets). The aim is upsampled video features that are spatially faithful *and* temporally stable. The M.Sc. thesis is accepted; the work is now being turned into a paper. The experiments phase is closed. Its conclusion: AnyUp3D's weakness is the backbone (trained on VideoMAE only) plus **weak training**. So the current phase is fixing the training pipeline before a new training run (run_03). Target: **clearly beat AnyUp2D (per-frame) on VideoMAE features, 448 px input → 112² output grid**, on DAVIS-2017 (temporal cosine, Exp 2; label-propagation J&F, Exp 3).

## 2. How training works today

- **Teacher:** frozen VideoMAE-base (`MCG-NJU/videomae-base`). It always sees 16 frames (8 tubelets of 2 frames, 14×14 tokens, 768-d), its native pretraining shape. This was a fix (it used to be fed short clips with an interpolated position table).
- **Student (AnyUp3D, 1.54 M params):** initialised from the 2D AnyUp weights. It gets a T-frame window sliced from the teacher's 16 frames. Curriculum: T = 2 (steps 0–5k, batch 2) → 4 (5k–15k, batch 1) → 8 (15k–50k, batch 1).
- **Task per step:** crop 224×224 from a 256×256 frame (`crop_high`) → teacher features 14×14 = GT. Downscale the crop to 112 (`crop_low`) → teacher features → bilinear down to 7×7 = student input. Student upsamples 7×7 → 14×14 using `crop_high` as guide. So training is a fixed synthetic 2× task.
- **Losses:** cosine+MSE reconstruction; input consistency (0.1); self-consistency with σ = 0.05 noise (0.1); temporal dynamics loss (0.2; new in T01_training: matches the teacher's change over time instead of penalising all change).
- **Hardware:** Google Colab T4 (15 GB). Peak reserved memory: T=2/4 5.8 GiB, T=8 10.3 GiB. Speed ≈ 0.35–0.53 it/s. 50k steps ≈ 35–40 h on a T4.
- **Data loader:** PyAV decodes frames 0…last-needed sequentially (no seek), 2 workers. Decoding is already a bottleneck (issue C1).

### Already fixed (this plan)

| Task | Fix |
|---|---|
| teacher fix | Teacher always gets 16 frames at stride 4; student window sliced out |
| T01_training | Temporal loss matches the teacher's dynamics; warmup starts when T_tok > 1 |
| T02_training | `window_t = 3` actually passed to the model |
| T03_training | One training entry point (`Train_3D_full.ipynb`) |
| T04_training | Image half of the model computed once per step → T=8 fits on a T4 |
| T05_training | Training monitor (speed, memory, NaN/OOM checks, dashboard) |

## 3. Issue A5, as written in the issue list

> - Ten UCF-101 classes is a small, homogeneous domain.
> - `Resize((256, 256))` stretches 320×240 frames, and the `CenterCrop(256)` after it does nothing.
> - The only augmentation is a 32-px crop jitter.
> - Frames are consecutive (about 25 fps), so a T=8 clip covers about 0.3 s with little motion. Exp 3 samples at about 2 fps, so the temporal attention is tested on far larger frame-to-frame changes than it was trained on.
> - Failures are silent: `except Exception: frames = []` gives all-zero clips, and `stream.frames == 0` falls back to `t*4`, which can give duplicated (motionless) clips.
>
> **Fix:** expand the data (full UCF-101, a Kinetics subset, or YouTube-VOS); resize the short side then crop; horizontal flip + colour jitter identical across all frames; random temporal stride 1–4 per clip; count and log failed or short decodes.

## 4. What the code actually does now (checked 2026-12-02)

| A5 claim | Current reality |
|---|---|
| 10 UCF-101 classes | True: 1171 train / 459 test videos, 320×240, ~25 fps |
| Frames stretched 4:3 → 1:1 | True |
| Only 32-px crop jitter | True (same crop position for all 16 frames) |
| Frames consecutive | **Out of date.** Stride 4 since the teacher fix: 16 frames span 61 source frames (≈ 2.4 s); a T=8 student window spans ≈ 1.2 s |
| Exp 3 at ~2 fps | **Out of date.** Exp 2/3 now use **all** DAVIS frames (~24 fps, stride 1). VideoMAE packs 2 consecutive frames per tubelet, so one tubelet step = 2 frames in evaluation vs 8 frames in training |
| Silent failures | True. Nothing counts them |

Consequence: the motion argument has flipped. Training now sees *larger* frame-to-frame changes per tubelet than evaluation. A random stride that includes 1 (and 2) would cover the evaluation setting; strides above 4 would move further away from it and from VideoMAE's pretraining stride (4), and cost more decode time.

Other relevant facts:
- The teacher sees the augmented frames too, so colour jitter / flip don't break the GT: the target is simply the teacher's features of the augmented clip.
- Augmentation on the CPU (in the workers) costs no GPU memory. Larger strides cost decode time (PyAV decodes from frame 0 up to the last needed frame).
- Non-square frames (option B of Q4) still give 224×224 crops, so model input shapes don't change.

## 5. Related issues (affect the decisions)

- **A4 crop-as-target:** train on real ratios 2× and 4× by using a zoomed-in crop's teacher features as target. Needs source video ≥ 224·r px, so **UCF-101 (240 px) cannot support r = 4; YouTube-VOS (720p) can**. This is why the dataset choice (Q3) is tied to A4.
- **A6 batch size 1:** gradient accumulation to an effective batch of 8 is planned separately. More data diversity matters more when gradients are averaged over more clips.
- **C1 decode bottleneck:** pre-extracting frames would make random strides and larger datasets cheap. Not in this task.
- **B5 validation:** fixed seed, centre crop, fixed T, ~200-clip subset. Validation should stay un-augmented.
- **B6 self-consistency:** σ = 0.05 noise is too weak; proper augmentations (jitter/blur/shift) there are a separate decision.

## 6. Decisions needed (Q1–Q13)

Recommendations are marked ★. They are suggestions, not decisions.

1. **Scope.** Which sub-items: (a) resize, (b) flip + colour jitter, (c) random stride, (d) failure logging, (e) dataset expansion? ★ a–d here; (e) as its own task decided with A4.
2. **Task ID / branch.** ★ `T06_training`, branch `fix/training-data-augmentation`.
3. **Dataset.** A) UCF-101 top-10 (now); B) full UCF-101 (13,320 videos, ~6.5 GB, still 240 px); C) Kinetics subset (mixed resolution, download friction); D) YouTube-VOS (720p, ~4.5k videos, supports A4). ★ Keep A in this task, make the loader dataset-agnostic; choose B/C/D together with A4.
4. **Resize.** A) short side → 256, random 256×256 crop, then the existing 224 tube crop; B) short side → 256, keep 341×256 and let the tube crop range over the full width; C) short side → 224, single crop. ★ B (simplest, most spatial variety, one crop stage).
5. **Flip.** A) horizontal, p = 0.5, same for all frames ★; B) none.
6. **Colour jitter.** A) brightness/contrast/saturation ~0.3, hue ~0.05, one sample per clip ★; B) brightness/contrast only; C) none.
7. **Where.** A) CPU workers, before normalisation ★ (no GPU cost); B) GPU.
8. **Temporal stride.** A) fixed 4; B) random {1, 2, 3, 4} per clip ★ (covers evaluation's stride 1 and the teacher's pretrain stride 4); C) {2..6}; D) other.
9. **Failures.** A) count failed/short/frozen clips, log to the monitor, keep padding; B) A + resample another clip instead of training on a padded one ★; C) raise after N.
10. **Validation.** A) no augmentation, fixed stride 4 ★; B) other (e.g. stride 1 to match evaluation).
11. **Code location.** A) new module `anyup/data/training/clip_dataset.py` with CPU tests, notebook imports it ★ (also allows a regression test: all augmentation off == old loader, bit-exact); B) keep it in notebook cell 17.
12. **Ablation switches.** A) one flag per augmentation ★; B) one master flag.
13. **Colab check.** A) ~90-step T4 debug run + loader throughput before/after ★; B) loader-only check.

## 7. Open points to raise in the discussion

- Should the A5 dataset decision wait until A4 is designed, or should A4 be scheduled first?
- Is random stride worth it given that evaluation is now stride 1? An alternative is a fixed stride 2 (closer to evaluation) — but the teacher was pretrained at stride 4.
- Does strong colour jitter risk hurting zero-shot transfer to other backbones (Swin-T, DINOv2), or help it?
- Order of the remaining fixes: the issue list suggests A1–A3 (done) → B5 → A6 → A5 → A4. A5 now is ahead of B5/A6; is that the right order? Without B5 (stable validation) the effect of A5 is hard to measure.

## 8. What to bring back

A list like `Q1: …, Q2: …, … Q13: …`, plus any changed order of tasks. The answers go into the task file `T06_training_data_and_augmentation.md` before any code is written.
