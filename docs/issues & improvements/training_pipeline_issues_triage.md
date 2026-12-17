# Triage of `training_pipeline_issues.md` against the current code

> **Superseded (2026-12-17, D-057):** the current status of every item is in `training_pipeline_issues_v2.md`. This file is kept as history (checked against `main` `c4e6fcf`, 2026-11-26).

Checked 2026-11-26 against `main` `c4e6fcf` (`Train_3D_full.ipynb`, `anyup/data/training/`). Cell numbers are the notebook's markdown headings (cell 1 … cell 14). This file records what the code does today. It does not decide which items become tasks.

**Status values:**
- **Done**: implemented by an earlier task.
- **Still in the code**: the code matches the md file's description.
- **Still in the code, with differences**: the problem exists, but part of the md description doesn't match the code (the differences are listed).
- **Partly done**: some sub-points are fixed, others aren't.

## Summary

| # | Item | Status | Task / skip |
|---|---|---|---|
| A1 | Teacher sees short clips | **Done** | Teacher fix (D-006, D-023; merged D-026) |
| A2 | Temporal loss rewards static features | **Done** (core); Notes items open | T01_training (D-032); λ retune = T01 Step 6 (deferred) |
| A3 | Temporal warmup wasted | **Done, with differences** | T01_training (D-032) |
| A4 | Train task ≠ inference task | **Still in the code, with differences** (md fixed, D-035) | T06_training (todo) |
| A5 | Narrow, weakly augmented data | **Still in the code, with differences** (one bullet outdated) | — |
| A6 | Batch size 1 | **Still in the code** | — |
| B1 | Smoke test wrong argument order | **Still in the code, with differences** | S16 (open) |
| B2 | GradScaler with bf16 | **Still in the code, with differences** | S15 (open), S17 |
| B3 | Config pickled into checkpoints | **Still in the code, with differences** | — |
| B4 | Resume checkpoint loaded twice | **Still in the code** | — |
| B5 | Validation noisy / not comparable | **Partly done** | Teacher fix (fixed window) |
| B6 | Self-consistency weak and expensive | **Still in the code, with differences** | T04_training changed the cost |
| C1 | Video decoding bottleneck | **Still in the code** | — |
| C2 | Teacher features not cached | **Still in the code** | — |
| C3 | Checkpoints fill Drive | **Still in the code** | — |

Counts: 1 done, 2 done with open notes or differences, 1 partly done, 5 still in the code exactly, 6 still in the code with differences.

## Details

### A1. Teacher sees short clips: Done
- `extract_teacher_features` raises unless the clip has `num_frames` (16) frames, and the position table is untouched (`anyup/data/training/teacher.py:7-19`).
- Every `build_loader` call passes `TEACHER_T` (cell 13). The student window comes from `sample_student_window` / `take_window`.
- Self-consistency adds noise to the full 16-frame clip, then slices `[tok0:tok0+n_tok]` (cell 13). Validation uses a fixed centred window (`VAL_TOK0 = 2`).
- No differences from the md file.

### A2. Temporal loss rewards static features: Done (core)
- `temporal_dynamics_loss` (`anyup/data/training/temporal_dynamics_loss.py`) has the md formula. Cell 13 uses it in place of `feat_diff`.
- Differences:
  - The function name and module differ from the md file.
  - The optional `gate` is kept, with shape checks.
  - `get_rgb_diff_gate` is still defined, but training doesn't use it.
- Open from the md file's Notes:
  - λ retuning: T01 Step 6, deferred.
  - A dynamics-error metric at evaluation: not done; it's on the Exp 2 side, which is Munther's code.
  - A with/without ablation: not done.

### A3. Temporal warmup wasted: Done, with differences
- `TEMP_START_STEP` is the first stage with ≥ 2 tubelets (5000), and λ ramps from there (cell 8).
- Differences:
  - The warmup is still **5000 steps** (`temporal_lambda_warmup_steps`, cell 3). The md file suggests 1000–2000. Full λ is reached only at step 10000, halfway through the T=4 stage.
  - **λ itself is not logged** to TensorBoard. Only `loss/temporal` and `loss/temp_over_rec` are logged, and both include λ. The md file asks to log λ.
  - With `warmup ≤ 0`, the code returns full λ even before `TEMP_START_STEP`, where the md version returns 0. In practice this has no effect, because the loss only runs when `T_tok > 1`.

### A4. Train task ≠ inference task: Still in the code, with differences
- Training upsamples 7×7 → 14×14: `TOKEN_*_LOW = 112 // 16 = 7` (cell 6), `out_size = (14, 14)` (cell 13).
- The input is teacher features of the 112-px crop, upscaled to 224 inside `extract_teacher_features` and then shrunk bilinearly to 7×7 (cell 13). This matches the md file.
- **Difference:** the md file says Exp 3 upsamples 14×14 → 56×56 (4×). Exp 3 uses Video Swin-T, whose features are **7×7** at 224 input (`anyup/backbones.py:237`). So Exp 3 is 7 → 56, which is **8×**. Exp 2 (VideoMAE 14 → 224, 16×) matches the md file.
- Checked since (2026-11-26): the original AnyUp 2D scheme (`train.py`) trains at a fixed r = 2 with the guide at 224 px; details in T06_training. md lines 118 and 134 fixed (D-035).

### A5. Narrow, weakly augmented data: Still in the code, with differences
- 10 UCF-101 classes (`ucf101_top10`, cell 9): as described.
- `Resize((256, 256))` followed by a no-op `CenterCrop(256)` (cell 9 `frame_tf`): as described. Not checked: that the source videos really are 320×240.
- The only spatial augmentation is a 32-px crop jitter (224 out of 256, `sample_tube_crop`, cell 12): as described. The clip start in the video is also random.
- **Outdated bullet:** "frames are consecutive (≈ 25 fps), so a T=8 clip covers ≈ 0.3 s".
  - Since the teacher fix, `frame_stride = 4` (cell 3). The 16-frame teacher clip spans 61 source frames, and a T=8 student window spans 29 (≈ 1.2 s at 25 fps).
  - A *random* stride (1–4) is still not done.
  - On the evaluation side, Exp 3 now uses **all frames** (T02/T05 protocol), not ≈ 2 fps (the old every-12th-frame protocol). So the comparison in the md file no longer holds as written.
- Silent failures:
  - `except Exception: frames = []` still pads with all-zero frames (cell 9): as described.
  - **Difference:** the frame-count fallback is `stream.frames or self.t * self.stride` (16 × 4 = 64), not `t*4`. The value is the same at stride 4.
  - Indices that were never decoded repeat the last decoded frame (`assemble_clip`, teacher fix), so duplicated frames still happen.
  - Failures are not counted or logged: as described.

### A6. Batch size 1: Still in the code
- `batch_size=1` for T=4 and T=8 (cell 3 `t_schedule`), with no gradient accumulation (cell 13): as described.

### B1. Smoke test wrong argument order: Still in the code, with differences (= S16)
- Cell 14 calls `anyup(dummy_low_5d, dummy_high_5d, …)`, passing low-res pixels as the guide and high-res pixels as the features: as described.
- **Difference:** the md file says the test "can pass while testing nothing". It can't pass. The output takes the features' 3 channels and T, so `assert out.shape == dummy_gt.shape` fails. Checked on a small CPU model: the call returns `(1, 3, 4, 8, 8)` where `(1, 768, 2, …)` is expected. The gate and `input_consistency_loss` checks after it never run. The md file's fix is correct.

### B2. GradScaler with bf16: Still in the code, with differences (= S15; see S17)
- `torch.amp.GradScaler('cuda')` (cell 7) is used with `autocast(bfloat16)` (cell 13), and the scaler is not saved in checkpoints (cell 11): as described.
- **Difference:** the md file says that on resume the scaler restarts at 65536 and "can skip the first optimizer steps". This hasn't been observed: across the 180 steps of the T04/T01 runs, the scale stayed at 65536 with 0 skipped steps. A resumed run was not tested.

### B3. Config pickled into checkpoints: Still in the code, with differences
- `"cfg": vars(cfg)` stores `TStage` objects (cell 11): as described. `asdict(cfg)` would store plain dicts.
- **Difference:** the md file says this is why loading needs `weights_only=False`. Munther's evaluation loader already loads these checkpoints with `weights_only=True` and an allowlisted `TStage` stub (`load_anyup3d_checkpoint`, T03). Only the notebook itself still uses `weights_only=False`, at three places: the 2D checkpoint (cell 7), the resume in cell 7, and the resume in cell 10.

### B4. Resume checkpoint loaded twice: Still in the code
- `torch.load(cfg.resume, …)` appears in cell 7 (model) and again in cell 10 (optimizer, scheduler): as described.

### B5. Validation noisy / not comparable: Partly done
- Random spatial crop (`sample_tube_crop` in validation): still in the code.
- Random temporal start: still in the code, but at the clip level. The 16-frame clip's start in the video is random (`sample_clip_indices`, no per-validation seed). The student window inside the clip is fixed (`VAL_TOK0 = 2`).
- "Runs at the current curriculum T": **already fixed** by the teacher fix. Validation uses a fixed centred window of the largest stage, `VAL_N_TOK = 4` tubelets (T=8, cell 13). The md file suggests T=4.
- The whole test split every 1000 steps: still in the code (459 clips, ≈ 6.4 min per pass, D-021).
- Only `loss/val_rec` is logged: still in the code.

### B6. Self-consistency weak and expensive: Still in the code, with differences
- The noise is `0.05 · randn` on ImageNet-normalized pixels (cell 13): as described. Because the pixels are normalized, that is about 0.011–0.012 in [0, 1] units, even weaker than the md file implies.
- The extra 16-frame teacher pass (no-grad) is still there: as described.
- **Difference (outdated):** the md file says "an extra student pass with gradients, roughly doubling student memory and compute". Since T04_training, the image half runs once and is shared (`encode_image`); only `decode` runs twice. Measured on a T4 (D-031): reserved memory at T=2 / T=4 went from 10.1 / 10.2 GiB to 5.79 GiB.

### C1. Video decoding bottleneck: Still in the code
- Decoding runs from frame 0 with no `seek` (cell 9 `_sample_frames`), `num_workers = 2`, and up to start + 61 frames are decoded at stride 4: as described.
- Not measured: whether the GPU actually waits on data.

### C2. Teacher features not cached: Still in the code
- The teacher runs twice per step (`crop_high`, `crop_low`), plus once more for self-consistency, each on 16 frames (cell 13): as described. The md file's caveat applies: both crops are random, so caching needs fixed crops.

### C3. Checkpoints fill Drive: Still in the code
- A full checkpoint is saved every 250 steps and none is ever deleted (cells 11, 13): as described.
- Size estimate (not measured): 1.54 M params × 4 B × 3 (weights + 2 AdamW moments) ≈ 18 MB per file, so a 50k-step run gives ≈ 200 files ≈ 3.7 GB.
