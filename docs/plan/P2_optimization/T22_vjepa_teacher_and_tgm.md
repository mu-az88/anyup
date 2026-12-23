# T22 — V-JEPA 2.1 Training Teacher + A′ Temporal-Magnitude Term

| Field | Value |
|---|---|
| Task ID | T22 |
| Plan | P2 Optimization (`plan.md`) |
| Branch | `t22-vjepa-teacher` (created by Monzir from `main`) |
| Status | in progress (code + tests written 2026-12-23; tests run on Kaggle, encoder upload pending) |
| Depends on | T15 (crop-as-target pipeline); T16 (`VJEPA21Adapter`, `anyup/backbones.py:385`); T08_training design (A′, approved 2026-12-21, moved here) |
| Blocks | T23 (hyperparameter tuning runs on this code) |

## Goal

Train AnyUp3D with **V-JEPA 2.1 ViT-L** as the teacher instead of VideoMAE-base, so training matches the benchmark backbone (Exp 3, D-056). Also add T08_training's **A′** term (`tgm_mag`, temporal-magnitude matching) as an option that is off by default, so T23 can turn it on as a tuning run.

## Scope

- In scope: a V-JEPA teacher class with the same interface as `crop_step.Teacher`; a `teacher_model` switch; a one-time script that extracts the encoder weights for a Kaggle dataset; A′ (`tgm_loss.py`, wiring, config, logs, report metrics), ported from the approved T08_training design; tests; no separate smoke session (Q8).
- Out of scope: choosing hyperparameter values (T23); multi-backbone training; teacher resolution above 224 (T14: 448 OOMs on a T4); the VideoMAE teacher stays available but is no longer the default.

## Q&A (decisions agreed before implementation)

| # | Question | Answer |
|---|---|---|
| 1 | Teacher for training and tuning | **V-JEPA 2.1, not VideoMAE** (Monzir, 2026-12-23). Supersedes v2 B1 "on hold until T08" (D-064). |
| 2 | Variant | **Large (ViT-L/16)**: V-JEPA 2.1 is released in two sizes, Base (ViT-B, 768 channels) and Large (ViT-L, 1024 channels); "ViT-L" names the size, it is still V-JEPA 2.1. Large is the one Exp 3 benchmarks (`VJEPA_VARIANT = "large"`, T16). _(Assistant's default; Monzir asked what ViT-L is, 2026-12-23, explained.)_ |
| 3 | Weights on Kaggle | **Extract the encoder once (`ema_encoder`, 305 M params) and upload it as a Kaggle dataset** (Monzir: recommendation accepted, 2026-12-23). The session does not download the 5.2 GB file. Fallback if the dataset is missing: the official download, as `VJEPA21Adapter`. |
| 4 | Temporal mode of the teacher | **`clip`: 16 real frames → 8 feature frames (tubelet 2)**, as the VideoMAE teacher and V-JEPA's pretraining. Exp 3 runs V-JEPA as `context_fullrate` (each frame shown twice) and gives AnyUp3D a 2:1 guide of repeated frames (T16). This train/eval difference already existed with VideoMAE and is not changed here. _(Assistant's default, approved.)_ |
| 5 | Teacher px | **224 (grid 14), as now.** V-JEPA uses RoPE that rescales itself to any grid (`interpolate_rope=True`), so there is no position table to resize. |
| 6 | Input normalization | **ImageNet**, already what the loader gives (`clip_dataset.py`). `VJEPA21Adapter` also uses ImageNet (`backbones.py:125`, default `input_mean`). |
| 7 | Include A′ from T08_training? | **Yes, as an option that is off by default** (Monzir, 2026-12-23). T08_training's E0 / E−1 / E1 become T23 runs. T08_training and T09_training close as "moved to T22 / T23". |
| 8 | Separate smoke run? | **No** (Monzir, 2026-12-23: "only do smoke test if you don't know the pipeline works"). The pipeline with the real V-JEPA teacher on GPU / DDP is untested, but `Train_3D_crop.ipynb` already runs cell 5 (3 steps, 1 checkpoint, 1 validation, ≈ minutes) before every run and stops the notebook on failure. That covers it: the first R1 notebooks check themselves. s/step and peak GiB come from their logs. No separate GPU equivalence check either: teacher and adapter share one builder (Design 1), and the remaining reshape is tested on CPU. |

## GPU memory and time estimate (before the smoke run)

| Item | VideoMAE-B (T15) | V-JEPA ViT-L | Estimated from |
|---|---|---|---|
| Teacher weights | 0.35 GB | ≈ 1.2 GB fp32 | 305 M params × 4 B |
| Teacher activations (no_grad, 1568 tokens) | small | ≈ +0.1 GB transient | 2 clips × 1568 × 4096 × 4 B per MLP layer, freed per layer |
| Student, feature dim 768 → 1024 | — | feature-sized tensors +33 % | AnyUp works with any feature dim (2D paper) |
| **Peak per T4** | 8.5 GiB | **≈ 9.5–10.5 GiB / 15** | sum, not measured |
| s/step (2 × T4 DDP) | 7.77 | **≈ 11–13** | ViT-L ≈ 3.5× ViT-B FLOPs, 5 teacher passes per clip |

OOM risk: **low–medium.** The weights are certain; how the student's peak scales with C is not measured. Cell 5 of each run prints the real peak first (and stops above ≈ 13 GiB). If 3000 steps don't fit in one 12 h session, the run resumes (exact resume, T15).

## Design

**1. Teacher (`anyup/data/training/crop_step.py`).**
- New `VJEPATeacher` with the interface `crop_losses` / `crop_report` use: attributes `patch` (16), `tubelet` (2), `frames` (16), `dim` (1024), `grid`, `device`; methods `to(device)`, `set_grid(grid)` (records the grid only: RoPE), `__call__(video)`: `(B, 16, 3, H, W)` → resize to `grid·16` px (same code as `Teacher`) → encoder input `(B, 3, 16, px, px)` → tokens `(B, 8·g·g, C)` → `(B, C, 8, g, g)`. Shape and NaN checks with error messages that name the class.
- The encoder is built by the same code as `VJEPA21Adapter._build` (official code pinned at `VJEPA_COMMIT`, strict load). The shared part moves to one helper in `backbones.py`, so the adapter and the teacher cannot drift apart.
- `teacher_from_name(name, device, weights=None)` picks the class: `"MCG-NJU/videomae-base"` → `Teacher` (unchanged), `"vjepa21-large"` → `VJEPATeacher`. `weights`: path to the extracted encoder file (the Kaggle dataset); `None` → official download.

**2. Weight extraction (`anyup/scripts/extract_vjepa_encoder.py`).** Reads `ema_encoder` from the official 5.2 GB file (mmap), strips the prefixes as the adapter does, saves `vjepa21_vitl_encoder.pth` (state dict only, fp32, ≈ 1.2 GB) and prints its SHA-256. Run once (Kaggle or Colab), then upload the file as a Kaggle dataset.

**3. Config (`crop_train.py`).** `teacher_model` default → `"vjepa21-large"`; new `teacher_weights: Optional[str] = None`. `run()` calls `teacher_from_name`. The teacher's `dim` and name go into `cfg.json` / the run log.

**4. A′ (from T08_training Design 1–5, unchanged except where noted).** `anyup/data/training/tgm_loss.py` (`tgm_mag_loss`, plus `tgm_abs` / `tgm_signed` as report metrics); `crop_losses` adds `lambda × mean_k tgm_mag_loss(...)` inside the existing `t_tok > 1` block, **computed only when its λ > 0** (λ = 0 runs exactly the current code path); `CropTrainConfig.lambda_tgm_mag = 0.0`, same ramp as temporal; `STEP_COLS`, `validate`, TensorBoard; `crop_report._metrics` adds the three numbers. `monitor.py` unchanged. λ calibration rule (T08 Design 6) moves to T23.

**5. Notebook (`training/Train_3D_crop.ipynb`).** Cell 1 `REPO_BRANCH = "t22-vjepa-teacher"` on the branch, back to `main` at merge. Cell 2: `teacher_model`, `teacher_weights` (found under `/kaggle/input`, as the checkpoint in the Exp 3 notebook), `lambda_tgm_mag=0.0`, each with its compute comment. The 2D init stays `anyup_paper.pth` (D-058). Cell 4 also runs `test_tgm_loss.py`, `test_crop_report.py`, `test_vjepa21_adapter.py`. Cell 5 now **stops the notebook if a GPU's peak is above 13 GiB** (parsed from the log; before it was only a comment).

**6. DDP start (`crop_train.run`).** Rank 0 builds the teacher first (it fetches the V-JEPA code with git, and the weights if no file is given), the other ranks wait at a barrier and then read the same files. Without this, two processes would `git init` / download into the same folder at once. Not used when a teacher is injected (CPU tests).

## Steps

1. **Regression reference:** _changed (no torch on this machine)_: done as a pytest instead, `test_tgm_mag_zero_is_the_old_path` (seeded step without the `tgm_mag` key, as every pre-T22 caller, vs with `tgm_mag = 0`: every term and every gradient `torch.equal`). With λ = 0 the new code skips A′ entirely, so the no-key call is the pre-T22 code path.
2. **Shared V-JEPA builder** in `backbones.py`; `VJEPA21Adapter` uses it. Existing backbone tests still pass.
3. **`VJEPATeacher` + `teacher_from_name`** + CPU tests with a tiny stand-in encoder (shape, grid change, frame-count error).
4. **`tgm_loss.py`** + `tests/test_tgm_loss.py`.
5. **`crop_step.py` wiring of A′**; Step 1's script at λ = 0 must be **bitwise equal** to the reference; at λ > 0 total = old total + tgm_mag.
6. **`crop_train.py`** (config, ramp, logs, validate) + `crop_report.py` metrics + test cases.
7. **Extraction script** + notebook cells 1–2.
8. **Kaggle (Monzir):** run the extraction script once, upload the encoder as a dataset, log its SHA-256 here.

## Tests / Regression Checks

- λ_tgm_mag = 0: every loss term and every gradient bitwise equal to the call without the key (`test_tgm_mag_zero_is_the_old_path`).
- `VJEPATeacher` token reshape `(B, 8·g·g, C)` → `(B, C, 8, g, g)` equals the adapter's `(t, h, w)` order (CPU, tiny stand-in encoder).
- Extracted weights: strict load, and the same output as the official file on one clip.
- Existing tests: `test_crop_step.py`, `test_crop_train.py`, `test_clip_dataset.py`, `test_backbones*` pass (Kaggle CPU, as T15).
- GPU / DDP with the real teacher: cell 5 of the first T23 runs (no separate session).

## Done When

- The steps above are done and their tests pass on Kaggle.
- The encoder dataset is on Kaggle (SHA-256 logged here).
- Branch merged into `main` by Monzir; `REPO_BRANCH` back to `main`.

## Implementation Log

- 2026-12-23 — Task file written. Answers: Monzir chose V-JEPA as the teacher and accepted all recommendations ("do all the recommendations"). A′ moved here from T08_training (its approved design, no code existed). D-076.
- 2026-12-23 — Q2 clarified (ViT-L = the Large size of V-JEPA 2.1). Q8 changed: OK for a smoke run → **no separate smoke session** (Monzir); the notebook's built-in cell 5 of the first T23 runs is the GPU check; the GPU equivalence check is dropped (shared builder). Scope, Steps 8, Tests, Done When updated.
- 2026-12-23 — **Steps 2–7 implemented (no local run: no torch here; all files `py_compile` OK).** Tests run in cell 4 on Kaggle.
  - Step 2: `anyup/backbones.py`: new `build_vjepa21_encoder(arch, code_dir, weights_path, weights_url=None)`; accepts the official file (`ema_encoder`) or an encoder-only state dict. `VJEPA21Adapter._build` now calls it (same behaviour; the method name is kept so `test_vjepa21_adapter.py`'s monkeypatch still works).
  - Step 3: `crop_step.py`: `VJEPATeacher` (interface of `Teacher`; `(B, 16, 3, H, W)` → `(B, C, 8, g, g)`, shape check with a message naming the class) and `teacher_from_name(name, device, weights)`. No `isfinite` check per call (it would force a GPU sync 5× per step); NaN is already caught by the monitor on every loss term.
  - Step 4: `anyup/data/training/tgm_loss.py` (`tgm_mag_loss`, `tgm_abs`, `tgm_signed`; float32; t < 2 → 0); `tests/test_tgm_loss.py` (5 tests).
  - Step 5: `crop_losses` computes A′ only when `lambdas.get("tgm_mag", 0) > 0`; always returns `out["tgm_mag"]`. Tests in `test_crop_step.py`: V-JEPA teacher shapes / (t, h, w) layout / resize / grid change / frame error; `teacher_from_name` (weights path passed through, errors); a full step with the V-JEPA interface and feature dim 16; λ = 0 bitwise; λ > 0 adds exactly its term.
  - Step 6: `crop_train.py`: `teacher_model` default `"vjepa21-large"`, `teacher_weights`, `lambda_tgm_mag` (ramps with temporal), `STEP_COLS` + `tgm_mag`, `lambda_tgm_mag`; `validate` keys; TensorBoard `loss/tgm_mag_lambda`; rank-0-first teacher build (Design 6, **added**); the run log names the teacher and its channels. `crop_report.py`: `teacher_from_name`, `TERMS` + `tgm_mag` (old logs filled with 0), `_metrics` + `tgm_mag` / `tgm_abs` / `tgm_signed`, report table. Test `test_t22_defaults_and_tgm_ramp`.
  - Step 7: `anyup/scripts/extract_vjepa_encoder.py` (writes the encoder, reloads it strictly, checks max |Δ| = 0 against the official file on one random 16×64² clip, prints the SHA-256). Notebook: cells 0, 1 (`REPO_BRANCH`), 2 (`teacher_model`, `teacher_weights` found under `/kaggle/input`, `lambda_tgm_mag`, time comment), 4 (more test files, **added**), 5 (peak check > 13 GiB stops, **added**), 6 (comment). Notebook JSON kept in its original format (10-line diff).
  - **Left (Monzir, Kaggle):** (1) run `python -m anyup.scripts.extract_vjepa_encoder --out /kaggle/working/vjepa21_vitl_encoder.pth` once (CPU session is enough, Internet on; ≈ 5.2 GB download), save the output as a Kaggle dataset, paste the printed SHA-256 here; (2) push the branch; cell 4 of the first T23 notebook runs the tests.
- 2026-12-23 — **Kaggle check, part A (tests) on `11699bd`: 56 passed, 1 failed** in 166 s. `test_crop_report.py::test_verdicts`: `KeyError: 'tgm_mag'` in `crop_report.run_checks` (`:343`), because the test builds log rows by hand without the new column (only `read_logs` filled it in). Fix: the share check reads the terms with `r.get(k) or 0`, so a missing term counts as 0 wherever the rows come from. The other lookups in `crop_report.py` / `crop_train.py` were checked and already handle a missing value. Parts B (extraction) and C (GPU check) did not run: the cell stops on a test failure. To rerun on the commit with this fix.
- 2026-12-23 — **Kaggle check on `ae201b6` (Monzir), all three parts pass.**
  - A, tests (CPU): **57 passed** in 192 s (the `run_checks` fix included).
  - B, extraction: official file 4.80 GB downloaded in ≈ 19 s; `vjepa21_vitl_encoder.pth` = **302 tensors, 304.7 M params, 1.14 GiB**; strict load OK; **max |Δ| = 0.0** vs the official file; dim 1024. **SHA-256 `4eda7f5da6c818b41f96d02b59810b622fd1481dae6b3d7534b68438d3978c0b`**. To upload as a Kaggle dataset (Monzir).
  - C, real teacher on one T4 (2 clips × 16 × 224², bf16 autocast): output (2, 1024, 8, 14, 14), finite; **1.129 s per pass → 5.64 s teacher time per step per GPU** (1 view + 4 crops); peak **1.98 GiB** allocated (teacher alone; estimate was ≈ 1.3).
  - **Step-time estimate from this (not measured):** T15's 7.77 s/step held a VideoMAE-B teacher of ≈ 1.6 s (unmeasured at batch 2; 1.13 / 3.5 per pass × 5), so the student part is ≈ 6.2 s; with 1024 channels ≈ 6.5–8 s. Step ≈ 12–13.5 s → 3000 steps ≈ 10–11.5 h + 6 validations. At Kaggle's 12 h limit. Question to Monzir (T23 Q3): how to bring it down.
- 2026-12-23 — **Teacher precision check on a T4 (Monzir; random normalized-scale input, 2 clips × 16 × 224², 5 passes):** fp32 0.677 s/pass, bf16 **1.109 s** (cos vs fp32 mean 0.999879, min 0.998190), **fp16 0.202 s** (cos mean 0.999997, min 0.999821); all finite, max |y| 32.7. The T4 has fp16 tensor cores, not bf16 ones, so bf16 was the slowest. Monzir chose option (a): teacher-only fp16 (D-077). (The encoder dataset was not attached in that session, so the official file was downloaded again.)
  - **Code:** `VJEPATeacher(amp="fp16")` runs the encoder in its own autocast (overrides the student's bf16; off on CPU and for fp32), returns float32. `teacher_from_name(..., amp)`: None → fp16 for V-JEPA; VideoMAE refuses an amp (it keeps the caller's autocast, as T15). `CropTrainConfig.teacher_amp: Optional[str] = None` (old `cfg.json` files load unchanged); `crop_report` passes it. Notebook cell 2: `teacher_amp="fp16"`. Tests added: default fp16, fp32 passes through, bad value refused, VideoMAE + amp refused, float32 output.
  - **Effect (estimate):** teacher 5.6 → 1.0 s/step, so ≈ 7.5–9 s/step and 3000 steps ≈ 6.5–7.5 h; fits the 12 h limit. Cell 5 of the first T23 run measures it.
  - **Limit:** the agreement was measured on random input, not real frames. fp16 overflow on real video would show as NaN losses, which the monitor stops on.
