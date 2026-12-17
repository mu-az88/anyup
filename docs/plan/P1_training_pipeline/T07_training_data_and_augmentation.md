# T07_training — Training data: aspect-correct resize, clip augmentation, temporal stride, decode-failure logging, Inter4K dataset (issue A5)

| Field | Value |
|---|---|
| Task ID | T07_training |
| Plan | P1_training (`plan.md`); source: issue **A5** in `docs/issues & improvements/training_pipeline_issues.md` ("5. The data is narrow and weakly augmented") |
| Branch | `main` (changed 2026-12-06 from `fix/training-data-augmentation`, which was never created; Q2) |
| Status | done (2026-12-06; Colab check skipped → S24; loader speed partly checked by T15 on Kaggle, 2026-12-17) |
| Depends on | Teacher 16-frame fix (done, D-023), T05_training monitor (done, D-028) |
| Blocks | A4 crop-as-target = Muaaz's **T06_training** (`T06_training_crop_as_target.md`, D-035; needs higher-resolution video; with Inter4K (Q3) A4 at r=4 becomes possible, see Dataset section) |

## Goal

Make the training data less narrow and less trivial: stop stretching frames, add clip-consistent augmentation, sample real motion, and stop silently training on all-zero or frozen clips. This is a prerequisite for "clearly beat AnyUp2D on VideoMAE 448 → 112²" (Munther's P1 close-out).

## Current state (checked in code, 2026-12-02)

- **Training data path** is notebook cell 17 (`UCF101TopNDataset` + `build_loader` in `Train_3D_full.ipynb`), not `anyup/data/video_dataset.py` / `dataloader.py` (those are unused by the notebook).
- **Data:** UCF-101 top-10 classes, 1171 train / 459 test videos, 320×240, ~25 fps (D-020).
- **Resize:** `Tv2.Resize((256, 256))` stretches 4:3 → 1:1; the `CenterCrop(256)` after it does nothing.
- **Spatial augmentation:** only `sample_tube_crop` (cell 23): a random 224×224 crop out of 256×256 (32-px jitter), same position for all 16 frames. No flip, no colour jitter.
- **Temporal sampling:** `sample_clip_indices(total, 16, cfg.frame_stride=4)`: 16 frames at stride 4 (span 61 frames ≈ 2.4 s). Shorter videos shrink the stride. **The issue text says frames are consecutive; that is out of date** (stride 4 since the teacher fix).
- **Evaluation sampling (for comparison):** Exp 2/3 now use all DAVIS frames (T02 decision, ~24 fps, stride 1 between input frames; VideoMAE groups 2 frames per tubelet). **The issue text's "Exp 3 samples at about 2 fps" is out of date** (that was the thesis's every-12th sampling). So training (stride 4) now sees *more* motion per tubelet step than evaluation (stride 1), not less.
- **Silent failures:** `except Exception: frames = []` → padded to an all-zero clip. `stream.frames or t*stride` → when the header has no frame count, the guess can make `assemble_clip` repeat the last frame (frozen clip). Neither is counted or logged.
- `anyup/data/training/augmentations.py` (per-frame, *independent* brightness/contrast + noise) is only used by `losses.py` (`self_consistency` helper), not by the notebook.

## Scope

- In scope (Q1): all sub-items of A5 —
  - (a) aspect-preserving resize (short side → `source_size`, then crop),
  - (b) horizontal flip + colour jitter, identical across all 16 frames of a clip, train split only,
  - (c) random temporal stride per clip,
  - (d) count and log failed / short / frozen decodes (via the T05 monitor),
  - (e) dataset change: **Inter4K only** for training (Q3); UCF-101 is no longer used. DAVIS-2017 is the evaluation set.
- Out of scope: A4 crop-as-target, C1 frame pre-extraction, C2 teacher-feature caching, B5 validation rework, B6 self-consistency augmentation, λ tuning.

## Q&A (decisions agreed before implementation)

_Round 1 answered 2026-12-03 (Q1, Q2, Q3, Q11; D-038). Q4–Q10, Q12, Q13 pending. Briefing for the discussion: `T07a_training_briefing.md` (this folder)._

| # | Question | Options | Answer |
|---|---|---|---|
| 1 | Which A5 sub-items are in this task? | (a) resize, (b) flip + colour jitter, (c) random stride, (d) failure logging, (e) dataset expansion. Recommendation: a–d here; (e) its own task, decided together with A4 | **a–e all in this task** (2026-12-03) |
| 2 | Task ID and branch name | `T07_training` + `fix/training-data-augmentation` (recommended) / other | **`T07_training`, branch `fix/training-data-augmentation`** (2026-12-03) → **changed 2026-12-06: work stays on `main`** (the branch was never created) |
| 3 | Dataset for the next training run | A) keep UCF-101 top-10; B) full UCF-101 (13,320 videos, 320×240, ~6.5 GB); C) Kinetics subset; D) YouTube-VOS (720p, needed for A4 r=4). Recommendation: decide with A4; for this task keep A and make the loader dataset-agnostic | **Inter4K only** for training (train split). **UCF-101 is not used at all** (no UCF run, no UCF ablation row; revised 2026-12-03, round 2). DAVIS-2017 is used for the experiments. Other options were rejected: YouTube-VOS 2019 (train frames at 6 fps only, so no small strides), Kinetics-400 (~1,400 known corrupt videos), full UCF-101 (320×240, too low-res for A4). Constraints: see Dataset section. (2026-12-03, D-038) |
| 4 | Resize mode (a) | A) short side → 256, random crop 256×256, then the existing 224 tube crop (two-stage, keeps current shapes); B) short side → 256, keep 341×256 and let `sample_tube_crop` pick x over the full width (more jitter, one crop); C) short side → 224, single 224 crop (no 256 stage) | **A) short side → 256 (1080p → 455×256, aspect kept), random 256×256 crop, then the existing 224 tube crop** (2026-12-06) |
| 5 | Flip (b) | A) horizontal flip p = 0.5, same for all 16 frames; B) no flip | **A) horizontal flip p = 0.5, same for every frame of a chunk** (2026-12-06) |
| 6 | Colour jitter (b): which ops and strength | A) brightness/contrast/saturation 0.2–0.4, hue 0.05–0.1, same params for all frames (torchvision `ColorJitter` sampled once per clip); B) brightness/contrast only (as `augmentations.py`); C) none. The teacher sees the jittered frames too, so GT stays consistent | **C) none** (2026-12-06) |
| 7 | Where augmentation runs | A) CPU, in the dataset (workers), before normalization (recommended, no GPU memory); B) GPU, in the training step | _Not asked (only crop + flip left, both cheap):_ **A) CPU, in the dataset workers**, chosen by me (2026-12-06) |
| 8 | Temporal stride (c) | A) keep fixed 4 (VideoMAE pretrain stride); B) random from {1, 2, 3, 4} per clip (issue's proposal; includes evaluation's stride 1); C) random from {2..6}; D) other. Note: stride > 4 raises decode cost (C1) and moves the teacher further from its pretrain distribution | **None of the options. Every video is used whole, as consecutive chunks:** the video is brought to `data_fps` frames per second before the pipeline (default 30 = the converted copy; e.g. 15 keeps every second frame), then cut into consecutive chunks of N frames (N = `TEACHER_T` = 16; a config value). **No stride, no random start.** Leftover frames at the end are **dropped** (150 frames at 30 fps → 9 chunks, 6 dropped). Chunks of all videos are **shuffled** together each epoch (seeded). Training batch size (chunks per step) stays the curriculum `batch_size` (2026-12-06) |
| 9 | Failure handling (d) | A) count failed / short / frozen clips per epoch, log to the monitor (TensorBoard + console), keep padding; B) A + skip the bad clip (resample another index); C) raise after N failures | **B) count, log to the monitor, skip the bad chunk** (no zero padding) (2026-12-06) |
| 10 | Validation | A) no augmentation, fixed stride 4, as now (recommended; B5 handles the rest); B) other | **A) val split, no augmentation (center 256 crop, no flip), fixed order, same chunking** (2026-12-06) |
| 11 | Module vs notebook | A) move the dataset + clip transforms into `anyup/data/training/clip_dataset.py` with CPU pytest tests, notebook imports it (CLAUDE.md "checks live in modules"; also lets a regression test prove "all aug off == old loader"); B) keep it in cell 17 | **A) module**: `UCF101TopNDataset`, `build_loader`, `sample_clip_indices`, clip transforms → `anyup/data/training/clip_dataset.py` with CPU pytest tests; cell 17 imports it. The notebook clones the repo normally; no extra pull / checkout step (2026-12-03, round 2) |
| 12 | Ablation switches | A) one config flag per augmentation (`aug_flip`, `aug_color`, `random_stride`), so each can be an ablation row; B) one master flag | _Not asked:_ one flag `aug_flip` (only flip is new; the random crop already existed), chosen by me (2026-12-06) |
| 14 | Inter4K split (no published lists) | A) seeded 80/10/10 by file name, lists saved; B) sorted-name 80/10/10; C) all clips train | **A) seeded 80/10/10** (2026-12-03). _Not written yet: removed from the notebook in D-040; `make_split` stays in the module, to be written with the loader._ _2026-12-17: done in code: `inter4k_split(root, seed)` in the loader, used by `Train_3D_full.ipynb` cell 9 and T15's `crop_train.py` (800 / 100 / 100)._ |
| 15 | Exp 1 (ADE20K, images) under "all experiments on DAVIS-2017" | A) keep on ADE20K; B) drop | **A) keep Exp 1 on ADE20K**; DAVIS-2017 covers the video experiments (2026-12-03) |
| 16 | Regression check vs old cell 17 (UCF gone) | A) same check on an Inter4K video; B) drop | ~~A) old cell-17 code vs new module~~ → **changed 2026-12-06: dropped; the old loader and its helpers are deleted** ("just delete the old loader we dont need that old design anymore, and no need for comparison"). The new loader is tested for correct frames instead |
| 17 | Inter4K download + analysis notebook | A) probe module + notebook; B) self-contained notebook | **A) `anyup/data/training/video_probe.py` + CPU tests; notebook calls it** (2026-12-03) |
| 18 | Downscaled copy | 720p + 1080p / 720p / 1080p | **1080p for now, as a control variable** (`TARGET_SHORT_SIDE = 1080`) (2026-12-03); **30 fps** (60 → 30, every second frame; 2026-12-05, D-040) |
| 19 | Keep the 4K zip on Drive | yes / no | **Yes** (for A4 later) (2026-12-03) |
| 20 | Conversion run | sample first / full | **Done once, after the configuration is agreed; then always loaded from Drive.** Checkpointed: every 10 finished clips are saved to Drive, and a stopped run resumes after the last saved clip (2026-12-03) |
| 21 | Encoding settings | CRF 18 veryfast / CRF 23 | ~~Measured on a sample before the full run~~ → **changed 2026-12-05 (D-040): no trial; CRF 18 (visually lossless), `slow`, default GOP.** GPU option 2026-12-06 (D-041): NVENC `p7`, `-cq 18` when a GPU works, per-clip `encoder` recorded |
| 13 | Colab check | A) short T4 debug run (≈ 90 steps, as T04/T01) + loader throughput (clips/s) before vs after; B) loader-only check (no training steps) | **Skipped** — "dont need to check this, just add it to the skipped folder as it is done but not checked yet" → **S24** (2026-12-06) |

## Dataset: Inter4K (Q3)

**Decision:** Inter4K is chosen. Its facts are **not verified yet** (S22); a Colab download-and-analysis notebook will measure them, and its numbers drive the loader design.

**What the sources say (read 2026-12-03, unverified):** README `github.com/alexandrosstergiou/Inter4K` and the project site `alexandrosstergiou.github.io/datasets/Inter4K/`:
- One download, `https://tinyurl.com/inter4KUHD` (Release 1.0, 2021), 4K 60 fps, "~15GB"; no login stated. Lower resolutions / frame rates are not downloadable; `resolution_changes.py` makes them locally with FFmpeg.
- "1K" clips of 5 s at 60 fps (exact count, codec and container not stated; the script globs `*.mp4`).
- **Splits:** only "80-10-10 train-validation-test" is stated. **No split lists are published**, so we must define the split ourselves (open).
- `resolution_changes.py` has hard-coded relative paths, unchecked `os.system` return codes, and a likely crash in its fps loop (`file.split('/')` on 4-part paths). Do not rely on it; use our own FFmpeg call.
- License **CC BY-NC-SA 4.0** (non-commercial): fine for academic research; cite it in the paper.
- No segmentation masks (not needed: training distils teacher features).

**Constraints that follow from the choice:**

1. **Inter4K loader.** Dataset = config (root, split list, file reader). No hard-coded UCF class lists or 320×240. _(Revised round 2: UCF support dropped.)_
2. **No online 4K decoding.** Train from a pre-downscaled copy (1080p or 720p, made once with the Inter4K script, stored on Drive). Keep the 4K originals only for A4. Measure loader throughput (clips/s) on the chosen copy. _(Which copy, 1080p or 720p: open.)_
3. **fps-aware stride.** Current recipe: stride 4 at ~25 fps ≈ 0.16 s per step; at 60 fps that is stride ≈ 10; **the converted copy is 30 fps (D-040): stride ≈ 5, 16 frames span 76 of ~150 frames.** Define the stride at a reference fps (or in seconds) and convert per video, so the time step stays comparable to the old ~25 fps recipe (and to DAVIS at ~24 fps). The stride set itself is Q8. Clip budget: 5 s × 60 fps = 300 frames; 16 frames at stride 10 span 151 frames, so it fits.
4. **Train split only** (≈ 800 clips). Val/test may be used later for B5 validation. Never train on DAVIS frames.
5. **Size risk.** ≈ 800 clips < the 1,171 UCF top-10 videos used so far. Watch for overfitting in the T05 monitor.
6. **Attribution:** no UCF run (round 2), so the effect of the new data and of the new augmentation can't be separated (S23).
7. **A4 link.** Inter4K makes A4 crop-as-target at r=4 possible (needs a short side of roughly ≥ 900 px, i.e. 1080p+). Record this in the A4 notes; A4 stays out of scope here.

## Design

_Step 1 (Inter4K data) and step 3 (loader) below._

### Step 1 — Inter4K download, analysis, one-time conversion

**Module `anyup/data/training/video_probe.py`** (PyAV + numpy + subprocess only, no torch, so it is CPU-testable):
- `probe_header(path) -> dict`: container, codec, width, height, fps (average and nominal; flag variable fps), header frame count, duration, bitrate, file size. Never raises; errors go in an `error` field.
- `decode_check(path, small=64) -> dict`: decodes every frame, returns decoded frame count, `header_frames − decoded`, mean / min consecutive-frame difference (on a 64-px grey copy, cheap), number of frozen pairs (diff < threshold), first error with its frame index. Used on the 1080p outputs; later reused by the loader's failure logging (item d).
- `make_split(names, seed, ratios=(0.8, 0.1, 0.1)) -> dict[str, list]`: sorted names → seeded shuffle → split; deterministic.
- `ffmpeg_downscale_cmd(src, dst, short_side, enc) -> list[str]`: one FFmpeg command (short side → `short_side`, aspect kept, even width, Lanczos, fps kept, audio dropped, `yuv420p` H.264 `.mp4`; `enc` = CRF / preset / GOP). Return codes are checked (unlike `resolution_changes.py`).
- `read_clip_time(path, n=16, stride) -> float`: time to decode a training-like clip (16 frames at the fps-aware stride ≈ 10) from a random start, as training will.
- `ConversionCheckpoint(drive_dir, batch=10)`: a JSON manifest on Drive listing finished clips (+ their probe / decode-check rows). Clips are encoded to local disk, then every 10 are copied to Drive and the manifest is rewritten atomically (temp file + rename). On restart, finished clips are skipped, so a stopped run resumes after the last saved batch (at most 9 clips redone).

**Notebook `experiments/diagnostics/inter4k_prepare.ipynb`** (as built, after D-040 / D-041; the first design with probe, split, encoding trial and summary was dropped in D-040):
1. Repo + Drive + deps (existing clone switched to `REPO_BRANCH`).
2. Config: `DRIVE_DIR = /content/drive/MyDrive/anyup3d/inter4k`, `TARGET_SHORT_SIDE = 1080`, `TARGET_FPS = 30`, `CRF = 18`, `PRESET = "slow"`, `SAVE_EVERY = 10`, `USE_GPU = "auto"`, `N_WORKERS`; output `1080p_30fps/`.
3. Download the 4K zip once to Drive (gdown, `MANUAL_ZIP` fallback), SHA-256 stored, unzip locally.
4. Convert every clip (GPU mode picked on a test clip, else CPU; `N_WORKERS` parallel jobs; GPU → CPU retry per clip; failed clips retried each run), saved to Drive every 10 clips (`manifest.json`, resumable).
5. Load check: every converted clip opened from Drive and fully decoded; size, fps, frames → `load_check.csv`.

**Drive space (estimate, unmeasured):** 4K zip ≈ 15 GB (README) + 1080p copy (unknown until step 5; projected there).

### Step 3 — Inter4K chunk loader (as built, D-042, D-043)

**Module `anyup/data/training/clip_dataset.py`** (CPU tests `tests/test_clip_dataset.py`):
- `fps_indices(src_frames, src_fps, data_fps)`: source frames kept at `data_fps` (30 → 15: every 2nd).
- `chunk_starts(n, chunk)`: consecutive chunk starts, leftover dropped (150, 16 → 9 chunks).
- `InterChunkDataset`: one item per chunk; decodes the video up to the chunk's last frame (PyAV), short side → `source_size` (bilinear + antialias), `source_size`² crop (train random / val center), flip p = 0.5 (train, `flip`), ImageNet-normalized → `(16, 3, 256, 256)`; same crop and flip for every frame. A bad chunk returns `video=None` + error; unreadable videos are skipped at build time (`skipped_videos`).
- `collate_chunks`: drops bad chunks, returns `n_bad` + `bad` list; `video=None` if all are bad.
- `inter4k_split(root, seed)`: seeded 80/10/10 of the file names (`make_split`).
- `build_chunk_loader(...)`: train shuffled (`seed + epoch`), `drop_last`; val fixed order; module-level worker seeding (works with fork / spawn / forkserver).

**`Train_3D_full.ipynb`:**
- Cell 3: `frame_stride` removed; new `dataset_drive`, `data_fps = 30`, `aug_flip = True`, `split_seed = 0`; `dataset_root = /content/inter4k_1080p_30fps`.
- Cell 9: old UCF loader deleted. Copies the 1080p clips from Drive to local disk once per session (count checked against `manifest.json`), writes the split to `<log_dir>/inter4k_split.json`, `build_loader(t, batch_size, epoch, split)` (same signature; `"val"` replaces `"test"`), `note_bad`, quick test.
- Cell 13: batch fetch loops past all-bad batches; validation skips bad chunks and uses the val split; TensorBoard `data/bad_chunks_train` / `data/bad_chunks_val`.
- Deleted from `anyup/data/training/teacher.py`: `sample_clip_indices`, `assemble_clip` (+ their tests in `test_teacher_16frame.py`).

## Steps

1. ~~Step 1 module + CPU tests + analysis notebook~~ → simplified notebook (D-040, D-041). **Done 2026-12-06.**
2. ~~Agree on the encoding candidate → full conversion~~ → full conversion to 1080p 30 fps + load check from Drive. **Done 2026-12-06** (Monzir: works fully). S22 only partly checked (no 4K probe any more).
3. Loader (Q4–Q10, Q12; D-042, D-043). **Done 2026-12-06** (local tests; Colab check skipped → S24).

## Tests / Regression Checks

_As run (2026-12-06, local CPU, Python 3.14 + torch 2.15 CPU): `test_clip_dataset.py` 11, `test_video_probe.py` 19, `test_teacher_16frame.py` 12, `test_train_monitor.py` 18 → 60 passed. The planned list below was partly replaced: the Q16 comparison is dropped, the stride test became chunk tests, colour jitter is gone._
- Step 1 (`tests/test_video_probe.py`, CPU, tiny synthetic videos made with PyAV): header probe fields; `decode_check` counts frames and flags a frozen clip and a truncated file; `make_split` is deterministic, disjoint, covers all names, 80/10/10 sizes; FFmpeg command has the right scale / codec flags and a test encode gives the expected size; checkpoint resumes after the last saved batch and never lists a clip that was not copied.
- With all new options off, the new loader returns the same indices and pixel values as the old cell 17 for a fixed seed (max |Δ| = 0), **on the same Inter4K video** (Q16).
- Flip / jitter applied identically across frames (frame-to-frame difference unchanged by the augmentation, up to the transform).
- Stride sampling covers the chosen set and respects short videos, also with 60 fps input (fps-aware stride).
- Failure counters increment on a corrupt / truncated test video.

## Done When

- Inter4K converted (1000 clips, 1080p, 30 fps) on Drive and loading: **yes** (step 1).
- New loader module + tests pass; old loader removed; training notebook uses it: **yes** (local).
- Colab training check: **skipped → S24**.

## Implementation Log

_Updated live during implementation._

- 2026-12-02 — Task file created (status Q&A). Current state checked in code; two statements in the A5 issue text found out of date (consecutive frames; Exp 3 at ~2 fps). Briefing `T07a_training_briefing.md` written for the decision discussion.
- 2026-12-03 — Round 2 (same day): UCF dropped entirely (Inter4K only for training, DAVIS-2017 for experiments); Q11 notebook clones normally (the fetch + checkout note removed); larger scope (a–e) confirmed, unchecked items go to the skipped file: S22 (Inter4K facts unverified, to be measured by a Colab analysis notebook), S23 (no UCF row, data vs augmentation effect not separable). Inter4K sources read: no published split lists (only "80-10-10"), `resolution_changes.py` unreliable, licence CC BY-NC-SA 4.0. D-038 revised in place (uncommitted). Round 3: Q14–Q21 answered (split, Exp 1 kept, regression check on Inter4K, probe module, 1080p control variable, 4K zip kept on Drive, checkpointed one-time conversion, encoding chosen for training cost + quality). Step 1 design written; waiting for OK.
- 2026-12-03 — Design OK'd. Tests run on Colab (no local env with `av` / `torch`), Monzir clones the repo there. **Step 1 implemented (not run yet):**
  - `anyup/data/training/video_probe.py` (new): `probe_header`, `decode_check` (frozen pairs / longest frozen run on a 64² grey copy, threshold mean |Δ| 0.5), `summarize_probe`, `make_split`, `safe_extract_zip`, `list_videos` (refuses duplicate clip names), `ffmpeg_downscale_cmd` / `run_ffmpeg` / `ffmpeg_quality` (PSNR + SSIM), `read_clip` / `read_clip_time` (sequential as cell 17, or seek), `ConversionCheckpoint` (copy to `.part` + rename, then atomic manifest; refuses a different config in the same folder).
  - `tests/test_video_probe.py` (new, 18 test cases incl. parametrized; FFmpeg ones skip without `ffmpeg`): probe fields, missing file, moving / frozen / truncated clips, summary, split sizes + determinism + duplicates, zip-slip refusal, listing, read indices in both modes across GOP boundaries, read timing, command flags, landscape + portrait short side, PSNR/SSIM, checkpoint batch save + resume + config mismatch.
  - `experiments/diagnostics/inter4k_prepare.ipynb` (new, 9 cells): 1 repo/deps, 2 pytest, 3 config, 4 download to Drive + SHA-256 + safe unzip, 5 4K probe, 6 split (written once, then only checked), 7 encoding trial (3 candidates: CRF 18 default GOP / CRF 18 GOP 10 / CRF 14; size, projected GB, PSNR/SSIM vs lossless 1080p, sequential and seek read time at 16 × stride 10), 8 full conversion (`RUN_FULL`, `CHOSEN`, every 10 clips to Drive), 9 summary JSON.
  - Local check only: `py_compile` of module, tests and every notebook cell. **Nothing has been run with PyAV / FFmpeg yet.**
  - Not decided by you, chosen by me (change if wrong): `SPLIT_SEED = 0`; Drive folder `MyDrive/anyup3d/inter4k`; output folder per (size, encoder) `1080p_<candidate>`; all clips (train + val + test) are converted; Lanczos downscale; audio dropped.
- 2026-12-03 — Q&A round 1 answered (D-038): Q1 a–e all in this task (scope gains (e), against the recommendation to split it); Q2 `T07_training` / `fix/training-data-augmentation`; Q3 Inter4K train split, UCF top-10 kept; Q11 module `anyup/data/training/clip_dataset.py`. Added the Dataset section (Inter4K facts to verify, constraints 1–7) and the 60 fps stride test. Q11's "git pull the branch" recorded as fetch + checkout (CLAUDE.md branch rule). Still open: Q4–Q10, Q12, Q13; run order (constraint 6); 1080p vs 720p copy.
- 2026-12-03 — **Renumbered at the merge with `origin/main`** (Muaaz had already used T06_training for A4 crop-as-target, D-035–D-037 and S21): this task T06_training → **T07_training** (Monzir's choice), files `T07_training_data_and_augmentation.md` / `T07a_training_briefing.md`; D-035/D-036 → **D-038/D-039**; S21/S22 → **S22/S23**. Same renames in `video_probe.py`, `test_video_probe.py`, `inter4k_prepare.ipynb` (comments / title only). Branch name unchanged. Noted for later (not changed): Muaaz's D-036 run plan has R1 (T01 Step 6, λ tuning) on UCF-101 and R2 = new high-res data; this task drops UCF for training.
- 2026-12-03 — Colab run 1, Cell 4 failed: `tinyurl.com/inter4KUHD` redirects to a Google Drive viewer page (`drive.google.com/file/d/1YNdzhk0mxFln9_2MetHF1cJIsoeVCskh`), so curl saved 83 KB of HTML, not the zip (the is-zip check caught it). Fix in `inter4k_prepare.ipynb`: Cell 1 installs `gdown`; Cell 3 adds `GDRIVE_ID` and a `MANUAL_ZIP` fallback (a Drive shortcut, if gdown hits Drive's download quota); Cell 4 removes a stale non-zip `.part`, downloads with `gdown` (resume on), and keeps the is-zip check. Cell 2 (tests) result not reported yet.

- 2026-12-05 — **Notebook simplified (Monzir, D-040):** `inter4k_prepare.ipynb` now = repo/deps → config → download (unchanged) → convert all clips to 1080p 30 fps, CRF 18 `slow` → load check of every clip from Drive (`load_check.csv`). Removed: tests cell, 4K probe, split, encoding trial, summary cell. Output folder `MyDrive/anyup3d/inter4k/1080p_30fps/`. `ffmpeg_downscale_cmd(..., fps=)` added + 2 tests; local pytest 19 passed; local run of Cells 4–5 on 3 synthetic 60 fps clips: 120 → 60 frames, 30 fps, resume skips done clips. Colab run pending. Split (Q14) not written by the notebook any more.
- 2026-12-05 — Colab run: all 1000 clips failed with `TypeError: ... unexpected keyword argument 'fps'`. Cause: the `fps=` change was never pushed (branch `fix/training-data-augmentation` does not exist on GitHub; only `main` at `70edb9d`), so Colab ran old code. The 1000 failures were written to `1080p_30fps/manifest.json`, so a rerun would have skipped them. Fix in Cell 4: (1) stop before converting if `ffmpeg_downscale_cmd` has no `fps` option (clear message); (2) failed clips are retried on every run (`ck.failed` cleared). Tested locally: the guard fires on old code; a manifest with 3 failures → all 3 converted, `failed` empty after.
- 2026-12-06 — **GPU option + parallel jobs (Monzir, D-041).** Cell 2: `USE_GPU = "auto"`, `N_WORKERS = None`. Cell 4: GPU mode picked on a real test clip (`full_lanczos` → `full` → `encode` → CPU), `ThreadPoolExecutor` with `N_WORKERS` ffmpeg jobs, per-clip GPU → CPU retry, `encoder` + `gpu_error` per clip in the manifest, GPU memory printed every batch. Module: `GPU_MODES`, `ffmpeg_downscale_cmd(gpu=)`; pytest 19 passed (GPU command flags unit-tested only). Local run on 5 synthetic 60 fps clips: no GPU → CPU, 6 jobs, 5/5 ok (60 frames, 30 fps); fake `nvidia-smi` → all 3 GPU modes fail cleanly → CPU, 5/5 ok. **Untested:** the real GPU path (no NVIDIA GPU here) and the per-clip GPU → CPU retry; first Colab T4 run checks them.
- 2026-12-06 — **Step 1 done.** Monzir reports the conversion and the load check from Drive work fully. Numbers (clip count, GPU mode used, total GB, `load_check.csv` summary) not pasted; they are on Drive in `inter4k/1080p_30fps/` (`manifest.json`, `load_check.csv`). Task file Design / Steps / Q14 / Q18 / Q21 / constraint 3 updated in place to what was really built. Task stays in progress: loader a–d next.
- 2026-12-06 — **Colab T4 results (step 1).** Conversion: GPU mode `full_lanczos` chosen (test clip 10.4 s, 8.1 MB), 3 parallel jobs, 2 CPU cores; 260 clips were already on Drive from an earlier CPU run (libx264 CRF 18), 740 converted on the GPU (NVENC `-cq 18`) in 15.6 min (≈ 1.3 s per clip); 0 failed, 0 GPU → CPU fallbacks; **1000 clips, 9.7 GB** on Drive. GPU memory used 453–1589 MB of 15,360 (estimate was 1–1.5 GB for 3 jobs). Load check from Drive: **1000/1000 ok, 150 frames each, 30.0 fps, 1920×1080**, 2960 s total (≈ 3.0 s per clip for a full 150-frame PyAV decode on 2 CPU cores, first 100 slower: 3.9 s). S22 partly checked. **For the loader:** a full decode from Drive at ≈ 3 s per clip is far too slow for training as is → loader throughput (Q13) must be measured; candidates: copy the 9.7 GB to local disk first, decode only the needed span, more workers.
- 2026-12-06 — **Loader Q&A answered** (Q4–Q10, Q12, Q13, D-042). Big change in Q8: no stride sampling; every video is cut into consecutive 16-frame chunks at `data_fps` (default 30), leftover dropped, chunks shuffled across videos. Colour jitter dropped (Q6). New: training copies the 1080p folder (9.7 GB) from Drive to local disk first (loading speed answer). Q13 Colab check skipped → **S24**. Branch → `main` (notebook `REPO_BRANCH = "main"`). Open: Q16 regression check (see Design).
- 2026-12-06 — **Step 3 (loader) done (D-043).** Q16 dropped (Monzir: delete the old loader, no comparison). New `anyup/data/training/clip_dataset.py` + `tests/test_clip_dataset.py` (11 tests: fps indices, leftover dropped, chunk k = frames 16k…16k+15 exactly vs a direct resize, 15 fps halves frames, same crop + flip on all 16 frames and both flips occur, `aug_flip` off, bad chunk reported not padded, unreadable video skipped, split deterministic + disjoint, seeded shuffle, 2-worker determinism). Found and fixed locally: the worker-seed function was nested and could not be pickled under forkserver (Python 3.14 default) → moved to module level. `Train_3D_full.ipynb` cells 3, 9, 13 changed (see Design step 3). Old `sample_clip_indices` / `assemble_clip` and their 5 tests deleted. Local run of cells 3 + 9 + the cell-13 fetch on 10 synthetic 320×180 30 fps clips: 10 copied, re-run copies 0; split 8/1/1 saved; batch (2, 16, 3, 256, 256); 40 steps fetch 80 chunks and wrap one epoch; val = 9 chunks in order. pytest 60 passed (4 files). **Not checked:** a real Colab training step and loader speed (S24). **Note:** validation now runs every val chunk (≈ 100 videos × 9 = 900 chunks vs 459 UCF clips before), so one validation takes about 2× as long (est. ≈ 13 min instead of 6.4, plus slower 1080p decode).
- 2026-12-17 — **Status update (D-057, docs only).** What happened to this task's code since it closed:
  - Monzir's T15 uses this loader (`InterChunkDataset`) for the crop-as-target training, with new options that are off by default (`student_T`, `windows`, `guide_aug`, `item_seed`, DDP shards), so `Train_3D_full.ipynb` gets the same items. Loader workers now start by `forkserver` (D-049; fixes a hang in the tests when the main process had decoded a video before forking). View size there is 448 (`source_size`), not 256.
  - **S24 partly checked:** in the T15 Kaggle run (2 × T4, 2 workers per GPU, 1080p Inter4K from a Kaggle Dataset, 3000 steps) the mean data wait was 0.01 s against 7.77 s per step (one 40 s pause near step 1800). A `Train_3D_full.ipynb` step on Colab is still unchecked.
  - Q14 (split) is done in code (see Q14).
  - Still open from this task: colour jitter on the training data (dropped in Q6) is now the P2 follow-up "photometric augmentation"; the short time span of a T = 4 window at 30 fps (0.13 s) is issue B5 in `docs/issues & improvements/training_pipeline_issues_v2.md`.
