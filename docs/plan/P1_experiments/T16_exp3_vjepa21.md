# T16 — Exp 3 on a Dense Video Backbone (V-JEPA 2.1)

| Field | Value |
|---|---|
| Task ID | T16 |
| Plan | P1 Experiments (`plan.md`), addendum |
| Branch | `training_notebook` |
| Status | in progress (waiting for the Kaggle run) |
| Depends on | T13 (Exp 3 settings), T15 (step-3000 checkpoint) |
| Blocks | Choice of the training backbone for the next AnyUp3D run |

## Goal

Run Exp 3 on a video encoder whose frozen features are good at segmentation, to see whether the low Exp 3 scores come from VideoMAE or from AnyUp3D.

## Scope

- In scope: a `vjepa21` backbone adapter with a test; `vjepa21` in `experiments/exp3_label_propagation.ipynb`; a first run on 5 clips on Kaggle.
- Added 2026-12-14 (D-053): run at the paper's input size and matching settings, and upsample beyond the backbone's grid (`experiments/exp3_vjepa_upsampling.ipynb`).
- Out of scope: training AnyUp3D on V-JEPA 2.1 features.

## Q&A (decisions agreed before implementation)

| # | Question | Answer |
|---|---|---|
| 1 | Which kind of backbone | Monzir: one that is **originally for videos** (so not DINOv2). |
| 2 | Which one and which size | **V-JEPA 2.1 ViT-L** (option a). ViT-B is the lighter fallback (`VJEPA_VARIANT`). |
| 3 | First run | 5 clips, bilinear / AnyUp 2D / AnyUp3D step 3000. |
| 4 | Our bilinear (0.585) is below the paper (0.687): what next? | Monzir: give JEPA its best input resolution, then upsample **beyond** its own grid and compare the upsamplers there. |
| 5 | Order and AnyUp3D frames per call | Monzir: OK as proposed: JEPA alone on 30 clips first, then the three upsamplers on 5 clips, AnyUp3D with 4 feature frames per call. Use both Kaggle GPUs if it helps memory. |

Chosen by the assistant, open to change: input 448² → 28² tokens and grid 112², as the VideoMAE run, so only the backbone changes; 16 frames per call; the 5 clips of T11 (blackswan, dog, bmx-trees, drift-chicane, parkour).

## Design

- `anyup/backbones.py`, `VJEPA21Adapter`: official encoder code at commit `204698b4`, `ema_encoder` weights, strict load. 16 frames → 8 feature frames, (8, 1024, 28, 28) at 448.
- Notebook: AnyUp3D gets the 2:1 guide for both tubelet-2 backbones. Each chunk's upsampled features wait on the CPU (same values, less GPU memory). Peak memory is printed per clip and method.

**GPU memory estimate (T4, 14.56 GiB):** about 8.5 GiB at the peak = AnyUp3D's feature encoder 6.1 (two buffers of 128 · 1024 · 8 · 28² floats) + encoder weights 1.1 + attention mask 0.6 + the rest. The same formula gives about 6 GiB for T11's DINOv2 case (measured 6.5). OOM risk: low.

## Tests / Regression Checks

- `tests/test_vjepa21_adapter.py` (fake encoder): shapes, (t, h, w) token order, every frame covered with padding, wrong input refused. Run by Cell 1 of the notebook.

## Done When

- The 5-clip run is done and read: are bilinear and AnyUp 2D good on this backbone, and where is AnyUp3D?

## Implementation Log

- **2026-12-14, adapter and notebook written (D-052).** Found while reading the official code:
  - the official `torch.hub` loader points at `http://localhost:8300` on `main`, so `pretrained=True` would fail; the adapter downloads from the README's address instead;
  - the ViT-L file is 5.15 GB because it also holds the optimizer, the student encoder and the predictor.
  - **Checked without torch** (not installed here, Monzir's choice): checkpoint index read over HTTP: plain tensors only (safe `weights_only` load), 302 encoder tensors, 304.7 M parameters, names and shapes of the non-block parts and block 0 as in the official ViT-L; `sdp_kernel` still exists in Kaggle's torch 2.11; all code parses.
  - **Not run:** the adapter, its test and the notebook with this backbone. First run is on Kaggle.
- **Skipped:** the test of centred features in the propagation → S26.
- **2026-12-14, first Kaggle run at 448² → 112² (5 clips, pasted by Monzir):** J&F bilinear 0.5852 / AnyUp 2D 0.6966 / AnyUp3D step 3000 0.4739.
- **2026-12-14, paper read directly:** ViT-L distilled 68.7 (arXiv 2603.14482, text). Protocol: short side 480, 15 context frames, circle of 12, top-5, τ 0.2. Frame feeding not stated. Our run differed in input size (784 vs about 1,600 tokens, squashed), matching settings and clips.
- **2026-12-14, 480p notebook written (D-053), not run yet:**
  - `davis.propagate_labels_local`: circular window, soft labels upsampled to full size, only the context frames on the GPU, query tiles shared by two GPUs. `propagate_labels` unchanged.
  - `anyup/exp3_highres.py`: per-clip input size (854-wide clips: 480×864 → 30×54 → 120×216; rounded up, as the DINOv3 notebook the paper follows), upsampling 4 feature frames per call, 2:1 guide, mask cache freed per clip.
  - `VJEPA21Adapter`: `temporal_mode="per_frame"` (image path of the encoder), because the paper doesn't say how frames are fed. Stage 1 runs both ways.
  - `tests/test_exp3_highres.py` (dense reference after the DINOv3 notebook, two devices = one device, real AnyUp3D path with random weights) and a per-frame test. Cell 1 runs them; Cell 3 runs each heavy step once and prints its peak memory before the long loops.
  - Memory estimate: AnyUp3D ≈ 7.5 GiB alone on GPU 1; backbone and matching below that on GPU 0.
  - Checked here: syntax only (no torch on this machine).
