# T21 — Final Notebook C: 4DS Depth on ScanNet

| Field | Value |
|---|---|
| Task ID | T21 |
| Plan | P3 New Benchmarks (`plan.md`) |
| Branch | `new-experiments` |
| Status | blocked (needs the ScanNet validation scenes and the new AnyUp3D checkpoint) |
| Depends on | T18 |
| Blocks | — |

## Goal

Final notebook for benchmark C: the paper's setup on the full test set, with and without AnyUp.

## Scope

- In scope: `experiments/benchC_scannet_depth.ipynb`, the runner, resuming over several Kaggle sessions, result tables.
- Out of scope: the long runs (after the new AnyUp3D training), training itself.

## Q&A (decisions agreed before implementation)

| # | Question | Answer |
|---|---|---|
| 1 | When | Monzir (2026-12-20): write the notebook now, close, come back after AnyUp is trained on these backbones. |
| 2 | Upsampling factor | Monzir (2026-12-19): 4× (D-072). |
| 3 | GPU | Monzir (2026-12-19): T4 for everything (D-070). |

Open questions are in `next_steps.md`.

## Design

- `anyup/benchmarks/prepare_scannet.py` cuts the ScanNet download to 16 frames per validation scene (numpy and pillow only). It reads the official layout, which MMDetection3D uses too.
- Runner `anyup/benchmarks/run_c.py`: encode (JAX) → upsample (PyTorch) → readout (JAX), in rounds of 20 scenes to limit disk use.
- JAX runs on the GPU here; on the CPU the readout takes 75 s per clip and method. Readout at 4×: 2.4 GiB, estimated (approved in T18 Q12).
- Every round checks on one clip that the split model still equals the official model.

- One JSON file per clip and method (`anyup/benchmarks/results.py`). Earlier output added as a Kaggle input is continued, but only if factor and matching settings are equal.
- AnyUp3D rows carry the checkpoint's file name, so a new checkpoint adds a row and nothing else is computed again.
- Tables: official metric over the clips every method has, plus per-clip comparisons with none, bilinear and AnyUp 2D.

## Tests / Regression Checks

`tests/test_benchmarks.py` (CPU): ScanNet `.sens` reader and AbsRel (from T18).

## Done When

- Quick test passes on real scenes; all 312 scenes without AnyUp are compared with 1.21; AnyUp rows are filled.

## Implementation Log

- **2026-12-20:** notebook and runner written. **Not run.** Checked here: syntax, undefined names, and `results.py` in a real run. PyTorch is not installed on this machine, so the new tests have not run either. Default is the quick test (`MAX_CLIPS = 2`).
