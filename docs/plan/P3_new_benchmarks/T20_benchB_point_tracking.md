# T20 — Final Notebook B: CogVideoX-2B Point Tracking

| Field | Value |
|---|---|
| Task ID | T20 |
| Plan | P3 New Benchmarks (`plan.md`) |
| Branch | `new-experiments` |
| Status | blocked (waits for the new AnyUp3D checkpoint; quick test and diagnosis open) |
| Depends on | T18 |
| Blocks | — |

## Goal

Final notebook for benchmark B: the paper's setup on the full test set, with and without AnyUp.

## Scope

- In scope: `experiments/benchB_point_tracking.ipynb`, the runner, resuming over several Kaggle sessions, result tables.
- Out of scope: the long runs (after the new AnyUp3D training), training itself.

## Q&A (decisions agreed before implementation)

| # | Question | Answer |
|---|---|---|
| 1 | When | Monzir (2026-12-20): write the notebook now, close, come back after AnyUp is trained on these backbones. |
| 2 | Upsampling factor | Monzir (2026-12-19): 4× (D-072). |
| 3 | GPU | Monzir (2026-12-19): T4 for everything (D-070). |

Open questions are in `next_steps.md`.

## Design

- Runner `anyup/benchmarks/run_b.py`, in DiffTrack's environment. `run_official` can now run chosen videos: the random state before each video is saved and restored, because the official script uses one generator for all 30 videos.
- Descriptors are dropped after each video (0.5–1.8 GB on the CPU).
- GPU memory, estimated: the matching (2.2 GiB, measured) now runs while the video model stays on GPU 0 (about 4 GiB), together about 6 GiB, below the measured peak of 6.6 GiB. AnyUp on GPU 1 as before (5.1 GiB).

- One JSON file per clip and method (`anyup/benchmarks/results.py`). Earlier output added as a Kaggle input is continued, but only if factor and matching settings are equal.
- AnyUp3D rows carry the checkpoint's file name, so a new checkpoint adds a row and nothing else is computed again.
- Tables: official metric over the clips every method has, plus per-clip comparisons with none, bilinear and AnyUp 2D.

## Tests / Regression Checks

`tests/test_benchmarks.py` (CPU): a resumed run gets the same random numbers as one long run (with a small stand-in for the official script).

## Done When

- Quick test passes; the full set without AnyUp is compared with 46.3; the AnyUp drop is explained (`next_steps.md`).

## Implementation Log

- **2026-12-20:** notebook and runner written. **Not run.** Checked here: syntax, undefined names, and `results.py` in a real run. PyTorch is not installed on this machine, so the new tests have not run either. Default is the quick test (`MAX_CLIPS = 2`).
