# T19 — Final Notebook A: VideoMAE ViT-L Label Propagation

| Field | Value |
|---|---|
| Task ID | T19 |
| Plan | P3 New Benchmarks (`plan.md`) |
| Branch | `new-experiments` |
| Status | blocked (waits for the new AnyUp3D checkpoint; quick test open) |
| Depends on | T18 |
| Blocks | — |

## Goal

Final notebook for benchmark A: the paper's setup on the full test set, with and without AnyUp.

## Scope

- In scope: `experiments/benchA_label_propagation.ipynb`, the runner, resuming over several Kaggle sessions, result tables.
- Out of scope: the long runs (after the new AnyUp3D training), training itself.

## Q&A (decisions agreed before implementation)

| # | Question | Answer |
|---|---|---|
| 1 | When | Monzir (2026-12-20): write the notebook now, close, come back after AnyUp is trained on these backbones. |
| 2 | Upsampling factor | Monzir (2026-12-19): 4× (D-068). |
| 3 | GPU | Monzir (2026-12-19): T4 for everything (D-066). |

Open questions are in `next_steps.md`.

## Design

- Runs inside the notebook: `evaluate_clip` per clip (`rvm_label_prop.py`), which replaces the body of `evaluate`; the sums are done by `summarize`.
- The backbone runs once per clip and is shared by the methods (`cache`).
- CPU memory: features are filled and normalized in place. The longest VIP clip (154 frames) needs 14.5 GB; two copies, as before, would not fit in 31 GB.
- JHMDB runs with both joint sizes (0.5 and 2 cells). The fp16 search is off (`SHORTLIST`), with `none_fp16` to test it.
- GPU memory as measured in T18: 4.3 and 6.6 GiB.

- One JSON file per clip and method (`anyup/benchmarks/results.py`). Earlier output added as a Kaggle input is continued, but only if factor and matching settings are equal.
- AnyUp3D rows carry the checkpoint's file name, so a new checkpoint adds a row and nothing else is computed again.
- Tables: official metric over the clips every method has, plus per-clip comparisons with none, bilinear and AnyUp 2D.

## Tests / Regression Checks

`tests/test_benchmarks.py` (CPU): features from the cache = features from the model; test-set metrics add up from saved clips.

## Done When

- Quick test passes; full tables for none, bilinear, AnyUp 2D and the new AnyUp3D on all three sets.

## Implementation Log

- **2026-12-20:** notebook and runner written. **Not run.** Checked here: syntax, undefined names, and `results.py` in a real run. PyTorch is not installed on this machine, so the new tests have not run either. Default is the quick test (`MAX_CLIPS = 2`).
