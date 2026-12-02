# T13 — Apply the Diagnosis to Exp 3, Move the Diagnostics, Update the Docs

| Field | Value |
|---|---|
| Task ID | T13 |
| Plan | P1 Experiments (`plan.md`), addendum (wrap-up of T11 / T12) |
| Branch | `experiments-in-action-test` |
| Status | in progress (waiting for the commit and the HTML rebuild) |
| Depends on | T11, T12 (`docs/experiments/exp3_debug_findings.md`), T09 (docs generator) |
| Blocks | P2 (the new checkpoint is tested with this Exp 3) |

## Goal

Make the main Exp 3 notebook use what T11 / T12 found (448 input, 112² grid, AnyUp3D 8 frames per call, VideoMAE guide 2:1). Move the debug notebooks out of `experiments/`, close T10–T12, and bring `experiments.html` up to date.

## Scope

- In scope:
  - `experiments/exp3_label_propagation.ipynb`: two backbones, VideoMAE and Swin-T, run one after the other at the T11 / T12 settings.
  - `anyup/davis.py`: `propagate_labels(..., q_chunk=None)`, a query-chunked path. It is needed because at 112² the full affinity (≈ 2 × 4.4 GB) does not fit next to the clip features on a T4.
  - `experiments/diagnostics/`: the five T11 / T12 notebooks.
  - Docs: `doc_content.py` (Exp 3 entry, Diagnostics section, honest results notes for Exp 0–2), `build_docs.py` (per-backbone Exp 3 results, Diagnostics section), `exp3_debug_findings.md`, `project_context.md`, `plan.md`.
  - Close-out of T10 (Monzir tested the visuals) and T11 (isolation runs skipped → S20).
- Out of scope: Exp 2 (unchanged, Q&A 3); DINOv2 in Exp 3; the AnyUp3D mask fix (Problem 3); running the new Exp 3 on Colab (after P2 or when Monzir wants it).

## Q&A (decisions agreed before implementation)

| # | Question | Answer |
|---|---|---|
| 1 | Backbone of the main Exp 3 | **"make a multibackbone setup, for now its only video mae and swin one by one"** → `BACKBONES = ["videomae", "swin_t"]`, each into its own run folder. |
| 2 | Propagation grid | **112²** (T12 setting; AnyUp3D 8 per call fits a T4). |
| 3 | Exp 2 | **Unchanged** (VideoMAE 224, guide 224²). |
| 4 | Folder for the debug notebooks | **`experiments/diagnostics/`**. |
| 5 | Swin-T input (Monzir: "the resolutions and the frames we agreed on") | **448** (T11 Test D; 14² tokens), 8 frames per call, Kinetics norm. _My reading of the agreed setting._ |
| 6 | VideoMAE settings | **448** (28² tokens, interpolated position table), 16 frames → 8 feature frames per AnyUp3D call, guide 2:1, labels held for frames 2k and 2k+1, context 6 feature frames (all as in T12). |
| 7 | T10 / T11 / T12 | **Close all three** ("I tested the visuals and they are working"). T11 isolation runs not run → S20. |

## Design

- Cell 2: `BACKBONES`, `BB_SPECS` (input, chunk = AnyUp3D frames per call, n_last), `PROP_SIZE 112`, `Q_CHUNK 1024` (AnyUp3D), `Q_CHUNK_PROP 1024` (propagation), `VIZ_BACKBONE`; outputs to `results/T13/exp3/<RUN_NAME>/`, `RUN_NAME` per backbone.
- Cell 3: `RUN` (run names / folders per backbone, also used by Cell 6 on its own), `load_backbone`, `anyup3d_guide_2to1` (VideoMAE + AnyUp3D, as T12 `up3d_vmae`), `upsample`.
- Cell 4: per backbone: load, run every clip, check `frame_index` (Swin-T: every frame; VideoMAE: 0, 2, 4, …), propagate in query blocks, write PNGs (VideoMAE: hold), score, free the backbone.
- Cell 5: per backbone: summary, paired stats, `exp3_<backbone>_per_item.csv` / `_summary.json`, `masks.zip`; one J&F line per backbone.
- Cell 6: unchanged except for `VIZ_BACKBONE` (run folder, CSV name, title).
- Docs: Exp 3 results render one block per backbone file (`results_sets`); a Diagnostics section (T11 / T12 tables, findings, notebook list, "applied to Exp 3" callout).

## Tests / Regression Checks

- `tests/test_davis.py`: `q_chunk` ∈ {1, 7, 37, 96, 1000} gives the same labels as `q_chunk=None`.
- Exp 3 notebook at the old settings (Swin-T 224, stub backbone) vs the old notebook (git HEAD): same per-clip J, F, J&F, with and without `Q_CHUNK_PROP`.
- Exp 3 at the new settings: local CPU dry run, real HF VideoMAE code (random weights) at 448 + stub Swin-T, visuals on.
- `build_docs.py`: all build checks pass.

## Done When

- The changes are committed and `experiments.html` is rebuilt at that commit (clean, no dirty banner).

## Implementation Log

- **Q&A** (answers above; Q&A 5 is my reading of "the resolutions and the frames we agreed on").
- **`anyup/davis.py`**: `propagate_labels(..., q_chunk=None)`: per query block, top-k of the block's affinity, softmax over the top-k values, weighted labels (= T11 / T12 `propagate_e`). `None` keeps the old path. `tests/test_davis.py`: 5 new cases; **24 passed** with `test_videomae_pos.py` (local CPU).
- **Exp 3 notebook** (cells 0, 2–5 rewritten, Cell 6 targeted edits; 7 cells as before; outputs cleared). Sources: scratchpad `t13/exp3_cells.py`.
  - Regression (scratchpad `t13/harness_exp3.py`, stub Swin-T, real AnyUp2D, AnyUp3D random weights, 2 synthetic clips, old settings: 224, chunk 8, grid 16, no `q_chunk`): old notebook vs new notebook **0 of 6 rows differ** (J, F, J&F exact), also with `Q_CHUNK_PROP = 7`.
  - New settings (real HF VideoMAE code at 448, random weights; stub Swin-T 448; grid 24 locally): both backbones end to end; VideoMAE 19 frames → 10 feature frames, `frame_index` check True for both; per-backbone CSV / JSON / `masks.zip`; Cell 6 on the VideoMAE run writes the stills, 2 MP4 + GIF. Numbers mean nothing (random weights).
  - Not verified: T4 memory and time of the real run. Estimate: VideoMAE AnyUp3D ≈ 8 GiB (T12 `v448_3d`), Swin-T 8 per call ≈ 10 GiB with the parkour features (T12 `t8`), propagation ≈ 0.4 GB per block.
- **Diagnostics moved** to `experiments/diagnostics/` (`git mv` for the four tracked notebooks; `exp3_video_mae_hr.ipynb` was untracked). The T11 / T12 logs keep the old paths as history.
- **Docs**: `exp3_debug_findings.md` (new paths, "Applied (T13)" note); `doc_content.py` (Exp 3 entry rewritten for the two backbones; Diagnostics section; overview; results notes: Exp 0 measured on a T4, Exp 1 table = T4 test profile, Exp 2 table = 2-clip smoke run with the T05 30-clip numbers quoted, Exp 3 = pending with the T05 numbers quoted); `build_docs.py` (`render_exp3_sets`, `render_diagnostics`, nav item, `.callout` style, `results_note`). Found while checking the page: `docs/experiments/results/exp3_summary.json` is a 2-clip smoke run, not the T05 30-clip run, so it is no longer shown (the file stays in the repo).
  - Preview build (`--allow-dirty`, pinned to `98e6e6d`): all checks PASS (cells 7/7/6/6, 63/63 helper links). Looked at the Diagnostics and Exp 3 Results sections in a browser.
- **Closed:** T10 (done), T11 (done, S20), T12 (done, earlier).
- **Waiting:** Monzir commits; then `python docs/experiments/build_docs.py` (clean) and commit `experiments.html`.
