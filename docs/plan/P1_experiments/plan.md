# P1 — Experiments: Big Picture Plan

## Where We Are

- **Project:** AnyUp3D extends AnyUp (2D, any-resolution feature upsampling) to video, adding temporal consistency through 3D/temporal components (`t_k=3`, windowed 3D cross-attention).
- **Status:** the M.Sc. thesis is accepted and closed. The aim now is the **strongest possible paper**. Venue and scope (one paper or several) are still to be decided with the supervisor.
- **Pre-publication plan:** about 6 weeks of technical work, then 2 weeks of writing and review. The approach is tiered: every milestone should leave the project in a publishable state.
- **Order of work:** (1) experiments, the current bottleneck → (2) training-pipeline fixes → (3) scaling data and backbones.

## Existing Experiments (thesis results, the baseline to reproduce)

_Naming (T08): the efficiency experiment is **Exp 0** (formerly Exp 4). In the T01–T07 task files and older notes, "Exp 4" means Exp 0._

| # | What it measures | Thesis result |
|---|---|---|
| Exp 1 | Spatial no-regression check: ADE20K linear-probe mIoU, DINOv2 single images (T=1), bilinear vs AnyUp2D vs AnyUp3D | see notebook results (Drive `exp1_results.json`) |
| (fidelity) | Cosine fidelity of upsampled features (source notebook unconfirmed, see Open Questions) | 0.9899 (step 250) → 0.9913 (step 6,000) |
| Exp 2 | Adjacent-frame temporal cosine similarity, 30 DAVIS-2017 clips, VideoMAE, AnyUp2D vs AnyUp3D | +0.081 improvement |
| Exp 3 | Video object segmentation via non-parametric label propagation (DAVIS-2017), zero-shot on Video Swin-T | Weighted J&F 0.266 → 0.347 (+0.081); 27/30 clips improved; the boundary gain (𝓕) is about 2× the region gain (𝓙) |
| Exp 0 | Efficiency (called Exp 4 in the thesis and in T01–T07) | 1,540,736 params (5.88 MB), +75.5% vs AnyUp2D; about 2.7× slower and about 10.5× more memory |

### Evaluation details to keep

- **Exp 3:** non-parametric label propagation (no trained head), following the Jabri et al. and DINO protocols. Settings: `TAU=0.07`, `TOP_K=7`, `N_LAST_FRAMES=6`.
- **Exp 3:** **exclude frame 0** from scoring. Use the **official DAVIS boundary metric** (dilation tolerance, `bound_th=0.008`), not exact pixel overlap. _(T04: now the official toolkit protocol, vendored in `anyup.metrics`: first **and** last frame dropped, per-object aggregation. The old Exp 3 code scored frame 0 and used erosion boundaries; on the same masks it gives J&F about +0.02 higher.)_
- **Exp 3:** low absolute J&F is expected. Frame it as a **lower bound**, not a weakness. Swin-T is a deliberate zero-shot universality test.
- A sign-test p-value is available (p ≈ 9.3×10⁻¹⁰ for a 30/30 result). **Check which result this refers to,** since Exp 3 reports 27/30.
- SAM 2 appears in the literature review as a key baseline but was never evaluated. Either address it or remove it.

## Issues Found in the Existing Experiments (from T01 review)

- Exp 1 ran with the `step500` checkpoint. **Must be re-run in Phase B.** It also used `window_t=3` (training used 4 _(correction 2026-11-15, S13: training never passed `window_t`, so it used the model default, `None` then 3; all the same at ≤ 4 tubelets)_), but that has no effect at T=1 (T06: `window_t` only enters the temporal attention mask; pytest confirms equal outputs).
- Exp 3 fed raw [0,1] guides; training uses ImageNet-normalized guides. **Re-run in Phase B with normalized guides; the J&F numbers may change.**
- AnyUp3D was trained on VideoMAE features only, so DINOv2 and Swin-T results are zero-shot.

## Issues for P2 (training pipeline), found during P1

- `anyup/data/video_dataset.py:40` falls back to `torchvision.io.read_video`, which was removed in torchvision 0.26 (Colab, found in T02). The fallback is dead code: if decord fails, training crashes with an `ImportError`. Fix in P2 (decord only, as in `anyup/video.py`, or another reader).
- `train_3d.py` does not match the checkpoints in use (found in T03): it builds `AnyUp()` with the default `window_t=3` (`train_3d.py:394`) and saves under `model_state_dict`, while the run_01/run_02 checkpoints come from `Train_3D_full.ipynb` (`window_t=4`, key `"anyup"`, pickled `TStage`). Decide in P2 which training entry point is canonical. _(Decided in T03_training, 2026-11-26, D-034: `Train_3D_full.ipynb` is canonical; `train_3d.py` retired to `trash can/`. Also, the notebook's `window_t=4` was never passed to the model before T02_training, D-033.)_

## Open Questions

_Not needed for T01/T02; parked for later._

- Which notebook produced the cosine fidelity numbers (0.9899 → 0.9913)? Likely `results/thesis/VideoMAE features visualization exp/` (250 / 6000 steps). Unconfirmed.
- Where is the Exp 4 (efficiency) notebook? It's not in the repo. _(T08: no such notebook exists; only the parameter count is in the VideoMAE viz notebook. Rebuilt as Exp 0, `experiments/exp0_efficiency.ipynb`.)_
- Canonical checkpoint: step6000 or step6500?
- Sign-test p-value (30/30) vs Exp 3's 27/30: which result does it belong to? _(T04: p ≈ 9.3×10⁻¹⁰ = 0.5³⁰ exactly, a one-sided sign test at 30/30. 27/30 gives one-sided 4.2×10⁻⁶ / two-sided 8.4×10⁻⁶. So it cannot be the Exp 3 result.)_
- Cosine fidelity (GAP definition) can't rank upsamplers: bilinear scores 1.000000, above AnyUp2D (0.99989) and AnyUp3D (0.99629) (T04). Keep it only as a sanity check, or replace it with a per-pixel variant?
- Chunk boundaries lower temporal cosine for every method, the raw VideoMAE features included (within 0.928 vs cross 0.880; AnyUp3D 0.993 vs 0.952, T04). Use T02 `overlap`, and report within / cross? _(T05: Exp 2 now uses backbone overlap 8 and reports within / cross. Mean drop raw 0.0015, bilinear 0.0054, AnyUp2D 0.0088, AnyUp3D 0.0324 (30/30 clips). AnyUp3D still gets hard-cut chunks; an upsampler-side overlap is a Phase B/C decision.)_
- SAM 2: evaluate it or remove it.

## The Problem to Fix

The experiments were built separately during the thesis. Backbone loading, model loading, data handling, and metrics may differ between notebooks. For a paper, a reviewer must be able to trust that every comparison is apples-to-apples and that the results are reproducible.

## Target State for the Experiments Part

### Phase A: Shared foundation (current step)

1. **Unified `BackboneLoader`** (task **T01**, see `T01_backbone_loader.md`): one entry point, one adapter per backbone, a standard output (`features`, `guide`, `meta`).
2. **Unified `Upsampler` wrapper:** AnyUp3D, AnyUp2D (per-frame), and simple baselines (bilinear, etc.) behind one call. This lets every experiment run any backbone × upsampler combination.
3. **Shared data utilities:** one DAVIS loader with consistent frame sampling, resolution and resizing, and annotation handling, reused by Exp 2 and Exp 3.
4. **Shared metrics module:** cosine fidelity, temporal consistency, and the official DAVIS J&F. Each is defined once. Compute cosines in float64 (or per pixel): one float32 cosine over a whole 768×112² frame gave 1.0034 for identical tensors (found in T03).
5. **Reproducibility:** fixed seeds, one config per run (backbone, checkpoint, sizes, frames, chunk size), and results saved to disk in a structured format (CSV or JSON per clip, plus a summary).

### Phase B: Re-verify the thesis results

- Re-run Exp 0–3 on the shared foundation and confirm the numbers match the thesis, or explain the differences. Expected differences: resize method (tensor vs PIL, Swin-T feature cos ≈ 0.993; measured in T01), Swin-T Kinetics input norm (cos ≈ 0.973), Exp 1 (ckpt step500→canonical, DINOv2 via timm wrapper instead of HF, seeded shuffle, T06), Exp 3 (normalized guide), and Exp 2/3 (all frames instead of 16-linspace / every-12th, decided in T02). So Exp 2/3 thesis numbers won't be reproduced exactly; the new numbers replace them. Also from T04: Exp 3 now uses the official J&F protocol (drop first + last frame, per-object aggregation, `_seg2bmap` boundaries; old metric ≈ +0.02 J&F on the same masks), and propagation runs in float32 (Exp 3 propagated float16-cached features). First T04 numbers: bilinear Swin-T J&F 0.127 (official, all frames, 56²) vs 0.266 in the thesis. Several changes are mixed in this gap and must be separated.
- **T05 new-protocol results (30 clips, step6500):** Exp 3 official J&F bilinear 0.1272 / AnyUp2D 0.1543 / **AnyUp3D 0.2308** (61 objects; per-clip AnyUp3D > bilinear 26/30, > AnyUp2D 27/30, Wilcoxon p2 2.1e-5 / 9.2e-6). Exp 2 temporal cosine raw 0.8795 / bilinear 0.9136 / AnyUp2D 0.9188 / **AnyUp3D 0.9694** (+0.0506 vs AnyUp2D, thesis +0.081; 30/30, p2 1.9e-9). Both refactored paths reproduce the old code exactly under `LEGACY=True`, so these gaps come from the protocol/preprocessing changes listed above. To look at in Phase B: the `drift-straight` collapse in Exp 3 (AnyUp3D J&F 0.033 vs bilinear 0.297).
- Resolve the open checkpoint question (step6500 vs step6000) and fix one canonical checkpoint for the paper.

### Phase C: Strengthen the experiments for publication

These are suggestions, to confirm with the supervisor and against the paper's scope.

- **Backbone generality:** report the main metrics across several backbones (VideoMAE, Video Swin-T, DINOv2 per-frame, plus more if cheap). With the shared loader, this should cost only extra adapters.
- **Baselines:** for every metric, compare against bilinear, AnyUp2D per-frame, and ideally at least one other published feature upsampler. Decide on SAM 2.
- **Statistics:** report per-clip results and paired tests (sign test / Wilcoxon) consistently across experiments, not only for one of them.
- **Ablations (if not already in the thesis):** temporal kernel size `t_k`, temporal window, and the number of frames at inference.
- **Efficiency:** measure all methods under the same settings (GPU, resolution, frames), and include the `q_chunk_size` trade-off.

## Guiding Principles

- Each phase should leave the project in a publishable state; don't start Phase C until A and B are solid.
- Keep the experiments simple and honest. No premature success claims; regression-check every refactor against the old outputs.
- Every compute-controlling line in the code carries a short comment that lists its dependent lines (see Coding Rules in `CLAUDE.md`).

## Immediate Next Step

**P1 is closed (2026-11-10).** All tasks T01–T09 are done. Open items moved to `docs/skipped_and_future_concerns.md`: A100 runs S02 (Exp 1 full), S03 (T03 224² regression), S07 (Exp 0); checkpoint choice S06; `drift-straight` collapse S08; thesis-gap separation S09; phase closure S10. The next phase (P2, training-pipeline fixes) will be planned in a new chat on a new branch; task IDs continue from T10. Documentation of the P1 experiments: `docs/experiments/experiments.html` (built by `docs/experiments/build_docs.py`). **Addendum T10** (branch `experiments-in-action-test`): presentation-grade visual cells for Exp 1–3 + `anyup/viz.py`; the docs generator now indexes `anyup.viz`. **Addenda T11–T13** (same branch): Exp 3 diagnosis (`docs/experiments/exp3_debug_findings.md`; notebooks in `experiments/diagnostics/`). Result: AnyUp3D's weakness is the backbone (trained on VideoMAE only) plus weak training; Exp 3 now runs VideoMAE 448 and Swin-T 448 at 112². **Next: P2, proper AnyUp3D training, target = clearly beat AnyUp2D on VideoMAE 448 → 112².** **Addendum T16** (branch `training_notebook`, 2026-12-15): Exp 3 label bug found and fixed (D-054, D-055: frame-0 labels at the cell centre; all earlier Exp 3 numbers superseded, S29); V-JEPA 2.1 ViT-L at 480p reproduces its paper (0.69). On it, AnyUp3D step 3000 is below AnyUp 2D on 26/28 clips. **New target: beat AnyUp 2D on V-JEPA 2.1 480p → 120×216 (`experiments/exp3_vjepa_upsampling.ipynb`).**

## Task Index

Task IDs are global across all plans (P2 continues from the last P1 number). Status: `todo` → `Q&A` → `in progress` → `done` (or `blocked`).

| ID | Task | Phase | Status | File |
|---|---|---|---|---|
| T01 | Unified `BackboneLoader` | A.1 | done | `T01_backbone_loader.md` |
| T02 | Video reader + chunked backbone runner (all frames, any res/fps) | A.1/A.3 | done | `T02_video_reader.md` |
| T03 | Unified `Upsampler` wrapper (incl. `window_t` default 4, ckpt loading) | A.2 | done (224² A100 run skipped → S03) | `T03_upsampler_wrapper.md` |
| T04 | Shared DAVIS utilities + metrics module (official J&F, temporal cosine, fidelity, mIoU, paired stats, results I/O) | A.3 + A.4 | done | `T04_davis_metrics.md` |
| T05 | Refactor Exp 2 + Exp 3 (DAVIS) onto shared backbones, upsamplers, DAVIS utils, metrics (+ `LEGACY` regression flag) | A.2+ | done | `T05_exp2_exp3_refactor.md` |
| T06 | Refactor Exp 1 (ADE20K linear probe) onto the shared modules | A.2+ | done (A100 run skipped → S02) | `T06_exp1_refactor.md` |
| T07 | Reproducibility audit (shared deterministic seeding, env/versions/git/ckpt hash in results) + LEGACY removal | A.5 | done | `T07_reproducibility.md` |
| T08 | Exp 0 efficiency notebook (params, time, memory; renamed from Exp 4) | B wrap-up | done (run 1 on a T4; A100 run skipped → S07) | `T08_exp0_efficiency.md` |
| T09 | Interactive HTML documentation of Exp 0–3 (pages, steps, code, helper links) | B wrap-up | done | `T09_experiments_html_docs.md` |
| T10 | Presentation-grade visual checks for Exp 1–3 (upgraded visual cells, `anyup/viz.py`, MP4/GIF) — P1 addendum | B wrap-up | done | `T10_visual_checks.md` |
| T11 | Exp 3 debug notebook: resolution ceiling, local window, DINOv2 swap, Swin-T 448 (find the shared bottleneck) — P1 addendum | B diagnostics | done (isolation runs skipped → S20) | `T11_exp3_debug.md` |
| T12 | AnyUp3D diagnosis at 448² → 112² (Problem 2): frames per call 1/2/8, `window_t=0`, VideoMAE 224 + 448 (guide 2:1); feature diagnostics + visuals — P1 addendum | B diagnostics | done (cause: backbone + weak training; next: P2 training) | `T12_anyup3d_diagnosis.md` |
| T13 | Apply T11/T12 to Exp 3 (VideoMAE 448 + Swin-T 448 → 112², AnyUp3D 8 per call, chunked propagation), move debug notebooks to `experiments/diagnostics/`, docs update — P1 addendum | B wrap-up | in progress (commit + HTML rebuild) | `T13_exp3_apply_diagnosis.md` |
| T16 | Exp 3 on a dense video backbone: V-JEPA 2.1 ViT-L adapter, 5-clip Kaggle run with the T15 step-3000 checkpoint — P1 addendum | B diagnostics | done (label bug fixed, D-055; V-JEPA reproduced; AnyUp3D step 3000 below AnyUp 2D; S27–S29) | `T16_exp3_vjepa21.md` |
