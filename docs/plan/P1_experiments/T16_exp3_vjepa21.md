# T16 — Exp 3 on a Dense Video Backbone (V-JEPA 2.1)

| Field | Value |
|---|---|
| Task ID | T16 |
| Plan | P1 Experiments (`plan.md`), addendum |
| Branch | `training_notebook` |
| Status | done (2026-12-15; V-JEPA 2.1 reproduced after the label fix; AnyUp3D step 3000 below AnyUp 2D; open items S27–S29) |
| Depends on | T13 (Exp 3 settings), T15 (step-3000 checkpoint) |
| Blocks | Choice of the training backbone for the next AnyUp3D run |

## Goal

Run Exp 3 on a video encoder whose frozen features are good at segmentation, to see whether the low Exp 3 scores come from VideoMAE or from AnyUp3D.

## Scope

- In scope: a `vjepa21` backbone adapter with a test; `vjepa21` in `experiments/exp3_label_propagation.ipynb`; a first run on 5 clips on Kaggle.
- Added 2026-12-14 (D-053): run at the paper's input size and matching settings, and upsample beyond the backbone's grid (`experiments/exp3_vjepa_upsampling.ipynb`).
- Added 2026-12-14 (D-054): diagnosis of the gap to the paper (`experiments/diagnostics/exp3_vjepa_diagnosis.ipynb`), no upsampler.
- Added 2026-12-15 (D-055): centre labels only; upsampling test on per-frame (`context_fullrate`) features, 2 clips then 30.
- Out of scope: training AnyUp3D on V-JEPA 2.1 features.

## Q&A (decisions agreed before implementation)

| # | Question | Answer |
|---|---|---|
| 1 | Which kind of backbone | Monzir: one that is **originally for videos** (so not DINOv2). |
| 2 | Which one and which size | **V-JEPA 2.1 ViT-L** (option a). ViT-B is the lighter fallback (`VJEPA_VARIANT`). |
| 3 | First run | 5 clips, bilinear / AnyUp 2D / AnyUp3D step 3000. |
| 4 | Our bilinear (0.585) is below the paper (0.687): what next? | Monzir: give JEPA its best input resolution, then upsample **beyond** its own grid and compare the upsamplers there. |
| 5 | Order and AnyUp3D frames per call | Monzir: OK as proposed: JEPA alone on 30 clips first, then the three upsamplers on 5 clips, AnyUp3D with 4 feature frames per call. Use both Kaggle GPUs if it helps memory. |
| 6 | Stage 1 is 0.10 below the paper: what next? | Monzir: diagnosis only, not the full experiment. Look for the published V-JEPA setup and copy it, to find where the problem comes from. |

Chosen by the assistant, open to change: input 448² → 28² tokens and grid 112², as the VideoMAE run, so only the backbone changes; 16 frames per call; the 5 clips of T11 (blackswan, dog, bmx-trees, drift-chicane, parkour).

## Design

- `anyup/backbones.py`, `VJEPA21Adapter`: official encoder code at commit `204698b4`, `ema_encoder` weights, strict load. 16 frames → 8 feature frames, (8, 1024, 28, 28) at 448.
- Notebook: AnyUp3D gets the 2:1 guide for both tubelet-2 backbones. Each chunk's upsampled features wait on the CPU (same values, less GPU memory). Peak memory is printed per clip and method.

**GPU memory estimate (T4, 14.56 GiB):** about 8.5 GiB at the peak = AnyUp3D's feature encoder 6.1 (two buffers of 128 · 1024 · 8 · 28² floats) + encoder weights 1.1 + attention mask 0.6 + the rest. The same formula gives about 6 GiB for T11's DINOv2 case (measured 6.5). OOM risk: low.

## Tests / Regression Checks

- `tests/test_vjepa21_adapter.py` (fake encoder): shapes, (t, h, w) token order, every frame covered with padding, wrong input refused. Run by Cell 1 of the notebook.

## Done When

- The 5-clip run is done and read: are bilinear and AnyUp 2D good on this backbone, and where is AnyUp3D? **Done** (30-clip run, 28 clips complete, 2026-12-15).
- Added (D-054): the gap to the paper is explained. **Done**: our label bug; V-JEPA 2.1 reproduced (0.684–0.693 vs 0.687).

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
- **2026-12-14, 480p Kaggle run (T4 x2, step 3000, sha `b9690bfb`; pasted by Monzir):** the new code ran; peaks: backbone 2.1 GiB, AnyUp3D 6.5 GiB (estimated 7.5), matching 3.2 / 2.1 GiB.
  - Stage 1, 30 clips: per frame **0.5844**, 16-frame clips **0.5413** (paper 0.687). **Not reproduced**, cause unknown.
  - Stage 2, 5 clips: per frame 0.6961 / clip 0.6306 / bilinear 0.6353 / AnyUp 2D **0.7428** / AnyUp3D 0.6748.
  - AnyUp3D vs bilinear +0.040 (4/5 clips), vs AnyUp 2D -0.068 (0/5 clips). At 448² it was 0.11 below bilinear; input size, matching and frames per call all changed, so the reason is not isolated.
  - The upsamplers used clip-mode features, the weaker mode. AnyUp3D is below JEPA alone per frame (0.675 vs 0.696).
  - Proposed, not approved: a backbone with a known score (DINOv2) through the same matching on 30 clips, to separate a matching problem from a V-JEPA feature problem.
- **2026-12-14, published setup searched:**
  - V-JEPA 2.1 paper, appendix C.3: one-hot labels per patch, frame 0 + past frames, weighted k-NN in a neighbourhood, 480 px; sweep over context {4, 7, 10, 15}, size {12, 24, 36}, square / circle, top-k {3, 5, 10}, τ {0.01, 0.1, 0.2, 0.7}. Frame feeding not stated. The DAVIS code is not in `facebookresearch/vjepa2` (issue 145 asks for the downstream code, no official answer).
  - Features: C.2 (segmentation probe) uses the last block after LayerNorm, as our adapter.
  - DINOv3 paper (D.5, Tables 5 and 14), same protocol: DINOv2 ViT-g at 420 px 63.9, DINOv3 ViT-S at 960 px 72.7. Used as controls.
- **2026-12-14, bug found in our label propagation (D-054):** `_label_maps_frame0` uses `cv2.INTER_NEAREST`, which reads the top-left pixel of each cell; the published code reads the centre (`nearest-exact`). Masks are shifted by half a cell (8 px at 30×54, 2 px at 120×216). Checked with numpy + OpenCV on synthetic ellipses, perfect matching at 30×54: IoU 0.778 vs 0.896 for a 100 px object. Effect on the real J&F: not measured yet.
- **2026-12-14, diagnosis notebook written, not run:** `anyup/exp3_diagnosis.py`, `tests/test_exp3_diagnosis.py`, `experiments/diagnostics/exp3_vjepa_diagnosis.ipynb`; `davis._label_maps_frame0` / `propagate_labels_local` get an option for the centre (default unchanged, so older results reproduce). Checked here: syntax and undefined names only (no torch).
  - GPU memory (estimates): DINOv2 ViT-g ≈ 6 GiB per GPU, V-JEPA ≈ 2–3 GiB. OOM risk low.
- **2026-12-15, first Kaggle try stopped in Cell 1 (tests):** the pytest report was not in the paste. One certain cause found by reading: `test_all_runs_and_scoring` expected 11 fixed runs, the code has 12. The test now compares the run names. Cell 1 now prints the pytest report and puts the failed lines in the error. Tests not run again yet.
- **2026-12-15, diagnosis run, Q1 control (one line pasted by Monzir):** `dinov2_g_420` J&F **0.6327** with centre labels, **0.5636** with the old (corner) labels; published 0.639 (DINOv3 paper, Table 5). Our matching reproduces the published number within 0.006, so the propagation protocol is right; the corner-label bug (D-054) costs 0.069 J&F at a 30-wide grid. Other results of the run (dinov3_s_960, V-JEPA runs, Q2–Q5) not pasted yet.
- **2026-12-15, diagnosis run complete (Kaggle T4 x2, `22a93a1`, 30 clips, 44 tests passed; output in the notebook):**
  - Check: `image_oldlabels` 0.5844 and `clip_oldlabels` 0.5413 reproduce the 2026-12-14 run exactly.
  - Q1: dinov3_s_960 0.7117 (published 0.727, −0.015); dinov2_g_420 0.6327 (published 0.639, −0.006). Our matching and scoring are right.
  - Q2, cost of the corner labels (D-054): ceiling 0.836 → 0.642 (−0.194), V-JEPA image −0.099, clip −0.076, DINOv2 −0.069, DINOv3 ViT-S at 60×114 −0.016.
  - Q4: V-JEPA image **0.6838**, pair 0.6881, context_fullrate **0.6929** (paper 0.687: **reproduced**); clip 0.6169 (one feature per 2 frames); image_halfrate 0.6447.
  - Q3: the DINOv3 notebook's matching on the same features 0.6429, 0.041 below ours (it upsamples labels with nearest, ours bilinear).
  - Q5: block 18 −0.008, 4 blocks +0.004, τ 0.01 −0.039, τ 0.1/0.7, context 7, radius 24, top-10 all within ±0.003. The paper settings are close to the best.
  - `metrics.py:94` "invalid value in divide" warnings: empty union, set to J = 1 on the next lines (official toolkit behaviour); harmless.
  - **Conclusion:** the gap to 0.687 was our label bug; V-JEPA 2.1 is reproduced. Every Exp 3 result with corner labels (T05, T11, T13, the T16 stage 2 upsampler comparison) is shifted and favoured finer grids. The T16 upsamplers also got clip-mode features, which lose ~0.07 against per-frame features.
- **2026-12-15, upsampling test prepared (D-055), not run:** Monzir's answers: (1) forget the old results, centre labels forever → corner option removed from `davis.py` and the diagnosis module; (2) upsamplers get `context_fullrate` features; (3) 2 clips first (`blackswan`, `dog`, my pick from the earlier 5).
  - `exp3_highres.frame_chunks` (one feature per frame + normalized guides), `upsample_clip(repeat_guide=True)` (AnyUp3D guide (f, f)). Runs: `native`, `bilinear`, `anyup2d`, `anyup3d` (guide f, f), `anyup3d_1to1` (guide f), `ceiling_30x54`, `ceiling_120x216`.
  - Notebook `experiments/exp3_vjepa_upsampling.ipynb`: Cells 4–6 replaced by one loop + summary; Cell 1 prints the pytest report.
  - Tests: `test_label_sampling_reads_cell_centres`, ceiling test without the corner case, `test_frame_chunks_and_anyup3d_guides`; `test_davis` reference uses centre labels.
  - Memory (estimated from the 2026-12-14 run): backbone ≈ 2.4 GiB (8 frames × 2, diagnosis measurement), AnyUp3D (f, f) = the same 4 + 8 frames as the measured 6.5 GiB, 1:1 less; matching unchanged (3.2 GiB). OOM risk low. CPU RAM doubles vs clip mode: one feature per frame at 120×216 = T · 1024 · 120 · 216 · 4 B (≈ 6.4 GB for dog's 60 frames, ≈ 11 GB for the longest clip if all 30 are run later).
  - Checked here: notebook parses, pyflakes clean, `git diff --check` clean. Tests not run (no torch).
- **2026-12-15, upsampling test, 2 clips (Kaggle T4 x2, step 3000; pasted by Monzir):** peaks backbone 2.0, matching 3.2, AnyUp3D 6.5 GiB (as estimated). ≈ 8–10 min per clip for all runs.
  - J&F (blackswan / dog): native 0.9153 (0.911 / 0.919), bilinear 0.8917 (−0.024), AnyUp 2D **0.9459** (+0.031, both clips), AnyUp3D (f, f) 0.9067 (−0.009: blackswan +0.036, dog −0.053), AnyUp3D 1:1 0.8782 (−0.037), ceiling 30×54 0.9357, ceiling 120×216 0.9853.
  - First clean result: upsampling beyond the V-JEPA grid can beat the native grid (AnyUp 2D, 2/2 clips); bilinear does not. AnyUp3D is close to AnyUp 2D on blackswan but loses on dog, mostly on F (0.841 vs 0.942 for 2D): boundaries. The 2:1 guide (f, f) beats 1:1 on both clips.
  - Only 2 easy single-object clips: not a result for the paper yet.
- **2026-12-15, upsampling test, 30-clip run stopped at clip 29 (pasted by Monzir: clips 20–29 only; cause of the stop unknown):** 9 complete clips (lab-coat … scooter-black), mean of per-clip J&F (not the official per-object mean):
  - native 0.6896; bilinear 0.6838 (−0.006, 4/9 clips better); AnyUp 2D 0.7134 (+0.024, 4/9); AnyUp3D (f, f) **0.6305 (−0.059, 3/9)**; ceiling 30×54 0.8292, 120×216 0.9486.
  - AnyUp3D vs AnyUp 2D −0.083 (0/9), vs bilinear −0.053 (1/9). Worst: scooter-black 0.431 (native 0.707).
  - Reading: the 2-clip result was optimistic. AnyUp 2D gives a small, inconsistent gain; AnyUp3D step 3000 is below every baseline. All methods are far below both ceilings, so the features/upsampler limit the score, not the grid.
- **2026-12-15, same run, clips 1–28 complete (second paste; stopped during clip 29 `shooting`, `soapbox` not run):** mean of per-clip J&F (not the official per-object mean; the saved results were not recovered):
  - native 0.7507; bilinear 0.7396 (−0.011, better on 8/28); AnyUp 2D **0.7658** (+0.015, 13/28); AnyUp3D (f, f) **0.6802** (−0.071, 7/28); ceiling 30×54 0.8573, 120×216 0.9594.
  - AnyUp3D vs AnyUp 2D −0.086 (median −0.071), better on 2/28 (blackswan-level exceptions: camel, kite-surf); exact two-sided sign test p ≈ 6e-6. AnyUp3D vs bilinear −0.059, 7/28. AnyUp 2D vs bilinear +0.026, 16/28.
  - Reading: AnyUp 2D's gain over the native grid is small and not consistent (13/28); AnyUp3D step 3000 is clearly worse than every baseline. All methods stay far below the 30×54 ceiling. The limit is the upsampler (AnyUp3D training), not the evaluation.
- **2026-12-15, close-out (D-056).** Status → done. Open items: S27 (official per-object J&F + 2 missing clips), S28 (AnyUp3D boundary collapse on some clips), S29 (older Exp 3 numbers not rerun with centre labels).

## Summary: what T16 established (for the next stage)

1. **Evaluation is now trustworthy.** A label bug (frame-0 labels read at the grid cell's top-left pixel, D-054) cost up to 0.10 J&F and favoured finer grids. Fixed for good (D-055). With it fixed, our matching reproduces published scores: DINOv2-g 0.633 (paper 0.639), DINOv3-S 0.712 (0.727), V-JEPA 2.1 ViT-L 0.684–0.693 (0.687).
2. **V-JEPA 2.1 setup:** 480 px short side; one feature per frame. `context_fullrate` (8 frames per call, each shown twice) is the best feed (0.693); 16-frame clips (one feature per 2 frames) lose ≈ 0.07. Paper matching settings (τ 0.2, top-5, 15 context frames, radius 12) are near the best; no setting change closes any gap.
3. **Upsampling beyond the grid (30×54 → 120×216), 28 clips, mean of per-clip J&F:** native 0.751, bilinear 0.740, AnyUp 2D 0.766 (+0.015, 13/28 clips), **AnyUp3D step 3000 0.680** (−0.071; vs AnyUp 2D −0.086, better on 2/28, sign test p ≈ 6e-6). Ceilings: 0.857 (30×54), 0.959 (120×216).
4. **Reading:** the backbone and the evaluation are no longer the problem. AnyUp3D's current training is: it loses to AnyUp 2D on almost every clip, worst at object boundaries (F), consistent with the T15 report (sharp features, loss). AnyUp3D's guide should be 2:1 (each frame twice), as in training (1:1 is worse on 2/2 clips).
5. **Next stage:** AnyUp3D training (T15 / P2_optimization). Test each new checkpoint with `experiments/exp3_vjepa_upsampling.ipynb` (AnyUp3D only ≈ 1.5 h for 30 clips, estimated); the target is to beat AnyUp 2D there (0.766 on these 28 clips).
