# P3 — What Is Missing, Notes and Suggestions

Written 2026-12-20, when P3 was paused; updated 2026-12-23 after the quick test of A. Read this first when coming back with AnyUp3D trained on these backbones.

## How to continue (start here)

1. **Commit state.** The notebooks and runners are on `new-experiments`. The A quick test ran on commit `0502b4d`; its output is `experiments/results/benchA_label_propagation.zip` (not committed yet).
2. **New checkpoint.** Upload it as a Kaggle dataset and set `CKPT_ANYUP3D` in Cell 2 of each notebook. The file name becomes the row name (`anyup3d@<file stem>`), so give each checkpoint a distinct name.
3. **A (`benchA_label_propagation.ipynb`).** Quick test done (below). Next: `MAX_CLIPS = None`, *Save & Run All*. When a session stops at `MAX_HOURS`, add that version's output as an input and run again: finished clips are skipped. Fix the JHMDB quick-test problem first if you want a quick test again (below).
4. **B (`benchB_point_tracking.ipynb`).** Not run yet. First the quick test (`MAX_CLIPS = 2`, about 1½ h). Then the full set with `METHODS = []` (paper's number, S32), then the diagnosis below (S34).
5. **C (`benchC_scannet_depth.ipynb`).** Not run yet. Needs the ScanNet clips first (section "Getting ScanNet").
6. Send the zip of each run back to Claude with this file and T19–T21 as context.

## Quick test of A (2026-12-23, Kaggle T4 x2, commit `0502b4d`, AnyUp3D step 3000)

2 clips per dataset, 1.03 h in total, 16 tests passed. The run, saving, tables and zip all work.

| 2 clips | none | bilinear | AnyUp 2D | AnyUp3D step 3000 |
|---|---|---|---|---|
| DAVIS J&F (blackswan, bike-packing) | **0.715** | 0.577 | 0.667 | 0.697 |
| VIP mIoU (videos311, videos338) | 0.071 | 0.074 | 0.078 | **0.082** |
| JHMDB PCK@0.1 | NaN | NaN | NaN | NaN |

- **Not comparable with the paper** (2 clips). But note: on whole DAVIS clips every upsampling method is *below* no upsampling, while on T18's 12-frame clips they were above. Check this on the full set before drawing conclusions.
- **JHMDB NaN:** the two first clips (`brush_hair`) never show joints 9, 10, 13, 14, and the official PCK gives NaN for a joint with no data. Same cause as in T18. The full set has no such joint (45.09 in T18). Fix for future quick tests: `MAX_CLIPS ≥ 5` for JHMDB, or take the quick-test clips from different actions.
- **Time per clip:** DAVIS none 43–62 s, each upsampling method 205–310 s (≈ 4.3 s per frame); VIP none 29–51 s, upsampling 161–314 s; JHMDB none 3 s, upsampling 18–21 s. Consistent with the T18 estimate (≈ 8 h per upsampling method for all three sets).
- **GPU peak:** 4.46 GiB (matching GPU), 6.63 GiB (AnyUp3D, DAVIS), as measured in T18.

## Where each benchmark stands

| | A: label propagation | B: point tracking | C: depth |
|---|---|---|---|
| Notebook | `experiments/benchA_label_propagation.ipynb` | `experiments/benchB_point_tracking.ipynb` | `experiments/benchC_scannet_depth.ipynb` |
| Paper's number without AnyUp | **reproduced** on the full sets (54.36 / 45.09 / 18.90) | same tracks as the official code on 3 videos; full set not run (paper 46.3) | same depth as the official model on the demo video; no ScanNet data (paper 1.21) |
| With AnyUp at 4× | better than no upsampling on a few clips; on JHMDB bilinear has the best score | clearly worse (one video) | runs; not scored |
| Final notebook run? | quick test done (2026-12-23) | no | no |

## When coming back: order of work

1. **Quick test** of the notebooks (`MAX_CLIPS = 2`), with the new checkpoint.
2. **A, full.** Three to four sessions for the three upsampling methods, then only AnyUp3D (about 10 h, both JHMDB joint sizes) for every further checkpoint.
3. **B, paper's number first** (`METHODS = []`, about 12 h, two sessions). Then the diagnosis below. A full run with AnyUp only if the drop is understood.
4. **C,** as soon as the ScanNet clips exist.

## Decisions still open

- **JHMDB joint size:** report 0.5 cells (the code's number), 2 cells (the paper's size in the image), or both? The choice changes the ranking (5 clips: bilinear 56.4 vs AnyUp3D 50.5 at 0.5; 52.1 vs 54.6 at 2). **Suggestion:** both, and fix the main one before seeing the full results.
- **fp16 search in A** (3× faster, 99.997 % equal labels): off. **Suggestion:** run the method `none_fp16` on the full sets (about 1 h); if it also gives 54.3 / 45.1 / 18.9, set `SHORTLIST = 32` for all upsampling methods.
- **C, clip rule:** now 312 scenes, 16 frames from frame 0, every 2nd frame. The paper does not publish its own. A second rule (for example the middle of the video) would show how much the number depends on it.

## Getting ScanNet (C)

- Sign the agreement with an institutional address: http://www.scan-net.org. It also gives the download script. Only the `.sens` files of the 312 **validation** scenes are needed.
- Run `anyup/benchmarks/prepare_scannet.py` on the computer with the download. It keeps 16 frames per scene; the full files are far too large for Kaggle.
- Upload the result as a **private** dataset; the terms don't allow passing the data on.
- MMDetection3D's ScanNet guide was checked (2026-12-20). It starts from the same download, picks frames at random without a seed, and exports no depth, so it does not replace these steps. Its folder layout (`scans/<scene>/<scene>.sens`) and its 1201 / 312 split are the ones we use.

## B: why does AnyUp make tracking worse?

Known, video 0: none 38.4, bilinear 37.7, AnyUp 2D 27.1, AnyUp3D 21.1, AnyUp3D with one frame per call 22.3.

- It is not the finer grid or our matching code: bilinear uses both.
- Mixing distant frames explains about 1 of 17 points.
- **Main suspect, untested:** AnyUp outputs a weighted mean of the features in a window around each cell. Cells that look alike become alike, but tracking needs to tell them apart.

Cheap tests on one video, in this order. Matching takes 5–8 min per test; the descriptors (36 min) have to be computed once per run:

1. Average the 4× descriptors back to 30×45 and track with them. If the score stays low, AnyUp removed the information. If it recovers, the fine-grid matching is the problem.
2. Compare the length of the descriptors before and after AnyUp, and repeat with the length restored. The matching uses plain products, so shorter vectors flatten the scores.
3. Smaller attention window (`window_ratio` 0.05 instead of 0.1; inference only).
4. Coarse match with the original descriptors, AnyUp only to refine inside the winning cell. This changes the paper's pipeline, so it would be reported as a separate method.

## Training AnyUp3D on these backbones

| | A: VideoMAE ViT-L | B: CogVideoX-2B | C: 4DS-B |
|---|---|---|---|
| Feature to train on | encoder output | query and key of layer 17, last denoising step, empty prompt | input of the last block (index 11) |
| Channels | 1024 | 1920 (30 heads × 64), query and key separately | 768 |
| Time | 2 frames per feature frame | 1 frame per feature frame | 2 frames per feature frame |
| Feature grid in the benchmark | 30×55, 28×55, 20×20 | 30×45 | 14×14 |
| Framework | PyTorch, can run during training | PyTorch, about 170 s per 13 frames on a T4: **too slow during training** | JAX: **cannot run inside our training loop** |

- **Suggested order:** A first (closest to the current pipeline), then C, then B only after its diagnosis.
- **B and C need features computed beforehand** and saved to disk, or a fast GPU with native bf16 for B. Size in fp16: 34 MB per 13 frames and descriptor type (B), 2.4 MB per 16 frames (C).
- **Crop-as-target training (T15)** needs the backbone on a zoomed crop. For B and C these crops must be computed beforehand too, so crops are fixed and not random.
- **B has one feature per frame**, while the current training uses two frames per feature frame. Agree on this before training.
- **One model for all backbones, or one per backbone?** One model is the stronger claim (AnyUp 2D trains on several backbones at once). One per backbone is easier but weaker, because AnyUp's point is that it works on unseen backbones. **Suggestion:** train on A and C together, keep B or V-JEPA as the unseen one.
- **No test data in training:** keep to Inter4K. DAVIS, JHMDB, VIP, TAP-Vid-DAVIS and the ScanNet validation scenes must never be used for training or for choosing a checkpoint.
- **Choosing settings:** DAVIS and TAP-Vid-DAVIS are the same 30 videos. Settings picked on one are not independent of the other.
- **Licences:** VideoMAE is CC-BY-NC 4.0. Check the CogVideoX-2B and 4DS terms before training on their features for a published model.

## What would count as success

- **Better than bilinear**, not only better than no upsampling. Bilinear alone already gives much of the gain.
- Better than AnyUp 2D, as in Exp 3.
- On the full sets, with the paired test of the result tables (better on how many clips, Wilcoxon p).
