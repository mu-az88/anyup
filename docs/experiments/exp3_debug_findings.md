# Exp 3 (DAVIS label propagation): what is wrong and how to fix it

Summary of the T11 diagnostics (`experiments/diagnostics/exp3_debug.ipynb`, `exp3_debug_E.ipynb`, `exp3_anyup3d_mem.ipynb`) and the T12 AnyUp3D diagnosis (`experiments/diagnostics/exp3_anyup3d_diag.ipynb`, run 2 saved with outputs as `exp3_video_mae_hr.ipynb`).

**Applied (T13):** the Exp 3 notebook (`experiments/exp3_label_propagation.ipynb`) now runs VideoMAE 448 and Swin-T 448, one after the other, with a 112² propagation grid, AnyUp3D on 8 frames per call (`q_chunk` 1024) and query-chunked propagation. For VideoMAE, AnyUp3D gets the 2:1 guide it was trained with.

All J&F values are official DAVIS-2017 J&F. Runs were on a Colab T4.

## TL;DR

1. **Exp 3 scores are low for every method because the input resolution is too low.** This is not a bug in the propagation or the scoring. Swin-T on 224×224 squashed frames gives a 7×7 token grid, and the 56² propagation grid caps J&F at 0.71. Small and thin objects vanish. At those settings every upsampler fails, so comparing them (the thesis 0.266 → 0.347, T05 0.127 → 0.231) means little.
2. **At a usable resolution the pipeline works.** With DINOv2-B at 448×798 (aspect kept) and a 112×200 propagation grid, bilinear reaches 0.66 and AnyUp2D 0.79, and no object vanishes. Our implementation of the published DINO protocol gives 0.58 (the paper reports 0.62), so the code is sound.
3. **At usable resolutions AnyUp3D is the weak one on DINOv2:** 0.56–0.60, below bilinear and AnyUp2D, and it still loses 11–13 % of object-frames. **T12 found the cause:** the backbone (AnyUp3D was trained on VideoMAE only) together with weak training. On its own backbone at a usable resolution (VideoMAE 448) AnyUp3D ties AnyUp2D (0.534 vs 0.551) but does not beat it. The temporal window (`window_t`) is not what breaks it. Next step: proper training, with the goal of beating AnyUp2D clearly on VideoMAE.
4. **AnyUp3D memory limits how far we can test it.** The attention mask is built in full. On a T4 it only fits with 4–8 frames per call at high resolution, while Exp 3 used 16.

## Problem 1: low absolute J&F for all methods

### Evidence

| Test | What changed | Result |
|---|---|---|
| A: ceiling | GT masks resized to the propagation grid and back, no model | Ceilings: 28² **0.50**, 56² **0.71** (current), 112² **0.87**, 56×100 (aspect kept) 0.82. Even a perfect model scores at most 0.71 at 56². |
| B: local window | DINO-style spatial window in propagation (r = 6, 12) | **No effect** (±0.001). Not the bottleneck. |
| C: backbone | Swin-T 224 (7×7 tokens) → DINOv2-B 224 (16×16 tokens), everything else the same | bilinear 0.127 → **0.355**, AnyUp3D 0.231 → **0.392** (29/30 clips better) |
| D: Swin at 448 | Swin-T 448² (14×14 tokens) | bilinear 0.212, AnyUp3D 0.329. Helps, but stays low. |
| E: resolution ladder (5 clips) | DINOv2-B input and propagation grid raised together | see table below |
| E: DINO reference | Published DINO protocol (476×854 input, native 34×61 grid, no upsampler) | **0.581** (paper, ViT-B/16, 30 clips: 0.623) |

Test E, DINOv2-B, 5 clips (blackswan, dog, bmx-trees, drift-chicane, parkour). The figures are J&F, with lost object-frames in brackets:

| input → propagation grid | ceiling | bilinear | AnyUp2D | AnyUp3D |
|---|---|---|---|---|
| 224² → 56² | 0.71 | 0.311 (23 %) | 0.398 (28 %) | 0.326 (48 %) |
| 448² → 112² | 0.86 | 0.590 (0 %) | **0.763** (0 %) | 0.562 (11 %) |
| 448×798 → 112×200 | 0.89 | 0.663 (0 %) | **0.791** (0 %) | 0.595 (13 %) |

"Lost object-frames" are object-frames where the object is in the GT but the prediction has 0 pixels of it.

### Why it happens

- **Coarse backbone tokens (main cause).**
  - Swin-T has stride 32, so 224² gives 7×7 tokens, and frames are squashed from 480×854 to 224².
  - An upsampler can sharpen edges, but it cannot bring back an object that is smaller than one token.
  - The DINO reference uses a coarser propagation grid than ours (34×61 vs 56²) and still scores +0.27. So the token grid, not the propagation grid, is what limits the result.
- **Coarse propagation grid (second cause).**
  - 56² caps J&F at 0.71, and squashing the aspect ratio costs more.
  - At 56² small objects disappear in the first frame already (e.g. lab-coat), and propagation can never recover them.
- **Not the cause:**
  - The spatial window (Test B).
  - The propagation and scoring code: the DINO reference matches the paper's order of magnitude, the equivalence checks PASS, and T05 is reproduced.

**Caveat:** in Test E the input resolution and the propagation grid were raised together, so their effects are not separated. The "isolation" runs (448 → 56², 224 → 112²) were not run.

### Ways to fix it (pick one)

| Option | What | Pros | Cons |
|---|---|---|---|
| **1a. DINOv2-B at 448×798 + 112×200 grid** | Standard image-backbone setup, close to the DINO protocol | Measured: bilinear 0.66 / AnyUp2D 0.79. Comparable to the literature. Fits on a T4. | AnyUp3D currently loses here (Problem 2). Not a video backbone. ~45 min / 5 clips on a T4 for all three upsamplers. |
| **1b. Keep Swin-T, at higher input (448+, aspect kept) + bigger grid** | Keeps the "zero-shot video backbone" story | Same backbone as the thesis | Measured at 448²: only 0.21–0.33. Stride 32 stays the limit. Probably still not publishable. |
| **1c. VideoMAE (AnyUp3D's training backbone)** | In-distribution for AnyUp3D | Tests AnyUp3D where it was trained | **Tested in T12 (3 clips, grid 112²).** At native 224 (14² tokens) it fails like Swin-T (AnyUp2D 0.267, 53 % lost). At 448 (28² tokens, interpolated position table, `VideoMAEAdapter(interpolate_pos=True)`) AnyUp2D reaches 0.551 (12 % lost). Below DINOv2 (0.735), but usable. |
| **1d. Keep the current setup, report the ceiling as a "lower bound"** | No change, only reporting | Zero work | Objects vanish for every method, and the reader sees J&F 0.13–0.23. Weak for a paper. |

Whatever the backbone: use a propagation grid of at least 112 on the short side, keep the aspect ratio, and drop the window.

## Problem 2: AnyUp3D underperforms where the setup works

### Evidence before T12

- At 448 input on DINOv2, AnyUp3D is 0.17–0.20 below AnyUp2D and 0.03–0.07 below bilinear (Test E, 5 clips).
- It is the only method that still loses objects (11–13 % of object-frames).
- parkour collapses already at 224: AnyUp3D 0.086 vs bilinear 0.328. It also collapsed on drift-straight on Swin-T in T05.

### What the checkpoint was trained with (step 6500, read from the checkpoint)

- VideoMAE features only, 7² → 14² (2×), guide 224² with 2 guide frames per feature frame (tubelet 2).
- 1 feature frame per call up to step 5000, then 2 (steps 5000–6500). The 8-frame stage starts at step 15000, after this checkpoint. So inference with 8 frames per call uses a **longer** temporal context than training.

### T12 diagnosis (3 clips: parkour, bmx-trees, blackswan; propagation grid 112²; Exp 3 rule; official J&F)

Run 1, DINOv2-B 448² (32² tokens). Run 2, VideoMAE 448² (28² tokens, position table interpolated; the features at 448 pooled to 14² keep cos 0.93 with the 224 features, DINOv2 0.80, so VideoMAE does not break at 448). AnyUp3D variants: 8 frames per call (`window_t 4`, as trained), 1 frame per call, 2 frames per call, 8 frames with `window_t 0` (temporal attention off).

| J&F (lost object-frames) | DINOv2 448 | VideoMAE 224 | VideoMAE 448 |
|---|---|---|---|
| AnyUp2D | **0.735** (0 %) | 0.267 (53 %) | **0.551** (12 %) |
| AnyUp3D, 8 per call | 0.514 (15 %) | 0.385 (24 %) | 0.534 (12 %) |
| AnyUp3D, 1 per call | 0.617 (13 %) | — | 0.492 (13 %) |
| AnyUp3D, 2 per call | 0.539 (19 %) | — | — |
| AnyUp3D, 8 per call, `window_t 0` | 0.602 (8 %) | — | 0.494 (15 %) |
| **AnyUp3D − AnyUp2D** (8 per call) | **−0.220** | +0.118 | **−0.017** |

Per clip, AnyUp2D / AnyUp3D: DINOv2 parkour 0.880 / 0.525, bmx-trees 0.561 / 0.327, blackswan 0.937 / 0.880; VideoMAE 448 parkour 0.648 / 0.593, bmx-trees 0.332 / 0.321, blackswan 0.893 / 0.901.

### Findings

1. **The backbone affects the results strongly.** The same checkpoint is 0.220 below AnyUp2D on DINOv2 and only 0.017 below it on its training backbone, VideoMAE, at a usable resolution. The gap is consistent on all 3 clips. AnyUp3D's own J&F is about the same on both backbones (0.51–0.53), while AnyUp2D gains a lot from DINOv2's better features (0.735 vs 0.551). AnyUp3D does not exploit features it was not trained on.
2. **It is most likely both the backbone and bad training.** Even on its own backbone AnyUp3D only ties AnyUp2D; it never beats it. Without its temporal partner (1 per call) it is 0.060 below AnyUp2D on VideoMAE, so its spatial path alone is weaker than AnyUp2D's, which was trained much longer on more varied data. The checkpoint is short (6500 steps, UCF-101 only, never trained with more than 2 feature frames per call).
3. **The temporal window is not what breaks it.** On its own backbone, switching the temporal attention off (`window_t 0`) or removing the temporal context (1 per call) changes J&F by only −0.04, i.e. the temporal attention helps slightly there. On DINOv2 the same switch *improves* AnyUp3D by +0.09, which is a symptom of the backbone shift, not of the window itself.
4. **The temporal context length is not the cause either** (hypothesis 3 rejected). On DINOv2, 2 frames per call (as at the end of training) gives 0.539, barely above 8 frames (0.514).
5. **The VideoMAE 224 result (+0.118 for AnyUp3D) is not usable.** At 14² tokens every upsampler fails (AnyUp2D loses 53 % of object-frames), as in Problem 1.

Not tested (S11): the guide resolution and the attention-window size relative to training.

### Ways to fix it

- **Next step (decided): proper training of AnyUp3D,** with the goal of beating AnyUp2D clearly on VideoMAE at a usable resolution (the T12 Cell 6b setting: VideoMAE 448 → 112², AnyUp2D 0.551 as the bar). This is the P2 training-pipeline work.
- **Then the backbone shift:** train on several backbones (DINOv2, Swin, VideoMAE) and resolutions (the P3 "scaling data and backbones" plan) so the Exp 3 DINOv2 setup (option 1a) works.

## Problem 3: AnyUp3D memory

### Evidence (T4 14.6 GiB, one call, `q_chunk_size=1024`)

| propagation grid | 4 frames | 8 frames | 16 frames |
|---|---|---|---|
| 56² | 1.2 GiB | 1.9 GiB | 3.5 GiB |
| 112² | 3.5 GiB | 6.5 GiB | 12.7 GiB |
| 112×200 | 5.9 GiB | 11.3 GiB | not run (mask alone 9.7 GiB) |

Without `q_chunk_size`, every 112² and 112×200 case runs out of memory.

### Why it happens

`CrossAttentionBlock3D` builds the **full** boolean window mask, (T·H·W) × (T·h·w), on the CPU, and copies it to the GPU on every call. `q_chunk_size` only chunks the attention, not the mask. So memory grows with frames² × pixels, even though each query looks at only a small window.

### Ways to fix it

| Option | What | Cost |
|---|---|---|
| **3a. Build the mask per query chunk** | Compute only the rows of the current query chunk, inside the chunk loop | Small code change. Outputs must stay exactly the same (regression test). |
| **3b. Real windowed / sparse attention** | e.g. NATTEN or PyTorch FlexAttention with a block mask | Bigger change, also faster. Outputs must match, or the model must be retrained. |
| **3c. Live with it** | 4–8 frames per call on a T4, 16 on an A100 | No code. Temporal context differs between settings, and this must be reported. |

## Suggested order

1. **Decide the Exp 3 setup (Problem 1).** Recommended: 1a (DINOv2-B 448×798 → 112×200). It is the only measured setup that is publishable. Optionally run the isolation runs to separate the input resolution from the grid.
2. ~~**Run the cheap AnyUp3D diagnostics (Problem 2)**~~ Done in T12: the fix is in training (backbone + training quality), not in evaluation.
2b. **Proper AnyUp3D training (P2)**, target: beat AnyUp2D clearly on VideoMAE 448 → 112² (T12 Cell 6b).
3. **Fix the mask (3a)** before any big run, so the 16-frame context fits and run time drops.
4. **Then run all 30 clips** in the chosen setup with bilinear / AnyUp2D / AnyUp3D, and add the paired statistics.
