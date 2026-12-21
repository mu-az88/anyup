# T18 — Check Notebook for the Three New Benchmarks

| Field | Value |
|---|---|
| Task ID | T18 (T17 stays unused, D-062) |
| Plan | P3 New Benchmarks (`plan.md`), step 1 |
| Branch | `new-experiments` |
| Status | done (2026-12-20; ScanNet check skipped → S32) |
| Depends on | T16 (Exp 3 on Kaggle) |
| Blocks | T19, T20, T21 (the final notebooks) |

## Goal

One notebook, `experiments/diagnostics/new_benchmarks_check.ipynb`, that runs the three pipelines in order in one long run and says for each: does the paper's setup run, does our code equal the official code, and does AnyUp fit in. What it shows is the basis for the three final notebooks.

## Scope

- In scope: the check notebook, the modules it calls, their tests.
- Out of scope: paper tables, full runs with AnyUp, training, retraining the depth readout.

## Q&A (decisions agreed before implementation)

| # | Question | Answer |
|---|---|---|
| 1 | Which benchmarks | Monzir: all three, order A → B → C. |
| 2 | Benchmark A backbone | ~~VideoMAE-B~~ → **ViT-L only** (Monzir, 2026-12-19: "only L, we only need the one published and has results"). See Q9. |
| 3 | `radius` on the upsampled grid (A) | Monzir: scales with the grid (4× grid → 80 cells, same pixels). |
| 4 | How much to run | Monzir: a small subset, and ours must equal the official code on the same items. |
| 5 | Platform | Monzir: Kaggle T4, the text encoder of B on the CPU. |
| 6 | ScanNet | Monzir: we have access. See Q10. |
| 7 | Plan placement | Monzir (2026-12-19): a new plan → P3. |
| 8 | Code for A | Monzir: copy the official code into a module, with source and commit. |
| 9 | A: also run ViT-L? | Monzir: only ViT-L. Its checkpoint is the one in the official code. |
| 10 | ScanNet: where is it, in which format? | Monzir: use the exact clips of the paper. **Not possible:** the paper does not publish them (see C below). T18 runs C on the official demo video; a validation scene is optional (`SCANNET_SCENE`). The clip choice for T21 is open. |
| 11 | B: T4 has no native bf16, so exact equality with the paper is not expected there | Monzir: T4 for everything, the final run included. A gap to 46.3 can come from the GPU or from the setup, and is reported that way. |
| 12 | GPU memory estimates below | Monzir: go ahead. |

Small decisions by the assistant (Monzir 2026-12-19: "you can decide small decisions by yourself"), open to change:

- Each benchmark runs as its **own process** with its own packages. DiffTrack needs its modified diffusers and an older transformers; 4DS needs JAX. A crash or an out-of-memory error in one does not stop the others, and GPU memory is freed between them.
- Official repositories are cloned at fixed commits.
- 4× upsampling, as in T16. Methods in the slot: bilinear, AnyUp 2D, AnyUp3D.
- AnyUp3D checkpoint: the same Kaggle input as Exp 3 (step 3000). This run tests the plumbing, not the checkpoint.
- A `FULL_BASELINE` switch (off): runs the whole test set without AnyUp and compares with the paper. A subset cannot be compared with a published number.

## What the official code does (read in full, 2026-12-19)

Commits: `representations4d` `dd763854`, `DiffTrack` `670a83c1`, `VideoMAE` `14ef8d85`.

**A — `rvm_evaluation_demo.ipynb`**
- Frames resized with `mediapy.resize_video`; ImageNet normalization; windows of 16 frames, the last one padded with zeros after normalization; fp32.
- 16 frames → 8 tubelet features → trilinear resize to 16 in time → unit length.
- Grids: DAVIS 30×55, JHMDB 20×20, VIP 28×55. Context = frame 0 plus a queue of 20, which starts as 20 copies of frame 0. Temperature 0.7, top-k 7 (VIP 10), radius 20 cells.
- Only the ViT-L and ViT-H checkpoints are in the code. We use ViT-L.
- The evaluation functions take `patch_size`, so `patch_size=4` gives the 4× grid with no other change.
- The official attention builds the full matrix: 13,200 tokens on DAVIS need 10.4 GiB (ViT-L), twice. **It cannot run on a T4.** We use PyTorch's built-in attention, which computes the same formula, and check it against the official one on JHMDB, where both fit.

**B — `evaluate_tapvid.py`, `scripts/point_tracking/cogvideox_t2v_2b_davis.sh`**
- Video → 256×256 → 480×720. **Every frame is encoded alone**, so there is one 30×45 feature map per frame. The time compression noted in the first draft does not apply.
- Chunks of 13 frames: frame 0 plus 12 spread over the video. Layer 17, last denoising step, empty prompt. Costs of both directions are averaged, then argmax.
- The random generator runs on through the videos, so a subset must be the **first** N videos in order to match the official run.
- The official script decodes the video at the end, which is not used for tracking. We skip it; it draws no random numbers, so the tracks do not change.
- Everything is bf16, the matching included.

**C — `scaling4d_depth_demo.ipynb`**
- 16 frames, 224×224, [0, 1] → features 8×14×14×768 (input of the last block) → cubic resize to 16 in time → readout with 6,272 learned queries → 16×224×224 depth.
- The readout's position embedding depends on time only (shape 16×1×768, read from the checkpoint). So it accepts **any number of spatial features, without retraining**. The first draft said it could not.
- The paper publishes 1.21 for this checkpoint (Table 2 of the current arXiv version). The first draft said no number existed; that came from version 1.
- Target depths outside (0.001, 10) m are masked. Centre crop. The readout was trained on the train split (1,201 videos) and scored on the validation split (312). Not published: which clips, the stride, clips per video, the exact resize; and no evaluation script.

## Design

| File | Content |
|---|---|
| `anyup/benchmarks/rvm_label_prop.py` | Official propagation, metrics and evaluation loops (Apache-2.0). Ours: return per-clip results, a chunked propagation for large grids, the AnyUp slot |
| `anyup/benchmarks/videomae_official.py` | Official VideoMAE encoder as in the RVM notebook (CC-BY-NC 4.0) + built-in attention option |
| `anyup/benchmarks/difftrack.py` | Runs the official `main()` with our loader; our matching at any grid size |
| `anyup/benchmarks/slot.py` | One function that upsamples features for all three |
| `anyup/benchmarks/check_{a,b,c}.py` | The checks below; each writes a JSON report. `check_c.py` also holds the 4DS model, the readout in query blocks, the ScanNet reader and AbsRel |
| `anyup/benchmarks/report.py` | Records PASS / FAIL / ERROR, time and peak GPU memory; a failed check does not stop the run |
| `tests/test_benchmarks.py` | CPU tests |
| `experiments/diagnostics/new_benchmarks_check.ipynb` | Setup → tests → A → B → C → one summary table |

**AnyUp slot**

| | Low-res features | Upsampled | Guide |
|---|---|---|---|
| A | (8, C, 30, 55) per window | (8, C, 120, 220) | AnyUp3D: both frames of each tubelet; AnyUp 2D: the first |
| B | Q and K, each (13, 1920, 30, 45) | (13, 1920, 120, 180) | one frame per feature map |
| C | (8, 768, 14, 14) | (8, 768, 56, 56) | as A |

**B on a finer grid:** the official code turns pixels into cells with its own rounding. We keep that formula for the 30×45 grid and convert to the fine grid by cell centres, so 1× gives the official result.

## The checks

| # | Check | Passes when |
|---|---|---|
| 1 | Data, checkpoints and packages load | shapes as listed above |
| 2 | Ours = official code, same items, no AnyUp | A: same scores. B: same tracks on the same GPU. C: same depth map |
| 3 | A: built-in = official attention (JHMDB) | relative feature difference < 1e-4 |
| 4 | A, B: chunked matching = official matching at 1× | same labels / tracks |
| 5 | Slot changes nothing when it should not | A, B: 1× identity gives the baseline. C: each feature repeated 2×2 gives the same depth (tolerance 1e-4) |
| 6 | Slot at 4×, three methods | runs, finite values, scores and peak memory printed |

Subset: 3 DAVIS clips, 5 JHMDB, 2 VIP, the first 3 TAP-Vid videos, the demo video and 1 ScanNet scene for C. For check 6 on DAVIS and VIP: 1 clip, first 12 frames. `FULL_BASELINE` adds the whole test sets of A and B against the paper. A failed check is reported and the run goes on.

## GPU memory (estimates from tensor sizes, nothing measured)

A T4 has 14.56 GiB.

| Step | Estimate | OOM risk |
|---|---|---|
| A, official code as is, DAVIS / VIP | 16–21 GiB for the attention alone | certain → built-in attention |
| A, built-in attention | 2–3 GiB | low |
| A, AnyUp3D on DAVIS, 4 feature frames per call | 6.4 GiB in the feature encoder, about 9 in total, on the second GPU | low–medium |
| A, propagation at 120×220 | 58 GiB in one piece → blocks of 256 queries, 0.6 GiB | low |
| B, official code as is | 12.4 GiB of weights, plus activations | high → text encoder on the CPU |
| B, after that change | about 6 GiB | low–medium |
| B, AnyUp3D on 1,920 channels, 2 frames per call | 4.9 GiB in the feature encoder, about 7 in total, on the second GPU (4 frames: 9.9 GiB) | low–medium |
| C, readout at 4× | 18.8 GiB in one piece → blocks of 784 queries, 2.4 GiB; JAX runs on the CPU in T18 | none on the GPU |

**Known risk in B:** PyTorch may refuse bf16 3D convolutions on a T4. The run tests this first. If refused, only the image encoder runs in fp32, and the report says so.

**Disk:** about 12.5 GB of archives plus 10 GB (A); CogVideoX-2B about 13.5 GB.

## Steps

1. A: modules, tests, check script.
2. B: same.
3. C: same.
4. The notebook; first Kaggle run by Monzir.
5. Read the report; fix; write the plans for T19–T21.

## Done When

- The notebook runs from top to bottom on Kaggle and the summary table shows every check as passed, or a failed check is explained here.
- The open points for T19–T21 are answered.

## Implementation Log

- **2026-12-18:** task file drafted from paper and code summaries; Q1–6, Q8 answered.
- **2026-12-19:** moved to the new plan P3 (Q7). The three official code paths read in full; nothing run. Corrected from the draft: C has a published number (1.21); C's readout takes upsampled features without retraining; B has one feature map per frame; the notebook moves to `experiments/diagnostics/`. All download links answered (JHMDB 4.5 GB, VIP 5.6 GB, TAP-Vid-DAVIS 1.7 GB, DAVIS 0.8 GB).
- **2026-12-19, Q9–Q12 answered:** ViT-L only (ViT-B and check 7 dropped); T4 for everything; the paper's ScanNet clips are not published; memory OK.
- **2026-12-19, steps 1–4 written (A, B, C, notebook). Not run:** this machine has no PyTorch, so neither the tests nor the notebook has been executed. Done here: syntax check, search for undefined names, and a reading of every call against the official code.
  - Official functions are copied by script, not by hand; a test compares them with the cloned notebook. The DAVIS metric in `anyup/metrics.py` was compared with the notebook's: same code apart from one error message.
  - Changes to B that a T4 may need, detected at run time and listed in the report: attention in fp32 (otherwise PyTorch builds the full matrix), image encoder in fp32 if bf16 3D convolutions are refused, same for 2D convolutions. The text encoder always runs on the CPU; the final video decoding is skipped.
  - B also reports the baseline with fp32 matching (B3), the fair reference for the AnyUp rows.
  - Changed from the design: `depth4ds.py` merged into `check_c.py`; short clips 24 → 12 frames.
  - Two tests corrected before any run: they used settings where tied matches make the official result ambiguous. The paper's settings are not affected; `propagate_blocks` now refuses such settings.
- **2026-12-19, first Kaggle run** (T4 x2, commit `4ba5936`; outputs in `experiments/diagnostics/new benchmarks/`): tests 13 passed; checks 24 PASS, 7 FAIL, 4 INFO, 1 SKIP; C stopped at its second step.
  - **A:** ours = official on all three sets (3 / 5 / 2 clips): J&F 0.6064, PCK@0.1 44.87, mIoU 0.0712. Built-in attention = official (1.4e-6). Short clips at 4×, one clip of 12 frames each, none / bilinear / AnyUp 2D / AnyUp3D: DAVIS 0.811 / 0.836 / 0.845 / 0.859; VIP 0.118 / 0.133 / 0.136 / 0.167. Peak 6.63 GiB (AnyUp3D; estimate was 9).
  - **A, 7 FAIL, all JHMDB:** NaN in the official code too. The single clip used has a joint that is never visible, and the official PCK divides by its count. Our choice of one clip was wrong; now all 5 clips are used.
  - **B:** official tracker runs on a T4; only workaround: attention in fp32 (bf16 convolutions were accepted). First 3 videos: δavg 44.65. Our matching gives the same tracks for every point. Video 0, fp32 matching, none / bilinear / AnyUp 2D / AnyUp3D: 38.43 / 37.73 / 27.08 / 21.07. AnyUp makes tracking worse; cause not known. Peak 6.64 GiB (pipeline), 5.11 (AnyUp3D).
  - **B, time:** 5,150 s for 3 videos (31 chunks, loading included), at most 166 s per chunk.
  - **C:** split model = official model (difference 0.0). The upsample step crashed in our report code (peak-memory reset on a GPU not yet used), so C3–C5 never ran. Fixed (`torch.cuda.init()`), not rerun.
- **2026-12-19, after the first run** (Monzir: add the B test, stay at 4×, speed up the matching). Written, not run:
  - **Matching:** `propagate_fast` shares the query columns over both GPUs and only compares columns within the search radius. Used for every 4× run of A. Expected ≈ 3× faster (13.5 → ≈ 4.5 s per frame on DAVIS, estimated). An optional fp16 search with fp32 re-scoring (`shortlist`) is not exact and off. New check A8 measures old / new / shortlist: speed and equal labels. `propagate_blocks` stays until A8 confirms the new one, then it is removed.
  - **GPU memory:** context of 2.1 GiB now also on the second GPU, after AnyUp has finished there; its peak (6.63 GiB) should not rise. GPU 0 needs slightly less than before.
  - **B:** new method `anyup3d_1frame` (one frame per call), to see how much of the drop comes from mixing two distant frames.
  - **Notebook:** `FULL_BASELINE` is now a list (`["A"]`); `N_TAPVID = 1`; `B_METHODS` picks the B rows.
- **2026-12-20:** notebook Cell 8 packs the reports, logs and run settings (`run_info.json`) into one zip (Monzir). Not run.
- **2026-12-20, second Kaggle run** (T4 x2, commit `b7b4bd3`; `experiments/diagnostics/new benchmarks/new_benchmarks_check.zip`): all steps ran to the end, no FAIL or ERROR; only the ScanNet clip was skipped.
  - **A, full test sets without AnyUp, ours / paper:** DAVIS J&F 54.36 / 54.3, JHMDB PCK@0.1 45.09 / 45.1, VIP mIoU 18.90 / 18.9. **Reproduced.** 1,563 + 786 + 1,717 s.
  - **A, JHMDB at 4× (5 clips; no AnyUp 44.87):** joint size 0.5 cells: bilinear 56.36, AnyUp 2D 52.14, AnyUp3D 50.49; 2.0 cells: 52.15, 49.38, 54.65. DAVIS and VIP as in the first run.
  - **A8, matching at 4×, seconds per frame:** old 11.38, new 3.71 (99.9994 % equal labels), fp16 shortlist 1.17 (99.9965 %). DAVIS J&F of the bilinear clip: 0.83574 (old 0.83576). `propagate_blocks` removed afterwards; the code after the removal has not been run.
  - **B, video 0:** AnyUp3D 21.07, one frame per call 22.27 (no AnyUp 38.43, AnyUp 2D 27.08). Mixing frames explains only about 1 of the 17 points.
  - **C, demo video:** readout on features repeated 2×2 = official (3e-7). Depth changes against the official depth: bilinear 2.5 %, AnyUp 2D 6.4 %, AnyUp3D 15.7 %. Without ground truth this does not say better or worse.
- **2026-12-20, closed** (Monzir: notes, three notebooks, close, come back after training). The pipelines run and equal the official code. Open points moved to `next_steps.md`, S31–S33 and T19–T21. `evaluate`, `extract_features` and `run_official` were extended for the final notebooks after the last Kaggle run, so the check notebook has not run on the final code.
