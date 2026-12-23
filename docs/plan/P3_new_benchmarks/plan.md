# P3 — New Benchmarks: Big Picture Plan

## Goal

Three published video benchmarks, each with a different backbone and task. For each one: rebuild the paper's exact setup, show that it gives the paper's number, then insert AnyUp between the frozen backbone and the scoring step and measure what changes.

**Rule for every experiment here:** without AnyUp, everything is the paper's setup: same checkpoint, input resolution, test set, matching settings and metric code. AnyUp is the only difference. Any change forced by hardware is listed in the task file and measured against the official code.

**Paused 2026-12-20** until AnyUp3D is trained on these backbones. What is missing, open decisions and suggestions: **`next_steps.md`**.

## The benchmarks

| | A: label propagation | B: point tracking | C: video depth |
|---|---|---|---|
| Backbone | VideoMAE ViT-L | CogVideoX-2B | 4DS-B-dist-e |
| Test set | DAVIS-2017 val (30), JHMDB split 1 test (268), VIP | TAP-Vid-DAVIS (30), first-frame queries | ScanNet val (312 scenes) |
| Metric | J&F / PCK@0.1 / mIoU | δavg at 256×256 | AbsRel ×10 (lower is better) |
| **Number to reproduce** | 54.3 / 45.1 / 18.9 | 46.3 (δ0 4.8, δ2 49.2, δ4 84.3) | 1.21 |
| Source | RVM, arXiv 2512.13684, Tables 1–2 | DiffTrack, arXiv 2506.17220, Table 1 and Sec. F.1 | Scaling 4D, arXiv 2412.15212 (current version), Table 2 |
| Official evaluation code | yes, complete | yes, complete | **model and readout only**; no evaluation script |
| Can match the paper exactly? | yes (checkpoint given in the code) | probably close: we run on a T4, which has no native bf16 | close, not guaranteed: the clip sampling is not published |
| Where AnyUp goes | tubelet features, before the resize in time | query and key descriptors, before matching | features, before the readout |

## Order of work

1. **T18:** one check notebook that runs all three pipelines in order.
2. **T19–T21:** one final notebook per benchmark, written from what T18 shows.

## Task Index

Task IDs are global (Monzir's sequence). T17 stays unused (D-062). Status: `todo` → `Q&A` → `in progress` → `done` (or `blocked`).

| ID | Task | Status | File |
|---|---|---|---|
| T18 | Check notebook: all three pipelines in one run | done (ScanNet check skipped → S32) | `T18_new_benchmarks_check.md` |
| T19 | Final notebook A: VideoMAE label propagation (DAVIS, JHMDB, VIP) | blocked: quick test done (2026-12-23), waits for the new checkpoint | `T19_benchA_label_propagation.md` |
| T20 | Final notebook B: CogVideoX-2B point tracking | blocked: notebook written, waits for the new checkpoint | `T20_benchB_point_tracking.md` |
| T21 | Final notebook C: 4DS depth on ScanNet | blocked: notebook written, needs ScanNet and the new checkpoint | `T21_benchC_scannet_depth.md` |

## Open for the final notebooks (not needed for T18)

- **A, JHMDB:** the code draws each joint as a Gaussian of 0.5 grid cells. On a 4× grid the same 0.5 cells is 4× smaller in pixels. Scale it with the grid, like the radius? T18 runs both and reports them.
- **A, paper vs code:** the paper text says "a single context frame" for JHMDB and VIP; its Table 8 and its code use 20. We follow the code.
- **A, VIP at 4×:** the longest video has 209 frames, about 20 GiB of CPU memory for upsampled ViT-L features. T19 needs streaming.
- **B, matching precision:** the official matching runs in bf16, where many scores tie. A fair comparison needs the baseline in fp32 too, otherwise part of a gain could come from precision and not from AnyUp.
- **C:** the paper does not publish its clips, stride or clips per scene. Proposal: all 312 validation scenes with one fixed, documented clip rule. ScanNet needs accepted terms of use; whether we have the validation scenes is open.
- **Licences:** RVM and DiffTrack code are Apache-2.0; VideoMAE is CC-BY-NC 4.0 (research use).
