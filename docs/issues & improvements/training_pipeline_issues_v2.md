# AnyUp3D Training Pipeline: Issues and Fixes, v2 (2026-12-17)

Replaces `training_pipeline_issues.md` (v1, unverified list) and `training_pipeline_issues_triage.md` (checked against `main` `c4e6fcf`, 2026-11-26) as the current list. Both old files are kept as history.

**What changed since v1.** Training moved to a new pipeline. The crop-as-target scheme (AnyUp 2D's) now runs as a DDP script on Kaggle 2 × T4: `anyup/data/training/crop_step.py`, `crop_train.py`, `training/train_crop.py`, `training/Train_3D_crop.ipynb` (T14, T15; D-045, D-047, D-048). `Train_3D_full.ipynb` is kept only as the old 2×-blur baseline (D-048; this overrides the "one entry point" of D-034). Training data is Inter4K 1080p 30 fps only; the UCF-101 loader is deleted (D-038, D-043). A 3000-step check run (`t15_check_01`) finished, and the evaluation was fixed and checked against published scores (T16, D-055, D-056).

**Where the project stands.** The pipeline runs and the loss goes down (val rec 0.1183 → 0.1100, 99/100 clips better). But on the trusted benchmark (Exp 3, V-JEPA 2.1 480p → 120×216, 28 DAVIS clips) the step-3000 checkpoint scores 0.680 J&F, below AnyUp 2D (0.766) on 26/28 clips and below the backbone alone (0.751). **Beating AnyUp 2D on that benchmark is the target** (D-056). Section B lists the issues that most likely cause the gap.

All numbers below were read from the task files, `results/T15/kaggle_20261213/` (`steps.csv`, `monitor_history.csv`, `report/report.md`) and the code on `main` `d03152e` (updated 2026-12-17 to `9a13a37`: review finding 5, D-059). Items marked _suggestion_ are not decisions. The numbers come from development runs (check runs, not paper results).

---

## A. Status of the v1 items

"New pipeline" = `crop_train.py` / `Train_3D_crop.ipynb`. "Old notebook" = `Train_3D_full.ipynb`.

| # | v1 item | Status (2026-12-17) | Where |
|---|---|---|---|
| A1 | Teacher sees short clips | **Done.** The teacher always gets 16 frames, in both pipelines. | Teacher fix (D-006, D-023, D-026) |
| A2 | Temporal loss rewards static features | **Done** (the dynamics loss is used in both pipelines). λ: see B4. With/without ablation: not done (C6). | T01_training (D-032) |
| A3 | Temporal warm-up wasted | **Done.** New pipeline: 1000-step warm-up from step 0 (no T curriculum any more), λ logged per step (`lambda_temporal` in `logs/steps.csv`). | T01_training; T15 O3 |
| A4 | Train task ≠ inference task | **Done** (crop-as-target, AnyUp 2D scheme: view 448, input 14², output 28², K = 4 crops of 224 → 14² targets, r = 2). r = 3 / 4 fit in memory with checkpointing but are not trained (tuning list, B7). | T14, T15 (D-045, D-047, D-048); was T06_training |
| A5 | Data narrow and weakly augmented | **Done, with changes.** Inter4K (800 train / 100 val / 100 test, seeded split), aspect kept, horizontal flip per clip, bad chunks counted and skipped. Changed from v1: no random temporal stride (consecutive 16-frame chunks at 30 fps, D-042); no colour jitter on the training data (only on the self-consistency guide). Photometric augmentation of the data is a P2 follow-up. Short time span: see B5. | T07_training (D-038 – D-043) |
| A6 | Batch size 1 | **Resolved by the new pipeline:** batch 2 per GPU × 2 GPUs = 4 windows per optimizer step (AnyUp 2D also uses 4). No gradient accumulation. Old notebook still batch 1. | T14, T15 (D-047) |
| B1 | Smoke test wrong argument order | **Old notebook only, still there** (S16). The new pipeline's smoke test is a real 3-step `torchrun` run (cell 5), which passed. _Suggestion:_ fix S16 only if the old notebook is run again. | S16 |
| B2 | GradScaler with bf16 | **Harmless in the new pipeline:** the scaler is still used, but its state is saved and restored on resume. Over 3000 steps: `skipped_steps` 0, scale grew 65536 → 131072 (it only grows after 2000 good steps). Removing it is optional. | S15 (updated) |
| B3 | Config pickled into checkpoints | **Fixed in the new pipeline** (`"cfg": asdict(cfg)`, loaded with `weights_only=True`, `crop_train.py:309, 347`). Old notebook unchanged. | T15 |
| B4 | Resume checkpoint loaded twice | **Fixed in the new pipeline** (one load, exact resume tested: 4 steps = 2 + resume + 2, max \|Δ weight\| 0). Old notebook unchanged. | T15 |
| B5 | Validation noisy / not comparable | **Done in the new pipeline:** fixed seed, centre view, first chunk of each of the 100 val videos, first window, fixed crop offsets, fixed T = 4; all loss terms logged (temporal included); 1.8 min per validation. The after-training report adds cosine, motion vs the teacher and bilinear / init references. | T15 Q11, O4; D-050 |
| B6 | Self-consistency weak and expensive | **Changed, still weak.** The new default is AnyUp 2D's method (`sc = "guide"`: colour/blur/JPEG list on the guide, features unchanged). It is cheap now, but it makes up 0.1 % of the loss and the robustness check did not improve. See B3. | T15 Q4, Q5 |
| C1 | Video decoding bottleneck | **Not a bottleneck in the new pipeline:** mean data wait 0.01 s against 7.77 s per step (one 40 s pause near step 1800). | T15 run |
| C2 | Teacher features not cached | **Still open, now matters more.** Each clip needs 1 + K = 5 teacher passes of 16 frames (≈ 1.0 s per clip, T14). See C3. | — |
| C3 | Checkpoints fill storage | **Still open in both pipelines** (a checkpoint every 250 steps, none deleted). See C2. | — |

---

## B. Open issues that limit results (most likely causes of the gap to AnyUp 2D)

### B1. The model is trained on one backbone and tested on another

- Training teacher: VideoMAE-base at 224 (14² tokens). Benchmark backbone: V-JEPA 2.1 ViT-L at 480p (30×54 tokens). So the benchmark is zero-shot for AnyUp3D, while AnyUp 2D was trained on 5 backbones.
- T12 already found backbone generalization to be AnyUp3D's main weakness (DINOv2: AnyUp3D − AnyUp 2D −0.220 J&F).
- _Suggestions (to decide):_ (a) multi-backbone training, as AnyUp 2D (a P2 follow-up, D-045); (b) train with V-JEPA 2.1 as the teacher, the cheapest way to test whether the gap is the backbone; (c) both, (b) first.
- **Next step (Monzir, 2026-12-17): train with V-JEPA 2.1 as the teacher** (option b), as its own task. Restored here (D-064): first written in commit `2368ab4`, lost when `9a13a37` was built on `4a962ba`. **On hold (Monzir, 2026-12-17, D-064):** it waits for the new temporal loss (from Muaaz's T08_training); it cannot be done before that. **Update (Monzir, 2026-12-23, D-076):** V-JEPA 2.1 becomes the training teacher now (T22); tuning runs on it (T23); A′ moved into T22.

### B2. The starting point is not AnyUp 2D per frame

- At T = 4 there are 2 tubelets, and `window_t = 3` lets every query see both. The 2D weights mix them about equally: the "before training" model changes over time only 0.06× as much as the teacher (T15 finding).
- So training starts from a temporally blurred model, and the report's "init" reference is not the real AnyUp 2D baseline. A per-frame AnyUp 2D row on the same val clips is missing from the report.
- _Suggestion:_ check whether the init should block cross-tubelet attention at the start (e.g. `window_t = 0` for a warm-up).
- **Dropped (Monzir, 2026-12-17, D-066):** the per-frame AnyUp 2D row in `crop_report.py` is not needed.

### B3. Self-consistency has no effect

- Weighted sc term ≈ 0.1 % of the loss (rec 73.8 %, temporal 24.1 %, inp 2.0 %; report). Output change under colour / blur / JPEG: 0.0005 → 0.0006 (not improved).
- _Suggestion:_ raise `lambda_sc` (AnyUp 2D's weight is 0.1 on its own loss scale, which may differ from ours), or check that the augmented guide actually differs from the plain guide in training. A tuning item.

### B4. The temporal weight is still untuned, and the model is still too static

- R1 (λ tuning on UCF-101, T01 Step 6) never ran and can't run any more (UCF loader deleted, D-043); it moved into the P2 tuning list (D-048).
- First data point from the T15 run at λ = 0.2: weighted temporal / rec, median over steps 1000–3000, = **0.31** (T01's target band 0.1–0.3). So 0.2 is at the top of the band, not far off.
- But the student changes over time only **0.37×** as much as the teacher at step 3000. It is still smoother than the target, even with the dynamics loss.
- _Suggestion:_ before raising or lowering λ, check B2: the 0.06× start may be what holds motion down.
- **2026-12-17 (D-059):** Muaaz cancels R1 and opens **T08_training** (temporal loss review against related work: at T = 4 the loss sees one tubelet pair per window; motion 0.37×) and **T09_training** (λ tuning, last, after T08). λ tuning comes later; who owns the temporal λ (his T09 or the P2 tuning list) is not decided yet. **Update (Monzir, 2026-12-17, D-064):** λ tuning is for later and is **not assigned to anyone**; leave it as is. _(Superseded 2026-12-21, D-063; confirmed by Monzir 2026-12-23, D-075: Monzir owns λ tuning and T09_training.)_

### B5. Training windows cover very little time

- T = 4 frames at 30 fps = 0.13 s per student window (the teacher's 16 frames = 0.53 s). The old UCF setup at stride 4 gave the teacher 2.4 s (D-042).
- T = 8 / 16 don't fit at AnyUp 2D's resolutions on a T4 (D-047). The temporal attention is therefore trained on 2 tubelets with little motion, then used on 4 feature frames per call in Exp 3.
- _Suggestions:_ a lower `data_fps` (e.g. 15, frame skip; the loader supports it) gives more motion at the same cost; longer T needs smaller `sc_out` or an A100 (S11).

### B6. Which AnyUp 2D weights to start from: **decided 2026-12-17 (D-058)**

- **Decision (Monzir):** `weights/anyup_paper.pth` (AnyUp 2D's original paper checkpoint) is the only 2D file, for the training init, the tests and the experiment baseline. `anyup_2d.pth` and `anyup_multi_backbone.pth` are deleted; `anyup3d_init.pth` (built from multi-backbone, D-013) is deleted and is regenerated from the paper file by `tests/conftest.py` on the next test run. Both files have the same 73 tensor names and shapes, so `load_init` is unchanged.
- Consequence: the T15 check run (step 3000) started from the multi-backbone weights; the next run starts from the paper weights. So the next run's init matches the Exp 3 AnyUp 2D baseline (0.766), but it is not a like-for-like repeat of `t15_check_01`.
- **Muaaz's review (2026-12-17, D-059)** raised the same point at `d03152e` (before D-058). Resolved by D-058. The inference-only comparison of the two files on Exp 3 was not run (S30): `t15_check_01` counts only as a development / debug run, and the next training run starts from the paper weights.
- Note for B1: upstream AnyUp says the multi-backbone weights generalize better to unseen backbones (README, [11/25]). Exp 3 runs AnyUp 2D (paper weights) on V-JEPA 2.1, which neither was trained on.

Background (open since 2026-12-13):

- Training starts from `weights/anyup_2d.pth`, byte-identical to `anyup_multi_backbone.pth`. The AnyUp 2D used in Exp 0–3 is `anyup_paper.pth`, a different file.
- If the two differ in quality, AnyUp3D is compared with a different 2D model than the one it started from.
- _To decide (Monzir):_ one file for both the init and the baseline, or report both.

### B7. Training ratio vs benchmark ratio

- Training is fixed at r = 2 (28² from 14²). The benchmark is 4× (30×54 → 120×216). AnyUp 2D also trains at 2× only, so this is weaker than it looks, but r = 3 / 4 fit in memory with checkpointing (T14) and are on the tuning list.
- Inter4K 1080p allows r ≤ 4.8 (short side 1080 / 224).

### B8. The loss gain saturates early

- 85 % of the val-rec gain was reached by step 1000; steps 1500 → 3000 change rec by only 0.1107 → 0.1100.
- Before paying for the 50,000-step run (≈ 108 h at 7.77 s/step), it is worth knowing whether more steps help at all, or whether B1 / B2 / B4 limit it. _Suggestion:_ judge it with Exp 3 on 2–5 clips per change, not by rec alone (rec improved while Exp 3 got worse).

---

## C. Open bugs, efficiency and housekeeping

| # | Item | Notes |
|---|---|---|
| C1 | `window_t` for evaluation (S13) | Training uses 3, the evaluation wrapper 4. At ≤ 4 tubelets per call they give the same mask; at 8 they differ. Exp 3 on V-JEPA uses 4 feature frames per call. Still to be fixed to one value for the paper. |
| C2 | Checkpoint retention | 200 files for a 50k run (18.5 MB each, measured on `anyup3d_step3000.pth`; ≈ 3.7 GB); Kaggle's `/kaggle/working` holds 20 GB, so it fits, but every saved version copies it. _Suggestion:_ keep the last 3 + every 2500th. |
| C3 | Teacher cost | 5 teacher passes of 16 frames per clip. Caching needs fixed crops (v1 C2); `windows_per_clip = 2` shares the teacher pass (≈ −12 % time, est.), and is already a planned comparison (P2 plan). |
| C4 | GradScaler (S15) | Harmless now (A, B2). Optional removal. |
| C5 | Old notebook leftovers | S16 (smoke test), v1 B3 / B4, batch 1, 2× blur scheme. Only relevant if `Train_3D_full.ipynb` is run again as the 2× baseline (an ablation row). _Suggestion:_ leave as is until then. |
| C6 | Ablations not run | Temporal loss on / off; `sc` guide vs feat; `windows_per_clip` 1 vs 2; old 2× scheme vs crop-as-target; Inter4K with / without augmentation (S23). All need a working model first. |
| C8 | DDP hang when one rank's whole batch fails to decode (Muaaz's review, finding 1) | That rank skips the step alone, the other waits in the all-reduce until the 30-min timeout. **Muaaz fixes it** (one "batch OK" all-reduce per step, all ranks skip together, + DDP test). Must be in before the long run. **2026-12-17 (T10_training, D-061): false alarm, no hang** — a 2-process test shows the skipping rank takes its next batch and joins the same step; only the logging was missing (bad chunks on GPU 1 never printed / counted): fixed. |
| C9 | Stale `REPO_BRANCH = "training_notebook"` (review, finding 3) | `Train_3D_crop.ipynb`, `exp3_label_propagation.ipynb`, `exp3_vjepa_upsampling.ipynb` → `main`. **Muaaz fixes it.** **Fixed 2026-12-17** (T10_training, D-061; branch `fix/t15-review-fixes`). |
| C10 | Val clips repeated on 2 GPUs if the val count is odd (review, finding 5) | **Fixed 2026-12-17:** an odd val split is refused at startup; `validate` warns if skipped videos make it uneven. 100 / 2 is even now. The check broke the DDP test (1 val video); test fixed and the check tested (D-067); 35 passed on Kaggle (`ab027b7`). |
| C11 | `RandomSolarize(threshold=0.9)` on uint8 inverts nearly every pixel (p 0.05) (review, finding 6) | **Kept as is** (Monzir): identical to AnyUp 2D's guide augmentation. |
| C7 | Temporal correctness metric | The report's "motion vs teacher" is a start; the flow-warped consistency metric (`docs/paper_gaps_review.md` §3.3) is still missing (S21). |

---

## D. Questions in the docs: still valid?

| Where | Question | Status |
|---|---|---|
| P1_training `plan.md` | Who fixes what between Muaaz and Monzir | **Answered:** Monzir took over the training pipeline (D-044, D-045). |
| T01_training Q8–Q11 | How to run Step 6 (R1, UCF-101, stop at 11k) | **No longer valid:** UCF loader deleted (D-043); λ tuning is in the P2 tuning list (D-048). First data point: B4. |
| D-036 | Run order R1 → R2 → R3 | **No longer valid:** R1 and R2 never ran; T15 went straight to R3 (new data + crop-as-target) from the 2D init. |
| T06_training Q1–Q16 | Crop-as-target design (Muaaz's provisional answers) | **Superseded** by T14 / T15. Final values: r 2, guide 224, teacher 224, K 4, grid-aligned crops (Q6 kept), sc `guide`, all losses on, init 2D, validation at r 2 on the Inter4K val split (Q8 / Q8b / Q16: no r = 4 validation set), no synthetic-2× switch (Q9: the old notebook is the 2× baseline instead). Q2b (r sampling) and Q13 / Q14 (672 px frames) no longer apply. |
| T07_training Q14 | Inter4K split | **Answered:** `inter4k_split(root, seed=0)` is used by the new pipeline (800 / 100 / 100). |
| T15 log | Which 2D weights (init vs baseline) | **Answered 2026-12-17:** `anyup_paper.pth` only (B6, D-058). |
| T15 Done When | Judge the loss curves with Monzir; Muaaz's review of T06 | **Both done** (2026-12-17). Review: D-059. Curves judged (D-065): the loss function is too random; training is repeated after it is fixed. Test fix passed on Kaggle (35 passed, `ab027b7`, D-067). **T15 done.** |
| S11 | T = 16 stage | **Still valid, harder now:** T = 8 already doesn't fit at AnyUp 2D's resolutions on a T4 (D-047). |
| S12 | Exp 2 frame spacing vs training | **Changed:** training now uses consecutive frames at 30 fps (D-042). Still to check before any Exp 2 run. |
| S13 | `window_t` for evaluation | **Still open** (C1). |
| S21 | Exp 2 on the R1 checkpoint | **No longer applies** (R1 never ran); the underlying question (does the temporal loss help?) is C6 / C7. |

---

## E. Suggested order (not decided)

1. ~~Per-frame AnyUp 2D row in the report (B2)~~: dropped (D-066).
2. A short run with V-JEPA 2.1 as the teacher, judged with Exp 3 on a few clips (B1). This tells whether the gap is the backbone. **On hold until the new temporal loss arrives (T08_training, D-064).**
3. Then the tuning list (P2 plan): λ_sc (B3), temporal span / `data_fps` (B5), r (B7), λ_temp (B4; for later, not assigned, D-064). _(Superseded 2026-12-21, D-063; confirmed by Monzir 2026-12-23, D-075: Monzir owns λ tuning and T09_training.)_
4. The long run on a paid GPU, with checkpoint retention (C2) and Muaaz's C8 / C9 fixes merged first.
