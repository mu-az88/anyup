# AnyUp3D: Project Context (always loaded)

## What This Project Is

AnyUp3D extends **AnyUp** (resolution-agnostic 2D feature upsampling) to **video**, adding temporal consistency. It uses 3D/temporal components: a temporal kernel `t_k=3` and windowed 3D cross-attention. The goal is upsampled video features that are both spatially faithful and temporally stable.

## Status

- The M.Sc. thesis "AnyUp3D" is accepted and the exam passed (Oct 2026). Thesis work is closed.
- The current goal is the **strongest possible paper**, following the supervisor's suggestions. Venue and scope (one paper or several) are still to be decided.
- The plan is about 6 weeks of technical work, then 2 weeks of writing and review. It is tiered: every milestone leaves the project publishable.
- Order of work: **experiments** → training-pipeline fixes → scaling data and backbones.
- **Milestone 2026-12-30 (D-086):** eight 3000-step runs with the V-JEPA 2.1 teacher improve the training losses, but none beats AnyUp3D before training (0.7695) or AnyUp 2D (0.7721) on Exp 3 (20 DAVIS train clips). Long run on hold; find the cause first (S37). Report: `docs/reports/2026-12-30_milestone/`.

## Environment

- Google Colab (T4 / A100); Google Drive for checkpoints.
- Repo: `https://github.com/mu-az88/anyup.git`, base branch `main` (since D-008; `3Dconv` was merged into it, D-026), cloned to `/content/anyup`. Each task runs on its own branch, which Colab notebooks clone via `REPO_BRANCH`. The P1 experiment notebooks still clone `experiments-task02` (D-029).
- Checkpoints: `run_02/anyup3d_step6500.pth` (or step6000, **unresolved**), `run_01/anyup3d_step10000.pth`. SHA-256 (T07): Drive `results/anyup3d_step6500.pth` = `dbdc32f2…66149e3`; AnyUp2D `anyup_paper.pth` = `9d035c0f…022901b2` (full values in `T07_reproducibility.md`).
- **One Drive folder per run (D-037, both of us, from 2026-12-02):** every run writes everything into `<DRIVE_ROOT>/<run name>/`. Training runs (`Train_3D_full.ipynb` cell 3): `<name>/checkpoints/` and `<name>/logs/` (TensorBoard, `monitor_history.csv`, dashboards); a commented test block that changes `experiment_name` must recompute both paths. The experiment notebooks already follow it (one `OUT_DIR` per `RUN_NAME`). Older runs (run_01, run_02, the T04/T05/T01 debug runs) stay where they are (`checkpoints/<name>/`, `runs/<name>/`).
- Datasets: UCF-101 (training), DAVIS-2017 (evaluation), ADE20K (spatial benchmark).
- Backbones: VideoMAE (`MCG-NJU/videomae-base`, the training backbone), Video Swin-T (torchvision, Kinetics-400), DINOv2 (timm via `anyup/backbone/vit_wrapper.py`).
- Experiments: Exp 0 = efficiency (params, time, memory; synthetic inputs); Exp 1 = ADE20K linear-probe mIoU (DINOv2, T=1); Exp 2 = DAVIS temporal cosine (VideoMAE); Exp 3 = DAVIS label-propagation J&F (T13: VideoMAE 448 and Swin-T 448 per frame, one run each, 112² grid, AnyUp3D 8 frames per call; **T16, current reference:** V-JEPA 2.1 ViT-L 480p, `context_fullrate`, paper matching, 30×54 → 120×216, `experiments/exp3_vjepa_upsampling.ipynb`). Debug notebooks of T11/T12 are in `experiments/diagnostics/`; findings in `docs/experiments/exp3_debug_findings.md`.
- Visual checks (T10): Exp 1–3 end with an optional `RUN_VISUALS` cell built on `anyup.viz`. It reads the saved results (`VIZ_RUN_DIR`), so no main loop is needed, and writes PNG/MP4/GIF to `<run>/visuals/`. PCA colours use a fixed per-method scale for the whole clip (per-frame scaling would fake flicker).

## Implementation Gotchas (do not break these)

- AnyUp call signature: `model(guide, features, output_size=(H, W), q_chunk_size=...)`. **Guide comes first.**
- Checkpoint key is `"anyup"`, not `"model"`. The checkpoint contains a pickled `__main__.TStage`; load it with `anyup.upsamplers.load_anyup3d_checkpoint` (`weights_only=True` + an allowlisted `TStage` stub, T03), never `weights_only=False`.
- `kernel_size_lfu=5` is mandatory; `t_k=3` is the temporal kernel size throughout.
- `window_t=4` in the evaluation wrapper. It's not stored in the checkpoint, so a wrong value loads silently. **It is not the trained value:** the training notebook never passed `window_t` to `AnyUp()`, so run_01/run_02 used the model default (`None` before 2026-04-27, 3 after). Training had at most 4 tubelets, where 3 / 4 / `None` give the same mask. With 8-tubelet chunks they differ, and the effect is unmeasured (S13). Since T02_training (D-033, 2026-11-26) training passes `cfg.window_t = 3` explicitly, so runs from current `main` use 3.
- Guides are **ImageNet-normalized** (as in training), for both AnyUp2D and AnyUp3D.
- Import AnyUp2D from `anyup.model_2d`, **never via `torch.hub`** (the hub loads the 3D class).
- Pass **raw unnormalized features** to both AnyUp2D and AnyUp3D; they normalize internally.
- AnyUp3D cross-attention can OOM; pass `q_chunk_size` to process queries in chunks.
- natten is **not** used in the forward pass. `CrossAttention3D` uses `nn.MultiheadAttention` with a hand-built boolean window mask (`compute_attention_mask_3d`).
- VideoMAE `last_hidden_state` (1, 1568, 768) → reshape (8, 14, 14, 768) → permute (8, 768, 14, 14).
- VideoMAE at 224 gives only 14² tokens (too coarse for Exp 3). `VideoMAEAdapter(input_size=448, interpolate_pos=True)` gives 28² tokens: the fixed position table is resized per feature frame (T12; zero-shot, but its pooled features keep cos 0.93 with the 224 ones).
- Exp 3 frame-0 labels are read at each grid cell's **centre** (nearest-exact, D-055). The old `cv2.INTER_NEAREST` read the top-left pixel and cost up to 0.10 J&F; every Exp 3 number before 2026-12-15 used it and is superseded.
- Losses and augmentations live in `anyup.data.training` (not `anyup.training`).
- PyTorch `Conv3d` has no `padding_mode="reflect"`; use the `SpatialReflectConv3d` wrapper (reflect in H/W, replicate in T).
- Deterministic runs need `CUBLAS_WORKSPACE_CONFIG=":4096:8"` set **before CUDA starts** (first lines of each experiment notebook's Cell 1); `anyup.utils.seed.set_seed` warns if it came too late (T07).
- DAVIS: download from `https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip`. `data.davis-challenge.ch` is unreachable from Colab.

## Thesis Results (baseline to reproduce)

- Cosine fidelity: 0.9899 (step 250) → 0.9913 (step 6,000) (source notebook unconfirmed).
- Exp 1: ADE20K mIoU (ran with `window_t=3`, step500; needs a re-run).
- Exp 2: temporal cosine similarity +0.081 across 30 DAVIS-2017 clips.
- Exp 3: weighted J&F 0.266 → 0.347 (+0.081); 27/30 clips improved; zero-shot on Video Swin-T. Settings: `TAU=0.07`, `TOP_K=7`, `N_LAST_FRAMES=6`; exclude frame 0; official DAVIS boundary metric (`bound_th=0.008`).
- Exp 0 (efficiency; "Exp 4" in the thesis and T01–T07): 1,540,736 params (5.88 MB), +75.5% vs AnyUp2D; about 2.7× slower and about 10.5× more memory.

## Open Questions

- Which checkpoint is canonical: step6000 or step6500?
- The sign-test p ≈ 9.3×10⁻¹⁰ is quoted for a 30/30 result, but Exp 3 reports 27/30. Which result does it belong to?
- SAM 2 is cited as a key baseline but was never evaluated. Evaluate it or remove it.
- Which notebook produced the cosine fidelity numbers? Where is the Exp 4 notebook? (T08: none exists; rebuilt as Exp 0.)
