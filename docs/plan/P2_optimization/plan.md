# P2 — Optimization: Big Picture Plan

## Where We Are

- **Owner:** Monzir. Task IDs continue Monzir's global sequence (P1 ended at T13), so this plan starts at **T14**.
- **Goal:** make AnyUp3D training faster and able to use higher resolution, on free hardware first (Kaggle 2 × T4, Colab T4), before paying for an A100. Inference efficiency (Exp 0) is the second goal.
- **Started:** 2026-12-12, branch `optimization`.

## What we know (2026-12-12, from the code and T04_training's measurements)

- **Training precision:** bf16 autocast for the teacher and the student, fp32 weights, AdamW, `GradScaler` (not needed for bf16). Inference (Exp 0–3) runs fp32. The T4 has no bf16 tensor cores.
- **Training geometry today:** guide 224² → target 14², input 7² (2× upsampling). Evaluation (Exp 3) is 28² → 112² with a 448 guide (4×). Real-world feature upsampling is mostly 4× (stride-4 decoders) or 14–16× (full image resolution).
- **Where training memory goes:** the image half (`encode_image`: 3 encoders, per pixel, full guide resolution) is ≈ 99 % of the saved activations and is average-pooled down to the output grid afterwards. T=8, batch 1, T4: 10.05 GiB peak, 2.85 s/step (T04_training).
- **When the target grid grows,** the cross-attention (full attention matrix built, because the weights are requested) and the LFU (128 × 768 channels at the input grid) become the large items.
- **Weight quantization is not worth it:** 1.54 M parameters = 5.88 MB.

## Direction (Monzir, 2026-12-12)

- **Training pipeline: crop-as-target (AnyUp 2D scheme, D-045).** Input = teacher features of the whole view shrunk to the teacher size (real, sharp); targets = teacher features of full-detail crops of the view; output (g·r)². This replaces the synthetic blur-2× scheme. (An earlier same-day direction, "target grid N with the teacher at 16·N px, input N/2", was dropped.)
- Raise the output grid (zoom r) first; the guide only has to fit memory.
- Raise the batch where the frames allow it.
- Use both Kaggle T4s.
- Low → high resolution training on free GPUs first, high resolution on an A100 later.

## Deferred (decided 2026-12-12: "doing this after the model is already out there running, so we can compare it with confidence")

- fp16 / bf16 inference + per-GPU training precision (fp16 + `GradScaler` on a T4, bf16 on an A100).
- Attention rewrite: per-head `scaled_dot_product_attention` instead of `nn.MultiheadAttention` with returned weights. Not to be written without explaining it to Monzir first.
- Training at 4× (and 8–16×) ratios: belongs to the training change (crop-as-target, T06_training).

## Follow-ups (not started)

- Multi-backbone training (AnyUp 2D trains with 5 backbones; we use VideoMAE only, and T12 found that backbone generalization is the main weakness). Monzir 2026-12-12: later, as a separate task.
- Photometric data augmentation as in AnyUp 2D (we use flips only). Later, as a separate task.
- The T06_training implementation, with the settings agreed from T14: now T15 (new notebook `training/Train_3D_crop.ipynb`, not `Train_3D_full.ipynb`).
- **Hyperparameter tuning → T23** (2026-12-23, D-076; teacher V-JEPA 2.1 from T22). Original note: **Hyperparameter tuning, after the T15 check run shows the training works** (Monzir, 2026-12-12: "note all the hyperparameters that need tuning in the next plan"). Candidates, with their T15 values:
  - loss weights: reconstruction 1.0, input consistency 0.1 (AnyUp 2D uses 0: `downsampling_regularization`), self-consistency 0.1, temporal 0.2 (R1, D-036, was never run; cancelled 2026-12-17, D-059). _Temporal λ: for later, not assigned to anyone (Monzir, 2026-12-17, D-064; Muaaz had proposed it as T09_training, after his temporal-loss review T08_training);_ _(Superseded 2026-12-21, D-063; confirmed by Monzir 2026-12-23, D-075: Monzir owns λ tuning and T09_training.)_
  - temporal-loss warm-up (T15 O3), learning rate 2e-4, its schedule (`T_max`), weight decay 1e-4, grad clip 1.0;
  - self-consistency variant `guide` vs `feat`, and the guide augmentation strength (AnyUp 2D's `augmentation_strength` 1.0);
  - K (crops per clip, 4), zoom r (2; r 3 / 4 fit with checkpointing, T14), T (4) and the self-consistency size if T grows;
  - `data_fps` (30), `window_t` (3).
- **Comparison to report as a result:** `windows_per_clip` 1 (2 clips × 1 window per step) vs 2 (1 clip × 2 windows, the teacher cost is shared). Monzir, 2026-12-12: "we tried this method and this method and compare them together".

## Task Index

Status: `todo` → `Q&A` → `in progress` → `done` (or `blocked`).

| ID | Task | Phase | Status | File |
|---|---|---|---|---|
| T14 | Crop-as-target pipeline (AnyUp 2D scheme) agreed + its training-step memory/time diagnosis on Kaggle 2 × T4: max r / guide / T / batch / K per self-consistency variant and memory method (normal, checkpointing, CPU / GPU-1 offload, teacher on GPU 1, DDP) | — | done (D-047: AnyUp 2D resolutions, T = 4, checkpointing, batch 2/GPU, K 4; DDP-ckpt + CPU offload unmeasured → S25) | `T14_training_step_memory_diagnosis.md` |
| T15 | Crop-as-target training notebook (Kaggle 2 × T4, DDP script) with the T14 settings; ~3000-step check run | — | done (D-065: pipeline works, the loss function is too random, retrain after the new temporal loss; D-067: tests 35 passed on `ab027b7`) | `T15_crop_training_notebook.md` |
| T22 | V-JEPA 2.1 ViT-L as the training teacher (+ encoder weights as a Kaggle dataset) and A′ `tgm_mag` term from T08_training (off by default) | — | in progress (code + tests written; Kaggle tests and encoder upload pending) | `T22_vjepa_teacher_and_tgm.md` |
| T23 | Hyperparameter tuning: OFAT, 3 rounds × 6 parallel Kaggle runs (3000 steps), selection on 20 DAVIS-2017 *train* clips; takes over T08_training's runs and T09_training | — | done (R1 only, 2026-12-26, D-079; provisional lr 4e-4; report `docs/experiments/T23_r1_tuning_report.md`; selection → T24) | `T23_hyperparameter_tuning.md` |
| T24 | Exp 3 selection of the six R1 checkpoints (`training/tuning/t23_select_exp3.ipynb`), set `R1_WINNERS`, then decide R2 / R3 or the long run | — | in progress (R1 scored, winner `lambda_sc` 1.0; step 0 scores 0.7695, no trained run above it; R2 runs `r2_lt0` + `r2_tgm` trained, Exp 3 scoring ready, D-085) | `T24_r1_exp3_selection.md` |
| T25 | Kaggle training runs saved to Google Drive every 500 steps (rclone), auto-resume from Drive | — | in progress (`r1_fps15` ran on Kaggle and was saved to Drive; resume on Kaggle not tested) | `T25_drive_sync.md` |
