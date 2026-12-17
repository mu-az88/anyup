# T08_training — Temporal Loss Review (Related Work)

| Field | Value |
|---|---|
| Task ID | T08_training |
| Plan | P1_training Training pipeline (`plan.md`) |
| Branch | `feat/t08-temporal-loss` (planned; created by Muaaz after Monzir answers, Q8/Q9) |
| Status | Q&A |
| Depends on | T01_training (the current loss, D-032); T15 (Monzir, P2_optimization: the crop-as-target training that uses it, D-048) |
| Blocks | T09_training (λ tuning comes last, after the loss is settled) |

## Goal

Look at the temporal losses used in related work, compare them with ours (T01_training's temporal dynamics loss), and decide whether to keep it or change it. This comes before any λ tuning (T09_training).

## Scope

- In scope: a related-work survey of temporal losses (which papers / methods to be agreed in Q&A); a comparison with our loss; a keep / change decision; if changed, the new loss with tests.
- Out of scope: λ tuning (T09_training); other hyperparameters (Monzir's P2 tuning follow-up).

## Starting point (facts from the code and the T15 run, 2026-12-17)

- **Current loss** (`anyup/data/training/temporal_dynamics_loss.py`, T01_training, D-032): mean over (B, pairs, H, W) of ‖Δ norm(pred) − Δ norm(gt)‖², summed over channels. Δ = difference between consecutive tubelets, and norm = unit length per location. It matches the teacher's change over time, so stable errors cost nothing while flicker and freezing are both penalized. It replaced the old loss, which rewarded frozen features.
- **Where it is used:** `anyup/data/training/crop_step.py:311`, averaged over the K crops; weight `lambda_temporal = 0.2`, ramped 0 → full over `temporal_warmup_steps = 1000` (`crop_train.py:58–59, 92–94`).
- **T15 check run `t15_check_01` (3000 steps, `results/T15/kaggle_20261213/`):**
  - Share of the loss: rec 73.8 %, inp 2.0 %, sc 0.1 %, **temporal 24.1 %**.
  - Temporal loss (val): bilinear 0.2257, before training 0.1889, step 3000 0.1673.
  - Motion relative to the teacher: bilinear 0.80, before training 0.06, step 3000 0.37. A nearly frozen start already beats bilinear on this loss, so the loss must be read together with motion (T15 log, 2026-12-13).
- **Exp 3 (D-056):** AnyUp3D step 3000 is 0.680 J&F against AnyUp 2D's 0.766, losing mostly at boundaries (F). Whether the temporal loss is part of the cause is unknown.
- **From Monzir's push (`9a13a37`, 2026-12-17; `docs/issues & improvements/training_pipeline_issues_v2.md`):**
  - **D-058:** `weights/anyup_paper.pth` is now the only 2D file (training init, tests, Exp 3 baseline). `t15_check_01` started from the multi-backbone weights, so it is a debug run only and **cannot be E0** for T08's ablations: E0 needs a new run from the paper weights.
  - **v2 B2:** the 2D start is temporally blurred: at T = 4 with `window_t` 3 every query sees both tubelets, and the init's motion is 0.06× the teacher's. Monzir suggests checking this (per-frame AnyUp 2D row in the report; possibly `window_t = 0` for a warm-up) **before** changing λ or the temporal loss. The 0.37× under-motion may come partly from this start, not only from the loss.
  - **v2 B4:** weighted temporal / rec, median over steps 1000–3000 = **0.31** at λ 0.2 (T01's band 0.1–0.3).
  - **v2 B5:** a student window covers 0.13 s (T = 4 at 30 fps). `data_fps` 15 doubles the motion per pair at the same cost; T = 8 does not fit (D-047).
  - **v2 E (Monzir's suggested order, not decided):** (1) per-frame AnyUp 2D row in the report, (2) a short run with V-JEPA 2.1 as the teacher, (3) the tuning list, including T08 / T09.

## Related work 1: Temporal Gradient Matching (TGM, Video Depth Anything, CVPR 2025) — feasibility analysis (2026-12-17)

Analysis only; no code changed. Tags: **[V]** verified in code, **[M]** mathematical implication, **[P]** proposed design, **[E]** needs an experiment. Code state: `main` `d03152e`, T15 crop-as-target training.

**Paper's loss:** `L_TGM = 1/(N−1) Σ_i ‖ |d_{i+1} − d_i| − |g_{i+1} − g_i| ‖₁` on depth maps, same coordinates (no optical flow), restricted to `|g_{i+1} − g_i| < 0.05` (depth-specific threshold, not transferable).

### Summary

- **[V] Our loss already has TGM's core.** The temporal term of the current training (`crop_step.py:311`, T01_training, D-032) is `mean_{B,τ,y,x} ‖Δn(P) − Δn(G)‖²₂` (n = unit length per location, Δ along the tubelet axis): **signed** temporal gradient matching with L2² instead of L1, plus per-location normalization; no mask, no gate.
- **[V] The "RGB-difference temporal-gated loss" is not in the current objective.** T01 removed it (it penalized every change, so frozen features scored best: T01 Finding A). Left as legacy only: `losses.py:153` `temporal_consistency_loss` (used only by `tests/test_losses.py`) and `get_rgb_diff_gate` in `Train_3D_full.ipynb` (defined + smoke-tested, not passed to the loss, T01 Q5).
- **[V] TGM is compatible:** prediction and target tensors exist, are cell-exact aligned, same shapes, same channel space. But at T = 4 there is **exactly one temporal pair per window**, so the 1/(N−1) average reduces to one difference.
- Cheap (a few MB, no extra forward pass). The only variant that adds something new is **magnitude matching**, and our own data shows the gap it targets: the step-3000 output changes over time at **0.37× the teacher's rate** (T15 report "motion").

### Data flow (verified; D-047 settings: teacher_px 224, r 2, guide 224, T 4, K 4, batch 2/GPU)

| Stage | Tensor | Shape |
|---|---|---|
| Loader (`clip_dataset.py`) | 16 consecutive frames at 30 fps, short side → 448, random 448² crop, flip, ImageNet-normalized | `view (Bc, 16, 3, 448, 448)` |
| Input features | view → 224 → VideoMAE (all 16 frames jointly) → window | `feats (B, 768, 2, 14, 14)` |
| Targets | K native 224 px crops of the view → VideoMAE → window | `gts[k] (B, 768, 2, 14, 14)` |
| Guide | window frames f0…f0+3 → 224 px | `guide (B, 3, 4, 224, 224)` |
| Image half (`model.py:82`) | 3D convs (t_k 3) → RoPE3D → query / key encoders → adaptive 3D pooling | `q (B, 128, 2, 28, 28)`, `k_img (B, 128, 2, 14, 14)` |
| Feature half (`model.py:119`) | `k = aggregation(cat(k_img, LFU3D(n(feats))))`, **V = raw feats** | `(B, 128, 2, 14, 14)` |
| Cross-attention (`cross_attention3d.py`) | softmax weights averaged over heads, `einsum(attn, V)`; mask `|Δt| ≤ window_t = 3` (both tubelets visible) | `pred (B, 768, 2, 28, 28)` |
| Loss slice | `slice_pred(pred, off_k)`, one output cell = 16 view px | `(B, 768, 2, 14, 14)` per crop |

- **[V]** Targets exist per **tubelet** (2 frames; VideoMAE `tubelet_size = 2`), not per frame, and are not independent per frame: VideoMAE encodes all 16 frames jointly. Final LayerNorm applied (`use_mean_pooling = false`).
- **[V]** The student uses time before predicting: 3D convs (t_k 3), RoPE3D, attention across tubelets.
- **[M]** Each output vector is a convex combination of input feature vectors (softmax, V = raw feats, no `out_proj`). `pred` can only change over time through the input feats or the attention weights; it cannot leave the convex hull of the input tokens in its window.

### Existing losses (verified)

| Loss | Objective | Compares | Gradient | Normalization | Weight | Temporal? |
|---|---|---|---|---|---|---|
| Reconstruction (`crop_step.py:305`) | CosineEmbedding + MSE after min-max by the target's range per location (`loss.py`) | pred slice vs `gts[k]`, mean over K | pred only (teacher `no_grad`) | min-max per location | 1.0 | no |
| Input consistency (`:306`) | Cosine_MSE | `avgpool(pred)` to 14² vs `feats` | pred only | as above | 0.1 | no |
| Self-consistency `guide` (`:308`) | Cosine_MSE | `AnyUp(aug guide, feats, 224²)` (grad) vs `AnyUp(guide, feats, 224²)` (no_grad) | augmented branch | as above | 0.1 | no |
| Temporal dynamics (`:311`) | `‖Δn(P) − Δn(G)‖²₂` | pred slice vs `gts[k]`, 1 pair | pred only | unit per location, range [0, 16] | 0.2, ramp 1000 steps | **yes, signed** |
| RGB-gated (legacy) | ‖Δpred‖² where RGB is static | — | — | — | **not used** | penalizes all change |

Measured share of the total (T15 `t15_check_01`): rec 73.8 %, inp 2.0 %, sc 0.1 %, temporal 24.1 %.

### Variants on our shapes [P] (each averaged over the K crops; P, G = `(B, 768, 2, 14, 14)`)

- **A, per-channel magnitude:** `mean | |ΔP| − |ΔG| |`.
- **A', vector magnitude:** `| ‖Δn(P)‖₂ − ‖Δn(G)‖₂ |` per location: the training form of the report's "motion" metric.
- **B, masked:** `Σ w·err / max(Σ w, 1)`, `w = 1[‖Δn(G)‖₂ < τ]` or soft `exp(−d/σ)`, no gradient.
- **C, signed L1:** `mean |ΔP − ΔG|`.

**[M]** By the reverse triangle inequality `| |a| − |b| | ≤ |a − b|`, A is never larger than C. Per channel, A ignores the sign (2^768 sign patterns per location): for scalar depth a mild relaxation, for 768-d features a large one, which can reward wrong-direction change (flicker). C differs from the existing loss only in L1 vs L2² and normalization, so as an ablation it **replaces** the existing term. A' targets the measured under-motion directly; only safe next to a signed term. Use n(·) in all variants (scale-free, λ comparable with the existing term).

**Mask (B):** in the paper the threshold drops occlusions, where comparing the same coordinate is invalid without flow. Here a pair is ≈ 67 ms apart on 16 px cells; large changes sit at moving boundaries, where Exp 3 loses (F) **[M + E]**. If tried: reduce with `‖Δn(G)‖₂` (scale-free, [0, 2]); τ from a fixed quantile (e.g. keep 90 %) measured once, not per batch; log the retained fraction; prefer soft weights; empty mask handled by `max(Σw, 1)`.

### Insertion point

- **Final output (recommended) [V + P]:** the only place with targets, next to `crop_step.py:311`. About 0.3 M elements per crop, ≈ 30 MB for K = 4 with autograd, against 8.5 GiB measured peak on a 15 GiB T4: **OOM risk low** (elementwise, no forward pass).
- Intermediate features: no teacher target (128-d learned space). Not feasible.
- Multi-scale (pooled 14²): the only target would be Δ`feats`, the student's own input: mostly input consistency over time. Low value.

### Interactions

- **vs reconstruction [M]:** they agree at pred = target and conflict only when the target is unreachable (the convex-hull limit), trading per-frame accuracy for matched change. **[E]** The temporal term holds 24 % of the loss while Exp 3 loses on boundaries; its cost is unmeasured (no λ_temporal = 0 run).
- **vs existing temporal loss:** A' complements it (magnitude vs direction); C duplicates it.
- **vs RGB-gated (E4/E5):** in static RGB regions VideoMAE features can still change (context); there the gated loss pushes change to 0 and TGM toward the teacher's change: a direct conflict, the T01 failure mode.

### Files that would change (not now; `crop_step.py` / `crop_train.py` are Monzir's T15 code)

New `anyup/data/training/temporal_gradient_matching.py` + `tests/test_temporal_gradient_matching.py`; `crop_step.py` (`crop_losses`, `LAMBDAS`); `crop_train.py` (`CropTrainConfig`: `lambda_tgm`, `tgm_mode`, `tgm_tau_q`, `tgm_soft`; `lambdas()`, `STEP_COLS`, `validate`, TensorBoard keys); `crop_report.py` (`_metrics`: TGM variants, motion split by teacher change; loss-share check); `monitor.py` (check that `step_end` accepts a new key: **not verified**); `training/Train_3D_crop.ipynb` cell 2. `Train_3D_full.ipynb` unchanged (old baseline).

### Pseudocode [P]

```python
def tgm_loss(pred, gt, mode="vec_mag", tau=None, soft_sigma=None, eps=1e-6):
    """pred, gt: (B, C, t, h, w); returns a 0-dim float32 tensor."""
    if pred.shape != gt.shape or pred.dim() != 5: raise ValueError(...)
    if pred.shape[2] < 2: return pred.new_zeros((), dtype=torch.float32)   # no pair
    p = F.normalize(pred.float(), dim=1); g = F.normalize(gt.float(), dim=1)
    dp, dg = p[:, :, 1:] - p[:, :, :-1], g[:, :, 1:] - g[:, :, :-1]        # (B, C, t-1, h, w)
    if mode == "abs":       err = (smooth_abs(dp, eps) - dg.abs()).abs().mean(1, keepdim=True)
    elif mode == "vec_mag": err = (smooth_norm(dp, eps) - dg.norm(dim=1, keepdim=True)).abs()
    elif mode == "signed":  err = (dp - dg).abs().mean(1, keepdim=True)
    w = torch.ones_like(err)                                               # (B, 1, t-1, h, w)
    if tau is not None:
        d = dg.norm(dim=1, keepdim=True).detach()
        w = torch.exp(-d / soft_sigma) if soft_sigma else (d < tau).float()
    return (err * w).sum() / w.sum().clamp_min(1.0)
# crop_losses: tgm = sum(tgm_loss(slice_pred(pred, off_items[k], g), gts[k]) for k in range(K)) / K
```

**[M] Gradient caveat:** `d|x|/dx = 0` at x = 0. Under bf16 autocast two nearly equal tubelet outputs can round to the same value, giving Δ = 0 and **no gradient for a frozen prediction**, the case to fix (motion 0.06 at init). Hence smooth abs / norm (`sqrt(x² + eps²)`) and float32 for the temporal math.

### Proposed ablations (T15 protocol: 3000 steps, same init, seed, `item_seed` order, crop-offset generator, other λ; ≈ 7 h each on Kaggle 2 × T4)

- **Step 0 (no training):** all TGM variants as metrics on init / step-3000 / bilinear outputs of the `crop_report` clips: do they separate the models?
- **E−1:** existing objective with λ_temporal = 0 (what the temporal term buys or costs).
- **E0:** existing objective (signed matching already in). **Needs a new run from `anyup_paper.pth`** (D-058): `t15_check_01` started from the multi-backbone weights and is a debug run only.
- **E1:** E0 + A'. **E1b:** E0 + A.
- **E2:** E0 + masked / soft-weighted A'.
- **E3:** C replacing the existing term.
- **E4 / E5:** only with a stated reason.
- λ_TGM: match the new term's initial share to a fixed fraction, or keep the total temporal share at ≈ 24 %. One seed per run; flag differences below the step-to-step noise.
- Metrics: spatial (rec / cos on val crops; Exp 3 J&F on V-JEPA 2.1 with **F separately**, D-056); temporal consistency (Exp 2 temporal cosine **with** the motion ratio); temporal error (`tmp`, A, A', signed L1 for every model); moving objects (all metrics split at the top 10 % of ‖Δn(G)‖); stability (grad norm, clip rate, term shares, NaN); cost (s/step, peak GiB).

### Risks

1. **[V]** One pair per window at T = 4; more pairs need T = 8 (does not fit, D-047) or `windows_per_clip = 2` (still one pair each).
2. **[M]** Magnitude-only matching rewards wrong-direction change unless a signed term stays.
3. **[M]** Zero gradient at Δ = 0 under bf16.
4. **[M + E]** The mask removes supervision at boundaries, where Exp 3 loses.
5. **[V + M]** Convex-hull limit: part of the under-motion may be architectural, not the loss. _(2026-12-17 [M]: bilinear output is also a convex combination of the input tokens (same tubelet) and reaches motion 0.80×, so the hull allows at least 0.80×; it cannot alone explain 0.37×. It mainly limits fine spatial detail.)_
6. **[E]** Matching the teacher's changes also imitates VideoMAE's own temporal feature noise.
7. **[V]** Exp 3's main gap (0.680 vs 0.766, boundaries) is spatial; TGM is unlikely to close it.

### Recommendation [P]

Don't port TGM as written. In order: Step 0 → E−1 → if under-motion still shows, E1 (A' with smooth norm, n(·), float32, on top of the existing signed loss). E2 / E3 secondary; E4 / E5 only to document the conflict.

## Q&A (decisions agreed before implementation)

_Round 1 open (2026-12-17). Questions 2–7 come from the TGM analysis above._

| # | Question | Answer |
|---|---|---|
| 1 | Which related works / fields to survey besides TGM (video feature upsampling, video depth / video super-resolution temporal losses, flow-warped consistency, self-supervised video correspondence, …)? | Muaaz picks the papers himself (2026-12-17). |
| 2 | Run Step 0 first (TGM variants as metrics on the existing init / step-3000 / bilinear outputs, no training)? | **Yes** (Muaaz, 2026-12-17): add the TGM variants (A, A', C) as metrics to `crop_report._metrics`, inference only. |
| 3 | Add E−1 (existing objective with λ_temporal = 0)? | **Yes** (Muaaz, 2026-12-17), as a measurement, not a candidate model; 3000 steps (≈ 7 h, Kaggle 2 × T4), same protocol as E0. Runs **after** Monzir's B2 check and the new E0 baseline from `anyup_paper.pth` (D-058). Muaaz's first concern (λ = 0 makes the model image-oriented) was discussed: the targets are VideoMAE features (16 frames encoded jointly) and the 3D layers stay, so the run measures what the temporal term adds. |
| 4 | Which variants go into runs: A' (vector magnitude), A (per channel), B (masked / soft), C (signed L1 as replacement), E4 / E5 (RGB-gated)? | **A' only** (Muaaz, 2026-12-17): run E1 = E0 + A' (smooth norm, n(·), float32, on top of the existing signed loss). E1b, E2, E3, E4/E5 dropped for now (B / C only if A' gives a reason). T08 runs: E0, E−1, E1. Step 0 still scores A, A', C as metrics. Confirmed after discussing "A' replaces the current loss": A' is not TGM (the faithful port is A), and A' alone ignores direction (flicker risk); the current signed loss does cover size but, under squared error and an uncertain direction, rewards damped motion (frozen init 0.189 < bilinear 0.226), which A' counters. **Keep the current loss, add A' on top.** |
| 5 | Rule for λ_TGM: match the new term's initial share, or keep the total temporal share at ≈ 24 %? | **Keep the total temporal share at ≈ 24 %, split evenly: current loss 12 % / A' 12 %** (Muaaz, 2026-12-17). Rec / inp / sc keep E0's weights, so E1 differs from E0 only in the kind of temporal push. λ values computed from measured loss values (no trial runs); **Q5a:** calibrate the shares on **E0's final checkpoint** (same val clips as `crop_report`; A' is largest at the frozen init, so calibrating there would make λ_A' too small). Rough guide: λ_temporal 0.2 → ≈ 0.1. **Q5b:** A' uses the **same 0 → full ramp over 1000 steps** as the current temporal loss (Muaaz, 2026-12-17). |
| 6 | Success criterion: Exp 3 J&F (and F) on V-JEPA 2.1 (D-056), motion ratio, temporal error, or a mix? | **Main score + guardrails** (Muaaz, 2026-12-17). Main: Exp 3 J&F on V-JEPA 2.1 (D-056), F reported separately; per-clip paired Wilcoxon (`anyup.metrics`). Guardrails: motion closer to 1 **and** temporal error not worse; rec and Exp 2 temporal cosine not worse. One seed: differences below the step-to-step noise count as no change. **Tie-break:** if motion improves but J&F drops **within noise**, motion wins (keep A'); a J&F drop beyond noise rejects it. |
| 7 | Where and how long: Kaggle 2 × T4, 3000-step check runs (≈ 7 h each), one seed? | **Kaggle 2 × T4, 3000 steps, one seed** (Muaaz, 2026-12-17), T15 protocol, for E0, E−1, E1 (≈ 21 h GPU + Exp 3 per final checkpoint). If E1 is promising but borderline: repeat only E0 and E1 longer or with a second seed. OOM risk for E1 low (≈ 30 MB vs 8.5 GiB peak); estimate shown again before E1 runs. |
| 8 | Agree with Monzir first (T15 code is his; the runs use his pipeline)? | **Yes, message Monzir before any code** (Muaaz, 2026-12-17). Points: shared E0 baseline (run once), T08 runs wait in his order step 3, temporal λ ownership (0.2 → ≈ 0.1 under the 12/12 split), Kaggle account / quota for ≈ 21 h, and `crop_report.py` overlap with his B2 row. Draft written in chat 2026-12-17; his answers go here. |
| 9 | Branch name. | **`feat/t08-temporal-loss`** (Muaaz, 2026-12-17), one branch for the free test measures, the A' loss and its config; all 3 runs use it. Created **after Monzir answers** (Q8), from `main` after his B2 change to `crop_report.py` if that lands first. |
| 10 | Order vs Monzir's issues v2: wait for his B2 check (per-frame AnyUp 2D row, blurred start) and his B1 run (V-JEPA 2.1 teacher) before any T08 run, or run Step 0 now (no training, no GPU-memory cost beyond inference)? | **Follow Monzir's order (issues v2 E)** (Muaaz, 2026-12-17): (1) per-frame AnyUp 2D row (B2), (2) short V-JEPA 2.1 teacher run (B1), (3) tuning, where T08's training runs (E0 baseline, E−1, variants) belong. Step 0 (free test) can run alongside (1): both only add metrics / rows to `crop_report`. |
| 11 | Include `data_fps` 15 (v2 B5: more motion per pair) as a T08 variable, or leave it to Monzir's tuning list? | **Leave it to Monzir's tuning list** (Muaaz, 2026-12-17). T08 tests only the loss; all T08 runs use whatever `data_fps` is settled before them (his order step 3), so E0 / E−1 / E1 stay comparable. |

## Design

_After Q&A._

## Steps

_After Q&A._

## Tests / Regression Checks

_After Q&A._

## Done When

_After Q&A._

## Implementation Log

- 2026-12-17 — Task created (status todo), at Muaaz's request: "we need to look into the temporal loss, we might decide to change it, so lambda tuning comes last". Checked first: Monzir has no task that reviews the temporal loss. His P2 plan only lists the temporal weight and warm-up as tuning candidates (`docs/plan/P2_optimization/plan.md`, Follow-ups). D-060.
- 2026-12-17 — **TGM feasibility analysis added** (section "Related work 1"), at Muaaz's request ("Analyze the feasibility of integrating Temporal Gradient Matching … do not modify any code"). Read: `anyup/model.py`, `modules/cross_attention3d.py`, `attention_masking3d.py`, `feature_unification3d.py`, `loss.py`, `data/training/crop_step.py`, `crop_train.py`, `clip_dataset.py`, `temporal_dynamics_loss.py`, `losses.py`, `crop_report.py`, `Train_3D_full.ipynb`, the HF VideoMAE config / code. Main findings: the current temporal loss is already signed feature-space TGM; the RGB-gated loss is not in the objective; one tubelet pair per window at T = 4; under-motion 0.37× is the gap a vector-magnitude term (A') would target. No code changed. Status todo → Q&A; Q&A round 1 rewritten from the analysis (Q2–Q7 new; old Q2 "comparison or runs" folded into Q2–Q4, old Q3 → Q6, old Q4/Q5 → Q9/Q8).
- 2026-12-17 — **Updated after pulling Monzir's `9a13a37`** (his D-057 – D-059, issues v2). This task's decision entry renumbered D-057 → **D-060** (his D-057 landed first). Starting point gains his D-058 / B2 / B4 / B5 / E points; E0 now needs a new run from `anyup_paper.pth` (`t15_check_01` = multi-backbone init, debug only); Q10 (order vs his B1 / B2 work) and Q11 (`data_fps` 15) added.
- 2026-12-17 — **Q&A round 1 answered** (Muaaz), D-062. Q1: Muaaz picks further papers. Q2: free test yes. Q3: E−1 kept, after B2 + E0 (his concern "λ = 0 makes it image-oriented" discussed: targets are jointly encoded VideoMAE features, 3D layers stay). Q4: A' only, **on top of** the current loss (he first proposed A' as a replacement; discussed: A' is not TGM and ignores direction; the current loss covers size but its squared error rewards damped motion under uncertainty). Q5: 12 / 12 split of the 24 % temporal share; Q5a calibrate on E0's final checkpoint; Q5b same 1000-step ramp. Q6: Exp 3 J&F main + guardrails, motion wins within noise. Q7: Kaggle 2 × T4, 3000 steps, one seed. Q8: message Monzir first (draft in chat). Q9: `feat/t08-temporal-loss`, after his answer. Q10: follow his order. Q11: fps to his list. Risk 5 note added (convex hull allows ≥ 0.80× motion, as bilinear shows). **Open:** Monzir's answers (Q8: shared E0, `crop_report` order, λ owner, Kaggle account, edits in his files); the "within noise" threshold (Q6), once E0 numbers exist. Design / Steps / Tests / Done When follow after his answers.
