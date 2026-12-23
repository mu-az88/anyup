"""Temporal-gradient-matching terms (T08_training design, implemented in T22, D-076).

TGM (Video Depth Anything, CVPR 2025) matches how much the prediction changes between frames to how much the
target changes. Ours works on features: n = unit length per location, Δ = change between consecutive tubelets.

    tgm_mag_loss  A'  | ‖Δn(P)‖₂ − ‖Δn(G)‖₂ |      the training term: size of the change, per location
    tgm_abs       A   | |Δn(P)| − |Δn(G)| | per channel   report metric (the faithful TGM port)
    tgm_signed    C   | Δn(P) − Δn(G) |  (L1)          report metric

The existing temporal loss (temporal_dynamics_loss, ‖Δn(P) − Δn(G)‖²) already matches the signed change; A' adds
the magnitude, aimed at the measured under-motion (student changes at 0.37× the teacher's rate, T15).
pred, gt: (B, C, t, h, w), same shape. Computed in float32 also under bf16 autocast. t < 2 → 0 (no pair).
"""
import torch
import torch.nn.functional as F


def _deltas(pred: torch.Tensor, gt: torch.Tensor, name: str):
    if pred.dim() != 5 or pred.shape != gt.shape:
        raise ValueError(f"{name}: pred and gt must both be (B, C, t, h, w) with the same shape, "
                         f"got {tuple(pred.shape)} and {tuple(gt.shape)}")
    p = F.normalize(pred.float(), dim=1)
    g = F.normalize(gt.float(), dim=1)
    return p[:, :, 1:] - p[:, :, :-1], g[:, :, 1:] - g[:, :, :-1]          # (B, C, t-1, h, w) each


def _zero(pred):
    return torch.zeros((), device=pred.device, dtype=torch.float32)


def tgm_mag_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """A': mean over (B, t-1, h, w) of | ‖Δn(pred)‖ − ‖Δn(gt)‖ |. Range [0, 2]. 0-dim float32."""
    dp, dg = _deltas(pred, gt, "tgm_mag_loss")
    if dp.shape[2] == 0:
        return _zero(pred)
    return (torch.linalg.vector_norm(dp, dim=1) - torch.linalg.vector_norm(dg, dim=1)).abs().mean()


def tgm_abs(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """A (metric): mean over (B, C, t-1, h, w) of | |Δn(pred)| − |Δn(gt)| |."""
    dp, dg = _deltas(pred, gt, "tgm_abs")
    return _zero(pred) if dp.shape[2] == 0 else (dp.abs() - dg.abs()).abs().mean()


def tgm_signed(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """C (metric): mean over (B, C, t-1, h, w) of | Δn(pred) − Δn(gt) |."""
    dp, dg = _deltas(pred, gt, "tgm_signed")
    return _zero(pred) if dp.shape[2] == 0 else (dp - dg).abs().mean()
