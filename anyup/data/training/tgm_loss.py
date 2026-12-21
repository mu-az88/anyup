"""Temporal-magnitude term A' and the TGM report metrics (T08_training, D-062 / D-063).

TGM = Temporal Gradient Matching (Video Depth Anything, CVPR 2025). With Δx = x[:, :, 1:] − x[:, :, :-1]
along the tubelet axis and n = unit length per location (as in `temporal_dynamics_loss`):

    tgm_mag_loss (A', training term)   mean over (B, pairs, H, W) of | ‖Δn(pred)‖ − ‖Δn(gt)‖ |
    tgm_abs      (A,  report metric)   mean over (B, C, pairs, H, W) of | |Δn(pred)| − |Δn(gt)| |   (faithful TGM port)
    tgm_signed   (C,  report metric)   mean over (B, C, pairs, H, W) of | Δn(pred) − Δn(gt) |

A' asks "change as much as the teacher" and ignores direction, so it is only used next to the signed
`temporal_dynamics_loss`. Plain norm (T08 Q17): at Δn(pred) = 0 its gradient is 0 and finite (no direction to
push in); there the signed loss gives the push. Values per location lie in [0, 2]. Computed in float32, also
under bf16 autocast. Every function returns a 0-dim float32 tensor (0 when there is no tubelet pair).
"""
import torch
import torch.nn.functional as F


def _deltas(pred, gt, name):
    """pred, gt (B, C, t, H, W) -> (Δn(pred), Δn(gt)), each (B, C, t-1, H, W) float32; None if t < 2."""
    if pred.shape != gt.shape:
        raise ValueError(f"{name}: shape mismatch pred {tuple(pred.shape)} vs gt {tuple(gt.shape)}")
    if pred.dim() != 5:
        raise ValueError(f"{name}: expected (B, C, T_tok, H, W), got {tuple(pred.shape)}")
    if pred.shape[2] < 2:                          # one tubelet: no pair (avoids NaN from an empty mean)
        return None
    p = F.normalize(pred.float(), dim=1)           # (B, C, t, H, W), unit per location, float32
    g = F.normalize(gt.float(), dim=1)
    return p[:, :, 1:] - p[:, :, :-1], g[:, :, 1:] - g[:, :, :-1]


def tgm_mag_loss(pred, gt):
    """A': match the amount of change per location. pred, gt (B, C, T_tok, H, W)."""
    d = _deltas(pred, gt, "tgm_mag_loss")
    if d is None:
        return pred.new_zeros((), dtype=torch.float32)
    dp, dg = d
    return (torch.linalg.vector_norm(dp, dim=1) - torch.linalg.vector_norm(dg, dim=1)).abs().mean()   # (B, t-1, H, W) -> 0-dim


def tgm_abs(pred, gt):
    """A (report metric): per-channel change size, sign ignored."""
    d = _deltas(pred, gt, "tgm_abs")
    if d is None:
        return pred.new_zeros((), dtype=torch.float32)
    dp, dg = d
    return (dp.abs() - dg.abs()).abs().mean()


def tgm_signed(pred, gt):
    """C (report metric): signed L1 on the change."""
    d = _deltas(pred, gt, "tgm_signed")
    if d is None:
        return pred.new_zeros((), dtype=torch.float32)
    dp, dg = d
    return (dp - dg).abs().mean()
