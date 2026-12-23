"""tests/test_tgm_loss.py — T22: A' temporal-magnitude term and the two report metrics (CPU)."""
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from anyup.data.training.tgm_loss import tgm_abs, tgm_mag_loss, tgm_signed


def _rand(*s, seed=0):
    return torch.randn(*s, generator=torch.Generator().manual_seed(seed))


def test_zero_when_equal_and_for_one_frame():
    g = _rand(2, 8, 3, 4, 4)
    for f in (tgm_mag_loss, tgm_abs, tgm_signed):
        assert f(g, g).item() == 0
        assert f(g[:, :, :1], g[:, :, :1]).item() == 0                     # t = 1: no pair, no NaN
        assert f(g * 3.0, g).item() == pytest.approx(0, abs=1e-6)          # scale per location does not matter


def test_value_against_a_hand_computation():
    p, g = _rand(1, 5, 2, 3, 3, seed=1), _rand(1, 5, 2, 3, 3, seed=2)
    dp = F.normalize(p, dim=1)[:, :, 1] - F.normalize(p, dim=1)[:, :, 0]   # (1, 5, 3, 3)
    dg = F.normalize(g, dim=1)[:, :, 1] - F.normalize(g, dim=1)[:, :, 0]
    want = (dp.norm(dim=1) - dg.norm(dim=1)).abs().mean()
    assert tgm_mag_loss(p, g).item() == pytest.approx(want.item(), rel=1e-6)
    assert tgm_signed(p, g).item() == pytest.approx((dp - dg).abs().mean().item(), rel=1e-6)


def test_frozen_prediction_is_penalized_by_magnitude():
    """A frozen output (no change over time) costs the teacher's whole change in A'; the signed loss alone can
    be smaller for a frozen output than for a moving but wrong one — A' targets the under-motion."""
    g = _rand(1, 16, 2, 4, 4, seed=3)
    frozen = g[:, :, :1].repeat(1, 1, 2, 1, 1)
    dg = F.normalize(g, dim=1)[:, :, 1] - F.normalize(g, dim=1)[:, :, 0]
    assert tgm_mag_loss(frozen, g).item() == pytest.approx(dg.norm(dim=1).mean().item(), rel=1e-6)


def test_gradient_only_to_pred_finite_and_bf16_input():
    p = _rand(1, 8, 2, 3, 3, seed=4).requires_grad_()
    g = _rand(1, 8, 2, 3, 3, seed=5)
    loss = tgm_mag_loss(p.bfloat16(), g.bfloat16())
    assert loss.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    still = g[:, :, :1].repeat(1, 1, 2, 1, 1).clone().requires_grad_()      # Δp = 0: norm gradient must stay finite
    tgm_mag_loss(still, g).backward()
    assert torch.isfinite(still.grad).all()


def test_shape_errors_name_the_function():
    with pytest.raises(ValueError, match="tgm_mag_loss"):
        tgm_mag_loss(torch.rand(1, 4, 2, 3, 3), torch.rand(1, 4, 2, 3, 4))
    with pytest.raises(ValueError, match="tgm_abs"):
        tgm_abs(torch.rand(4, 2, 3, 3), torch.rand(4, 2, 3, 3))
