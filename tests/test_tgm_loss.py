"""tests/test_tgm_loss.py — T08_training: A' (tgm_mag_loss) and the A / C report metrics (CPU)."""
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from anyup.data.training.tgm_loss import tgm_abs, tgm_mag_loss, tgm_signed


def _pair(seed=0, shape=(2, 8, 2, 3, 3)):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g), torch.randn(shape, generator=g)   # (B, C, t, H, W)


def _dn(x):
    """Δ of the unit-normalized features along t: (B, C, t-1, H, W)."""
    n = F.normalize(x, dim=1)
    return n[:, :, 1:] - n[:, :, :-1]


@pytest.mark.parametrize("fn", [tgm_mag_loss, tgm_abs, tgm_signed])
def test_zero_when_equal_and_scale_free(fn):
    _, gt = _pair()
    assert float(fn(gt.clone(), gt)) == pytest.approx(0, abs=1e-7)
    assert float(fn(3 * gt, gt)) == pytest.approx(0, abs=1e-6)                # unit per location: scale-free


def test_frozen_pred_value_and_finite_zero_gradient():
    """Δn(pred) = 0: loss = mean ‖Δn(gt)‖; gradient 0 and finite (no direction to push in; the signed loss does)."""
    _, gt = _pair()
    frozen = gt[:, :, :1].repeat(1, 1, 2, 1, 1).clone().requires_grad_(True)  # same vector at both tubelets
    loss = tgm_mag_loss(frozen, gt)
    assert float(loss) == pytest.approx(float(_dn(gt).norm(dim=1).mean()), rel=1e-5)
    loss.backward()
    assert torch.isfinite(frozen.grad).all()
    assert float(frozen.grad.abs().max()) == 0.0


def test_nearly_frozen_pred_gets_pushed_to_move_more():
    """Δn(pred) ≈ 0.06 Δn(gt) (T15 init's motion): non-zero gradient; one SGD step lowers the loss, raises motion."""
    _, gt = _pair(1)
    base = gt[:, :, :1]
    pred = torch.cat([base, base + 0.06 * (gt[:, :, 1:] - base)], dim=2).clone().requires_grad_(True)
    loss = tgm_mag_loss(pred, gt)
    loss.backward()
    assert float(pred.grad.abs().max()) > 0
    with torch.no_grad():
        moved = pred - 0.5 * pred.grad
    assert float(tgm_mag_loss(moved, gt)) < float(loss)
    assert float(_dn(moved).norm(dim=1).mean()) > float(_dn(pred.detach()).norm(dim=1).mean())


def test_direction_blind_documented():
    """Same amount of change, opposite direction: A' = 0. This is why the signed temporal loss stays next to it."""
    _, gt = _pair(2)
    n = F.normalize(gt, dim=1)
    pred = torch.stack([n[:, :, 1], n[:, :, 0]], dim=2)                         # tubelets swapped: Δ = −Δgt
    assert torch.allclose(_dn(pred), -_dn(gt), atol=1e-6)
    assert float(tgm_mag_loss(pred, gt)) == pytest.approx(0, abs=1e-6)
    assert float(tgm_signed(pred, gt)) > 0.1


@pytest.mark.parametrize("fn", [tgm_mag_loss, tgm_abs, tgm_signed])
def test_single_tubelet_is_zero_not_nan(fn):
    pred, gt = _pair(shape=(1, 4, 1, 2, 2))
    out = fn(pred, gt)
    assert out.dim() == 0 and out.dtype == torch.float32 and float(out) == 0.0


@pytest.mark.parametrize("fn", [tgm_mag_loss, tgm_abs, tgm_signed])
def test_shape_errors(fn):
    pred, gt = _pair()
    with pytest.raises(ValueError, match=fn.__name__):
        fn(pred, gt[:, :4])
    with pytest.raises(ValueError, match=fn.__name__):
        fn(pred[0], gt[0])


def test_bf16_input_gives_float32_and_finite_gradient():
    pred, gt = _pair(3)
    pred = pred.bfloat16().requires_grad_(True)
    loss = tgm_mag_loss(pred, gt.bfloat16())
    assert loss.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(pred.grad.float()).all()


def test_metrics_order_and_hand_value():
    """A ≤ C (reverse triangle inequality, per element); A' on a 1-location example by hand."""
    pred, gt = _pair(4)
    assert float(tgm_abs(pred, gt)) <= float(tgm_signed(pred, gt)) + 1e-7
    # one location, C = 2: pred goes e1 -> e2 (‖Δ‖ = √2), gt stays e1 (‖Δ‖ = 0): A' = √2
    e1, e2 = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    p = torch.stack([e1, e2], dim=1).view(1, 2, 2, 1, 1)                       # (B=1, C=2, t=2, 1, 1)
    g = torch.stack([e1, e1], dim=1).view(1, 2, 2, 1, 1)
    assert float(tgm_mag_loss(p, g)) == pytest.approx(2 ** 0.5, rel=1e-6)
    assert float(tgm_signed(p, g)) == pytest.approx(1.0, rel=1e-6)             # |Δ| = (1, 1), mean over C
    assert float(tgm_abs(p, g)) == pytest.approx(1.0, rel=1e-6)
