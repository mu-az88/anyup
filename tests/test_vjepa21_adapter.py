"""T16: V-JEPA 2.1 adapter (anyup.backbones.VJEPA21Adapter) with a fake encoder. CPU, no download."""
import pytest
import torch
import torch.nn as nn

from anyup.backbones import BackboneLoader, VJEPA21Adapter
from anyup.video import TensorSource, iter_backbone_chunks


class FakeEncoder(nn.Module):
    """Same interface as the official one: (1, 3, T, H, W) → (1, T/2·H/16·W/16, C), tokens in (t, h, w) order.
    Channels 0-2 = mean RGB of the token's 2×16×16 block, the rest 0."""

    def forward(self, x):
        y = nn.functional.avg_pool3d(x, (min(2, x.shape[2]), 16, 16)).flatten(2).transpose(1, 2)      # (1, N, 3)
        return nn.functional.pad(y, (0, 1024 - 3))


@pytest.fixture
def bb(monkeypatch):
    monkeypatch.setattr(VJEPA21Adapter, "_build", lambda self, *a: FakeEncoder())
    return BackboneLoader.load("vjepa21", device="cpu", input_size=(64, 96), guide_size=32)


def test_shapes_and_frame_index(bb):
    out = bb(torch.rand(16, 3, 64, 96))
    assert out.features.shape == (8, 1024, 4, 6) and out.guide.shape == (8, 3, 32, 32)
    assert out.meta["frame_index"] == list(range(0, 16, 2))


def test_layout_is_t_h_w(bb):
    # changing one block (tubelet 3, row 1, column 4) changes only that feature cell
    a = torch.rand(16, 3, 64, 96)
    b = a.clone()
    b[6:8, :, 16:32, 64:80] = 0
    d = (bb(a).features - bb(b).features).abs().sum(1)                               # (8, 4, 6)
    assert d[3, 1, 4] > 0 and int((d > 0).sum()) == 1


def test_every_frame_covered_with_padding(bb):
    chunks = list(iter_backbone_chunks(bb, TensorSource(torch.rand(19, 3, 64, 96)), chunk_size=16))
    assert [f for c in chunks for f in c.meta["frame_index"]] == list(range(0, 19, 2))


def test_wrong_input_raises(bb):
    with pytest.raises(ValueError):
        bb(torch.rand(8, 3, 64, 96))
    with pytest.raises(ValueError):
        BackboneLoader.load("vjepa21", device="cpu", input_size=450)


def test_per_frame_mode(bb):
    bb.set_temporal_mode("per_frame")
    v = torch.rand(5, 3, 64, 96)
    out = bb(v)
    assert out.features.shape == (5, 1024, 4, 6) and out.meta["frame_index"] == list(range(5))
    assert torch.allclose(out.features[3], bb(v[3:4]).features[0], atol=1e-6)        # frames never mix
    chunks = list(iter_backbone_chunks(bb, TensorSource(v), chunk_size=2))
    assert [f for c in chunks for f in c.meta["frame_index"]] == list(range(5))
    bb.set_temporal_mode("clip")
    assert bb(torch.rand(16, 3, 64, 96)).features.shape[0] == 8
