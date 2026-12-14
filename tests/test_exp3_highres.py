"""T16: local label propagation (anyup.davis.propagate_labels_local) and anyup.exp3_highres. CPU, no download."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from anyup import davis
from anyup.backbones import BackboneOutput
from anyup.exp3_highres import clip_sizes, hold_frames, upsample_clip
from anyup.model import AnyUp
from anyup.upsamplers import ANYUP3D_ARCH, UpsamplerLoader
from anyup.video import TensorSource

T, C, H, W = 9, 16, 10, 14


def _case():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(1, C, H, W, generator=g)
    feats = base + 0.5 * torch.randn(T, C, H, W, generator=g)
    ann = np.zeros((40, 56), np.uint8)
    ann[4:20, 8:24] = 1
    ann[24:36, 32:50] = 2
    return feats, ann


def _reference(feats, ann, tau, k, n_last, radius):
    """Dense version written after the DINOv3 notebook: full affinity, mask, top-k, softmax, queue. → (T, H, W) ids."""
    f = F.normalize(feats, dim=1).flatten(2).transpose(1, 2)                          # (T, N, C)
    yx = torch.stack(torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij"), -1).reshape(-1, 2).float()
    near = torch.cdist(yx, yx) <= radius + 1e-4                                       # (N, N)
    lab = [davis._label_maps_frame0(ann, int(ann.max()), H, W).T]                     # (N, M)
    for t in range(1, T):
        ctx = [0] + list(range(max(1, t - n_last), t))
        dot = torch.cat([(f[t] @ f[s].T).masked_fill(~near, -torch.inf) for s in ctx], 1)
        v, i = dot.topk(k, 1)
        lab.append((torch.cat([lab[s] for s in ctx])[i] * F.softmax(v / tau, 1)[..., None]).sum(1))
    return torch.stack(lab).argmax(-1).view(T, H, W)


@pytest.mark.parametrize("tile", [3, 5, 32])
@pytest.mark.parametrize("radius", [2, 4, 100])
def test_matches_dense_reference(radius, tile):
    feats, ann = _case()
    ref = _reference(feats, ann, 0.2, 5, 3, radius)
    got = davis.propagate_labels_local(feats, ann, 0.2, 5, 3, radius=radius, tile=tile, out_size=(H, W), minmax=False)
    assert got.shape == (T, H, W) and (got.long() == ref).float().mean() > 0.995      # float rounding may flip an exact tie


def test_no_radius_equals_old_propagation():
    feats, ann = _case()
    old = davis.propagate_labels(feats, ann, tau=0.07, top_k=7, n_last=4)
    new = davis.propagate_labels_local(feats, ann, 0.07, 7, 4, radius=None, tile=6, out_size=(H, W), minmax=False)
    assert (new.long() == old).float().mean() > 0.995


def test_two_devices_same_result():
    feats, ann = _case()
    one = davis.propagate_labels_local(feats, ann, radius=3, tile=4)
    two = davis.propagate_labels_local(feats, ann, radius=3, tile=4, devices=["cpu", "cpu"])
    assert torch.equal(one, two) and one.shape == (T, *ann.shape) and one.dtype == torch.uint8
    assert np.array_equal(one[0].numpy(), ann)


def test_static_features_keep_the_mask():
    feats, ann = _case()
    pred = davis.propagate_labels_local(feats[:1].repeat(T, 1, 1, 1), ann, tau=0.01, top_k=1, radius=3)
    assert (pred[-1].numpy() == ann).mean() > 0.9


def test_clip_sizes():
    s = clip_sizes((480, 854))
    assert s.input == (480, 864) and s.grid == (30, 54) and s.output == (120, 216)
    assert clip_sizes((854, 480)).input == (864, 480)


def test_hold_frames():
    assert hold_frames(torch.arange(3)[:, None, None], 5, 2).flatten().tolist() == [0, 0, 1, 1, 2]


def _chunks(video, h, w, size):
    g = torch.Generator().manual_seed(1)
    out = []
    for a in range(0, len(video), 16):
        fidx = list(range(a, min(a + 16, len(video)), 2))
        out.append(BackboneOutput(torch.randn(len(fidx), C, h, w, generator=g),
                                  F.interpolate(video[fidx], size=size, mode="bilinear"), dict(frame_index=fidx)))
    return out


def test_upsample_clip_shapes_and_order():
    video = torch.rand(19, 3, 32, 48)
    chunks = _chunks(video, 2, 3, (8, 12))
    up = UpsamplerLoader.load("bilinear", device="cpu")
    out = upsample_clip(up, chunks, TensorSource(video), (8, 12), frames_per_call=3)
    want = F.interpolate(torch.cat([c.features for c in chunks]), size=(8, 12), mode="bilinear")
    assert out.shape == (10, C, 8, 12) and torch.allclose(out, want, atol=1e-6)


def test_upsample_clip_anyup3d(tmp_path):
    """The real AnyUp3D path (random weights): 2 guide frames per feature frame, also for the short last call."""
    torch.manual_seed(0)
    torch.save({"anyup": AnyUp(**ANYUP3D_ARCH).state_dict(), "global_step": 1}, tmp_path / "a.pth")
    up = UpsamplerLoader.load("anyup3d", ckpt_path=str(tmp_path / "a.pth"), device="cpu", q_chunk_size=64)
    video = torch.rand(19, 3, 32, 48)
    out = upsample_clip(up, _chunks(video, 4, 6, (8, 12)), TensorSource(video), (8, 12), frames_per_call=4)
    assert out.shape == (10, C, 8, 12) and torch.isfinite(out).all()
