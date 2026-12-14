"""T16: anyup.exp3_diagnosis with a fake encoder. CPU, no download."""
import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from anyup import davis
from anyup import exp3_diagnosis as dg
from anyup.backbones import BackboneLoader, VJEPA21Adapter
from anyup.exp3_highres import ClipSizes
from anyup.video import TensorSource

SZ = ClipSizes((64, 96), (4, 6), (16, 24))


class FakeEncoder(nn.Module):
    """Tokens = mean RGB of their block (t, h, w order). training=True: four copies, scaled 1..4, the last = normal output × 4."""

    def forward(self, x, training=False):
        y = F.avg_pool3d(x, (min(2, x.shape[2]), 16, 16)).flatten(2).transpose(1, 2)                     # (B, N, 3)
        y = F.pad(y, (0, 1024 - 3))
        return torch.cat([y * k for k in (1, 2, 3, 4)], 2) if training else y


@pytest.fixture
def bb(monkeypatch):
    monkeypatch.setattr(VJEPA21Adapter, "_build", lambda self, *a: FakeEncoder())
    return BackboneLoader.load("vjepa21", device="cpu", input_size=(64, 96))


def _clip(T=19):
    gt = np.zeros((T, 64, 96), np.uint8)
    gt[:, 0:32, 0:48] = 1
    gt[:, 32:64, 64:96] = 2
    return TensorSource(torch.rand(T, 3, 64, 96, generator=torch.Generator().manual_seed(0))), gt


def test_feeds_give_one_feature_per_frame(bb):
    src, _ = _clip()
    layers = dg.vjepa_image_layers(bb.model, src, SZ, "cpu", batch=4)
    assert layers.shape == (19, 4096, 4, 6)
    img = layers[:, :1024]
    for fpc, batch in ((1, 4), (8, 1)):                # the fake encoder has no attention: all feeds must give the same features
        assert torch.allclose(dg.vjepa_repeated(bb.model, src, SZ, "cpu", fpc, batch), img, atol=1e-5)
    bb.set_temporal_mode("per_frame")                  # last block = the adapter's output (the base run)
    assert torch.allclose(layers[:, 3072:] / 4, bb(src.frames).features, atol=1e-5)


def test_published_code_agrees_with_ours():
    g = torch.Generator().manual_seed(0)
    feats = torch.randn(1, 16, 8, 12, generator=g) + 0.5 * torch.randn(9, 16, 8, 12, generator=g)
    ann = np.zeros((32, 48), np.uint8)
    ann[4:20, 4:20] = 1
    ann[20:32, 28:44] = 2
    s = dict(tau=0.2, top_k=5, n_last=4, radius=3)
    theirs = dg.dinov3_notebook_masks(feats, ann, "cpu", **s)[:, 2::4, 2::4]                              # nearest: cell values
    # same small masks when ours is also left at the grid with min-max
    ours = davis.propagate_labels_local(feats, ann, out_size=(8, 12), label_sampling="center", **s).numpy()
    assert theirs[1:].any() and (theirs[1:] == ours[1:]).mean() > 0.98


def test_label_sampling():
    # pixel value = its row index: 64 rows → 4 cells of 16. Corner reads rows 0, 16, …; centre 8, 24, …
    ann = np.repeat(np.arange(64, dtype=np.uint8)[:, None], 96, 1)
    rows = lambda how: davis._label_maps_frame0(ann, 63, 4, 6, how).argmax(0).view(4, 6)[:, 0].tolist()
    assert rows("corner") == [0, 16, 32, 48] and rows("center") == [8, 24, 40, 56]


def test_ceiling():
    gt = np.zeros((3, 64, 96), np.uint8)
    gt[:, 18:42, 26:58] = 1
    iou = lambda p: ((p > 0) & (gt > 0)).sum() / ((p > 0) | (gt > 0)).sum()
    assert iou(dg.ceiling_masks(gt, (8, 12))) > iou(dg.ceiling_masks(gt, (8, 12), "corner")) + 0.05


def test_all_runs_and_scoring(bb, tmp_path):
    src, gt = _clip()
    names = ["a", "b"]
    for c in names:                                    # a tiny DAVIS folder
        for d, ext in ((davis.frames_dir(tmp_path, c), "jpg"), (davis.ann_dir(tmp_path, c), "png")):
            d.mkdir(parents=True)
            for t in range(len(gt)):
                im = (src.frames[t].permute(1, 2, 0).numpy() * 255).astype(np.uint8) if ext == "jpg" else gt[t]
                cv2.imwrite(str(d / f"{t:05d}.{ext}"), im)
    results, done = {}, []
    dg.run_clips(tmp_path, names, ["cpu"], {"cpu": lambda s, g: dg.vjepa_runs(bb, s, g, SZ, "cpu")}, results, 1, done.append)
    assert sorted(done) == names
    rows = {r["run"]: r for r in dg.table(results, names)}
    assert set(rows) == {"ceiling", "ceiling_oldlabels", "image", "image_oldlabels", "image_dinov3code", "image_block18",
                         "image_4blocks", "image_halfrate", "pair", "context_fullrate", "clip", "clip_oldlabels",
                         *(f"image_{k}" for k in dg.MATCHING_VARIANTS)}
    assert all(0 <= r["JF"] <= 1 for r in rows.values())
    assert rows["ceiling"]["JF"] >= rows["image"]["JF"]

    def broken(s, g):
        raise RuntimeError("boom")
        yield
    with pytest.raises(RuntimeError, match="boom"):
        dg.run_clips(tmp_path, names, ["cpu"], {"cpu": broken}, {}, 1)
