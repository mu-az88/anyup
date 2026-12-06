"""T07_training: anyup.data.training.clip_dataset (Inter4K chunk loader) on tiny synthetic videos (CPU only)."""
import random
from fractions import Fraction

import numpy as np
import pytest
import torch

av = pytest.importorskip("av")

from anyup.data.training.clip_dataset import (IMAGENET_MEAN, IMAGENET_STD, InterChunkDataset, build_chunk_loader,
                                              chunk_starts, collate_chunks, fps_indices, inter4k_split,
                                              resize_short_side)

W, H, FPS, S = 64, 48, 30, 32          # tiny 4:3 frames; source_size 32 → 43×32 after the resize


def frames(n, w=W, h=H):
    """Frame i: horizontal ramp (left dark, right bright: flips are visible) + brightness 3·i (frame identity)."""
    ramp = np.linspace(0, 120, w)[None, :, None]
    return [np.clip(ramp + 3 * i + np.zeros((h, w, 3)), 0, 255).astype(np.uint8) for i in range(n)]


def write_video(path, frs, fps=FPS):
    h, w = frs[0].shape[:2]
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.codec_context.bit_rate = 4_000_000
        for i, a in enumerate(frs):
            f = av.VideoFrame.from_ndarray(a, format="rgb24")
            f.pts, f.time_base = i, Fraction(1, fps)
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    return path


def unnorm(x):
    return x * torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) + torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)


# ── index helpers ─────────────────────────────────────────────────────────────

def test_fps_indices():
    assert fps_indices(150, 30, 30) == list(range(150))
    assert fps_indices(150, 30, 15) == list(range(0, 150, 2))           # 75 frames
    assert fps_indices(300, 60, 30) == list(range(0, 300, 2))
    assert fps_indices(10, 30, 10) == [0, 3, 6, 9]
    with pytest.raises(ValueError):
        fps_indices(150, 30, 60)                                         # would repeat frames


def test_chunk_starts_drop_leftover():
    assert chunk_starts(150, 16) == list(range(0, 129, 16))             # 9 chunks, 6 frames dropped
    assert chunk_starts(32, 16) == [0, 16]
    assert chunk_starts(15, 16) == []


def test_resize_short_side_keeps_aspect():
    assert resize_short_side(torch.rand(2, 3, 1080, 1920), 256).shape == (2, 3, 256, 455)
    assert resize_short_side(torch.rand(2, 3, 1920, 1080), 256).shape == (2, 3, 455, 256)


# ── dataset ───────────────────────────────────────────────────────────────────

@pytest.fixture
def vid(tmp_path):
    return write_video(tmp_path / "a.mp4", frames(60))                  # 60 frames at 30 fps = 2 s


def test_chunks_are_consecutive_frames(vid):
    ds = InterChunkDataset([vid], chunk=16, data_fps=30, source_size=S, train=False)
    assert len(ds) == 3                                                  # 60 // 16, 12 dropped
    assert [w for _, w in ds.items] == [list(range(k * 16, k * 16 + 16)) for k in range(3)]
    full = ds.decode(vid, list(range(60))).float().div(255)             # every frame, (60, 3, 48, 64)
    for k in range(3):
        it = ds[k]
        assert it["video"].shape == (16, 3, S, S) and it["start"] == 16 * k
        ref = resize_short_side(full[16 * k:16 * k + 16], S)[:, :, :, (43 - S) // 2:(43 - S) // 2 + S]   # center crop
        assert torch.allclose(unnorm(it["video"]), ref, atol=1e-5)       # exactly frames 16k … 16k+15


def test_data_fps_halves_frames(vid):
    ds = InterChunkDataset([vid], chunk=16, data_fps=15, source_size=S, train=False)
    assert [w for _, w in ds.items] == [list(range(0, 32, 2))]           # 30 frames at 15 fps → 1 chunk


def test_train_crop_and_flip_same_for_all_frames(vid):
    ds = InterChunkDataset([vid], chunk=16, data_fps=30, source_size=S, train=True, flip=True)
    full = resize_short_side(ds.decode(vid, list(range(16))).float().div(255), S)   # (16, 3, 32, 43)
    seen_flip = set()
    for seed in range(12):
        random.seed(seed)
        x = unnorm(ds[0]["video"])
        matches = [(x0, f) for x0 in range(full.shape[-1] - S + 1) for f in (False, True)
                   if torch.allclose(x[0], (full[0, :, :, x0:x0 + S].flip(-1) if f else full[0, :, :, x0:x0 + S]), atol=1e-5)]
        assert matches, "frame 0 is not a crop of the resized frame"
        x0, f = matches[0]
        crop = full[:, :, :, x0:x0 + S]
        assert torch.allclose(x, crop.flip(-1) if f else crop, atol=1e-5)  # same offset and flip on all 16 frames
        seen_flip.add(f)
    assert seen_flip == {False, True}                                    # both happen (p = 0.5)


def test_no_flip_option(vid):
    ds = InterChunkDataset([vid], chunk=16, data_fps=30, source_size=S, train=True, flip=False)
    for seed in range(8):
        random.seed(seed)
        x = ds[0]["video"]
        assert x[:, :, :, :S // 2].mean() < x[:, :, :, S // 2:].mean()   # ramp still dark → bright left to right


def test_bad_chunk_is_reported_not_padded(tmp_path, vid):
    ds = InterChunkDataset([vid], chunk=16, data_fps=30, source_size=S, train=False)
    ds.items.append((ds.items[0][0], list(range(60, 76))))              # frames past the end (header says more)
    bad = ds[3]
    assert bad["video"] is None and "decoded 0 of 16" in bad["error"]
    b = collate_chunks([ds[0], bad, ds[1]])
    assert b["video"].shape == (2, 16, 3, S, S) and b["n_bad"] == 1 and b["bad"][0][:2] == ("a.mp4", 60)
    assert collate_chunks([bad])["video"] is None


def test_unreadable_video_skipped(tmp_path, vid):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    ds = InterChunkDataset([vid, junk], chunk=16, source_size=S, train=False)
    assert len(ds) == 3 and "junk.mp4" in ds.skipped_videos


# ── split + loader ───────────────────────────────────────────────────────────

def test_split_and_loader(tmp_path):
    for i in range(10):
        write_video(tmp_path / f"{i}.mp4", frames(32))                   # 2 chunks each
    sp = inter4k_split(tmp_path, seed=0)
    assert sp == inter4k_split(tmp_path, seed=0) and [len(sp[k]) for k in ("train", "val", "test")] == [8, 1, 1]
    assert not set(sp["train"]) & set(sp["val"] + sp["test"])

    def order(epoch):
        dl = build_chunk_loader(tmp_path, sp["train"], batch_size=4, source_size=S, epoch=epoch, num_workers=0,
                                pin_memory=False)
        return [(n, s) for b in dl for n, s in zip(b["name"], b["start"])], dl

    o0, dl = order(0)
    assert len(dl.dataset) == 16 and len(o0) == 16                       # 8 videos × 2 chunks, drop_last exact
    assert next(iter(dl))["video"].shape == (4, 16, 3, S, S)
    assert o0 == order(0)[0] and o0 != order(1)[0]                       # seeded shuffle, new order per epoch
    assert o0 != sorted(o0)                                               # chunks mixed across videos, not in file order
    val = build_chunk_loader(tmp_path, sp["val"], batch_size=1, source_size=S, train=False, num_workers=0,
                             pin_memory=False)
    assert [b["start"][0] for b in val] == [0, 16]                        # fixed order, all chunks


def test_loader_with_workers_is_deterministic(tmp_path):
    """2 worker processes (as on Colab): starts with any start method (forkserver is Python 3.14's default),
    and the same seed + epoch gives the same chunks, crops and flips; a new epoch changes them."""
    for i in range(6):
        write_video(tmp_path / f"{i}.mp4", frames(48))                   # 3 chunks each
    names = [f"{i}.mp4" for i in range(6)]

    def run(epoch):
        dl = build_chunk_loader(tmp_path, names, batch_size=3, source_size=S, epoch=epoch, num_workers=2,
                                pin_memory=False)
        return [(b["name"], b["start"], round(float(b["video"].sum()), 3)) for b in dl]

    a = run(0)
    assert len(a) == 6 and a == run(0) and a != run(1)
