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


# ── T15: student windows + guide augmentation + DDP shares ────────────────────

def test_window_options_off_by_default(vid):
    ds = InterChunkDataset([vid], source_size=S)
    assert set(ds[0]) == {"video", "name", "start"}                       # Train_3D_full.ipynb items unchanged


def test_windows_tubelet_aligned_and_distinct(vid):
    random.seed(0)
    ds = InterChunkDataset([vid], source_size=S, student_T=4, windows=2)
    for i in range(len(ds)):
        for _ in range(5):
            f0 = ds[i]["win_f0"].tolist()
            assert len(f0) == 2 and f0 == sorted(set(f0))
            assert all(f % 2 == 0 and 0 <= f <= 12 for f in f0)
    val = InterChunkDataset([vid], source_size=S, student_T=4, windows=1, train=False)
    assert val[0]["win_f0"].tolist() == [0]
    with pytest.raises(ValueError, match="do not fit"):
        InterChunkDataset([vid], source_size=S, student_T=4, windows=8)


def test_guide_aug_window_frames_and_collate(vid):
    pytest.importorskip("torchvision")
    from anyup.data.training.crop_step import augment_guide_frames
    ident = lambda x: x.float() / 255                                       # no change: checks frame choice + resize
    ds = InterChunkDataset([vid], source_size=S, student_T=4, windows=2, guide_aug=ident, guide_px=16)
    random.seed(1)
    it = ds[0]
    assert it["aug_guide"].shape == (2, 4, 3, 16, 16)
    for w, f in enumerate(it["win_f0"].tolist()):
        exp = augment_guide_frames(unnorm(it["video"][f:f + 4]), ident, 16)
        assert torch.allclose(it["aug_guide"][w], exp, atol=0.02)          # same frames as the window (uint8 rounding)
    b = collate_chunks([it, it])
    assert b["win_f0"].shape == (2, 2) and b["aug_guide"].shape == (2, 2, 4, 3, 16, 16)


def test_first_chunk_only(tmp_path):
    write_video(tmp_path / "a.mp4", frames(48))                            # 3 chunks
    assert len(InterChunkDataset([tmp_path / "a.mp4"], source_size=S)) == 3
    assert [it[1][0] for it in InterChunkDataset([tmp_path / "a.mp4"], source_size=S, max_chunks_per_video=1).items] == [0]


def test_ddp_shares_do_not_overlap(tmp_path):
    for i in range(4):
        write_video(tmp_path / f"{i}.mp4", frames(32))                   # 8 chunks
    names = [f"{i}.mp4" for i in range(4)]
    got = []
    for rank in (0, 1):
        dl = build_chunk_loader(tmp_path, names, batch_size=2, source_size=S, num_workers=0, pin_memory=False,
                                ddp=(rank, 2), epoch=0)
        got.append({(n, s) for b in dl for n, s in zip(b["name"], b["start"])})
    assert len(got[0]) == len(got[1]) == 4 and not got[0] & got[1]


def test_workers_do_not_freeze_after_a_decode_in_this_process(tmp_path):
    """T15: with fork workers this hung forever (decode here, then in a worker). Own process with fork as the
    default (Python < 3.14, Kaggle) and a timeout, so a regression fails instead of hanging."""
    import subprocess
    import sys
    write_video(tmp_path / "a.mp4", frames(32))
    script = tmp_path / "s.py"
    script.write_text(f"""
import multiprocessing as mp, sys
sys.path.insert(0, {sys.path[0]!r}); sys.path.insert(0, ".")
from anyup.data.training.clip_dataset import build_chunk_loader
if __name__ == "__main__":
    mp.set_start_method("fork", force=True)
    dl = build_chunk_loader({str(tmp_path)!r}, ["a.mp4"], batch_size=1, source_size=32, num_workers=1, pin_memory=False)
    assert dl.dataset[0]["video"] is not None
    print("batches", sum(b["video"] is not None for b in dl))
""")
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "batches 2" in r.stdout, r.stderr[-2000:]
