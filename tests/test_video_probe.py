"""T07_training step 1: anyup.data.training.video_probe on tiny synthetic videos (CPU only).

Videos are written with PyAV's built-in mpeg4 encoder; the FFmpeg tests need the `ffmpeg` binary
with libx264 (present on Colab) and are skipped without it.
"""
import json
import shutil
from fractions import Fraction
import zipfile

import numpy as np
import pytest

av = pytest.importorskip("av")

from anyup.data.training.video_probe import (GPU_MODES, ConversionCheckpoint, decode_check, ffmpeg_downscale_cmd,
                                             ffmpeg_quality, list_videos, make_split, probe_header,
                                             read_clip, read_clip_time, run_ffmpeg, safe_extract_zip,
                                             summarize_probe)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg binary not found")
W, H, FPS = 64, 48, 30


def write_video(path, frames, fps=FPS):
    """frames: list of (H, W, 3) uint8 → mpeg4 .mp4 (GOP 12 by default, so seeks are real)."""
    h, w = frames[0].shape[:2]
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.codec_context.bit_rate = 2_000_000                       # high, so grey levels survive encoding
        for i, a in enumerate(frames):
            f = av.VideoFrame.from_ndarray(a, format="rgb24")
            f.pts, f.time_base = i, Fraction(1, fps)                # explicit timestamps (seek test relies on them)
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    return path


def noise_frames(n, h=H, w=W, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for _ in range(n)]


def index_frames(n, h=H, w=W):
    """Frame i is flat grey 4 * i (so its index can be read back after decoding)."""
    return [np.full((h, w, 3), 4 * i, dtype=np.uint8) for i in range(n)]


# ── probe / decode check ────────────────────────────────────────────────────

def test_probe_header_fields(tmp_path):
    p = write_video(tmp_path / "a.mp4", noise_frames(20))
    r = probe_header(p)
    assert r["error"] is None
    assert (r["width"], r["height"]) == (W, H)
    assert r["codec"] == "mpeg4" and r["has_audio"] is False
    assert r["fps_avg"] == pytest.approx(FPS, rel=1e-3)
    assert r["header_frames"] == 20
    assert r["duration_s"] == pytest.approx(20 / FPS, abs=0.05)


def test_probe_header_missing_file_never_raises(tmp_path):
    r = probe_header(tmp_path / "missing.mp4")
    assert r["error"] is not None and r["size_bytes"] is None


def test_decode_check_moving_clip(tmp_path):
    r = decode_check(write_video(tmp_path / "a.mp4", noise_frames(20)))
    assert r["ok"] and r["error"] is None
    assert r["decoded_frames"] == 20 and r["missing_frames"] == 0
    assert r["frozen_pairs"] == 0 and r["mean_diff"] > 10


def test_decode_check_frozen_clip(tmp_path):
    frame = np.broadcast_to(np.linspace(0, 255, W, dtype=np.uint8)[None, :, None], (H, W, 3)).copy()  # smooth: no coding noise
    r = decode_check(write_video(tmp_path / "f.mp4", [frame] * 20))
    assert r["decoded_frames"] == 20
    assert r["frozen_pairs"] == 19 and r["max_frozen_run"] == 19


def test_decode_check_truncated_file(tmp_path):
    p = write_video(tmp_path / "t.mp4", noise_frames(30))
    data = p.read_bytes()
    p.write_bytes(data[: len(data) * 4 // 10])                     # keep the first 40 %
    r = decode_check(p, header_frames=30)
    assert not r["ok"]
    assert r["error"] is not None or r["decoded_frames"] < 30


def test_summarize_probe(tmp_path):
    rows = [probe_header(write_video(tmp_path / f"{i}.mp4", noise_frames(10 + i))) for i in range(3)]
    rows.append(probe_header(tmp_path / "missing.mp4"))
    s = summarize_probe(rows)
    assert s["n_files"] == 4 and s["n_errors"] == 1
    assert s["resolutions"] == {f"{W}x{H}": 3}
    assert s["header_frames"] == {"min": 10, "median": 11, "max": 12, "n": 3}
    json.dumps(s)                                                  # must be JSON-serialisable for summary.json


# ── split / zip / listing ───────────────────────────────────────────────────

def test_make_split_sizes_disjoint_deterministic():
    names = [f"{i:04d}.mp4" for i in range(1000)]
    a = make_split(names, seed=0)
    assert [len(a[k]) for k in ("train", "val", "test")] == [800, 100, 100]
    assert set(a["train"]) | set(a["val"]) | set(a["test"]) == set(names)
    assert not set(a["train"]) & set(a["val"]) and not set(a["train"]) & set(a["test"])
    assert make_split(list(reversed(names)), seed=0) == a          # input order does not matter
    assert make_split(names, seed=1) != a


def test_make_split_rejects_duplicates():
    with pytest.raises(ValueError):
        make_split(["a.mp4", "a.mp4", "b.mp4"], seed=0)


def test_safe_extract_zip(tmp_path):
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("Inter4K/60fps/UHD/1.mp4", b"x")
    assert safe_extract_zip(good, tmp_path / "out") == ["Inter4K/60fps/UHD/1.mp4"]
    assert (tmp_path / "out/Inter4K/60fps/UHD/1.mp4").exists()
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.mp4", b"x")
    with pytest.raises(ValueError):
        safe_extract_zip(bad, tmp_path / "out2")
    assert not (tmp_path / "evil.mp4").exists()


def test_list_videos(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    for p in ("a/1.mp4", "a/._1.mp4", "a/notes.txt", "b/2.MP4"):
        (tmp_path / p).write_bytes(b"x")
    assert [p.name for p in list_videos(tmp_path)] == ["1.mp4", "2.MP4"]
    (tmp_path / "b/1.mp4").write_bytes(b"x")
    with pytest.raises(ValueError):
        list_videos(tmp_path)


# ── reads ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("seek", [False, True])
def test_read_clip_returns_the_right_frames(tmp_path, seek):
    p = write_video(tmp_path / "i.mp4", index_frames(60))
    got = read_clip(p, n=5, stride=7, start=13, seek=seek)        # 13, 20, …, 41: crosses GOP boundaries
    assert [i for i, _ in got] == [13, 20, 27, 34, 41]
    for i, a in got:
        assert a.shape == (H, W, 3)
        assert abs(float(a.mean()) - 4 * i) < 3                    # pixels belong to frame i


def test_read_clip_time(tmp_path):
    p = write_video(tmp_path / "i.mp4", index_frames(60))
    for seek in (False, True):
        assert read_clip_time(p, n=5, stride=7, total_frames=60, repeats=2, seek=seek) > 0
    with pytest.raises(ValueError):
        read_clip_time(p, n=16, stride=10, total_frames=60)       # span 151 > 60


# ── FFmpeg ──────────────────────────────────────────────────────────────────

def test_ffmpeg_cmd_flags():
    c = ffmpeg_downscale_cmd("in.mp4", "out.mp4", 1080, crf=18, preset="slow", gop=10)
    assert c[c.index("-crf") + 1] == "18" and c[c.index("-preset") + 1] == "slow"
    assert c[c.index("-g") + 1] == "10" and "-an" in c and "libx264" in c and c[-1] == "out.mp4"
    assert "1080" in c[c.index("-vf") + 1]
    ref = ffmpeg_downscale_cmd("in.mp4", "ref.mp4", 1080, gop=10, lossless=True)
    assert ref[ref.index("-qp") + 1] == "0" and "-crf" not in ref and "-g" not in ref
    assert "fps=" not in c[c.index("-vf") + 1]                     # fps kept by default
    c30 = ffmpeg_downscale_cmd("in.mp4", "out.mp4", 1080, fps=30)
    assert c30[c30.index("-vf") + 1].startswith("fps=30,")
    for gpu in GPU_MODES:
        g = ffmpeg_downscale_cmd("in.mp4", "out.mp4", 1080, crf=18, fps=30, gpu=gpu)
        vf = g[g.index("-vf") + 1]
        assert "h264_nvenc" in g and g[g.index("-cq") + 1] == "18" and "libx264" not in g and vf.startswith("fps=30,")
        assert ("scale_cuda" in vf and "-hwaccel" in g) == gpu.startswith("full")
        assert ("interp_algo=lanczos" in vf) == (gpu == "full_lanczos")
    with pytest.raises(ValueError):
        ffmpeg_downscale_cmd("in.mp4", "out.mp4", 1080, gpu="cuda")
    with pytest.raises(ValueError):
        ffmpeg_downscale_cmd("in.mp4", "out.mp4", 1080, lossless=True, gpu="encode")


@needs_ffmpeg
def test_ffmpeg_fps_conversion(tmp_path):
    src = write_video(tmp_path / "s.mp4", noise_frames(24))       # 24 frames at 30 fps
    dst = tmp_path / "d.mp4"
    run_ffmpeg(ffmpeg_downscale_cmd(src, dst, 32, fps=15))
    assert probe_header(dst)["fps_avg"] == pytest.approx(15, rel=1e-3)
    assert decode_check(dst)["decoded_frames"] == 12               # every second frame kept


@needs_ffmpeg
@pytest.mark.parametrize("w,h,ew,eh", [(64, 48, 42, 32), (48, 64, 32, 42)])   # landscape, portrait
def test_ffmpeg_downscale_short_side(tmp_path, w, h, ew, eh):
    src = write_video(tmp_path / "s.mp4", noise_frames(24, h=h, w=w))
    dst = tmp_path / "d.mp4"
    run_ffmpeg(ffmpeg_downscale_cmd(src, dst, 32, crf=18, preset="slow", gop=10))
    r = probe_header(dst)
    assert (r["width"], r["height"]) == (ew, eh)                   # short side 32, aspect kept, even
    assert r["codec"] == "h264" and r["pix_fmt"] == "yuv420p" and r["has_audio"] is False
    assert r["fps_avg"] == pytest.approx(FPS, rel=1e-3)
    assert decode_check(dst)["decoded_frames"] == 24               # no frames dropped or added


@needs_ffmpeg
def test_ffmpeg_quality_and_failure(tmp_path):
    src = write_video(tmp_path / "s.mp4", noise_frames(10))
    ref, lossy = tmp_path / "ref.mp4", tmp_path / "lossy.mp4"
    run_ffmpeg(ffmpeg_downscale_cmd(src, ref, 32, lossless=True))
    run_ffmpeg(ffmpeg_downscale_cmd(src, lossy, 32, crf=40, preset="ultrafast"))
    same = ffmpeg_quality(ref, ref)
    assert same["ssim"] == pytest.approx(1.0, abs=1e-6) and same["psnr"] > 60
    worse = ffmpeg_quality(lossy, ref)
    assert worse["psnr"] < same["psnr"] and worse["ssim"] < 1.0
    with pytest.raises(RuntimeError):
        run_ffmpeg(ffmpeg_downscale_cmd(tmp_path / "missing.mp4", tmp_path / "x.mp4", 32))


# ── checkpoint ──────────────────────────────────────────────────────────────

def _fake_clip(local_dir, name):
    p = local_dir / name
    p.write_bytes(name.encode())
    return p


def test_checkpoint_saves_in_batches_and_resumes(tmp_path):
    drive, local = tmp_path / "drive", tmp_path / "local"
    cfg = {"short_side": 1080, "crf": 18}
    ck = ConversionCheckpoint(drive, local, cfg, batch=10)
    names = [f"{i:03d}.mp4" for i in range(25)]
    for n in names[:24]:
        ck.add(n, _fake_clip(local, n), {"frames": 1})
    ck.add_failed(names[24], "boom")                               # 25th entry → still pending (batch 3 = 5)
    # "crash" here: no flush → only the first 20 are on Drive
    m = json.loads((drive / "manifest.json").read_text())
    assert sorted(m["done"]) == names[:20] and m["failed"] == {}
    assert sorted(p.name for p in drive.glob("*.mp4")) == names[:20]
    assert not list(drive.glob("*.part"))
    assert (drive / names[5]).read_bytes() == names[5].encode()   # complete copy

    ck2 = ConversionCheckpoint(drive, local, cfg, batch=10)        # resume
    assert all(ck2.is_done(n) for n in names[:20]) and not any(ck2.is_done(n) for n in names[20:])
    for n in names[20:24]:
        ck2.add(n, _fake_clip(local, n), {"frames": 1})
    ck2.add_failed(names[24], "boom")
    ck2.flush()
    m = json.loads((drive / "manifest.json").read_text())
    assert sorted(m["done"]) == names[:24] and m["failed"] == {names[24]: "boom"}
    assert not list(local.glob("*.mp4"))                           # local copies removed after the save

    with pytest.raises(ValueError):                                # different config → refuse to mix
        ConversionCheckpoint(drive, local, {"short_side": 720, "crf": 18})
