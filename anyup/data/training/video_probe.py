"""T07_training step 1: probe, check and convert training videos (Inter4K).

CPU only: PyAV + numpy + the FFmpeg binary (subprocess). No torch, so CPU pytest can run it.

Used by `experiments/diagnostics/inter4k_prepare.ipynb`:
  probe_header      header facts of one file (never raises; errors go in row["error"])
  decode_check      decode every frame: count, truncation, frozen frames, first error
  summarize_probe   one summary dict over many probe rows
  make_split        deterministic seeded train / val / test split of file names
  safe_extract_zip  unzip that refuses members escaping the target folder
  ffmpeg_downscale_cmd / run_ffmpeg / ffmpeg_quality   one-time conversion + PSNR / SSIM
  read_clip / read_clip_time   a training-like 16-frame read (sequential as notebook cell 17, or with seek)
  ConversionCheckpoint         resumable conversion: every `batch` finished clips go to Drive together
decode_check is meant to be reused by the training loader's failure logging (A5 item d).
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import statistics
import subprocess
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".webm", ".avi")
CHECK_SIZE = 64                # decode_check compares frames on a 64×64 grey copy (cheap; enough to see change)
FROZEN_DIFF_THRESHOLD = 0.5    # mean |Δ| (0–255 grey, 64×64) below this → the frame pair counts as frozen


# ── probing ─────────────────────────────────────────────────────────────────

def _rate(r):
    return float(r) if r else None


def probe_header(path) -> dict:
    """Header facts of one video file. Never raises: on failure row["error"] holds the message."""
    path = Path(path)
    row = {"name": path.name, "size_bytes": path.stat().st_size if path.exists() else None,
           "container": None, "codec": None, "pix_fmt": None, "width": None, "height": None,
           "fps_avg": None, "fps_base": None, "vfr": None, "header_frames": None,
           "duration_s": None, "bit_rate": None, "has_audio": None, "error": None}
    try:
        import av
        with av.open(str(path)) as c:
            vs = c.streams.video
            if not vs:
                row["error"] = "no video stream"
                return row
            s = vs[0]
            cc = s.codec_context
            row.update(container=c.format.name, codec=cc.name, pix_fmt=cc.pix_fmt,
                       width=cc.width, height=cc.height,
                       fps_avg=_rate(s.average_rate), fps_base=_rate(getattr(s, "base_rate", None)),
                       header_frames=int(s.frames) or None, bit_rate=c.bit_rate,
                       has_audio=bool(c.streams.audio))
            if s.duration is not None and s.time_base is not None:
                row["duration_s"] = float(s.duration * s.time_base)
            elif c.duration is not None:
                row["duration_s"] = c.duration / 1e6              # container duration is in µs
            if row["fps_avg"] and row["fps_base"]:                 # avg ≠ nominal rate → variable frame rate
                row["vfr"] = abs(row["fps_avg"] - row["fps_base"]) > 0.01 * row["fps_base"]
    except Exception as e:                                         # noqa: BLE001 — a probe must not stop a 1000-file loop
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def decode_check(path, header_frames=None, size=CHECK_SIZE, frozen_threshold=FROZEN_DIFF_THRESHOLD) -> dict:
    """Decode every frame of `path`. Never raises.

    Returns decoded_frames, header_frames, missing_frames (header − decoded), mean / min consecutive-frame
    difference, frozen_pairs, max_frozen_run (longest run of frozen pairs), error + error_frame
    (index of the first frame that failed), decode_s, and ok (no error and no missing frames).
    """
    out = {"decoded_frames": 0, "header_frames": header_frames, "missing_frames": None,
           "mean_diff": None, "min_diff": None, "frozen_pairs": 0, "max_frozen_run": 0,
           "error": None, "error_frame": None, "decode_s": None, "ok": False}
    t0 = time.perf_counter()
    diffs, prev, run = [], None, 0
    try:
        import av
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            if out["header_frames"] is None:
                out["header_frames"] = int(s.frames) or None
            for frame in c.decode(s):
                g = frame.reformat(width=size, height=size, format="gray").to_ndarray().astype(np.float32)  # (size, size)
                if prev is not None:
                    d = float(np.abs(g - prev).mean())
                    diffs.append(d)
                    run = run + 1 if d < frozen_threshold else 0
                    out["frozen_pairs"] += d < frozen_threshold
                    out["max_frozen_run"] = max(out["max_frozen_run"], run)
                prev = g
                out["decoded_frames"] += 1
    except Exception as e:                                         # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        out["error_frame"] = out["decoded_frames"]
    out["decode_s"] = time.perf_counter() - t0
    if diffs:
        out["mean_diff"], out["min_diff"] = float(np.mean(diffs)), float(np.min(diffs))
    if out["header_frames"]:
        out["missing_frames"] = out["header_frames"] - out["decoded_frames"]
    out["ok"] = out["error"] is None and out["decoded_frames"] > 0 and not out["missing_frames"]
    return out


def _stats(values):
    v = [x for x in values if x is not None]
    if not v:
        return None
    return {"min": min(v), "median": statistics.median(v), "max": max(v), "n": len(v)}


def summarize_probe(rows) -> dict:
    """Summary over probe_header rows: counts, resolutions, fps, codecs, frame / duration ranges, size."""
    ok = [r for r in rows if not r["error"]]
    return {
        "n_files": len(rows),
        "n_errors": len(rows) - len(ok),
        "errors": {r["name"]: r["error"] for r in rows if r["error"]},
        "resolutions": dict(Counter(f'{r["width"]}x{r["height"]}' for r in ok)),
        "fps_avg": dict(Counter(round(r["fps_avg"], 3) if r["fps_avg"] else None for r in ok)),
        "n_vfr": sum(bool(r["vfr"]) for r in ok),
        "codecs": dict(Counter(r["codec"] for r in ok)),
        "pix_fmts": dict(Counter(r["pix_fmt"] for r in ok)),
        "containers": dict(Counter(r["container"] for r in ok)),
        "n_with_audio": sum(bool(r["has_audio"]) for r in ok),
        "header_frames": _stats([r["header_frames"] for r in ok]),
        "n_no_frame_count": sum(not r["header_frames"] for r in ok),
        "duration_s": _stats([r["duration_s"] for r in ok]),
        "total_gb": sum(r["size_bytes"] or 0 for r in rows) / 1e9,
    }


# ── split + extraction ──────────────────────────────────────────────────────

def make_split(names, seed, ratios=(0.8, 0.1, 0.1)) -> dict:
    """Seeded train / val / test split. Same names + seed → same split, whatever the input order."""
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"ratios must sum to 1, got {ratios}")
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError("duplicate names")
    order = sorted(names)                                          # input order must not matter
    random.Random(seed).shuffle(order)
    n_train = round(len(order) * ratios[0])
    n_val = round(len(order) * ratios[1])
    return {"train": sorted(order[:n_train]),
            "val": sorted(order[n_train:n_train + n_val]),
            "test": sorted(order[n_train + n_val:])}


def safe_extract_zip(zip_path, dest) -> list:
    """Extract `zip_path` into `dest`; refuse any member that would land outside `dest`. Returns member names."""
    dest = Path(dest).resolve()
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            target = (dest / m.filename).resolve()
            if dest != target and dest not in target.parents:
                raise ValueError(f"zip member escapes the target folder: {m.filename!r}")
        z.extractall(dest)
        return z.namelist()


def list_videos(root) -> list:
    """All video files under `root` (recursive), sorted. Raises if two files share a name (names are clip IDs)."""
    files = sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
                   and not p.name.startswith("._"))                # macOS resource-fork files in zips
    dup = [n for n, k in Counter(p.name for p in files).items() if k > 1]
    if dup:
        raise ValueError(f"duplicate clip file names under {root}: {dup[:5]}")
    return files


# ── FFmpeg conversion ───────────────────────────────────────────────────────

GPU_MODES = ("full_lanczos", "full", "encode")   # tried in this order by the notebook; None = CPU (libx264)


def ffmpeg_downscale_cmd(src, dst, short_side, crf=18, preset="slow", gop=None, lossless=False, fps=None,
                         gpu=None) -> list:
    """FFmpeg command: short side → `short_side` (aspect kept, even other side), audio dropped,
    H.264 4:2:0 .mp4 with the index at the front (faststart).
    fps=None keeps the frame rate; fps=30 converts to 30 fps (60 → 30 keeps every second frame, no blending).
    gpu (NVIDIA, needs an ffmpeg with CUDA / NVENC):
      None           CPU: decode, Lanczos resize, libx264 (crf, preset).
      "encode"       CPU decode + Lanczos resize, GPU encode (h264_nvenc, constant quality `crf`).
      "full"         GPU decode + GPU resize (scale_cuda, default interpolation) + GPU encode.
      "full_lanczos" as "full", scale_cuda with Lanczos (needs ffmpeg ≥ 5.0).
    lossless=True → H.264 qp 0 on the CPU (reference for PSNR / SSIM); crf / preset / gop are then ignored."""
    if gpu not in (None, *GPU_MODES):
        raise ValueError(f"gpu must be None or one of {GPU_MODES}, not {gpu!r}")
    if lossless and gpu:
        raise ValueError("lossless reference is CPU only (gpu=None)")
    s = int(short_side)                                            # 1080 in the notebook (TARGET_SHORT_SIDE)
    wh = f"w='if(gt(iw,ih),-2,{s})':h='if(gt(iw,ih),{s},-2)'"
    if gpu in ("full", "full_lanczos"):
        vf = f"scale_cuda={wh}" + (":interp_algo=lanczos" if gpu == "full_lanczos" else "")
        pre = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]   # frames stay on the GPU
    else:
        vf, pre = f"scale={wh}:flags=lanczos", []
    if fps is not None:
        vf = f"fps={fps}," + vf                                    # drop frames before scaling (cheaper)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *pre, "-i", str(src),
           "-vf", vf, "-an"]
    if gpu:
        cmd += ["-c:v", "h264_nvenc", "-profile:v", "high", "-preset", "p7", "-tune", "hq",
                "-rc", "vbr", "-cq", str(crf), "-b:v", "0"]        # p7 = NVENC's best-quality preset
        if gpu == "encode":
            cmd += ["-pix_fmt", "yuv420p"]
    else:
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
        if lossless:
            cmd += ["-preset", "ultrafast", "-qp", "0"]
        else:
            cmd += ["-preset", preset, "-crf", str(crf)]
    if gop is not None and not lossless:
        cmd += ["-g", str(int(gop))]                               # max frames between keyframes (cheaper seeks)
    return cmd + ["-movflags", "+faststart", str(dst)]


def run_ffmpeg(cmd) -> float:
    """Run an FFmpeg command; raise RuntimeError with the stderr tail on failure. Returns seconds taken."""
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({p.returncode}) for {cmd[-1]}: {p.stderr[-800:]}")
    return time.perf_counter() - t0


def _parse_float(x):
    return float("inf") if x == "inf" else float(x)


def ffmpeg_quality(distorted, reference) -> dict:
    """PSNR (dB, average over frames, all planes) and SSIM (All) of `distorted` vs `reference` (same size)."""
    lavfi = "[0:v]split[a0][a1];[1:v]split[b0][b1];[a0][b0]ssim;[a1][b1]psnr"
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-i", str(distorted), "-i", str(reference),
                        "-lavfi", lavfi, "-f", "null", "-"], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg quality failed for {distorted}: {p.stderr[-800:]}")
    ssim = re.search(r"SSIM .*All:([0-9.]+|inf)", p.stderr)
    psnr = re.search(r"PSNR .*average:([0-9.]+|inf)", p.stderr)
    if not (ssim and psnr):
        raise RuntimeError(f"could not parse PSNR / SSIM for {distorted}: {p.stderr[-800:]}")
    return {"psnr": _parse_float(psnr.group(1)), "ssim": _parse_float(ssim.group(1))}


# ── training-like read ──────────────────────────────────────────────────────

def read_clip(path, n, stride, start, seek=False) -> list:
    """Decode frames start, start+stride, … (n of them) as (index, (H, W, 3) uint8) pairs.

    seek=False: decode from frame 0, as notebook cell 17 does today.
    seek=True:  jump to the keyframe before `start`, then decode; indices come from the frame timestamps.
    """
    import av
    wanted = [start + i * stride for i in range(n)]
    want, last, got = set(wanted), wanted[-1], []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate)
        t0 = s.start_time or 0                                     # stream timestamps may not start at 0
        if seek:
            c.seek(t0 + int(start / fps / s.time_base), stream=s, backward=True, any_frame=False)
        for fi, frame in enumerate(c.decode(s)):
            idx = round(float((frame.pts - t0) * s.time_base) * fps) if seek else fi
            if idx in want:
                got.append((idx, frame.to_ndarray(format="rgb24")))  # (H, W, 3) uint8
            if idx >= last:
                break
    return got


def read_clip_time(path, n, stride, total_frames, repeats=3, seed=0, seek=False) -> float:
    """Mean seconds per training-like read (n frames at `stride`, random start) over `repeats` reads."""
    span = (n - 1) * stride + 1                                   # 16 frames × stride 10 → 151 frames
    if total_frames < span:
        raise ValueError(f"{path}: {total_frames} frames < span {span}")
    rng = random.Random(seed)
    times = []
    for _ in range(repeats):
        start = rng.randint(0, total_frames - span)
        t0 = time.perf_counter()
        got = read_clip(path, n, stride, start, seek=seek)
        times.append(time.perf_counter() - t0)
        if len(got) != n:
            raise RuntimeError(f"{path}: read {len(got)} of {n} frames (start {start}, stride {stride}, seek {seek})")
    return float(np.mean(times))


# ── resumable conversion ────────────────────────────────────────────────────

class ConversionCheckpoint:
    """Resumable one-time conversion, saved to Drive in batches.

    Clips are written to `local_dir` first. Every `batch` clips, flush() copies them to `drive_dir`
    (copy to *.part, then rename) and only then rewrites `drive_dir/manifest.json` (temp file + rename).
    So the manifest never lists a clip whose file is not complete on Drive. After a crash, a new
    ConversionCheckpoint on the same folder skips every clip in the manifest (≤ batch − 1 clips redone).
    `config` (target size, encoder) is stored; resuming with a different config raises.
    """

    def __init__(self, drive_dir, local_dir, config: dict, batch: int = 10):
        self.drive_dir, self.local_dir = Path(drive_dir), Path(local_dir)
        self.drive_dir.mkdir(parents=True, exist_ok=True)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.batch = batch                                         # 10 clips per Drive save (Q20)
        self.manifest_path = self.drive_dir / "manifest.json"
        self.pending = []                                          # [(name, local path or None, row)]
        if self.manifest_path.exists():
            m = json.loads(self.manifest_path.read_text())
            if m["config"] != config:
                raise ValueError(f"{self.manifest_path} was made with config {m['config']}, not {config}; "
                                 "use a new output folder")
            self.done, self.failed = m["done"], m["failed"]
        else:
            self.done, self.failed = {}, {}
        self.config = config

    def is_done(self, name) -> bool:
        return name in self.done or name in self.failed

    def add(self, name, local_path, row: dict):
        self.pending.append((name, Path(local_path), row))
        self._maybe_flush()

    def add_failed(self, name, error: str):
        self.pending.append((name, None, {"error": error}))
        self._maybe_flush()

    def _maybe_flush(self):
        if len(self.pending) >= self.batch:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        for name, local, row in self.pending:
            if local is None:
                self.failed[name] = row["error"]
                continue
            part = self.drive_dir / (name + ".part")
            shutil.copyfile(local, part)
            os.replace(part, self.drive_dir / name)
            self.done[name] = row
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"config": self.config, "done": self.done, "failed": self.failed}, indent=1))
        os.replace(tmp, self.manifest_path)
        for _, local, _ in self.pending:                           # local copies only after the manifest is safe
            if local is not None and local.exists():
                local.unlink()
        self.pending = []
