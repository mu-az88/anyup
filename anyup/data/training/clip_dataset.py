"""T07_training: Inter4K training loader (D-042).

Every video is used whole: it is brought to `data_fps` frames per second, cut into consecutive chunks of
`chunk` frames (16 = the teacher's input), and the leftover frames at the end are dropped. Each chunk is one
dataset item. Chunks of all videos are shuffled together each epoch (seeded) by the DataLoader.

Per chunk (one decode of the video up to the chunk's last frame):
  frames → short side `source_size` (aspect kept, bilinear + antialias) → `source_size`² crop
  (train: random, val: center) → horizontal flip p = 0.5 (train, `flip=True`) → [0, 1] → ImageNet-normalized.
  The crop and the flip are the same for every frame of the chunk.

A chunk that fails to decode or is short is not padded: the dataset returns None and `collate_chunks`
drops it and reports it in the batch ("n_bad", "bad"), so training can count and log it (Q9).
"""
from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from anyup.data.training.video_probe import list_videos, make_split

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def fps_indices(src_frames: int, src_fps: float, data_fps: float) -> list:
    """Source frame indices kept when a `src_fps` video is brought to `data_fps` (≤ src_fps).
    Equal rates → every frame. 30 → 15 → every second frame. Nearest earlier frame otherwise."""
    if data_fps > src_fps + 1e-6:
        raise ValueError(f"data_fps {data_fps} > video fps {src_fps}: frames would repeat")
    if abs(data_fps - src_fps) < 1e-6:
        return list(range(src_frames))
    step = src_fps / data_fps
    out, i = [], 0
    while round(i * step, 6) < src_frames:
        out.append(int(i * step + 1e-6))                          # floor, robust to float error (2.0000001)
        i += 1
    return out


def chunk_starts(n_frames: int, chunk: int) -> list:
    """Start positions of consecutive chunks; the leftover (< chunk frames) at the end is dropped.
    150 frames, chunk 16 → [0, 16, …, 128] (9 chunks, 6 dropped)."""
    return list(range(0, n_frames - chunk + 1, chunk))


def _video_info(path):
    import av
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        return int(s.frames or 0), float(s.average_rate or 0)


def resize_short_side(x: torch.Tensor, size: int) -> torch.Tensor:
    """x (T, 3, H, W) float → short side `size`, aspect kept (bilinear, antialias, as the old Tv2.Resize)."""
    T, C, H, W = x.shape
    if H <= W:
        h, w = size, max(size, round(W * size / H))
    else:
        h, w = max(size, round(H * size / W)), size
    return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False, antialias=True)   # (T, 3, h, w)


class InterChunkDataset(Dataset):
    """Chunks of consecutive frames from every video in `files`. Item: dict(video (chunk, 3, S, S), name, start)
    or None for a bad chunk."""

    def __init__(self, files, chunk=16, data_fps=30, source_size=256, train=True, flip=True):
        self.chunk = chunk                # 16 = TEACHER_T; the teacher refuses other lengths
        self.data_fps = data_fps          # 30 = converted copy; 15 → every second frame, 4 chunks per 150-frame video
        self.source_size = source_size    # 256 = cfg.source_size; must stay > cfg.crop_size (224, tube crop)
        self.train, self.flip = train, flip
        self.items, self.skipped_videos = [], {}                  # items: (path, [source frame indices])
        for p in sorted(Path(f) for f in files):
            try:
                n, fps = _video_info(p)
                if n <= 0 or fps <= 0:
                    raise ValueError(f"header frames {n}, fps {fps}")
                idx = fps_indices(n, fps, data_fps)
            except Exception as e:                                # noqa: BLE001 — logged by the caller
                self.skipped_videos[p.name] = f"{type(e).__name__}: {e}"
                continue
            for s in chunk_starts(len(idx), chunk):
                self.items.append((p, idx[s:s + chunk]))
        self._mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.items)

    def decode(self, path, wanted):
        """Frames at the source indices `wanted` (sorted) → uint8 tensor (len(wanted), 3, H, W). Raises if short."""
        import av
        want, got = set(wanted), {}
        with av.open(str(path)) as c:
            for fi, frame in enumerate(c.decode(video=0)):
                if fi in want:
                    got[fi] = torch.from_numpy(frame.to_ndarray(format="rgb24"))   # (H, W, 3) uint8
                if fi >= wanted[-1]:
                    break
        if len(got) != len(wanted):
            raise RuntimeError(f"decoded {len(got)} of {len(wanted)} frames (video shorter than its header)")
        return torch.stack([got[i] for i in wanted]).permute(0, 3, 1, 2)          # (T, 3, H, W)

    def __getitem__(self, i):
        path, wanted = self.items[i]
        try:
            x = self.decode(path, wanted).float().div_(255)                       # (T, 3, H, W) in [0, 1]
            x = resize_short_side(x, self.source_size)                            # (T, 3, 256, ≥256)
            S, (h, w) = self.source_size, x.shape[-2:]
            if self.train:
                y0, x0 = random.randint(0, h - S), random.randint(0, w - S)       # seeded per worker (_seed_worker)
                flip = self.flip and random.random() < 0.5
            else:
                y0, x0, flip = (h - S) // 2, (w - S) // 2, False
            x = x[:, :, y0:y0 + S, x0:x0 + S]                                     # (T, 3, 256, 256), same crop for all frames
            if flip:
                x = x.flip(-1)                                                    # same flip for all frames
            x = ((x - self._mean) / self._std).contiguous()
            return {"video": x, "name": path.name, "start": wanted[0]}
        except Exception as e:                                                    # noqa: BLE001 — skipped and reported (Q9)
            return {"video": None, "name": path.name, "start": wanted[0], "error": f"{type(e).__name__}: {e}"[:300]}


def collate_chunks(items):
    """Drop bad chunks. Returns video (B_ok, chunk, 3, S, S) or None if all are bad, plus n_bad and bad
    [(name, start, error)] so the training loop can count and log them."""
    ok = [it for it in items if it["video"] is not None]
    bad = [(it["name"], it["start"], it["error"]) for it in items if it["video"] is None]
    return {"video": torch.stack([it["video"] for it in ok]) if ok else None,
            "name": [it["name"] for it in ok], "start": [it["start"] for it in ok],
            "n_bad": len(bad), "bad": bad}


def _seed_worker(worker_id):
    """Per-worker Python RNG (crop / flip) from torch's per-worker seed, which follows the loader's generator.
    Module level (not nested) so workers can be started with spawn / forkserver too."""
    random.seed(torch.initial_seed() % 2**32)


def inter4k_split(root, seed=0, ratios=(0.8, 0.1, 0.1)) -> dict:
    """Seeded 80/10/10 split of the .mp4 files under `root` (Q14) → {"train": [...], "val": [...], "test": [...]}
    of file names. Deterministic: same names + seed → same split."""
    names = [p.name for p in list_videos(root)]
    if not names:
        raise FileNotFoundError(f"no videos under {root}")
    return make_split(names, seed=seed, ratios=ratios)


def build_chunk_loader(root, names, batch_size, chunk=16, data_fps=30, source_size=256, train=True, flip=True,
                       epoch=0, seed=0, num_workers=2, pin_memory=True) -> DataLoader:
    """DataLoader over the chunks of `names` (files in `root`). Train: shuffled (seed + epoch), drop_last.
    Val: fixed order, center crop, no flip."""
    root = Path(root)
    ds = InterChunkDataset([root / n for n in names], chunk=chunk, data_fps=data_fps, source_size=source_size,
                           train=train, flip=flip)
    g = torch.Generator()
    g.manual_seed(seed + epoch)

    return DataLoader(ds, batch_size=batch_size,                  # batch_size = curriculum stage's batch (chunks per step)
                      shuffle=train, generator=g, drop_last=train, num_workers=num_workers,
                      pin_memory=pin_memory, collate_fn=collate_chunks, worker_init_fn=_seed_worker)
