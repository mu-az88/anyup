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

    def __init__(self, files, chunk=16, data_fps=30, source_size=256, train=True, flip=True,
                 student_T=None, windows=1, tubelet=2, guide_aug=None, guide_px=224, max_chunks_per_video=None,
                 item_seed=None):
        self.chunk = chunk                # 16 = TEACHER_T; the teacher refuses other lengths
        self.data_fps = data_fps          # 30 = converted copy; 15 → every second frame, 4 chunks per 150-frame video
        self.source_size = source_size    # 256 = cfg.source_size (old scheme); 448 = the crop-as-target view (T15)
        self.train, self.flip = train, flip
        # T15 (crop-as-target), all off by default so Train_3D_full.ipynb gets the same items as before:
        self.student_T = student_T        # frames per student window; None = no window keys in the item
        self.windows = windows            # windows per chunk (T15 Q6: 1 or 2); train: random distinct starts, val: starts 0, 2, ... (fixed)
        self.tubelet = tubelet            # window starts are multiples of the teacher's tubelet (2)
        self.guide_aug = guide_aug        # crop_step.build_guide_augment() for sc="guide"; None = no "aug_guide"
        self.guide_px = guide_px          # side of the augmented guide (224 = cfg guide)
        self.max_chunks_per_video = max_chunks_per_video   # T15 O4: 1 = first chunk of each video (validation)
        self.item_seed = item_seed        # T15 exact resume: crop / flip / windows / guide aug seeded by (item_seed, i),
                                          #   so an item is the same whichever worker loads it; None = per-worker RNG
        if student_T is not None and (student_T % tubelet or not tubelet <= student_T <= chunk
                                      or windows > (chunk - student_T) // tubelet + 1):
            raise ValueError(f"InterChunkDataset: {windows} window(s) of {student_T} frames do not fit a "
                             f"{chunk}-frame chunk on tubelet {tubelet} starts")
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
            for s in chunk_starts(len(idx), chunk)[:max_chunks_per_video]:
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
        if self.item_seed is not None:
            random.seed(self.item_seed * 1_000_003 + i)                           # crop, flip, window starts
            torch.manual_seed(self.item_seed * 1_000_003 + i)                     # guide augmentation (torchvision)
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
            item = {"name": path.name, "start": wanted[0]}
            if self.student_T is not None:                                        # T15: student windows (+ guide aug)
                n_starts = (self.chunk - self.student_T) // self.tubelet + 1
                starts = sorted(random.sample(range(n_starts), self.windows)) if self.train else list(range(self.windows))
                f0 = [s * self.tubelet for s in starts]
                item["win_f0"] = torch.tensor(f0)                                 # (W,) first frame of each window
                if self.guide_aug is not None:
                    item["aug_guide"] = torch.stack([                             # (W, T, 3, G, G), normalized
                        _augment_window(x[f:f + self.student_T], self.guide_aug, self.guide_px) for f in f0])
            item["video"] = ((x - self._mean) / self._std).contiguous()
            return item
        except Exception as e:                                                    # noqa: BLE001 — skipped and reported (Q9)
            return {"video": None, "name": path.name, "start": wanted[0], "error": f"{type(e).__name__}: {e}"[:300]}


def _augment_window(frames01, aug, guide_px):
    from anyup.data.training.crop_step import augment_guide_frames   # torchvision only when the option is on
    return augment_guide_frames(frames01, aug, guide_px)


def collate_chunks(items):
    """Drop bad chunks. Returns video (B_ok, chunk, 3, S, S) or None if all are bad, plus n_bad and bad
    [(name, start, error)] so the training loop can count and log them."""
    ok = [it for it in items if it["video"] is not None]
    bad = [(it["name"], it["start"], it["error"]) for it in items if it["video"] is None]
    out = {"video": torch.stack([it["video"] for it in ok]) if ok else None,
           "name": [it["name"] for it in ok], "start": [it["start"] for it in ok],
           "n_bad": len(bad), "bad": bad}
    for key in ("win_f0", "aug_guide"):                                           # T15 keys: (B, W) / (B, W, T, 3, G, G)
        if ok and key in ok[0]:
            out[key] = torch.stack([it[key] for it in ok])
    return out


def _seed_worker(worker_id):
    """Per-worker Python RNG (crop / flip) from torch's per-worker seed, which follows the loader's generator.
    Module level (not nested) so workers can be started with spawn / forkserver too."""
    random.seed(torch.initial_seed() % 2**32)


def worker_context(num_workers):
    """DataLoader worker start method: forkserver, not fork (Linux default before Python 3.14, so on Kaggle / Colab).
    A process that has already decoded a video itself (PyAV) and then forks workers leaves them frozen in their
    first decode, with no error (T15, 2026-12-13). Costs ≈ 1 s more per loader start. None without workers."""
    return "forkserver" if num_workers > 0 else None


def inter4k_split(root, seed=0, ratios=(0.8, 0.1, 0.1)) -> dict:
    """Seeded 80/10/10 split of the .mp4 files under `root` (Q14) → {"train": [...], "val": [...], "test": [...]}
    of file names. Deterministic: same names + seed → same split."""
    names = [p.name for p in list_videos(root)]
    if not names:
        raise FileNotFoundError(f"no videos under {root}")
    return make_split(names, seed=seed, ratios=ratios)


def build_chunk_loader(root, names, batch_size, chunk=16, data_fps=30, source_size=256, train=True, flip=True,
                       epoch=0, seed=0, num_workers=2, pin_memory=True, ddp=None, **window_kw) -> DataLoader:
    """DataLoader over the chunks of `names` (files in `root`). Train: shuffled (seed + epoch), drop_last.
    Val: fixed order, center crop, no flip.
    ddp=(rank, world) (T15): each rank gets its own 1/world share of the chunks (DistributedSampler, same seed
    + epoch on every rank, so the shares never overlap); batch_size is then per GPU."""
    root = Path(root)
    ds = InterChunkDataset([root / n for n in names], chunk=chunk, data_fps=data_fps, source_size=source_size,
                           train=train, flip=flip, **window_kw)   # window_kw: T15 student_T / windows / guide_aug / ...
    g = torch.Generator()
    g.manual_seed(seed + epoch)

    sampler = None
    if ddp is not None:                                           # T15 DDP: one share of the chunks per rank
        from torch.utils.data.distributed import DistributedSampler
        rank, world = ddp
        sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=train, seed=seed, drop_last=train)
        sampler.set_epoch(epoch)
    return DataLoader(ds, batch_size=batch_size,                  # batch_size = chunks per step (per GPU with DDP)
                      shuffle=train and sampler is None, sampler=sampler, generator=g, drop_last=train,
                      num_workers=num_workers, multiprocessing_context=worker_context(num_workers),
                      pin_memory=pin_memory, collate_fn=collate_chunks, worker_init_fn=_seed_worker)
