"""
Why is V-JEPA 2.1 at 0.58 J&F in our Exp 3 code when its paper reports 0.687? (task T16)

Used by experiments/diagnostics/exp3_vjepa_diagnosis.ipynb. Each generator takes one clip and yields
(run name, predicted masks) pairs; `run_clips` spreads the clips over the GPUs and scores the masks on the CPU.

Suspect found while writing this: our frame-0 labels are read at the top-left pixel of each grid cell, which shifts every
mask by half a cell (8 px at 30×54). All runs here read the cell centre, as the published code; the `…_oldlabels` runs
keep the old way, so the difference is the cost of that bug.

    control_runs   a timm backbone with a published score under the same protocol: tests OUR matching and scoring
    vjepa_runs     V-JEPA 2.1, one change at a time from the base run `image`.
                   `image_oldlabels` = the 0.5844 run of 2026-12-14, `clip_oldlabels` = the 0.5413 one
    ceiling        ground-truth masks through the grid: the best score this grid allows
"""

from __future__ import annotations

import functools
import multiprocessing
import queue
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from . import davis, metrics
from .backbones import IMAGENET_MEAN, IMAGENET_STD, normalize_frames, resize_frames
from .exp3_highres import ClipSizes, backbone_chunks, hold_frames, native_features, set_sizes

Run = Tuple[str, np.ndarray]                                      # (name, (T, H0, W0) uint8)

PAPER  = dict(tau=0.2, top_k=5, n_last=15, radius=12)             # V-JEPA 2.1 paper (C.3 and section 3.6)
DINOV3 = dict(tau=0.2, top_k=5, n_last=7, radius=12)              # DINOv3 tracking notebook
# one change at a time from PAPER; the values are from the sweep listed in the V-JEPA 2.1 paper (C.3)
MATCHING_VARIANTS = {"tau0.01": dict(tau=0.01), "tau0.1": dict(tau=0.1), "tau0.7": dict(tau=0.7),
                     "context7": dict(n_last=7), "radius24": dict(radius=24), "top10": dict(top_k=10)}


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def _prepared(frames: torch.Tensor, hw, device) -> torch.Tensor:
    """(n, 3, H0, W0) [0, 1] → (n, 3, h, w) ImageNet-normalized on the device, as the backbone adapters do it."""
    return normalize_frames(resize_frames(frames.to(device, torch.float32), hw), IMAGENET_MEAN, IMAGENET_STD)


def _checked(feats: torch.Tensor, shape, what: str) -> torch.Tensor:
    if tuple(feats.shape) != tuple(shape):
        raise RuntimeError(f"{what}: got {tuple(feats.shape)}, expected {tuple(shape)}")
    if not torch.isfinite(feats).all():
        raise RuntimeError(f"{what}: NaN / Inf in the features")
    return feats.float().cpu()


@torch.no_grad()
def vjepa_image_layers(encoder, src, sizes: ClipSizes, device, batch: int = 8) -> torch.Tensor:
    """
    Every frame alone (image path) → (T, 4·C, h, w) on the CPU: the four blocks the encoder returns in its
    hierarchical output (ViT-L: 6, 12, 18, 24), each after its own LayerNorm. The last C channels = its normal output.
    batch: ↓ frames per call (no effect on results)
    """
    h, w = sizes.grid
    out = []
    for a in range(0, len(src), batch):
        x = _prepared(src.get(range(a, min(a + batch, len(src)))), sizes.input, device)
        y = encoder(x.unsqueeze(2), training=True)                                     # (n, 3, 1, H, W) → (n, h·w, 4C); "training" only selects this output
        y = y.reshape(len(x), h, w, -1).permute(0, 3, 1, 2)
        out.append(_checked(y, (len(x), y.shape[1], h, w), "V-JEPA image layers"))
    return torch.cat(out)


@torch.no_grad()
def vjepa_repeated(encoder, src, sizes: ClipSizes, device, frames_per_clip: int, batch: int = 1) -> torch.Tensor:
    """
    Video path with every frame shown twice, so each tubelet holds ONE frame → (T, C, h, w), one feature per frame.
    frames_per_clip = 1: no temporal context ("pair"). 8: attention over 8 neighbouring frames, full frame rate.
    ↓ tokens per call = batch · frames_per_clip · h·w. Dependent: sizes.input
    """
    if batch > 1 and frames_per_clip > 1:
        raise ValueError("batch > 1 only with frames_per_clip = 1")
    h, w = sizes.grid
    step, out = batch * frames_per_clip, []
    for a in range(0, len(src), step):
        x = _prepared(src.get(range(a, min(a + step, len(src)))), sizes.input, device)  # (n, 3, H, W)
        n = len(x)
        x = x.repeat_interleave(2, 0)                                                   # f0 f0 f1 f1 …
        if frames_per_clip == 1:
            x = x.view(n, 2, *x.shape[1:]).transpose(1, 2)                              # (n, 3, 2, H, W)
        else:
            x = x.transpose(0, 1).unsqueeze(0)                                          # (1, 3, 2n, H, W)
        y = encoder(x)                                                                  # (n, h·w, C) or (1, n·h·w, C)
        C = y.shape[-1]
        out.append(_checked(y.reshape(n, h, w, C).permute(0, 3, 1, 2), (n, C, h, w), "V-JEPA repeated frames"))
    return torch.cat(out)


@torch.no_grad()
def timm_features(model, src, sizes: ClipSizes, device, batch: int = 4, amp: bool = False,
                  n_frames: Optional[int] = None) -> torch.Tensor:
    """Last block after the model's final norm, (T, C, h, w) on the CPU. batch: ↓ frames per call (no effect on results)."""
    if isinstance(model.norm, torch.nn.Identity):
        raise RuntimeError("this timm model has no final norm before pooling; the published scores use normalized features")
    T, out = n_frames or len(src), []
    for a in range(0, T, batch):
        x = _prepared(src.get(range(a, min(a + batch, T))), sizes.input, device)
        with torch.autocast(torch.device(device).type, torch.float16, enabled=amp):
            y = model.forward_intermediates(x, indices=1, norm=True, output_fmt="NCHW", intermediates_only=True)[0]
        out.append(_checked(y, (len(x), y.shape[1], *sizes.grid), "timm features"))
    return torch.cat(out)


# ---------------------------------------------------------------------------
# Matching: the published code, and the limit of the grid
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=8)
def _neighborhood(h: int, w: int, size: float, device: str) -> torch.Tensor:
    ij = torch.stack(torch.meshgrid(torch.arange(h, dtype=torch.float32, device=device),
                                    torch.arange(w, dtype=torch.float32, device=device), indexing="ij"), dim=-1)
    return torch.linalg.vector_norm(ij[:, :, None, None, :] - ij[None, None], ord=2, dim=-1) <= size     # (h, w, h, w)


@torch.no_grad()
def dinov3_notebook_masks(feats: torch.Tensor, ann0: np.ndarray, device, tau: float, top_k: int, n_last: int,
                          radius: float) -> np.ndarray:
    """
    Matching of facebookresearch/dinov3 notebooks/segmentation_tracking.ipynb, copied step by step (functions
    `propagate` and `postprocess_probs`, and the main loop), independent of anyup.davis. → (T, H0, W0) uint8
    Memory: (h·w)² · (1 + n_last) floats, a few copies (30×54, 15: ≈ 0.2 GB each). Only for the small grid.
    """
    T, _, h, w = feats.shape
    M = int(ann0.max()) + 1
    near = _neighborhood(h, w, radius, str(device))
    mask0 = F.interpolate(torch.from_numpy(ann0)[None, None].to(device).float(), (h, w), mode="nearest-exact")[0, 0].long()
    f = [F.normalize(x.to(device, torch.float32).movedim(0, -1), dim=-1) for x in feats]                  # T × (h, w, D)
    first = F.one_hot(mask0, M).float()                                                                  # (h, w, M)
    fq, pq = [], []
    masks = np.zeros((T, *ann0.shape), np.uint8)
    masks[0] = ann0
    for t in range(1, T):
        ctx, probs = torch.stack([f[0], *fq]), torch.stack([first, *pq])
        dot = torch.einsum("ijd,tuvd->ijtuv", f[t], ctx)
        dot = torch.where(near[:, :, None], dot, -torch.inf).flatten(2, -1).flatten(0, 1)                # (hw, thw)
        kth = torch.topk(dot, dim=1, k=top_k).values
        dot = torch.where(dot >= kth[:, -1:], dot, -torch.inf)
        cur = torch.mm(F.softmax(dot / tau, dim=1), probs.flatten(0, 2))
        cur = (cur / cur.sum(1, keepdim=True)).unflatten(0, (h, w))                                      # (h, w, M)
        fq.append(f[t]); pq.append(cur)
        if len(fq) > n_last:
            fq.pop(0); pq.pop(0)
        p = F.interpolate(cur.movedim(-1, -3)[None], size=ann0.shape, mode="nearest")[0]                 # (M, H0, W0)
        lo, hi = p.amin((1, 2), keepdim=True), p.amax((1, 2), keepdim=True)
        masks[t] = torch.nan_to_num((p - lo) / (hi - lo), nan=0).argmax(0).to(torch.uint8).cpu().numpy()
    return masks


@torch.no_grad()
def ceiling_masks(gt: np.ndarray, grid: Tuple[int, int], sampling: str = "center") -> np.ndarray:
    """GT of every frame → grid (nearest) → back to full size (bilinear, argmax): perfect matching at this grid."""
    M = int(gt[0].max()) + 1
    out = np.zeros_like(gt)
    for t, g in enumerate(gt):
        lab = davis._label_maps_frame0(np.where(g < M, g, 0).astype(np.uint8), M - 1, *grid, sampling=sampling).view(1, M, *grid)
        out[t] = F.interpolate(lab, size=g.shape, mode="bilinear", align_corners=False)[0].argmax(0).numpy()
    return out


# ---------------------------------------------------------------------------
# The runs
# ---------------------------------------------------------------------------

def _ours(feats, ann0, device, n_frames, stride=1, labels="center", **setting) -> np.ndarray:
    pred = davis.propagate_labels_local(feats, ann0, devices=[device], label_sampling=labels, **setting)
    return hold_frames(pred, n_frames, stride).numpy()


def control_runs(name: str, model, src, gt, sizes: ClipSizes, device, batch: int = 4, amp: bool = False) -> Iterator[Run]:
    feats = timm_features(model, src, sizes, device, batch, amp)
    yield name, _ours(feats, gt[0], device, len(gt), **DINOV3)
    yield f"{name}_oldlabels", _ours(feats, gt[0], device, len(gt), labels="corner", **DINOV3)


def vjepa_runs(bb, src, gt, sizes: ClipSizes, device, batch: int = 8, context_frames: int = 8) -> Iterator[Run]:
    """
    bb: VJEPA21Adapter on `device`. CPU memory: 4·C·T·h·w floats per clip (≈ 2.8 GB for 104 frames at 30×54).
    batch, context_frames : ↓ frames per encoder call; 8 → 8·30·54 tokens, as one 16-frame clip
    """
    T = len(gt)
    layers = vjepa_image_layers(bb.model, src, sizes, device, batch)                    # (T, 4C, h, w)
    C = layers.shape[1] // 4
    image = layers[:, 3 * C:]
    yield "ceiling", ceiling_masks(gt, sizes.grid)
    yield "ceiling_oldlabels", ceiling_masks(gt, sizes.grid, "corner")
    # the base run, and the same features through the published matching code
    yield "image", _ours(image, gt[0], device, T, **PAPER)
    yield "image_oldlabels", _ours(image, gt[0], device, T, labels="corner", **PAPER)
    yield "image_dinov3code", dinov3_notebook_masks(image, gt[0], device, **PAPER)
    # matching settings
    for name, change in MATCHING_VARIANTS.items():
        yield f"image_{name}", _ours(image, gt[0], device, T, **{**PAPER, **change})
    # which features
    yield "image_block18", _ours(layers[:, 2 * C:3 * C], gt[0], device, T, **PAPER)
    yield "image_4blocks", _ours(layers, gt[0], device, T, **PAPER)
    # every 2nd frame only, each mask held for 2 frames: what the half frame rate of 16-frame clips costs by itself
    yield "image_halfrate", _ours(image[::2], gt[0], device, T, stride=2, **PAPER)
    del layers, image
    # how the frames go in
    yield "pair", _ours(vjepa_repeated(bb.model, src, sizes, device, 1, batch), gt[0], device, T, **PAPER)
    yield "context_fullrate", _ours(vjepa_repeated(bb.model, src, sizes, device, context_frames), gt[0], device, T, **PAPER)
    bb.set_temporal_mode("clip")
    set_sizes(bb, sizes)
    feats = native_features(backbone_chunks(bb, src))
    yield "clip", _ours(feats, gt[0], device, T, stride=2, **PAPER)
    yield "clip_oldlabels", _ours(feats, gt[0], device, T, stride=2, labels="corner", **PAPER)


# ---------------------------------------------------------------------------
# Clips over GPUs, scoring over CPU processes
# ---------------------------------------------------------------------------

def score_masks(gt: np.ndarray, pred: np.ndarray) -> Dict:
    """Official J&F of one clip, without the per-frame arrays."""
    return {k: v for k, v in metrics.eval_clip_jf(gt, pred).items() if k not in ("J", "F")}


def run_clips(root, clips: Sequence[str], devices: Sequence[str], runs_on: Dict[str, Callable], results: Dict[str, Dict[str, Dict]],
              score_workers: int = 3, on_clip: Optional[Callable[[str], None]] = None) -> None:
    """
    runs_on[device](src, gt) yields the runs of a clip; one thread per device takes the next free clip.
    Fills results[run][clip]. score_workers: ↓ CPU processes for J&F (up to ≈ 3 GB RAM each on clips with 5 objects).
    Any error stops the whole call and is raised here.
    """
    todo: "queue.Queue[str]" = queue.Queue()
    for c in clips:
        todo.put(c)

    def worker(dev: str, pool) -> None:
        while True:
            try:
                clip = todo.get_nowait()
            except queue.Empty:
                return
            try:
                src, gt = davis.open_clip(root, clip), davis.load_annotations(root, clip)
                jobs = [(name, pool.submit(score_masks, gt, pred)) for name, pred in runs_on[dev](src, gt)]
                for name, job in jobs:
                    results.setdefault(name, {})[clip] = job.result()
            except Exception:
                while not todo.empty():                                                 # the other GPU stops after its clip
                    todo.get_nowait()
                raise
            if on_clip:
                on_clip(clip)

    ctx = multiprocessing.get_context("spawn")                                          # not fork: CUDA is already running
    with ProcessPoolExecutor(score_workers, mp_context=ctx) as pool, ThreadPoolExecutor(len(devices)) as threads:
        for job in [threads.submit(worker, d, pool) for d in devices]:
            job.result()


def table(results: Dict[str, Dict[str, Dict]], clips: Sequence[str]) -> List[Dict]:
    """One row per run that finished all `clips`: official J&F (mean over objects) and the mean over clips."""
    rows = []
    for run, pc in results.items():
        if all(c in pc for c in clips):
            s = metrics.summarize_jf({c: pc[c] for c in clips})
            rows.append(dict(run=run, JF=s["J&F-Mean"], J=s["J-Mean"], F=s["F-Mean"],
                             JF_clip_mean=float(np.mean([v["JF"] for v in s["per_clip"].values()]))))
    return rows
