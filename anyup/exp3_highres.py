"""
Exp 3 at the V-JEPA 2.1 paper's input size, upsampled beyond the backbone's own grid (task T16).

    sz    = clip_sizes(src.native_size)                  # 480×854 → input 480×864, grid 30×54, output 120×216
    set_sizes(bb, sz)
    chunks = backbone_chunks(bb, src)                    # on the CPU
    feats  = native_features(chunks)                     # (K, C, 30, 54): the backbone alone
    feats  = upsample_clip(up, chunks, src, sz.output, frames_per_call=4, tubelet=2)   # (K, C, 120, 216), CPU
    pred   = davis.propagate_labels_local(feats, ann0, radius=12 * 4, devices=[...])   # (K, H0, W0)

Features always wait on the CPU, so each GPU only holds what it is working on.
"""

from __future__ import annotations

import math
from typing import List, NamedTuple, Optional, Tuple

import torch

from .backbones import IMAGENET_MEAN, IMAGENET_STD, BackboneOutput, normalize_frames, resize_frames
from .modules.attention_masking3d import compute_attention_mask, compute_attention_mask_3d
from .video import iter_backbone_chunks


class ClipSizes(NamedTuple):
    input: Tuple[int, int]     # backbone input, multiples of the patch size
    grid: Tuple[int, int]      # backbone output = input / patch
    output: Tuple[int, int]    # upsampled grid = grid × factor (also the guide size)


def clip_sizes(native_size: Tuple[int, int], short_side: int = 480, patch: int = 16, factor: int = 4) -> ClipSizes:
    """Short side = short_side, aspect ratio kept, both rounded UP to the patch size (as the DINOv3 notebook)."""
    up = lambda v: math.ceil(v / patch) * patch
    H, W = native_size
    if W > H:
        h = up(short_side)
        w = up(W * h / H)
    else:
        w = up(short_side)
        h = up(H * w / W)
    grid = (h // patch, w // patch)
    return ClipSizes((h, w), grid, (grid[0] * factor, grid[1] * factor))


def set_sizes(bb, sizes: ClipSizes) -> None:
    """Per-clip input and guide size (only for backbones that take any size, like V-JEPA 2.1)."""
    bb.input_size, bb.guide_size = sizes.input, sizes.output


def backbone_chunks(bb, src, chunk_size: Optional[int] = None) -> List[BackboneOutput]:
    """All chunks of a clip, moved to the CPU."""
    chunks = [BackboneOutput(c.features.cpu(), c.guide.cpu(), c.meta) for c in iter_backbone_chunks(bb, src, chunk_size=chunk_size)]
    fidx = [f for c in chunks for f in c.meta["frame_index"]]
    if fidx != list(range(0, len(src), bb.temporal_stride)):
        raise RuntimeError(f"{src.name}: backbone frames {fidx[:5]}… are not 0, {bb.temporal_stride}, … for {len(src)} video frames")
    return chunks


def native_features(chunks: List[BackboneOutput]) -> torch.Tensor:
    return torch.cat([c.features for c in chunks])          # (K, C, h, w)


def frame_chunks(feats: torch.Tensor, src, guide_hw: Tuple[int, int]) -> List[BackboneOutput]:
    """
    One feature per video frame (e.g. exp3_diagnosis.vjepa_repeated, "context_fullrate") → one chunk on the CPU,
    with ImageNet-normalized guides at guide_hw, as the backbone adapters make them. CPU memory: T·3·gH·gW floats.
    """
    if len(feats) != len(src):
        raise RuntimeError(f"{src.name}: {len(feats)} feature frames for {len(src)} video frames, expected one each")
    guide = torch.cat([normalize_frames(resize_frames(src.get(range(a, min(a + 16, len(src)))).float(), guide_hw),
                                        IMAGENET_MEAN, IMAGENET_STD) for a in range(0, len(src), 16)])   # (T, 3, gH, gW)
    meta = dict(frame_index=list(range(len(src))), temporal_stride=1, grid=tuple(feats.shape[-2:]))
    return [BackboneOutput(feats.cpu(), guide, meta)]


@torch.no_grad()
def upsample_clip(up, chunks: List[BackboneOutput], src, out_hw: Tuple[int, int], frames_per_call: int = 4,
                  tubelet: int = 2, repeat_guide: bool = False) -> torch.Tensor:
    """
    Every feature frame of the clip upsampled to out_hw, at most frames_per_call per call → (K, C, H, W) on the CPU.

    frames_per_call : ↓ feature frames per upsampler call. AnyUp3D's memory grows with it: its feature encoder holds
                      2 · 128 · C · frames · h·w floats (C 1024, 4 frames, 30×54: ≈ 6.2 GiB; 8 frames: 12.4).
                      Dependent: out_hw, the upsampler's q_chunk_size.
    tubelet         : video frames per feature frame. 2 → AnyUp3D gets both video frames of each tubelet as its guide,
                      as in training (the last frame repeats at the clip end). 1 → one guide frame per feature frame.
    repeat_guide    : with tubelet 2, AnyUp3D gets frame f twice (f, f) instead of (f, f+1): for one-feature-per-frame
                      features made from repeated frames (context_fullrate), keeping the 2:1 guide ratio of training.
    """
    K = sum(c.features.shape[0] for c in chunks)
    out = torch.empty(K, chunks[0].features.shape[1], *out_hw)
    pos, n_frames = 0, len(src)
    for c in chunks:
        for a in range(0, c.features.shape[0], frames_per_call):
            feats, fidx = c.features[a:a + frames_per_call], c.meta["frame_index"][a:a + frames_per_call]
            if up.name == "anyup3d" and tubelet == 2:
                gidx = [g for f in fidx for g in ((f, f) if repeat_guide else (f, min(f + 1, n_frames - 1)))]   # 2k video frames
                guide = resize_frames(src.get(gidx).to(up.device, torch.float32), out_hw)
                guide = normalize_frames(guide, IMAGENET_MEAN, IMAGENET_STD)                          # (2k, 3, H, W)
                res = up.model(guide.permute(1, 0, 2, 3).unsqueeze(0),                                # (1, 3, 2k, H, W) guide first
                               feats.to(up.device, torch.float32).permute(1, 0, 2, 3).unsqueeze(0),   # (1, C, k, h, w)
                               output_size=tuple(out_hw), q_chunk_size=up.q_chunk_size)               # → (1, C, k, H, W)
                res = res[0].permute(1, 0, 2, 3)                                                      # (k, C, H, W)
            else:
                res = up(BackboneOutput(feats, c.guide[a:a + frames_per_call], dict(c.meta)), output_size=tuple(out_hw)).features
            if not torch.isfinite(res).all():
                raise RuntimeError(f"{up.name}: NaN / Inf in the upsampled features at video frames {fidx} of {src.name}")
            out[pos:pos + len(fidx)] = res.float().cpu()
            pos += len(fidx)
            del res
    # the attention masks are cached per size on the GPU (≈ 0.6 GiB for 4 frames at 120×216): free them with the clip
    compute_attention_mask_3d.cache_clear()
    compute_attention_mask.cache_clear()
    return out


def hold_frames(pred: torch.Tensor, n_frames: int, stride: int) -> torch.Tensor:
    """(K, H, W) masks per feature frame → (n_frames, H, W): video frame i gets feature frame i // stride."""
    return pred[torch.arange(n_frames) // stride]
