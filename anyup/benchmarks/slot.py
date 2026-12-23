"""
The place where an upsampler goes into a benchmark (task T18): one call for all three pipelines.

    slot = Slot("anyup3d", factor=4, frames_per_call=4, guide_per_feat=2, device="cuda:1", ckpt_path=...)
    up   = slot(feats, guide)     # (K, C, h, w), (K·guide_per_feat, 3, H, W) → (K, C, h·factor, w·factor), on feats' device

The guide is ImageNet-normalized and is resized to the output grid, as in Exp 3.
"""

from __future__ import annotations

from typing import Optional

import torch

from anyup.backbones import BackboneOutput, resize_frames
from anyup.modules.attention_masking3d import compute_attention_mask, compute_attention_mask_3d
from anyup.upsamplers import UpsamplerLoader


class Slot:
    """
    factor          : ↑ output grid = factor × input grid → memory and time of everything after the slot.
    frames_per_call : ↓ feature frames per upsampler call. AnyUp3D's feature encoder holds 2 · 128 · C · frames · h·w floats
                      (C 1024, 4 frames, 30×55: 6.4 GiB; C 1920, 2 frames, 30×45: 4.9 GiB). Dependent: factor, q_chunk.
    guide_per_feat  : video frames per feature frame: 2 for tubelet backbones (as AnyUp3D was trained), else 1.
                      AnyUp 2D takes one guide per feature frame: the first of each group.
    q_chunk         : ↓ AnyUp3D attention queries per step. Dependent: factor, frames_per_call.
    """

    def __init__(self, name: str, factor: int, frames_per_call: int, guide_per_feat: int = 1, device: str = "cuda",
                 ckpt_path: Optional[str] = None, q_chunk: int = 1024):
        self.name, self.factor, self.frames_per_call, self.guide_per_feat = name, factor, frames_per_call, guide_per_feat
        kwargs = dict(ckpt_path=ckpt_path, q_chunk_size=q_chunk) if name == "anyup3d" else {}
        self.up = UpsamplerLoader.load(name, device=device, **kwargs)

    @torch.no_grad()
    def __call__(self, feats: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        K, g = feats.shape[0], self.guide_per_feat
        if guide.shape[0] != K * g:
            raise ValueError(f"{self.name}: {K} feature frames need {K * g} guide frames ({g} each), got {guide.shape[0]}")
        out_hw = (feats.shape[-2] * self.factor, feats.shape[-1] * self.factor)
        dev, outs = self.up.device, []
        for a in range(0, K, self.frames_per_call):
            f = feats[a:a + self.frames_per_call].to(dev, torch.float32)                                   # (k, C, h, w)
            im = resize_frames(guide[a * g:(a + len(f)) * g].to(dev, torch.float32), out_hw)               # (k·g, 3, H, W)
            if self.name == "anyup3d":
                out = self.up.model(im.permute(1, 0, 2, 3)[None], f.permute(1, 0, 2, 3)[None],             # guide first
                                    output_size=out_hw, q_chunk_size=self.up.q_chunk_size)[0].permute(1, 0, 2, 3)
            else:
                out = self.up(BackboneOutput(f, im[::g], {}), output_size=out_hw).features
            if tuple(out.shape) != (len(f), feats.shape[1], *out_hw):
                raise RuntimeError(f"{self.name}: output {tuple(out.shape)}, expected {(len(f), feats.shape[1], *out_hw)}")
            if not torch.isfinite(out).all():
                raise RuntimeError(f"{self.name}: NaN or Inf in the output, feature frames {a}–{a + len(f) - 1}")
            outs.append(out.float().to(feats.device))
            del out, f, im
        compute_attention_mask_3d.cache_clear()      # cached masks stay on the GPU otherwise (≈ 0.6 GiB at 120×220)
        compute_attention_mask.cache_clear()
        return torch.cat(outs)
