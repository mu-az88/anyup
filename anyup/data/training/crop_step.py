"""Crop-as-target training step (T15, P2_optimization; scheme D-045, settings D-047).

Moved here from the T14 profiler (`step_profiler.py`, which now imports it), so the profiler and the training
script (`training/train_crop.py`) run the same step code.

Geometry. tp = teacher input px, g = tp / 16, r = zoom, S = tp * r (the view):
    view      (Bc, 16, 3, S, S)     one 16-frame chunk per clip (the teacher always sees 16 frames, D-001)
    input     teacher(view resized to tp)            -> (Bc, C, 8, g, g) -> student window -> feats (B, C, t, g, g)
    guide     the window's T frames resized to G     -> (B, 3, T, G, G)
    output    AnyUp(guide, feats, (g*r, g*r))        -> pred (B, C, t, g*r, g*r)   one output cell = 16 view px
    targets   K crops of the view at native pixels, tp x tp, offsets on whole output cells, per clip
              -> teacher -> window -> (B, C, t, g, g) each, compared with pred[..., oy:oy+g, ox:ox+g]
Student items vs clips: B student items (windows) come from Bc clips; item b uses clip `clip_idx[b]` and the
window starting at frame `f0[b]` (tubelet-aligned). One window per clip: clip_idx = 0..B-1. Two windows per
clip (T15 Q6 B): the teacher passes (view, K crops) are shared by both windows of a clip.
Losses: rec + temporal (mean over the K crops), input consistency (pred pooled to g vs feats), self-consistency:
    sc="feat"   thesis: noisy view -> teacher -> other feats, same guide
    sc="guide"  AnyUp 2D's method: changed guide (guide_aug_fn), same feats
    sc_out = out grid:  target = pred.detach(), on the shared encoding (cheap)
    sc_out != out grid: as AnyUp 2D train.py:221-228, target = AnyUp(guide, feats, sc_out) under no_grad,
                        prediction at sc_out with grad
"""
from __future__ import annotations

import contextlib
from typing import Callable, Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from anyup.backbones import interpolate_videomae_pos
from anyup.data.training.temporal_dynamics_loss import temporal_dynamics_loss
from anyup.data.training.tgm_loss import tgm_mag_loss
from anyup.loss import Cosine_MSE
from anyup.model import AnyUp

# Same model as Train_3D_full.ipynb cell 3 / 13 (cfg defaults).
MODEL_KWARGS = dict(input_dim=3, qk_dim=128, num_heads=4, window_ratio=0.1, kernel_size_lfu=5, t_k=3, window_t=3)
# Full lambdas (Train_3D_full cell 3); the training script ramps "temporal" over its warm-up.
LAMBDAS = dict(rec=1.0, inp=0.1, sc=0.1, temporal=0.2)
AUG_NOISE = 0.05            # sc="feat": view + 0.05 * randn (Train_3D_full cell 25)
SC_VARIANTS = ("feat", "guide")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ── losses: copied from Train_3D_full.ipynb cell 15 ───────────────────────────────────────────────────
_criterion = Cosine_MSE()


def cosine_mse_3d(pred, target):
    B, C, T, H, W = pred.shape
    return _criterion(pred.reshape(B, C, T * H, W), target.reshape(B, C, T * H, W))["total"]


def input_consistency_loss(pred, guidance):
    B, C, T, H, W = pred.shape
    _, _, _, Hg, Wg = guidance.shape
    pred_flat = pred.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)                    # (B*T, C, H, W)
    pred_coarse = F.adaptive_avg_pool2d(pred_flat, (Hg, Wg)).view(B, T, C, Hg, Wg).permute(0, 2, 1, 3, 4)
    return cosine_mse_3d(pred_coarse, guidance)                                         # (B, C, T, Hg, Wg)


# ── crop geometry ─────────────────────────────────────────────────────────────────────────────────────
def sample_offsets(K: int, batch: int, grid: int, r: int, gen: torch.Generator) -> torch.Tensor:
    """(K, B, 2) crop offsets (row, col) in output cells, each in [0, grid * (r - 1)]."""
    return torch.randint(0, grid * (r - 1) + 1, (K, batch, 2), generator=gen)


def cut_crops(view: torch.Tensor, offsets_k: torch.Tensor, crop_px: int, cell_px: int = 16) -> torch.Tensor:
    """view (B, F, 3, S, S), offsets_k (B, 2) in cells -> native-pixel crops (B, F, 3, crop_px, crop_px)."""
    S = view.shape[-1]
    out = []
    for b, (oy, ox) in enumerate(offsets_k.tolist()):
        y, x = oy * cell_px, ox * cell_px
        if not (0 <= y and y + crop_px <= S and 0 <= x and x + crop_px <= S):
            raise ValueError(f"cut_crops: offset ({oy}, {ox}) cells puts a {crop_px} px crop outside the {S} px view")
        out.append(view[b, :, :, y:y + crop_px, x:x + crop_px])
    return torch.stack(out)


def slice_pred(pred: torch.Tensor, offsets_k: torch.Tensor, grid: int) -> torch.Tensor:
    """pred (B, C, t, G_out, G_out), offsets_k (B, 2) -> (B, C, t, grid, grid): the window of each crop."""
    G_out = pred.shape[-1]
    out = []
    for b, (oy, ox) in enumerate(offsets_k.tolist()):
        if not (0 <= oy <= G_out - grid and 0 <= ox <= G_out - grid):
            raise ValueError(f"slice_pred: offset ({oy}, {ox}) outside a {G_out} output grid (window {grid})")
        out.append(pred[b, :, :, oy:oy + grid, ox:ox + grid])
    return torch.stack(out)


def resize_frames(x: torch.Tensor, size: int) -> torch.Tensor:
    """(B, F, 3, S, S) -> (B, F, 3, size, size), bilinear + antialias (as AnyUp 2D's resize)."""
    B, Fr, C, S, _ = x.shape
    if S == size:
        return x
    return F.interpolate(x.reshape(B * Fr, C, S, S), size=(size, size), mode="bilinear", align_corners=False,
                         antialias=True).view(B, Fr, C, size, size)


_resize_frames = resize_frames      # the T14 name


# ── teacher ───────────────────────────────────────────────────────────────────────────────────────────
class Teacher:
    """Frozen VideoMAE at any grid: position table resized from the native one (as anyup.backbones, T12)."""

    def __init__(self, model, device):
        self.model = model.eval().requires_grad_(False).to(device)
        c = model.config
        self.patch, self.tubelet, self.frames, self.dim = c.patch_size, c.tubelet_size, c.num_frames, c.hidden_size
        self.native_grid = c.image_size // c.patch_size                                 # 14 for videomae-base
        self.native_table = model.embeddings.position_embeddings.detach().clone()       # (1, t*14*14, C), CPU
        self.attn_impl = getattr(c, "_attn_implementation", "?")
        self.device, self.grid = torch.device(device), self.native_grid

    @classmethod
    def from_pretrained(cls, model_id="MCG-NJU/videomae-base", device="cuda"):
        from transformers import VideoMAEModel
        try:
            m = VideoMAEModel.from_pretrained(model_id, attn_implementation="sdpa")    # O(tokens) attention memory
        except (ValueError, ImportError):
            m = VideoMAEModel.from_pretrained(model_id)
        return cls(m, device)

    def to(self, device):
        device = torch.device(device)
        if device != self.device:
            self.model.to(device)
            emb = self.model.embeddings                                                 # plain attribute, not moved by .to()
            emb.position_embeddings = emb.position_embeddings.to(device)
            self.device = device
        return self

    def set_grid(self, grid: int):
        """Feature grid side; the teacher then expects grid * patch px."""
        if grid != self.grid:
            t_tok = self.frames // self.tubelet
            emb = self.model.embeddings
            emb.position_embeddings = interpolate_videomae_pos(
                self.native_table, t_tok, (self.native_grid,) * 2, (grid,) * 2).to(self.device)
            emb.patch_embeddings.image_size = (grid * self.patch,) * 2                  # HF checks the input size
            self.grid = grid
        return self

    @torch.no_grad()
    def __call__(self, video):
        """video (B, frames, 3, H, W) -> (B, C, frames // tubelet, grid, grid); H, W resized to grid * patch."""
        B, T, C, H, W = video.shape
        if T != self.frames:
            raise ValueError(f"Teacher: needs {self.frames} frames, got {T}")
        px = self.grid * self.patch
        if (H, W) != (px, px):
            video = F.interpolate(video.reshape(B * T, C, H, W), size=(px, px), mode="bilinear",
                                  align_corners=False).view(B, T, C, px, px)
        out = self.model(pixel_values=video).last_hidden_state                         # (B, t*g*g, C)
        return out.reshape(B, T // self.tubelet, self.grid, self.grid, self.dim).permute(0, 4, 1, 2, 3).contiguous()


class VJEPATeacher:
    """Frozen V-JEPA 2.1 encoder as the training teacher (T22, D-076); same interface as Teacher.
    16 real frames per clip → 8 feature frames (tubelet 2, `clip` mode as VJEPA21Adapter). Rotary positions
    rescale themselves to any grid, so set_grid only records the grid.
    amp: the teacher's own precision on CUDA, independent of the student's autocast (D-077). T4 measurement
    (T22, 2 clips × 16 × 224²): fp16 0.20 s/pass, cos vs fp32 0.999997 (min 0.99982); bf16 1.11 s, cos 0.99988;
    fp32 0.68 s. The T4 has fp16 tensor cores but no bf16 ones. Output always float32."""
    patch, tubelet, frames = 16, 2, 16
    VARIANTS = {"vjepa21-large": "large", "vjepa21-base": "base"}
    AMP = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}

    def __init__(self, model, device, dim: int, name: str = "vjepa21", amp: str = "fp16"):
        if amp not in self.AMP:
            raise ValueError(f"VJEPATeacher: amp must be one of {list(self.AMP)}, got {amp!r}")
        self.model = model.eval().requires_grad_(False).to(device)
        self.dim, self.name, self.amp = dim, name, amp
        self.attn_impl = "sdpa"                                                         # the official use_sdpa=True
        self.device, self.grid = torch.device(device), 14

    @classmethod
    def from_pretrained(cls, name="vjepa21-large", device="cuda", weights=None, cache_dir="/tmp/vjepa21", amp="fp16"):
        """weights: encoder-only file (anyup/scripts/extract_vjepa_encoder.py, the Kaggle dataset); None → the
        official 5.2 GB file is downloaded into cache_dir."""
        from anyup.backbones import VJEPA_URL, VJEPA21Adapter, build_vjepa21_encoder
        if name not in cls.VARIANTS:
            raise ValueError(f"VJEPATeacher: name must be one of {list(cls.VARIANTS)}, got {name!r}")
        arch, fname, dim = VJEPA21Adapter.VARIANTS[cls.VARIANTS[name]]
        model = build_vjepa21_encoder(arch, f"{cache_dir}/code", weights or f"{cache_dir}/{fname}", f"{VJEPA_URL}/{fname}")
        return cls(model, device, dim, name, amp)

    def to(self, device):
        device = torch.device(device)
        if device != self.device:
            self.model.to(device)
            self.device = device
        return self

    def set_grid(self, grid: int):
        self.grid = grid
        return self

    @torch.no_grad()
    def __call__(self, video):
        """video (B, 16, 3, H, W) ImageNet-normalized -> (B, C, 8, grid, grid); H, W resized to grid * 16."""
        B, T, C, H, W = video.shape
        if T != self.frames:
            raise ValueError(f"VJEPATeacher: needs {self.frames} frames, got {T}")
        px, g, t = self.grid * self.patch, self.grid, self.frames // self.tubelet
        if (H, W) != (px, px):
            video = F.interpolate(video.reshape(B * T, C, H, W), size=(px, px), mode="bilinear",
                                  align_corners=False).view(B, T, C, px, px)
        dt = self.AMP[self.amp]
        # own autocast: overrides the caller's (bf16) for the teacher only; off on CPU (tests) and for fp32
        with torch.autocast(device_type=self.device.type, dtype=dt or torch.float32,
                            enabled=dt is not None and self.device.type == "cuda"):
            tokens = self.model(video.permute(0, 2, 1, 3, 4))                          # (B, 3, 16, px, px) -> (B, t*g*g, dim)
        tokens = tokens.float()                                                         # targets in float32 (+≈ 6 MB per pass vs bf16)
        if tuple(tokens.shape) != (B, t * g * g, self.dim):
            raise RuntimeError(f"VJEPATeacher: encoder returned {tuple(tokens.shape)}, expected {(B, t * g * g, self.dim)}")
        return tokens.reshape(B, t, g, g, self.dim).permute(0, 4, 1, 2, 3).contiguous()   # token order (t, h, w)


def teacher_from_name(name: str, device="cuda", weights: Optional[str] = None, amp: Optional[str] = None):
    """Config name -> teacher: "vjepa21-large" / "vjepa21-base" (V-JEPA 2.1, T22) or a HF VideoMAE id (T15).
    amp: V-JEPA's own precision ("fp16" / "bf16" / "fp32"; None = "fp16", D-077). VideoMAE has none: it runs in
    the caller's autocast, as in T15."""
    if name in VJEPATeacher.VARIANTS:
        return VJEPATeacher.from_pretrained(name, device, weights, amp=amp or "fp16")
    if weights or amp:
        raise ValueError(f"teacher_from_name: teacher_weights / teacher_amp are only used by V-JEPA teachers, not {name!r}")
    return Teacher.from_pretrained(name, device)


# ── gradient checkpointing ────────────────────────────────────────────────────────────────────────────
class _Ckpt(nn.Module):
    """Runs the wrapped module under non-reentrant activation checkpointing (inputs kept, rest recomputed)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, *args, **kwargs):
        return checkpoint(self.m, *args, use_reentrant=False, **kwargs)


def apply_checkpointing(anyup: AnyUp) -> AnyUp:
    """Each layer of the 5 encoders and the cross-attention block becomes its own checkpoint segment, so the
    backward peak holds the segment inputs plus one segment's activations, not the whole image half.
    Note: the wrapped model's state_dict keys gain '.m' (strip with `plain_state_dict` before saving)."""
    for name in ("image_encoder", "query_encoder", "key_encoder", "key_features_encoder", "aggregation"):
        seq = getattr(anyup, name)
        for i in range(len(seq)):
            seq[i] = _Ckpt(seq[i])
    anyup.cross_decode = _Ckpt(anyup.cross_decode)
    return anyup


def freeze_unused(module: nn.Module):
    """Freeze the cross-attention's `out_proj` (weight, bias): AnyUp uses only the attention *weights* of
    nn.MultiheadAttention (`_, attn = self.attention(...)`, modules/cross_attention3d.py), so `out_proj` never
    gets a gradient. Freezing changes nothing in training (AdamW skips parameters without a gradient) and lets
    DDP run without find_unused_parameters. Returns the frozen names."""
    names = []
    for n, p in module.named_parameters():
        if "attention.out_proj" in n:
            p.requires_grad_(False)
            names.append(n)
    return names


def plain_state_dict(module: nn.Module) -> Dict[str, torch.Tensor]:
    """state_dict of an AnyUp with or without checkpointing / DDP wrappers, in the plain AnyUp key layout
    (as the checkpoints of Train_3D_full.ipynb, key "anyup"): drops 'module.' (DDP), 'anyup.' (StudentStep)
    and '.m' (_Ckpt) parts."""
    out = {}
    for k, v in module.state_dict().items():
        parts = k.split(".")
        while parts and parts[0] in ("module", "anyup"):
            parts = parts[1:]
        parts = [p for p in parts if p != "m"]
        out[".".join(parts)] = v
    return out


# ── student ───────────────────────────────────────────────────────────────────────────────────────────
class StudentStep(nn.Module):
    """The student part of the step as one forward (so DDP can wrap it): encode the guide once, decode, then the
    self-consistency pass.
      sc_out == out grid: target = pred.detach() (returned as None); sc="feat" decodes other features on the shared
                          encoding, sc="guide" encodes the changed guide again.
      sc_out != out grid: as AnyUp 2D (train.py): target = AnyUp(guide, feats, sc_out) under no_grad, prediction =
                          AnyUp(guide, other feats) [feat] or AnyUp(changed guide, feats) [guide] at sc_out, with grad."""

    def __init__(self, anyup):
        super().__init__()
        self.anyup = anyup

    def forward(self, guide, feats, out_size, sc_fn=None, sc_out=None, tick=None):
        tick = tick or (lambda name: None)
        encoded = self.anyup.encode_image(guide, feats.shape, out_size)    # q (B, qk, t, Go, Go), k_img (B, qk, t, g, g)
        tick("encode")
        pred = self.anyup.decode(encoded, feats)                           # (B, C, t_tok, Go, Go)
        tick("decode_main")
        pred_sc = sc_target = None
        if sc_fn is not None:
            kind, x = sc_fn()                                              # feat: (B, C, t_tok, g, g); guide: (B, 3, T, G, G)
            tick("sc_prep")
            sc_out = tuple(sc_out or out_size)
            if sc_out == tuple(out_size):
                if kind == "feat":
                    pred_sc = self.anyup.decode(encoded, x)
                else:
                    pred_sc = self.anyup.decode(self.anyup.encode_image(x, feats.shape, out_size), feats)
            else:
                with torch.no_grad():
                    sc_target = self.anyup(guide, feats, output_size=sc_out)           # (B, C, t_tok, S, S)
                g_in, f_in = (guide, x) if kind == "feat" else (x, feats)
                pred_sc = self.anyup(g_in, f_in, output_size=sc_out)                   # (B, C, t_tok, S, S)
            tick("sc_pass")
        return pred, pred_sc, sc_target


# ── one step's losses ─────────────────────────────────────────────────────────────────────────────────
def _take(feats_clips, clip_idx, tok0, t_tok):
    """(Bc, C, 8, g, g) per clip -> (B, C, t_tok, g, g): item b = clip clip_idx[b], tubelets tok0[b] ..."""
    return torch.stack([feats_clips[c, :, t:t + t_tok] for c, t in zip(clip_idx, tok0)])


def crop_losses(teacher: Teacher, student: nn.Module, view: torch.Tensor, offsets: torch.Tensor, *,
                T: int, r: int, guide_px: int, sc: str, sc_out: int, lambdas: Dict[str, float],
                f0: Optional[Sequence[int]] = None, clip_idx: Optional[Sequence[int]] = None,
                guide_aug_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None, dev=None,
                student_ctx=None, tick=None) -> Dict[str, torch.Tensor]:
    """The crop-as-target losses of one step. The caller runs it under autocast and does backward / step.

    view     (Bc, 16, 3, S, S) ImageNet-normalized clips on the teacher's device, S = teacher px * r
    offsets  (K, Bc, 2) crop offsets per clip, in output cells (sample_offsets)
    f0       per student item: first frame of its window (tubelet-aligned); default 0 for every item
    clip_idx per student item: its clip in `view`; default 0..Bc-1 (one window per clip)
    sc       "feat" or "guide"; guide_aug_fn(guide (B, 3, T, G, G)) -> changed guide (sc="guide")
    student_ctx  context manager around the student part (the profiler's offload hooks); default none
    lambdas  {"rec", "inp", "sc", "temporal"} and optionally "tgm_mag" (A', T22; missing or 0 = not computed)
    Returns weighted terms {"rec", "inp", "sc", "temporal", "tgm_mag"} and "total" (0-dim tensors); "temporal"
    and "tgm_mag" are 0 for a 1-tubelet window."""
    if sc not in SC_VARIANTS:
        raise ValueError(f"crop_losses: sc must be one of {SC_VARIANTS}, got {sc!r}")
    if sc == "guide" and guide_aug_fn is None:
        raise ValueError("crop_losses: sc='guide' needs guide_aug_fn")
    tick = tick or (lambda name: None)
    dev = torch.device(dev) if dev is not None else view.device
    Bc, K = view.shape[0], offsets.shape[0]
    clip_idx = list(range(Bc)) if clip_idx is None else [int(c) for c in clip_idx]
    f0 = [0] * len(clip_idx) if f0 is None else [int(f) for f in f0]
    tub, tp, g = teacher.tubelet, teacher.grid * teacher.patch, teacher.grid
    t_tok = T // tub
    if T % tub or any(f % tub or not 0 <= f <= teacher.frames - T for f in f0) or len(f0) != len(clip_idx):
        raise ValueError(f"crop_losses: bad windows T={T}, f0={f0}, clip_idx={clip_idx} "
                         f"(tubelet {tub}, {teacher.frames} frames)")
    if view.shape[-1] != tp * r:
        raise ValueError(f"crop_losses: view {view.shape[-1]} px, expected teacher px {tp} * r {r}")
    tok0 = [f // tub for f in f0]
    win = lambda fc: _take(fc, clip_idx, tok0, t_tok).to(dev)                    # (B, C, t_tok, g, g)
    off_items = offsets[:, clip_idx]                                            # (K, B, 2)

    full_in = resize_frames(view, tp)                                           # (Bc, 16, 3, tp, tp)
    feats = win(teacher(full_in))                                               # (B, C, t_tok, g, g)
    gts = [win(teacher(cut_crops(view, offsets[k], tp))) for k in range(K)]     # K x (B, C, t_tok, g, g)
    frames = torch.stack([view[c, f:f + T] for c, f in zip(clip_idx, f0)])      # (B, T, 3, S, S)
    guide = resize_frames(frames, guide_px).permute(0, 2, 1, 3, 4).to(dev)     # (B, 3, T, G, G)
    tick("teacher")

    if sc == "feat":
        sc_fn = lambda: ("feat", win(teacher(full_in + AUG_NOISE * torch.randn_like(full_in))))
    else:
        sc_fn = lambda: ("guide", guide_aug_fn(guide))
    with (student_ctx or contextlib.nullcontext()):
        pred, pred_sc, sc_target = student(guide, feats, (g * r,) * 2, sc_fn=sc_fn, sc_out=(sc_out,) * 2, tick=tick)
        rec = sum(cosine_mse_3d(slice_pred(pred, off_items[k], g), gts[k]) for k in range(K)) / K
        out = {"rec": rec * lambdas["rec"], "inp": input_consistency_loss(pred, feats) * lambdas["inp"]}
        loss = out["rec"] + out["inp"]
        out["sc"] = cosine_mse_3d(pred_sc, pred.detach() if sc_target is None else sc_target) * lambdas["sc"]
        loss = loss + out["sc"]
        if t_tok > 1:
            tmp = sum(temporal_dynamics_loss(slice_pred(pred, off_items[k], g), gts[k]) for k in range(K))
            out["temporal"] = tmp / K * lambdas["temporal"]
            loss = loss + out["temporal"]
            lam_mag = lambdas.get("tgm_mag", 0.0)
            if lam_mag > 0:                     # λ = 0: not computed, so the step is exactly the pre-T22 code path
                mag = sum(tgm_mag_loss(slice_pred(pred, off_items[k], g), gts[k]) for k in range(K))
                out["tgm_mag"] = mag / K * lam_mag
                loss = loss + out["tgm_mag"]
            else:
                out["tgm_mag"] = torch.zeros((), device=loss.device)
        else:
            out["temporal"] = torch.zeros((), device=loss.device)
            out["tgm_mag"] = torch.zeros((), device=loss.device)
        out["total"] = loss
        tick("loss")
    return out


# ── AnyUp 2D's guide augmentation (sc="guide"; T15 Q5) ────────────────────────────────────────────────
def build_guide_augment(strength: float = 1.0, noise: bool = True):
    """AnyUp 2D's augmentation list, copied from anyup/utils/training.py `build_augmentation_transform`
    (config/base.yaml augmentation_strength 1.0), without its resize / crop / normalize. Input and output:
    uint8 (..., 3, H, W) -> float [0, 1]. torchvision v2 draws the random parameters once per call, so a
    (T, 3, H, W) clip gets the same change on every frame (no fake flicker); GaussianNoise is per pixel.
    noise=False drops the last (per-pixel) step: only for the test that every frame gets the same draw."""
    import torchvision.transforms.v2 as Tv
    s = strength
    return Tv.Compose([
        Tv.RandomApply([Tv.ColorJitter(0.2, 0.2, 0.3, 0.05), Tv.RandomPhotometricDistort(p=0.5)], p=0.5 ** (1 / s)),
        Tv.RandomGrayscale(p=0.1 ** (1 / s)),
        Tv.RandomApply([Tv.GaussianBlur(kernel_size=5, sigma=(0.3, 1.5))], p=0.35 ** (1 / s)),
        Tv.RandomChoice([Tv.JPEG(95), Tv.JPEG(80), Tv.JPEG(60), Tv.JPEG(40)], p=[0.25, 0.35, 0.25, 0.15]),
        Tv.RandomApply([Tv.RandomAutocontrast()], p=0.2 ** (1 / s)),
        Tv.RandomApply([Tv.RandomEqualize()], p=0.15 ** (1 / s)),
        Tv.RandomApply([Tv.RandomAdjustSharpness(1.5)], p=0.2 ** (1 / s)),
        Tv.RandomApply([Tv.RandomPosterize(bits=5)], p=0.1 ** (1 / s)),
        Tv.RandomApply([Tv.RandomSolarize(threshold=0.9)], p=0.05 ** (1 / s)),
        Tv.RandomApply([Tv.RandomInvert()], p=0.02 ** (1 / s)),
        Tv.ToDtype(torch.float32, scale=True),
    ] + ([Tv.RandomApply([Tv.GaussianNoise(sigma=0.03, clip=True)], p=0.6 ** (1 / s))] if noise else []))


def augment_guide_frames(frames01: torch.Tensor, aug, guide_px: int) -> torch.Tensor:
    """frames01 (T, 3, S, S) float in [0, 1] (one window of one clip) -> augmented guide (T, 3, G, G),
    ImageNet-normalized. As AnyUp 2D: augment at the view size, then resize to the guide size (antialias)."""
    x = (frames01.clamp(0, 1) * 255).round().to(torch.uint8)                     # (T, 3, S, S) uint8
    x = aug(x)                                                                  # (T, 3, S, S) float [0, 1]
    if x.shape[-1] != guide_px:
        x = F.interpolate(x, size=(guide_px, guide_px), mode="bilinear", align_corners=False, antialias=True)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous()                                      # (T, 3, G, G)
