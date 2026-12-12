"""Training-step memory and time profiler (T14, P2_optimization): the crop-as-target pipeline (AnyUp 2D scheme).

Runs one AnyUp3D training step of the planned crop-as-target scheme on random video and measures per phase:
wall time, peak GPU memory (both GPUs), offloaded bytes and process RAM. A sweep searches the largest zoom r,
guide, frames and batch per memory method, catching CUDA OOM.

Geometry (T14 Q&A, Monzir 2026-12-12; AnyUp 2D: train.py, BatchMultiCrop). tp = teacher input px, g = tp / 16:
    view      (B, 16, 3, S, S)      S = tp * r: the big view (data: random square of the video, resized)
    input     teacher(view resized to tp)              -> feats (B, C, t_tok, g, g)       real, sharp
    guide     first T frames of the view resized to G  -> (B, 3, T, G, G)
    output    AnyUp(guide, feats, (g*r, g*r))          -> pred  (B, C, t_tok, g*r, g*r)   one cell = 16 view px
    targets   K crops of the view at native pixels, tp x tp, offsets on whole output cells
              -> teacher -> (B, C, t_tok, g, g) each, compared with pred[..., oy:oy+g, ox:ox+g]
Losses (weights as Train_3D_full cell 3): rec + temporal (mean over the K crops), input consistency
(pred pooled to g vs feats, = AnyUp 2D's downsampling term), self-consistency 0.1 at output size sc_out:
    sc="feat"   ours: noisy view -> teacher -> other feats, same guide
    sc="guide"  AnyUp 2D's: changed guide (brightness / contrast / noise stand-in), same feats
    sc_out = 224 (AnyUp 2D): target = AnyUp(guide, feats) at 224^2 under no_grad, prediction at 224^2 with grad
    sc_out = training grid: target = pred.detach(), on the shared encoding (cheap)
Sweep: AnyUp 2D's resolutions first (EXACT_2D), downgraded only when they do not fit (batch, then K, then
resolution); then settings beyond 2D (r = 3, 4, guide 448, teacher 448) on top of what fit.
Teacher passes per step: 1 + K (+ 1 for sc="feat"), all under no_grad.

Memory methods (only inside this module; anyup/model.py is not changed):
    normal              as training today
    ckpt                activation checkpointing per encoder layer, per decode layer and of the cross-attention
    cpu_offload         saved activations of the student forward (>= offload_min_bytes) to pinned CPU RAM
    gpu1_offload        same, to GPU 1; the teacher also runs on GPU 1
    teacher_gpu1        teacher on GPU 1, student on GPU 0
    ckpt_teacher_gpu1   ckpt + teacher on GPU 1

CPU-side measurement only (perf_counter, CUDA memory counters, psutil). The phase boundaries synchronize
the GPUs, which costs a little time but makes the per-phase numbers exact.
"""
from __future__ import annotations

import contextlib
import csv
import gc
import math
import statistics
import time
import traceback
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from anyup.backbones import interpolate_videomae_pos
from anyup.data.training.temporal_dynamics_loss import temporal_dynamics_loss
from anyup.loss import Cosine_MSE
from anyup.model import AnyUp

GIB = 1024 ** 3

# Same model as Train_3D_full.ipynb cell 3 / 13 (cfg defaults).
MODEL_KWARGS = dict(input_dim=3, qk_dim=128, num_heads=4, window_ratio=0.1, kernel_size_lfu=5, t_k=3, window_t=3)
# Full lambdas (cell 3), temporal lambda after its warm-up: the heaviest step training ever runs.
LAMBDAS = dict(rec=1.0, inp=0.1, sc=0.1, temporal=0.2)
AUG_NOISE = 0.05            # sc="feat": view + 0.05 * randn (cell 25)
LR, WEIGHT_DECAY, GRAD_CLIP = 2e-4, 1e-4, 1.0   # cell 3 values; they do not change memory or time

METHODS = {   # name -> (checkpointing, offload target, teacher on GPU 1)
    "normal":            (False, None,   False),
    "ckpt":              (True,  None,   False),
    "cpu_offload":       (False, "cpu",  False),
    "gpu1_offload":      (False, "gpu1", True),
    "teacher_gpu1":      (False, None,   True),
    "ckpt_teacher_gpu1": (True,  None,   True),
}
SC_VARIANTS = ("feat", "guide")
OK, OOM, RAM_BUDGET, SKIP_NO_GPU1, PRUNED, ERROR = "OK", "OOM", "RAM_BUDGET", "SKIP_NO_GPU1", "PRUNED", "ERROR"
PHASES = ("teacher", "encode", "decode_main", "sc_prep", "sc_pass", "loss", "backward", "optim")
FWD_PHASES = ("encode", "decode_main", "sc_prep", "sc_pass", "loss")


@dataclass(frozen=True)
class StepConfig:
    method: str
    teacher_px: int  # tp: teacher input size (224 native, 448 with a resized position table)
    sc: str          # self-consistency variant, "feat" or "guide"
    sc_out: int      # self-consistency output side (AnyUp 2D: 224); = out_grid -> cheap shared-encoding path
    r: int           # zoom: view = tp * r px, output grid = g * r
    guide: int       # G: guide side in px
    T: int           # student frames per clip (T // 2 tubelets)
    batch: int       # clips per step
    K: int           # target crops per clip (one teacher pass each)

    @property
    def grid(self) -> int:
        return self.teacher_px // 16     # g: input / crop feature grid (VideoMAE patch 16)

    @property
    def out_grid(self) -> int:
        return self.grid * self.r

    @property
    def view_px(self) -> int:
        return self.teacher_px * self.r

    def key(self):
        return (self.method, self.teacher_px, self.sc, self.sc_out, self.r, self.guide, self.T, self.batch, self.K)


class RamBudgetExceeded(RuntimeError):
    pass


# ── losses: copied from Train_3D_full.ipynb cell 15 (training defines them in the notebook) ──────────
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


# ── crop geometry (pure torch; the training code can reuse it) ───────────────────────────────────────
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


def _resize_frames(x: torch.Tensor, size: int) -> torch.Tensor:
    """(B, F, 3, S, S) -> (B, F, 3, size, size), bilinear + antialias (as AnyUp 2D's resize)."""
    B, Fr, C, S, _ = x.shape
    if S == size:
        return x
    return F.interpolate(x.reshape(B * Fr, C, S, S), size=(size, size), mode="bilinear", align_corners=False,
                         antialias=True).view(B, Fr, C, size, size)


def photometric_augment(guide: torch.Tensor, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """sc="guide": per-clip brightness / contrast change + pixel noise on (B, 3, T, G, G), no grad. Stands in for
    AnyUp 2D's colour / blur / JPEG list (same memory and time class: element-wise, no gradient)."""
    B = guide.shape[0]
    shape = (B, 1, 1, 1, 1)
    u = lambda: torch.rand(shape, device=guide.device, generator=gen) - 0.5
    with torch.no_grad():
        mean = guide.mean(dim=(1, 2, 3, 4), keepdim=True)
        out = (guide - mean) * (1 + 0.4 * u()) + mean + 0.4 * u()
        return out + 0.03 * torch.randn(guide.shape, device=guide.device, generator=gen)


# ── teacher ───────────────────────────────────────────────────────────────────────────────────────────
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


# ── memory methods ────────────────────────────────────────────────────────────────────────────────────
class _Ckpt(nn.Module):
    """Runs the wrapped module under non-reentrant activation checkpointing (inputs kept, rest recomputed)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, *args, **kwargs):
        return checkpoint(self.m, *args, use_reentrant=False, **kwargs)


def apply_checkpointing(anyup: AnyUp) -> AnyUp:
    """Each layer of the 5 encoders and the cross-attention block becomes its own checkpoint segment, so the
    backward peak holds the segment inputs plus one segment's activations, not the whole image half."""
    for name in ("image_encoder", "query_encoder", "key_encoder", "key_features_encoder", "aggregation"):
        seq = getattr(anyup, name)
        for i in range(len(seq)):
            seq[i] = _Ckpt(seq[i])
    anyup.cross_decode = _Ckpt(anyup.cross_decode)
    return anyup


class Offloader:
    """saved_tensors_hooks: moves tensors autograd saves (>= min_bytes, on a CUDA device) to pinned CPU RAM or
    another GPU, and back in backward. The CPU target stops (RamBudgetExceeded) before the budget or the RAM
    reserve would be crossed, because running out of host RAM kills the kernel instead of raising."""

    def __init__(self, target, min_bytes=1 << 20, ram_budget_gib=20.0, ram_reserve_gib=4.0):
        self.target = target                 # "cpu" or a torch.device
        self.min_bytes, self.budget, self.reserve = min_bytes, ram_budget_gib * GIB, ram_reserve_gib * GIB
        self.bytes = 0

    def pack(self, t):
        nb = t.numel() * t.element_size()
        if t.device.type != "cuda" or nb < self.min_bytes:
            return t.detach()      # not t: a tensor kept as-is closes a cycle through its own grad_fn, which only
                                   # backward() breaks, so a step that dies before backward (OOM) would leak its graph
        if self.target == "cpu":
            if self.bytes + nb > self.budget:
                raise RamBudgetExceeded(f"offload would pass the {self.budget / GIB:.1f} GiB budget")
            if psutil.virtual_memory().available - nb < self.reserve:
                raise RamBudgetExceeded(f"host RAM would drop below the {self.reserve / GIB:.1f} GiB reserve")
            buf = torch.empty(t.size(), dtype=t.dtype, pin_memory=True)
            buf.copy_(t, non_blocking=True)
        else:
            buf = t.to(self.target, non_blocking=True)
        self.bytes += nb
        return (t.device, buf)

    @staticmethod
    def unpack(p):
        if isinstance(p, tuple):
            dev, buf = p
            return buf.to(dev, non_blocking=True)
        return p

    def hooks(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)



# ── one training step ─────────────────────────────────────────────────────────────────────────────────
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

class _Meter:
    """Phase timer + per-phase peak memory per device + peak process RSS."""

    def __init__(self, devices):
        self.devs = [d for d in devices if d.type == "cuda"]
        self.proc = psutil.Process()

    def _sync(self):
        for d in self.devs:
            torch.cuda.synchronize(d)

    def start(self):
        self._sync()
        for d in self.devs:
            torch.cuda.reset_peak_memory_stats(d)
        self.t = time.perf_counter()
        self.ms, self.peak, self.rss = {}, {}, self.proc.memory_info().rss

    def tick(self, name):
        self._sync()
        now = time.perf_counter()
        self.ms[name] = self.ms.get(name, 0.0) + 1e3 * (now - self.t)
        self.t = now
        for i, d in enumerate(self.devs):
            self.peak[(name, i)] = max(self.peak.get((name, i), 0), torch.cuda.max_memory_allocated(d))
            torch.cuda.reset_peak_memory_stats(d)
        self.rss = max(self.rss, self.proc.memory_info().rss)



class StepRunner:
    """Builds a fresh, seeded AnyUp3D per configuration and times `warmup + timed` training steps."""

    def __init__(self, teacher: Teacher, dev0="cuda:0", dev1=None, seed=0, amp_dtype=torch.bfloat16,
                 offload_min_bytes=1 << 20, ram_budget_gib=20.0, ram_reserve_gib=4.0, wrap_student=None):
        self.teacher, self.seed, self.amp_dtype = teacher, seed, amp_dtype
        self.dev0 = torch.device(dev0)
        self.dev1 = torch.device(dev1) if dev1 is not None else None
        self.offload_min_bytes, self.ram_budget_gib, self.ram_reserve_gib = offload_min_bytes, ram_budget_gib, ram_reserve_gib
        self.wrap_student = wrap_student          # DDP hook: StudentStep -> wrapped module

    # one step; raises on OOM / RAM budget
    def _step(self, cfg, student, opt, scaler, view, offsets, offloader, meter):
        teacher, dev0 = self.teacher, self.dev0
        t_tok, g, tp = cfg.T // teacher.tubelet, cfg.grid, cfg.teacher_px
        win = lambda f: f[:, :, :t_tok].to(dev0)                          # student window: first t_tok tubelets

        meter.start()
        with torch.autocast(device_type=dev0.type, dtype=self.amp_dtype):
            full_in = _resize_frames(view, tp)                             # (B, 16, 3, tp, tp)
            feats = win(teacher(full_in))                                  # (B, C, t_tok, g, g)
            gts = [win(teacher(cut_crops(view, offsets[k], tp))) for k in range(cfg.K)]   # K x (B, C, t_tok, g, g)
            guide = _resize_frames(view[:, :cfg.T], cfg.guide).permute(0, 2, 1, 3, 4).to(dev0)   # (B, 3, T, G, G)
            meter.tick("teacher")

            if cfg.sc == "feat":
                sc_fn = lambda: ("feat", win(teacher(full_in + AUG_NOISE * torch.randn_like(full_in))))
            else:
                sc_fn = lambda: ("guide", photometric_augment(guide))
            # no identity saved_tensors_hooks here: they leak the whole graph when a step dies before backward (OOM),
            # and every later config then OOMs too (Kaggle run 1, 2026-12-12)
            ctx = offloader.hooks() if offloader is not None else contextlib.nullcontext()
            with ctx:
                pred, pred_sc, sc_target = student(guide, feats, (cfg.out_grid,) * 2, sc_fn=sc_fn,
                                                   sc_out=(cfg.sc_out,) * 2, tick=meter.tick)
                rec = sum(cosine_mse_3d(slice_pred(pred, offsets[k], g), gts[k]) for k in range(cfg.K)) / cfg.K
                loss = rec * LAMBDAS["rec"] + input_consistency_loss(pred, feats) * LAMBDAS["inp"]
                loss = loss + cosine_mse_3d(pred_sc, pred.detach() if sc_target is None else sc_target) * LAMBDAS["sc"]
                if t_tok > 1:
                    tmp = sum(temporal_dynamics_loss(slice_pred(pred, offsets[k], g), gts[k]) for k in range(cfg.K))
                    loss = loss + tmp / cfg.K * LAMBDAS["temporal"]
                meter.tick("loss")

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        meter.tick("backward")
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), GRAD_CLIP)
        scaler.step(opt)
        scaler.update()
        meter.tick("optim")
        return float(loss.detach())

    def run_config(self, cfg: StepConfig, warmup=2, timed=5) -> Dict:
        ckpt, off_target, teacher_gpu1 = METHODS[cfg.method]
        row = dict(asdict(cfg), grid=cfg.grid, out_grid=cfg.out_grid, view_px=cfg.view_px,
                   t_tok=cfg.T // self.teacher.tubelet, teacher_passes=1 + cfg.K + (cfg.sc == "feat"),
                   teacher_attn=self.teacher.attn_impl, warmup=warmup, timed=timed, status=OK, error="")
        if cfg.sc not in SC_VARIANTS:
            raise ValueError(f"run_config: sc must be one of {SC_VARIANTS}, got {cfg.sc!r}")
        if (teacher_gpu1 or off_target == "gpu1") and self.dev1 is None:
            row.update(status=SKIP_NO_GPU1)
            return row
        t_dev = self.dev1 if teacher_gpu1 else self.dev0
        self.teacher.to(t_dev).set_grid(cfg.grid)

        torch.manual_seed(self.seed)
        anyup = AnyUp(**MODEL_KWARGS).to(self.dev0)
        if ckpt:
            apply_checkpointing(anyup)
        student = StudentStep(anyup).train()
        if self.wrap_student is not None:
            student = self.wrap_student(student)
        opt = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scaler = torch.amp.GradScaler(self.dev0.type, enabled=self.dev0.type == "cuda")   # as training (cell 13)
        offloader = None
        if off_target is not None:
            offloader = Offloader("cpu" if off_target == "cpu" else self.dev1, self.offload_min_bytes,
                                  self.ram_budget_gib, self.ram_reserve_gib)
        meter = _Meter([d for d in (self.dev0, self.dev1) if d is not None])

        gen = torch.Generator().manual_seed(self.seed)
        offsets = sample_offsets(cfg.K, cfg.batch, cfg.grid, cfg.r, gen)  # (K, B, 2) output cells
        steps, t0 = [], time.perf_counter()
        try:
            vgen = torch.Generator(device=t_dev).manual_seed(self.seed)
            view = torch.rand((cfg.batch, self.teacher.frames, 3, cfg.view_px, cfg.view_px), generator=vgen,
                              device=t_dev)                                # (B, 16, 3, S, S)
            for i in range(warmup + timed):
                if offloader is not None:
                    offloader.bytes = 0
                loss = self._step(cfg, student, opt, scaler, view, offsets, offloader, meter)
                if i >= warmup:
                    steps.append(dict(ms=dict(meter.ms), peak=dict(meter.peak), rss=meter.rss, loss=loss,
                                      off=offloader.bytes if offloader is not None else 0))
        except torch.cuda.OutOfMemoryError as e:
            row.update(status=OOM, error=_oom_device(str(e)))
        except RamBudgetExceeded as e:
            row.update(status=RAM_BUDGET, error=str(e))
        except RuntimeError as e:
            if "out of memory" not in str(e):
                row.update(status=ERROR, error=f"{type(e).__name__}: {str(e)[:300]}")
                traceback.print_exc()
            else:
                row.update(status=OOM, error=_oom_device(str(e)))
        row["seconds_total"] = round(time.perf_counter() - t0, 1)
        if row["status"] == OK:
            row.update(_aggregate(steps, cfg.batch, cfg.T, len(meter.devs)))
        if row["status"] == OK and not math.isfinite(row["loss"]):
            row.update(status=ERROR, error="non-finite loss")
        del student, anyup, opt, scaler, offloader, steps
        _free(self.dev0, self.dev1)
        return row

def _oom_device(msg):
    for i in range(8):
        if f"GPU {i}" in msg or f"cuda:{i}" in msg:
            return f"GPU {i}"
    return "GPU ?"


def _free(*devs):
    gc.collect()
    for d in devs:
        if d is not None and d.type == "cuda":
            with torch.cuda.device(d):
                torch.cuda.empty_cache()


def _aggregate(steps, batch, T, n_dev):
    s = [sum(st["ms"].values()) / 1e3 for st in steps]
    med = statistics.median(s)
    out = dict(s_step=round(med, 4), s_step_min=round(min(s), 4), s_step_max=round(max(s), 4),
               clips_per_s=round(batch / med, 4), frames_per_s=round(batch * T / med, 3),
               loss=steps[-1]["loss"], offload_gib=round(max(st["off"] for st in steps) / GIB, 3),
               rss_peak_gib=round(max(st["rss"] for st in steps) / GIB, 3))
    for p in PHASES:
        out[f"ms_{p}"] = round(statistics.median(st["ms"].get(p, 0.0) for st in steps), 1)
    for i in range(n_dev):
        pk = lambda names: max((st["peak"].get((n, i), 0) for st in steps for n in names), default=0) / GIB
        out[f"gib_dev{i}_peak"] = round(pk(PHASES), 3)
        out[f"gib_dev{i}_teacher"] = round(pk(("teacher", "sc_prep")), 3)
        out[f"gib_dev{i}_fwd"] = round(pk(FWD_PHASES), 3)
        out[f"gib_dev{i}_bwd"] = round(pk(("backward",)), 3)
    return out




# ── sweep: AnyUp 2D resolutions first, then downgrades, then upgrades ────────────────────────────────
# AnyUp 2D (train.py / BatchMultiCrop / base.yaml, patch-16 backbones): view 448, input 224 -> 14x14, 4 crops of
# 224 -> 14x14, output 28x28, guide 224, self-consistency output 224x224, batch 4. Monzir 2026-12-12: match its
# resolutions and comparison sizes; when it does not fit, downgrade batch first, then K, then resolution.
EXACT_2D = dict(teacher_px=224, r=2, guide=224, sc_out=224, batch=4, K=4)
LADDER_BK = ((4, 4), (2, 4), (1, 4), (1, 2), (1, 1))      # (batch, K): batch first, then K


def ladder(out_grid: int, sc_outs=(224, 112, 56), low_guide: int = 112) -> List[Tuple[int, int, int, int]]:
    """Rungs (guide, sc_out, batch, K), best first. Resolution steps after batch and K: the self-consistency
    output 224 -> 112 -> 56 -> the training grid (cheap shared path), then the guide 224 -> low_guide."""
    sizes = [s for s in sc_outs if s > out_grid] + [out_grid]
    rungs = [(224, s, b, k) for s in sizes for b, k in LADDER_BK]
    return rungs + [(low_guide, out_grid, b, k) for b, k in LADDER_BK]


def describe_rung(guide, sc_out, batch, K, out_grid):
    d = []
    if batch != EXACT_2D["batch"]:
        d.append(f"batch {EXACT_2D['batch']}→{batch}")
    if K != EXACT_2D["K"]:
        d.append(f"K {EXACT_2D['K']}→{K}")
    if sc_out != EXACT_2D["sc_out"]:
        d.append(f"sc {EXACT_2D['sc_out']}²→{sc_out}²")
    if guide != EXACT_2D["guide"]:
        d.append(f"guide {EXACT_2D['guide']}→{guide}")
    return "exact AnyUp 2D" if not d else ", ".join(d)


CSV_FIELDS = (["stage", "rung", "method", "teacher_px", "sc", "sc_out", "r", "grid", "out_grid", "view_px", "guide",
               "T", "t_tok", "batch", "K", "teacher_passes", "status", "error", "s_step", "s_step_min", "s_step_max",
               "clips_per_s", "frames_per_s"]
              + [f"ms_{p}" for p in PHASES]
              + [f"gib_dev{i}_{k}" for i in (0, 1) for k in ("peak", "teacher", "fwd", "bwd")]
              + ["offload_gib", "rss_peak_gib", "loss", "teacher_attn", "warmup", "timed", "seconds_total"])


def _key_of(row):
    return (row["method"], int(row["teacher_px"]), row["sc"], int(row["sc_out"]), int(row["r"]), int(row["guide"]),
            int(row["T"]), int(row["batch"]), int(row["K"]))


def read_rows(csv_path) -> List[Dict]:
    p = Path(csv_path)
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def _append(csv_path, row, fields):
    p = Path(csv_path)
    new = not p.exists()
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


class _Recorder:
    """Runs a config, or reuses its row from the CSV (resume), or writes it as PRUNED."""

    def __init__(self, run_fn, csv_path, log):
        self.run_fn, self.csv_path, self.log = run_fn, csv_path, log
        self.done = {_key_of(r): r for r in read_rows(csv_path)}
        self.rows: List[Dict] = []

    def __call__(self, cfg: StepConfig, stage: str, rung="", prune_reason=None) -> str:
        if cfg.key() in self.done:
            r = self.done[cfg.key()]
        elif prune_reason:
            r = dict(asdict(cfg), stage=stage, rung=rung, grid=cfg.grid, out_grid=cfg.out_grid, view_px=cfg.view_px,
                     status=PRUNED, error=prune_reason)
            _append(self.csv_path, r, CSV_FIELDS)
        else:
            self.log(f"run  [{stage} {rung}] {cfg}")
            r = dict(self.run_fn(cfg), stage=stage, rung=rung)
            _append(self.csv_path, r, CSV_FIELDS)
            self.log(f"     -> {r['status']} {r.get('error', '')} s/step={r.get('s_step', '')} "
                     f"peak0={r.get('gib_dev0_peak', '')} GiB  ({r.get('seconds_total', '')} s)")
        self.done[cfg.key()] = r
        self.rows.append(r)
        return r["status"]


def ladder_sweep(run_fn: Callable[[StepConfig], Dict], methods: Iterable[str], scs: Iterable[str],
                 frames: Iterable[int], csv_path, sc_outs=(224, 112, 56), low_guide=112, log=print) -> List[Dict]:
    """Per method, sc variant and T (ascending): try the AnyUp 2D resolutions (EXACT_2D) and walk down `ladder`
    until the first configuration that fits; that one is the result for (method, sc, T). If no rung fits, the
    larger T of that (method, sc) are written as PRUNED. Rows in csv_path are reused (resume)."""
    rec = _Recorder(run_fn, csv_path, log)
    tp, r = EXACT_2D["teacher_px"], EXACT_2D["r"]
    for method in methods:
        for sc in scs:
            dead = None
            for T in sorted(frames):
                for i, (g, s, b, k) in enumerate(ladder(tp // 16 * r, sc_outs, low_guide)):
                    cfg = StepConfig(method, tp, sc, s, r, g, T, b, k)
                    st = rec(cfg, "ladder", i, dead)
                    if dead or st == OK:
                        break
                    if st == SKIP_NO_GPU1:
                        dead = "no GPU 1"
                        break
                else:
                    dead = f"T={T}: no rung fits"
    return rec.rows


UPGRADES = {   # one change at a time on top of the configuration the ladder found
    "r3": dict(r=3), "r4": dict(r=4), "guide448": dict(guide=448), "teacher448": dict(teacher_px=448),
}


def chosen_configs(rows: List[Dict]) -> List[Dict]:
    """The ladder's result per (method, sc, T): its first OK row."""
    out = {}
    for r in rows:
        if r.get("stage") == "ladder" and r["status"] == OK:
            k = (r["method"], r["sc"], int(r["T"]))
            if k not in out or int(r["rung"]) < int(out[k]["rung"]):
                out[k] = r
    return [out[k] for k in sorted(out)]


def upgrade_sweep(run_fn: Callable[[StepConfig], Dict], csv_path, methods=("normal", "ckpt"),
                  upgrades=tuple(UPGRADES), log=print) -> List[Dict]:
    """Settings beyond AnyUp 2D (r = 3, 4, guide 448, teacher 448), each on top of the ladder's result."""
    rec = _Recorder(run_fn, csv_path, log)
    for c in chosen_configs(read_rows(csv_path)):
        if c["method"] not in methods:
            continue
        base = StepConfig(c["method"], int(c["teacher_px"]), c["sc"], int(c["sc_out"]), int(c["r"]), int(c["guide"]),
                          int(c["T"]), int(c["batch"]), int(c["K"]))
        for name in upgrades:
            cfg = replace(base, **UPGRADES[name])
            if base.sc_out == base.out_grid:                        # cheap path stays cheap at the new grid
                cfg = replace(cfg, sc_out=cfg.out_grid)
            rec(cfg, "upgrade", name)
    return rec.rows


# ── summary ───────────────────────────────────────────────────────────────────────────────────────────
def summarize(rows: List[Dict]) -> Dict[str, List[Dict]]:
    """Tables for the notebook: the ladder's result per (method, sc, T) with what was downgraded; the time per
    K estimated from the measured teacher time; the upgrades."""
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else None
    chosen = []
    for c in chosen_configs(rows):
        passes = int(c["teacher_passes"])
        per_pass = f(c, "ms_teacher") / 1e3 / passes                 # s per teacher pass (crops are equal passes)
        K = int(c["K"])
        est = {f"s_step_K{k}_est": round(f(c, "s_step") - (K - k) * per_pass, 3) for k in (1, 2, 4)}
        chosen.append(dict(method=c["method"], sc=c["sc"], T=int(c["T"]),
                           downgrades=describe_rung(int(c["guide"]), int(c["sc_out"]), int(c["batch"]), K,
                                                    int(c["out_grid"])),
                           batch=int(c["batch"]), K=K, sc_out=int(c["sc_out"]), guide=int(c["guide"]),
                           s_step=f(c, "s_step"), clips_per_s=f(c, "clips_per_s"), peak_gib=f(c, "gib_dev0_peak"),
                           **est))
    ups = [dict(method=r["method"], sc=r["sc"], T=int(r["T"]), upgrade=r["rung"], status=r["status"],
                out_grid=int(r["out_grid"]), s_step=f(r, "s_step"), peak_gib=f(r, "gib_dev0_peak"))
           for r in rows if r.get("stage") == "upgrade"]
    return dict(chosen=chosen, upgrades=ups)
