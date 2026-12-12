"""Training-step memory and time profiler (T14, P2_optimization).

Runs the real AnyUp3D training step of `Train_3D_full.ipynb` cell 25 (teacher x3, encode_image once,
decode main + self-consistency, all four losses at full lambda, bf16 autocast, GradScaler, AdamW) on
random dummy video, and measures per phase: wall time, peak GPU memory (both GPUs), offloaded bytes and
process RAM. A sweep searches the largest target grid / guide / batch per memory method, catching CUDA OOM.

Geometry (T14 Q&A, Monzir 2026-12-12):
    target grid N        teacher (VideoMAE) on the sharp crop at N * patch px          -> (B, C, t_tok, N, N)
    input grid  N/2      teacher on the half-size crop (upscaled back), bilinear to N/2  -> (B, C, t_tok, N/2, N/2)
    guide       G = k*N  the sharp crop resized to G x G px, T frames                   -> (B, 3, T, G, G)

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

import csv
import gc
import math
import statistics
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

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
LAMBDAS = dict(rec=1.0, inp=0.1, aug=0.1, temporal=0.2)
AUG_NOISE = 0.05            # cell 25: aug_low = crop_low + 0.05 * randn
LR, WEIGHT_DECAY, GRAD_CLIP = 1e-4, 0.05, 1.0   # values do not change memory or time

METHODS = {   # name -> (checkpointing, offload target, teacher on GPU 1)
    "normal":            (False, None,   False),
    "ckpt":              (True,  None,   False),
    "cpu_offload":       (False, "cpu",  False),
    "gpu1_offload":      (False, "gpu1", True),
    "teacher_gpu1":      (False, None,   True),
    "ckpt_teacher_gpu1": (True,  None,   True),
}
OK, OOM, RAM_BUDGET, SKIP_NO_GPU1, PRUNED, ERROR = "OK", "OOM", "RAM_BUDGET", "SKIP_NO_GPU1", "PRUNED", "ERROR"
PHASES = ("teacher_main", "encode", "decode_main", "teacher_aug", "decode_aug", "loss", "backward", "optim")
FWD_PHASES = ("encode", "decode_main", "teacher_aug", "decode_aug", "loss")


@dataclass(frozen=True)
class StepConfig:
    method: str
    target: int     # N: output / target grid side (tokens)
    guide: int      # G: guide image side (px)
    T: int          # student frames per clip (T // tubelet tubelets)
    batch: int      # clips per step

    @property
    def input_grid(self) -> int:
        return self.target // 2      # Q&A A: input is always half the target

    def key(self):
        return (self.method, self.target, self.guide, self.T, self.batch)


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
            return t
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
    """The student part of cell 25 as one forward (so DDP can wrap it): encode once, decode main, teacher on
    the noisy low crop, decode again on the shared encoding (T04_training)."""

    def __init__(self, anyup):
        super().__init__()
        self.anyup = anyup

    def forward(self, guide, gui_low, out_size, aug_fn=None, tick=None):
        tick = tick or (lambda name: None)
        encoded = self.anyup.encode_image(guide, gui_low.shape, out_size)   # q (B, qk, t, N, N), k_img (B, qk, t, N/2, N/2)
        tick("encode")
        pred = self.anyup.decode(encoded, gui_low)                         # (B, C, t_tok, N, N)
        tick("decode_main")
        pred_aug = None
        if aug_fn is not None:
            aug_low = aug_fn()                                             # (B, C, t_tok, N/2, N/2), no grad
            tick("teacher_aug")
            pred_aug = self.anyup.decode(encoded, aug_low)
            tick("decode_aug")
        return pred, pred_aug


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
    def _step(self, cfg, student, opt, scaler, video, crop_low, offloader, meter):
        teacher, dev0 = self.teacher, self.dev0
        t_tok = cfg.T // teacher.tubelet
        n, n_in = cfg.target, cfg.input_grid
        B = cfg.batch

        def low(feats):        # (B, C, 8, N, N) on teacher device -> window -> (B, C, t_tok, N/2, N/2) on dev0
            f = feats[:, :, :t_tok]
            b, c, t, h, w = f.shape
            f = F.interpolate(f.reshape(b * t, c, h, w), size=(n_in, n_in), mode="bilinear", align_corners=False)
            return f.reshape(b, c, t, n_in, n_in).to(dev0)                 # flat (b*t) keeps the cell-25 reshape

        meter.start()
        with torch.autocast(device_type=dev0.type, dtype=self.amp_dtype):
            gt = teacher(video)[:, :, :t_tok].to(dev0)                     # (B, C, t_tok, N, N)
            gui_low = low(teacher(crop_low))                               # (B, C, t_tok, N/2, N/2)
            frames = video[:, :cfg.T]                                      # (B, T, 3, S, S): the student window
            S = frames.shape[-1]
            guide = frames if cfg.guide == S else F.interpolate(
                frames.reshape(B * cfg.T, 3, S, S), size=(cfg.guide, cfg.guide), mode="bilinear",
                align_corners=False, antialias=True).view(B, cfg.T, 3, cfg.guide, cfg.guide)
            guide = guide.permute(0, 2, 1, 3, 4).to(dev0)                  # (B, 3, T, G, G)
            meter.tick("teacher_main")

            aug_fn = None
            if LAMBDAS["aug"] > 0:
                aug_fn = lambda: low(teacher(crop_low + AUG_NOISE * torch.randn_like(crop_low)))
            ctx = offloader.hooks() if offloader is not None else torch.autograd.graph.saved_tensors_hooks(
                lambda t: t, lambda t: t)
            with ctx:
                pred, pred_aug = student(guide, gui_low, (n, n), aug_fn=aug_fn, tick=meter.tick)
                loss = cosine_mse_3d(pred, gt) * LAMBDAS["rec"]
                loss = loss + input_consistency_loss(pred, gui_low) * LAMBDAS["inp"]
                if pred_aug is not None:
                    loss = loss + cosine_mse_3d(pred_aug, pred.detach()) * LAMBDAS["aug"]
                if t_tok > 1:
                    loss = loss + temporal_dynamics_loss(pred, gt) * LAMBDAS["temporal"]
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
        row = dict(asdict(cfg), input_grid=cfg.input_grid, guide_k=round(cfg.guide / cfg.target, 3),
                   t_tok=cfg.T // self.teacher.tubelet, teacher_px=cfg.target * self.teacher.patch,
                   teacher_attn=self.teacher.attn_impl, warmup=warmup, timed=timed, status=OK, error="")
        if (teacher_gpu1 or off_target == "gpu1") and self.dev1 is None:
            row.update(status=SKIP_NO_GPU1)
            return row
        t_dev = self.dev1 if teacher_gpu1 else self.dev0
        self.teacher.to(t_dev).set_grid(cfg.target)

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

        g = torch.Generator(device=t_dev).manual_seed(self.seed)
        S = cfg.target * self.teacher.patch                                # sharp crop = teacher input (16 N px)
        steps, t0 = [], time.perf_counter()
        try:
            video = torch.rand((cfg.batch, self.teacher.frames, 3, S, S), generator=g, device=t_dev)  # (B, 16, 3, S, S)
            crop_low = F.interpolate(video.reshape(-1, 3, S, S), size=(S // 2, S // 2), mode="bilinear",
                                     align_corners=False).view(cfg.batch, self.teacher.frames, 3, S // 2, S // 2)
            for i in range(warmup + timed):
                if offloader is not None:
                    offloader.bytes = 0
                loss = self._step(cfg, student, opt, scaler, video, crop_low, offloader, meter)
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
        out[f"gib_dev{i}_teacher"] = round(pk(("teacher_main", "teacher_aug")), 3)
        out[f"gib_dev{i}_fwd"] = round(pk(FWD_PHASES), 3)
        out[f"gib_dev{i}_bwd"] = round(pk(("backward",)), 3)
    return out


# ── sweep ─────────────────────────────────────────────────────────────────────────────────────────────
def _key_of(row):
    return (row["method"], int(row["target"]), int(row["guide"]), int(row["T"]), int(row["batch"]))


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


CSV_FIELDS = (["method", "target", "input_grid", "guide", "guide_k", "T", "t_tok", "batch", "teacher_px", "status",
               "error", "s_step", "s_step_min", "s_step_max", "clips_per_s", "frames_per_s"]
              + [f"ms_{p}" for p in PHASES]
              + [f"gib_dev{i}_{k}" for i in (0, 1) for k in ("peak", "teacher", "fwd", "bwd")]
              + ["offload_gib", "rss_peak_gib", "loss", "teacher_attn", "warmup", "timed", "seconds_total"])


def sweep(run_fn: Callable[[StepConfig], Dict], methods: Iterable[str], targets: Iterable[int],
          frames: Iterable[int], guide_ks: Iterable[int], batches: Iterable[int], batch_guide_k: int,
          csv_path, log=print) -> List[Dict]:
    """Per method, target N (ascending) and T (ascending):
         guide sweep  batch 1, G = k*N for k ascending, stop at the first failure;
         batch sweep  G = batch_guide_k*N, batch ascending (> 1), stop at the first failure.
       A (N, T) whose smallest guide fails at batch 1 ends that N's larger T; an N where no T fits ends the
       larger N. Skipped cells are written as PRUNED. Rows already in csv_path are reused (resume)."""
    done = {_key_of(r): r for r in read_rows(csv_path)}
    rows = []
    guide_ks, batches = sorted(guide_ks), sorted(b for b in batches if b > 1)

    def run(cfg, prune_reason=None):
        if cfg.key() in done:
            r = done[cfg.key()]
        elif prune_reason:
            r = dict(asdict(cfg), input_grid=cfg.input_grid, guide_k=cfg.guide / cfg.target, status=PRUNED,
                     error=prune_reason)
            _append(csv_path, r, CSV_FIELDS)
        else:
            log(f"run  {cfg}")
            r = run_fn(cfg)
            _append(csv_path, r, CSV_FIELDS)
            log(f"     -> {r['status']} {r.get('error', '')} s/step={r.get('s_step', '')} "
                f"peak0={r.get('gib_dev0_peak', '')} GiB")
        rows.append(r)
        return r["status"]

    for method in methods:
        n_dead = None
        for n in sorted(targets):
            any_fit, t_dead = False, None
            for T in sorted(frames):
                base = n_dead or t_dead
                fit_k, stop = [], base
                for k in guide_ks:                                         # guide sweep, batch 1
                    st = run(StepConfig(method, n, k * n, T, 1), stop)
                    if st == OK:
                        fit_k.append(k)
                    elif not stop:
                        stop = "no GPU 1" if st == SKIP_NO_GPU1 else f"guide {k * n} failed at batch 1"
                stop_b = base or (None if batch_guide_k in fit_k else f"guide {batch_guide_k * n} failed at batch 1")
                for b in batches:                                          # batch sweep at G = batch_guide_k * N
                    st = run(StepConfig(method, n, batch_guide_k * n, T, b), stop_b)
                    if st != OK and not stop_b:
                        stop_b = f"batch {b} failed"
                if fit_k:
                    any_fit = True
                elif not base and not t_dead:
                    t_dead = f"T={T} failed at the smallest guide"
            if not any_fit and not n_dead:
                n_dead = f"N={n} fit at no T"
    return rows


# ── summary ───────────────────────────────────────────────────────────────────────────────────────────
def summarize(rows: List[Dict]) -> Dict[str, List[Dict]]:
    """Tables for the notebook: max target per (method, T); max guide and max batch per (method, N, T);
    best clips/s per (method, N)."""
    ok = [r for r in rows if r.get("status") == OK]
    num = lambda r, k: float(r[k])
    groups: Dict = {}
    for r in ok:
        groups.setdefault((r["method"], int(r["T"])), []).append(r)
    max_target = [dict(method=m, T=T, max_target=max(int(r["target"]) for r in rs),
                       guide_at_max=max(int(r["guide"]) for r in rs if int(r["target"]) == max(int(x["target"]) for x in rs)))
                  for (m, T), rs in sorted(groups.items())]
    cells: Dict = {}
    for r in ok:
        cells.setdefault((r["method"], int(r["target"]), int(r["T"])), []).append(r)
    per_cell = []
    for (m, n, T), rs in sorted(cells.items()):
        b1 = [r for r in rs if int(r["batch"]) == 1]
        best = max(rs, key=lambda r: num(r, "clips_per_s"))
        per_cell.append(dict(method=m, target=n, T=T,
                             max_guide=max((int(r["guide"]) for r in b1), default=None),
                             max_batch=max(int(r["batch"]) for r in rs),
                             best_clips_per_s=num(best, "clips_per_s"), best_batch=int(best["batch"]),
                             best_guide=int(best["guide"]), s_step_at_best=num(best, "s_step"),
                             peak_gib_at_best=num(best, "gib_dev0_peak")))
    return dict(max_target=max_target, per_cell=per_cell)
