"""Crop-as-target training loop (T15, P2_optimization; settings D-047, layout D-048).

`run(cfg, ...)` trains AnyUp3D with the crop-as-target step (`crop_step.crop_losses`) on one process; under
`torchrun` every process (one per GPU) calls it and DistributedDataParallel averages the gradients. Rank 0 alone
writes: monitor (T05: history CSV, dashboards, NaN checks), TensorBoard, validation result, checkpoints.
Script: training/train_crop.py. Notebook: training/Train_3D_crop.ipynb.

Per step and GPU: `batch` student items = `batch // windows_per_clip` clips (16-frame chunks at view
teacher_px * r), each giving `windows_per_clip` random T-frame windows. Teacher passes per clip: 1 (view) + K
(crops) (+ 1 for sc="feat"); they are shared by the windows of a clip.

Exact resume: every data item is seeded by (seed, epoch, index), the sampler skips the batches already done in
the epoch, and the checkpoint holds all ranks' RNG states. So N steps in one go = n steps + save + resume +
N - n steps (tested on CPU).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.distributed as dist

from anyup.data.training import crop_step as cs
from anyup.model import AnyUp


@dataclass
class CropTrainConfig:
    # ── run / paths ───────────────────────────────────────────────────────
    run_name: str = "t15_check"
    out_dir: str = "/kaggle/working/t15_check"     # <run>/checkpoints, <run>/logs (D-037 layout)
    data_root: str = ""                            # folder of the Inter4K .mp4 files (1080p 30 fps)
    split_seed: int = 0                            # seeded 80/10/10 Inter4K split; changing it changes train/val
    model_ckpt_2d: Optional[str] = "weights/anyup_paper.pth"   # AnyUp 2D init (Q8); None = random init
    resume: Optional[str] = None                   # checkpoint .pth to continue from
    teacher_model: str = "vjepa21-large"          # T22 (D-076): V-JEPA 2.1 ViT-L (1024 ch, ≈ 1.2 GB fp32 weights on each GPU);
                                                   #   "vjepa21-base" (768 ch) or "MCG-NJU/videomae-base" (T15). Feature dim sets
                                                   #   the student's value-path memory (∝ C) and the teacher time (5 passes per clip)
    teacher_weights: Optional[str] = None          # V-JEPA encoder-only file (Kaggle dataset, extract_vjepa_encoder.py); None = 5.2 GB download
    teacher_amp: Optional[str] = None              # V-JEPA's own precision, not the student's (D-077): None = "fp16" (T4: 5.5× faster
                                                   #   than bf16, closer to fp32); "bf16" / "fp32". Memory: same as bf16 / ≈ +0.6 GB (fp32)
    # ── geometry (D-047: AnyUp 2D resolutions) ────────────────────────────
    teacher_px: int = 224      # teacher input px (grid g = 14); ↑ 448 OOMs on a T4 (T14). Sets grid, view
    r: int = 2                 # zoom: view = teacher_px * r = 448 px, output grid 28; ↑ memory ∝ r²; depends: data view size
    guide: int = 224           # guide px; ↑ memory ∝ T·guide² (448 OOMs on a T4, T14); depends: aug_guide size (loader)
    sc_out: int = 224          # self-consistency output side (AnyUp 2D: 224); ↑ memory ∝ sc_out²; = out grid → cheap path
    T: int = 4                 # student frames per window (2 tubelets); ↑ memory ∝ T (T=8 does not fit at sc 224, T14)
    K: int = 4                 # target crops per clip; ↑ one teacher pass each (time), memory small
    batch: int = 2             # student items per GPU per step; ↑ memory ∝ batch (4 OOMs at T=4 with ckpt, T14)
    windows_per_clip: int = 1  # T15 Q6: 1 = `batch` clips; 2 = batch/2 clips, two windows each (teacher shared)
    ckpt: bool = True          # gradient checkpointing (D-047); False ≈ 2.3× faster but batch 2 / T=4 then OOMs
    # ── losses ────────────────────────────────────────────────────────────
    sc: str = "guide"          # self-consistency: "guide" (AnyUp 2D's method, Q4) or "feat" (thesis)
    aug_strength: float = 1.0  # AnyUp 2D augmentation_strength (sc="guide"); CPU only
    lambda_rec: float = 1.0
    lambda_inp: float = 0.1
    lambda_sc: float = 0.1
    lambda_temporal: float = 0.2
    lambda_tgm_mag: float = 0.0         # A' temporal-magnitude term (T22, from T08_training); 0 = off, not computed; > 0 adds ≈ 30 MB (est.)
    temporal_warmup_steps: int = 1000   # O3: λ_temporal ramps 0 → full over these steps, from step 0
    # ── optimisation ──────────────────────────────────────────────────────
    lr: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    max_steps: int = 50_000    # cosine schedule length (T_max) of the real run (O2)
    stop_at_step: int = 3000   # the check run stops here (Q10, O2); = max_steps for a full run
    amp: str = "bf16"          # autocast dtype: "bf16" or "fp32" (off)
    # ── data ──────────────────────────────────────────────────────────────
    data_fps: int = 30         # frames per second fed to training (≤ 30, the converted copy)
    flip: bool = True          # horizontal flip p 0.5 per chunk (train)
    num_workers: int = 2       # loader processes per GPU; ↑ if the log's 'data wait s' is not ≈ 0 (CPU: 4 on Kaggle)
    val_first_chunk_only: bool = True   # O4: one chunk per val video (100 clips) instead of all (900)
    # ── logging / saving ──────────────────────────────────────────────────
    save_every: int = 250
    val_every: int = 500
    log_every: int = 50
    monitor: bool = True
    seed: int = 42

    @property
    def grid(self) -> int:
        return self.teacher_px // 16

    @property
    def view_px(self) -> int:
        return self.teacher_px * self.r

    @property
    def clips_per_step(self) -> int:
        return self.batch // self.windows_per_clip

    def lambdas(self, step: int) -> Dict[str, float]:
        w = self.temporal_warmup_steps
        ramp = 1.0 if w <= 0 else min(1.0, step / w)
        return dict(rec=self.lambda_rec, inp=self.lambda_inp, sc=self.lambda_sc, temporal=self.lambda_temporal * ramp,
                    tgm_mag=self.lambda_tgm_mag * ramp)          # A' ramps with the temporal term (T08 Q5b)

    def check(self):
        if self.batch % self.windows_per_clip:
            raise ValueError(f"CropTrainConfig: batch {self.batch} must be a multiple of windows_per_clip "
                             f"{self.windows_per_clip}")
        if self.sc not in cs.SC_VARIANTS:
            raise ValueError(f"CropTrainConfig: sc must be one of {cs.SC_VARIANTS}, got {self.sc!r}")
        if self.teacher_px % 16 or self.T % 2:
            raise ValueError(f"CropTrainConfig: teacher_px {self.teacher_px} (multiple of 16), T {self.T} (even)")
        return self

    @classmethod
    def from_json(cls, path) -> "CropTrainConfig":
        d = json.loads(Path(path).read_text())
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"CropTrainConfig: unknown keys in {path}: {sorted(unknown)}")
        return cls(**d).check()


@dataclass
class _Stage:              # what TrainMonitor expects in its schedule (one stage: no T-curriculum)
    t: int
    start_step: int
    batch_size: int


class _SkipSampler(torch.utils.data.Sampler):
    """Yields the base sampler's indices after the first `skip` (resume inside an epoch)."""

    def __init__(self, base, skip=0):
        self.base, self.skip = base, skip

    def __iter__(self):
        for i, idx in enumerate(self.base):
            if i >= self.skip:
                yield idx

    def __len__(self):
        return max(0, len(self.base) - self.skip)


# ── helpers ───────────────────────────────────────────────────────────────────────────────────────────
def _is_main(rank):
    return rank == 0


def _barrier(world):
    if world > 1:
        dist.barrier()


def _all_sum(x: float, device, world) -> float:
    if world == 1:
        return x
    t = torch.tensor([x], dtype=torch.float64, device=device)
    dist.all_reduce(t)
    return float(t.item())


def _gather(obj, world) -> List:
    if world == 1:
        return [obj]
    out = [None] * world
    dist.all_gather_object(out, obj)
    return out


def load_init(anyup: AnyUp, path: Optional[str], log=print) -> str:
    """AnyUp 2D weights into AnyUp3D (temporal centre-init, as Train_3D_full cell 7). Returns what was done."""
    if not path:
        return "random init"
    if not Path(path).exists():
        raise FileNotFoundError(f"model_ckpt_2d {path} not found (set None for a random init)")
    from scripts.load_2d_weights import build_3d_state_dict
    sd = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("anyup", "model", "state_dict", "weights", "params"):
        if isinstance(sd, dict) and key in sd:
            sd = sd[key]
            break
    adapted, _ = build_3d_state_dict(sd, anyup)
    anyup.load_state_dict(adapted, strict=True)
    msg = f"AnyUp 2D init from {path} ({len(adapted)} tensors, temporal centre-init)"
    log(msg)
    return msg


def _split_names(cfg, files):
    if files is not None:
        return files
    from anyup.data.training.clip_dataset import inter4k_split
    return inter4k_split(cfg.data_root, seed=cfg.split_seed)


def _loader(cfg, names, train, epoch, rank, world, skip=0, guide_aug=None):
    """Train: this rank's share, item-seeded per epoch, first `skip` batches dropped. Val: first chunk per
    video (O4), fixed windows / crops / augmentation-free, this rank's share."""
    from torch.utils.data import DataLoader, RandomSampler
    from torch.utils.data.distributed import DistributedSampler
    from anyup.data.training.clip_dataset import InterChunkDataset, _seed_worker, collate_chunks, worker_context
    root = Path(cfg.data_root)
    ds = InterChunkDataset([root / n for n in names], chunk=16, data_fps=cfg.data_fps, source_size=cfg.view_px,
                           train=train, flip=cfg.flip and train, student_T=cfg.T,
                           windows=cfg.windows_per_clip if train else 1,
                           guide_aug=guide_aug if train else None, guide_px=cfg.guide,
                           max_chunks_per_video=(1 if cfg.val_first_chunk_only and not train else None),
                           item_seed=(cfg.seed * 1000 + epoch) if train else None)
    bs = cfg.clips_per_step if train else 1
    if world > 1:
        base = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=train, seed=cfg.seed, drop_last=train)
        base.set_epoch(epoch)
    elif train:
        base = RandomSampler(ds, generator=torch.Generator().manual_seed(cfg.seed * 1000 + epoch))
    else:
        base = range(len(ds))
    sampler = _SkipSampler(list(base), skip * bs)
    return DataLoader(ds, batch_size=bs, sampler=sampler, drop_last=train, num_workers=cfg.num_workers,
                      multiprocessing_context=worker_context(cfg.num_workers),
                      pin_memory=torch.cuda.is_available(), collate_fn=collate_chunks, worker_init_fn=_seed_worker,
                      persistent_workers=False)


def _batch_inputs(batch, cfg, device):
    """Loader batch -> view (Bc, 16, 3, S, S), f0 / clip_idx per student item, augmented guide (B, 3, T, G, G)."""
    view = batch["video"].to(device, non_blocking=True)
    Bc, W = batch["win_f0"].shape
    f0 = batch["win_f0"].reshape(-1).tolist()                                   # (B,) item order: clip-major
    clip_idx = [c for c in range(Bc) for _ in range(W)]
    aug = None
    if "aug_guide" in batch:
        aug = batch["aug_guide"].reshape(Bc * W, *batch["aug_guide"].shape[2:])   # (B, T, 3, G, G)
        aug = aug.permute(0, 2, 1, 3, 4).to(device, non_blocking=True)           # (B, 3, T, G, G)
    return view, f0, clip_idx, aug


def _aug_fn(aug):
    def fn(guide):
        if aug is None or aug.shape != guide.shape:
            raise ValueError(f"augmented guide {None if aug is None else tuple(aug.shape)} does not match the "
                             f"guide {tuple(guide.shape)} (loader guide_px / T vs cfg)")
        return aug.to(guide.dtype)
    return fn


def _rng_state(gen):
    st = {"torch": torch.get_rng_state(), "offsets": gen.get_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state()
    return st


def _set_rng_state(st, gen):
    torch.set_rng_state(st["torch"])
    gen.set_state(st["offsets"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state(st["cuda"])


STEP_COLS = ("step", "total", "rec", "inp", "sc", "temporal", "tgm_mag", "lambda_temporal", "lambda_tgm_mag", "grad_norm", "lr",
             "s_step", "data_wait")


def _log_step(path, row):
    """Every step of rank 0 -> steps.csv (the monitor keeps 1 step in log_every: too noisy to judge the loss).
    Appended and closed each step, so a killed session keeps it; a resumed run may repeat steps (last one wins)."""
    new = not path.exists()
    with open(path, "a") as f:
        if new:
            f.write(",".join(STEP_COLS) + "\n")
        f.write(",".join(f"{row[c]:.6g}" for c in STEP_COLS) + "\n")


def _weights_checksum(module) -> float:
    """Sum of all weights in float64 (1.5 M values: ~ms); identical on every rank while DDP is in sync."""
    with torch.no_grad():
        return float(sum(p.detach().double().sum() for p in module.parameters()))


# ── validation ────────────────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def validate(cfg, teacher, student, names, rank, world, device, amp_dtype, log=print) -> Dict[str, float]:
    """Same losses as training on fixed val crops (Q11): center view, first window, no flip / augmentation,
    seeded crop offsets (the same every validation), full lambdas; sc="guide" compares with the plain guide
    (identity change), so only the "rec", "inp", "temporal" terms carry information. Mean over all val clips
    of all ranks."""
    student.eval()
    gen = torch.Generator().manual_seed(cfg.seed + 12345)
    sums, n = {}, 0
    val_loader = _loader(cfg, names, False, 0, rank, world)
    if world > 1 and len(val_loader.dataset) % world and rank == 0:   # videos skipped at load can make it odd
        log(f"[val] WARNING: {len(val_loader.dataset)} val clips over {world} GPUs: "
            f"{world - len(val_loader.dataset) % world} clip(s) repeated, val mean slightly biased")
    for i, batch in enumerate(val_loader):
        if batch["video"] is None:
            continue
        view, f0, clip_idx, _ = _batch_inputs(batch, cfg, device)
        offs = cs.sample_offsets(cfg.K, view.shape[0], cfg.grid, cfg.r, gen)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            out = cs.crop_losses(teacher, student, view, offs, T=cfg.T, r=cfg.r, guide_px=cfg.guide, sc=cfg.sc,
                                 sc_out=cfg.sc_out, lambdas=cfg.lambdas(10 ** 9), f0=f0, clip_idx=clip_idx,
                                 guide_aug_fn=lambda g: g, dev=device)
        for k, v in out.items():
            sums[k] = sums.get(k, 0.0) + float(v) * view.shape[0]
        n += view.shape[0]
    n_all = _all_sum(float(n), device, world)
    res = {k: _all_sum(sums.get(k, 0.0), device, world) / max(n_all, 1) for k in ("total", "rec", "inp", "sc", "temporal", "tgm_mag")}
    res["clips"] = n_all
    student.train()
    return res


# ── checkpoints ───────────────────────────────────────────────────────────────────────────────────────
def save_checkpoint(path, model, opt, sched, scaler, step, epoch, batches_in_epoch, cfg, rng_states):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    torch.save({"anyup": cs.plain_state_dict(model), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(), "global_step": step, "data_epoch": epoch,
                "batches_in_epoch": batches_in_epoch, "cfg": asdict(cfg), "rng": rng_states,
                "model_kwargs": cs.MODEL_KWARGS, "scheme": "crop_as_target_T15"}, tmp)
    tmp.replace(path)                                    # never a half-written checkpoint under the real name
    return path


def save_init_checkpoint(path, model_ckpt_2d="weights/anyup_paper.pth"):
    """The model at step 0 (AnyUp 2D weights in AnyUp3D, before any training) as a checkpoint Exp 3 can load (T24).
    No randomness: every tensor comes from the 2D file or is zero."""
    anyup = AnyUp(**cs.MODEL_KWARGS)
    load_init(anyup, model_ckpt_2d)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"anyup": anyup.state_dict(), "global_step": 0, "model_kwargs": cs.MODEL_KWARGS,
                "scheme": "init_from_2d"}, path)
    return path


# ── the loop ──────────────────────────────────────────────────────────────────────────────────────────
def run(cfg: CropTrainConfig, rank: int = 0, world: int = 1, device=None, teacher=None, files=None,
        log=print) -> Dict:
    """Train until cfg.stop_at_step. teacher / files: injected by the CPU tests (tiny teacher, synthetic split).
    Returns {"step", "last_losses", "val", "checkpoint"}."""
    cfg.check()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    main = _is_main(rank)
    say = log if main else (lambda *a, **k: None)
    out_dir = Path(cfg.out_dir)
    ckpt_dir, log_dir = out_dir / "checkpoints", out_dir / "logs"
    amp_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[cfg.amp]

    torch.manual_seed(cfg.seed)                                         # same init on every rank
    anyup = AnyUp(**cs.MODEL_KWARGS)
    init_msg = load_init(anyup, cfg.model_ckpt_2d, say)
    if cfg.ckpt:
        cs.apply_checkpointing(anyup)
    student = cs.StudentStep(anyup).to(device).train()
    frozen = cs.freeze_unused(student)                                  # out_proj: never used (see freeze_unused)
    if teacher is None:
        # rank 0 first: it fetches the V-JEPA code (and the weights, if not given) alone; the others then read them
        if not main:
            _barrier(world)
        teacher = cs.teacher_from_name(cfg.teacher_model, device, cfg.teacher_weights, cfg.teacher_amp)
        if main:
            _barrier(world)
        say(f"[train] teacher {cfg.teacher_model}: {teacher.dim} channels, precision {getattr(teacher, 'amp', 'caller autocast')}"
            + (f", weights {cfg.teacher_weights}" if cfg.teacher_weights else ""))
    teacher.to(device).set_grid(cfg.grid)

    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_steps, eta_min=cfg.lr * 0.01)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    gen = torch.Generator().manual_seed(cfg.seed * 7919 + rank)         # crop offsets, per rank

    step, epoch, done_in_epoch = 0, 0, 0
    if cfg.resume:
        ck = torch.load(cfg.resume, map_location="cpu", weights_only=True)
        plain_keys = list(cs.plain_state_dict(student))                 # same order as student.state_dict()
        if set(plain_keys) != set(ck["anyup"]):
            raise KeyError(f"resume {cfg.resume}: weights do not match AnyUp(**MODEL_KWARGS) "
                           f"(missing {sorted(set(plain_keys) - set(ck['anyup']))[:3]}, "
                           f"extra {sorted(set(ck['anyup']) - set(plain_keys))[:3]})")
        student.load_state_dict({k: ck["anyup"][pk] for k, pk in zip(student.state_dict(), plain_keys)}, strict=True)
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        step, epoch, done_in_epoch = ck["global_step"], ck["data_epoch"], ck["batches_in_epoch"]
        if len(ck["rng"]) == world:                                     # per rank: RNG + position in the epoch
            _set_rng_state(ck["rng"][rank], gen)
            epoch, done_in_epoch = ck["rng"][rank]["epoch"], ck["rng"][rank]["done_in_epoch"]
        else:
            say(f"[train] resume: checkpoint has the state of {len(ck['rng'])} ranks, this run {world}: RNG not "
                f"restored, every rank continues after rank 0's batch {done_in_epoch} (weights and optimizer are)")
        say(f"[train] resumed {cfg.resume} at step {step} (epoch {epoch}, {done_in_epoch} batches done in it)")

    model = student
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(student, device_ids=[device.index] if device.type == "cuda" else None)

    split = _split_names(cfg, files)
    if world > 1 and len(split["val"]) % world:                         # T15 review, finding 5
        raise ValueError(f"[train] {len(split['val'])} val videos do not split evenly over {world} GPUs: "
                         f"DistributedSampler would repeat clips and bias the val mean. Change the split or GPU count.")
    guide_aug = cs.build_guide_augment(cfg.aug_strength) if cfg.sc == "guide" else None
    writer = mon = None
    if main:
        log_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "cfg.json").write_text(json.dumps(asdict(cfg), indent=1))
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(log_dir))
        except Exception as e:                                          # noqa: BLE001 — TensorBoard is optional
            say(f"[train] TensorBoard off ({type(e).__name__})")
        from anyup.data.training.monitor import TrainMonitor
        mon = TrainMonitor(writer, out_dir=log_dir, log_every=cfg.log_every, total_steps=cfg.stop_at_step,
                           schedule=[_Stage(cfg.T, 0, cfg.batch)], val_every=cfg.val_every,
                           grad_clip=cfg.grad_clip, enabled=cfg.monitor)
        mon.resume(step)
        say(f"[train] frozen (never used by AnyUp, no gradient): {frozen}")
        say(f"[train] {init_msg}; world {world}; {cfg.clips_per_step} clips x {cfg.windows_per_clip} windows "
            f"= {cfg.batch} items per GPU; view {cfg.view_px}, guide {cfg.guide}, T {cfg.T}, K {cfg.K}, "
            f"sc {cfg.sc} at {cfg.sc_out}, ckpt {cfg.ckpt}; train {len(split['train'])} / val {len(split['val'])} videos")

    loader = _loader(cfg, split["train"], True, epoch, rank, world, done_in_epoch, guide_aug)
    it = iter(loader)
    last, val_res, ckpt_path, bad_chunks = {}, None, None, 0
    peak_alloc, win = 0.0, {"step": [], "data": []}      # this rank: peak allocated GiB; seconds since the last log point
    t_data = time.perf_counter()
    while step < cfg.stop_at_step:
        try:
            batch = next(it)
        except StopIteration:
            epoch, done_in_epoch = epoch + 1, 0
            loader = _loader(cfg, split["train"], True, epoch, rank, world, 0, guide_aug)
            it = iter(loader)
            continue
        done_in_epoch += 1
        bad_chunks += batch["n_bad"]
        if batch["n_bad"]:                                             # T10_training: printed by the rank that had them
            log(f"[train] rank {rank} step {step}: {batch['n_bad']} bad chunk(s)"
                + (" (whole batch, skipped)" if batch["video"] is None else "") + f": {batch['bad']}")
        if batch["video"] is None:                                     # every chunk of the batch failed to decode.
            continue   # Safe under DDP: this rank takes its next batch for the same step (T10 test), ranks stay paired
        t_step = time.perf_counter()
        win["data"].append(t_step - t_data)                             # time this rank waited for the loader
        if mon:
            mon.step_start(step, cfg.T, cfg.batch)
        view, f0, clip_idx, aug = _batch_inputs(batch, cfg, device)
        offs = cs.sample_offsets(cfg.K, view.shape[0], cfg.grid, cfg.r, gen)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            losses = cs.crop_losses(teacher, model, view, offs, T=cfg.T, r=cfg.r, guide_px=cfg.guide, sc=cfg.sc,
                                    sc_out=cfg.sc_out, lambdas=cfg.lambdas(step), f0=f0, clip_idx=clip_idx,
                                    guide_aug_fn=_aug_fn(aug), dev=device)
        opt.zero_grad(set_to_none=True)
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        sched.step()
        last = {k: float(v.detach()) for k, v in losses.items()}        # waits for the GPU, so the step time is real
        win["step"].append(time.perf_counter() - t_step)
        if device.type == "cuda":                                       # before mon.step_end, which resets the counter
            peak_alloc = max(peak_alloc, torch.cuda.max_memory_allocated(device) / 2 ** 30)   # allocated, as T14

        if mon:
            # the monitor's history / dashboard call the self-consistency term "aug" (Train_3D_full's name)
            mon.step_end(step, {("aug" if k == "sc" else k): v for k, v in last.items()}, grad_norm=gn, lr=opt.param_groups[0]["lr"],
                         grad_scale=scaler.get_scale() if step % cfg.log_every == 0 else None)
        if main:
            _log_step(log_dir / "steps.csv", dict(step=step, **last, lambda_temporal=cfg.lambdas(step)["temporal"],
                      lambda_tgm_mag=cfg.lambdas(step)["tgm_mag"],
                      grad_norm=float(gn), lr=opt.param_groups[0]["lr"], s_step=win["step"][-1], data_wait=win["data"][-1]))
        if step % cfg.log_every == 0:
            stats = _gather((peak_alloc, sum(win["step"]) / len(win["step"]), sum(win["data"]) / len(win["data"]),
                             bad_chunks), world)
            win = {"step": [], "data": []}
            peaks, s_step, s_data, bads = ([round(x[i], 2) for x in stats] for i in range(4))   # one value per rank
            if main and writer is not None:
                for k, v in last.items():
                    writer.add_scalar(f"loss/{k}", v, step)
                writer.add_scalar("loss/temporal_lambda", cfg.lambdas(step)["temporal"], step)
                writer.add_scalar("loss/tgm_mag_lambda", cfg.lambdas(step)["tgm_mag"], step)
                writer.add_scalar("data/epoch", epoch, step)
                writer.add_scalar("data/bad_chunks_rank0", bad_chunks, step)           # kept for older runs' dashboards
                writer.add_scalar("data/bad_chunks_all_ranks", sum(bads), step)     # T10_training
                for r_ in range(world):
                    writer.add_scalar(f"memory/peak_alloc_gib_rank{r_}", peaks[r_], step)
                    writer.add_scalar(f"perf/s_step_rank{r_}", s_step[r_], step)
                    writer.add_scalar(f"perf/s_data_wait_rank{r_}", s_data[r_], step)
            say(f"[train] step {step} | " + " ".join(f"{k} {v:.4f}" for k, v in last.items())
                + f" | lr {opt.param_groups[0]['lr']:.2e} | per rank: s/step {s_step} data wait s {s_data} peak GiB {peaks} bad chunks {bads}")
        step += 1

        if step % cfg.save_every == 0 or step == cfg.stop_at_step:
            if mon:
                mon.check_before_save(step, losses)
            sums = _gather(_weights_checksum(student), world)              # debug: DDP keeps the ranks equal
            if main and len(set(sums)) > 1:
                raise RuntimeError(f"[train] step {step}: ranks' weights differ (checksums {sums}); DDP out of sync")
            rng = _gather(dict(_rng_state(gen), epoch=epoch, done_in_epoch=done_in_epoch), world)
            if main:
                ckpt_path = save_checkpoint(ckpt_dir / f"anyup3d_step{step}.pth", student, opt, sched, scaler, step,
                                            epoch, done_in_epoch, cfg, rng)
                say(f"[train] checkpoint -> {ckpt_path}")
            _barrier(world)
        if step % cfg.val_every == 0 or step == cfg.stop_at_step:
            if mon:
                mon.val_start()
            val_res = validate(cfg, teacher, student, split["val"], rank, world, device, amp_dtype, say)
            if main:
                if writer is not None:
                    for k, v in val_res.items():
                        writer.add_scalar(f"val/{k}", v, step)
                if mon:
                    mon.val_end(step, int(val_res["clips"]), val_res["rec"])
                say(f"[train] validation at step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in val_res.items()))
        t_data = time.perf_counter()                                    # checkpoint / validation time is not data wait

    if mon:
        mon.finish(step)
    if writer is not None:
        writer.flush()
        writer.close()
    return {"step": step, "last_losses": last, "val": val_res, "checkpoint": str(ckpt_path) if ckpt_path else None}
