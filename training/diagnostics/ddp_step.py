"""T14: DDP throughput check of the AnyUp3D training step. Each process (one per GPU) runs its own clips with its
own teacher; AnyUp3D's gradients are averaged across processes (DistributedDataParallel).

    torchrun --nproc_per_node=2 training/diagnostics/ddp_step.py --method ckpt --teacher-px 224 --sc feat --sc-out 224 \
        --r 2 --guide 224 --T 8 --batch 1 --K 4 --out /kaggle/working/<run>/ddp_results.csv

Only "normal" and "ckpt": the GPU-1 methods need the second GPU for themselves. Run a configuration here only
after the single-GPU sweep found it OK at the same batch: if one process runs out of memory, the other waits
at the gradient all-reduce until the process-group timeout (--timeout-min) ends it.
Test on CPU (gloo, tiny random teacher): torchrun --nproc_per_node=2 training/diagnostics/ddp_step.py --tiny ...
"""
import argparse
import datetime
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))             # repo root

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from anyup.data.training import step_profiler as sp

DDP_FIELDS = ["method", "teacher_px", "sc", "sc_out", "r", "out_grid", "guide", "T", "batch_per_gpu", "K", "world", "status", "error", "s_step",
              "clips_per_s_total", "frames_per_s_total", "s_step_per_rank", "gib_peak_per_rank",
              "ms_backward_per_rank"]


def _tiny_teacher(device):
    from transformers import VideoMAEConfig, VideoMAEModel
    cfg = VideoMAEConfig(image_size=32, patch_size=16, num_frames=16, tubelet_size=2, hidden_size=32,
                         num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)
    torch.manual_seed(0)
    return sp.Teacher(VideoMAEModel(cfg), device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["normal", "ckpt"], required=True)
    ap.add_argument("--teacher-px", type=int, default=224)              # teacher input px (224 native / 448)
    ap.add_argument("--sc", choices=list(sp.SC_VARIANTS), required=True)
    ap.add_argument("--sc-out", type=int, required=True)                # self-consistency output side; ↑ memory ∝ sc_out² (224 = AnyUp 2D)
    ap.add_argument("--r", type=int, required=True)                     # zoom; ↑ output grid (teacher_px/16)·r, memory ∝ r²
    ap.add_argument("--guide", type=int, required=True)                 # G px; ↑ memory ∝ T·G² (same config as the sweep row)
    ap.add_argument("--K", type=int, required=True)                     # target crops per clip; ↑ one teacher pass each
    ap.add_argument("--T", type=int, required=True)                     # frames per clip; ↑ memory ∝ T
    ap.add_argument("--batch", type=int, default=1)                     # clips per GPU; ↑ memory ∝ batch
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--timed", type=int, default=5)
    ap.add_argument("--model-id", default="MCG-NJU/videomae-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout-min", type=int, default=10)
    ap.add_argument("--tiny", action="store_true", help="tiny random teacher on CPU (tests)")
    a = ap.parse_args()

    cuda = torch.cuda.is_available() and not a.tiny
    dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(minutes=a.timeout_min))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank))
    dev = torch.device(f"cuda:{local}") if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(dev)

    for turn in range(2):                                               # rank 0 downloads first, the rest read the cache
        if (rank == 0) == (turn == 0):
            teacher = _tiny_teacher(dev) if a.tiny else sp.Teacher.from_pretrained(a.model_id, dev)
        dist.barrier()

    wrap = lambda m: DDP(m, device_ids=[dev.index] if cuda else None,
                         find_unused_parameters=True)                   # the attention out_proj is never used
    runner = sp.StepRunner(teacher, dev0=dev, seed=0 + rank, wrap_student=wrap)
    cfg = sp.StepConfig(a.method, a.teacher_px, a.sc, a.sc_out, a.r, a.guide, a.T, a.batch, a.K)
    row = runner.run_config(cfg, a.warmup, a.timed)

    rows = [None] * world
    dist.all_gather_object(rows, row)
    if rank == 0:
        ok = all(r["status"] == sp.OK for r in rows)
        s = max(r["s_step"] for r in rows) if ok else None             # a DDP step waits for the slowest process
        out = dict(method=a.method, teacher_px=a.teacher_px, sc=a.sc, sc_out=a.sc_out, r=a.r, out_grid=cfg.out_grid, guide=a.guide,
                   T=a.T, batch_per_gpu=a.batch, K=a.K, world=world,
                   status=sp.OK if ok else "/".join(r["status"] for r in rows),
                   error="; ".join(r["error"] for r in rows if r["error"]),
                   s_step=s, clips_per_s_total=round(world * a.batch / s, 4) if ok else None,
                   frames_per_s_total=round(world * a.batch * a.T / s, 3) if ok else None,
                   s_step_per_rank=[r.get("s_step") for r in rows],
                   gib_peak_per_rank=[r.get("gib_dev0_peak") for r in rows],
                   ms_backward_per_rank=[r.get("ms_backward") for r in rows])
        sp._append(a.out, out, DDP_FIELDS)
        print("DDP_RESULT", out, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
