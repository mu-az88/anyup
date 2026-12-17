"""T15: crop-as-target training of AnyUp3D (D-047 / D-048). One process per GPU:

    torchrun --nproc_per_node=2 training/train_crop.py --config /kaggle/working/<run>/cfg_in.json

The config is a JSON of `anyup.data.training.crop_train.CropTrainConfig` fields (unknown keys are refused);
the notebook training/Train_3D_crop.ipynb writes it. Also runs as one plain process (1 GPU or CPU):
    python training/train_crop.py --config cfg.json
CPU test with a tiny random teacher (gloo):
    torchrun --nproc_per_node=2 training/train_crop.py --config cfg.json --tiny
If one process fails (e.g. CUDA OOM), the others stop at the next gradient all-reduce, and the process-group
timeout (--timeout-min) ends them instead of waiting forever.
"""
import argparse
import datetime
import os
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))                                        # anyup/, scripts/

import torch
import torch.distributed as dist

from anyup.data.training import crop_step as cs
from anyup.data.training.crop_train import CropTrainConfig, run


def tiny_teacher(device):
    from transformers import VideoMAEConfig, VideoMAEModel
    c = VideoMAEConfig(image_size=32, patch_size=16, num_frames=16, tubelet_size=2, hidden_size=32,
                       num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)
    torch.manual_seed(0)
    return cs.Teacher(VideoMAEModel(c), device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tiny", action="store_true", help="tiny random teacher on CPU (tests)")
    ap.add_argument("--timeout-min", type=int, default=30)          # > one validation (≈ 1–2 min) + a checkpoint
    a = ap.parse_args()

    cfg = CropTrainConfig.from_json(a.config)
    if cfg.model_ckpt_2d and not os.path.isabs(cfg.model_ckpt_2d):
        cfg.model_ckpt_2d = str(REPO / cfg.model_ckpt_2d)            # "weights/anyup_paper.pth" = in the repo

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    cuda = torch.cuda.is_available() and not a.tiny
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(minutes=a.timeout_min))
    if cuda:
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    try:
        res = run(cfg, rank=rank, world=world, device=device, teacher=tiny_teacher(device) if a.tiny else None,
                  log=lambda *x, **k: print(*x, **k, flush=True))
        if rank == 0:
            print(f"[train] done: {res}", flush=True)
    except torch.cuda.OutOfMemoryError:
        if cuda:
            print(f"[train] rank {rank}: CUDA OUT OF MEMORY | allocated "
                  f"{torch.cuda.memory_allocated(device) / 2**30:.2f} GiB, peak reserved "
                  f"{torch.cuda.max_memory_reserved(device) / 2**30:.2f} GiB", flush=True)
        traceback.print_exc()
        raise
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
