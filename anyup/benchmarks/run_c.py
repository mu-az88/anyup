"""
T21: benchmark C on a batch of ScanNet clips (made by prepare_scannet). JAX and PyTorch live in different environments, so each
batch takes three steps that exchange files in --work:

    encode (JAX)  →  upsample (PyTorch)  →  readout (JAX)
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from anyup.benchmarks.check_c import FourDS, absrel_x10, rel
from anyup.benchmarks.results import Results, method_label

DATASET = "scannet_val"


def scene_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def row(depth, z):
    if not np.isfinite(depth).all():
        raise RuntimeError("NaN or Inf in the predicted depth")
    gt = z["gt"]
    return dict(absrel_x10=absrel_x10(depth, gt), valid=float(((gt > 0.001) & (gt < 10)).mean()),
                start=int(z["start"]), stride=int(z["stride"]))


def encode(a, res):
    model = FourDS(a.ckpt)
    for n, path in enumerate(a.clips):
        z, scene = np.load(path), scene_of(path)
        video = z["video"].astype(np.float32) / 255                                     # (16, 224, 224, 3)
        depth, feats = model.official(video), model.features(video)
        if n == 0:                                                                       # cheap, every batch: is the split still the official model?
            err = rel(model.readout(feats), depth)
            print(f"split model against official model: relative difference {err:.1e}")
            if err > 1e-3:
                raise RuntimeError(f"the split model differs from the official model by {err:.1e}")
        res.save(DATASET, "none", scene, row(depth, z))
        np.savez(f"{a.work}/{scene}.npz", video=video, feats=feats)


def upsample(a, res):
    import torch
    from anyup.backbones import IMAGENET_MEAN, IMAGENET_STD, normalize_frames
    from anyup.benchmarks.slot import Slot
    slots = {m: Slot(m, a.factor, frames_per_call=8, guide_per_feat=2, device="cuda:0", ckpt_path=a.anyup3d) for m in a.methods}
    for path in a.clips:
        scene = scene_of(path)
        z = np.load(f"{a.work}/{scene}.npz")
        feats = torch.from_numpy(z["feats"]).permute(0, 3, 1, 2)                        # (8, 768, 14, 14)
        guide = normalize_frames(torch.from_numpy(z["video"]).permute(0, 3, 1, 2), IMAGENET_MEAN, IMAGENET_STD)
        for m in a.methods:
            if not res.has(DATASET, method_label(m, a.anyup3d), scene):
                np.save(f"{a.work}/{scene}__{m}.npy", slots[m](feats, guide).permute(0, 2, 3, 1).numpy())   # (8, 56, 56, 768)


def readout(a, res):
    model = FourDS(a.ckpt)
    for path in a.clips:
        z, scene = np.load(path), scene_of(path)
        for m in a.methods:
            label, f = method_label(m, a.anyup3d), f"{a.work}/{scene}__{m}.npy"
            if not res.has(DATASET, label, scene):
                res.save(DATASET, label, scene, row(model.readout(np.load(f)), z))
        print(scene, {m: round(res.load(DATASET, m, [scene])[scene]["absrel_x10"], 3)
                      for m in ("none", *(method_label(m, a.anyup3d) for m in a.methods))}, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("encode", "upsample", "readout"))
    for x in ("work", "results", "ckpt", "anyup3d"):
        p.add_argument(f"--{x}", required=True)
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--methods", nargs="*", default=["bilinear", "anyup2d", "anyup3d"])
    p.add_argument("--factor", type=int, default=4)         # ↓ upsampling factor → readout memory ∝ factor² (2.4 GiB at 4). Dependent: q_block in check_c.FourDS.readout
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)
    {"encode": encode, "upsample": upsample, "readout": readout}[a.step](a, Results(a.results))


if __name__ == "__main__":
    main()
