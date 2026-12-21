"""
Cut ScanNet down to the 16 frames per scene that benchmark C needs (T21). Run it where the ScanNet download is:

    python -m anyup.benchmarks.prepare_scannet --scans /data/scannet/scans --out scannet_clips --val-list scannetv2_val.txt

Needs numpy and pillow only. Result: one <scene>.npz per validation scene (about 13 MB each before compression), to upload as a
PRIVATE Kaggle dataset: the ScanNet terms of use don't allow passing the data on.

--scans   : folder with <scene>/<scene>.sens (the official layout, also used by MMDetection3D) or <scene>/color + <scene>/depth
--val-list: https://raw.githubusercontent.com/ScanNet/ScanNet/master/Tasks/Benchmark/scannetv2_val.txt (312 scenes)

Clip rule (ours; the paper does not publish its own): frames start, start + stride, …; 16 frames; short side to 224, centre crop.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from anyup.benchmarks.check_c import scannet_clip


def find_scene(scans: str, scene: str) -> str:
    for p in (f"{scans}/{scene}/{scene}.sens", f"{scans}/{scene}.sens"):
        if os.path.isfile(p):
            return p
    if os.path.isdir(f"{scans}/{scene}/color") and os.path.isdir(f"{scans}/{scene}/depth"):
        return f"{scans}/{scene}"
    raise FileNotFoundError(f"{scene}: no .sens file and no color/ + depth/ under {scans}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scans", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--val-list", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=2)      # 2 = stride of the backbone's pre-training; not published for ScanNet
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    scenes, failed = open(a.val_list).read().split(), []
    for i, scene in enumerate(scenes):
        to = f"{a.out}/{scene}.npz"
        if os.path.exists(to):
            continue
        try:
            video, gt = scannet_clip(find_scene(a.scans, scene), a.start, a.stride)
        except Exception as e:                            # one broken scene must not stop the rest; all are listed at the end
            failed.append(f"{scene}: {type(e).__name__}: {e}")
            continue
        np.savez_compressed(to + ".part.npz", video=np.round(video * 255).astype(np.uint8), gt=gt, start=a.start, stride=a.stride)
        os.replace(to + ".part.npz", to)
        print(f"{i + 1}/{len(scenes)} {scene}", flush=True)
    print(f"{len(scenes) - len(failed)} of {len(scenes)} scenes ready in {a.out}")
    if failed:
        raise SystemExit("FAILED:\n" + "\n".join(failed))


if __name__ == "__main__":
    main()
