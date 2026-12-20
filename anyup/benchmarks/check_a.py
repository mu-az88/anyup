"""
T18, benchmark A: VideoMAE ViT-L label propagation on DAVIS, JHMDB and VIP. Run by new_benchmarks_check.ipynb:

    python -m anyup.benchmarks.check_a --rvm-repo … --davis … --jhmdb … --vip … --mae … --anyup3d … --out report_a.json

The reference is the official notebook itself: its cells are executed from a clone at a fixed commit.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import io
import itertools
import json
import os
import random
import re
import time
import types
from collections import deque
from functools import partial

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from anyup.benchmarks import rvm_label_prop as lp
from anyup.benchmarks import videomae_official as vm
from anyup.benchmarks.report import Report
from anyup.benchmarks.slot import Slot

PAPER = {"davis": ("J&F-Mean", 0.543), "jhmdb": ("PCK@0.1", 45.1), "vip": ("mIoU", 0.189)}   # RVM, Table 1, VideoMAE-L
CELLS = {15: "Dataset functions", 16: "Label propagation functions", 19: "DAVIS video segmentation evaluation metric",
         20: "JHMDB pck evaluation metric", 21: "VIP video segmentation evaluation metric", 23: "DAVIS evaluation function",
         24: "JHMDB evaluation function", 25: "VIP evaluation function", 29: "Load VideoMAE model", 30: "Feature extraction function"}


def official_notebook(repo: str) -> dict:
    """Namespace with the official functions, executed from the notebook. Only file access (tf.io) and loading are replaced."""
    import mediapy
    import scipy.io as sio
    import tqdm
    from PIL import Image
    cells = json.load(open(os.path.join(repo, "colabs/rvm_evaluation_demo.ipynb")))["cells"]
    gfile = types.SimpleNamespace(GFile=open, glob=glob.glob)
    ns = dict(os=os, glob=glob, random=random, np=np, cv2=cv2, torch=torch, nn=nn, F=F, deque=deque, sio=sio, Image=Image,
              media=mediapy, tqdm=tqdm, tf=types.SimpleNamespace(io=types.SimpleNamespace(gfile=gfile)), __name__="rvm_official")
    for i, title in CELLS.items():
        src = "".join(cells[i]["source"])
        if not src.startswith(f"# @title {title}"):
            raise RuntimeError(f"cell {i} of the official notebook is not '{title}': wrong commit?")
        if i == 29:                                                   # keep the classes, not the download and loading lines
            src = src.split("model = pretrain_videomae_large_patch16_224()")[0].replace("timm.models.layers", "timm.layers")
        src = "\n".join(line for line in src.split("\n") if not line.startswith(("%", "!")))
        exec(compile(src, f"rvm_cell_{i}", "exec"), ns)
    return ns


def official_scores(ns: dict, name: str, model, samples) -> dict:
    """Run the official evaluate_* on exactly these samples and read the scores it prints."""
    ns[f"create_{name}_dataset"] = lambda *a, **k: iter(samples)
    spec = lp.SPECS[name]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), torch.no_grad():
        ns[f"evaluate_{name}"](model, ns["extract_features"], dataset_path="", height=spec["height"], width=spec["width"], patch_size=16)
    key, pattern = {"davis": ("J&F-Mean", r"J&F-Mean\s+(\S+)"), "vip": ("mIoU", r"mean IoU\s+(\S+)"),
                    "jhmdb": ("PCK@0.1", r"PCK@0\.1:\s+(\S+)")}[name]
    return {key: float(re.search(pattern, buf.getvalue()).group(1))}


def main():
    p = argparse.ArgumentParser()
    for a in ("rvm-repo", "davis", "jhmdb", "vip", "mae", "anyup3d", "out"):
        p.add_argument(f"--{a}", required=True)
    p.add_argument("--n-davis", type=int, default=3)
    p.add_argument("--n-jhmdb", type=int, default=5)
    p.add_argument("--n-vip", type=int, default=2)
    p.add_argument("--slot-frames", type=int, default=12)   # ↓ frames per clip of the 4× runs on DAVIS / VIP → matching time
    p.add_argument("--factor", type=int, default=4)         # ↓ upsampling factor → matching time ∝ factor⁴. Dependent: --slot-frames
    p.add_argument("--full", action="store_true")           # whole test sets without AnyUp, to compare with the paper
    a = p.parse_args()
    rep, roots = Report(a.out), {"davis": a.davis, "jhmdb": a.jhmdb, "vip": a.vip}
    n_items = {"davis": a.n_davis, "jhmdb": a.n_jhmdb, "vip": a.n_vip}
    gpu_up = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    gpus = [f"cuda:{i}" for i in range(torch.cuda.device_count())]   # matching on all GPUs: ≈ 2.1 GiB of context each at 4× (after AnyUp has finished)

    # without these nothing else can run, so an error here ends benchmark A
    state = vm.load_state(a.mae)
    model = vm.builtin_attention(vm.load_into(vm.pretrain_videomae_large_patch16_224(), state)).cuda()
    ns = official_notebook(a.rvm_repo)
    off = vm.load_into(ns["pretrain_videomae_large_patch16_224"](), state).cuda()     # official class, official attention
    extract = partial(vm.extract_features, model)

    samples = {}
    for name in roots:
        with rep.check(f"A1 {name}: data loads, same arrays as the official reader") as r:
            random.seed(0)                                                            # the official JHMDB reader shuffles
            ref = list(itertools.islice(ns[f"create_{name}_dataset"](roots[name]), n_items[name]))
            ours = [lp.load_video(name, roots[name], s["video_id"]) for s in ref]
            samples[name] = ref
            r["videos"] = [f"{s['video_id']} {s['video'].shape}" for s in ref]
            r["test_set_size"] = len(lp.video_ids(name, roots[name]))
            r["ok"] = bool(ref) and all(np.array_equal(x[k], y[k]) for x, y in zip(ref, ours) for k in x if k != "video_id")

    with rep.check("A3 built-in attention = official attention (JHMDB clip)") as r:
        import mediapy
        video = mediapy.resize_video(samples["jhmdb"][0]["video"][:16], (320, 320))
        with torch.no_grad():
            f_off = ns["extract_features"](off, video)
        f_our = extract(video)
        err = float((f_off - f_our).norm() / f_off.norm())
        r.update(shape=list(f_our.shape), relative_difference=err, ok=err < 1e-4)
        del f_off, f_our
    vm.builtin_attention(off)                                                         # DAVIS and VIP don't fit otherwise

    base = {}
    for name in samples:
        with rep.check(f"A2 {name}: ours = official code, no AnyUp") as r:
            key = PAPER[name][0]
            o = official_scores(ns, name, off, samples[name])[key]
            base[name] = lp.evaluate(name, samples[name], extract)
            m = base[name]["summary"][key]
            r.update(metric=key, official=o, ours=m, clips=base[name]["clips"], ok=abs(o - m) < 1e-6,
                     note="subset: not comparable with the paper")
    del off
    torch.cuda.empty_cache()

    for name in base:
        with rep.check(f"A4 {name}: matching in blocks = official matching") as r:
            key, some = PAPER[name][0], samples[name][:None if name == "jhmdb" else 1]   # JHMDB: PCK is NaN if a joint is never visible, so use all clips
            m = lp.evaluate(name, some, extract, blocks=True)["summary"][key]
            o = lp.evaluate(name, some, extract)["summary"][key]
            r.update(official=o, blocks=m, ok=abs(o - m) < (0.1 if name == "jhmdb" else 1e-3))

    with rep.check("A5 slot at 1× changes nothing") as r:
        same = Slot("bilinear", factor=1, frames_per_call=8, guide_per_feat=2, device="cuda:0")
        m = lp.evaluate("jhmdb", samples["jhmdb"], partial(extract, slot=same))["summary"]["PCK@0.1"]
        r.update(baseline=base["jhmdb"]["summary"]["PCK@0.1"], slot=m, ok=m == base["jhmdb"]["summary"]["PCK@0.1"])

    with rep.check(f"A8 matching speed at {a.factor}× (DAVIS, bilinear): new against old") as r:
        import mediapy
        s, (H, W) = lp.first_frames(samples["davis"][0], a.slot_frames), (480, 880)
        slot = Slot("bilinear", a.factor, frames_per_call=4, guide_per_feat=2, device="cuda:0")
        feats = F.normalize(extract(mediapy.resize_video(s["video"], (H, W)), slot=slot, keep_on="cpu").float(), dim=-1)
        heat = torch.tensor(lp.mask2heatmap(s["mask"][0], *feats.shape[1:3], H, W)[0])
        kw, ref = dict(topk=7, radius=lp.RADIUS * a.factor), None
        for label, fn in (("old", lambda: lp.propagate_blocks(feats, heat, **kw)),
                          ("new", lambda: lp.propagate_fast(feats, heat, devices=gpus, **kw)),
                          ("new, fp16 shortlist 32", lambda: lp.propagate_fast(feats, heat, devices=gpus, shortlist=32, **kw))):
            torch.cuda.synchronize()
            t0 = time.time()
            out = fn().cpu()                                                          # .cpu() waits for the GPU
            r[label] = dict(seconds_per_frame=round((time.time() - t0) / len(feats), 2))
            if ref is None:
                ref = out
            else:
                r[label].update(max_difference=float((out - ref).abs().max()),
                                same_label=float((out.argmax(-1) == ref.argmax(-1)).float().mean()))
        r["ok"] = r["new"]["same_label"] > 0.9999                                     # the shortlist is measured, not judged
        del feats, ref, out

    for name in samples:
        key, small = PAPER[name][0], [lp.first_frames(s, None if name == "jhmdb" else a.slot_frames) for s in samples[name][:None if name == "jhmdb" else 1]]
        with rep.check(f"A6 {name}: no AnyUp, same short clip") as r:
            r[key] = lp.evaluate(name, small, extract)["summary"][key]
        for up in ("bilinear", "anyup2d", "anyup3d"):
            # JHMDB: the joint size in cells, kept (0.5) or scaled with the grid (P3 plan, open question)
            for sigma in ((lp.JOINT_SIGMA, lp.JOINT_SIGMA * a.factor) if name == "jhmdb" else (lp.JOINT_SIGMA,)):
                with rep.check(f"A6 {name}: {up} {a.factor}×" + (f", joint size {sigma} cells" if name == "jhmdb" else "")) as r:
                    slot = Slot(up, a.factor, frames_per_call=8 if name == "jhmdb" else 4, guide_per_feat=2,   # ↓ see Slot
                                device=gpu_up, ckpt_path=a.anyup3d)
                    res = lp.evaluate(name, small, partial(extract, slot=slot, keep_on="cpu"), factor=a.factor, blocks=True, sigma=sigma,
                                      devices=gpus)
                    r.update({key: res["summary"][key], "ok": bool(np.isfinite(res["summary"][key]))})
                    del slot
                torch.cuda.empty_cache()

    if a.full:
        for name, (key, paper) in PAPER.items():
            with rep.check(f"A7 {name}: FULL test set, no AnyUp, against the paper") as r:
                ids = lp.video_ids(name, roots[name])
                res = lp.evaluate(name, (lp.load_video(name, roots[name], v) for v in ids), extract)
                got = res["summary"][key]
                tol = 0.1 if name == "jhmdb" else 0.001                               # 0.1 points
                r.update(metric=key, paper=paper, ours=got, videos=len(ids), clips=res["clips"], ok=abs(got - paper) <= tol)


if __name__ == "__main__":
    main()
