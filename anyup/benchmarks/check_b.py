"""
T18, benchmark B: CogVideoX-2B point tracking on TAP-Vid-DAVIS. Runs in DiffTrack's own environment, from its folder:

    cd DiffTrack && PYTHONPATH=<DiffTrack>:<anyup repo> python -m anyup.benchmarks.check_b --pkl … --anyup3d … --out report_b.json
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from anyup.benchmarks import difftrack as dt
from anyup.benchmarks.report import Report
from anyup.benchmarks.slot import Slot

PAPER = {"delta_avg": 46.3}     # DiffTrack, Table 1, CogVideoX-2B, TAP-Vid-DAVIS


METHODS = {                     # name: (upsampler, ↓ frames per call). C = 1920 here: 2 frames 5.1 GiB measured, 4 frames ≈ 10 GiB
    "bilinear": ("bilinear", 2), "anyup2d": ("anyup2d", 2), "anyup3d": ("anyup3d", 2),
    "anyup3d_1frame": ("anyup3d", 1),       # no mixing of two frames: the frames of a chunk are ≈ 5 video frames apart
}


def score(et, v, pred):
    return dt.deltas(et.compute_tapvid_metrics(v["query_points"], v["gt_occluded"], v["gt_tracks"], v["pred_occluded"], pred, "first"))


def mean(rows):
    return {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]}


def main():
    p = argparse.ArgumentParser()
    for a in ("pkl", "anyup3d", "out", "work"):
        p.add_argument(f"--{a}", required=True)
    p.add_argument("--n-videos", type=int, default=3)       # the first n; time and CPU memory ∝ n
    p.add_argument("--n-slot", type=int, default=1)         # ↓ videos of the 4× runs → matching time
    p.add_argument("--factor", type=int, default=4)         # ↓ upsampling factor → matching time ∝ factor⁴
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--full", action="store_true")           # all 30 videos without AnyUp, to compare with the paper
    a = p.parse_args()
    rep, run, plain = Report(a.out), None, None
    gpu_up = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    import evaluate_tapvid as et                             # official module, from the DiffTrack folder

    with rep.check("B1 official tracker runs, no AnyUp") as r:
        run = dt.run_official(et, a.pkl, a.work, a.n_videos)
        vids = run["videos"]
        r.update(workarounds=run["workarounds"], videos=[v["metrics"] for v in vids], mean=mean([v["metrics"] for v in vids]),
                 descriptors=list(vids[0]["chunks"][0]["q"].shape), note="subset: not comparable with the paper",
                 ok=len(vids) == a.n_videos)
    if run is None:
        rep.skip("B2–B5", "the official tracker did not run")
        return
    vids = run["videos"]

    with rep.check("B2 our matching = official matching") as r:
        same, rows = [], []
        for v in vids:
            pred = dt.track(v, official=True)
            same.append(float((np.abs(pred - v["pred_tracks"]).max(-1) < 0.01).mean()))
            rows.append(score(et, v, pred))
        o, m = mean([v["metrics"] for v in vids])["delta_avg"], mean(rows)["delta_avg"]
        r.update(identical_points=same, official=o, ours=m, ok=min(same) > 0.98 and abs(o - m) < 0.2)

    with rep.check("B3 baseline with fp32 matching (fair reference for B5)") as r:
        plain = [dt.track(v) for v in vids]
        r.update(mean=mean([score(et, v, t) for v, t in zip(vids, plain)]),
                 first_videos=mean([score(et, v, t) for v, t in zip(vids[:a.n_slot], plain)]))

    with rep.check("B4 slot at 1× changes nothing") as r:
        t = dt.track(vids[0], slot=Slot("bilinear", factor=1, frames_per_call=13, device="cuda:0"))
        diff = float(np.abs(t - plain[0]).max())
        r.update(max_difference_px=diff, ok=diff < 1e-3)

    for m in a.methods:
        up, per_call = METHODS[m]
        with rep.check(f"B5 {m} {a.factor}×, first {a.n_slot} video(s)") as r:
            slot = Slot(up, a.factor, frames_per_call=per_call, device=gpu_up, ckpt_path=a.anyup3d)
            rows = [score(et, v, dt.track(v, factor=a.factor, slot=slot)) for v in vids[:a.n_slot]]
            r.update(mean=mean(rows), ok=bool(np.isfinite(rows[0]["delta_avg"])))
            del slot
        torch.cuda.empty_cache()

    if a.full:
        del run, vids, plain
        with rep.check("B6 FULL TAP-Vid-DAVIS, no AnyUp, against the paper") as r:
            rows = [v["metrics"] for v in dt.run_official(et, a.pkl, a.work + "_full", None, record=False)["videos"]]
            got = mean(rows)
            r.update(paper=PAPER, ours=got, videos=len(rows), ok=abs(got["delta_avg"] - PAPER["delta_avg"]) <= 0.1)


if __name__ == "__main__":
    main()
