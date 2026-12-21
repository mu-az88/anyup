"""
T20: the full TAP-Vid-DAVIS run of benchmark B, resumable. Runs in DiffTrack's environment, from its folder (see the notebook).

Per video: the official tracker ("official"), our matching in fp32 without AnyUp ("none"), then every method of --methods.
A finished video also saves the random state for the next one, so later sessions continue exactly like one long official run,
and single videos can be repeated later for a new checkpoint.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from anyup.benchmarks import difftrack as dt
from anyup.benchmarks.check_b import METHODS, score
from anyup.benchmarks.results import Clock, Results, method_label
from anyup.benchmarks.slot import Slot

DATASET, N_VIDEOS = "tapvid_davis", 30


def main():
    p = argparse.ArgumentParser()
    for a in ("pkl", "anyup3d", "results", "work"):
        p.add_argument(f"--{a}", required=True)
    p.add_argument("--methods", nargs="*", default=["bilinear", "anyup2d", "anyup3d"], choices=list(METHODS))
    p.add_argument("--factor", type=int, default=4)         # ↓ upsampling factor → matching time ∝ factor⁴
    p.add_argument("--n-videos", type=int, default=N_VIDEOS)
    p.add_argument("--max-hours", type=float, default=11.0)
    a = p.parse_args()
    clock, res = Clock(a.max_hours), Results(a.results)
    gpu_up = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    labels = {m: method_label(m, a.anyup3d) for m in a.methods}
    clip = lambda i: f"{i:02d}"                              # videos in the official order (sorted names)
    todo = [i for i in range(a.n_videos) if not all(res.has(DATASET, m, clip(i)) for m in ("official", "none", *labels.values()))]
    if not todo:
        print("all videos are finished")
        return
    states = {int(c): r["state"] for c, r in res.load(DATASET, "_states", [clip(i) for i in range(N_VIDEOS)]).items()}
    slots = {}
    print(f"{len(todo)} of {a.n_videos} videos to do: {todo}", flush=True)

    def finish(v) -> bool:
        i, c = v["index"], clip(v["index"])
        if i + 1 < N_VIDEOS:
            res.save(DATASET, "_states", clip(i + 1), {"state": v["next_state"]})
        base = dict(video=v["name"], frames=int(v["pred_tracks"].shape[2]))
        if not res.has(DATASET, "official", c):
            res.save(DATASET, "official", c, {**base, **v["metrics"]})
        if not res.has(DATASET, "none", c):
            same = float((np.abs(dt.track(v, official=True) - v["pred_tracks"]).max(-1) < 0.01).mean())
            res.save(DATASET, "none", c, {**base, **score(et, v, dt.track(v)), "same_points_as_official": same})
        for m, label in labels.items():
            if res.has(DATASET, label, c):
                continue
            if m not in slots:
                up, per_call = METHODS[m]
                slots[m] = Slot(up, a.factor, frames_per_call=per_call, device=gpu_up, ckpt_path=a.anyup3d)
            t0 = time.time()
            row = score(et, v, dt.track(v, factor=a.factor, slot=slots[m]))
            res.save(DATASET, label, c, {**base, **row, "seconds": round(time.time() - t0, 1)})
        clock.stop()
        print(f"video {c} {v['name']} finished: " + "  ".join(
            f"{m} {res.load(DATASET, m, [c])[c]['delta_avg']:.1f}" for m in ("official", "none", *labels.values()))
            + f"  | {clock.longest / 60:.0f} min for the longest video | GPU peak "
            + str([round(torch.cuda.max_memory_allocated(d) / 2 ** 30, 2) for d in range(torch.cuda.device_count())]), flush=True)
        go_on = clock.start()
        if not go_on:
            print("time limit: the other videos are for the next session")
        return not go_on

    import evaluate_tapvid as et                             # official module, from the DiffTrack folder
    clock.start()
    out = dt.run_official(et, a.pkl, a.work, None, todo=todo, states=states, on_video=finish)
    print("workarounds for this GPU:", out["workarounds"])


if __name__ == "__main__":
    main()
