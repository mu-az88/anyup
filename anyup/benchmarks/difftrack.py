"""
Zero-shot point tracking with CogVideoX-2B as in DiffTrack (arXiv 2506.17220), task T18, benchmark B.

The official evaluate_tapvid.main() runs unchanged from a clone (cvlab-kaist/DiffTrack, commit 670a83c1, Apache-2.0).
This file only adds:
  - run_official : a loader that fits a T4, a limit on the number of videos, and a record of the query / key descriptors;
  - track        : the official matching on a grid of any size, so upsampled descriptors can be used.
"""

from __future__ import annotations

import argparse
import base64
import gc
import math
from typing import Callable, Dict, List, Optional

import torch
import torch.nn.functional as F

H, W, STRIDE = 480, 720, 16     # official input size; descriptor grid 30×45
CHUNK_LEN = 13                  # frames per chunk, frame 0 included (official default)
MODEL_ID = "THUDM/CogVideoX-2b"


# ---------------------------------------------------------------------------
# The official run on a T4
# ---------------------------------------------------------------------------

def t4_workarounds(pipe, device: str) -> List[str]:
    """What a GPU without native bf16 needs. Returns the list of changes made (empty on an A100)."""
    done = []
    if torch.cuda.get_device_capability(device)[0] < 8:
        # PyTorch's memory-saving attention takes no bf16 on these GPUs and would build the full matrix (≈ 35 GiB).
        # Same attention in fp32, result back in bf16.
        official = F.scaled_dot_product_attention

        def sdpa(query, key, value, *args, **kw):
            if query.dtype == torch.bfloat16:
                return official(query.float(), key.float(), value.float(), *args, **kw).to(torch.bfloat16)
            return official(query, key, value, *args, **kw)
        F.scaled_dot_product_attention = sdpa
        done.append("attention computed in fp32")
    try:
        x = torch.zeros(1, 1, 8, 8, device=device, dtype=torch.bfloat16)
        F.conv2d(x, torch.zeros(1, 1, 2, 2, device=device, dtype=torch.bfloat16))
    except RuntimeError as e:
        for m in pipe.transformer.modules():
            if isinstance(m, torch.nn.Conv2d):
                m.float()
                m.forward = (lambda conv: lambda x: type(conv).forward(conv, x.float()).to(torch.bfloat16))(m)
        done.append(f"2D convolutions in fp32 (bf16 refused: {str(e)[:80]})")
    try:
        x = torch.zeros(1, 1, 3, 8, 8, device=device, dtype=torch.bfloat16)
        F.conv3d(x, torch.zeros(1, 1, 3, 3, 3, device=device, dtype=torch.bfloat16))
    except RuntimeError as e:
        pipe.vae.to(torch.float32)
        encode = pipe.vae.encode

        def encode_fp32(x, *args, **kw):
            out = encode(x.float(), *args, **kw)
            dist = out.latent_dist
            out.latent_dist = type(dist)(dist.parameters.to(torch.bfloat16))   # so the random numbers are drawn in bf16, as official
            return out
        pipe.vae.encode = encode_fp32
        done.append(f"image encoder in fp32 (bf16 conv3d refused: {str(e)[:80]})")
    return done


def load_pipe(model: str, device: str):
    """
    The official load_pipe for cogvideox_t2v_2b, except that the 8.9 GiB text encoder stays on the CPU: the prompt is
    always empty, so it runs once. The final video decoding is skipped: the tracker ignores its result and it draws no
    random numbers.
    """
    from diffusers import CogVideoXTrackPipeline
    from diffusers.schedulers import CogVideoXDDIMScheduler
    if model != "cogvideox_t2v_2b":
        raise ValueError(f"only cogvideox_t2v_2b is set up here, got {model!r}")
    pipe = CogVideoXTrackPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    pipe.scheduler = CogVideoXDDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    with torch.no_grad():
        emb, neg = pipe.encode_prompt(prompt="", negative_prompt=None, do_classifier_free_guidance=True, device=torch.device("cpu"))
    pipe.text_encoder = None
    gc.collect()
    pipe.to(device=device, dtype=torch.bfloat16)
    emb, neg = emb.to(device), neg.to(device)
    pipe.encode_prompt = lambda *a, **k: (emb, neg)
    pipe.decode_latents = lambda latents: torch.zeros(1, 3, 1, 8, 8)
    pipe.set_progress_bar_config(disable=True)
    load_pipe.workarounds = t4_workarounds(pipe, device)
    return pipe


class _Stop(Exception):
    pass


def run_official(et, pkl: str, out_dir: str, n_videos: Optional[int], device: str = "cuda:0", record: bool = True,
                 todo: Optional[List[int]] = None, states: Optional[Dict[int, str]] = None,
                 on_video: Optional[Callable[[Dict], bool]] = None) -> Dict:
    """
    Official main() with the settings of scripts/point_tracking/cogvideox_t2v_2b_davis.sh (no videos drawn).

    et       : the official module evaluate_tapvid
    n_videos : the FIRST n videos (None = 30). The random generator runs on through the videos, so only a prefix of the
               list gives the official result.
    record   : keep the descriptors of every chunk on the CPU (≈ 190 MB per chunk, ≈ 0.5–1.8 GB per video).
    todo     : run only these videos (increasing indices), each with the random numbers of the full official run. Needs
               `states` for every video that does not directly follow the one before it.
    states   : {index: state of the random generator before that video}; each video comes with "next_state", the state
               before the video after it.
    on_video : called after each video; the video is then dropped from memory. Return True to end the run.
    → {"videos": [dict(index, name, next_state, chunks, query_points, gt_occluded, gt_tracks, pred_tracks, metrics)], "workarounds": [...]}
    """
    videos, chunks = [], []
    saved = (et.load_pipe, et.TAPVid, et.process_chunk, et.compute_tapvid_metrics)
    _, dataset_cls, process_chunk, metrics = saved

    run = dict(order=[], names=[], done=0, new=True, generator=None)

    class SomeVideos(dataset_cls):
        def __init__(self, args):
            super().__init__(args)
            n = super().__len__()
            run["names"] = list(self.video_names)
            run["order"] = list(range(n if n_videos is None else min(n, n_videos))) if todo is None else list(todo)

        def __len__(self):
            return len(run["order"])

        def __getitem__(self, i):
            return super().__getitem__(run["order"][i])

    def recording_chunk(**kw):
        if run["new"]:                                                       # first chunk of a video
            i, before = run["order"][run["done"]], run["order"][run["done"] - 1] if run["done"] else -1
            if i != before + 1:
                if i not in (states or {}):
                    raise RuntimeError(f"video {i}: the random state before it is not known; run video {i - 1} first")
                kw["generator"].set_state(torch.frombuffer(bytearray(base64.b64decode(states[i])), dtype=torch.uint8))
            run.update(new=False, generator=kw["generator"])
        q, k = process_chunk(**kw)                                           # (1, heads, f, h·w, d), bf16
        if record:
            frames = torch.cat([kw["first_frame"], kw["chunk_video"]], dim=1)[0].float() / 255     # (f, 3, 480, 720)
            chunks.append(dict(q=q[0].cpu(), k=k[0].cpu(), frames=frames.cpu()))
        return q, k

    def recording_metrics(query_points, gt_occluded, gt_tracks, pred_occluded, pred_tracks, mode):
        out = metrics(query_points, gt_occluded, gt_tracks, pred_occluded, pred_tracks, mode)
        i = run["order"][run["done"]]
        run.update(done=run["done"] + 1, new=True)
        video = dict(index=i, name=run["names"][i], next_state=base64.b64encode(run["generator"].get_state().numpy().tobytes()).decode(),
                     chunks=list(chunks), query_points=query_points, gt_occluded=gt_occluded, gt_tracks=gt_tracks,
                     pred_occluded=pred_occluded, pred_tracks=pred_tracks, metrics=deltas(out))
        chunks.clear()
        if on_video is None:
            videos.append(video)
        elif on_video(video):
            raise _Stop
        return out

    args = argparse.Namespace(
        model="cogvideox_t2v_2b", output_dir=out_dir, tapvid_root=pkl, eval_dataset="davis_first", resize_h=H, resize_w=W,
        chunk_stride=12, chunk_len=CHUNK_LEN, chunk_frame_interval=True, average_overlapped_corr=True, video_max_len=-1,
        do_inversion=False, add_noise=False, matching_layer=[17], matching_timestep=[49], inverse_step=49, vis_video=False,
        tracks_leave_trace=15, pipe_device=device, inv_pipe_device=device, start=0, end=0)
    try:
        et.load_pipe, et.TAPVid, et.process_chunk, et.compute_tapvid_metrics = load_pipe, SomeVideos, recording_chunk, recording_metrics
        et.main(args)
        if run["done"] != len(run["order"]):                                 # main() skips a video without a query in frame 0
            raise RuntimeError(f"{run['done']} of {len(run['order'])} videos were tracked: results and video names may not match")
    except _Stop:
        pass
    finally:
        et.load_pipe, et.TAPVid, et.process_chunk, et.compute_tapvid_metrics = saved
    gc.collect()
    torch.cuda.empty_cache()
    return {"videos": videos, "workarounds": load_pipe.workarounds}


def deltas(m: Dict) -> Dict[str, float]:
    """Percent of visible points within 1, 2, 4, 8, 16 px (at 256×256), and their mean δavg (the paper's number)."""
    out = {"delta_avg": float(m["average_pts_within_thresh"][0]) * 100}
    out.update({f"delta_{t}px": float(m[f"pts_within_{t}"][0]) * 100 for t in (1, 2, 4, 8, 16)})
    return out


# ---------------------------------------------------------------------------
# The official matching, on any grid
# ---------------------------------------------------------------------------

def chunk_plan(T: int) -> List[List[int]]:
    """Frames of each chunk besides frame 0, as in evaluate_tapvid.main with --chunk_frame_interval."""
    interval = T // (CHUNK_LEN - 1)
    if interval < 1:
        raise ValueError(f"the official chunking needs at least {CHUNK_LEN - 1} frames, got {T}")
    start, end, seen, plan = 1, (CHUNK_LEN - 2) * interval + 1, set(), []
    while len(seen) < T - 1:
        idx = list(range(start, end + 1, interval))
        plan.append(idx)
        seen.update(idx)
        start += 1
        end = min(start + (CHUNK_LEN - 2) * interval, T - 1)
    return plan


def _cost(q0, k0, qk, kk, src, block):
    """
    Matching cost between frame k (all M cells) and the cells `src` of frame 0 → (M, len(src)).
    q0, k0, qk, kk : (heads, M, d). Mean over heads of both directions, as official. The official scale is √heads
    (its variable is called head_dim, but holds the number of heads); kept.
    src None : all cells with the official tensor shapes (needs heads · M² floats).
    block    : ↓ cells of frame k per step → block · M floats (354 MB at 4096 and 120×180); same result at any value.
    """
    n, s = len(q0), math.sqrt(len(q0))
    if src is None:
        tts = (torch.einsum("bhid,bhjd->bhij", q0[None], kk[None]) / s).softmax(-1).mean(1)     # frame 0 → k
        stt = (torch.einsum("bhid,bhjd->bhij", qk[None], k0[None]) / s).softmax(-1).mean(1)     # k → frame 0
        return ((tts.transpose(1, 2) + stt) / 2)[0]
    M = q0.shape[1]
    out = torch.zeros(M, len(src), device=q0.device)
    for h in range(n):
        out += (q0[h, src] @ kk[h].T / s).softmax(-1).T
        for a in range(0, M, block):
            out[a:a + block] += (qk[h, a:a + block] @ k0[h].T / s).softmax(-1)[:, src]
    return out / (2 * n)


@torch.no_grad()
def track(video: Dict, factor: int = 1, slot: Optional[Callable] = None, official: bool = False, block: int = 4096,
          device: str = "cuda:0"):
    """
    Tracks from the recorded descriptors of one video → (1, N, T, 2) in 256×256 pixels, like the official pred_tracks.

    slot     : slot((f, heads·d, 30, 45), guide (f, 3, 480, 720)) → (f, heads·d, 30·factor, 45·factor); None = as recorded
    official : bf16 and the official tensor shapes (only at 1×). Otherwise fp32: in bf16 many scores are equal, and the
               argmax then just takes one of them.
    Coordinates: the official formula gives a position on the 30×45 grid; it is converted to the fine grid by cell centres,
    and back. At factor 1 this is the official computation, including what it does at the image border.
    """
    if official and (factor != 1 or slot is not None):
        raise ValueError("official=True only works without a slot")
    from anyup.backbones import IMAGENET_MEAN, IMAGENET_STD, normalize_frames
    h, w = H // STRIDE, W // STRIDE
    hf, wf = h * factor, w * factor
    T = video["pred_tracks"].shape[2]
    plan = chunk_plan(T)
    if len(plan) != len(video["chunks"]):
        raise RuntimeError(f"{len(video['chunks'])} chunks recorded, {len(plan)} expected for {T} frames")

    xy = torch.as_tensor(video["query_points"])[0, :, 1:].float().to(device) / STRIDE           # (N, 2) in coarse cells
    margin, size = W / (64 * STRIDE), torch.tensor([w, h], device=device)
    u = xy / (size - margin) * (size - 1)                                                       # official sampling position
    lo, frac = u.floor(), u - u.floor()
    keep = ((1 - frac) * (lo <= size - 1) + frac * (lo + 1 <= size - 1)).prod(-1, keepdim=True)  # zero padding of grid_sample
    fine = torch.tensor([wf, hf], device=device)
    uf = torch.minimum(((u + 0.5) * factor - 0.5).clamp(min=0), fine - 1.0)
    p0 = uf.floor()
    p1, fr = torch.minimum(p0 + 1, fine - 1.0), uf - p0
    corners = [(p0[:, 0], p0[:, 1], (1 - fr[:, 0]) * (1 - fr[:, 1])), (p1[:, 0], p0[:, 1], fr[:, 0] * (1 - fr[:, 1])),
               (p0[:, 0], p1[:, 1], (1 - fr[:, 0]) * fr[:, 1]), (p1[:, 0], p1[:, 1], fr[:, 0] * fr[:, 1])]
    cells, where = torch.cat([(y * wf + x).long() for x, y, _ in corners]).unique(return_inverse=True)
    if official:
        where, cells = cells[where], None                                                       # all columns, official shapes

    costs: Dict[int, List[torch.Tensor]] = {}
    for idx, c in zip(plan, video["chunks"]):
        n_heads, f, _, d = c["q"].shape
        if f != len(idx) + 1:
            raise RuntimeError(f"chunk with {f} feature frames, expected {len(idx) + 1}")
        desc = []
        for x in (c["q"], c["k"]):
            if not official:
                x = x.float()
            if slot is not None:
                x = x.permute(1, 0, 3, 2).reshape(f, n_heads * d, h, w)                         # (f, heads·d, 30, 45)
                x = slot(x, normalize_frames(c["frames"], IMAGENET_MEAN, IMAGENET_STD))         # (f, heads·d, hf, wf)
                x = x.reshape(f, n_heads, d, hf * wf).permute(1, 0, 3, 2)                       # (heads, f, hf·wf, d)
            desc.append(x)
        q, k = desc
        q0, k0 = q[:, 0].to(device), k[:, 0].to(device)
        for j, frame in enumerate(idx, start=1):
            cost = _cost(q0, k0, q[:, j].to(device), k[:, j].to(device), cells, block)
            costs.setdefault(frame, []).append(cost)

    out = [xy]
    for frame in sorted(costs):
        best = torch.stack(costs[frame]).mean(0).softmax(0).max(0).indices[where].view(4, -1)   # official: softmax, then max
        pos = torch.stack([best % wf, best // wf], -1).float()                                  # (4, N, 2) fine cells, (x, y)
        pos = (pos + 0.5) / factor - 0.5                                                        # → coarse cells
        out.append(sum(p * wt[:, None] for p, (_, _, wt) in zip(pos, corners)) * keep)
    tracks = torch.stack(out, dim=1)[None] * STRIDE                                             # (1, N, T, 2) in 480×720 pixels
    return (tracks * torch.tensor([256 / W, 256 / H], device=device)).cpu().numpy()
