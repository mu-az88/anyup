"""
Label propagation on DAVIS-2017, JHMDB and VIP, as in the RVM paper (task T18, benchmark A).

PART 1 is official code, copied unchanged by script from google-deepmind/representations4d,
colabs/rvm_evaluation_demo.ipynb, commit dd76385422bf93746a2af2cf515dbb1e10d73af1.
Copyright 2025 Google LLC, Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
Don't edit PART 1: tests/test_benchmarks.py compares it with the notebook when a clone is available.
The DAVIS metric is the official toolkit's, already in anyup.metrics (same code, checked when PART 1 was copied).

PART 2 is ours: dataset readers for single videos, a propagation in query blocks for large grids,
and one evaluation function that returns results per clip.
"""

from __future__ import annotations

import os
import glob
from collections import deque
from typing import Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from anyup.metrics import db_eval_boundary, db_eval_iou

# ============================================================================
# PART 1: official code, unchanged
# ============================================================================

def draw_labelmap_np(img, pt, sigma=0.5):
  # Draw a 2D gaussian
  # Adopted from https://github.com/anewell/pose-hg-train/blob/master/src/pypose/draw.py

  # Check that any part of the gaussian is in-bounds
  ul = [int(pt[0] - 3 * sigma), int(pt[1] - 3 * sigma)]
  br = [int(pt[0] + 3 * sigma + 1), int(pt[1] + 3 * sigma + 1)]
  if (ul[0] >= img.shape[1] or ul[1] >= img.shape[0] or br[0] < 0 or br[1] < 0):
    # If not, just return the image as is
    return img

  # Generate gaussian
  size = 6 * sigma + 1
  x = np.arange(0, size, 1, float)
  y = x[:, np.newaxis]
  x0 = y0 = size // 2
  g = np.exp(- ((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma ** 2))

  # Usable gaussian range
  g_x = max(0, -ul[0]), min(br[0], img.shape[1]) - ul[0]
  g_y = max(0, -ul[1]), min(br[1], img.shape[0]) - ul[1]
  # Image range
  img_x = max(0, ul[0]), min(br[0], img.shape[1])
  img_y = max(0, ul[1]), min(br[1], img.shape[0])

  img[img_y[0]:img_y[1], img_x[0]:img_x[1]] = g[g_y[0]:g_y[1], g_x[0]:g_x[1]]
  return img


def mask2heatmap(mask, h, w, height, width):
  """Convert segmentation mask to heatmap (resize and one-hot encode)"""
  label_map = np.unique(mask)
  mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
  heatmap = np.stack([mask == l for l in label_map], axis=-1).astype(np.float32)
  heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
  return heatmap, label_map


def pose2heatmap(pose, h, w, height, width):
  """Convert pose to heatmap (resize and one-hot encode)"""
  n_class = pose.shape[0]
  coord = pose * np.array([w / width, h / height])
  heatmap = np.zeros((h, w, n_class + 1), dtype=np.float32)
  for i in range(n_class):
    heatmap[..., i + 1] = draw_labelmap_np(np.zeros((h, w)), coord[i])
  heatmap[..., 0] = heatmap.sum(axis=-1) == 0
  return heatmap


def process_pose(preds, h, w, ori_height, ori_width, topk=5):
  current_coords, jnt_visibles = [], []
  for t in range(preds.shape[0]):
    pred = preds[t][..., 1:]
    flatlbls = pred.flatten(0, 1)
    vals, ids = torch.topk(flatlbls, k=topk, dim=0)
    vals /= vals.sum(0)[None]
    xx, yy = ids % pred.shape[1], ids // pred.shape[1]
    current_coord = torch.stack([(xx * vals).sum(0), (yy * vals).sum(0)], dim=0)
    current_coord[0, :] = current_coord[0, :] / w * ori_width
    current_coord[1, :] = current_coord[1, :] / h * ori_height
    current_coord[:, flatlbls.sum(0) == 0] = -1
    current_coord = current_coord.cpu().numpy().transpose(1, 0)
    jnt_visible = (current_coord[:, 0] >= 0).astype(float)  # (n_class)
    current_coords.append(current_coord)
    jnt_visibles.append(jnt_visible)
  current_coords = np.stack(current_coords, axis=0)
  jnt_visibles = np.stack(jnt_visibles, axis=0)
  return current_coords, jnt_visibles


def process_segmentation(preds, lbl_map, height, width, ori_height, ori_width):
  pred_lbls = []
  for t in range(preds.shape[0]):
    pred = preds[t]
    pred = pred.cpu().numpy()
    # Upsample predicted soft label maps
    pred_dist = cv2.resize(pred, (width, height))[:]
    # Argmax to get the hard label for index
    pred_lbl = np.argmax(pred_dist, axis=-1)
    pred_lbl = np.array(lbl_map, dtype=np.int32)[pred_lbl]
    pred_lbl = cv2.resize(pred_lbl, (ori_width, ori_height), interpolation=cv2.INTER_NEAREST_EXACT)
    pred_lbls.append(pred_lbl)
  pred_lbls = np.stack(pred_lbls, axis=0)
  return pred_lbls


def label_propagation(feats, heatmap, n_context=20, temperature=0.7, topk=7, radius=20, restrict_neighborhood=True, norm_mask=False):
  """Propagation of the heatmap based on feature similarity."""

  # Creates a mask indicating valid neighbors for each grid element.
  h, w = feats.shape[1], feats.shape[2]
  gx, gy = torch.meshgrid(torch.arange(0, h), torch.arange(0, w), indexing="ij")  # (h, w)
  D = ((gx[None, None, :, :] - gx[:, :, None, None])**2 + (gy[None, None, :, :] - gy[:, :, None, None])**2).float() ** 0.5
  D = (D < radius).float().to('cuda')
  D[D == 0] = -1e10
  D[D == 1] = 0
  D = D.permute(2, 3, 0, 1)  # (h, w, h, w)

  que = deque(maxlen=n_context)
  for _ in range(n_context):
    que.append([feats[0], heatmap])

  preds = []
  for t in range(feats.shape[0]):
    # Use first and previous frames as context
    ctx_feats = torch.stack([feats[0]] + [pair[0] for pair in que])
    ctx_lbls = torch.stack([heatmap] + [pair[1] for pair in que])

    aff = torch.einsum('hwc, tmnc -> hwtmn', feats[t], ctx_feats) / temperature  # (h, w, n_context+1, h, w)
    if restrict_neighborhood:
      aff[:, :, 1:] += D[:, :, None]  # (h, w, n_context+1, h, w)

    aff = aff.view(aff.shape[0], aff.shape[1], -1)  # (h, w, n_context+1 * h * w)
    weights, ids = torch.topk(aff, topk, dim=-1)  # (h, w, topk), (h, w, topk)
    weights = F.softmax(weights, dim=-1)  # (h, w, topk)
    ctx_lbls = ctx_lbls.view(-1, ctx_lbls.shape[-1])  # (n_context+1 * h * w, n_class)
    pred = torch.einsum('hwlk, hwl -> hwk', ctx_lbls[ids], weights) # (h, w, n_class)

    que.append([feats[t], pred])

    if norm_mask:
      pred -= pred.min(-1)[0][..., None]
      pred /= pred.max(-1)[0][..., None]

    preds.append(pred)
  preds = torch.stack(preds)
  return preds


def compute_human_boxes(gts, jnt_visible_set):
  human_boxes = []
  for nowgt, jnt_visible in zip(gts, jnt_visible_set):
    now_boxes = np.zeros(nowgt.shape[0])
    for t in range(nowgt.shape[0]):
      visible_pts = nowgt[t, jnt_visible[t] == 1]
      if visible_pts.size:
        min_pt, max_pt = visible_pts.min(axis=0), visible_pts.max(axis=0)
        now_boxes[t] = 0.6 * np.linalg.norm(max_pt - min_pt)
    human_boxes.append(now_boxes)
  return human_boxes


def compute_distances(gts, preds, human_boxes, jnt_visible_set):
  distAll = {pidx: np.array([]) for pidx in range(15)}
  for nowgt, predres, now_boxes, jnt_visible in zip(gts, preds, human_boxes, jnt_visible_set):
    for i in range(nowgt.shape[1]):
      for t in range(1, nowgt.shape[0]):
        if jnt_visible[t, i]:
          distAll[i] = np.append(distAll[i], np.linalg.norm(predres[t, i] - nowgt[t, i]) / now_boxes[t])
  return distAll


def computePCK(distAll, distThresh):
  pckAll = np.zeros(len(distAll))
  for pidx, distances in distAll.items():
    pckAll[pidx] = 100.0 * np.sum(distances <= distThresh) / len(distances)
  pck = np.mean(pckAll)
  return pck, pckAll


def fast_hist(a, b, n):
  k = (a >= 0) & (a < n)
  return np.bincount(n * a[k].astype(int) + b[k], minlength=n**2).reshape(n, n)


def compute_iou(hist):
  classes = ['background', 'hat', 'hair', 'sun-glasses', 'upper-clothes', 'dress',
           'coat', 'socks', 'pants', 'gloves', 'scarf', 'skirt', 'torso-skin',
           'face', 'right-arm', 'left-arm', 'right-leg', 'left-leg', 'right-shoe', 'left-shoe']

  num_cor_pix = np.diag(hist)  # num of correct pixels
  num_gt_pix = hist.sum(1)  # num of gt pixels
  union = num_gt_pix + hist.sum(0) - num_cor_pix
  iou_per_class = {}
  for i in range(len(classes)):
    iou_per_class[classes[i]] = num_cor_pix[i] / union[i]
  iou = num_cor_pix / (num_gt_pix + hist.sum(0) - num_cor_pix)
  iou = np.nanmean(iou)
  return iou, iou_per_class


# ============================================================================
# PART 2: ours
# ============================================================================

SPECS = {   # official settings (evaluate_davis / evaluate_jhmdb / evaluate_vip); don't change: they define the benchmark
    "davis": dict(height=480, width=880, topk=7),
    "jhmdb": dict(height=320, width=320, topk=7),
    "vip":   dict(height=448, width=880, topk=10),
}
PATCH = 16              # VideoMAE patch size: grid = size / 16
N_CONTEXT = 20          # context frames besides frame 0
TEMPERATURE = 0.7
RADIUS = 20             # search radius in cells of the backbone grid
JOINT_SIGMA = 0.5       # JHMDB: size of the drawn joint, in cells


def _rgb(path):
    with open(path, "rb") as f:
        from PIL import Image
        return np.array(Image.open(f).convert("RGB"))


def _ids(path):
    with open(path, "rb") as f:
        from PIL import Image
        return np.array(Image.open(f))


def video_ids(name: str, root: str) -> List[str]:
    """Test videos in a fixed order. JHMDB: sorted (the official code shuffles; its score does not depend on the order)."""
    if name == "davis":
        return open(os.path.join(root, "ImageSets/2017/val.txt")).read().split()
    if name == "vip":
        return open(os.path.join(root, "lists/val_videos.txt")).read().split()
    out = []
    for file in sorted(glob.glob(os.path.join(root, "splits", "*split1.txt"))):
        folder = "_".join(os.path.basename(file).split("_")[:-2])
        for line in open(file):
            if line.strip():
                video, traintest = line.split()
                if int(traintest) == 2:
                    out.append(os.path.join(folder, video.split(".")[0]))
    return sorted(out)


def load_video(name: str, root: str, vid: str) -> Dict:
    """Same arrays as the official create_*_dataset: video (T, H, W, 3) uint8 + mask (T, H, W) or pose (T, 15, 2)."""
    if name == "jhmdb":
        import scipy.io as sio
        pose = sio.loadmat(os.path.join(root, "joint_positions", vid, "joint_positions.mat"))["pos_img"] - 1
        frames = sorted(glob.glob(os.path.join(root, "Rename_Images", vid, "*.png")))
        sample = {"pose": pose.astype(np.float32).transpose(2, 1, 0)}                  # (2, 15, T) → (T, 15, 2)
    else:
        img, ann = (("JPEGImages/480p", "Annotations/480p") if name == "davis" else ("Images", "Annotations/Category_ids"))
        frames = sorted(glob.glob(os.path.join(root, img, vid, "*.jpg")))
        sample = {"mask": np.stack([_ids(f) for f in sorted(glob.glob(os.path.join(root, ann, vid, "*.png")))])}
    if not frames:
        raise FileNotFoundError(f"{name}: no frames for video {vid!r} under {root}")
    sample.update(video=np.stack([_rgb(f) for f in frames]), video_id=vid)
    return sample


def first_frames(sample: Dict, n: Optional[int]) -> Dict:
    """Cut a sample to its first n frames (None = all)."""
    return sample if n is None else {k: (v if k == "video_id" else v[:n]) for k, v in sample.items()}


@torch.no_grad()
def propagate_blocks(feats, heatmap, n_context=N_CONTEXT, temperature=TEMPERATURE, topk=7, radius=RADIUS, q_block=256,
                     device="cuda"):
    """
    label_propagation in blocks of query cells, for grids whose full affinity does not fit (120×220 needs ≈ 58 GiB).

    feats   : (T, h, w, C) unit vectors, CPU or GPU; only the current and the context frames go to the GPU
    heatmap : (h, w, K) labels of frame 0
    q_block : ↓ query cells per step → q_block · (n_context + 1) · h·w floats (0.55 GiB at 256 and 120×220); same result
              at any value. The context itself needs (n_context + 1) · h·w · C floats (2.1 GiB at 120×220, C 1024).
    → (T, h, w, K) on `device`. As in the official code: the queue starts as n_context copies of frame 0, the copy in
    front of the queue is not limited by the radius, and frame 0 is predicted too. The copies of frame 0 tie in the top-k;
    needs n_context + 1 >= topk, so that all of them carry the same label and the result does not depend on their order.
    """
    if n_context + 1 < topk:
        raise ValueError(f"n_context + 1 ({n_context + 1}) must be >= topk ({topk}): tied matches would be order-dependent")
    T, h, w, C = feats.shape
    N, K = h * w, heatmap.shape[-1]
    lab0 = heatmap.to(device).float().reshape(N, K)
    f0 = feats[0].to(device).float().reshape(N, C)
    ctx_f = f0[None].repeat(n_context + 1, 1, 1)                        # (n_context+1, N, C); slot 0 = frame 0 for good
    ctx_l = lab0[None].repeat(n_context + 1, 1, 1)                      # (n_context+1, N, K)
    gy, gx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    gy, gx = gy.reshape(-1).float(), gx.reshape(-1).float()
    preds = []
    for t in range(T):
        cur = feats[t].to(device).float().reshape(N, C)
        out = torch.empty(N, K, device=device)
        for a in range(0, N, q_block):
            b = min(a + q_block, N)
            aff = (cur[a:b] @ ctx_f.view(-1, C).T).div_(temperature).view(b - a, n_context + 1, N)
            far = ((gy[a:b, None] - gy[None]) ** 2 + (gx[a:b, None] - gx[None]) ** 2).sqrt() >= radius   # (Q, N)
            aff[:, 1:].sub_(far[:, None] * 1e10)                        # official: D = -1e10 outside the circle
            val, idx = aff.view(b - a, -1).topk(topk, dim=-1)
            out[a:b] = torch.einsum("qlk,ql->qk", ctx_l.view(-1, K)[idx], val.softmax(-1))
        slot = 1 + t % n_context                                        # overwrite the oldest entry of the queue
        ctx_f[slot], ctx_l[slot] = cur, out
        preds.append(out.view(h, w, K))
    return torch.stack(preds)


@torch.no_grad()
def propagate_fast(feats, heatmap, n_context=N_CONTEXT, temperature=TEMPERATURE, topk=7, radius=RADIUS, tile=20,
                   shortlist=None, devices=("cuda",)):
    """
    Same result as propagate_blocks, faster: query columns are shared out over `devices`, and only columns that the search
    radius can reach are compared (frame 0 stays unrestricted). One context frame at a time, so it needs less memory.

    feats     : (T, h, w, C) unit vectors, best on the CPU. Each device holds (n_context + 1) · h·w · C floats of context
                (2.1 GiB at 120×220, C 1024).
    tile      : ↓ query columns per step → tile·h × (tile + 2·radius)·h floats (≈ 0.2 GiB at 20, 120×220); same result at
                any value. Dependent: radius, grid size (factor).
    shortlist : None = exact, fp32. A number (e.g. 32): the search runs in fp16 and only the best `shortlist` cells are
                compared again in fp32. Faster on a T4, but NOT exact if more cells than that are nearly equal. Must be >= topk.
    → (T, h, w, K) on devices[0]
    """
    if n_context + 1 < topk:
        raise ValueError(f"n_context + 1 ({n_context + 1}) must be >= topk ({topk}): tied matches would be order-dependent")
    if shortlist is not None and shortlist < topk:
        raise ValueError(f"shortlist ({shortlist}) must be >= topk ({topk})")
    T, h, w, C = feats.shape
    N, K, reach = h * w, heatmap.shape[-1], int(np.ceil(radius))
    devs = [torch.device(d) for d in devices]
    flat = lambda x: x.float().transpose(0, 1).reshape(N, -1)           # (h, w, ·) → (w·h, ·): columns are contiguous
    ctx_f = [flat(feats[0].to(d))[None].repeat(n_context + 1, 1, 1) for d in devs]     # slot 0 = frame 0 for good
    ctx_l = [flat(heatmap.to(d))[None].repeat(n_context + 1, 1, 1) for d in devs]
    xs = [torch.arange(w, device=d).repeat_interleave(h).float() for d in devs]
    ys = [torch.arange(h, device=d).repeat(w).float() for d in devs]
    low = (lambda x: x.half()) if shortlist else (lambda x: x)
    k_search, preds = shortlist or topk, []
    for t in range(T):
        cur = [flat(feats[t].to(d)) for d in devs]
        parts = []
        for i, x0 in enumerate(range(0, w, tile)):
            g, x1 = i % len(devs), min(x0 + tile, w)
            a, b, lo, hi = x0 * h, x1 * h, max(0, x0 - reach) * h, min(w, x1 + reach) * h
            q, F_, L_ = cur[g][a:b], ctx_f[g], ctx_l[g]
            far = ((ys[g][a:b, None] - ys[g][None, lo:hi]) ** 2 + (xs[g][a:b, None] - xs[g][None, lo:hi]) ** 2).sqrt() >= radius
            vals, ids = [], []
            for s in range(n_context + 1):
                l, r = (0, N) if s == 0 else (lo, hi)
                aff = low(q) @ low(F_[s, l:r]).T                        # (Q, r - l)
                if s:
                    aff.masked_fill_(far, float("-inf"))
                v, j = aff.topk(min(k_search, r - l), dim=-1)
                vals.append(v), ids.append(j + l + s * N)
            val, j = torch.cat(vals, 1).topk(k_search, dim=-1)
            idx = torch.cat(ids, 1).gather(1, j)                        # (Q, k_search), cells of all context frames
            if shortlist:
                exact = torch.cat([torch.einsum("qc,qkc->qk", q[c:c + 512], F_.view(-1, C)[idx[c:c + 512]])   # ↓ 512 queries
                                   for c in range(0, len(q), 512)])     #   → 512 · shortlist · C floats (64 MiB). Dependent: shortlist
                val, j = exact.masked_fill_(val == float("-inf"), float("-inf")).topk(topk, dim=-1)
                idx = idx.gather(1, j)
            parts.append(torch.einsum("qlk,ql->qk", L_.view(-1, K)[idx], (val / temperature).softmax(-1)))
        out = torch.cat([p.to(devs[0]) for p in parts])                 # (w·h, K)
        slot = 1 + t % n_context                                        # overwrite the oldest entry of the queue
        for g, d in enumerate(devs):
            ctx_f[g][slot], ctx_l[g][slot] = cur[g], out.to(d)
        preds.append(out.view(w, h, K).transpose(0, 1))
    return torch.stack(preds)


def pose2heatmap_sigma(pose, h, w, height, width, sigma):
    """pose2heatmap with another joint size (official: 0.5 cells)."""
    coord = pose * np.array([w / width, h / height])
    heat = np.zeros((h, w, len(pose) + 1), dtype=np.float32)
    for i in range(len(pose)):
        heat[..., i + 1] = draw_labelmap_np(np.zeros((h, w)), coord[i], sigma=sigma)
    heat[..., 0] = heat.sum(axis=-1) == 0
    return heat


def evaluate(name: str, samples: Sequence[Dict], extract: Callable, factor: int = 1, blocks: bool = False,
             sigma: float = JOINT_SIGMA, device: str = "cuda", devices: Optional[Sequence[str]] = None) -> Dict:
    """
    The official evaluation loops, returning results per clip.

    extract : uint8 video at the official size (T, H, W, 3) → features (T, h, w, C) on a grid `factor` times the backbone's
    factor  : ↑ grid factor; the search radius grows with it, so it covers the same pixels (T18 Q3).
    blocks  : use propagate_fast (needed for factor > 1) instead of the official function.
    devices : GPUs for propagate_fast; None = [device].
    """
    import mediapy as media
    if factor > 1 and not blocks:
        raise ValueError("factor > 1 needs blocks=True: the official propagation would not fit on the GPU")
    spec = SPECS[name]
    H, W = spec["height"], spec["width"]
    h, w = H // PATCH * factor, W // PATCH * factor
    rows, hist = [], np.zeros((20, 20))
    gts, poses, visible = [], [], []
    for s in samples:
        H0, W0 = s["video"].shape[1:3]
        feats = extract(media.resize_video(s["video"], (H, W)))
        if tuple(feats.shape[:3]) != (len(s["video"]), h, w):
            raise RuntimeError(f"{name}/{s['video_id']}: features {tuple(feats.shape)}, expected ({len(s['video'])}, {h}, {w}, C)")
        if not torch.isfinite(feats).all():
            raise RuntimeError(f"{name}/{s['video_id']}: NaN or Inf in the features")
        feats = F.normalize(feats.float(), dim=-1)

        if name == "jhmdb":
            heat = (pose2heatmap(s["pose"][0], h, w, H0, W0) if sigma == JOINT_SIGMA
                    else pose2heatmap_sigma(s["pose"][0], h, w, H0, W0, sigma))
        else:
            heat, lbl_map = mask2heatmap(s["mask"][0], h, w, H, W)
        heat = torch.tensor(heat)
        if blocks:
            pred = propagate_fast(feats, heat, topk=spec["topk"], radius=RADIUS * factor, devices=devices or [device])
        else:
            pred = label_propagation(feats.to(device), heat.to(device), n_context=N_CONTEXT, temperature=TEMPERATURE,
                                     topk=spec["topk"], radius=RADIUS, restrict_neighborhood=True, norm_mask=False)
        del feats

        row = dict(video=s["video_id"], frames=len(s["video"]))
        if name == "jhmdb":
            xy, vis = process_pose(pred, h, w, H0, W0)
            gts.append(s["pose"]), poses.append(xy), visible.append(vis)
        else:
            lbl = process_segmentation(pred, lbl_map, H, W, H0, W0)
            if name == "vip":
                clip_hist = sum(fast_hist(s["mask"][t], lbl[t], 20) for t in range(len(lbl)))
                hist += clip_hist
                with np.errstate(invalid="ignore"):
                    row["mIoU"] = float(compute_iou(clip_hist)[0])
            else:
                n_obj = int(s["mask"].max())
                gt, res = np.eye(n_obj + 1)[s["mask"][1:-1]], np.eye(n_obj + 1)[lbl[1:-1]]     # first and last frame not scored
                row["J"] = [float(np.nanmean(db_eval_iou(gt[..., i], res[..., i], None))) for i in range(1, n_obj + 1)]
                row["F"] = [float(np.nanmean(db_eval_boundary(gt[..., i], res[..., i], None))) for i in range(1, n_obj + 1)]
        rows.append(row)

    if name == "davis":                                                                          # mean over all objects
        J, Fb = np.concatenate([r["J"] for r in rows]), np.concatenate([r["F"] for r in rows])
        summary = {"J&F-Mean": float((J + Fb).mean() / 2), "J-Mean": float(J.mean()), "F-Mean": float(Fb.mean())}
    elif name == "vip":
        with np.errstate(invalid="ignore"):
            summary = {"mIoU": float(compute_iou(hist)[0])}
    else:
        dist = compute_distances(gts, poses, compute_human_boxes(gts, visible), visible)
        summary = {f"PCK@{th}": float(computePCK(dist, th)[0]) for th in (0.1, 0.2)}
    return {"summary": summary, "clips": rows}
