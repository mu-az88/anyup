"""T15: after-training report for the crop-as-target runs. Answers "is the training working, keep it or not?"

1. Curves from the logs (CPU): every loss term per step, loss shares, grad norm, speed, memory.
2. Tests of the saved checkpoints on fixed clips (val, and some train clips to see overfitting), against two
   references: `init` = the AnyUp 2D weights the run started from, `bilinear` = the input features enlarged.
     rec      the training reconstruction loss per clip (↓)        cos  cosine to the teacher's crop features (↑)
     tmp      temporal dynamics loss (↓)                           motion  |change over time| / teacher's (1 = same,
                                                                           < 1 frozen, > 1 flickers)
     tgm_mag / tgm_abs / tgm_signed   T08 free test: A' (amount of change vs the teacher, the training term
              when lambda_tgm_mag > 0), A (per channel, sign ignored), C (signed L1) on the change over time (↓)
     sc_err   1 − cos between the outputs for the normal and the AnyUp-2D-augmented guide (↓ = robust)
     rec_wrong_guide  rec with another clip's frames as guide: must be worse, or the model ignores the image
3. Pictures: teacher / bilinear / init / trained features in the same colours, and error maps.
4. A list of checks (PASS / LOOK / FAIL) and one overall line. The limits are rules of thumb, not tuned.

`make_report(run_dir)` writes <run>/report/*.png, report.md, report.json. Script: training/crop_report.py.
The loss floor is not 0: a crop's teacher features see only the crop, the student's input sees the whole view.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from anyup.data.training import crop_step as cs
from anyup.data.training import crop_train as ct
from anyup.data.training.temporal_dynamics_loss import temporal_dynamics_loss
from anyup.data.training.tgm_loss import tgm_abs, tgm_mag_loss, tgm_signed
from anyup.model import AnyUp

REPO = Path(__file__).resolve().parents[3]
TERMS = ("rec", "inp", "sc", "temporal", "tgm_mag")   # a term missing from older logs counts as 0 (plot_curves)
MODULES = ("image_encoder", "query_encoder", "key_encoder", "key_features_encoder", "aggregation", "cross_decode")


# ── logs ──────────────────────────────────────────────────────────────────────────────────────────────
def _read_csv(path) -> List[Dict]:
    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return v if v else None
    with open(path) as f:
        return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def read_logs(run_dir) -> Dict:
    """{"steps": per-step rows (or the 1-in-log_every monitor rows for runs without steps.csv), "val", "monitor"}"""
    logs = Path(run_dir) / "logs"
    hist = _read_csv(logs / "monitor_history.csv") if (logs / "monitor_history.csv").exists() else []
    mon, val = [r for r in hist if r["kind"] == "train"], [r for r in hist if r["kind"] == "val"]
    if (logs / "steps.csv").exists():
        steps = list({int(r["step"]): r for r in _read_csv(logs / "steps.csv")}.values())   # redone steps: last wins
    else:
        steps = [dict(step=r["step"], total=r["loss_total"], rec=r["loss_rec"], inp=r["loss_inp"], sc=r["loss_aug"],
                      temporal=r["loss_temporal"], lambda_temporal=None, grad_norm=r["grad_norm"], lr=r["lr"],
                      s_step=r["s_per_step"], data_wait=None) for r in mon]
    return dict(steps=sorted(steps, key=lambda r: r["step"]), val=val, monitor=mon)


def smooth(y, n):
    """Running mean over the last n points (shorter at the start)."""
    c = np.cumsum(np.insert(np.asarray(y, float), 0, 0.0))
    i = np.arange(1, len(y) + 1)
    j = np.maximum(0, i - n)
    return (c[i] - c[j]) / (i - j)


def _fig(rows, cols, w=5.2, h=3.6):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    f = Figure(figsize=(w * cols, h * rows), dpi=90)
    FigureCanvasAgg(f)
    return f, np.atleast_1d(f.subplots(rows, cols, squeeze=False)).ravel()


def plot_curves(logs, cfg, path):
    st = logs["steps"]
    x = [r["step"] for r in st]
    n = max(1, len(st) // 30)
    fig, ax = _fig(3, 3)
    col = lambda k: [r[k] if r.get(k) is not None else math.nan for r in st]
    for a, k, name in ((ax[0], "rec", "reconstruction (main loss) ↓"), (ax[1], "inp", "input consistency × λ ↓"),
                       (ax[2], "sc", "self-consistency × λ ↓")):
        a.plot(x, col(k), lw=.5, alpha=.35)
        a.plot(x, smooth(col(k), n), lw=2, label=f"mean of last {n}")
        a.set_title(f"train: {name}")
        a.legend(fontsize=7)
    lam = [cfg.lambdas(int(s))["temporal"] for s in x]
    raw = [t / l if l > 0 else math.nan for t, l in zip(col("temporal"), lam)]
    ok = [i for i, v in enumerate(raw) if math.isfinite(v)]
    if ok:
        ax[3].plot([x[i] for i in ok], [raw[i] for i in ok], lw=.5, alpha=.35)
        ax[3].plot([x[i] for i in ok], smooth([raw[i] for i in ok], n), lw=2)
    ax[3].set_title("train: temporal, warm-up weight removed ↓")
    if logs["val"]:
        ax[4].plot([r["step"] for r in logs["val"]], [r["val_loss"] for r in logs["val"]], "o-")
    ax[4].set_title("validation rec during training ↓")
    share = np.array([[abs(v) if math.isfinite(v) else 0 for v in smooth(col(k), n)] for k in TERMS])
    ax[5].stackplot(x, 100 * share / np.maximum(share.sum(0), 1e-12), labels=TERMS)
    ax[5].set_title("share of each term in the total loss (%)")
    ax[5].legend(fontsize=7, loc="lower left")
    ax[6].plot(x, col("grad_norm"), lw=.5, alpha=.5)
    ax[6].plot(x, smooth(col("grad_norm"), n), lw=2)
    ax[6].axhline(cfg.grad_clip, color="r", ls="--", lw=1, label=f"clip {cfg.grad_clip}")
    ax[6].set_yscale("log")
    ax[6].legend(fontsize=7)
    ax[6].set_title("gradient norm before clipping")
    ax[7].plot(x, col("s_step"), lw=.8, label="s / step")
    ax[7].plot(x, col("data_wait"), lw=.8, label="data wait s")
    ax[7].legend(fontsize=7)
    ax[7].set_title("speed")
    ax[8].plot(x, col("lr"))
    ax[8].set_title("learning rate")
    for a in ax:
        a.grid(alpha=.3)
        a.set_xlabel("step")
    fig.suptitle("1 · Training curves (thin = single steps, noisy; thick = running mean)")
    fig.tight_layout()
    fig.savefig(path)


# ── checkpoints on fixed clips ────────────────────────────────────────────────────────────────────────
def checkpoints(run_dir, max_n=7) -> Dict[int, Path]:
    """{step: path}, at most max_n, evenly spread, always with the last one."""
    ps = {int(p.stem.split("step")[1]): p for p in (Path(run_dir) / "checkpoints").glob("anyup3d_step*.pth")}
    s = sorted(ps)
    if len(s) > max_n:
        s = sorted({s[round(i)] for i in np.linspace((len(s) - 1) / max_n, len(s) - 1, max_n)})
    return {k: ps[k] for k in s}


def _init_path(cfg):
    p = cfg.model_ckpt_2d
    if p and not Path(p).exists():
        p = str(REPO / "weights" / Path(p).name)       # cfg.json holds the path of the machine that trained
    return p


@torch.no_grad()
def collect_clips(cfg, teacher, names, n, device, amp, seed_off=12345) -> List[Dict]:
    """Teacher features, crops' targets and guides of the first n clips (one chunk per video, center view, window
    at frame 0, seeded crops), kept on the CPU in half precision (≈ 4 MB per clip)."""
    from dataclasses import replace
    gen = torch.Generator().manual_seed(cfg.seed + seed_off)
    aug = cs.build_guide_augment(cfg.aug_strength)
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in (cs.IMAGENET_MEAN, cs.IMAGENET_STD))
    out = []
    for i, b in enumerate(ct._loader(replace(cfg, val_first_chunk_only=True), names[:n], False, 0, 0, 1)):
        if b["video"] is None:
            continue
        view = b["video"].to(device)                                              # (1, 16, 3, S, S)
        offs = cs.sample_offsets(cfg.K, 1, cfg.grid, cfg.r, gen)                  # (K, 1, 2)
        t_tok = cfg.T // teacher.tubelet
        with torch.autocast(device.type, dtype=amp, enabled=amp != torch.float32):
            feats = teacher(cs.resize_frames(view, cfg.teacher_px))[:, :, :t_tok]   # (1, C, t, g, g)
            gts = torch.cat([teacher(cs.cut_crops(view, o, cfg.teacher_px))[:, :, :t_tok] for o in offs])   # (K, C, t, g, g)
        frames = b["video"][0, :cfg.T]                                            # (T, 3, S, S)
        guide = cs.resize_frames(frames[None], cfg.guide)[0]
        torch.manual_seed(cfg.seed + seed_off + i)                                 # the same augmentation for every model
        guide_aug = cs.augment_guide_frames(frames * std + mean, aug, cfg.guide)
        out.append(dict(name=b["name"][0], feats=feats.half().cpu(), gts=gts.half().cpu(), offs=offs,
                        guide=guide.permute(1, 0, 2, 3)[None].half(), aug=guide_aug.permute(1, 0, 2, 3)[None].half()))
    return out


def _metrics(pred, clip, cfg, device) -> Dict[str, float]:
    """pred (1, C, t, G, G) float32 vs the K crop targets."""
    gts = clip["gts"].to(device).float()
    ps = torch.cat([cs.slice_pred(pred, o, cfg.grid) for o in clip["offs"]])       # (K, C, t, g, g)
    rec = sum(cs.cosine_mse_3d(p[None], g[None]) for p, g in zip(ps, gts)) / len(gts)
    m = dict(rec=float(rec), cos=float(F.cosine_similarity(ps, gts, dim=1).mean()))
    if ps.shape[2] > 1:
        m["tmp"] = float(temporal_dynamics_loss(ps, gts))
        d = lambda v: (F.normalize(v, dim=1)[:, :, 1:] - F.normalize(v, dim=1)[:, :, :-1]).norm(dim=1).mean()
        m["motion"] = float(d(ps) / d(gts).clamp_min(1e-8))
        m.update(tgm_mag=float(tgm_mag_loss(ps, gts)), tgm_abs=float(tgm_abs(ps, gts)),   # T08 free test (Q2)
                 tgm_signed=float(tgm_signed(ps, gts)))
    return m


def _bilinear(feats, G):
    C, t, g = feats.shape[1], feats.shape[2], feats.shape[3]
    x = F.interpolate(feats[0].permute(1, 0, 2, 3), size=(G, G), mode="bilinear", align_corners=False)
    return x.permute(1, 0, 2, 3)[None]                                             # (1, C, t, G, G)


@torch.no_grad()
def evaluate(model, clips, cfg, device, amp, extra=False) -> List[Dict]:
    """One dict of metrics per clip. model None = bilinear. extra: also the augmented-guide and wrong-guide tests."""
    G = (cfg.grid * cfg.r,) * 2
    rows = []
    for i, c in enumerate(clips):
        f = c["feats"].to(device).float()

        def run(guide):
            if model is None:
                return _bilinear(f, G[0])
            with torch.autocast(device.type, dtype=amp, enabled=amp != torch.float32):
                return model(guide.to(device).float(), f, output_size=G).float()
        pred = run(c["guide"])
        row = dict(_metrics(pred, c, cfg, device), name=c["name"])
        if extra and model is not None:
            row["sc_err"] = float(1 - F.cosine_similarity(pred, run(c["aug"]), dim=1).mean())
            if len(clips) > 1:
                row["rec_wrong_guide"] = _metrics(run(clips[(i + 1) % len(clips)]["guide"]), c, cfg, device)["rec"]
        rows.append(row)
    return rows


def _mean(rows, k):
    v = [r[k] for r in rows if k in r]
    return float(np.mean(v)) if v else None


def weight_change(init_sd, sd) -> Dict[str, float]:
    """Relative change ‖w − w0‖ / ‖w0‖ per module (0 = it did not train)."""
    out = {}
    for m in MODULES:
        ks = [k for k in sd if k.startswith(m + ".") and sd[k].is_floating_point() and "out_proj" not in k]
        if ks:
            num = sum(float((sd[k].float() - init_sd[k].float()).pow(2).sum()) for k in ks)
            out[m] = math.sqrt(num / max(sum(float(init_sd[k].float().pow(2).sum()) for k in ks), 1e-12))
    return out


def plot_eval(ev, path):
    """ev: {"val": {model: rows}, "train": {...}, "steps": [...], "weights": {...}}"""
    fig, ax = _fig(2, 3)
    steps = ev["steps"]
    xs = [0] + steps
    keys = ["init"] + [str(s) for s in steps]
    for a, k, t in ((ax[0], "rec", "reconstruction loss ↓"), (ax[1], "cos", "cosine to teacher ↑"),
                    (ax[2], "tmp", "temporal loss ↓"), (ax[3], "motion", "motion vs teacher (1 = same)")):
        for split, c in (("val", "C0"), ("train", "C1")):
            if ev[split]:
                a.plot(xs, [_mean(ev[split][m], k) if _mean(ev[split][m], k) is not None else math.nan for m in keys],
                       "o-", color=c, label=f"{split} clips")
        b = _mean(ev["val"]["bilinear"], k)
        if b is not None:
            a.axhline(b, color="gray", ls="--", label="bilinear (val)")
        if k == "motion":
            a.axhline(1, color="k", lw=.8)
        a.set_title(t)
        a.set_xlabel("step (0 = AnyUp 2D init)")
        a.legend(fontsize=7)
        a.grid(alpha=.3)
    i, l = ([r["rec"] for r in ev["val"][m]] for m in ("init", keys[-1]))
    ax[4].scatter(i, l, s=12)
    lim = [min(i + l) * .95, max(i + l) * 1.05]
    ax[4].plot(lim, lim, "k--", lw=.8)
    ax[4].set_title("each val clip: below the line = improved")
    ax[4].set_xlabel("rec, before training")
    ax[4].set_ylabel("rec, after training")
    ax[4].grid(alpha=.3)
    w = ev["weights"]
    ax[5].barh(list(w), [100 * v for v in w.values()])
    ax[5].set_title("how far each part moved from its start (%)")
    fig.suptitle("2 · Checkpoints tested on the same fixed clips")
    fig.tight_layout()
    fig.savefig(path)


@torch.no_grad()
def plot_features(models, clips, cfg, device, amp, path, n=4):
    """Per clip (crop 0, first tubelet): image, teacher target, bilinear, init, trained in one PCA colour space
    fitted on the target, then error maps 1 − cos on one shared scale."""
    n = min(n, len(clips))
    pick = [clips[round(i)] for i in np.linspace(0, len(clips) - 1, n)]
    names = list(models)
    fig, ax = _fig(n, 2 + 2 * len(names), 2.1, 2.2)
    G = cfg.grid * cfg.r
    for r, c in enumerate(pick):
        f, o = c["feats"].to(device).float(), c["offs"][0]
        gt = c["gts"][0, :, 0].float()                                             # (C, g, g)
        preds = {}
        for m, net in models.items():
            if net is None:
                p = _bilinear(f, G)
            else:
                with torch.autocast(device.type, dtype=amp, enabled=amp != torch.float32):
                    p = net(c["guide"].to(device).float(), f, output_size=(G, G))
            preds[m] = cs.slice_pred(p.float(), o, cfg.grid)[0, :, 0].cpu()
        flat = gt.flatten(1).T
        mu = flat.mean(0)
        V = torch.linalg.svd(flat - mu, full_matrices=False)[2][:3]
        lo, hi = ((flat - mu) @ V.T).min(0).values, ((flat - mu) @ V.T).max(0).values
        rgb = lambda t: (((t.flatten(1).T - mu) @ V.T - lo) / (hi - lo + 1e-8)).clamp(0, 1).view(cfg.grid, cfg.grid, 3).numpy()
        img = c["guide"][0, :, 0].float() * torch.tensor(cs.IMAGENET_STD).view(3, 1, 1) + torch.tensor(cs.IMAGENET_MEAN).view(3, 1, 1)
        y, x = (int(v) * cfg.guide // G for v in o[0])
        s = cfg.guide // cfg.r
        err = {m: (1 - F.cosine_similarity(p, gt, dim=0)).numpy() for m, p in preds.items()}
        vmax = max(float(e.max()) for e in err.values())
        row = ax[r * (2 + 2 * len(names)):]
        row[0].imshow(img[:, y:y + s, x:x + s].permute(1, 2, 0).clamp(0, 1).numpy())
        row[1].imshow(rgb(gt))
        for j, m in enumerate(names):
            row[2 + j].imshow(rgb(preds[m]))
            row[2 + len(names) + j].imshow(err[m], vmin=0, vmax=vmax, cmap="inferno")
            row[2 + len(names) + j].set_xlabel(f"{err[m].mean():.3f}", fontsize=8)
        row[0].set_ylabel(c["name"], fontsize=8)
        if r == 0:
            for a, t in zip(row, ["image crop", "teacher (target)"] + names + [f"error: {m}" for m in names]):
                a.set_title(t, fontsize=8)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("3 · Features (same colours = same features; closer to 'teacher' is better) and errors (darker is better)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path)


# ── checks ────────────────────────────────────────────────────────────────────────────────────────────
def run_checks(logs, cfg, ev=None) -> List[Dict]:
    out = []

    def add(name, status, text):
        out.append(dict(check=name, status=status, text=text))
    st = logs["steps"]
    last = int(st[-1]["step"]) + 1 if st else 0
    reached = last >= cfg.stop_at_step - cfg.log_every
    add("run finished", "PASS" if reached else "FAIL", f"about {last} of {cfg.stop_at_step} steps in the log")
    bad = [r["step"] for r in st if not all(math.isfinite(r[k]) for k in ("total", "grad_norm") if r.get(k) is not None)]
    add("no NaN / infinite values", "PASS" if not bad else "FAIL", f"{len(bad)} bad steps")
    n = max(1, len(st) // 5)
    if len(st) >= 10:
        a, b = (float(np.mean([r["rec"] for r in s])) for s in (st[:n], st[-n:]))
        add("train rec goes down", "PASS" if b < a * .99 else "LOOK",
            f"first fifth {a:.4f} → last fifth {b:.4f} ({100 * (b / a - 1):+.1f} %)")
        gn = [r["grad_norm"] for r in st if r.get("grad_norm") is not None]
        clip = float(np.mean([g > cfg.grad_clip for g in gn])) if gn else 0
        add("gradients rarely clipped", "PASS" if clip < .5 else "LOOK", f"{100 * clip:.0f} % of steps clipped")
        tail = st[-n:]
        tot = sum(abs(r.get(k) or 0) for r in tail for k in TERMS)   # .get: older logs have no tgm_mag (T08)
        sh = {k: 100 * sum(abs(r.get(k) or 0) for r in tail) / max(tot, 1e-12) for k in TERMS}
        weak = [k for k, v in sh.items() if v < 1 and cfg.lambdas(10 ** 9)[k] > 0]
        add("every loss term matters (≥ 1 %)", "PASS" if not weak else "LOOK",
            ", ".join(f"{k} {v:.1f} %" for k, v in sh.items()) + (f"; almost no effect: {weak}" if weak else ""))
        dw = [r["data_wait"] for r in st[5:] if r.get("data_wait") is not None]
        if dw:
            ss = float(np.mean([r["s_step"] for r in st[5:]]))
            add("not waiting for data", "PASS" if np.mean(dw) < .1 * ss else "LOOK",
                f"mean wait {np.mean(dw):.2f} s vs {ss:.2f} s per step")
    if ev:
        V, fin = ev["val"], str(ev["steps"][-1])
        m = lambda mod, k: _mean(V[mod], k)
        pct = lambda new, old: f"{old:.4f} → {new:.4f} ({100 * (new / max(old, 1e-12) - 1):+.1f} %)"
        wins = float(np.mean([x["rec"] < y["rec"] for x, y in zip(V[fin], V["init"])]))
        d = m(fin, "rec") / m("init", "rec") - 1
        add("better than before training (val)", "PASS" if d < -.01 and wins > .6 else "LOOK" if d < 0 else "FAIL",
            f"rec {pct(m(fin, 'rec'), m('init', 'rec'))}; {100 * wins:.0f} % of clips improved")
        wb = float(np.mean([x["rec"] < y["rec"] for x, y in zip(V[fin], V["bilinear"])]))
        add("better than bilinear (val)", "PASS" if m(fin, "rec") < m("bilinear", "rec") else "FAIL",
            f"rec bilinear {m('bilinear', 'rec'):.4f}, trained {m(fin, 'rec'):.4f}; {100 * wb:.0f} % of clips")
        if len(ev["steps"]) >= 3:
            r = {s: m(str(s), "rec") for s in ev["steps"]}
            best = min(r, key=r.get)
            prev = r[ev["steps"][-3]]
            rise = r[ev["steps"][-1]] / r[best] - 1
            msg = "still improving: longer training should help" if r[ev["steps"][-1]] < prev * .995 else "flat at the end"
            add("no late damage (val)", "PASS" if rise < .02 else "LOOK",
                f"best at step {best}, last is {100 * rise:+.1f} % from it; {msg}")
        if ev["train"]:
            g = {k: _mean(ev[k][fin], "rec") / _mean(ev[k]["init"], "rec") - 1 for k in ("val", "train")}
            add("no overfitting", "PASS" if g["val"] - g["train"] < .05 else "LOOK",
                f"rec change: train clips {100 * g['train']:+.1f} %, val clips {100 * g['val']:+.1f} %")
        if m(fin, "tmp") is not None:
            add("temporal loss better (val)", "PASS" if m(fin, "tmp") < m("init", "tmp") else "FAIL",
                pct(m(fin, "tmp"), m("init", "tmp")))
            mo = m(fin, "motion")
            add("not frozen, not flickering", "PASS" if .7 < mo < 1.3 else "LOOK",
                f"change over time is {mo:.2f}× the teacher's (before training {m('init', 'motion'):.2f}×)")
        if m(fin, "rec_wrong_guide") is not None:
            w = m(fin, "rec_wrong_guide") / m(fin, "rec") - 1
            add("uses the image", "PASS" if w > .02 else "LOOK", f"rec is {100 * w:+.1f} % with another video's frames")
            add("robust to image changes", "PASS" if m(fin, "sc_err") <= m("init", "sc_err") * 1.1 else "LOOK",
                f"output change under colour / blur / JPEG: {m('init', 'sc_err'):.4f} → {m(fin, 'sc_err'):.4f}")
        still = [k for k, v in ev["weights"].items() if v < 1e-4]
        add("every part of the model trained", "PASS" if not still else "LOOK",
            ", ".join(f"{k} {100 * v:.1f} %" for k, v in ev["weights"].items()))
    return out


CRITICAL = ("run finished", "no NaN / infinite values", "better than before training (val)", "better than bilinear (val)",
            "temporal loss better (val)")


def overall(checks, tested) -> str:
    fail = [c["check"] for c in checks if c["status"] == "FAIL"]
    look = [c["check"] for c in checks if c["status"] == "LOOK"]
    if fail:
        return f"DO NOT CONTINUE AS IS: failed: {', '.join(fail)}"
    if not tested:
        return "CURVES ONLY: no checkpoint was tested, so this cannot say whether the model got better"
    crit = [c for c in look if c in CRITICAL]
    if crit:
        return f"UNCLEAR: too weak to call: {', '.join(crit)}"
    return "WORKING: keep this setup" + (f"; look at: {', '.join(look)}" if look else "")


# ── everything ────────────────────────────────────────────────────────────────────────────────────────
def make_report(run_dir, out_dir=None, data_root=None, device=None, teacher=None, n_val=100, n_train=50,
                test_models=True, log=print) -> Dict:
    """GPU memory: one clip at a time, no gradients, so below the validation that ran during training."""
    run_dir = Path(run_dir)
    out = Path(out_dir or run_dir / "report")
    out.mkdir(parents=True, exist_ok=True)
    cfg = ct.CropTrainConfig(**json.loads((run_dir / "cfg.json").read_text()))
    if data_root:
        cfg.data_root = str(data_root)
    logs = read_logs(run_dir)
    plot_curves(logs, cfg, out / "1_curves.png")
    log("[report] curves done")
    ev, cks = None, checkpoints(run_dir)
    if test_models and cks:
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        amp = torch.bfloat16 if cfg.amp == "bf16" else torch.float32
        teacher = (teacher or cs.Teacher.from_pretrained(cfg.teacher_model, device)).to(device).set_grid(cfg.grid)
        split = ct._split_names(cfg, None)
        clips = {"val": collect_clips(cfg, teacher, split["val"], n_val, device, amp),
                 "train": collect_clips(cfg, teacher, split["train"], n_train, device, amp) if n_train else []}
        log(f"[report] test clips: {len(clips['val'])} val, {len(clips['train'])} train")

        def net(sd=None):
            torch.manual_seed(cfg.seed)                                            # as run(): also right for a random init
            a = AnyUp(**cs.MODEL_KWARGS)
            if sd is None:
                ct.load_init(a, _init_path(cfg), lambda *x: None)
            else:
                a.load_state_dict(sd, strict=True)
            return a.to(device).eval()
        steps = sorted(cks)
        ev = {"val": {}, "train": {}, "steps": steps}
        first = net()
        init_sd = {k: v.detach().cpu().clone() for k, v in first.state_dict().items()}
        for name in ["bilinear", "init"] + [str(s) for s in steps]:
            if name == "bilinear":
                a = None
            elif name == "init":
                a = first
            else:
                sd = torch.load(cks[int(name)], map_location="cpu", weights_only=True)["anyup"]
                a = net(sd)
            for sp in ("val", "train"):
                if clips[sp]:
                    ev[sp][name] = evaluate(a, clips[sp], cfg, device, amp, extra=name in ("init", str(steps[-1])))
            log(f"[report] {name}: val rec {_mean(ev['val'][name], 'rec'):.4f} cos {_mean(ev['val'][name], 'cos'):.4f}")
        ev["weights"] = weight_change(init_sd, sd)
        plot_eval(ev, out / "2_checkpoints.png")
        plot_features({"bilinear": None, "before": first, "trained": a}, clips["val"], cfg, device, amp,
                      out / "3_features.png")
    checks = run_checks(logs, cfg, ev)
    verdict = overall(checks, ev is not None)
    md = [f"# Training report: {cfg.run_name}", "", f"**{verdict}**", "", "| | check | result |", "|---|---|---|"]
    md += [f"| {c['status']} | {c['check']} | {c['text']} |" for c in checks]
    if ev:
        ks = ("rec", "cos", "tmp", "motion", "tgm_mag", "tgm_abs", "tgm_signed")
        md += ["", "Means over the val clips:", "", "| model | " + " | ".join(ks) + " |", "|---" * (len(ks) + 1) + "|"]
        md += [f"| {m} | " + " | ".join("–" if _mean(r, k) is None else f"{_mean(r, k):.4f}" for k in ks) + " |"
               for m, r in ev["val"].items()]
    md += ["", "Limits are rules of thumb. FAIL = stop and find out why; LOOK = check the graph before deciding."]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")   # Windows default codepage fails on "→"
    (out / "report.json").write_text(json.dumps(dict(verdict=verdict, checks=checks, eval=ev), indent=1), encoding="utf-8")
    log("\n".join(md))
    return dict(verdict=verdict, checks=checks, eval=ev)
