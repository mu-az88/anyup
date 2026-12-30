"""Builds report.html (self-contained) for the 2026-12-30 milestone from the saved result files.

    python docs/reports/2026-12-30_milestone/build_report.py      # needs numpy, scipy; CPU, seconds

Every chart and every number in the tables marked "computed" comes from results/T23; the text around them is written by hand.
"""
import base64
import csv
import html
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
T23 = ROOT / "results" / "T23"
SCORES = T23 / "r1" / "exp3_step0"
N_BOOT, SEED = 20_000, 0                       # bootstrap over clips

R1 = ["r1_base", "r1_seed2", "r1_lr1e-4", "r1_lr4e-4", "r1_fps15", "r1_sc1"]
R2 = ["r2_lt0", "r2_tgm"]
NAME = {"native": "V-JEPA grid, no upsampling", "bilinear": "Bilinear", "anyup2d": "AnyUp 2D", "step0": "AnyUp3D before training",
        "r1_base": "base settings", "r1_seed2": "base, second seed", "r1_lr1e-4": "learning rate 1e-4",
        "r1_lr4e-4": "learning rate 4e-4", "r1_fps15": "15 fps clips", "r1_sc1": "self-consistency weight 1.0",
        "r2_lt0": "temporal loss off", "r2_tgm": "motion-size loss A′ added"}

# ── data ─────────────────────────────────────────────────────────────────────
CLIPS = json.loads((SCORES / "settings.json").read_text())["CLIPS"]


def jf(run):
    res = [json.loads((SCORES / "per_clip" / run / f"{c}.json").read_text())["res"] for c in CLIPS]
    return np.array([(np.mean(r["J_M"]) + np.mean(r["F_M"])) / 2 for r in res])


A = {m: jf(m) for m in ["native", "bilinear", "anyup2d", "step0", *R1]}
with open(T23 / "r2" / "exp3_select" / "round_summary_per_item.csv") as f:
    R2ROW = {r["run"]: r for r in csv.DictReader(f)}
JF = {**{m: v.mean() for m, v in A.items()}, **{m: float(R2ROW[m]["JF"]) for m in R2}}
for m in ("native", "bilinear", "anyup2d", "step0", "r1_sc1"):          # the two scoring sessions must agree
    assert abs(JF[m] - float(R2ROW[m]["JF"])) < 1e-9, m

rng = np.random.default_rng(SEED)


def paired(a, b):
    d = a - b
    boot = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return dict(d=d.mean(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5), up=int((d > 0).sum()),
                down=int((d < 0).sum()), p=float(wilcoxon(d).pvalue))


VAL = {}
for r in R1 + R2:
    v = json.loads((T23 / r[:2] / r / "report" / "report.json").read_text())["eval"]["val"]
    VAL[r] = {k: dict(rec=np.mean([x["rec"] for x in c]), tmp=np.mean([x["tmp"] for x in c]),
                      motion=np.median([x["motion"] for x in c if x["motion"] is not None])) for k, c in v.items()}

# ── small SVG helpers (colours are CSS variables, so both themes work) ───────
esc = html.escape
fmt = lambda v: f"{v:+.4f}".replace("-", "−")


def text(x, y, s, cls="t", anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{esc(str(s))}</text>'


def line(x1, y1, x2, y2, cls="grid"):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}"/>'


def svg(w, h, body, label):
    return (f'<div class="scroll"><svg viewBox="0 0 {w} {h}" style="min-width:{min(w, 640)}px" role="img" '
            f'aria-label="{esc(label)}">{"".join(body)}</svg></div>')


def fig_ranking():
    order = sorted(JF, key=lambda m: -JF[m])
    w, rh, x0, x1, lo, hi = 760, 30, 250, 660, .70, .78
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    h = 34 + rh * len(order) + 26
    b = [line(X(t), 24, X(t), h - 26) + text(X(t), h - 8, f"{t:.2f}", "m", "middle") for t in (.70, .72, .74, .76, .78)]
    b.append(line(X(JF["step0"]), 24, X(JF["step0"]), h - 26, "ref") + text(X(JF["step0"]), 14, "before training", "m", "middle"))
    for i, m in enumerate(order):
        y = 40 + rh * i
        c = "c2" if m == "step0" else ("c1" if m in R1 + R2 else "c0")
        b += [text(x0 - 14, y + 4.5, NAME[m], "t b" if c != "c1" else "t", "end"),
              f'<circle cx="{X(JF[m]):.1f}" cy="{y}" r="6" class="{c}"><title>{esc(NAME[m])}: J&amp;F {JF[m]:.4f}</title></circle>',
              text(w - 4, y + 4.5, f"{JF[m]:.4f}", "m", "end")]
    return svg(w, h, b, "Mean J&F of every method on 20 clips")


def fig_forest():
    rows = [(NAME[m], paired(A[m], A["step0"])) for m in sorted(R1, key=lambda m: -JF[m])]
    rows += [("mean of the six runs", paired(np.mean([A[m] for m in R1], 0), A["step0"]))]
    w, rh, x0, x1, lo, hi = 760, 34, 230, 610, -.03, .02
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    h = 34 + rh * len(rows) + 24
    b = [line(X(t), 24, X(t), h - 24) + text(X(t), h - 6, fmt(t)[:-2] if t else "0", "m", "middle") for t in (-.03, -.02, -.01, .01, .02)]
    b.append(line(X(0), 24, X(0), h - 24, "ref") + text(X(0), h - 6, "0", "m", "middle"))
    b += [text(X(0) - 8, 14, "← worse than before training", "m", "end"), text(X(0) + 8, 14, "better →", "m")]
    b.append(text(w - 4, 14, "better / worse, p", "m", "end"))
    for i, (n, s) in enumerate(rows):
        y = 44 + rh * i
        b += [text(x0 - 14, y + 4.5, n, "t b" if i == len(rows) - 1 else "t", "end"),
              line(X(s["lo"]), y, X(s["hi"]), y, "ci"),
              f'<circle cx="{X(s["d"]):.1f}" cy="{y}" r="5.5" class="c1"><title>{esc(n)}: {fmt(s["d"])} [{fmt(s["lo"])}, {fmt(s["hi"])}]</title></circle>',
              text(w - 4, y + 4.5, f'{s["up"]} / {s["down"]}, {s["p"]:.2f}', "m", "end")]
    return svg(w, h, b, "Change in J&F against the untrained model with 95 percent intervals")


def fig_clips():
    tr = np.mean([A[m] for m in R1], 0)
    a, c = A["step0"] - A["anyup2d"], tr - A["step0"]
    order = np.argsort(a)
    w, rh, top = 760, 23, 44
    h = top + rh * len(CLIPS) + 8
    b = []
    for cx, title, sub, d, cls in ((300, "AnyUp3D before training", "minus AnyUp 2D", a, "c2"), (590, "after training (mean of six)", "minus before training", c, "c1")):
        X = lambda v: cx + v / .1 * 105
        b += [text(cx, 14, title, "t b", "middle"), text(cx, 31, sub, "m", "middle"), line(cx, top - 6, cx, h - 4, "ref")]
        for i, k in enumerate(order):
            y, v = top + rh * i, d[k]
            x, ww = min(X(0), X(v)), max(abs(X(v) - cx), .8)
            b += [f'<rect x="{x:.1f}" y="{y}" width="{ww:.1f}" height="14" rx="3" class="{cls}"><title>{CLIPS[k]}: {fmt(v)}</title></rect>',
                  text(X(v) + (6 if v >= 0 else -6), y + 11.5, (f"{v:+.3f}" if abs(v) >= .0005 else "0.000").replace("-", "−"), "m", "start" if v >= 0 else "end")]
    b += [text(138, top + rh * i + 11.5, CLIPS[k], "t", "end") for i, k in enumerate(order)]
    return svg(w, h, b, "Per-clip differences in J&F"), a, c


def fig_curves():
    runs = [("r1_sc1", "c1", "temporal loss on"), ("r2_lt0", "c2", "temporal loss off"), ("r2_tgm", "c3", "A′ added")]
    steps = [0, 750, 1000, 1500, 1750, 2250, 2500, 3000]
    w, h, b = 760, 290, []
    for px, key, title, lo, hi, ticks in ((52, "rec", "Reconstruction loss (lower is better)", .24, .264, (.24, .25, .26)),
                                          (432, "motion", "Motion, teacher = 1 (median clip)", 0, .8, (0, .2, .4, .6, .8))):
        X, Y = (lambda s: px + s / 3000 * 300), (lambda v: 250 - (v - lo) / (hi - lo) * 200)
        b.append(text(px - 4, 18, title, "t b"))
        b += [line(px, Y(t), px + 300, Y(t)) + text(px - 8, Y(t) + 4, f"{t:g}", "m", "end") for t in ticks]
        b += [text(X(s), 270, s, "m", "middle") for s in (0, 1000, 2000, 3000)]
        for r, c, n in runs:
            pts = [(X(s), Y(VAL[r]["init" if s == 0 else str(s)][key]), VAL[r]["init" if s == 0 else str(s)][key], s) for s in steps]
            b.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, *_ in pts)}" class="l {c}l"/>')
            b += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="{c}"><title>{esc(n)}, step {s}: {v:.4f}</title></circle>' for x, y, v, s in pts]
    b.append(text(202, 287, "training step", "m", "middle") + text(582, 287, "training step", "m", "middle"))
    key = '<p class="key">' + "".join(f'<span><i class="{c}b"></i>{esc(n)}</span>' for _, c, n in runs) + "</p>"
    return key + svg(w, h, b, "Reconstruction loss and motion during training")


def fig_scatter():
    runs = [r for r in R1 + R2 if r != "r1_fps15"]                 # fps15 was validated on 15 fps clips: rec not comparable
    pts = [(VAL[r]["3000"]["rec"], JF[r], NAME[r], "c1") for r in runs] + [(VAL["r1_base"]["init"]["rec"], JF["step0"], NAME["step0"], "c2")]
    w, h = 760, 330
    X, Y = (lambda v: 70 + (v - .238) / .026 * 640), (lambda v: 280 - (v - .752) / .020 * 245)
    b = [line(70, Y(t), 710, Y(t)) + text(60, Y(t) + 4, f"{t:.3f}", "m", "end") for t in (.755, .760, .765, .770)]
    b += [text(X(t), 300, f"{t:.3f}", "m", "middle") for t in (.240, .245, .250, .255, .260)]
    b += [text(390, 322, "← better · reconstruction loss · worse →", "m", "middle"), text(70, 16, "Exp 3 J&F (higher is better)", "t b")]
    off = {NAME[k]: v for k, v in {"r1_lr4e-4": (22, -12, "end"), "r1_base": (-11, 9, "end"), "r1_seed2": (11, 5, "start"),
                                   "r1_lr1e-4": (11, 9, "start"), "r2_lt0": (4, -11, "start"), "r2_tgm": (11, 9, "start")}.items()}
    for x, y, n, c in pts:
        dx, dy, an = off.get(n, (11, 4, "start"))
        if n == NAME["step0"]:
            dx, dy, an = -11, 4, "end"
        b += [f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="6" class="{c}"><title>{esc(n)}: rec {x:.4f}, J&amp;F {y:.4f}</title></circle>',
              text(X(x) + dx, Y(y) + dy, n, "m", an)]
    rho = spearmanr([VAL[r]["3000"]["rec"] for r in runs], [JF[r] for r in runs])
    return svg(w, h, b, "Reconstruction loss against Exp 3 score"), rho


def table_all():
    rows = []
    for m in sorted(JF, key=lambda m: -JF[m]):
        v = VAL[m]["3000"] if m in VAL else VAL["r1_base"][{"step0": "init", "bilinear": "bilinear"}[m]] if m in ("step0", "bilinear") else None
        star = "*" if m == "r1_fps15" else ""
        t = [f"{v['rec']:.4f}{star}", f"{v['tmp']:.4f}{star}", f"{v['motion']:.2f}{star}"] if v else ["–"] * 3
        s = paired(A[m], A["step0"]) if m in A and m != "step0" else None
        d = [fmt(JF[m] - JF["step0"]) if m != "step0" else "–", f"{s['up']} / {s['down']}" if s else "–", f"{s['p']:.3f}" if s else "–"]
        rows.append(f'<tr><td class="name">{esc(NAME[m])}{f"<br><code>{m}</code>" if m in VAL else ""}</td><td><b>{JF[m]:.4f}</b></td>'
                    + "".join(f"<td>{x}</td>" for x in d + t) + "</tr>")
    return "".join(rows)


def table_clips():
    ms = ["native", "bilinear", "anyup2d", "step0", *R1]
    head = "".join(f"<th>{x}</th>" for x in ["native", "bilinear", "AnyUp 2D", "step 0", *[m[3:] for m in R1]])
    body = "".join(f'<tr><td class="name">{c}</td>' + "".join(f"<td>{A[m][i]:.3f}</td>" for m in ms) + "</tr>" for i, c in enumerate(CLIPS))
    return f"<thead><tr><th class='name'>clip</th>{head}</tr></thead><tbody>{body}</tbody>"


if __name__ == "__main__":
    clip_fig, before, change = fig_clips()
    sc_fig, rho = fig_scatter()
    lose = np.argsort(before)[:5]                                    # five clips where the untrained 3D model is furthest below 2D
    rest = [i for i in range(len(CLIPS)) if i not in lose]
    img = base64.b64encode((T23 / "r1" / "r1_sc1" / "report" / "3_features.png").read_bytes()).decode()
    facts = dict(RANKING=fig_ranking(), FOREST=fig_forest(), CLIPS=clip_fig, CURVES=fig_curves(), SCATTER=sc_fig, TABLE=table_all(),
                 CLIPTABLE=table_clips(), FEATURES=f"data:image/png;base64,{img}", RHO=f"{rho.statistic:.2f}".replace("-", "−"), RHOP=f"{rho.pvalue:.2f}",
                 LOSE=fmt(change[lose].mean())[:-1], REST=fmt(change[rest].mean())[:-1], NUP=str(int((before > 0).sum())))
    page = (HERE / "template.html").read_text()
    for k, v in facts.items():
        assert "{{" + k + "}}" in page, f"template lacks {k}"
        page = page.replace("{{" + k + "}}", v)
    assert "{{" not in page, "unfilled field in template.html"
    (HERE / "report.html").write_text(page)
    print({k: v for k, v in facts.items() if len(v) < 20}, f"{len(page) / 1024:.0f} KB")
    for m in ("anyup2d", "step0", "r1_sc1"):
        print(m, "vs native", paired(A[m], A["native"]))
