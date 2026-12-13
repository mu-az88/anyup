"""Draws the two summary graphs of ../REPORT.md from the saved run files (needs only matplotlib).
   python make_figures.py"""
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "t15_check_01"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COL = {"bilinear": "#257de0", "init": "#f47230", "3000": "#00b894"}
NAME = {"bilinear": "Bilinear", "init": "Before training", "3000": "Trained (step 3000)"}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})

val = json.loads((RUN / "report/report.json").read_text())["eval"]["val"]
m = lambda model, k: mean(r[k] for r in val[model])

# A: the three models on the 100 fixed val clips
fig, axes = plt.subplots(1, 3, figsize=(12, 2.9), sharey=True)
for a, (k, title, fmt) in zip(axes, [("rec", "Reconstruction loss (lower is better)", "{:.4f}"),
                                     ("tmp", "Temporal loss (lower is better)", "{:.4f}"),
                                     ("motion", "Motion vs teacher (1 = same)", "{:.2f}")]):
    v = [m(n, k) for n in COL]
    a.barh([NAME[n] for n in COL], v, color=list(COL.values()), height=.55)
    for i, x in enumerate(v):
        a.text(x + max(v) * .02, i, fmt.format(x), va="center", fontweight="bold")
    a.set_xlim(0, max(v) * 1.2 if k != "motion" else 1.12)
    if k == "motion":
        a.axvline(1, color=MUTED, lw=1, ls="--")
        a.text(.98, 1.5, "teacher = 1", ha="right", va="center", color=MUTED, fontsize=9)
    a.set_title(title, fontsize=10.5, loc="left")
    a.tick_params(length=0)
    a.xaxis.set_major_locator(plt.MaxNLocator(5))
    a.grid(axis="x", color=GRID, lw=.7)
    a.set_axisbelow(True)
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig(HERE / "summary.png", dpi=150)

# B: when the changes happened
rows = list(csv.DictReader(open(RUN / "logs/steps.csv")))
steps = [0] + sorted(int(k) for k in val if k.isdigit())
keys = ["init"] + [str(s) for s in steps[1:]]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
axes[0].plot([int(r["step"]) for r in rows], [float(r["lambda_temporal"]) for r in rows], color=COL["bilinear"], lw=2)
axes[0].set_title("Weight of the temporal loss", fontsize=10.5, loc="left")
axes[0].set_ylim(0, .24)
for a, k, t, f, lim in ((axes[1], "rec", "Reconstruction loss, val clips (lower is better)", "{:.4f}", (.108, .1200)),
                        (axes[2], "motion", "Motion vs teacher, val clips (1 = same)", "{:.2f}", (0, .5))):
    y = [m(n, k) for n in keys]
    a.plot(steps, y, "o-", color=COL["bilinear"], lw=2, ms=7, mec="white", mew=1.2)
    for s in (0, 1000, 3000):
        a.annotate(f.format(y[steps.index(s)]), (s, y[steps.index(s)]), xytext=(6, -15 if k == "motion" and s == 0 else 9), textcoords="offset points",
                   fontsize=9, ha="left" if s < 3000 else "center")
    a.set_title(t, fontsize=10.5, loc="left")
    a.set_ylim(*lim)
for a in axes:
    a.axvline(1000, color=MUTED, lw=1, ls="--")
    a.set_xlabel("training step")
    a.set_xlim(-80, 3200)
    a.grid(color=GRID, lw=.7)
    a.set_axisbelow(True)
axes[0].text(1040, .02, "warm-up ends (step 1000)", color=MUTED, fontsize=9)
fig.tight_layout()
fig.savefig(HERE / "progress.png", dpi=150)
