"""
Results of the final benchmark notebooks (T19–T21): one small JSON file per clip and method, so a run can stop at any time
and go on in another Kaggle session.

    res = Results(OUT_DIR, settings, search="/kaggle/input")      # takes over finished clips of earlier runs
    if not res.has("davis", "bilinear", "dog"): res.save("davis", "bilinear", "dog", row)

Files: <root>/settings.json and <root>/<dataset>/<method>/<clip>.json. Standard library only (used in three environments).
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence


class Results:
    """
    settings : everything that changes a score (benchmark name, factor, …). Earlier results are only taken over if theirs
               are equal, so numbers of different setups never mix. The AnyUp3D checkpoint is part of the method name instead
               (method_label), so several checkpoints can stand side by side.
    search   : folder that is searched for earlier results, e.g. "/kaggle/input"
    """

    def __init__(self, root, settings: Optional[Dict] = None, search: Optional[str] = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        own = self.root / "settings.json"
        if settings is None:                                             # reopen (a helper process)
            if not own.is_file():
                raise FileNotFoundError(f"{own} not found: create the results folder with settings first")
            return
        settings = json.loads(json.dumps(settings))
        if own.is_file() and json.loads(own.read_text()) != settings:
            raise ValueError(f"{self.root} holds results of another setup: {own.read_text()}\nnow: {json.dumps(settings)}\n"
                             f"Use another output folder.")
        own.write_text(json.dumps(settings, indent=1))
        for old in (sorted(Path(search).rglob("settings.json")) if search and os.path.isdir(search) else []):
            theirs = json.loads(old.read_text())
            if theirs.get("benchmark") != settings.get("benchmark") or old.parent == self.root:
                continue
            if theirs != settings:
                print(f"NOT taken over, other settings: {old.parent}\n  theirs: {theirs}\n  now:    {settings}")
                continue
            n = 0
            for f in old.parent.glob("*/*/*"):
                to = self.root / f.relative_to(old.parent)
                if f.is_file() and not to.exists():
                    to.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, to)
                    n += 1
            print(f"{n} files taken over from {old.parent}")

    def path(self, dataset: str, method: str, clip: str) -> Path:
        return self.root / dataset / method / f"{clip.replace('/', '__')}.json"

    def has(self, dataset: str, method: str, clip: str) -> bool:
        return self.path(dataset, method, clip).is_file()

    def save(self, dataset: str, method: str, clip: str, row: Dict):
        p = self.path(dataset, method, clip)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        tmp.write_text(json.dumps(row))
        tmp.replace(p)                                                   # a stopped session never leaves half a file

    def load(self, dataset: str, method: str, clips: Sequence[str]) -> Dict[str, Dict]:
        """{clip: row} of the finished clips, in the given order."""
        return {c: json.loads(self.path(dataset, method, c).read_text()) for c in clips if self.has(dataset, method, c)}


def method_label(method: str, ckpt: Optional[str] = None) -> str:
    """'anyup3d' → 'anyup3d@<checkpoint file name>'; other methods stay as they are."""
    return f"{method}@{Path(ckpt).stem}" if method.startswith("anyup3d") else method


class Clock:
    """Stops a run before the session does: no new clip if the longest clip so far would not fit any more."""

    def __init__(self, max_hours: float):
        self.end, self.longest, self.t0 = time.time() + max_hours * 3600, 0.0, None

    def start(self) -> bool:
        self.t0 = time.time()
        return self.t0 + self.longest < self.end

    def stop(self):
        self.longest = max(self.longest, time.time() - self.t0)


def table(res: Results, dataset: str, clips: Sequence[str], methods: List[str], summarize: Callable[[List[Dict]], Dict],
          score: Callable[[Dict], float], refs: Sequence[str] = ("none", "bilinear", "anyup2d"), higher_is_better: bool = True,
          paper: Optional[str] = None) -> Dict:
    """
    Print one line per method over the clips that EVERY started method has, and paired comparisons with `refs` per clip.
    summarize : rows → official metrics;  score : row → one number per clip, only for the paired comparison
    """
    from anyup.metrics import paired_stats
    rows = {m: res.load(dataset, m, clips) for m in methods}
    rows = {m: r for m, r in rows.items() if r}
    common = [c for c in clips if all(c in r for r in rows.values())]
    print(f"\n{dataset}: {len(common)} of {len(clips)} clips finished by all of: {', '.join(rows) or 'nothing yet'}")
    if paper:
        print(f"  paper, full test set, no AnyUp: {paper}")
    if not common:
        return {}
    out, sign = {}, 1 if higher_is_better else -1
    for m, r in rows.items():
        out[m] = dict(summary=summarize([r[c] for c in common]), n=len(common), against={})
        print(f"  {m:34} " + "  ".join(f"{k} {v:.4f}" for k, v in out[m]["summary"].items()))
    for m, r in rows.items():
        for ref in refs:
            if ref in rows and ref != m and m not in refs[:refs.index(ref)]:
                s = paired_stats([sign * score(r[c]) for c in common], [sign * score(rows[ref][c]) for c in common])
                out[m]["against"][ref] = s
                print(f"  {m:34} better than {ref:9} on {s['n_improved']}/{s['n']} clips, mean difference per clip "
                      f"{sign * s['mean_delta']:+.4f}, Wilcoxon p {s.get('wilcoxon_p_two_sided')}")
    return out
