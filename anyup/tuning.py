"""T23: hyperparameter tuning, one factor at a time (OFAT), 3 rounds × up to 6 parallel Kaggle runs.

Used by training/Train_3D_crop.ipynb (cell 2: RUN → config overrides) and training/tuning/t23_select_exp3.ipynb
(selection clips, round summary). The plan and every decision: docs/plan/P2_optimization/T23_hyperparameter_tuning.md.

Each run changes one value from its round's baseline. R1's baseline is the CropTrainConfig default (T15 values +
V-JEPA 2.1 teacher, D-076 / D-077). R2's baseline combines R1's winners (R1_WINNERS, filled in after R1 with
Monzir's decision); R3 is written after R2. A run that needs a value not decided yet raises, so a notebook can
never start a run on a guessed setting.
"""
from __future__ import annotations

import random
from dataclasses import fields, replace
from typing import Dict, List, Optional, Sequence

SEED2 = 43                     # the noise-floor repeat (base seed 42, CropTrainConfig.seed)

R1: Dict[str, Dict] = {
    "r1_base":   {},                               # = T08_training's E0
    "r1_seed2":  {"seed": SEED2},                  # noise floor: same settings, other data order / crops
    "r1_lr1e-4": {"lr": 1e-4},
    "r1_lr4e-4": {"lr": 4e-4},
    "r1_fps15":  {"data_fps": 15},                 # v2 B5: 2× motion per tubelet pair, same cost
    "r1_sc1":    {"lambda_sc": 1.0},               # v2 B3: sc is ≈ 0.1 % of the loss at 0.1
}

# Monzir's decision after Exp 3 on 20 DAVIS train clips (T24, D-082): lambda_sc 1.0 has the highest J&F of the six runs.
# So r2_base = r1_sc1's config exactly: reuse that run, do not train it again. None = R2 cannot start yet.
R1_WINNERS: Optional[Dict] = {"lambda_sc": 1.0}
# r2_tgm's two lambdas: calibrate_tgm(0.3234, 0.0743, 0.2, 0.4094), r1_base at step 3000 (T08 Design 6; D-084).
# None = r2_tgm cannot start.
R2_TGM_LAMBDAS: Optional[Dict] = {"lambda_temporal": 0.100, "lambda_tgm_mag": 0.091}

R2_CHANGES: Dict[str, Dict] = {                    # each on top of R1_WINNERS
    "r2_base":  {},
    "r2_lt0":   {"lambda_temporal": 0.0},          # = T08's E−1: what the temporal term buys or costs
    "r2_lt2x":  {"lambda_temporal": "2x"},         # 2 × r2_base's value
    "r2_tgm":   "R2_TGM_LAMBDAS",                  # = T08's E1: A' on, both temporal lambdas calibrated
    "r2_wu250": {"temporal_warmup_steps": 250},
    "r2_inp0":  {"lambda_inp": 0.0},               # AnyUp 2D's value
}


def run_names() -> List[str]:
    return list(R1) + list(R2_CHANGES)


def run_overrides(name: str, base=None) -> Dict:
    """Config overrides of a T23 run. base: the CropTrainConfig the overrides apply to (for "2x")."""
    if name in R1:
        return dict(R1[name])
    if name not in R2_CHANGES:
        raise KeyError(f"run_overrides: unknown run {name!r}; known: {run_names()}")
    if R1_WINNERS is None:
        raise ValueError(f"run_overrides: {name} is an R2 run, but R1_WINNERS is not set yet (anyup/tuning.py)")
    change = R2_CHANGES[name]
    if change == "R2_TGM_LAMBDAS":
        if R2_TGM_LAMBDAS is None:
            raise ValueError("run_overrides: r2_tgm needs R2_TGM_LAMBDAS (calibrate_tgm on r1_base) in anyup/tuning.py")
        change = R2_TGM_LAMBDAS
    out = dict(R1_WINNERS)
    for k, v in change.items():
        if v == "2x":
            if base is None:
                raise ValueError(f"run_overrides: {name} doubles {k}, so it needs the base config")
            v = 2 * out.get(k, getattr(base, k))
        out[k] = v
    return out


def apply_overrides(cfg, overrides: Dict):
    """New CropTrainConfig with the overrides; an unknown key is an error (a typo would otherwise be ignored)."""
    names = {f.name for f in fields(cfg)}
    unknown = sorted(set(overrides) - names)
    if unknown:
        raise KeyError(f"apply_overrides: not CropTrainConfig fields: {unknown}")
    return replace(cfg, **overrides).check()


def config_diff(cfg, base) -> Dict:
    """{field: (base value, run value)} for every field that differs (run_name / out_dir / paths included)."""
    return {f.name: (getattr(base, f.name), getattr(cfg, f.name)) for f in fields(cfg)
            if getattr(cfg, f.name) != getattr(base, f.name)}


def calibrate_tgm(val_total: float, val_temporal: float, lambda_temporal: float, tgm_mag_raw: float,
                  share: Optional[float] = None) -> Dict[str, float]:
    """T08 Design 6: λs for r2_tgm so the current temporal loss and A' each hold half of the temporal share.

    From r1_base's last validation (weighted terms): N = val_total − val_temporal (the other terms),
    s = val_temporal / val_total (temporal share; or `share`), T_raw = val_temporal / lambda_temporal.
    tgm_mag_raw: mean unweighted A' of r1_base's final checkpoint (its report, `tgm_mag`).
    λ = (s/2) · N / ((1 − s) · raw). At r1_base's final state the two temporal terms then each hold s/2 of the
    total and rec / inp / sc keep their weights."""
    if not (val_total > val_temporal > 0 and lambda_temporal > 0 and tgm_mag_raw > 0):
        raise ValueError("calibrate_tgm: need val_total > val_temporal > 0, lambda_temporal > 0, tgm_mag_raw > 0")
    n = val_total - val_temporal
    s = val_temporal / val_total if share is None else share
    t_raw = val_temporal / lambda_temporal
    k = (s / 2) * n / (1 - s)
    return {"lambda_temporal": k / t_raw, "lambda_tgm_mag": k / tgm_mag_raw}


def select_clips(names: Sequence[str], n: int = 20, seed: int = 0) -> List[str]:
    """The fixed selection clips: a seeded draw from the DAVIS-2017 *train* split (T23 Q5), in sorted order."""
    names = sorted(names)
    if n > len(names):
        raise ValueError(f"select_clips: {n} clips asked, {len(names)} available")
    return sorted(random.Random(seed).sample(names, n))


def summarize_round(per_clip_jf: Dict[str, Dict[str, Dict]], baseline: str, noise: Optional[str] = None,
                    train_metrics: Optional[Dict[str, Dict]] = None, noise_floor: Optional[float] = None,
                    max_p: Optional[float] = None) -> List[Dict]:
    """One row per run, best first.

    per_clip_jf   {run: {clip: {"J", "F", "JF"}}} on the same selection clips (clip means, as summarize_jf's per_clip)
    baseline      the round's baseline run; every row gets its delta and a paired test against it
    noise         the seed-2 repeat of the baseline: noise floor = |JF(noise) − JF(baseline)|; a run is a
                  "win" only if it beats the baseline by more than the floor and on more clips than not
    train_metrics {run: {...}} (e.g. the report's val means rec / motion / tmp, s/step, peak GiB), copied in.
    noise_floor   a floor measured in another round, for a round without its own seed-2 run (not with `noise`)
    max_p         if set, a win also needs a two-sided Wilcoxon p below it (T24: R2 uses 0.05)"""
    from anyup.metrics import paired_stats
    if noise and noise_floor is not None:
        raise ValueError("summarize_round: give noise (a run) or noise_floor (a number), not both")
    if baseline not in per_clip_jf:
        raise KeyError(f"summarize_round: baseline {baseline!r} has no results")
    clips = sorted(per_clip_jf[baseline])
    for run, pc in per_clip_jf.items():
        if sorted(pc) != clips:
            raise ValueError(f"summarize_round: {run} has clips {sorted(pc)}, the baseline has {clips}")
    mean = lambda run, k: sum(per_clip_jf[run][c][k] for c in clips) / len(clips)
    floor = abs(mean(noise, "JF") - mean(baseline, "JF")) if noise else noise_floor
    rows = []
    for run in per_clip_jf:
        r = dict(run=run, JF=mean(run, "JF"), J=mean(run, "J"), F=mean(run, "F"), n_clips=len(clips))
        if run != baseline:
            st = paired_stats([per_clip_jf[run][c]["JF"] for c in clips], [per_clip_jf[baseline][c]["JF"] for c in clips])
            r.update(dJF=r["JF"] - mean(baseline, "JF"), dF=r["F"] - mean(baseline, "F"), better=st["n_improved"],
                     worse=st["n_worse"], wilcoxon_p=st["wilcoxon_p_two_sided"])
            if floor is not None and run != noise:
                p = r["wilcoxon_p"]                                  # None when every clip ties: not a win under max_p
                r["win"] = bool(r["dJF"] > floor and st["n_improved"] > st["n_worse"]
                                and (max_p is None or (p is not None and p < max_p)))
        r.update((train_metrics or {}).get(run, {}))
        rows.append(r)
    for r in rows:
        r["noise_floor"] = floor
    return sorted(rows, key=lambda r: -r["JF"])


def train_metrics(run_dir, step: Optional[int] = None) -> Dict[str, float]:
    """Guardrail numbers of one run from its output folder (missing files → missing keys):
    report/report.json  val means of the checkpoint at `step` (default: the last one): rec, cos, tmp, tgm_mag;
                        motion: median over the clips
    logs/steps.csv      s_step: mean seconds per step after step 20 (rank 0)
    train.log           peak_gib: highest 'peak GiB [...]' of any GPU"""
    import csv
    import json
    import re
    from pathlib import Path
    from statistics import median
    run_dir, out = Path(run_dir), {}
    rep = run_dir / "report" / "report.json"
    if rep.exists():
        val = (json.loads(rep.read_text()).get("eval") or {}).get("val") or {}
        steps = sorted(int(k) for k in val if k.isdigit())
        key = str(step if step is not None else (steps[-1] if steps else ""))
        for m in ("rec", "cos", "tmp", "motion", "tgm_mag"):
            v = [r[m] for r in val.get(key, []) if r.get(m) is not None]
            if v:       # motion is a per-clip ratio: one static clip explodes its mean (T23 log), so the median (T24 Q2)
                out[m] = median(v) if m == "motion" else sum(v) / len(v)
    st = run_dir / "logs" / "steps.csv"
    if st.exists():
        with open(st) as f:
            s = [float(r["s_step"]) for r in csv.DictReader(f) if float(r["step"]) > 20 and r.get("s_step")]
        if s:
            out["s_step"] = sum(s) / len(s)
    log = run_dir / "train.log"
    if log.exists():
        peaks = [float(x) for m in re.findall(r"peak GiB \[([\d., ]+)\]", log.read_text()) for x in m.split(",")]
        if peaks:
            out["peak_gib"] = max(peaks)
    return out


def check_store(out_dir, settings: Dict) -> None:
    """Resumed results must come from the same settings: writes <out_dir>/settings.json the first time, later raises
    if any value differs (else clips scored in two different ways would be averaged together)."""
    import json
    from pathlib import Path
    path, new = Path(out_dir) / "settings.json", json.loads(json.dumps(settings))
    if path.exists():
        old = json.loads(path.read_text())
        # checkpoints: a run added later is fine, a run whose file changed is not
        both = {**old.get("sha256", {}), **new.get("sha256", {})}
        changed = {k: v for k, v in old.get("sha256", {}).items() if both[k] != v}
        if changed:
            raise ValueError(f"[store] {out_dir}: the checkpoints of {sorted(changed)} are not the ones already scored")
        added, old["sha256"], new["sha256"] = set(both) != set(old.get("sha256", {})), both, both
        diff = {k: (old.get(k), new.get(k)) for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)}
        if diff:
            raise ValueError(f"[store] {out_dir} holds results of other settings (saved, now): {diff}. Restore them, "
                             "or use another OUT_DIR")
        if added:
            path.write_text(json.dumps(new, indent=1))
        return
    if any(Path(out_dir).glob("per_clip/*/*.json")):
        raise ValueError(f"[store] {out_dir} has results but no settings.json: cannot tell how they were made")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(new, indent=1))


def reuse_scores(src_dir, out_dir, runs: Sequence[str]) -> int:
    """Copy the finished per-clip scores of `runs` from an earlier round's store into a new one; returns how many files
    were copied (existing ones are kept). A new store also gets the earlier settings.json (checkpoint hashes of `runs`
    only), so check_store then refuses other Exp 3 settings, and a reused run whose checkpoint is not the one scored."""
    import json
    import shutil
    from pathlib import Path
    src, out = Path(src_dir), Path(out_dir)
    if not (src / "settings.json").exists():
        raise FileNotFoundError(f"[store] {src} has no settings.json: cannot tell how its scores were made")
    old = json.loads((src / "settings.json").read_text())
    missing = [f"{r}/{c}" for r in runs for c in old["CLIPS"] if not (src / "per_clip" / r / f"{c}.json").exists()]
    if missing:
        raise FileNotFoundError(f"[store] {src} lacks {len(missing)} scores to reuse: {missing[:5]}")
    old["sha256"] = {r: h for r, h in old["sha256"].items() if r in runs}      # native / bilinear / anyup2d have none
    if (out / "settings.json").exists():
        check_store(out, old)                                                  # same settings and hashes, or it raises
    n = 0
    for r in runs:
        (out / "per_clip" / r).mkdir(parents=True, exist_ok=True)
        for c in old["CLIPS"]:
            dst = out / "per_clip" / r / f"{c}.json"
            if not dst.exists():
                shutil.copyfile(src / "per_clip" / r / f"{c}.json", dst)
                n += 1
    if not (out / "settings.json").exists():
        (out / "settings.json").write_text(json.dumps(old, indent=1))
    return n
