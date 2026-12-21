"""tests/test_crop_report.py — T15 after-training report (CPU, tiny teacher, tiny videos)."""
import json
import math
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("av")
pytest.importorskip("matplotlib")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")
from anyup.data.training import crop_report as rp
from anyup.data.training import crop_step as cs
from anyup.data.training.crop_train import CropTrainConfig, run
from test_crop_train import _cfg, _tiny_teacher, videos  # noqa: F401 — fixture


@pytest.fixture(scope="module")
def finished(videos, tmp_path_factory):  # noqa: F811
    d = tmp_path_factory.mktemp("run")
    run(_cfg(videos, d, stop_at_step=6), device="cpu",
        teacher=_tiny_teacher(), log=lambda *a, **k: None)
    return d


def test_every_step_is_logged(finished):
    st = rp.read_logs(finished)["steps"]
    assert [int(r["step"]) for r in st] == list(range(6))
    for r in st:
        assert r["total"] == pytest.approx(r["rec"] + r["inp"] + r["sc"] + r["temporal"], rel=1e-3)
    (finished / "logs" / "steps.csv").rename(finished / "logs" / "x")          # older run: falls back to the monitor
    assert len(rp.read_logs(finished)["steps"]) == 6
    (finished / "logs" / "x").rename(finished / "logs" / "steps.csv")


def test_full_report(finished, tmp_path):
    r = rp.make_report(finished, out_dir=tmp_path, device="cpu", teacher=_tiny_teacher(), n_val=5, n_train=3,
                       log=lambda *a: None)
    for f in ("1_curves.png", "2_checkpoints.png", "3_features.png", "report.md", "report.json"):
        assert (tmp_path / f).stat().st_size > 200, f
    assert r["eval"]["steps"] == [2, 4, 6] and set(r["eval"]["val"]) == {"bilinear", "init", "2", "4", "6"}
    assert all(math.isfinite(v) for rows in r["eval"]["val"].values() for x in rows for k, v in x.items() if k != "name")
    assert all(v > 0 for v in r["eval"]["weights"].values())                   # every module moved
    json.loads((tmp_path / "report.json").read_text())


def test_report_rec_equals_training_validation(finished, tmp_path):
    """Same clip, crops and loss as validate(): the report's number is the one seen during training."""
    r = rp.make_report(finished, out_dir=tmp_path, device="cpu", teacher=_tiny_teacher(), n_train=0, log=lambda *a: None)
    val = {int(x["step"]): x["val_loss"] for x in rp.read_logs(finished)["val"]}
    for s in (2, 4, 6):
        assert rp._mean(r["eval"]["val"][str(s)], "rec") == pytest.approx(val[s], rel=2e-3)   # half-precision cache


def test_metrics_know_good_from_bad():
    cfg = CropTrainConfig(teacher_px=32, r=2, K=2)
    torch.manual_seed(0)
    full = torch.randn(1, 8, 2, 4, 4)
    offs = torch.tensor([[[0, 0]], [[2, 1]]])
    clip = dict(gts=torch.cat([cs.slice_pred(full, o, 2) for o in offs]), offs=offs)
    good, noisy = (rp._metrics(p, clip, cfg, "cpu") for p in (full, full + torch.randn_like(full)))
    assert good["rec"] < 1e-5 and good["cos"] > .999 and good["motion"] == pytest.approx(1, abs=1e-4)
    assert noisy["rec"] > good["rec"] and noisy["tmp"] > good["tmp"]
    frozen = rp._metrics(full[:, :, :1].expand(-1, -1, 2, -1, -1), clip, cfg, "cpu")
    assert frozen["motion"] < 1e-6
    # T08 free test: A', A, C are 0 for a perfect output, larger for noise; A' of a frozen output = teacher's change
    for k in ("tgm_mag", "tgm_abs", "tgm_signed"):
        assert good[k] < 1e-6 and noisy[k] > good[k] and frozen[k] > 0, k
    assert good["tgm_abs"] <= good["tgm_signed"] + 1e-7 and noisy["tgm_abs"] <= noisy["tgm_signed"]
    gts = clip["gts"].float()
    dn = torch.nn.functional.normalize(gts, dim=1)
    assert frozen["tgm_mag"] == pytest.approx(float((dn[:, :, 1:] - dn[:, :, :-1]).norm(dim=1).mean()), rel=1e-5)


def _fake(final_rec, init=.12, n=100, **over):
    cfg = CropTrainConfig(stop_at_step=3000)
    steps = [dict(step=i, total=.1, rec=.12 - .00001 * i, inp=.004, sc=.002, temporal=.007, grad_norm=.3, s_step=7.,
                  data_wait=0., lr=1e-4) for i in range(3000)]
    rng = np.random.default_rng(0)
    e = rng.normal(0, .001, n)
    mk = lambda rec, tmp=.04, **k: [dict(dict(rec=rec + x, cos=.9, tmp=tmp, motion=1., sc_err=.01,
                                             rec_wrong_guide=rec * 1.2), **k) for x in e]
    val = dict(bilinear=mk(.15), init=mk(init), **{"1000": mk((init + final_rec) / 2), "2000": mk(final_rec * 1.01),
                                                    "3000": mk(final_rec, .03, **over)})
    return dict(steps=steps, val=[], monitor=[]), cfg, dict(val=val, train={}, steps=[1000, 2000, 3000],
                                                           weights={"a": .1})


def test_curves_plot_old_logs_without_tgm_mag(tmp_path):
    """T08: runs logged before tgm_mag existed (t15_check_01, monitor history) still plot; the term counts as 0."""
    logs, cfg, _ = _fake(.10)
    assert "tgm_mag" not in logs["steps"][0]
    rp.plot_curves(logs, cfg, tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 200


def test_verdicts():
    v = lambda *a, **k: (lambda l, c, e: rp.overall(rp.run_checks(l, c, e), True))(*_fake(*a, **k))
    assert v(.09).startswith("WORKING")
    assert v(.13).startswith("DO NOT")                                          # worse than before training
    assert v(.1195).startswith("UNCLEAR")                                       # tiny gain
    assert "uses the image" in v(.09, rec_wrong_guide=.09)
    assert "not frozen" in v(.09, motion=.2)
    logs, cfg, ev = _fake(.09)
    logs["steps"][5]["total"] = float("nan")
    assert rp.overall(rp.run_checks(logs, cfg, ev), True).startswith("DO NOT")
    assert rp.overall(rp.run_checks(_fake(.09)[0], cfg), False).startswith("CURVES ONLY")
