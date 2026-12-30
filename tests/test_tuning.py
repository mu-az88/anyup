"""tests/test_tuning.py — T23 run table, overrides, A' calibration, clip draw, round summary (CPU, no data)."""
import sys

import pytest

sys.path.insert(0, ".")
from anyup import tuning
from anyup.data.training.crop_train import CropTrainConfig


def test_r1_base_is_the_default_config():
    base = CropTrainConfig()
    cfg = tuning.apply_overrides(base, tuning.run_overrides("r1_base"))
    assert tuning.config_diff(cfg, base) == {}
    assert base.teacher_model == "vjepa21-large"


def test_every_r1_override_is_a_config_field_and_changes_one_value():
    base = CropTrainConfig()
    for name in tuning.R1:
        diff = tuning.config_diff(tuning.apply_overrides(base, tuning.run_overrides(name)), base)
        assert len(diff) == (0 if name == "r1_base" else 1), (name, diff)


def test_unknown_key_and_run_are_refused():
    with pytest.raises(KeyError, match="not CropTrainConfig fields"):
        tuning.apply_overrides(CropTrainConfig(), {"lamda_sc": 1.0})
    with pytest.raises(KeyError, match="unknown run"):
        tuning.run_overrides("r1_lr3e-4")


def test_r2_waits_for_r1_winners(monkeypatch):
    monkeypatch.setattr(tuning, "R1_WINNERS", None)
    with pytest.raises(ValueError, match="R1_WINNERS"):
        tuning.run_overrides("r2_base")
    monkeypatch.setattr(tuning, "R1_WINNERS", {"lr": 1e-4})
    base = CropTrainConfig()
    assert tuning.run_overrides("r2_base") == {"lr": 1e-4}
    assert tuning.run_overrides("r2_lt2x", base) == {"lr": 1e-4, "lambda_temporal": pytest.approx(0.4)}
    assert tuning.run_overrides("r2_lt0") == {"lr": 1e-4, "lambda_temporal": 0.0}
    monkeypatch.setattr(tuning, "R2_TGM_LAMBDAS", None)
    with pytest.raises(ValueError, match="R2_TGM_LAMBDAS"):
        tuning.run_overrides("r2_tgm")
    monkeypatch.setattr(tuning, "R2_TGM_LAMBDAS", {"lambda_temporal": 0.1, "lambda_tgm_mag": 0.3})
    assert tuning.run_overrides("r2_tgm") == {"lr": 1e-4, "lambda_temporal": 0.1, "lambda_tgm_mag": 0.3}
    for name in tuning.R2_CHANGES:                                       # all valid configs
        tuning.apply_overrides(base, tuning.run_overrides(name, base))


def test_calibrate_tgm_halves_the_temporal_share():
    # weighted val terms: total 1.0, temporal 0.24 at λ 0.2 → T_raw 1.2; A' raw 0.05
    lam = tuning.calibrate_tgm(1.0, 0.24, 0.2, 0.05)
    n, s = 0.76, 0.24
    tmp, mag = lam["lambda_temporal"] * 1.2, lam["lambda_tgm_mag"] * 0.05
    assert tmp == pytest.approx(mag) and (tmp + mag) / (n + tmp + mag) == pytest.approx(s)
    assert lam["lambda_temporal"] == pytest.approx(0.1)                  # T08: 0.2 → 0.1 when numbers share clips
    with pytest.raises(ValueError):
        tuning.calibrate_tgm(1.0, 0.0, 0.2, 0.05)


def test_select_clips_fixed_and_seeded():
    names = [f"clip{i:02d}" for i in range(60)]
    a = tuning.select_clips(names, 20, 0)
    assert a == tuning.select_clips(list(reversed(names)), 20, 0)         # input order does not matter
    assert len(set(a)) == 20 and a == sorted(a) and a != tuning.select_clips(names, 20, 1)
    with pytest.raises(ValueError):
        tuning.select_clips(names[:5], 20)


def _pc(vals):
    return {f"c{i}": {"J": v - .01, "F": v + .01, "JF": v} for i, v in enumerate(vals)}


def test_summarize_round_deltas_noise_and_win():
    res = {"base": _pc([.5, .6, .7, .4]), "seed2": _pc([.51, .6, .7, .4]),        # floor 0.0025
           "good": _pc([.55, .65, .72, .41]), "tiny": _pc([.501, .6, .7, .4])}
    rows = {r["run"]: r for r in tuning.summarize_round(res, "base", "seed2", {"good": {"s_step": 8.1}})}
    assert rows["base"]["JF"] == pytest.approx(.55) and "dJF" not in rows["base"]
    assert rows["good"]["dJF"] == pytest.approx(.0325) and rows["good"]["better"] == 4 and rows["good"]["win"]
    assert not rows["tiny"]["win"]                                       # 0.00025 < noise floor 0.0025
    assert "win" not in rows["seed2"] and rows["good"]["s_step"] == 8.1
    assert rows["good"]["noise_floor"] == pytest.approx(.0025)
    with pytest.raises(ValueError, match="clips"):
        tuning.summarize_round({"base": _pc([.5, .6]), "x": _pc([.5])}, "base")


def test_train_metrics_reads_report_steps_and_log(tmp_path):
    import json
    (tmp_path / "report").mkdir()
    (tmp_path / "logs").mkdir()
    rows = [dict(rec=.10, cos=.9, tmp=.03, motion=.5, tgm_mag=.02), dict(rec=.12, cos=.8, tmp=.05, motion=.7, tgm_mag=.04)]
    (tmp_path / "report" / "report.json").write_text(json.dumps({"eval": {"val": {"init": rows, "1500": rows[:1], "3000": rows}}}))
    (tmp_path / "logs" / "steps.csv").write_text("step,s_step\n5,99\n30,8\n40,10\n")
    (tmp_path / "train.log").write_text("x peak GiB [9.1, 9.8] y\nz peak GiB [10.2, 9.9]\n")
    m = tuning.train_metrics(tmp_path)
    assert m["rec"] == pytest.approx(.11) and m["motion"] == pytest.approx(.6)          # last checkpoint = 3000
    assert tuning.train_metrics(tmp_path, 1500)["rec"] == pytest.approx(.10)
    assert m["s_step"] == pytest.approx(9.0) and m["peak_gib"] == pytest.approx(10.2)
    assert tuning.train_metrics(tmp_path / "missing") == {}


def test_train_metrics_motion_is_robust_to_a_static_clip(tmp_path):
    import json
    (tmp_path / "report").mkdir()
    rows = [dict(rec=.1, motion=m) for m in (.3, .4, 33670.)]
    (tmp_path / "report" / "report.json").write_text(json.dumps({"eval": {"val": {"3000": rows}}}))
    assert tuning.train_metrics(tmp_path, 3000)["motion"] == pytest.approx(.4)


def test_check_store_refuses_other_settings(tmp_path):
    s = dict(FACTOR=4, sha256={"r1_base": "ab"}, CLIPS=("a", "b"))
    tuning.check_store(tmp_path, s)
    tuning.check_store(tmp_path, s)                                         # resumed: same settings
    with pytest.raises(ValueError, match="FACTOR"):
        tuning.check_store(tmp_path, dict(s, FACTOR=2))
    (tmp_path / "x" / "per_clip" / "r1_base").mkdir(parents=True)
    (tmp_path / "x" / "per_clip" / "r1_base" / "a.json").write_text("{}")
    with pytest.raises(ValueError, match="no settings.json"):
        tuning.check_store(tmp_path / "x", s)


def test_check_store_accepts_a_new_run_but_not_a_changed_checkpoint(tmp_path):
    tuning.check_store(tmp_path, dict(FACTOR=4, sha256={"r1_base": "ab"}))
    tuning.check_store(tmp_path, dict(FACTOR=4, sha256={"r1_base": "ab", "step0": "cd"}))      # T24: step 0 added later
    with pytest.raises(ValueError, match="step0"):                          # remembered from the second session
        tuning.check_store(tmp_path, dict(FACTOR=4, sha256={"r1_base": "ab", "step0": "xx"}))
    with pytest.raises(ValueError, match="FACTOR"):
        tuning.check_store(tmp_path, dict(FACTOR=2, sha256={"r1_base": "ab"}))


def test_r2_runs_as_started():
    """The two R2 runs of D-084, each on top of the R1 winner; r2_tgm's lambdas are r1_base's calibration."""
    base = CropTrainConfig()
    diff = lambda n: {k: v[1] for k, v in tuning.config_diff(
        tuning.apply_overrides(base, tuning.run_overrides(n, base)), base).items()}
    assert diff("r2_lt0") == {"lambda_sc": 1.0, "lambda_temporal": 0.0}
    assert diff("r2_tgm") == {"lambda_sc": 1.0, "lambda_temporal": 0.1, "lambda_tgm_mag": 0.091}
    cal = tuning.calibrate_tgm(val_total=0.3234, val_temporal=0.0743, lambda_temporal=0.2, tgm_mag_raw=0.4094)
    assert tuning.R2_TGM_LAMBDAS == {k: pytest.approx(v, abs=5e-4) for k, v in cal.items()}


def test_r2_base_is_r1_sc1():
    """T24: R2's baseline is an R1 run that exists already, so it is not trained again."""
    base = CropTrainConfig()
    a, b = (tuning.apply_overrides(base, tuning.run_overrides(n, base)) for n in ("r2_base", "r1_sc1"))
    assert tuning.config_diff(a, b) == {}


def test_step0_checkpoint_loads_in_exp3_and_equals_anyup2d_on_one_frame(tmp_path):
    import torch
    from anyup.data.training.crop_train import save_init_checkpoint
    from anyup.model_2d import AnyUp2D
    from anyup.upsamplers import UpsamplerLoader
    p = save_init_checkpoint(tmp_path / "anyup3d_step0.pth")
    up = UpsamplerLoader.load("anyup3d", device="cpu", ckpt_path=str(p))
    assert up.ckpt_step == 0
    torch.manual_seed(0)
    guide, feats = torch.randn(1, 3, 64, 64), torch.randn(1, 32, 8, 8)
    m2 = AnyUp2D()
    m2.load_state_dict(torch.load("weights/anyup_paper.pth", map_location="cpu", weights_only=True))
    with torch.no_grad():
        out3 = up._upsample_images(feats, guide, (16, 16))
        out2 = m2.eval()(guide, feats, output_size=(16, 16))
    assert torch.allclose(out3.float(), out2, atol=1e-4)                    # (1, 32, 16, 16)


def test_summarize_round_fixed_floor_and_max_p():
    """R2 has no seed-2 run: R1's floor as a number, and a win also needs p < max_p (T24)."""
    b = [.5 + .01 * i for i in range(10)]
    res = {"base": _pc(b), "clear": _pc([v + .01 + .001 * i for i, v in enumerate(b)]),          # 10 / 0
           "luck": _pc([v + (.02 if i < 6 else -.01) for i, v in enumerate(b)]), "same": _pc(b)}  # luck: 6 / 4
    win = lambda **k: {r["run"]: r.get("win") for r in tuning.summarize_round(res, "base", **k)}
    assert win(noise_floor=.0007) == {"base": None, "clear": True, "luck": True, "same": False}
    assert win(noise_floor=.0007, max_p=.05) == {"base": None, "clear": True, "luck": False, "same": False}
    with pytest.raises(ValueError, match="not both"):
        tuning.summarize_round(res, "base", "same", noise_floor=.0007)


def test_reuse_scores_copies_only_the_named_runs_and_keeps_the_checks(tmp_path):
    src, out = tmp_path / "r1", tmp_path / "r2"
    s = dict(FACTOR=4, CLIPS=["a", "b"], sha256={"r1_sc1": "ab", "r1_base": "cd"})
    tuning.check_store(src, s)
    for r in ("native", "r1_sc1", "r1_base"):
        (src / "per_clip" / r).mkdir(parents=True)
        for c in s["CLIPS"]:
            (src / "per_clip" / r / f"{c}.json").write_text(f"{r} {c}")
    assert tuning.reuse_scores(src, out, ["native", "r1_sc1"]) == 4
    assert tuning.reuse_scores(src, out, ["native", "r1_sc1"]) == 0                      # a resumed session
    assert sorted(p.name for p in (out / "per_clip").iterdir()) == ["native", "r1_sc1"]
    assert (out / "per_clip" / "r1_sc1" / "b.json").read_text() == "r1_sc1 b"
    with pytest.raises(ValueError, match="r1_sc1"):                                      # not the checkpoint scored in R1
        tuning.check_store(out, dict(s, sha256={"r1_sc1": "xx", "r2_lt0": "ef"}))
    with pytest.raises(ValueError, match="FACTOR"):
        tuning.check_store(out, dict(s, FACTOR=2, sha256={"r1_sc1": "ab"}))
    tuning.check_store(out, dict(s, sha256={"r1_sc1": "ab", "r2_lt0": "ef"}))            # the new round's runs are added
    assert tuning.reuse_scores(src, out, ["native", "r1_sc1"]) == 0
    with pytest.raises(FileNotFoundError, match="lacks 2"):
        tuning.reuse_scores(src, out, ["bilinear"])
