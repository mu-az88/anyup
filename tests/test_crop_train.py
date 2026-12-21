"""tests/test_crop_train.py — T15 training loop (CPU, tiny random teacher, tiny synthetic videos)."""
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch

av = pytest.importorskip("av")
pytest.importorskip("torchvision")
sys.path.insert(0, ".")
from anyup.data.training import crop_step as cs
from anyup.data.training.crop_train import CropTrainConfig, run

REPO = Path(__file__).resolve().parents[1]


def _write_video(path, n=32, w=64, h=48, fps=30, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h, w, 3))
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        for i in range(n):
            a = np.clip(np.roll(base, i, axis=1), 0, 255).astype(np.uint8)   # moving texture
            f = av.VideoFrame.from_ndarray(a, format="rgb24")
            f.pts, f.time_base = i, Fraction(1, fps)
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    d = tmp_path_factory.mktemp("inter4k")
    for i in range(10):                                                  # split 8 / 1 / 1, 2 chunks each
        _write_video(d / f"v{i}.mp4", seed=i)
    return d


def _tiny_teacher():
    from transformers import VideoMAEConfig, VideoMAEModel
    c = VideoMAEConfig(image_size=32, patch_size=16, num_frames=16, tubelet_size=2, hidden_size=32,
                       num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)
    torch.manual_seed(0)
    return cs.Teacher(VideoMAEModel(c), "cpu")


def _cfg(videos, out, **kw):
    c = CropTrainConfig(run_name="t", out_dir=str(out), data_root=str(videos), model_ckpt_2d=None,
                        teacher_px=32, r=2, guide=16, sc_out=8, T=4, K=2, batch=2, num_workers=0,
                        save_every=2, val_every=2, log_every=1, stop_at_step=4, max_steps=10,
                        temporal_warmup_steps=2, amp="fp32")
    return replace(c, **kw)


def _weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)["anyup"]


def test_lambdas_warmup():
    c = CropTrainConfig(temporal_warmup_steps=1000)
    assert c.lambdas(0)["temporal"] == 0 and c.lambdas(500)["temporal"] == pytest.approx(0.1)
    assert c.lambdas(5000)["temporal"] == pytest.approx(0.2) and c.lambdas(5000)["rec"] == 1.0
    with pytest.raises(ValueError, match="multiple"):
        CropTrainConfig(batch=3, windows_per_clip=2).check()


def test_tgm_mag_lambda_off_by_default_ramps_and_checked(tmp_path):
    """T08: λ_tgm_mag defaults to 0, ramps like temporal, must be >= 0; an old cfg.json without it loads."""
    assert CropTrainConfig().lambdas(5000)["tgm_mag"] == 0.0
    c = CropTrainConfig(temporal_warmup_steps=1000, lambda_tgm_mag=0.08)
    assert c.lambdas(0)["tgm_mag"] == 0 and c.lambdas(500)["tgm_mag"] == pytest.approx(0.04)
    assert c.lambdas(1000)["tgm_mag"] == pytest.approx(0.08) and c.lambdas(5000)["tgm_mag"] == pytest.approx(0.08)
    with pytest.raises(ValueError, match="lambda_tgm_mag"):
        CropTrainConfig(lambda_tgm_mag=-0.1).check()
    old = {k: v for k, v in asdict(CropTrainConfig()).items() if k != "lambda_tgm_mag"}   # a pre-T08 cfg.json
    p = tmp_path / "old.json"
    p.write_text(json.dumps(old))
    assert CropTrainConfig.from_json(p).lambda_tgm_mag == 0.0


def test_steps_csv_refuses_other_columns(tmp_path):
    """T08 added columns: appending to a pre-T08 steps.csv (resume) would shift every value, so it is refused."""
    from anyup.data.training.crop_train import STEP_COLS, _log_step
    row = {c: 1.0 for c in STEP_COLS}
    _log_step(tmp_path / "steps.csv", row)
    _log_step(tmp_path / "steps.csv", row)                                # same columns: appends
    assert len((tmp_path / "steps.csv").read_text().splitlines()) == 3
    old = tmp_path / "old_steps.csv"
    old.write_text("step,total,rec,inp,sc,temporal,lambda_temporal,grad_norm,lr,s_step,data_wait\n")
    with pytest.raises(RuntimeError, match="columns"):
        _log_step(old, row)


def test_config_json_refuses_unknown_keys(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"batch": 2, "bacth": 4}))
    with pytest.raises(ValueError, match="bacth"):
        CropTrainConfig.from_json(p)


def test_run_with_tgm_mag_logs_it(videos, tmp_path):
    """T08: λ_tgm_mag > 0 reaches the loss, validation and steps.csv; λ columns follow the ramp."""
    import csv
    res = run(_cfg(videos, tmp_path, lambda_tgm_mag=0.1), teacher=_tiny_teacher(), log=lambda *a, **k: None)
    assert res["last_losses"]["tgm_mag"] > 0 and np.isfinite(res["val"]["tgm_mag"]) and res["val"]["tgm_mag"] > 0
    rows = list(csv.DictReader(open(tmp_path / "logs" / "steps.csv")))
    assert [float(r["lambda_tgm_mag"]) for r in rows] == pytest.approx([0.0, 0.05, 0.1, 0.1])   # warm-up 2 steps
    assert float(rows[0]["tgm_mag"]) == 0.0 and float(rows[-1]["tgm_mag"]) > 0


@pytest.mark.parametrize("sc,windows,ckpt", [("guide", 1, True), ("feat", 2, False)])
def test_run_trains_saves_validates(videos, tmp_path, sc, windows, ckpt):
    res = run(_cfg(videos, tmp_path, sc=sc, windows_per_clip=windows, ckpt=ckpt), teacher=_tiny_teacher(),
              log=lambda *a, **k: None)
    assert res["step"] == 4 and all(np.isfinite(v) for v in res["last_losses"].values())
    assert res["last_losses"]["temporal"] > 0                            # λ full from step 2
    assert res["val"]["clips"] == 1 and np.isfinite(res["val"]["rec"])   # 1 val video, first chunk only
    ck = torch.load(res["checkpoint"], map_location="cpu", weights_only=True)
    assert ck["global_step"] == 4 and ck["scheme"] == "crop_as_target_T15"
    from anyup.model import AnyUp
    AnyUp(**cs.MODEL_KWARGS).load_state_dict(ck["anyup"], strict=True)   # plain layout (Exp 0–3 can load it)
    import csv
    rows = list(csv.DictReader(open(tmp_path / "logs" / "monitor_history.csv")))
    assert "val" in {r["kind"] for r in rows} and (tmp_path / "cfg.json").exists()
    last = [r for r in rows if r["kind"] == "train"][-1]                 # every loss term reaches the history
    for col, key in (("total", "total"), ("rec", "rec"), ("inp", "inp"), ("aug", "sc"), ("temporal", "temporal")):
        assert float(last[f"loss_{col}"]) == pytest.approx(res["last_losses"][key], rel=1e-4, abs=1e-9), col


def test_validation_is_deterministic(videos, tmp_path):
    r1 = run(_cfg(videos, tmp_path / "a", stop_at_step=2), teacher=_tiny_teacher(), log=lambda *a, **k: None)
    from anyup.data.training import crop_train as ct
    from anyup.model import AnyUp
    a = AnyUp(**cs.MODEL_KWARGS)
    a.load_state_dict(_weights(r1["checkpoint"]))
    st = cs.StudentStep(a)
    cfg = _cfg(videos, tmp_path / "a")
    split = ct._split_names(cfg, None)
    t = _tiny_teacher().set_grid(cfg.grid)
    v1 = ct.validate(cfg, t, st, split["val"], 0, 1, torch.device("cpu"), torch.float32)
    v2 = ct.validate(cfg, t, st, split["val"], 0, 1, torch.device("cpu"), torch.float32)
    assert v1 == v2 and v1["rec"] == pytest.approx(r1["val"]["rec"], rel=1e-6)


def test_resume_is_exact(videos, tmp_path):
    """4 steps in one go = 2 steps + checkpoint + resume + 2 steps (weights bit-identical)."""
    quiet = lambda *a, **k: None
    straight = run(_cfg(videos, tmp_path / "s", sc="guide"), teacher=_tiny_teacher(), log=quiet)
    first = run(_cfg(videos, tmp_path / "r", sc="guide", stop_at_step=2), teacher=_tiny_teacher(), log=quiet)
    resumed = run(_cfg(videos, tmp_path / "r", sc="guide", resume=first["checkpoint"]), teacher=_tiny_teacher(),
                  log=quiet)
    a, b = _weights(straight["checkpoint"]), _weights(resumed["checkpoint"])
    assert max((a[k] - b[k]).abs().max().item() for k in a) == 0
    assert straight["last_losses"] == resumed["last_losses"]


def test_ddp_two_processes_cpu(videos, tmp_path):
    """torchrun, 2 processes, gloo, tiny teacher: trains, the per-checkpoint weight checksums agree."""
    cfg = _cfg(videos, tmp_path, sc="guide", num_workers=2)               # real worker processes, as on Kaggle
    p = tmp_path / "cfg_in.json"
    p.write_text(json.dumps(asdict(cfg)))
    env = dict(os.environ, OMP_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "--master_port=29531",
                        str(REPO / "training" / "train_crop.py"), "--config", str(p), "--tiny", "--timeout-min", "2"],
                       capture_output=True, text=True, timeout=600, cwd=REPO, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "[train] done" in r.stdout and "out of sync" not in r.stdout + r.stderr
    assert (tmp_path / "checkpoints" / "anyup3d_step4.pth").exists()
    assert "peak GiB [0.0, 0.0]" in r.stdout and "data wait s [" in r.stdout   # both ranks report at log points


# ── T10_training: an all-bad batch on one rank (review finding 1, issues v2 C8) ───────────────────────
class _BadSecondBatch:
    """Wraps a train loader: its 2nd batch comes back with every chunk bad (as collate_chunks reports it)."""

    def __init__(self, loader, counter):
        self.loader, self.counter = loader, counter

    def __iter__(self):
        for i, b in enumerate(self.loader):
            self.counter["batches"] += 1
            if i == 1 and not self.counter["faked"]:
                self.counter["faked"] = True
                b = {"video": None, "name": [], "start": [], "n_bad": len(b["name"]),
                     "bad": [(n, s, "forced by the test") for n, s in zip(b["name"], b["start"])]}
            yield b


def _ddp_skip_worker(rank, world, store, cfg, files, out_dir):
    import datetime
    import torch.distributed as dist
    from anyup.data.training import crop_train as ct
    dist.init_process_group("gloo", init_method=f"file:///{store}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=30))      # a hang ends here instead of forever
    counter = {"batches": 0, "faked": False}
    orig = ct._loader

    def loader(cfg_, names, train, epoch, rank_, world_, skip=0, guide_aug=None):
        ld = orig(cfg_, names, train, epoch, rank_, world_, skip, guide_aug)
        return _BadSecondBatch(ld, counter) if train and rank_ == 1 else ld

    ct._loader = loader
    logs = []
    try:
        res = ct.run(cfg, rank=rank, world=world, device="cpu", teacher=_tiny_teacher(), files=files,
                     log=lambda *a, **k: logs.append(" ".join(str(x) for x in a)))
        out = dict(ok=True, step=res["step"], batches=counter["batches"], logs=logs)
    except Exception as e:                                               # noqa: BLE001 — reported to the test
        out = dict(ok=False, error=f"{type(e).__name__}: {e}"[:2000], logs=logs[-20:])
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    Path(out_dir, f"rank{rank}.json").write_text(json.dumps(out))


def test_ddp_bad_batch_on_one_rank(videos, tmp_path):
    """2 processes (spawn, gloo, file store; no torchrun, so it runs on Windows too). Rank 1's 2nd training
    batch is all bad. Both ranks must finish all steps with the same weights."""
    import torch.multiprocessing as mp
    names = sorted(p.name for p in videos.glob("*.mp4"))
    files = {"train": names[:8], "val": names[8:10], "test": []}       # even val count for 2 ranks (D-059)
    cfg = _cfg(videos, tmp_path, sc="guide", stop_at_step=4, save_every=4, val_every=4)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_ddp_skip_worker, args=(r, 2, str(tmp_path / "store").replace("\\", "/"), cfg,
                                                        files, str(tmp_path))) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=300)
    alive = [p.is_alive() for p in procs]
    for p in procs:
        if p.is_alive():
            p.kill()
    assert not any(alive), "a rank was still running after 300 s (hang)"
    res = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(2)]
    assert all(r["ok"] for r in res), res
    assert [r["step"] for r in res] == [4, 4], res
    assert (tmp_path / "checkpoints" / "anyup3d_step4.pth").exists()
    assert res[1]["batches"] == 5, res[1]["batches"]                    # 4 steps + the skipped batch
    assert any("rank 1" in l and "whole batch, skipped" in l and "forced by the test" in l for l in res[1]["logs"])
    assert any("bad chunks [0, 2]" in l for l in res[0]["logs"]), [l for l in res[0]["logs"] if "[train] step" in l]
