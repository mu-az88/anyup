"""tests/test_step_profiler.py — T14 training-step profiler (CPU only, tiny random VideoMAE, no download)."""
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, ".")
from anyup.data.training import step_profiler as sp
from anyup.model import AnyUp


def _tiny_teacher():
    from transformers import VideoMAEConfig, VideoMAEModel
    cfg = VideoMAEConfig(image_size=32, patch_size=16, num_frames=16, tubelet_size=2, hidden_size=32,
                         num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)
    torch.manual_seed(0)
    return sp.Teacher(VideoMAEModel(cfg), "cpu")


@pytest.fixture(scope="module")
def teacher():
    return _tiny_teacher()


def test_teacher_any_grid(teacher):
    teacher.set_grid(4)                                               # 64 px input, 4x4 tokens
    out = teacher(torch.rand(2, 16, 3, 64, 64))
    assert out.shape == (2, 32, 8, 4, 4)
    out = teacher(torch.rand(1, 16, 3, 32, 32))                       # other size: resized to 64 inside
    assert out.shape == (1, 32, 8, 4, 4)
    teacher.set_grid(2)
    assert teacher(torch.rand(1, 16, 3, 32, 32)).shape == (1, 32, 8, 2, 2)


def test_run_config_normal_ok(teacher):
    r = sp.StepRunner(teacher, dev0="cpu").run_config(sp.StepConfig("normal", 4, 8, 4, 2), warmup=1, timed=2)
    assert r["status"] == sp.OK, r
    assert (r["input_grid"], r["t_tok"], r["teacher_px"]) == (2, 2, 64)
    assert r["s_step"] > 0 and r["clips_per_s"] == pytest.approx(2 / r["s_step"], rel=1e-3)
    assert all(r[f"ms_{p}"] > 0 for p in sp.PHASES)
    assr = set(r) - set(sp.CSV_FIELDS) - {"guide_k"}
    assert not assr, f"columns missing from CSV_FIELDS: {assr}"


def test_gpu1_methods_skip_without_gpu1(teacher):
    run = sp.StepRunner(teacher, dev0="cpu")
    for m in ("gpu1_offload", "teacher_gpu1", "ckpt_teacher_gpu1"):
        assert run.run_config(sp.StepConfig(m, 4, 8, 2, 1))["status"] == sp.SKIP_NO_GPU1


def test_oom_is_caught_and_device_named(teacher, monkeypatch):
    run = sp.StepRunner(teacher, dev0="cpu")

    def boom(*a, **k):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB. GPU 1 has a total ...")
    monkeypatch.setattr(run, "_step", boom)
    r = run.run_config(sp.StepConfig("normal", 4, 8, 2, 1))
    assert (r["status"], r["error"]) == (sp.OOM, "GPU 1")


def _student_grads(ckpt, seed=0):
    torch.manual_seed(seed)
    anyup = AnyUp(**sp.MODEL_KWARGS)
    if ckpt:
        sp.apply_checkpointing(anyup)
    student = sp.StudentStep(anyup)
    g = torch.Generator().manual_seed(1)
    guide = torch.rand(1, 3, 4, 16, 16, generator=g)                  # (B, 3, T, G, G)
    low = torch.randn(1, 32, 2, 2, 2, generator=g)                    # (B, C, t_tok, N/2, N/2)
    aug = torch.randn(1, 32, 2, 2, 2, generator=g)
    pred, pred_aug = student(guide, low, (4, 4), aug_fn=lambda: aug)
    (pred.square().mean() + pred_aug.abs().mean()).backward()
    names = [n.replace(".m.", ".").replace("cross_decode.m", "cross_decode") for n, _ in anyup.named_parameters()]
    return pred.detach(), {n: p.grad.clone() for n, (_, p) in zip(names, anyup.named_parameters()) if p.grad is not None}


def test_checkpointing_same_output_and_grads():
    p0, g0 = _student_grads(False)
    p1, g1 = _student_grads(True)
    assert torch.equal(p0, p1)
    assert g0.keys() == g1.keys() and len(g0) > 20
    for n in g0:
        torch.testing.assert_close(g1[n], g0[n], rtol=1e-5, atol=1e-7, msg=n)


def _saved_bytes(ckpt):
    torch.manual_seed(0)
    anyup = AnyUp(**sp.MODEL_KWARGS)
    if ckpt:
        sp.apply_checkpointing(anyup)
    total = [0]

    def pack(t):
        total[0] += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        anyup(torch.rand(1, 3, 4, 64, 64), torch.randn(1, 32, 2, 4, 4), output_size=(8, 8))
    return total[0]


def test_checkpointing_saves_less():
    normal, ckpt = _saved_bytes(False), _saved_bytes(True)
    assert ckpt < 0.5 * normal, (normal, ckpt)


def test_offloader_budget_and_passthrough():
    off = sp.Offloader("cpu", min_bytes=10, ram_budget_gib=0.0)
    cpu_t = torch.zeros(100)
    assert off.pack(cpu_t) is cpu_t                                   # CPU tensors are never moved
    fake = SimpleNamespace(numel=lambda: 1000, element_size=lambda: 4, device=SimpleNamespace(type="cuda"))
    with pytest.raises(sp.RamBudgetExceeded):
        off.pack(fake)
    small = SimpleNamespace(numel=lambda: 1, element_size=lambda: 4, device=SimpleNamespace(type="cuda"))
    assert off.pack(small) is small                                   # below min_bytes: stays
    assert off.unpack(cpu_t) is cpu_t


def test_sweep_prunes_and_resumes(tmp_path):
    calls = []

    def fake(cfg):                                                    # "fits" when guide^2 * T * batch is small
        calls.append(cfg)
        ok = cfg.guide ** 2 * cfg.T * cfg.batch <= 16 * 16 * 4 and cfg.target <= 8
        return dict(sp.asdict(cfg), status=sp.OK if ok else sp.OOM, error="", s_step=1.0,
                    clips_per_s=float(cfg.batch), gib_dev0_peak=1.0)
    path = tmp_path / "r.csv"
    rows = sp.sweep(fake, ["normal"], [4, 8, 16], [2, 4, 8], [1, 2, 4], [1, 2, 4], 2, path, log=lambda *_: None)
    status = {sp._key_of(r): r["status"] for r in rows}
    assert status[("normal", 8, 16, 2, 1)] == sp.OK                   # 16^2*2 = 512 fits
    assert status[("normal", 8, 16, 8, 1)] == sp.OOM                  # 16^2*8 = 2048 does not
    assert status[("normal", 8, 32, 8, 1)] == sp.PRUNED               # larger guide after a failure
    assert status[("normal", 16, 16, 2, 1)] == sp.OOM                 # N=16 never fits ...
    assert status[("normal", 16, 16, 4, 1)] == sp.PRUNED              # ... so its larger T are pruned
    assert all(c.target != 16 or c.T == 2 for c in calls)
    n_calls = len(calls)
    rows2 = sp.sweep(fake, ["normal"], [4, 8, 16], [2, 4, 8], [1, 2, 4], [1, 2, 4], 2, path, log=lambda *_: None)
    assert len(calls) == n_calls and len(rows2) == len(rows)          # resume: nothing re-run
    s = sp.summarize(rows2)
    mt = {(r["method"], r["T"]): r["max_target"] for r in s["max_target"]}
    assert mt[("normal", 2)] == 8
