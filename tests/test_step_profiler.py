"""tests/test_step_profiler.py — T14 training-step profiler, crop-as-target step (CPU only, tiny random VideoMAE)."""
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
    assert teacher(torch.rand(2, 16, 3, 64, 64)).shape == (2, 32, 8, 4, 4)
    assert teacher(torch.rand(1, 16, 3, 32, 32)).shape == (1, 32, 8, 4, 4)   # resized to 64 inside
    teacher.set_grid(2)
    assert teacher(torch.rand(1, 16, 3, 32, 32)).shape == (1, 32, 8, 2, 2)


def test_crop_alignment_exact():
    """The key geometry test: a crop's 'features' (16 px average pooling as a stand-in teacher) equal the
    window of the view's full-resolution feature grid at the crop's offset, for every r."""
    gen = torch.Generator().manual_seed(0)
    for r in (1, 2, 3, 4):
        tp, g = 64, 4                                                 # crop 64 px = 4 cells of 16 px
        view = torch.rand(2, 1, 3, tp * r, tp * r, generator=gen)     # (B, F, 3, S, S)
        pool = lambda x: torch.nn.functional.avg_pool2d(x.flatten(0, 1), 16).unflatten(0, x.shape[:2])
        full_grid = pool(view).permute(0, 2, 1, 3, 4)                 # (B, 3, F, g*r, g*r) "output"
        offs = sp.sample_offsets(3, 2, g, r, gen)                     # (K, B, 2)
        assert offs.min() >= 0 and offs.max() <= g * (r - 1)
        for k in range(3):
            crop_feats = pool(sp.cut_crops(view, offs[k], tp)).permute(0, 2, 1, 3, 4)   # (B, 3, F, g, g)
            assert torch.equal(sp.slice_pred(full_grid, offs[k], g), crop_feats)
    with pytest.raises(ValueError, match="slice_pred"):
        sp.slice_pred(torch.zeros(1, 1, 1, 8, 8), torch.tensor([[5, 0]]), 4)
    with pytest.raises(ValueError, match="cut_crops"):
        sp.cut_crops(torch.zeros(1, 1, 3, 128, 128), torch.tensor([[5, 0]]), 64)


@pytest.mark.parametrize("sc,sc_out", [("feat", 4), ("guide", 4), ("feat", 8), ("guide", 8)])
def test_run_config_ok(teacher, sc, sc_out):
    # tiny teacher: g = 2, output 4; sc_out 4 = shared cheap path, 8 = AnyUp 2D path (separate passes)
    cfg = sp.StepConfig("normal", teacher_px=32, sc=sc, sc_out=sc_out, r=2, guide=16, T=4, batch=2, K=2)
    r = sp.StepRunner(teacher, dev0="cpu").run_config(cfg, warmup=1, timed=2)
    assert r["status"] == sp.OK, r
    assert (r["grid"], r["out_grid"], r["view_px"], r["t_tok"]) == (2, 4, 64, 2)
    assert r["teacher_passes"] == (4 if sc == "feat" else 3)
    assert r["s_step"] > 0 and r["clips_per_s"] == pytest.approx(2 / r["s_step"], rel=1e-3)
    assert all(r[f"ms_{p}"] > 0 for p in sp.PHASES)
    missing = set(r) - set(sp.CSV_FIELDS)
    assert not missing, f"columns missing from CSV_FIELDS: {missing}"


def test_gpu1_methods_skip_without_gpu1(teacher):
    run = sp.StepRunner(teacher, dev0="cpu")
    for m in ("gpu1_offload", "teacher_gpu1", "ckpt_teacher_gpu1"):
        assert run.run_config(sp.StepConfig(m, 32, "feat", 4, 2, 32, 2, 1, 1))["status"] == sp.SKIP_NO_GPU1


def test_oom_is_caught_and_device_named(teacher, monkeypatch):
    run = sp.StepRunner(teacher, dev0="cpu")

    def boom(*a, **k):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB. GPU 1 has a total ...")
    monkeypatch.setattr(run, "_step", boom)
    r = run.run_config(sp.StepConfig("normal", 32, "feat", 4, 2, 32, 2, 1, 1))
    assert (r["status"], r["error"]) == (sp.OOM, "GPU 1")


def _student_grads(ckpt, sc, sc_out=(4, 4)):
    torch.manual_seed(0)
    anyup = AnyUp(**sp.MODEL_KWARGS)
    if ckpt:
        sp.apply_checkpointing(anyup)
    student = sp.StudentStep(anyup)
    g = torch.Generator().manual_seed(1)
    guide = torch.rand(1, 3, 4, 16, 16, generator=g)                  # (B, 3, T, G, G)
    feats = torch.randn(1, 32, 2, 2, 2, generator=g)                  # (B, C, t_tok, g, g)
    other = torch.randn(1, 32, 2, 2, 2, generator=g) if sc == "feat" else torch.rand(1, 3, 4, 16, 16, generator=g)
    pred, pred_sc, target = student(guide, feats, (4, 4), sc_fn=lambda: (sc, other), sc_out=sc_out)
    assert (target is None) == (tuple(sc_out) == (4, 4))
    (pred.square().mean() + pred_sc.abs().mean()).backward()
    names = [n.replace(".m.", ".").replace("cross_decode.m", "cross_decode") for n, _ in anyup.named_parameters()]
    return pred.detach(), {n: p.grad.clone() for n, (_, p) in zip(names, anyup.named_parameters()) if p.grad is not None}


@pytest.mark.parametrize("sc,sc_out", [("feat", (4, 4)), ("guide", (4, 4)), ("feat", (8, 8)), ("guide", (8, 8))])
def test_checkpointing_same_output_and_grads(sc, sc_out):
    p0, g0 = _student_grads(False, sc, sc_out)
    p1, g1 = _student_grads(True, sc, sc_out)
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
    packed = off.pack(cpu_t)                                          # CPU tensors are never moved: a detached alias
    assert packed.data_ptr() == cpu_t.data_ptr() and packed.grad_fn is None
    fake = SimpleNamespace(numel=lambda: 1000, element_size=lambda: 4, device=SimpleNamespace(type="cuda"))
    with pytest.raises(sp.RamBudgetExceeded):
        off.pack(fake)
    small = SimpleNamespace(numel=lambda: 1, element_size=lambda: 4, device=SimpleNamespace(type="cuda"))
    small.detach = lambda: small
    assert off.pack(small) is small                                   # below min_bytes: stays (detached alias)
    assert off.unpack(cpu_t) is cpu_t


def _fake_runner(calls):
    def fake(cfg):                                                    # toy memory: fits when this is small
        calls.append(cfg)
        mem = cfg.batch * cfg.T * (cfg.sc_out ** 2 / 224 ** 2 * 8 + (cfg.guide / 224) ** 2 * 2 + cfg.out_grid ** 2 / 784)
        ok = mem <= 40
        return dict(sp.asdict(cfg), grid=cfg.grid, out_grid=cfg.out_grid, view_px=cfg.view_px,
                    teacher_passes=1 + cfg.K + (cfg.sc == "feat"), status=sp.OK if ok else sp.OOM, error="",
                    s_step=0.1 * cfg.T + 0.13 * cfg.K, clips_per_s=float(cfg.batch), gib_dev0_peak=mem / 3,
                    ms_teacher=130.0 * (1 + cfg.K + (cfg.sc == "feat")))
    return fake


def test_ladder_downgrades_in_order_and_resumes(tmp_path):
    calls = []
    path = tmp_path / "r.csv"
    rows = sp.ladder_sweep(_fake_runner(calls), ["normal"], ["feat"], [2, 4, 8, 16], path, log=lambda *_: None)
    ch = {int(c["T"]): c for c in sp.chosen_configs(rows)}
    # T=2: batch 4 at the AnyUp 2D sizes costs 4*2*(8+2+1) = 88 > 40; batch 1 = 22 fits -> downgrade batch only
    assert (int(ch[2]["batch"]), int(ch[2]["K"]), int(ch[2]["sc_out"]), int(ch[2]["guide"])) == (1, 4, 224, 224)
    # T=4: batch 1 at sc 224 = 44 > 40 and K does not help (no K in the toy cost) -> sc 112, where the ladder
    # starts again at batch 4 (80, too big) then batch 2 (40, fits)
    assert (int(ch[4]["batch"]), int(ch[4]["K"]), int(ch[4]["sc_out"])) == (2, 4, 112)
    first = [c for c in calls if c.T == 2][0]
    assert (first.batch, first.K, first.sc_out, first.guide, first.r, first.teacher_px) == (4, 4, 224, 224, 2, 224)
    assert sp.describe_rung(224, 112, 2, 4, 28) == "batch 4→2, sc 224²→112²"
    n = len(calls)
    sp.ladder_sweep(_fake_runner(calls), ["normal"], ["feat"], [2, 4, 8, 16], path, log=lambda *_: None)
    assert len(calls) == n                                            # resume: nothing re-run
    ups = sp.upgrade_sweep(_fake_runner(calls), path, methods=("normal",), log=lambda *_: None)
    assert {r["rung"] for r in ups} == set(sp.UPGRADES)
    r3 = [r for r in ups if r["rung"] == "r3" and int(r["T"]) == 2][0]
    assert (int(r3["r"]), int(r3["out_grid"]), int(r3["batch"])) == (3, 42, 1)
    s = sp.summarize(sp.read_rows(path))
    c2 = [c for c in s["chosen"] if c["T"] == 2][0]
    assert c2["downgrades"] == "batch 4→1"
    assert c2["s_step_K1_est"] == pytest.approx(c2["s_step"] - 3 * 0.13, abs=1e-3)
    assert len(s["upgrades"]) == len(ups)


def test_ladder_prunes_larger_T(tmp_path):
    calls = []
    never = lambda cfg: dict(_fake_runner(calls)(cfg), status=sp.OOM)
    rows = sp.ladder_sweep(never, ["normal"], ["feat"], [2, 4], tmp_path / "r.csv", log=lambda *_: None)
    assert all(c.T == 2 for c in calls) and len(calls) == len(sp.ladder(28))
    assert [r["status"] for r in rows if int(r["T"]) == 4] == [sp.PRUNED]


def _live_elements():
    import gc
    gc.collect()
    return sum(o.numel() for o in gc.get_objects() if torch.is_tensor(o))


@pytest.mark.parametrize("method", ["normal", "cpu_offload"])
def test_oom_mid_step_frees_the_graph(teacher, method, monkeypatch):
    """Kaggle run 1: after one OOM every later config OOMed, because the failed step's graph stayed alive."""
    run = sp.StepRunner(teacher, dev0="cpu", dev1=None, seed=0)
    cfg = sp.StepConfig(method, 32, "feat", 4, 2, 16, 4, 2, 2)
    assert run.run_config(cfg, 1, 1)["status"] == sp.OK
    base = _live_elements()
    orig, calls = sp.cosine_mse_3d, []

    def oom_on_third(*a):                                              # dies after the forward, before backward
        calls.append(1)
        if len(calls) > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. GPU 0")
        return orig(*a)
    monkeypatch.setattr(sp.crop_step, "cosine_mse_3d", oom_on_third)   # T15: the loss lives in crop_step
    assert run.run_config(cfg, 1, 1)["status"] == sp.OOM
    assert _live_elements() - base == 0


def test_offloader_hooks_same_grads():
    torch.manual_seed(0)
    x = torch.randn(4, 8, requires_grad=True)
    w = torch.randn(8, 8, requires_grad=True)
    f = lambda: (torch.nn.functional.silu(x @ w).exp() * x.sum()).sum()
    f().backward()
    g0 = (x.grad.clone(), w.grad.clone())
    x.grad = w.grad = None
    with sp.Offloader("cpu").hooks():
        y = f()
    y.backward()
    assert torch.equal(x.grad, g0[0]) and torch.equal(w.grad, g0[1])
