"""T18: the parts of anyup.benchmarks that are ours. CPU, no download."""
import ast
import inspect
import json
import os
import struct
import zlib
from io import BytesIO

import numpy as np
import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("cv2")
from anyup.benchmarks import check_c, difftrack as dt
from anyup.benchmarks import rvm_label_prop as lp
from anyup.benchmarks import videomae_official as vm
from anyup.benchmarks.slot import Slot


def official_propagation_cpu():
    """The official function; it names 'cuda' in one line, which is the only thing changed here."""
    src = inspect.getsource(lp.label_propagation)
    assert src.count("'cuda'") == 1
    ns = dict(vars(lp))
    exec(src.replace("'cuda'", "'cpu'"), ns)
    return ns["label_propagation"]


@pytest.mark.parametrize("T,n_context,radius", [(5, 20, 4), (14, 6, 4), (14, 6, 100)])
def test_fast_equals_official_propagation(T, n_context, radius):
    # n_context + 1 >= topk: the copies of frame 0 in the queue tie, and only then do they all carry the same label
    g = torch.Generator().manual_seed(0)
    h, w, C, K = 10, 14, 16, 3
    feats = F.normalize(torch.randn(1, h, w, C, generator=g) + 0.5 * torch.randn(T, h, w, C, generator=g), dim=-1)
    heat = torch.rand(h, w, K, generator=g)
    ref = official_propagation_cpu()(feats, heat, n_context=n_context, topk=7, radius=radius)
    for kw in (dict(tile=3), dict(tile=100), dict(tile=3, devices=["cpu", "cpu"]), dict(tile=5, shortlist=32)):
        out = lp.propagate_fast(feats, heat, n_context=n_context, topk=7, radius=radius, **{"devices": ["cpu"], **kw})
        assert torch.allclose(out, ref, atol=1e-4), f"{kw}: max difference {(out - ref).abs().max()}"


def test_vendored_code_is_the_notebook():
    repo = os.environ.get("RVM_REPO")
    if not repo:
        pytest.skip("RVM_REPO (clone of google-deepmind/representations4d) not set")
    cells = json.load(open(os.path.join(repo, "colabs/rvm_evaluation_demo.ipynb")))["cells"]

    def funcs(src):
        src = "\n".join(x for x in src.split("\n") if not x.startswith(("%", "!")))
        return {n.name: ast.dump(n) for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for module, idx in ((lp, (16, 20, 21)), (vm, (29,))):
        ours = funcs(inspect.getsource(module).split("# PART 2: ours")[0])
        official = {}
        for i in idx:
            official.update(funcs("".join(cells[i]["source"])))
        common = set(ours) & set(official)
        assert len(common) >= 8
        assert [k for k in common if ours[k] != official[k]] == []


def test_builtin_attention_equals_official():
    torch.manual_seed(0)
    a = vm.Attention(32, num_heads=4, qkv_bias=True).eval()
    torch.nn.init.normal_(a.q_bias), torch.nn.init.normal_(a.v_bias)
    x = torch.randn(2, 50, 32)
    ref = a(x)
    vm.builtin_attention(a)
    assert torch.allclose(a(x), ref, atol=1e-5)
    with pytest.raises(RuntimeError):
        vm.builtin_attention(torch.nn.Linear(2, 2))


class FakeMAE(torch.nn.Module):
    def forward(self, x):                                    # (1, 3, 16, H, W) → (1, 8·h·w, 4): mean colour of each patch + 1 channel
        f = F.avg_pool3d(x, (2, 16, 16))
        f = torch.cat([f, f.mean(1, keepdim=True)], 1)
        return f.flatten(2).transpose(1, 2)


def test_extract_features_shapes_and_slot():
    video = np.random.default_rng(0).integers(0, 255, (19, 64, 96, 3), dtype=np.uint8)
    ref = vm.extract_features(FakeMAE(), video, device="cpu")
    assert ref.shape == (19, 4, 6, 4)
    same = vm.extract_features(FakeMAE(), video, slot=Slot("bilinear", 1, 8, 2, device="cpu"), device="cpu")
    assert torch.equal(same, ref)
    up = vm.extract_features(FakeMAE(), video, slot=Slot("bilinear", 4, 3, 2, device="cpu"), device="cpu", keep_on="cpu")
    assert up.shape == (19, 16, 24, 4)


def test_slot_refuses_wrong_guide_count():
    with pytest.raises(ValueError, match="guide frames"):
        Slot("bilinear", 4, 3, 2, device="cpu")(torch.zeros(8, 4, 5, 5), torch.zeros(8, 3, 20, 20))


# --------------------------------------------------------------------------- DiffTrack

def test_chunk_plan_covers_every_frame():
    for T in (25, 50, 70, 104):
        plan = dt.chunk_plan(T)
        assert {i for p in plan for i in p} >= set(range(1, T))
        assert all(len(p) <= 12 and max(p) < T for p in plan)


def fake_video(T=25, heads=3, d=32, shift=(2, 1)):
    """Descriptors that move by `shift` cells (x, y) from frame 0 to every other frame."""
    h, w = 30, 45
    g = torch.Generator().manual_seed(0)
    base = F.normalize(torch.randn(heads, h, w, d, generator=g), dim=-1) * 8      # a cell matches itself best
    moved = torch.roll(base, (shift[1], shift[0]), (1, 2))
    chunks = []
    for idx in dt.chunk_plan(T):
        q = torch.stack([base] + [moved] * len(idx), 1).flatten(2, 3)                  # (heads, f, h·w, d)
        chunks.append(dict(q=q, k=q.clone(), frames=torch.rand(len(idx) + 1, 3, 48, 72)))
    n = 6
    xy = torch.stack([torch.linspace(100, 560, n), torch.linspace(80, 380, n)], -1)
    return dict(chunks=chunks, query_points=torch.cat([torch.zeros(n, 1), xy], 1)[None].numpy(), pred_tracks=np.zeros((1, n, T, 2)))


def reference_track(video, T):
    """Frame by frame with the official formulas of evaluate_tapvid.main (dense cost, argmax map, grid_sample)."""
    h, w = 30, 45
    xy = torch.as_tensor(video["query_points"])[0, :, 1:].float() / 16
    m = 720 / (64 * 16)
    grid = torch.stack([xy[:, 0] / (w - m) * 2 - 1, xy[:, 1] / (h - m) * 2 - 1], -1).view(1, -1, 1, 2)
    per_frame = {}
    for idx, c in zip(dt.chunk_plan(T), video["chunks"]):
        for j, frame in enumerate(idx, 1):
            q, k, s = c["q"], c["k"], len(c["q"]) ** 0.5
            tts = (q[:, 0] @ k[:, j].transpose(1, 2) / s).softmax(-1).mean(0)
            stt = (q[:, j] @ k[:, 0].transpose(1, 2) / s).softmax(-1).mean(0)
            per_frame.setdefault(frame, []).append((tts.T + stt) / 2)
    out = [xy]
    for frame in sorted(per_frame):
        best = torch.stack(per_frame[frame]).mean(0).softmax(0).max(0).indices
        maps = torch.stack([best % w, best // w]).float().view(1, 2, h, w)
        out.append(F.grid_sample(maps, grid, mode="bilinear", align_corners=True)[0, :, :, 0].T)
    return torch.stack(out, 1).numpy()[None] * 16 * np.array([256 / 720, 256 / 480])


@pytest.mark.parametrize("border", [False, True])
def test_track_equals_official_formulas(border):
    v = fake_video()
    if border:
        v["query_points"][0, -1, 1:] = (719, 479)                                      # the official zero padding acts here
    ref = reference_track(v, 25)
    assert np.abs(dt.track(v, device="cpu") - ref).max() < 1e-2
    assert np.abs(dt.track(v, device="cpu", block=100) - ref).max() < 1e-2


def test_track_follows_the_shift_on_a_fine_grid():
    v = fake_video(shift=(2, 1))
    nearest = lambda x, guide: x.repeat_interleave(2, -1).repeat_interleave(2, -2)
    t = dt.track(v, factor=2, slot=nearest, device="cpu")[0]
    move = (t[:, 1:] - t[:, :1]) * np.array([720 / 256, 480 / 256]) / 16               # coarse cells
    assert np.abs(move - np.array([2, 1])).max() < 1.0                                 # within one cell: two fine cells tie


# --------------------------------------------------------------------------- 4DS depth

def test_absrel():
    gt = np.array([[1.0, 2.0, 0.0, 20.0]])
    assert check_c.absrel_x10(np.array([[1.1, 1.8, 5.0, 5.0]]), gt) == pytest.approx(1.0)


def test_read_sens(tmp_path):
    from PIL import Image
    path, n = tmp_path / "s.sens", 40
    with open(path, "wb") as f:
        f.write(struct.pack("<IQ", 4, 3) + b"abc" + b"\0" * 256 + struct.pack("<iiIIIIfQ", 2, 1, 64, 48, 32, 24, 1000.0, n))
        for i in range(n):
            b = BytesIO()
            Image.new("RGB", (64, 48), (i, 0, 0)).save(b, "JPEG")
            d = zlib.compress(np.full((24, 32), 1000 + i, np.uint16).tobytes())
            f.write(b"\0" * 64 + struct.pack("<QQQQ", 0, 0, len(b.getvalue()), len(d)) + b.getvalue() + d)
    video, depth = check_c.scannet_clip(str(path), start=3, stride=2)
    assert video.shape == (16, 224, 224, 3) and depth.shape == (16, 224, 224)
    assert np.allclose(depth[:, 0, 0], (1000 + 3 + 2 * np.arange(16)) / 1000)


# --------------------------------------------------------------------------- final notebooks (T19–T21)

def test_extract_features_cache_gives_the_same_features():
    video = np.random.default_rng(0).integers(0, 255, (19, 64, 96, 3), dtype=np.uint8)
    cache, model = {}, FakeMAE()
    ref = vm.extract_features(model, video, device="cpu")
    vm.extract_features(model, video, device="cpu", cache=cache)
    assert sorted(cache) == [0, 16]
    assert torch.equal(vm.extract_features(None, video, device="cpu", cache=cache), ref)      # model not needed any more


def test_results_resume(tmp_path):
    from anyup.benchmarks.results import Results, method_label
    s = dict(benchmark="A", factor=4)
    old = Results(tmp_path / "in" / "run1", s)
    old.save("jhmdb", "none", "pour/x", {"v": 1})
    new = Results(tmp_path / "out", s, search=str(tmp_path / "in"))
    assert new.has("jhmdb", "none", "pour/x") and new.load("jhmdb", "none", ["pour/x", "y"]) == {"pour/x": {"v": 1}}
    other = Results(tmp_path / "out2", dict(s, factor=2), search=str(tmp_path / "in"))
    assert not other.has("jhmdb", "none", "pour/x")                                           # other settings never mix
    with pytest.raises(ValueError):
        Results(tmp_path / "out", dict(s, factor=2))
    assert method_label("anyup3d", "/a/step9.pth") == "anyup3d@step9" and method_label("anyup2d", "/a/b.pth") == "anyup2d"


def test_summaries_add_up_over_clips():
    a, b = np.zeros((20, 20)), np.zeros((20, 20))
    a[0, 0], b[0, 0], b[1, 0], b[1, 1] = 10, 5, 5, 5
    assert lp.summarize("vip", [dict(hist=a.tolist()), dict(hist=b.tolist())])["mIoU"] == pytest.approx((15 / 20 + 5 / 10) / 2)
    d = lp.summarize("davis", [dict(J=[1.0, 0.0], F=[1.0, 0.0]), dict(J=[1.0], F=[0.0])])     # mean over objects, not clips
    assert d["J&F-Mean"] == pytest.approx(0.5) and d["J-Mean"] == pytest.approx(2 / 3)
    j = lp.summarize("jhmdb", [dict(dist=[[0.05]] * 15), dict(dist=[[0.5]] + [[]] * 14)])
    assert j["PCK@0.1"] == pytest.approx((50 + 14 * 100) / 15)


def test_run_official_resumes_with_the_same_random_numbers(monkeypatch, tmp_path):
    import types

    class Data:
        def __init__(self, args):
            self.video_names = ["a", "b", "c", "d"]

        def __len__(self):
            return 4

        def __getitem__(self, i):
            return i

    def process_chunk(generator, first_frame, chunk_video):
        return torch.randn(1, 2, 3, 4, 5, generator=generator), torch.zeros(1, 2, 3, 4, 5)
    metrics = lambda *a: {"average_pts_within_thresh": [0.5], **{f"pts_within_{t}": [0.5] for t in (1, 2, 4, 8, 16)}}
    et = types.SimpleNamespace(load_pipe=None, TAPVid=Data, process_chunk=process_chunk, compute_tapvid_metrics=metrics)

    def main(args):
        generator, data = torch.manual_seed(42), et.TAPVid(args)
        for k in range(len(data)):
            for _ in range(data[k] + 1):                                                       # video i has i + 1 chunks
                et.process_chunk(generator=generator, first_frame=torch.zeros(1, 1, 3, 2, 2), chunk_video=torch.zeros(1, 2, 3, 2, 2))
            et.compute_tapvid_metrics(*[np.zeros((1, 1, 3, 2))] * 5, "first")
    et.main = main
    fake_load = lambda *a: None
    fake_load.workarounds = []
    monkeypatch.setattr(dt, "load_pipe", fake_load)
    full = dt.run_official(et, "", str(tmp_path), None)["videos"]
    states, seen = {v["index"] + 1: v["next_state"] for v in full}, []
    dt.run_official(et, "", str(tmp_path), None, todo=[1, 3], states=states, on_video=lambda v: seen.append(v))
    assert [v["name"] for v in seen] == ["b", "d"]
    for v in seen:
        assert all(torch.equal(x["q"], y["q"]) for x, y in zip(v["chunks"], full[v["index"]]["chunks"]))
    seen.clear()
    dt.run_official(et, "", str(tmp_path), None, on_video=lambda v: seen.append(v) or len(seen) == 2)
    assert len(seen) == 2                                                                      # stopped on request
    with pytest.raises(RuntimeError, match="random state"):
        dt.run_official(et, "", str(tmp_path), None, todo=[2], states={})
