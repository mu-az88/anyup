"""tests/test_crop_step.py — T15 crop-as-target step module (CPU only, tiny random VideoMAE)."""
import sys

import pytest
import torch

sys.path.insert(0, ".")
from anyup.data.training import crop_step as cs
from anyup.model import AnyUp


def _tiny_teacher():
    from transformers import VideoMAEConfig, VideoMAEModel
    cfg = VideoMAEConfig(image_size=32, patch_size=16, num_frames=16, tubelet_size=2, hidden_size=32,
                         num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)
    torch.manual_seed(0)
    return cs.Teacher(VideoMAEModel(cfg), "cpu")


@pytest.fixture(scope="module")
def teacher():
    return _tiny_teacher()


def _student(ckpt=False, seed=0):
    torch.manual_seed(seed)
    a = AnyUp(**cs.MODEL_KWARGS)
    if ckpt:
        cs.apply_checkpointing(a)
    return cs.StudentStep(a).train()


def _losses(teacher, view, offsets, **kw):
    kw.setdefault("guide_aug_fn", lambda g: g * 0.9 + 0.05)       # deterministic stand-in for the 2D list
    args = dict(T=4, r=2, guide_px=16, sc="guide", sc_out=8, lambdas=cs.LAMBDAS)
    args.update(kw)
    return cs.crop_losses(teacher, _student(), view, offsets, **args)


def test_take_picks_each_items_window():
    f = torch.arange(2 * 1 * 8).float().view(2, 1, 8, 1, 1)              # (Bc, C, 8 tubelets, 1, 1)
    out = cs._take(f, clip_idx=[1, 0, 1], tok0=[0, 3, 6], t_tok=2)
    assert out.shape == (3, 1, 2, 1, 1)
    assert out.flatten().tolist() == [8, 9, 3, 4, 14, 15]


def test_two_windows_share_the_clip_teacher_passes(teacher):
    """Two windows of one clip (Q6 B) = the same two windows taken from two copies of that clip (Q6 A layout)."""
    teacher.set_grid(2)
    gen = torch.Generator().manual_seed(0)
    view = torch.rand(1, 16, 3, 64, 64, generator=gen)                    # one clip, tp 32, r 2
    offs = cs.sample_offsets(2, 1, 2, 2, gen)                             # (K, Bc=1, 2)
    shared = _losses(teacher, view, offs, f0=[0, 8], clip_idx=[0, 0])
    copied = _losses(teacher, view.repeat(2, 1, 1, 1, 1), offs.repeat(1, 2, 1), f0=[0, 8], clip_idx=[0, 1])
    for k in ("rec", "inp", "sc", "temporal", "total"):          # teacher batch 1 vs 2: float rounding only
        assert torch.allclose(shared[k], copied[k], rtol=1e-5, atol=1e-7), (k, shared[k], copied[k])
    assert shared["temporal"] > 0                                          # 2 tubelets: temporal term is on


def test_window_changes_the_loss(teacher):
    teacher.set_grid(2)
    gen = torch.Generator().manual_seed(1)
    view = torch.rand(1, 16, 3, 64, 64, generator=gen)
    offs = cs.sample_offsets(1, 1, 2, 2, gen)
    assert not torch.equal(_losses(teacher, view, offs, f0=[0])["rec"], _losses(teacher, view, offs, f0=[12])["rec"])


def test_bad_windows_refused(teacher):
    teacher.set_grid(2)
    view, offs = torch.rand(1, 16, 3, 64, 64), torch.zeros(1, 1, 2, dtype=torch.long)
    for f0 in ([1], [14], [-2]):                                           # odd, past the end, negative
        with pytest.raises(ValueError, match="bad windows"):
            _losses(teacher, view, offs, f0=f0)
    with pytest.raises(ValueError, match="guide_aug_fn"):
        _losses(teacher, view, offs, guide_aug_fn=None)
    with pytest.raises(ValueError, match="view"):
        _losses(teacher, torch.rand(1, 16, 3, 48, 48), offs)


def test_one_tubelet_has_zero_temporal(teacher):
    teacher.set_grid(2)
    out = _losses(teacher, torch.rand(1, 16, 3, 64, 64), torch.zeros(1, 1, 2, dtype=torch.long), T=2)
    assert out["temporal"].item() == 0
    assert torch.allclose(out["total"], out["rec"] + out["inp"] + out["sc"])


def test_plain_state_dict_strips_wrappers():
    torch.manual_seed(0)
    plain = AnyUp(**cs.MODEL_KWARGS)
    ref = plain.state_dict()
    torch.manual_seed(0)
    wrapped = cs.StudentStep(cs.apply_checkpointing(AnyUp(**cs.MODEL_KWARGS)))
    holder = torch.nn.Module()
    holder.module = wrapped                                                 # DDP's attribute name
    got = cs.plain_state_dict(holder)
    assert list(got) == list(ref)
    assert all(torch.equal(got[k], ref[k]) for k in ref)
    AnyUp(**cs.MODEL_KWARGS).load_state_dict(got)                           # loads into a plain model (strict)


def test_guide_augment_same_draw_on_every_frame():
    pytest.importorskip("torchvision")
    frame = (torch.rand(1, 3, 32, 32) * 0.8 + 0.1)
    clip = frame.repeat(4, 1, 1, 1)                                         # 4 identical frames, [0, 1]
    aug = cs.build_guide_augment(noise=False)
    changed = 0
    for seed in range(20):                                                  # many draws: every op gets exercised
        torch.manual_seed(seed)
        out = cs.augment_guide_frames(clip, aug, 16)                       # (T, 3, G, G)
        assert out.shape == (4, 3, 16, 16) and out.dtype == torch.float32
        assert all(torch.equal(out[0], out[t]) for t in range(1, 4)), seed
        changed += not torch.allclose(out[0], cs.augment_guide_frames(frame, torch.nn.Identity(), 16)[0])
    assert changed >= 10                                                    # it really changes the guide


def test_guide_augment_seeded_and_identity_path():
    pytest.importorskip("torchvision")
    clip = torch.rand(2, 3, 32, 32)
    aug = cs.build_guide_augment()
    torch.manual_seed(3)
    a = cs.augment_guide_frames(clip, aug, 16)
    torch.manual_seed(3)
    assert torch.equal(a, cs.augment_guide_frames(clip, aug, 16))
    # no augmentation: plain resize + ImageNet normalization (the un-augmented guide, up to uint8 rounding)
    ident = cs.augment_guide_frames(clip, lambda x: x.float() / 255, 32)
    mean = torch.tensor(cs.IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(cs.IMAGENET_STD).view(1, 3, 1, 1)
    assert torch.allclose(ident, (clip - mean) / std, atol=0.5 / 255 / min(cs.IMAGENET_STD) + 1e-6)


@pytest.mark.parametrize("sc,sc_out", [("guide", 8), ("feat", 8), ("guide", 4)])
def test_only_out_proj_gets_no_gradient(teacher, sc, sc_out):
    """freeze_unused relies on this: after a full step's backward, exactly the cross-attention out_proj has no
    gradient (AnyUp uses only the attention weights). If this changes, DDP needs find_unused_parameters."""
    teacher.set_grid(2)
    st = _student(ckpt=True)
    out = cs.crop_losses(teacher, st, torch.rand(1, 16, 3, 64, 64), torch.zeros(2, 1, 2, dtype=torch.long), T=4,
                         r=2, guide_px=16, sc=sc, sc_out=sc_out, lambdas=cs.LAMBDAS, guide_aug_fn=lambda g: g * 0.9)
    out["total"].backward()
    no_grad = sorted(n for n, p in st.named_parameters() if p.grad is None)
    assert no_grad == ["anyup.cross_decode.m.cross_attn.attention.out_proj.bias",
                       "anyup.cross_decode.m.cross_attn.attention.out_proj.weight"]
    assert sorted(cs.freeze_unused(st)) == no_grad


# ── T08_training: the A' term "tgm_mag" ───────────────────────────────────────────────────────────────
def test_tgm_mag_off_by_default_and_at_zero(teacher):
    """No key / λ 0: "tgm_mag" is a zero and total is the four old terms (bitwise check: T08 log, Step 3)."""
    teacher.set_grid(2)
    view, offs = torch.rand(1, 16, 3, 64, 64), torch.zeros(2, 1, 2, dtype=torch.long)
    for lam in (cs.LAMBDAS, dict(cs.LAMBDAS, tgm_mag=0.0)):
        out = _losses(teacher, view, offs, lambdas=lam)
        assert float(out["tgm_mag"]) == 0.0
        assert float(out["total"]) == float(out["rec"] + out["inp"] + out["sc"] + out["temporal"])


def test_tgm_mag_on_adds_to_total_and_gets_gradient(teacher):
    teacher.set_grid(2)
    view, offs = torch.rand(1, 16, 3, 64, 64), torch.zeros(2, 1, 2, dtype=torch.long)
    off = _losses(teacher, view, offs)
    st = _student()
    on = cs.crop_losses(teacher, st, view, offs, T=4, r=2, guide_px=16, sc="guide", sc_out=8,
                        lambdas=dict(cs.LAMBDAS, tgm_mag=0.5), guide_aug_fn=lambda g: g * 0.9 + 0.05)
    assert float(on["tgm_mag"]) > 0
    for k in ("rec", "inp", "sc", "temporal"):                     # same student seed and inputs: other terms equal
        assert torch.allclose(on[k], off[k]), k
    assert torch.allclose(on["total"], off["total"] + on["tgm_mag"])
    on["tgm_mag"].backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in st.parameters())


def test_tgm_mag_zero_for_one_tubelet(teacher):
    teacher.set_grid(2)
    out = _losses(teacher, torch.rand(1, 16, 3, 64, 64), torch.zeros(2, 1, 2, dtype=torch.long), T=2,
                  lambdas=dict(cs.LAMBDAS, tgm_mag=0.5))
    assert float(out["tgm_mag"]) == 0.0
