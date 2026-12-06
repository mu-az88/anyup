import random
import pytest
import torch
from transformers import VideoMAEConfig, VideoMAEModel
from anyup.data.training.teacher import extract_teacher_features, sample_student_window, take_window


@pytest.fixture(scope="module")
def teacher():
    cfg = VideoMAEConfig(num_frames=16, tubelet_size=2, hidden_size=32, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=64)
    return VideoMAEModel(cfg).eval()


@pytest.mark.parametrize("size", [224, 112])
def test_shape(teacher, size):
    assert extract_teacher_features(teacher, torch.randn(1, 16, 3, size, size)).shape == (1, 32, 8, 14, 14)


@pytest.mark.parametrize("t", [2, 4, 8])
def test_rejects_short_clips(teacher, t):
    with pytest.raises(ValueError):
        extract_teacher_features(teacher, torch.randn(1, t, 3, 224, 224))


def test_position_table_unchanged(teacher):
    before = teacher.embeddings.position_embeddings.clone()
    extract_teacher_features(teacher, torch.randn(1, 16, 3, 224, 224))
    assert torch.equal(teacher.embeddings.position_embeddings, before)


@pytest.mark.parametrize("t", [2, 4, 8])
def test_window_aligned_and_in_bounds(t):
    rng = random.Random(0)
    for _ in range(200):
        f0, tok0, n = sample_student_window(t, 16, 2, rng)
        assert f0 == 2 * tok0 and n == t // 2 and tok0 + n <= 8


@pytest.mark.parametrize("t", [2, 4, 8])
def test_frames_match_tokens(t):
    frames = torch.arange(16.).view(1, 16, 1, 1, 1)
    feats = torch.arange(8.).view(1, 1, 8, 1, 1)
    f0, tok0, n = sample_student_window(t, 16, 2, random.Random(1))
    fw, tw = take_window(frames, feats, f0, tok0, n, 2)
    assert torch.equal(fw.flatten()[::2] // 2, tw.flatten())   # tubelet k covers frames 2k, 2k+1
