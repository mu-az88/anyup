"""tests/test_drive_sync.py — T25: upload, download, resume choice, upload timing (CPU; a local folder plays Drive)."""
import os
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

sys.path.insert(0, ".")
from anyup import drive_sync as ds
from anyup.data.training.crop_train import CropTrainConfig

TOKEN = '{"access_token":"a=b","refresh_token":"r","expiry":"2026-12-28T00:00:00Z"}'


def _rclone():
    exe = Path(ds.TOOL_DIR) / "rclone"                               # installed by the notebook's cell 2
    return str(exe) if exe.exists() else shutil.which("rclone")


needs_rclone = pytest.mark.skipif(_rclone() is None, reason="rclone not installed (the notebook installs it)")


@pytest.fixture
def drive(tmp_path):
    return ds.DriveSync(str(tmp_path / "remote"), _rclone())


def _run_folder(tmp_path):
    out = tmp_path / "work" / "r1_x"
    for name, data in {"checkpoints/anyup3d_step250.pth": b"a" * 1000, "checkpoints/anyup3d_step500.part": b"half",
                       "logs/steps.csv": b"step\n1\n", "smoke/train.log": b"smoke", "train.log": b"log\n"}.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(data)
    return out


@needs_rclone
def test_push_then_pull_restores_the_run_and_deletes_nothing(tmp_path, drive):
    drive.check()
    out, remote = _run_folder(tmp_path), tmp_path / "remote" / "r1_x"
    assert drive.pull(out) is False                                  # not on Drive yet
    assert drive.push(out)
    files = lambda d: sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
    want = ["checkpoints/anyup3d_step250.pth", "logs/steps.csv", "train.log"]
    assert files(remote) == want                                     # no smoke/, no .part
    shutil.rmtree(out)
    assert drive.push(out) is False                                  # missing folder: warning, no exception
    out.mkdir()
    assert drive.push(out)
    assert files(remote) == want                                     # an empty local folder removes nothing
    assert drive.pull(out)
    assert files(out) == want
    assert (out / "checkpoints/anyup3d_step250.pth").read_bytes() == b"a" * 1000


@needs_rclone
def test_pull_keeps_newer_local_files(tmp_path, drive):
    out = _run_folder(tmp_path)
    drive.push(out)
    (out / "train.log").write_text("log\nnewer\n")
    os.utime(out / "train.log", (2e9, 2e9))
    drive.pull(out)
    assert (out / "train.log").read_text() == "log\nnewer\n"


@needs_rclone
def test_pull_include_takes_only_the_named_files(tmp_path, drive):
    out = _run_folder(tmp_path)
    drive.push(out)
    shutil.rmtree(out)
    assert drive.pull(out, include=["logs/steps.csv", "train.log"])
    assert sorted(p.name for p in out.rglob("*") if p.is_file()) == ["steps.csv", "train.log"]


@needs_rclone
def test_pull_error_is_not_taken_for_a_new_run(tmp_path):
    with pytest.raises(RuntimeError, match="cannot list"):
        ds.DriveSync("nosuchremote:x", _rclone(), str(tmp_path / "none.conf")).pull(tmp_path / "r1_x")


def test_parse_conf_lines_and_one_line():
    text = f"[gdrive]\ntype = drive\nscope = drive.file\ntoken = {TOKEN}\nteam_drive = \n"
    want = ("gdrive", f"[gdrive]\ntype = drive\nscope = drive.file\ntoken = {TOKEN}\n")
    assert ds.parse_conf(text) == want
    assert ds.parse_conf(text.replace("\n", " ")) == want
    with pytest.raises(ValueError, match="no \\[name\\]"):
        ds.parse_conf("hello")
    with pytest.raises(ValueError, match="token") as e:
        ds.parse_conf("[gdrive]\ntype = drive\nclient_secret = hidden\n")
    assert "hidden" not in str(e.value)                              # the login never reaches the notebook output


def test_find_resume_newest_step_and_config_check(tmp_path):
    import torch
    cfg = CropTrainConfig()
    assert ds.find_resume(tmp_path, cfg) == (None, 0)
    (tmp_path / "checkpoints").mkdir()
    for s in (750, 1000):                                            # "750" > "1000" as text
        torch.save({"cfg": asdict(cfg)}, tmp_path / "checkpoints" / f"anyup3d_step{s}.pth")
    path, step = ds.find_resume(tmp_path, replace(cfg, data_root="/other", stop_at_step=6000, num_workers=1))
    assert step == 1000 and path.endswith("anyup3d_step1000.pth")
    with pytest.raises(ValueError, match="'lr'"):
        ds.find_resume(tmp_path, replace(cfg, lr=1e-4))


class FakeDrive:
    def __init__(self, ok=True):
        self.logs, self.ok = [], ok

    def push(self, out):
        self.logs.append((Path(out) / "train.log").read_text())
        return self.ok


def _script(tmp_path, steps, end=""):
    f = tmp_path / "fake_train.py"
    f.write_text(f"import time\nfor s in {steps}:\n    print(f'[train] validation at step {{s}}: rec 0.2', flush=True)\n"
                 f"    time.sleep(0.3)\n{end}\n")
    return [sys.executable, str(f)]


@pytest.mark.parametrize("ok", [True, False])                        # a failing upload must not stop the training
def test_uploads_every_500_and_at_the_end_and_appends_the_log(tmp_path, ok):
    out, d = tmp_path / "run", FakeDrive(ok)
    out.mkdir()
    (out / "train.log").write_text("first session\n")
    ds.run_and_sync(_script(tmp_path, [250, 500, 750, 1000]), out, d, every=500)
    assert len(d.logs) == 3                                          # 500, 1000, end
    assert "step 500:" in d.logs[0] and "step 750:" not in d.logs[0]
    assert d.logs[-1].startswith("first session\n") and "step 1000:" in d.logs[-1]


def test_crash_still_uploads_then_raises(tmp_path):
    d = FakeDrive()
    with pytest.raises(RuntimeError, match="exit code 1"):
        ds.run_and_sync(_script(tmp_path, [250], "raise ValueError('boom')"), tmp_path / "run", d)
    assert len(d.logs) == 1 and "boom" in d.logs[0]


def test_manual_stop_ends_the_training_and_uploads(tmp_path, monkeypatch):
    d, procs, popen = FakeDrive(), [], ds.subprocess.Popen
    monkeypatch.setattr(ds.subprocess, "Popen", lambda *a, **k: procs.append(popen(*a, **k)) or procs[-1])

    def stop(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr("builtins.print", stop)                      # as if Stop was pressed at the first line
    cmd = _script(tmp_path, [250], "time.sleep(60)")
    with pytest.raises(KeyboardInterrupt):
        ds.run_and_sync(cmd, tmp_path / "run", d)
    assert procs[0].poll() is not None and len(d.logs) == 1
