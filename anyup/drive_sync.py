"""T25: keep a training run's folder on Google Drive and resume from it (Kaggle cannot mount Drive; uses rclone).

    drive = DriveSync.from_conf(secret_text)              # installs rclone, checks that Drive can be written
    drive.pull(out_dir)                                   # an earlier session's files, if any
    ckpt, step = find_resume(out_dir, cfg)                # newest checkpoint, refused if the settings differ
    run_and_sync(cmd, out_dir, drive, every=500)          # training + an upload after every 500th step's validation

CPU, disk and network only: no GPU memory. Uploads add or update files; nothing on Drive is ever deleted.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import signal
import subprocess
import threading
import time
import urllib.request
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Sequence, Tuple

RCLONE_VERSION = "v1.76.1"
RCLONE_SHA256 = "76e009a1d5d9325eeec3f9e0f6140c48f7b06a8cc66cec4d8ce8f1024ffa6c31"      # linux-amd64.zip
TOOL_DIR = "/tmp/anyup_rclone"           # binary + login. Never under /kaggle/working: that is saved with the version
DRIVE_FOLDER = "anyup3d_kaggle"          # created by rclone in My Drive
EXCLUDE = ("smoke/**", "*.part")         # smoke test output, half-written checkpoints
PUSH_TIMEOUT_S = 1800                    # one upload; a run is ≈ 220 MB per 3000 steps

# may differ between the saved and the new config: paths, logging, run length. Any other field changes the training
RESUME_MAY_DIFFER = {"run_name", "out_dir", "data_root", "resume", "teacher_weights", "model_ckpt_2d",
                     "stop_at_step", "save_every", "val_every", "log_every", "num_workers", "monitor"}
_VAL_LINE = re.compile(r"\[train\] validation at step (\d+):")            # printed by crop_train.run


def install_rclone(tool_dir=TOOL_DIR) -> str:
    """Path of the pinned rclone binary, downloaded once and checked against its SHA-256."""
    exe = Path(tool_dir) / "rclone"
    if not exe.exists():
        url = f"https://downloads.rclone.org/{RCLONE_VERSION}/rclone-{RCLONE_VERSION}-linux-amd64.zip"
        req = urllib.request.Request(url, headers={"User-Agent": "file-download/1.0"})   # Python's default gets a 403
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        got = hashlib.sha256(data).hexdigest()
        if got != RCLONE_SHA256:
            raise RuntimeError(f"[drive] rclone download has the wrong SHA-256 ({got}): not used")
        exe.parent.mkdir(parents=True, exist_ok=True)
        tmp = exe.with_suffix(".part")
        tmp.write_bytes(zipfile.ZipFile(io.BytesIO(data)).read(f"rclone-{RCLONE_VERSION}-linux-amd64/rclone"))
        tmp.chmod(0o755)
        tmp.replace(exe)
    return str(exe)


def parse_conf(text: str) -> Tuple[str, str]:
    """(remote name, config text) from the output of `rclone config show <name>`. Also accepts it on one line
    (a secret field may drop the line breaks). Errors never print the text: it holds the login."""
    m = re.search(r"\[([^\]\s]+)\]", text or "")
    if not m:
        raise ValueError("[drive] RCLONE_CONF has no [name] section: paste the whole output of "
                         "`rclone config show gdrive`")
    keys = r"type|scope|token|client_id|client_secret|root_folder_id|team_drive"
    parts = re.split(rf"(?:^|\s)({keys})\s*=", text[m.end():].split("\n[")[0])
    vals = {k: v.strip() for k, v in zip(parts[1::2], parts[2::2]) if v.strip()}
    missing = [k for k in ("type", "token") if k not in vals]
    if missing:
        raise ValueError(f"[drive] RCLONE_CONF [{m.group(1)}] lacks {missing}: finish the Google login "
                         "(`rclone config create gdrive drive scope drive.file`), then copy it again")
    return m.group(1), f"[{m.group(1)}]\n" + "".join(f"{k} = {v}\n" for k, v in vals.items())


class DriveSync:
    """remote: rclone path of the folder that holds the runs ("gdrive:anyup3d_kaggle"; a local folder in the tests)."""

    def __init__(self, remote: str, rclone: str = "rclone", conf: Optional[str] = None):
        self.remote, self.rclone, self.conf = remote.rstrip("/"), rclone, conf

    @classmethod
    def from_conf(cls, conf_text: str, folder: str = DRIVE_FOLDER, tool_dir=TOOL_DIR) -> "DriveSync":
        name, conf = parse_conf(conf_text)
        exe = install_rclone(tool_dir)
        path = Path(tool_dir) / "rclone.conf"
        path.unlink(missing_ok=True)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(conf)
        d = cls(f"{name}:{folder}", exe, str(path))
        d.check()
        return d

    def _run(self, *args, stdin=None, timeout=PUSH_TIMEOUT_S):
        cmd = [self.rclone] + (["--config", self.conf] if self.conf else []) + list(args)
        return subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout)

    def check(self):
        """Write, read back and remove one small file: fails before the training, not after it."""
        f, text = f"{self.remote}/.check_{time.time_ns()}", "ok"
        for args, stdin in ((("rcat", f), text), (("cat", f), None), (("deletefile", f), None)):
            r = self._run(*args, stdin=stdin, timeout=180)
            if r.returncode or (args[0] == "cat" and r.stdout != text):
                raise RuntimeError(f"[drive] {args[0]} on {self.remote} failed: {r.stderr.strip()[-800:]}")
        print(f"[drive] OK: {self.remote} can be written and read")

    def pull(self, out_dir, include: Sequence[str] = ()) -> bool:
        """Drive's <run> folder -> out_dir; False if Drive has none. Newer local files are kept (cell run twice).
        include: only these files (rclone patterns), e.g. one checkpoint instead of all of them."""
        out_dir = Path(out_dir)
        src = f"{self.remote}/{out_dir.name}"
        r = self._run("lsf", src, timeout=180)
        if r.returncode == 3:                                       # rclone: directory not found = a new run
            return False
        if r.returncode:        # any other error must not look like "new run": that would restart from step 0
            raise RuntimeError(f"[drive] cannot list {src}: {r.stderr.strip()[-800:]}")
        r = self._run("copy", src, str(out_dir), "--update", *(x for i in include for x in ("--include", i)))
        if r.returncode:
            raise RuntimeError(f"[drive] download of {src} failed: {r.stderr.strip()[-800:]}")
        print(f"[drive] downloaded {src} -> {out_dir}")
        return True

    def push(self, out_dir, timeout=PUSH_TIMEOUT_S) -> bool:
        """out_dir -> Drive (new and changed files). Never raises: a network error must not stop the training."""
        out_dir, t0 = Path(out_dir), time.time()
        try:
            r = self._run("copy", str(out_dir), f"{self.remote}/{out_dir.name}",
                          "--local-no-check-updated",               # logs grow while they are being uploaded
                          *(x for e in EXCLUDE for x in ("--exclude", e)), timeout=timeout)
            err = r.stderr.strip()[-800:] if r.returncode else None
        except Exception as e:                                      # noqa: BLE001 — timeout, missing binary
            err = f"{type(e).__name__}: {e}"
        if err is not None:
            print(f"[drive] WARNING: upload failed, tried again at the next one: {err}", flush=True)
            return False
        print(f"[drive] uploaded {out_dir.name} in {time.time() - t0:.0f} s", flush=True)
        return True


def find_resume(out_dir, cfg, load=None) -> Tuple[Optional[str], int]:
    """(newest checkpoint of the run, its step), or (None, 0). Raises if it was trained with other settings."""
    cks = {int(p.stem.split("step")[1]): p for p in (Path(out_dir) / "checkpoints").glob("anyup3d_step*.pth")}
    if not cks:
        return None, 0
    step = max(cks)
    if load is None:
        import torch
        load = lambda p: torch.load(p, map_location="cpu", weights_only=True)          # noqa: E731
    old, new = load(cks[step])["cfg"], asdict(cfg)
    diff = {k: (old[k], new[k]) for k in new if k in old and k not in RESUME_MAY_DIFFER and old[k] != new[k]}
    if diff:
        raise ValueError(f"[resume] {cks[step]} was trained with other settings (saved, now): {diff}. Restore them, "
                         "or set RUN_TAG in cell 2 to start a new folder")
    unknown = sorted(set(new) - set(old) - RESUME_MAY_DIFFER)
    if unknown:
        print(f"[resume] WARNING: the checkpoint is older than these settings, not compared: {unknown}")
    return str(cks[step]), step


class _Uploader(threading.Thread):
    """Uploads in the background, one at a time; requests during an upload are merged into one more."""

    def __init__(self, drive, out_dir):
        super().__init__(daemon=True)
        self.drive, self.out_dir, self.wake, self.stop = drive, out_dir, threading.Event(), False

    def run(self):
        while True:
            self.wake.wait()
            self.wake.clear()
            if self.stop:
                return
            self.drive.push(self.out_dir)

    def finish(self):
        self.stop = True
        self.wake.set()
        self.join()                      # bounded: an upload in progress ends after PUSH_TIMEOUT_S at the latest


def _stop_process(p, grace_s=60):
    """End torchrun and its workers (it forwards SIGTERM and waits up to 30 s for them)."""
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(grace_s)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def run_and_sync(cmd: Sequence[str], out_dir, drive: Optional[DriveSync] = None, every: int = 500, cwd=None):
    """Run the training command: output is printed and appended to <out_dir>/train.log (a resumed run keeps the
    earlier part). Uploads after the validation of every `every`-th step, and once more at the end, also after a
    crash or a manual stop. every: must be a multiple of cfg.val_every. drive None = no uploads."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    up = _Uploader(drive, out_dir) if drive else None
    if up:
        up.start()
    p = subprocess.Popen(list(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                         cwd=cwd, start_new_session=True)
    try:
        with open(out_dir / "train.log", "a") as log:
            for line in p.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                m = _VAL_LINE.search(line)
                if up and m and int(m.group(1)) % every == 0:
                    up.wake.set()
        rc = p.wait()
    finally:
        _stop_process(p)
        if up:
            up.finish()
            if not drive.push(out_dir):
                print(f"[drive] LAST UPLOAD FAILED: the newest files are only in {out_dir}. Run "
                      "drive.push(OUT) again before closing the session", flush=True)
    if rc:
        raise RuntimeError(f"the run did not finish (exit code {rc}): see the log above. Start the notebook again "
                           "with the same RUN to continue from the last checkpoint")
