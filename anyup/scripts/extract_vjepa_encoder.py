"""T22: write V-JEPA 2.1's encoder weights alone, for the training teacher (Kaggle dataset).

The official ViT-L file is 5.2 GB (encoder, predictor, optimizer); the teacher needs only "ema_encoder"
(305 M params, ≈ 1.2 GB fp32). Run once (Kaggle or Colab, CPU is enough), then upload the output file as a
Kaggle dataset and give its path as `teacher_weights` in training/Train_3D_crop.ipynb.

    python -m anyup.scripts.extract_vjepa_encoder --out /kaggle/working/vjepa21_vitl_encoder.pth

Downloads the official file if --official is not given. Checks: the written file loads strictly into the
encoder (the same builder as the teacher and the Exp 3 adapter), and gives the same output as the official
file on one random clip. Prints the SHA-256 to log in T22.
"""
import argparse
import hashlib
from pathlib import Path

import torch

from anyup.backbones import VJEPA_URL, VJEPA21Adapter, build_vjepa21_encoder


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="large", choices=list(VJEPA21Adapter.VARIANTS))
    ap.add_argument("--official", default=None, help="official .pt file; default: download into --cache")
    ap.add_argument("--cache", default="/tmp/vjepa21")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    arch, fname, dim = VJEPA21Adapter.VARIANTS[a.variant]
    official = a.official or f"{a.cache}/{fname}"
    ref = build_vjepa21_encoder(arch, f"{a.cache}/code", official, f"{VJEPA_URL}/{fname}")   # downloads if missing
    sd = {k: v.detach().clone().contiguous() for k, v in ref.state_dict().items()}             # same keys the builder loads
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, out)
    n = sum(v.numel() for v in sd.values())
    print(f"wrote {out}: {len(sd)} tensors, {n / 1e6:.1f} M params, {out.stat().st_size / 2**30:.2f} GiB")

    new = build_vjepa21_encoder(arch, f"{a.cache}/code", str(out))                              # strict load
    torch.manual_seed(0)
    x = torch.randn(1, 3, 16, 64, 64)                                                           # one small clip, CPU
    with torch.no_grad():
        d = (ref.eval()(x) - new.eval()(x)).abs().max().item()
    if d != 0:
        raise RuntimeError(f"extracted encoder differs from the official one: max |Δ| = {d}")
    print(f"check: strict load OK, same output as the official file (max |Δ| = {d}), dim {dim}")
    print(f"SHA-256 {sha256(out)}")


if __name__ == "__main__":
    main()
