"""
T18, benchmark C: 4DS-B-dist-e depth. JAX and PyTorch live in different environments, so it runs in three steps that
exchange .npz files in --work:

    encode   (JAX)     official model on each clip; features and official depth
    upsample (PyTorch) the AnyUp slot
    readout  (JAX)     the official readout on the upsampled features; checks and AbsRel

ScanNet scenes (--scannet, optional): a folder with color/ and depth/ images, or an original .sens file.
"""

from __future__ import annotations

import argparse
import glob
import os
import struct
import zlib
from io import BytesIO

import numpy as np

from anyup.benchmarks.report import Report

SIZE, T = 224, 16                          # official input: 16 frames, 224×224
METHODS = ("bilinear", "anyup2d", "anyup3d")
PAPER_ABSREL_X10 = 1.21                    # Scaling 4D Representations, Table 2, 4DS-B-dist-e, ScanNet, frozen


# --------------------------------------------------------------------------- ScanNet input

def read_sens(path, wanted):
    """ScanNet .sens (version 4): the colour (RGB) and depth (metres) images of the wanted frame numbers."""
    from PIL import Image
    wanted, out = sorted(wanted), []
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
        version = rd("I")[0]
        if version != 4:
            raise ValueError(f"{path}: .sens version {version}, expected 4")
        f.read(rd("Q")[0])                                    # sensor name
        f.read(4 * 16 * 4)                                    # four 4×4 camera matrices
        color_codec, depth_codec = rd("ii")                   # 2 = jpeg; 1 = zlib, 16 bit
        _, _, dw, dh = rd("IIII")
        shift, n = rd("f")[0], rd("Q")[0]
        if color_codec != 2 or depth_codec != 1:
            raise ValueError(f"{path}: unexpected compression (colour {color_codec}, depth {depth_codec})")
        if wanted[-1] >= n:
            raise ValueError(f"{path}: frame {wanted[-1]} wanted, the file has {n}")
        for i in range(wanted[-1] + 1):
            f.read(16 * 4 + 2 * 8)                            # pose, two time stamps
            nc, nd = rd("QQ")
            c, d = f.read(nc), f.read(nd)
            if i in wanted:
                depth = np.frombuffer(zlib.decompress(d), np.uint16).reshape(dh, dw) / shift
                out.append((np.array(Image.open(BytesIO(c)).convert("RGB")), depth.astype(np.float32)))
    return [x[0] for x in out], [x[1] for x in out]


def scannet_clip(path, start, stride):
    """16 frames → video (16, 224, 224, 3) in [0, 1], depth (16, 224, 224) in metres. Short side to 224, then a centre crop."""
    from PIL import Image
    ids = [start + i * stride for i in range(T)]
    if path.endswith(".sens"):
        rgb, depth = read_sens(path, ids)
    else:
        num = lambda p: int(os.path.splitext(os.path.basename(p))[0])
        cs = {num(p): p for e in ("jpg", "png") for p in glob.glob(os.path.join(path, "color", f"*.{e}"))}
        ds = {num(p): p for p in glob.glob(os.path.join(path, "depth", "*.png"))}
        common = sorted(set(cs) & set(ds))
        if len(common) <= ids[-1]:
            raise ValueError(f"{path}: {len(common)} frames with colour and depth, frame {ids[-1]} wanted")
        rgb = [np.array(Image.open(cs[common[i]]).convert("RGB")) for i in ids]
        depth = [np.array(Image.open(ds[common[i]])).astype(np.float32) / 1000 for i in ids]        # stored in millimetres

    def fit(a, mode):
        im = Image.fromarray(a)
        s = SIZE / min(im.size)
        im = im.resize((max(SIZE, round(im.width * s)), max(SIZE, round(im.height * s))), mode)
        x, y = (im.width - SIZE) // 2, (im.height - SIZE) // 2
        return np.array(im.crop((x, y, x + SIZE, y + SIZE)))
    video = np.stack([fit(a, Image.BILINEAR) for a in rgb]).astype(np.float32) / 255
    return video, np.stack([fit(d, Image.NEAREST) for d in depth])


def absrel_x10(pred, gt):
    """mean |pred − gt| / gt over valid depths (0.001, 10) m, times 10 as in the paper's table."""
    ok = (gt > 0.001) & (gt < 10)
    return float((np.abs(pred - gt)[ok] / gt[ok]).mean() * 10)


# --------------------------------------------------------------------------- the official model, in parts

class FourDS:
    """Model definition of colabs/scaling4d_depth_demo.ipynb."""

    def __init__(self, ckpt):
        import jax.numpy as jnp
        from flax import linen as nn
        from kauldron.modules import pos_embeddings
        from kauldron.modules import vit as kd_vit
        from representations4d.models import model as model_lib
        from representations4d.models import readout
        from representations4d.utils import checkpoint_utils
        self.readout_lib = readout
        self.encoder = model_lib.Model(
            encoder=model_lib.Tokenizer(
                patch_embedding=model_lib.PatchEmbedding(patch_size=(2, 16, 16), num_features=kd_vit.VIT_SIZES["B"][0]),
                posenc=pos_embeddings.LearnedEmbedding(dtype=jnp.float32), posenc_axes=(-4, -3, -2)),
            processor=model_lib.GeneralizedTransformer.from_variant_str(variant_str="B", dtype=jnp.float32))
        to_readout = model_lib.EncoderToReadout(embedding_shape=(8, 14, 14), readout_depth=0.95, num_input_frames=T)
        head = readout.AttentionReadout(num_classes=128, num_params=1024, num_heads=16, num_queries=T * SIZE * SIZE // 128,
                                        output_shape=(T, SIZE, SIZE, 1), decoding_patch_size=(2, 8, 8))
        self.full = nn.Sequential([self.encoder, to_readout, head])
        self.params = checkpoint_utils.recover_tree(checkpoint_utils.npload(ckpt))

    def official(self, video):
        return np.asarray(self.full.apply(self.params, video[None], is_training_property=False))[0, ..., 0]   # (16, 224, 224)

    def features(self, video):
        """Input of the last transformer block (95 % depth), which the official readout uses → (8, 14, 14, 768)."""
        layers = self.encoder.apply({"params": self.params["params"]["layers_0"]}, video[None], is_training_property=False)
        return np.asarray(layers[int(len(layers) * 0.95) - 1]).reshape(8, 14, 14, -1)

    def readout(self, feats, q_block=784):
        """
        The official readout on (8, h, w, 768) features with any h, w → depth (16, 224, 224). Every query is independent
        and the position embedding depends on time only, so the 6,272 queries can be split.
        q_block : ↓ queries per step → 16 · q_block · 16·h·w floats (2.4 GiB at 56×56); must divide 6272.
        """
        import jax
        import jax.numpy as jnp
        t, h, w, c = feats.shape
        x = jax.image.resize(jnp.asarray(feats).reshape(1, t, h * w, c), (1, T, h * w, c), jax.image.ResizeMethod.CUBIC)
        p, out = dict(self.params["params"]["layers_2"]), []
        head = self.readout_lib.AttentionReadout(num_classes=128, num_params=1024, num_heads=16, num_queries=q_block)
        for a in range(0, len(p["query"]), q_block):
            out.append(np.asarray(head.apply({"params": {**p, "query": p["query"][a:a + q_block]}}, x, is_training_property=False))[0])
        out = np.concatenate(out).reshape(8, 28, 28, 2, 8, 8)                       # (t, h, w patches, then pixels of a patch)
        return out.transpose(0, 3, 1, 4, 2, 5).reshape(T, SIZE, SIZE)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# --------------------------------------------------------------------------- steps

def encode(a, rep):
    import mediapy
    model, clips = FourDS(a.ckpt), {}
    with rep.check("C1 demo video loads") as r:
        v = mediapy.resize_video(mediapy.read_video(a.demo), (SIZE, SIZE)) / 255.0                # as in the demo
        clips["demo"] = (v[:T].astype(np.float32), None)
        r.update(shape=list(clips["demo"][0].shape), ok=clips["demo"][0].shape == (T, SIZE, SIZE, 3))
    if a.scannet:
        with rep.check("C1 ScanNet clip loads") as r:
            clips["scannet"] = scannet_clip(a.scannet, a.start, a.stride)
            valid = float(((clips["scannet"][1] > 0.001) & (clips["scannet"][1] < 10)).mean())
            r.update(valid_depth=valid, depth_median_m=float(np.median(clips["scannet"][1])), ok=valid > 0.3)
    else:
        rep.skip("C1 ScanNet clip loads", "no scene given: AbsRel can't be checked")
    for name, (video, gt) in clips.items():
        with rep.check(f"C2 {name}: our split model = official model") as r:
            off, feats = model.official(video), model.features(video)
            err = rel(model.readout(feats), off)
            np.savez(os.path.join(a.work, f"{name}.npz"), video=video, feats=feats, official=off, **({} if gt is None else {"gt": gt}))
            r.update(features=list(feats.shape), depth_range_m=[float(off.min()), float(off.max())], relative_difference=err, ok=err < 1e-4)
            if gt is not None:
                r.update(absrel_x10=absrel_x10(off, gt), paper_mean=PAPER_ABSREL_X10)


def upsample(a, rep):
    import torch
    from anyup.backbones import IMAGENET_MEAN, IMAGENET_STD, normalize_frames
    from anyup.benchmarks.slot import Slot
    for path in sorted(glob.glob(os.path.join(a.work, "*.npz"))):
        if "__" in os.path.basename(path):
            continue
        z, name = np.load(path), os.path.basename(path)[:-4]
        feats = torch.from_numpy(z["feats"]).permute(0, 3, 1, 2)                                  # (8, 768, 14, 14)
        guide = normalize_frames(torch.from_numpy(z["video"]).permute(0, 3, 1, 2), IMAGENET_MEAN, IMAGENET_STD)
        for m in METHODS:
            with rep.check(f"C4 {name}: {m} {a.factor}× features") as r:
                slot = Slot(m, a.factor, frames_per_call=8, guide_per_feat=2, device="cuda:0", ckpt_path=a.anyup3d)
                up = slot(feats, guide).permute(0, 2, 3, 1).numpy()                               # (8, 56, 56, 768)
                np.savez(os.path.join(a.work, f"{name}__{m}.npz"), feats=up)
                r.update(shape=list(up.shape), ok=True)


def readout_step(a, rep):
    model = FourDS(a.ckpt)
    for path in sorted(glob.glob(os.path.join(a.work, "*.npz"))):
        if "__" in os.path.basename(path):
            continue
        z, name = np.load(path), os.path.basename(path)[:-4]
        with rep.check(f"C3 {name}: every feature repeated 2×2 gives the same depth") as r:
            err = rel(model.readout(z["feats"].repeat(2, 1).repeat(2, 2)), z["official"])
            r.update(relative_difference=err, ok=err < 1e-4)
        for m in METHODS:
            with rep.check(f"C5 {name}: depth from {m} features") as r:
                d = model.readout(np.load(os.path.join(a.work, f"{name}__{m}.npz"))["feats"])
                r.update(difference_to_official=rel(d, z["official"]), ok=bool(np.isfinite(d).all()))
                if "gt" in z:
                    r.update(absrel_x10=absrel_x10(d, z["gt"]), absrel_x10_no_anyup=absrel_x10(z["official"], z["gt"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("encode", "upsample", "readout"))
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt"), p.add_argument("--demo"), p.add_argument("--anyup3d")
    p.add_argument("--scannet", default="")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=2)         # not published for ScanNet; 2 is the pre-training stride
    p.add_argument("--factor", type=int, default=4)         # ↓ upsampling factor → readout memory ∝ factor². Dependent: q_block
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)
    {"encode": encode, "upsample": upsample, "readout": readout_step}[a.step](a, Report(a.out))


if __name__ == "__main__":
    main()
