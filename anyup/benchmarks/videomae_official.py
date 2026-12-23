"""
Official VideoMAE ViT-L encoder and feature extraction, as in the RVM evaluation notebook (task T18, benchmark A).

PART 1 is copied unchanged by script from google-deepmind/representations4d, colabs/rvm_evaluation_demo.ipynb,
commit dd76385422bf93746a2af2cf515dbb1e10d73af1, which adapts MCG-NJU/VideoMAE (CC-BY-NC 4.0: research use only).

PART 2 is ours: PyTorch's built-in attention (same formula, without the full attention matrix in memory),
checkpoint loading, and the official feature extraction with a place to insert an upsampler.
"""

from __future__ import annotations

import argparse
from functools import partial
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint


def to_2tuple(x):   # timm's helper, for ints only
    return x if isinstance(x, tuple) else (x, x)


# ============================================================================
# PART 1: official code, unchanged
# ============================================================================

class Mlp(nn.Module):
  def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
    super().__init__()
    out_features = out_features or in_features
    hidden_features = hidden_features or in_features
    self.fc1 = nn.Linear(in_features, hidden_features)
    self.act = act_layer()
    self.fc2 = nn.Linear(hidden_features, out_features)
    self.drop = nn.Dropout(drop)

  def forward(self, x):
    x = self.fc1(x)
    x = self.act(x)
    # x = self.drop(x)
    # commit this for the orignal BERT implement
    x = self.fc2(x)
    x = self.drop(x)
    return x


class Attention(nn.Module):
  def __init__(
      self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.,
      proj_drop=0., attn_head_dim=None):
    super().__init__()
    self.num_heads = num_heads
    head_dim = dim // num_heads
    if attn_head_dim is not None:
      head_dim = attn_head_dim
    all_head_dim = head_dim * self.num_heads
    self.scale = qk_scale or head_dim ** -0.5

    self.qkv = nn.Linear(dim, all_head_dim * 3, bias=False)
    if qkv_bias:
      self.q_bias = nn.Parameter(torch.zeros(all_head_dim))
      self.v_bias = nn.Parameter(torch.zeros(all_head_dim))
    else:
      self.q_bias = None
      self.v_bias = None

    self.attn_drop = nn.Dropout(attn_drop)
    self.proj = nn.Linear(all_head_dim, dim)
    self.proj_drop = nn.Dropout(proj_drop)

  def forward(self, x):
    B, N, C = x.shape
    qkv_bias = None
    if self.q_bias is not None:
      qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
    # qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
    qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

    q = q * self.scale
    attn = (q @ k.transpose(-2, -1))


    attn = attn.softmax(dim=-1)
    attn = self.attn_drop(attn)

    x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


class Block(nn.Module):

  def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
               drop_path=0., init_values=None, act_layer=nn.GELU, norm_layer=nn.LayerNorm,
               attn_head_dim=None):
    super().__init__()
    self.norm1 = norm_layer(dim)
    self.attn = Attention(
      dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
      attn_drop=attn_drop, proj_drop=drop, attn_head_dim=attn_head_dim)
    # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
    self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
    self.norm2 = norm_layer(dim)
    mlp_hidden_dim = int(dim * mlp_ratio)
    self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    if init_values > 0:
      self.gamma_1 = nn.Parameter(init_values * torch.ones((dim)),requires_grad=True)
      self.gamma_2 = nn.Parameter(init_values * torch.ones((dim)),requires_grad=True)
    else:
      self.gamma_1, self.gamma_2 = None, None

  def forward(self, x):
    if self.gamma_1 is None:
      x = x + self.drop_path(self.attn(self.norm1(x)))
      x = x + self.drop_path(self.mlp(self.norm2(x)))
    else:
      x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
      x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
    return x


class PatchEmbed(nn.Module):
  """ Image to Patch Embedding
  """
  def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, num_frames=16, tubelet_size=2):
    super().__init__()
    img_size = to_2tuple(img_size)
    patch_size = to_2tuple(patch_size)
    self.tubelet_size = int(tubelet_size)
    num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0]) * (num_frames // self.tubelet_size)
    self.img_size = img_size
    self.patch_size = patch_size
    self.num_patches = num_patches
    self.proj = nn.Conv3d(in_channels=in_chans, out_channels=embed_dim,
                          kernel_size = (self.tubelet_size,  patch_size[0],patch_size[1]),
                          stride=(self.tubelet_size,  patch_size[0],  patch_size[1]))

  def forward(self, x, **kwargs):
    B, C, T, H, W = x.shape
    # FIXME look at relaxing size constraints
    # assert H == self.img_size[0] and W == self.img_size[1], \
    #     f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
    x = self.proj(x).flatten(2).transpose(1, 2)
    return x


def get_sinusoid_encoding_table(n_position, d_hid):
  ''' Sinusoid position encoding table '''
  # TODO: make it with torch instead of numpy
  def get_position_angle_vec(position):
    return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

  sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
  sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2]) # dim 2i
  sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2]) # dim 2i+1

  return  torch.tensor(sinusoid_table,dtype=torch.float, requires_grad=False).unsqueeze(0)


class PretrainVisionTransformerEncoder(nn.Module):
  """ Vision Transformer with support for patch or hybrid CNN input stage
  """
  def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=0, embed_dim=768, depth=12,
               num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
               drop_path_rate=0., norm_layer=nn.LayerNorm, init_values=None, tubelet_size=2, use_checkpoint=False,
               use_learnable_pos_emb=False):
    super().__init__()
    self.num_classes = num_classes
    self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
    self.patch_embed = PatchEmbed(
      img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim, tubelet_size=tubelet_size)
    num_patches = self.patch_embed.num_patches
    self.embedding_shape = (8, 14, 14)  # Manually added for resizing position embedding
    self.use_checkpoint = use_checkpoint

    # TODO: Add the cls token
    if use_learnable_pos_emb:
      self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
    else:
      # sine-cosine positional embeddings
      self.pos_embed = get_sinusoid_encoding_table(num_patches, embed_dim)

    dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
    self.blocks = nn.ModuleList([
      Block(
        dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
        drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer,
        init_values=init_values)
      for i in range(depth)])
    self.norm = norm_layer(embed_dim)
    self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

  def interpolate_pos_encoding(self, x, h, w):
    x = x.reshape(self.embedding_shape + (-1,))
    dim = x.shape[-1]
    x = F.interpolate(
      x.permute(0, 3, 1, 2),
      scale_factor=(h / self.embedding_shape[-2], w / self.embedding_shape[-1]),
      mode="bicubic",
    )
    x = x.permute(0, 2, 3, 1).view(1, -1, dim)
    return x

  def forward_features(self, x):
    _, _, T, h, w = x.shape
    h = h // self.patch_embed.patch_size[0]
    w = w // self.patch_embed.patch_size[1]
    x = self.patch_embed(x)

    # x = x + self.pos_embed.type_as(x).to(x.device).clone().detach()
    pos_embed = self.pos_embed.to(x.device)
    x = x + self.interpolate_pos_encoding(pos_embed, h, w)

    B, _, C = x.shape
    x_vis = x.reshape(B, -1, C) # ~mask means visible

    if self.use_checkpoint:
      for blk in self.blocks:
        x_vis = checkpoint.checkpoint(blk, x_vis)
    else:
      for blk in self.blocks:
        x_vis = blk(x_vis)

    x_vis = self.norm(x_vis)
    return x_vis

  def forward(self, x):
    x = self.forward_features(x)
    # x = self.head(x)
    return x


class PretrainVisionTransformer(nn.Module):
  """ Vision Transformer with support for patch or hybrid CNN input stage
  """
  def __init__(self,
               img_size=224,
               patch_size=16,
               encoder_in_chans=3,
               encoder_num_classes=0,
               encoder_embed_dim=768,
               encoder_depth=12,
               encoder_num_heads=12,
               decoder_num_classes=1536, #  decoder_num_classes=768,
               decoder_embed_dim=512,
               decoder_depth=8,
               decoder_num_heads=8,
               mlp_ratio=4.,
               qkv_bias=False,
               qk_scale=None,
               drop_rate=0.,
               attn_drop_rate=0.,
               drop_path_rate=0.,
               norm_layer=nn.LayerNorm,
               init_values=0.,
               use_learnable_pos_emb=False,
               use_checkpoint=False,
               tubelet_size=2,
               num_classes=0, # avoid the error from create_fn in timm
               in_chans=0, # avoid the error from create_fn in timm
               ):
    super().__init__()
    self.encoder = PretrainVisionTransformerEncoder(
      img_size=img_size,
      patch_size=patch_size,
      in_chans=encoder_in_chans,
      num_classes=encoder_num_classes,
      embed_dim=encoder_embed_dim,
      depth=encoder_depth,
      num_heads=encoder_num_heads,
      mlp_ratio=mlp_ratio,
      qkv_bias=qkv_bias,
      qk_scale=qk_scale,
      drop_rate=drop_rate,
      attn_drop_rate=attn_drop_rate,
      drop_path_rate=drop_path_rate,
      norm_layer=norm_layer,
      init_values=init_values,
      tubelet_size=tubelet_size,
      use_checkpoint=use_checkpoint,
      use_learnable_pos_emb=use_learnable_pos_emb)

    # self.decoder = PretrainVisionTransformerDecoder(
    #     patch_size=patch_size,
    #     num_patches=self.encoder.patch_embed.num_patches,
    #     num_classes=decoder_num_classes,
    #     embed_dim=decoder_embed_dim,
    #     depth=decoder_depth,
    #     num_heads=decoder_num_heads,
    #     mlp_ratio=mlp_ratio,
    #     qkv_bias=qkv_bias,
    #     qk_scale=qk_scale,
    #     drop_rate=drop_rate,
    #     attn_drop_rate=attn_drop_rate,
    #     drop_path_rate=drop_path_rate,
    #     norm_layer=norm_layer,
    #     init_values=init_values,
    #     tubelet_size=tubelet_size,
    #     use_checkpoint=use_checkpoint)

    # self.encoder_to_decoder = nn.Linear(encoder_embed_dim, decoder_embed_dim, bias=False)

    self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

    self.pos_embed = get_sinusoid_encoding_table(self.encoder.patch_embed.num_patches, decoder_embed_dim)

  def forward(self, x):
    _, _, T, _, _ = x.shape
    x_vis = self.encoder(x) # [B, N_vis, C_e]
    # x_vis = self.encoder_to_decoder(x_vis) # [B, N_vis, C_d]
    # B, N, C = x_vis.shape
    # we don't unshuffle the correct visible token order,
    # but shuffle the pos embedding accorddingly.
    # expand_pos_embed = self.pos_embed.expand(B, -1, -1).type_as(x).to(x.device).clone().detach()
    # pos_emd_vis = expand_pos_embed[~mask].reshape(B, -1, C)
    # pos_emd_mask = expand_pos_embed[mask].reshape(B, -1, C)
    # x_full = torch.cat([x_vis + pos_emd_vis, self.mask_token + pos_emd_mask], dim=1) # [B, N, C_d]
    # x = self.decoder(x_full, pos_emd_mask.shape[1]) # [B, N_mask, 3 * 16 * 16]

    # return x
    return x_vis


def pretrain_videomae_large_patch16_224():
  model = PretrainVisionTransformer(
      img_size=224,
      patch_size=16,
      encoder_embed_dim=1024,
      encoder_depth=24,
      encoder_num_heads=16,
      encoder_num_classes=0,
      decoder_num_classes=1536,
      decoder_embed_dim=512,
      decoder_num_heads=8,
      mlp_ratio=4,
      qkv_bias=True,
      norm_layer=partial(nn.LayerNorm, eps=1e-6))
  return model


# ============================================================================
# PART 2: ours
# ============================================================================

WINDOW_LENGTH = 16   # fixed by VideoMAE: 16 frames → 8 feature frames
PATCH_SIZE = 16
CKPT_DRIVE_ID = "1qLOXWb_MGEvaI7tvuAe94CV7S2HXRwT3"   # pretrain_videomae_large_patch16_224.pth, the id in the RVM notebook


def builtin_attention(model: nn.Module) -> nn.Module:
    """
    Replace the official attention (softmax(q·kᵀ)·v with the full matrix in memory) by F.scaled_dot_product_attention,
    the same formula. 16 frames at 480×880 = 13,200 tokens need 10.4 GiB for ONE matrix of ViT-L otherwise (and two exist
    at a time). Works on any module with the official Attention layout, so also on the notebook's own class.
    """
    def forward(self, x):
        B, N, _ = x.shape
        bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias)) if self.q_bias is not None else None
        q, k, v = F.linear(x, self.qkv.weight, bias).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, -1))   # scale = 1/√head_dim, as official
    n = 0
    for m in model.modules():
        if type(m).__name__ == "Attention":
            m.forward = forward.__get__(m)
            n += 1
    if n == 0:
        raise RuntimeError("no Attention module found: nothing was replaced")
    return model


def load_state(path: str):
    """Official checkpoint → state dict. weights_only: no code runs from the file (it also holds an argparse.Namespace)."""
    with torch.serialization.safe_globals([argparse.Namespace]):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return ckpt["model"]


def load_into(model: nn.Module, state) -> nn.Module:
    """strict=False as in the notebook (the decoder is dropped), but a missing encoder weight is an error."""
    res = model.load_state_dict(state, strict=False)
    missing = [k for k in res.missing_keys if k.startswith("encoder.")]
    if missing:
        raise RuntimeError(f"{len(missing)} encoder weights are not in the checkpoint, e.g. {missing[:3]}")
    return model.eval().requires_grad_(False)


@torch.no_grad()
def extract_features(model: nn.Module, video: np.ndarray, slot: Optional[Callable] = None, device: str = "cuda",
                     keep_on: Optional[str] = None, cache: Optional[dict] = None) -> torch.Tensor:
    """
    The notebook's extract_features, plus `slot`.

    video   : (T, H, W, 3) uint8, already at the benchmark's size
    slot    : None = official. Else slot(features (8, C, h, w), guide (16, 3, H, W) ImageNet-normalized) → (8, C, h', w'),
              called per window, before the official resize from 8 to 16 frames.
    keep_on : where the result waits; "cpu" for upsampled features (≈ 103 MB per frame at 120×220, C 1024;
              the longest VIP clip, 154 frames: 14.5 GB).
    cache   : a dict to reuse the backbone's features between methods; one dict per clip (54 MB of CPU memory per window).
    → (T, h', w', C)
    """
    video = video.astype(np.float32) / 255.0
    video = (video - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    h, w = video.shape[1] // PATCH_SIZE, video.shape[2] // PATCH_SIZE
    num_frames = video.shape[0]
    if num_frames % WINDOW_LENGTH:   # the last window is filled up with zeros (after the normalization), as official
        video = np.pad(video, ((0, WINDOW_LENGTH - num_frames % WINDOW_LENGTH), (0, 0), (0, 0), (0, 0)))
    video = torch.tensor(video).permute(3, 0, 1, 2).float()                              # (3, T, H, W)
    cache, features = {} if cache is None else cache, None
    for t in range(0, video.shape[1], WINDOW_LENGTH):
        window = video[:, t:t + WINDOW_LENGTH].to(device)                                # (3, 16, H, W)
        if t not in cache:
            cache[t] = model(window[None])[0].view(WINDOW_LENGTH // 2, h, w, -1).cpu()   # (8, h, w, C)
        feature = cache[t].to(device)
        if slot is not None:
            feature = slot(feature.permute(0, 3, 1, 2), window.permute(1, 0, 2, 3)).permute(0, 2, 3, 1)   # (8, h', w', C)
        size = (WINDOW_LENGTH, *feature.shape[1:3])
        feature = F.interpolate(feature.permute(3, 0, 1, 2)[None], size=size, mode="trilinear")           # (1, C, 16, h', w')
        feature = feature[0].permute(1, 2, 3, 0)
        if features is None:                                                             # filled in place: no second copy
            features = torch.empty(num_frames, *feature.shape[1:], device=keep_on or feature.device)
        features[t:t + WINDOW_LENGTH] = feature[:num_frames - t]
    return features
