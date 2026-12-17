from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
from einops import rearrange

from geogsplat.models.attention import PatchEmbed
from geogsplat.models.shared_attention import SharedAttentionBackbone
from geogsplat.inputs import ImageFeatures, EncoderInput


class ImageEncoder(nn.Module):
    """Image and Plücker-ray encoder shared by the geometry and triplane decoders."""

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        norm_layer = partial(nn.LayerNorm, bias=True)
        if opt.encoder_type != "native":
            raise ValueError("The cleaned Spherical N0 codebase supports only encoder_type=native")
        self.rgb_patch_embed = PatchEmbed(
            img_size=opt.img_size,
            patch_size=opt.patch_size,
            in_chans=3,
            embed_dim=opt.image_feature_dim,
            norm_layer=norm_layer,
        )
        self.ray_patch_embed = PatchEmbed(
            img_size=opt.img_size,
            patch_size=opt.patch_size,
            in_chans=6,
            embed_dim=opt.image_feature_dim,
            norm_layer=norm_layer,
        )
        self.attention_backbone = SharedAttentionBackbone(opt)

    def background_color(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        colors = {
            "white": (1.0, 1.0, 1.0),
            "black": (0.0, 0.0, 0.0),
            "grey": (0.5, 0.5, 0.5),
        }
        try:
            return torch.tensor(colors[self.opt.bg_color], dtype=dtype, device=device)
        except KeyError as exc:
            raise ValueError(f"Invalid background color: {self.opt.bg_color}") from exc

    def forward_encoder(self, encoder_input: EncoderInput) -> ImageFeatures:
        batch_size, views, _, height, width = encoder_input.images_rgb.shape
        rgb = encoder_input.images_rgb.reshape(batch_size * views, 3, height, width)
        plucker = encoder_input.plucker.reshape(batch_size * views, 6, height, width)
        features = self.rgb_patch_embed(rgb) + self.ray_patch_embed(plucker)
        features = rearrange(features, "(b v) n c -> b (v n) c", b=batch_size, v=views)
        keys, values = self.attention_backbone.encode_to_kv(features)
        return ImageFeatures(keys=keys, values=values)
