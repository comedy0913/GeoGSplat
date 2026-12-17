# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .attention import Attention, Block, LayerScale, Mlp
from geogsplat.config import ModelConfig


class DecoderBlock(nn.Module):
    """
    Decoder block for encoder-decoder architecture.
    Works like a transformer decoder layer except the keys/values are provided by the encoder (already normalized).
    """

    class SelfAttnBlock(nn.Module):
        def __init__(
            self,
            dim: int,
            num_heads: int,
            qkv_bias: bool,
            qk_norm: bool,
            flex_attn_score_mod=None,
        ):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.self_attention = Attention(
                dim,
                num_heads,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                fused_attn=True,
                flex_attn_score_mod=flex_attn_score_mod,
            )

        def forward(
            self,
            gs_tokens: torch.Tensor,
            normalized_tokens: torch.Tensor | None = None,
        ) -> torch.Tensor:
            queries_normed = self.norm(gs_tokens) if normalized_tokens is None else normalized_tokens
            return self.self_attention(queries_normed)

    class CrossAttnBlock(nn.Module):
        def __init__(
            self,
            dim: int,
            num_heads: int,
            qkv_bias: bool,
            q_norm: bool,
        ):
            super().__init__()
            self.num_heads = num_heads
            self.query_norm = nn.LayerNorm(dim)
            self.q_norm = nn.LayerNorm(dim // num_heads) if q_norm else nn.Identity()
            self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
            self.out_proj = nn.Linear(dim, dim)

        def forward(
            self,
            gs_tokens: torch.Tensor,
            keys: torch.Tensor,
            values: torch.Tensor,
            normalized_tokens: torch.Tensor | None = None,
        ) -> torch.Tensor:
            gs_tokens_normed = self.query_norm(gs_tokens) if normalized_tokens is None else normalized_tokens
            q = rearrange(self.q_proj(gs_tokens_normed), "b n (h d) -> b h n d", h=self.num_heads)
            q = self.q_norm(q)

            cross_attn_output = F.scaled_dot_product_attention(q, keys, values)
            cross_attn_output = rearrange(cross_attn_output, "b h n d -> b n (h d)")
            return self.out_proj(cross_attn_output)

    class MlpBlock(nn.Module):
        def __init__(self, dim: int, mlp_ratio: float, ffn_bias: bool):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.mlp = Mlp(dim, int(dim * mlp_ratio), dim, bias=ffn_bias)

        def forward(self, gs_tokens: torch.Tensor, normalized_tokens: torch.Tensor | None = None) -> torch.Tensor:
            return self.mlp(self.norm(gs_tokens) if normalized_tokens is None else normalized_tokens)

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        qkv_bias: bool,
        ffn_bias: bool,
        qk_norm: bool,
        init_values: float | None = None,
        attn_score_mod=None,
    ):
        super().__init__()

        def make_scale() -> nn.Module:
            return LayerScale(dim, init_values=init_values) if init_values else nn.Identity()

        self.self_attention = DecoderBlock.SelfAttnBlock(
            dim,
            num_heads,
            qkv_bias,
            qk_norm=qk_norm,
            flex_attn_score_mod=attn_score_mod,
        )
        self.self_attention_scale = make_scale()

        self.cross_attention = DecoderBlock.CrossAttnBlock(
            dim,
            num_heads,
            qkv_bias,
            q_norm=qk_norm,
        )
        self.cross_attention_scale = make_scale()

        self.mlp = DecoderBlock.MlpBlock(dim, mlp_ratio, ffn_bias)
        self.mlp_scale = make_scale()

    def forward(
        self,
        gs_tokens: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        gs_tokens = gs_tokens + self.cross_attention_scale(self.cross_attention(gs_tokens, keys, values))
        gs_tokens = gs_tokens + self.self_attention_scale(self.self_attention(gs_tokens))
        gs_tokens = gs_tokens + self.mlp_scale(self.mlp(gs_tokens))
        return gs_tokens


class SharedAttentionBackbone(nn.Module):
    """
    An encoder-decoder backbone for the EncDec architecture.

    Encoder: a stack of ViT blocks which produce a latent representation. This is followed by a key-value projection to produce a key and value for the decoder.

    Decoder: a stack of transformer decoder layers which attend from GS tokens to the encoder output and among themselves.
    """

    def __init__(self, opt: ModelConfig):
        super().__init__()

        self.opt = opt

        if self.opt.encoder_type == "native":
            self.encoder = nn.Sequential(
                *[
                    Block(
                        self.opt.image_feature_dim,
                        self.opt.image_attention_heads,
                        self.opt.mlp_ratio,
                        qkv_bias=True,
                        proj_bias=True,
                        ffn_bias=True,
                        init_values=0.01,
                        qk_norm=True,
                        rope=None,
                        flex_attn_block_mask=None,
                    )
                    for _ in range(self.opt.image_encoder_depth)
                ]
            )
        else:
            self.encoder = nn.Identity()

        self.encoder_norm = nn.LayerNorm(self.opt.image_feature_dim)

        self.kv_proj = nn.Linear(
            self.opt.image_feature_dim, self.opt.image_feature_dim * 2, bias=True
        )

        # normalize the k projection, q are normalized in the attention block
        self.k_proj_norm = nn.LayerNorm(self.opt.image_feature_dim // self.opt.image_attention_heads)

        self.decoder_blocks = nn.ModuleList(
            [
                DecoderBlock(
                    self.opt.image_feature_dim,
                    self.opt.image_attention_heads,
                    self.opt.mlp_ratio,
                    qkv_bias=True,
                    ffn_bias=True,
                    init_values=5e-3 * self.opt.query_init_std,
                    qk_norm=True,
                    attn_score_mod=None,
                )
                for _ in range(self.opt.shared_attention_depth)
            ]
        )

    def encode_to_kv(
        self, image_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image_features = self.encoder(image_features)
        return self.project_to_kv(image_features)

    def project_to_kv(self, image_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        image_features = self.encoder_norm(image_features)
        image_feature_keys, image_feature_values = rearrange(
            self.kv_proj(image_features),
            "b n (kv h c) -> kv b h n c",
            kv=2,
            h=self.opt.image_attention_heads,
        )
        image_feature_keys = self.k_proj_norm(image_feature_keys)
        return image_feature_keys, image_feature_values
