from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.checkpoint import checkpoint

from geogsplat.models.triplane_types import TriplanePyramid


def segment_mean_pool(sequence: torch.Tensor, output_tokens: int) -> torch.Tensor:
    batch_size, token_count, channels = sequence.shape
    if token_count == output_tokens:
        return sequence
    if token_count < output_tokens:
        sample_indices = torch.div(
            torch.arange(output_tokens, device=sequence.device) * token_count,
            output_tokens,
            rounding_mode="floor",
        ).clamp_max(token_count - 1)
        return sequence.index_select(1, sample_indices)
    segment_ids = torch.div(
        torch.arange(token_count, device=sequence.device) * output_tokens,
        token_count,
        rounding_mode="floor",
    )
    pooled = sequence.new_zeros(batch_size, output_tokens, channels)
    pooled.scatter_add_(1, segment_ids[None, :, None].expand(batch_size, token_count, channels), sequence)
    counts = torch.bincount(segment_ids, minlength=output_tokens).to(sequence.dtype)
    return pooled / counts[None, :, None].clamp_min(1)


def sinusoidal_plane_encoding(resolution: int, num_freqs: int, device: torch.device) -> torch.Tensor:
    coordinates = torch.linspace(-1.0, 1.0, resolution, device=device)
    yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
    uv = torch.stack([xx, yy], dim=-1)
    encodings = [uv]
    for frequency in range(num_freqs):
        scale = (2.0**frequency) * math.pi
        encodings.extend([torch.sin(scale * uv), torch.cos(scale * uv)])
    encoding = torch.cat(encodings, dim=-1)
    plane_id = torch.eye(3, device=device)[:, None, None, :].expand(3, resolution, resolution, 3)
    encoding = encoding[None].expand(3, resolution, resolution, encoding.shape[-1])
    return torch.cat([encoding, plane_id], dim=-1)


class ConvResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.net(features)


class CrossPlaneFusion(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(channels * 3, channels, 1), nn.SiLU(), nn.Conv2d(channels, channels, 1))

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        _, _, _, height, width = planes.shape
        xy, xz, yz = planes[:, 0], planes[:, 1], planes[:, 2]
        xy_context = torch.cat([
            xy,
            xz.mean(dim=2, keepdim=True).expand(-1, -1, height, -1),
            yz.mean(dim=2, keepdim=True).transpose(2, 3).expand(-1, -1, height, width),
        ], dim=1)
        xz_context = torch.cat([
            xz,
            xy.mean(dim=2, keepdim=True).expand(-1, -1, height, -1),
            yz.mean(dim=3, keepdim=True).expand(-1, -1, height, width),
        ], dim=1)
        yz_context = torch.cat([
            yz,
            xy.mean(dim=3, keepdim=True).transpose(2, 3).expand(-1, -1, height, width),
            xz.mean(dim=3, keepdim=True).expand(-1, -1, height, width),
        ], dim=1)
        return planes + torch.stack([
            self.proj(xy_context), self.proj(xz_context), self.proj(yz_context)
        ], dim=1)


class PlaneSelfAttention(nn.Module):
    def __init__(self, channels: int, heads: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        batch_size, plane_count, channels, height, width = planes.shape
        features = planes.permute(0, 1, 3, 4, 2).reshape(batch_size * plane_count, height * width, channels)
        normalized = self.norm(features)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        return (features + attended).view(batch_size, plane_count, height, width, channels).permute(0, 1, 4, 2, 3).contiguous()


class ImageConditionedPlaneRefinement(nn.Module):
    def __init__(
        self,
        channels: int,
        encoder_dim: int,
        attention_dim: int,
        heads: int,
        context_tokens: int,
        chunk_size: int,
        output_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        if attention_dim % heads != 0:
            raise ValueError("triplane_image_refine_dim must be divisible by triplane_image_refine_heads")
        self.heads = heads
        self.head_dim = attention_dim // heads
        self.context_tokens = context_tokens
        self.chunk_size = chunk_size
        self.query_norm = nn.LayerNorm(channels)
        self.context_norm = nn.LayerNorm(encoder_dim)
        self.query_projection = nn.Linear(channels, attention_dim)
        self.key_projection = nn.Linear(encoder_dim, attention_dim)
        self.value_projection = nn.Linear(encoder_dim, attention_dim)
        self.output_projection = nn.Linear(attention_dim, channels)
        self.output_scale = nn.Parameter(torch.full((channels,), float(output_scale_init)))

    def forward(self, planes: torch.Tensor, encoder_context: torch.Tensor) -> torch.Tensor:
        batch_size, plane_count, channels, height, width = planes.shape
        context = segment_mean_pool(encoder_context, self.context_tokens)
        context = self.context_norm(context)
        keys = rearrange(self.key_projection(context), "b n (h d) -> b h n d", h=self.heads)
        values = rearrange(self.value_projection(context), "b n (h d) -> b h n d", h=self.heads)

        queries = planes.permute(0, 1, 3, 4, 2).reshape(batch_size, plane_count * height * width, channels)
        queries = self.query_norm(queries)
        outputs = []
        for start in range(0, queries.shape[1], self.chunk_size):
            query_chunk = rearrange(
                self.query_projection(queries[:, start:start + self.chunk_size]),
                "b n (h d) -> b h n d",
                h=self.heads,
            )
            attended = F.scaled_dot_product_attention(query_chunk, keys, values)
            outputs.append(rearrange(attended, "b h n d -> b n (h d)"))
        refined = self.output_projection(torch.cat(outputs, dim=1))
        refined = refined * self.output_scale.to(dtype=refined.dtype)
        refined = refined.view(batch_size, plane_count, height, width, channels).permute(0, 1, 4, 2, 3)
        return planes + refined


class ConditionalIdentity(nn.Module):
    def forward(self, planes: torch.Tensor, encoder_context: torch.Tensor) -> torch.Tensor:
        return planes


class TriplaneUpsampler(nn.Module):
    def __init__(
        self,
        channels,
        in_resolution,
        out_resolution,
        mid_channels,
        attention_refine,
        attention_heads,
        attention_stages,
        encoder_dim,
        image_refine_stages,
        image_refine_dim,
        image_refine_heads,
        image_context_tokens,
        image_refine_chunk_size,
    ):
        super().__init__()
        num_doubles = int(round(math.log2(out_resolution / in_resolution)))
        if 2**num_doubles * in_resolution != out_resolution:
            raise ValueError("triplane resolutions must differ by a power of two")
        widths = tuple(mid_channels) if mid_channels is not None else tuple([channels] * (num_doubles + 1))
        if len(widths) != num_doubles + 1 or widths[-1] != channels:
            raise ValueError("invalid triplane channel schedule")
        attention_stages = set(attention_stages)
        image_refine_stages = set(image_refine_stages)
        self.out_resolution = out_resolution
        self.widths = widths
        self.stem = nn.ModuleDict({
            "residual": ConvResBlock(widths[0]),
            "fusion": CrossPlaneFusion(widths[0]),
            "attention": PlaneSelfAttention(widths[0], attention_heads) if attention_refine and 0 in attention_stages else nn.Identity(),
            "image_refine": ImageConditionedPlaneRefinement(
                widths[0], encoder_dim, image_refine_dim, image_refine_heads, image_context_tokens, image_refine_chunk_size
            ) if 0 in image_refine_stages else ConditionalIdentity(),
        })
        stages = []
        for index, (input_width, output_width) in enumerate(zip(widths[:-1], widths[1:]), start=1):
            stages.append(nn.ModuleDict({
                "projection": nn.Conv2d(input_width, output_width, 1) if input_width != output_width else nn.Identity(),
                "residual": ConvResBlock(output_width),
                "fusion": CrossPlaneFusion(output_width),
                "attention": PlaneSelfAttention(output_width, attention_heads) if attention_refine and index in attention_stages else nn.Identity(),
                "image_refine": ImageConditionedPlaneRefinement(
                    output_width, encoder_dim, image_refine_dim, image_refine_heads, image_context_tokens, image_refine_chunk_size
                ) if index in image_refine_stages else ConditionalIdentity(),
            }))
        self.stages = nn.ModuleList(stages)

    def forward(self, planes: torch.Tensor, encoder_context: torch.Tensor) -> tuple[torch.Tensor, ...]:
        batch_size, plane_count, _, height, width = planes.shape
        channels = self.widths[0]
        planes = self.stem["residual"](planes.flatten(0, 1)).view(batch_size, plane_count, channels, height, width)
        planes = self.stem["attention"](self.stem["fusion"](planes))
        planes = self.stem["image_refine"](planes, encoder_context)
        pyramid = [planes]
        for stage in self.stages:
            planes = F.interpolate(planes.flatten(0, 1), scale_factor=2, mode="bilinear", align_corners=False)
            planes = stage["projection"](planes)
            height, width = height * 2, width * 2
            channels = planes.shape[1]
            planes = stage["residual"](planes).view(batch_size, plane_count, channels, height, width)
            planes = stage["attention"](stage["fusion"](planes))
            planes = stage["image_refine"](planes, encoder_context)
            pyramid.append(planes)
        return tuple(pyramid)


class TriplaneBranch(nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.resolution = int(opt.triplane_resolution)
        self.out_resolution = int(opt.triplane_out_resolution)
        self.output_dim = int(opt.triplane_feature_dim)
        self.activation_checkpoint = bool(opt.triplane_activation_checkpoint)
        self.spatial_enabled = True
        mid_channels = tuple(opt.triplane_mid_channels) if opt.triplane_mid_channels is not None else None
        input_dim = mid_channels[0] if mid_channels is not None else self.output_dim
        self.queries = nn.Parameter(opt.query_init_std * torch.randn(3, self.resolution, self.resolution, opt.image_feature_dim))
        positional_dim = 2 + 4 * int(opt.triplane_pos_freqs) + 3
        self.position_projection = nn.Linear(positional_dim, opt.image_feature_dim)
        if self.spatial_enabled:
            self.channel_projection = nn.Linear(opt.image_feature_dim, input_dim)
            self.norm = nn.GroupNorm(8, input_dim)
            self.activation = nn.SiLU()
            self.upsampler = TriplaneUpsampler(
                self.output_dim, self.resolution, self.out_resolution, mid_channels,
                bool(opt.triplane_attention_refine), int(opt.triplane_attention_heads), tuple(opt.triplane_attention_stages),
                int(opt.image_feature_dim), tuple(opt.triplane_image_refine_stages), int(opt.triplane_image_refine_dim),
                int(opt.triplane_image_refine_heads), int(opt.triplane_image_context_tokens),
                int(opt.triplane_image_refine_chunk_size),
            )
    def forward_detail_tokens(self, encoder_latent, decoder_blocks, depth: int, num_freqs: int) -> torch.Tensor:
        position = sinusoidal_plane_encoding(self.resolution, num_freqs, self.queries.device)
        tokens = rearrange(self.queries + self.position_projection(position), "p h w c -> (p h w) c")
        tokens = tokens.unsqueeze(0).expand(encoder_latent.keys.shape[0], -1, -1)
        use_checkpoint = self.activation_checkpoint and self.training and torch.is_grad_enabled()
        for layer in decoder_blocks[:depth]:
            if use_checkpoint:
                tokens = checkpoint(
                    layer,
                    tokens,
                    encoder_latent.keys,
                    encoder_latent.values,
                    use_reentrant=False,
                )
            else:
                tokens = layer(tokens, encoder_latent.keys, encoder_latent.values)
        return tokens

    def build_pyramid(self, tokens: torch.Tensor, encoder_latent) -> TriplanePyramid:
        if not self.spatial_enabled:
            raise RuntimeError("This decoder was configured without spatial triplane construction")
        use_checkpoint = self.activation_checkpoint and self.training and torch.is_grad_enabled()
        planes = rearrange(
            self.channel_projection(tokens), "b (p h w) c -> b p c h w", p=3, h=self.resolution, w=self.resolution
        )
        batch_size, plane_count, channels, height, width = planes.shape
        planes = self.activation(self.norm(planes.reshape(batch_size * plane_count, channels, height, width)))
        encoder_context = rearrange(encoder_latent.values, "b h n d -> b n (h d)")
        planes = planes.view(batch_size, plane_count, channels, height, width)
        if use_checkpoint:
            levels = checkpoint(self.upsampler, planes, encoder_context, use_reentrant=False)
        else:
            levels = self.upsampler(planes, encoder_context)
        resolutions = tuple(int(level.shape[-1]) for level in levels)
        if len(levels) != 3 or resolutions != (64, 128, 256):
            raise ValueError(f"Expected triplane pyramid resolutions (64, 128, 256), got {resolutions}")
        return TriplanePyramid(f64=levels[0], f128=levels[1], f256=levels[2])

    def forward(self, encoder_latent, decoder_blocks, depth: int, num_freqs: int) -> TriplanePyramid:
        tokens = self.forward_detail_tokens(encoder_latent, decoder_blocks, depth, num_freqs)
        return self.build_pyramid(tokens, encoder_latent)

    @staticmethod
    def sample_planes(planes: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        coordinates = points.clamp(-1.0, 1.0)
        uv = torch.stack([coordinates[..., [0, 1]], coordinates[..., [0, 2]], coordinates[..., [1, 2]]], dim=1)
        batch_size, plane_count, channels, height, width = planes.shape
        point_count = points.shape[1]
        sampled = F.grid_sample(
            planes.reshape(batch_size * plane_count, channels, height, width),
            uv.reshape(batch_size * plane_count, 1, point_count, 2),
            mode="bilinear", padding_mode="border", align_corners=False,
        )
        sampled = sampled.view(batch_size, plane_count, channels, point_count).permute(0, 3, 1, 2)
        return sampled
