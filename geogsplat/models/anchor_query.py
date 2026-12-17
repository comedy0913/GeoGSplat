from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from geogsplat.models.point_attention import PointCrossAttentionBlock
from geogsplat.models.triplane import sinusoidal_plane_encoding


class TriplaneAnchorQuery(nn.Module):
    """Decode coarse anchors by cross-attending a query set into the triplane tokens.

    The attention memory is the triplane at full resolution -- every cell of every
    plane, with its plane identity and cell position attached -- so no spatial detail
    is pooled away before the queries read it.

    Each query expands into ``points_per_query`` anchors that share its attended
    context and differ by a learnable slot embedding, which keeps the anchor budget
    (and therefore the child layout) intact while cutting the query table and the
    attention cost proportionally.

    Coordinates are regressed freely over the cube. The triplane supplies context; it
    does not parameterise the output, so anchors are never tied back to a grid cell.
    """

    def __init__(
        self,
        coarse_count: int,
        points_per_query: int,
        in_channels: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        memory_resolution: int,
        position_frequencies: int,
        token_std: float,
        seed: int,
    ) -> None:
        super().__init__()
        points_per_query = max(int(points_per_query), 1)
        if int(coarse_count) % points_per_query != 0:
            raise ValueError(
                f"coarse_count={coarse_count} must be divisible by "
                f"point_triplane_points_per_query={points_per_query}"
            )
        self.coarse_count = int(coarse_count)
        self.points_per_query = points_per_query
        self.query_count = self.coarse_count // points_per_query
        # 0 keeps the triplane at its native resolution, so nothing is pooled away
        # before the queries read it.
        self.memory_resolution = int(memory_resolution)
        self.position_frequencies = int(position_frequencies)
        self.position_dim = 2 * (1 + 2 * self.position_frequencies) + 3

        self.queries = nn.Parameter(float(token_std) * torch.randn(self.query_count, embed_dim))
        self.slot_embeddings = nn.Parameter(
            float(token_std) * torch.randn(points_per_query, embed_dim)
        )
        self.blocks = nn.ModuleList(
            [
                PointCrossAttentionBlock(
                    embed_dim, int(in_channels) + self.position_dim, int(num_heads)
                )
                for _ in range(max(int(num_layers), 1))
            ]
        )
        self.anchor_center_head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 3))
        nn.init.normal_(self.anchor_center_head[-1].weight, std=1e-4)
        nn.init.zeros_(self.anchor_center_head[-1].bias)

        engine = torch.quasirandom.SobolEngine(3, scramble=True, seed=int(seed) + 17)
        references = engine.draw(self.query_count).mul(1.8).sub(0.9).clamp(-0.95, 0.95)
        self.register_buffer("query_reference_raw", torch.atanh(references), persistent=True)
        # Slots start clustered around their query so a query's anchors stay in the
        # region it attended to, then separate as training pulls them apart.
        self.slot_reference_raw = nn.Parameter(0.05 * torch.randn(points_per_query, 3))

    def build_memory(self, planes: torch.Tensor) -> torch.Tensor:
        batch, plane_count, channels, height, width = planes.shape
        resolution = self.memory_resolution if self.memory_resolution > 0 else height
        flat = planes.reshape(batch * plane_count, channels, height, width)
        if resolution != height or resolution != width:
            flat = F.adaptive_avg_pool2d(flat, resolution)
        tokens = flat.reshape(batch, plane_count, channels, -1).permute(0, 1, 3, 2)
        encoding = sinusoidal_plane_encoding(
            resolution, self.position_frequencies, planes.device
        ).reshape(plane_count, resolution * resolution, self.position_dim)
        encoding = encoding[None].expand(batch, -1, -1, -1).to(tokens.dtype)
        return torch.cat([tokens, encoding], dim=-1).flatten(1, 2)

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = planes.shape[0]
        memory = self.build_memory(planes)
        features = self.queries.unsqueeze(0).expand(batch, -1, -1)
        for block in self.blocks:
            features = block(features, memory)

        features = features.unsqueeze(2) + self.slot_embeddings[None, None]
        raw = (
            self.query_reference_raw[None, :, None, :]
            + self.slot_reference_raw[None, None]
            + self.anchor_center_head(features).float()
        )
        points = torch.tanh(raw).flatten(1, 2).to(features.dtype)
        return points, features.flatten(1, 2)
