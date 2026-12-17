from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


SH_C0 = 0.28209479177387814


class PointToGaussianHead(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        num_layers: int,
        sh_degree: int,
        scale_cap: float,
        opacity_init_logit: float,
        offset_limit: float,
        absolute_scale_init: float | None = None,
        scale_residual_min: float = 0.05,
        scale_residual_max: float = 1.25,
        geometry_dim: int = 0,
    ) -> None:
        super().__init__()
        self.sh_degree = int(sh_degree)
        self.sh_dim = (self.sh_degree + 1) ** 2
        self.sh_channels = self.sh_dim * 3
        self.scale_cap = float(scale_cap)
        self.opacity_init_logit = float(opacity_init_logit)
        self.offset_limit = max(float(offset_limit), 0.0)
        self.absolute_scale_init = (
            None if absolute_scale_init is None else float(absolute_scale_init)
        )
        self.scale_residual_min = float(scale_residual_min)
        self.scale_residual_max = float(scale_residual_max)
        if self.scale_cap <= 0:
            raise ValueError("Scale cap must be positive")
        if self.absolute_scale_init is not None and not 0.0 < self.absolute_scale_init < self.scale_cap:
            raise ValueError("Absolute scale initialization must be inside (0, scale_cap)")
        if self.absolute_scale_init is None and not (
            0.0 < self.scale_residual_min <= 1.0 <= self.scale_residual_max
        ):
            raise ValueError("Scale residual range must satisfy 0 < min <= 1 <= max")

        self.geometry_dim = int(geometry_dim)
        in_dim = int(feature_dim) + 3 + self.geometry_dim
        layers: list[nn.Module] = [nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.SiLU()]
        for _ in range(max(int(num_layers) - 1, 0)):
            layers.extend([nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        self.trunk = nn.Sequential(*layers)
        self.opacity_head = nn.Linear(hidden_dim, 1)
        self.offset_head = nn.Linear(hidden_dim, 3)
        self.scale_head = nn.Linear(hidden_dim, 3)
        self.rotation_head = nn.Linear(hidden_dim, 4)
        self.sh_head = nn.Linear(hidden_dim, self.sh_channels)
        self._initialize_heads()

    def _initialize_heads(self) -> None:
        heads = [self.opacity_head, self.offset_head, self.scale_head, self.rotation_head, self.sh_head]
        for head in heads:
            nn.init.normal_(head.weight, std=0.001)
            nn.init.zeros_(head.bias)
        with torch.no_grad():
            self.offset_head.weight.zero_()
            base_opacity = torch.sigmoid(torch.tensor(self.opacity_init_logit)).item()
            base_opacity = min(max(base_opacity, 1e-5), 1.0 - 1e-5)
            self.opacity_head.bias.fill_(math.log(base_opacity / (1.0 - base_opacity)))
            self.rotation_head.bias[0] = 1.0
            if self.absolute_scale_init is not None:
                scale_ratio = self.absolute_scale_init / self.scale_cap
                self.scale_head.bias.fill_(math.log(scale_ratio / (1.0 - scale_ratio)))

    def forward(
        self,
        features: torch.Tensor,
        points: torch.Tensor,
        base_scales: torch.Tensor | None = None,
        geometry_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, num_points, _ = points.shape
        inputs = [features, points]
        if self.geometry_dim > 0:
            if geometry_features is None or geometry_features.shape[-1] != self.geometry_dim:
                raise ValueError(f"Expected geometry features with dim={self.geometry_dim}")
            inputs.append(geometry_features)
        hidden = self.trunk(torch.cat(inputs, dim=-1))
        offset_direction = torch.tanh(self.offset_head(hidden))
        offset_norm = offset_direction.norm(dim=-1, keepdim=True).clamp_min(1.0)
        means = points + self.offset_limit * offset_direction / offset_norm
        opacity = torch.sigmoid(self.opacity_head(hidden))
        if self.absolute_scale_init is not None:
            if base_scales is not None:
                raise ValueError("Absolute-scale Gaussian head does not accept base scales")
            scales = self.scale_cap * torch.sigmoid(self.scale_head(hidden))
        else:
            if base_scales is None:
                raise ValueError("Residual-scale Gaussian head requires base scales")
            scale_multiplier = self.scale_residual_min + (
                self.scale_residual_max - self.scale_residual_min
            ) * torch.sigmoid(self.scale_head(hidden))
            scales = (base_scales * scale_multiplier).clamp(max=self.scale_cap)
        scales = scales.clamp_min(1e-5)
        rotations = F.normalize(self.rotation_head(hidden), dim=-1, eps=1e-6)
        sh = self.sh_head(hidden).view(batch_size, num_points, self.sh_dim, 3)
        sh_dc = (torch.sigmoid(sh[..., :1, :]) - 0.5) / SH_C0
        sh = torch.cat([sh_dc, sh[..., 1:, :]], dim=-2)
        return torch.cat([means, opacity, scales, rotations, sh.flatten(-2)], dim=-1)
