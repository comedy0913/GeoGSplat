from __future__ import annotations

from dataclasses import dataclass

import torch

from geogsplat.models.triplane_types import TriplanePyramid


@dataclass(frozen=True)
class TokenPointMemory:
    tokens: torch.Tensor

    def scaled_gradient(self, scale: float) -> "TokenPointMemory":
        scale = float(scale)
        if scale == 1.0:
            return self
        if scale == 0.0:
            return TokenPointMemory(tokens=self.tokens.detach())
        scaled = self.tokens.detach() + scale * (self.tokens - self.tokens.detach())
        return TokenPointMemory(tokens=scaled)


@dataclass(frozen=True)
class TriplaneRepresentation:
    detail_tokens: torch.Tensor
    pyramid: TriplanePyramid | None

    def scaled_gradient(self, scale: float) -> "TriplaneRepresentation":
        scale = float(scale)

        def apply(tensor: torch.Tensor) -> torch.Tensor:
            if scale == 1.0:
                return tensor
            if scale == 0.0:
                return tensor.detach()
            return tensor.detach() + scale * (tensor - tensor.detach())

        return TriplaneRepresentation(
            detail_tokens=apply(self.detail_tokens),
            pyramid=None if self.pyramid is None else self.pyramid.scaled_gradient(scale),
        )


@dataclass
class PointDecodingOutput:
    coarse_points: torch.Tensor | None
    points: torch.Tensor
    point_features: torch.Tensor
    base_scales: torch.Tensor | None = None

    @property
    def anchors(self) -> torch.Tensor | None:
        return self.coarse_points
