from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TriplanePyramid:
    f64: torch.Tensor
    f128: torch.Tensor
    f256: torch.Tensor

    @property
    def finest(self) -> torch.Tensor:
        return self.f256

    def scaled_gradient(self, scale: float) -> "TriplanePyramid":
        scale = float(scale)
        if scale == 1.0:
            return self

        def apply(tensor: torch.Tensor) -> torch.Tensor:
            if scale == 0.0:
                return tensor.detach()
            return tensor.detach() + scale * (tensor - tensor.detach())

        return TriplanePyramid(
            f64=apply(self.f64),
            f128=apply(self.f128),
            f256=apply(self.f256),
        )
