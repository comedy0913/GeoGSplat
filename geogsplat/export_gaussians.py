# SPDX-License-Identifier: Apache-2.0
"""Standard 3D Gaussian Splatting .ply writer (SuperSplat / Inria viewer format).

Layout per row (no normals stored):
    x y z                                         (3)
    f_dc_0 f_dc_1 f_dc_2                          (SH degree-0 RGB DC)
    f_rest_0 .. f_rest_{(K-1)*3-1}                (SH degree>=1 coeffs, K = (deg+1)^2)
    opacity                                       (logit, before sigmoid)
    scale_0 scale_1 scale_2                       (log-scale, before exp)
    rot_0 rot_1 rot_2 rot_3                       (quaternion w x y z, will be normalized)

The official 3DGS code stores raw activations (logit-opacity / log-scale)
because viewers re-apply ``sigmoid`` and ``exp``. We follow that convention,
so the input tensor is expected to be the **post-activation** values
produced by ``PointToGaussianHead.forward`` and we **invert** the activation here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement


def _logit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


def save_pointcloud_ply(points, colors, path):
    if torch.is_tensor(points):
        points = points.detach().float().cpu().numpy()
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError('Point positions and RGB must have shape [points, 3]')
    if not np.isfinite(points).all() or not np.isfinite(colors).all():
        raise ValueError('Point positions and RGB must be finite')
    colors = np.round(colors.clip(0, 1) * 255).astype(np.uint8)
    vertices = np.empty(len(points), dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    for index, name in enumerate(['x', 'y', 'z']):
        vertices[name] = points[:, index]
    for index, name in enumerate(['red', 'green', 'blue']):
        vertices[name] = colors[:, index]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(vertices, 'vertex')], text=False).write(path)


def save_gaussians_ply(
    gaussians: torch.Tensor,
    path: str | Path,
    sh_degree: int = 3,
) -> None:
    """Save one batch element of post-activation gaussians as a 3DGS .ply.

    Args:
        gaussians: ``(N, F)`` tensor (single scene, no batch dim).
            Layout produced by ``PointToGaussianHead.forward``:
                xyz(3) | opacity(1, post-sigmoid) | scale(3, post-exp)
                | rot(4) | sh_flat((deg+1)**2 * 3, DC then bands)
        path: output path (parent dirs created).
        sh_degree: SH degree of the GS head.
    """
    if gaussians.ndim != 2:
        raise ValueError(f"save_gaussians_ply expects (N, F) tensor, got {gaussians.shape}")

    g = gaussians.detach().to(torch.float32).cpu()
    n_sh = (sh_degree + 1) ** 2                                  # K
    expected = 3 + 1 + 3 + 4 + n_sh * 3
    if g.shape[1] != expected:
        raise ValueError(
            f"Gaussian feature dim {g.shape[1]} does not match sh_degree={sh_degree} "
            f"(expected {expected})."
        )

    xyz       = g[:, 0:3]
    opacity_a = g[:, 3:4]              # post-sigmoid
    scale_a   = g[:, 4:7]              # post-exp
    rot       = g[:, 7:11]
    sh_flat   = g[:, 11:11 + n_sh * 3].view(-1, n_sh, 3)

    # Re-invert activations so viewers that apply sigmoid/exp see correct values.
    opacity_raw = _logit(opacity_a)
    scale_raw   = torch.log(scale_a.clamp_min(1e-8))
    rot_norm    = torch.nn.functional.normalize(rot, dim=-1)

    # SH layout: f_dc_{0..2} (DC band, 3 channels), then
    # f_rest_{0..(K-1)*3-1} = "all higher bands flattened in [bands, channels]" order.
    # The reference 3DGS save format stores rest as (channels, bands) — viewer compat
    # is more tolerant to either order, but we follow the channels-major Inria layout.
    f_dc   = sh_flat[:, 0, :]                                    # (N, 3)
    if n_sh > 1:
        f_rest = sh_flat[:, 1:, :].permute(0, 2, 1).reshape(-1, (n_sh - 1) * 3)  # (N, (K-1)*3)
    else:
        f_rest = torch.zeros((g.shape[0], 0), dtype=torch.float32)

    # Build structured numpy array for plyfile.
    cols = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
    ]
    cols += [(f"f_rest_{i}", "f4") for i in range(f_rest.shape[1])]
    cols += [("opacity", "f4")]
    cols += [(f"scale_{i}", "f4") for i in range(3)]
    cols += [(f"rot_{i}", "f4") for i in range(4)]

    arr = np.empty(g.shape[0], dtype=cols)
    arr["x"] = xyz[:, 0].numpy()
    arr["y"] = xyz[:, 1].numpy()
    arr["z"] = xyz[:, 2].numpy()
    arr["f_dc_0"] = f_dc[:, 0].numpy()
    arr["f_dc_1"] = f_dc[:, 1].numpy()
    arr["f_dc_2"] = f_dc[:, 2].numpy()
    for i in range(f_rest.shape[1]):
        arr[f"f_rest_{i}"] = f_rest[:, i].numpy()
    arr["opacity"] = opacity_raw[:, 0].numpy()
    for i in range(3):
        arr[f"scale_{i}"] = scale_raw[:, i].numpy()
    for i in range(4):
        arr[f"rot_{i}"] = rot_norm[:, i].numpy()

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    el = PlyElement.describe(arr, "vertex")
    PlyData([el], text=False).write(str(out_path))


__all__ = ["save_gaussians_ply"]
