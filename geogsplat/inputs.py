from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class EncoderInput:
    images_rgb: torch.Tensor
    plucker: torch.Tensor


@dataclass
class ImageFeatures:
    keys: torch.Tensor
    values: torch.Tensor


@dataclass
class SceneInput:
    encoder: EncoderInput


def prepare_input(images, intrinsics, camera_to_world, image_size):
    """Build RGB and Plücker-ray conditioning from prepared camera inputs."""
    device = images.device
    images = images.detach().float().cpu()
    intrinsics = intrinsics.detach().float().cpu()
    camera_to_world = camera_to_world.detach().float().cpu()
    if images.ndim != 5 or images.shape[0] != 1 or images.shape[2] != 3:
        raise ValueError('RGB must have shape [1, views, 3, height, width]')
    batch_size, views, _, height, width = images.shape
    if tuple((height, width)) != tuple(image_size):
        raise ValueError(f'Expected already-prepared RGB at resolution {tuple(image_size)}')
    if intrinsics.shape == (batch_size, views, 3, 3):
        intrinsics = torch.stack([
            intrinsics[..., 0, 0], intrinsics[..., 1, 1],
            intrinsics[..., 0, 2], intrinsics[..., 1, 2],
        ], dim=-1)
    if intrinsics.shape != (batch_size, views, 4):
        raise ValueError('Intrinsics must be [1, views, 4] in pixel units, or [1, views, 3, 3]')
    if camera_to_world.shape != (batch_size, views, 4, 4):
        raise ValueError('camera_to_world must have shape [1, views, 4, 4]')
    if views < 1 or any(not torch.isfinite(value).all() for value in [images, intrinsics, camera_to_world]):
        raise ValueError('Inputs must contain at least one view and only finite values')
    if images.min() < 0 or images.max() > 1 or (intrinsics[..., :2] <= 0).any():
        raise ValueError('RGB must lie in [0, 1] and focal lengths must be positive')
    expected_last_row = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(batch_size, views, 4)
    if not torch.allclose(camera_to_world[..., 3, :], expected_last_row, atol=1e-5, rtol=0):
        raise ValueError('Cameras must be rigid 4x4 transforms, not scaled homogeneous matrices')
    rotations = camera_to_world[..., :3, :3]
    if not torch.allclose(rotations @ rotations.transpose(-1, -2), torch.eye(3).expand_as(rotations), atol=2e-3, rtol=0):
        raise ValueError('Camera rotation blocks must be orthonormal')
    if not torch.allclose(torch.linalg.det(rotations), torch.ones(batch_size, views), atol=2e-3, rtol=0):
        raise ValueError('Camera rotation blocks must have determinant +1')
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(0, height - 1, height),
        torch.linspace(0, width - 1, width),
        indexing='ij',
    )
    pixel_x = grid_x.reshape(1, 1, -1).expand(batch_size, views, -1) + 0.5
    pixel_y = grid_y.reshape(1, 1, -1).expand(batch_size, views, -1) + 0.5
    focal_x, focal_y, center_x, center_y = intrinsics.chunk(4, dim=-1)
    coordinate_z = torch.ones_like(pixel_x)
    coordinate_x = (pixel_x - center_x) / focal_x * coordinate_z
    coordinate_y = (pixel_y - center_y) / focal_y * coordinate_z
    directions = torch.stack([coordinate_x, coordinate_y, coordinate_z.expand_as(coordinate_y)], dim=-1)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    rays_direction = directions @ rotations.transpose(-1, -2)
    rays_origin = camera_to_world[..., :3, 3][..., None, :].expand_as(rays_direction)
    moments = torch.cross(rays_origin, rays_direction, dim=-1)
    plucker = torch.cat([moments, rays_direction], dim=-1)
    plucker = plucker.reshape(batch_size, views, height, width, 6).permute(0, 1, 4, 2, 3).contiguous()
    mean = images.new_tensor([0.485, 0.456, 0.406]).reshape(1, 1, 3, 1, 1)
    standard_deviation = images.new_tensor([0.229, 0.224, 0.225]).reshape(1, 1, 3, 1, 1)
    images_rgb = (images - mean) / standard_deviation
    return SceneInput(EncoderInput(images_rgb.to(device), plucker.to(device)))
