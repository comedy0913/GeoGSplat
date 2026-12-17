from __future__ import annotations

import torch


def mask_rendered_images(rendered, masks=None):
    """Black-background RGB from preset foreground masks or renderer alpha."""
    images = rendered['images'].float().clamp(0, 1)
    alphas = rendered['alphas'].float().clamp(0, 1)
    if masks is None:
        masked = (rendered['images'].float() - (1.0 - alphas)).clamp(0, 1)
        masks = alphas
        source = 'alpha'
    else:
        masks = masks.to(device=images.device, dtype=images.dtype)
        if masks.shape != alphas.shape:
            raise ValueError(f'Render masks must have shape {tuple(alphas.shape)}')
        if not torch.isfinite(masks).all() or masks.min() < 0 or masks.max() > 1:
            raise ValueError('Render masks must contain finite values in [0, 1]')
        masked = images * masks
        source = 'example'
    return {**rendered, 'images_raw': rendered['images'], 'images': masked, 'masks': masks, 'mask_source': source}


def render_gaussians(gaussians, camera_to_world, intrinsics, image_size=(256, 256), near=0.01, far=100.0, background=(1.0, 1.0, 1.0)):
    """Render every Gaussian with its full SH coefficients in the input camera frame."""
    from gsplat import rasterization

    if gaussians.ndim == 3:
        if gaussians.shape[0] != 1:
            raise ValueError('Rendering supports one scene at a time')
        gaussians = gaussians[0]
    camera_to_world = camera_to_world.detach().float().cpu()
    intrinsics = intrinsics.detach().float().cpu()
    if camera_to_world.ndim != 3 or camera_to_world.shape[-2:] != (4, 4):
        raise ValueError('Rendering cameras must have shape [views, 4, 4]')
    views = len(camera_to_world)
    if intrinsics.shape != (views, 4):
        raise ValueError('Rendering intrinsics must have shape [views, 4]')
    world_to_camera = torch.zeros_like(camera_to_world)
    rotation_transpose = camera_to_world[:, :3, :3].transpose(-1, -2)
    world_to_camera[:, :3, :3] = rotation_transpose
    world_to_camera[:, :3, 3] = -(rotation_transpose @ camera_to_world[:, :3, 3, None]).squeeze(-1)
    world_to_camera[:, 3, 3] = 1.0
    device = gaussians.device
    matrices = torch.zeros(views, 3, 3, dtype=torch.float32, device=device)
    matrices[:, 0, 0] = intrinsics[:, 0].to(device)
    matrices[:, 1, 1] = intrinsics[:, 1].to(device)
    matrices[:, 0, 2] = intrinsics[:, 2].to(device)
    matrices[:, 1, 2] = intrinsics[:, 3].to(device)
    matrices[:, 2, 2] = 1
    coefficients = gaussians[:, 11:].contiguous().float().view(len(gaussians), -1, 3)
    degree = int(round(coefficients.shape[1] ** 0.5 - 1))
    if (degree + 1) ** 2 != coefficients.shape[1]:
        raise ValueError('Gaussian color data must contain complete SH bands')
    height, width = image_size
    rgb_depth, alpha, _ = rasterization(
        means=gaussians[:, :3].contiguous().float(),
        quats=gaussians[:, 7:11].contiguous().float(),
        scales=gaussians[:, 4:7].contiguous().float(),
        opacities=gaussians[:, 3].contiguous().float(),
        colors=coefficients,
        viewmats=world_to_camera.to(device),
        Ks=matrices,
        width=width,
        height=height,
        near_plane=near,
        far_plane=far,
        backgrounds=torch.tensor(background, dtype=torch.float32, device=device).expand(views, 3),
        render_mode='RGB+ED',
        sh_degree=degree,
        packed=False,
    )
    return {
        'images': rgb_depth[..., :3].permute(0, 3, 1, 2),
        'depths': rgb_depth[..., 3:].permute(0, 3, 1, 2),
        'alphas': alpha.permute(0, 3, 1, 2),
    }
