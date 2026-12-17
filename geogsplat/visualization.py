from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation


SH_C0 = 0.2820947917738781


def covariance_from_parameters(gaussians):
    quaternion = gaussians[:, 7:11]
    quaternion = quaternion / np.maximum(np.linalg.norm(quaternion, axis=1, keepdims=True), 1e-12)
    rotations = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]]).as_matrix().astype(np.float32)
    scaled = rotations * gaussians[:, None, 4:7]
    return scaled @ np.swapaxes(scaled, -1, -2)


def sh_colors(centers, coefficients, camera, basis_rotation, clip=True):
    directions = (centers-np.asarray(camera, dtype=np.float32)) @ basis_rotation
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    basis_count = coefficients.shape[1]
    if basis_count not in (1, 4, 9, 16):
        raise ValueError(f'Unsupported SH basis count {basis_count}')
    basis = np.empty((len(centers), basis_count), dtype=np.float32)
    basis[:, 0] = SH_C0
    coordinate_x, coordinate_y, coordinate_z = directions.T
    if basis_count > 1:
        basis[:, 1] = -0.48860251190292*coordinate_y
        basis[:, 2] = 0.48860251190292*coordinate_z
        basis[:, 3] = -0.48860251190292*coordinate_x
    if basis_count > 4:
        square_z = coordinate_z**2
        cosine_term = coordinate_x**2-coordinate_y**2
        sine_term = 2*coordinate_x*coordinate_y
        basis[:, 4] = 0.5462742152960395*sine_term
        basis[:, 5] = -1.092548430592079*coordinate_z*coordinate_y
        basis[:, 6] = 0.9461746957575601*square_z-0.3153915652525201
        basis[:, 7] = -1.092548430592079*coordinate_z*coordinate_x
        basis[:, 8] = 0.5462742152960395*cosine_term
    if basis_count > 9:
        cubic_cosine = coordinate_x*cosine_term-coordinate_y*sine_term
        cubic_sine = coordinate_x*sine_term+coordinate_y*cosine_term
        quadratic_term = -2.285228997322329*square_z+0.4570457994644658
        basis[:, 9] = -0.5900435899266435*cubic_sine
        basis[:, 10] = 1.445305721320277*coordinate_z*sine_term
        basis[:, 11] = quadratic_term*coordinate_y
        basis[:, 12] = coordinate_z*(1.865881662950577*square_z-1.119528997770346)
        basis[:, 13] = quadratic_term*coordinate_x
        basis[:, 14] = 1.445305721320277*coordinate_z*cosine_term
        basis[:, 15] = -0.5900435899266435*cubic_cosine
    colors = np.einsum('nk,nkc->nc', basis, coefficients, optimize=True)+0.5
    return colors.clip(0, 1) if clip else colors


def project_colors(points, example):
    colors = np.full((len(points), 3), 0.6, dtype=np.float32)
    best_depth = np.full(len(points), np.inf)
    for image, intrinsics, pose in zip(example.images.numpy(), example.intrinsics.numpy(), example.camera_to_world.numpy()):
        coordinates = (points - pose[:3, 3]) @ pose[:3, :3]
        depth = coordinates[:, 2]
        safe_depth = np.maximum(depth, 1e-8)
        pixel_x = coordinates[:, 0] / safe_depth * intrinsics[0] + intrinsics[2] - 0.5
        pixel_y = coordinates[:, 1] / safe_depth * intrinsics[1] + intrinsics[3] - 0.5
        valid = (depth > 0.01) & (depth < best_depth) & (pixel_x >= 0) & (pixel_x < image.shape[2] - 1) & (pixel_y >= 0) & (pixel_y < image.shape[1] - 1)
        indices = np.flatnonzero(valid)
        if len(indices):
            colors[indices] = np.stack([map_coordinates(channel, [pixel_y[indices], pixel_x[indices]], order=1, mode='nearest') for channel in image], axis=-1)
            best_depth[indices] = depth[indices]
    return colors
