from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch


@dataclass
class Example:
    directory: Path
    metadata: dict
    images: torch.Tensor
    intrinsics: torch.Tensor
    camera_to_world: torch.Tensor
    render_intrinsics: torch.Tensor
    render_camera_to_world: torch.Tensor
    render_masks: torch.Tensor | None = None


def load_example(directory):
    directory = Path(directory)
    metadata = json.loads((directory / 'example.json').read_text())
    if metadata.get('level') not in ('Object-level', 'Scene-level'):
        raise ValueError('Example level must be Object-level or Scene-level')
    if metadata.get('cameras_pre_normalized') is not True:
        raise ValueError('Prepare and normalize cameras before using the inference demo')
    with np.load(directory / 'inputs.npz', allow_pickle=False) as archive:
        required = {'images', 'intrinsics', 'camera_to_world', 'render_intrinsics', 'render_camera_to_world'}
        if not required <= set(archive.files) or set(archive.files) - required - {'render_masks'}:
            raise ValueError(f'Example archive requires {sorted(required)} and optional render_masks')
        arrays = {name: torch.from_numpy(archive[name].copy()).float() for name in required}
        if 'render_masks' in archive:
            masks = torch.from_numpy(archive['render_masks'].copy()).float()
            expected_shape = (len(arrays['render_camera_to_world']), 1, *arrays['images'].shape[-2:])
            if tuple(masks.shape) != expected_shape:
                raise ValueError(f'render_masks must have shape {expected_shape}')
            if not torch.isfinite(masks).all() or masks.min() < 0 or masks.max() > 1:
                raise ValueError('render_masks must contain finite values in [0, 1]')
            arrays['render_masks'] = masks
    if len(arrays['images']) != metadata['input_views']:
        raise ValueError('Input view count disagrees with metadata')
    return Example(directory, metadata, **arrays)
