from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from .config import ModelConfig
from .export_gaussians import save_gaussians_ply, save_pointcloud_ply
from .models import GeoGSplat
from .rendering import mask_rendered_images, render_gaussians
from .visualization import project_colors


class Predictor:
    def __init__(self, config, checkpoint, device='cuda:0', precision='bf16'):
        self.config = ModelConfig.load(config)
        self.device = torch.device(device)
        if self.device.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('The released inference demo requires a CUDA GPU')
        if precision not in ('bf16', 'fp32'):
            raise ValueError('precision must be bf16 or fp32')
        if precision == 'bf16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('This GPU does not support bf16; use --precision fp32')
        self.precision = precision
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.model = GeoGSplat(self.config)
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Place the released checkpoint at {checkpoint}')
        state = load_file(str(checkpoint), device='cpu')
        report = self.model.load_state_dict(state, strict=True)
        if report.missing_keys or report.unexpected_keys:
            raise RuntimeError(f'Checkpoint did not load strictly: {report}')
        self.state_entries = len(state)
        del state
        self.model.to(self.device).eval()

    def autocast(self):
        return torch.autocast('cuda', dtype=torch.bfloat16) if self.precision == 'bf16' else nullcontext()

    @torch.inference_mode()
    def predict(self, images, intrinsics, camera_to_world, return_intermediates=False):
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        with self.autocast():
            result = self.model(
                images.unsqueeze(0).to(self.device),
                intrinsics.unsqueeze(0).to(self.device),
                camera_to_world.unsqueeze(0).to(self.device),
                return_intermediates=return_intermediates,
            )
        torch.cuda.synchronize(self.device)
        if len(result['gaussians'][0]) != self.config.num_anchors * self.config.points_per_anchor:
            raise RuntimeError('Unexpected Gaussian count')
        if any(not torch.isfinite(result[name]).all() for name in ['points', 'anchors', 'gaussians']):
            raise RuntimeError('Inference produced non-finite geometry')
        result['stats'] = {
            'inference_seconds': time.perf_counter() - started,
            'peak_allocated_memory_mb': torch.cuda.max_memory_allocated(self.device) / 1024 ** 2,
            'precision': self.precision,
            'input_views': len(images),
            'gaussians': len(result['gaussians'][0]),
            'strict_state_entries': self.state_entries,
        }
        return result

    @torch.inference_mode()
    def render(self, prediction, camera_to_world, intrinsics, masks=None):
        with self.autocast():
            rendered = render_gaussians(
                prediction['gaussians'], camera_to_world, intrinsics,
                image_size=self.config.img_size,
                near=self.config.znear, far=self.config.zfar,
            )
        return mask_rendered_images(rendered, masks)

    def export(self, prediction, example, output_directory):
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        save_gaussians_ply(prediction['gaussians'][0], output_directory / 'gaussians.ply', self.config.sh_degree)
        points = prediction['points'][0].detach().cpu().numpy()
        centers = prediction['gaussians'][0, :, :3].detach().cpu().numpy()
        save_pointcloud_ply(points, project_colors(points, example), output_directory / 'points.ply')
        save_pointcloud_ply(centers, project_colors(centers, example), output_directory / 'centers.ply')
        np.savez_compressed(
            output_directory / 'prediction.npz',
            points=prediction['points'][0].detach().cpu().numpy(),
            anchors=prediction['anchors'][0].detach().cpu().numpy(),
            gaussians=prediction['gaussians'][0].detach().cpu().numpy(),
        )
        rendered = self.render(prediction, example.render_camera_to_world, example.render_intrinsics, example.render_masks)
        for index, image in enumerate(rendered['images']):
            pixels = (image.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            Image.fromarray(pixels).save(output_directory / f'render_{index:02d}.png')
        record = {'example': example.metadata['id'], 'level': example.metadata['level'], **prediction['stats']}
        (output_directory / 'run.json').write_text(json.dumps(record, indent=2) + '\n')
        return rendered
