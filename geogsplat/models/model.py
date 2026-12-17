from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from geogsplat.models.image_encoder import ImageEncoder
from geogsplat.models.point_to_gaussian import PointToGaussianHead
from geogsplat.models.geometry_decoder import GeometryDecoder
from geogsplat.models.geometry_types import TriplaneRepresentation, PointDecodingOutput
from geogsplat.models.triplane import TriplaneBranch


class GeometryGuidedModel(ImageEncoder):
    gaussian_feature_dim: int

    def __init__(self, opt) -> None:
        super().__init__(opt)
        scale_parameterization = str(opt.gaussian_scale_parameterization)
        if scale_parameterization == "model_default":
            scale_parameterization = "geometry_adaptive"
        self.gaussian_scale_parameterization = scale_parameterization
        self.point_to_gaussian_head = PointToGaussianHead(
            feature_dim=int(self.gaussian_feature_dim),
            hidden_dim=int(opt.gaussian_hidden_dim),
            num_layers=int(opt.gaussian_mlp_layers),
            sh_degree=int(opt.sh_degree),
            scale_cap=float(opt.gaussian_scale_cap),
            opacity_init_logit=float(opt.gaussian_opacity_init_logit),
            offset_limit=(
                float(opt.gaussian_offset_max_texels)
                * 2.0
                / max(int(opt.triplane_out_resolution) - 1, 1)
            ),
            absolute_scale_init=(
                float(opt.gaussian_scale_init)
                if self.gaussian_scale_parameterization == "absolute"
                else None
            ),
            scale_residual_min=float(opt.gaussian_scale_residual_min),
            scale_residual_max=float(opt.gaussian_scale_residual_max),
        )

    def generate_pointcloud(self, model_input, encoder_latent=None, planes=None, training_step=None):
        return self.generate_pointcloud_output(
            model_input,
            encoder_latent=encoder_latent,
            planes=planes,
            training_step=training_step,
        ).points

    def gaussian_base_scales(self, output: PointDecodingOutput) -> torch.Tensor:
        if output.base_scales is not None:
            return output.base_scales
        spacing = 2.0 / max(float(output.points.shape[1]) ** (1.0 / 3.0), 1.0)
        scale = float(self.opt.gaussian_local_spacing_multiplier) * spacing
        return output.points.new_full((*output.points.shape[:2], 3), scale).clamp_min(1e-5)

    def gaussian_features(
        self,
        representation,
        output: PointDecodingOutput,
        points: torch.Tensor,
        start: int,
        end: int,
    ) -> torch.Tensor:
        raise NotImplementedError

    def build_gaussians(
        self,
        representation,
        output: PointDecodingOutput,
        coordinate_grad_scale: float = 1.0,
    ) -> torch.Tensor:
        points = output.points
        points_for_gaussians = points.detach() + float(coordinate_grad_scale) * (
            points - points.detach()
        )
        base_scales = None
        if self.gaussian_scale_parameterization == "geometry_adaptive":
            base_scales = self.gaussian_base_scales(output)
            base_scales = base_scales.detach() + float(coordinate_grad_scale) * (
                base_scales - base_scales.detach()
            )
        chunk_size = max(int(self.opt.gaussian_chunk_size), 1)
        use_checkpoint = (
            bool(self.opt.gaussian_activation_checkpoint)
            and self.training
            and torch.is_grad_enabled()
        )
        chunks = []
        for start in range(0, points.shape[1], chunk_size):
            end = min(start + chunk_size, points.shape[1])
            chunk_points = points_for_gaussians[:, start:end]
            chunk_scales = None if base_scales is None else base_scales[:, start:end]

            def build_chunk(
                chunk_points,
                chunk_scales,
                chunk_start=start,
                chunk_end=end,
            ):
                features = self.gaussian_features(
                    representation,
                    output,
                    chunk_points,
                    chunk_start,
                    chunk_end,
                )
                return self.point_to_gaussian_head(features, chunk_points, base_scales=chunk_scales)

            if use_checkpoint:
                chunks.append(
                    checkpoint(
                        build_chunk,
                        chunk_points,
                        chunk_scales,
                        use_reentrant=False,
                    )
                )
            else:
                chunks.append(build_chunk(chunk_points, chunk_scales))
        return torch.cat(chunks, dim=1)

    def forward(self, images, intrinsics, camera_to_world, return_intermediates=False):
        from geogsplat.inputs import prepare_input

        model_input = prepare_input(images, intrinsics, camera_to_world, self.opt.img_size)
        encoder_latent = self.forward_encoder(model_input.encoder)
        representation = self.forward_triplane(model_input, encoder_latent=encoder_latent)
        output = self.generate_pointcloud_output(
            model_input,
            encoder_latent=encoder_latent,
            planes=representation,
        )
        result = {
            "points": output.points.float(),
            "anchors": output.coarse_points.float(),
            "gaussians": self.build_gaussians(representation, output).float(),
        }
        if return_intermediates:
            result["intermediates"] = {
                "image_keys": encoder_latent.keys,
                "image_values": encoder_latent.values,
                "triplane_64": representation.pyramid.f64,
                "triplane_128": representation.pyramid.f128,
                "triplane_256": representation.pyramid.f256,
                "point_features": output.point_features,
            }
        return result


class GeoGSplat(GeometryGuidedModel):
    def __init__(self, opt) -> None:
        self.gaussian_feature_source = str(opt.point_gaussian_feature_source)
        self.gaussian_use_child_features = bool(opt.point_gaussian_use_child_features)
        self.gaussian_feature_dim = 3 * int(opt.triplane_feature_dim)
        if self.gaussian_feature_source == "triplane" and self.gaussian_use_child_features:
            self.gaussian_feature_dim += int(opt.point_feature_dim)
        super().__init__(opt)
        if str(opt.point_local_region_type) != "sphere":
            raise ValueError("GeoGSplat requires point_local_region_type=sphere")
        self.triplane_branch = TriplaneBranch(opt)
        self.geometry_decoder = GeometryDecoder(opt)

    def forward_triplane(self, model_input, encoder_latent=None):
        if encoder_latent is None:
            encoder_latent = self.forward_encoder(model_input.encoder)
        detail_tokens = self.triplane_branch.forward_detail_tokens(
            encoder_latent,
            self.attention_backbone.decoder_blocks,
            int(self.opt.triplane_attention_depth),
            int(self.opt.triplane_pos_freqs),
        )
        needs_pyramid = (
            str(self.opt.point_detail_representation) == "triplane"
            or str(self.opt.point_gaussian_feature_source) == "triplane"
            or str(self.opt.point_coarse_source) == "triplane"
        )
        pyramid = (
            self.triplane_branch.build_pyramid(detail_tokens, encoder_latent)
            if needs_pyramid
            else None
        )
        return TriplaneRepresentation(detail_tokens=detail_tokens, pyramid=pyramid)

    def generate_pointcloud_output(
        self,
        model_input,
        encoder_latent=None,
        pyramid=None,
        training_step=None,
        planes=None,
    ) -> PointDecodingOutput:
        if pyramid is None:
            pyramid = planes
        if encoder_latent is None:
            encoder_latent = self.forward_encoder(model_input.encoder)
        if pyramid is None:
            pyramid = self.forward_triplane(model_input, encoder_latent=encoder_latent)
        return self.geometry_decoder(
            encoder_latent,
            self.attention_backbone.decoder_blocks,
            int(self.opt.anchor_attention_depth),
            pyramid,
        )

    def gaussian_features(self, representation, output, points, start, end):
        if self.gaussian_feature_source == "child":
            return output.point_features[:, start:end]
        if representation.pyramid is None:
            raise ValueError("Triplane Gaussian features require a triplane pyramid")
        sampled = TriplaneBranch.sample_planes(
            representation.pyramid.f256,
            points.to(representation.pyramid.f256.dtype),
        )
        triplane_features = sampled.reshape(*sampled.shape[:2], -1)
        if not self.gaussian_use_child_features:
            return triplane_features
        point_features = output.point_features[:, start:end].to(triplane_features.dtype)
        return torch.cat([triplane_features, point_features], dim=-1)
