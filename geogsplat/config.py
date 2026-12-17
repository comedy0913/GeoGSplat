from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    anchor_attention_depth: int
    anchor_radius_max_multiplier: float
    anchor_radius_min_multiplier: float
    anchor_radius_scale: float
    bg_color: str
    encoder_type: str
    gaussian_activation_checkpoint: bool
    gaussian_chunk_size: int
    gaussian_hidden_dim: int
    gaussian_local_spacing_multiplier: float
    gaussian_mlp_layers: int
    gaussian_offset_max_texels: float
    gaussian_opacity_init_logit: float
    gaussian_scale_cap: float
    gaussian_scale_init: float
    gaussian_scale_parameterization: str
    gaussian_scale_residual_max: float
    gaussian_scale_residual_min: float
    image_attention_heads: int
    image_encoder_depth: int
    image_feature_dim: int
    img_size: tuple
    mlp_ratio: int
    num_anchors: int
    patch_size: int
    point_anchor_detail_attention_layers: int
    point_attention_checkpoint: bool
    point_attention_heads: int
    point_coarse_attention_layers: int
    point_coarse_chunk_size: int
    point_coarse_source: str
    point_dense_attention_layers: int
    point_dense_plane: str
    point_detail_representation: str
    point_direct_offset_radius: float
    point_feature_dim: int
    point_gaussian_feature_source: str
    point_gaussian_use_child_features: bool
    point_hierarchy_type: str
    point_legacy_uv_projection: bool
    point_local_region_type: str
    point_normal_residual_ratio: float
    point_patch_extent: float
    point_query_chunk_size: int
    point_sphere_residual_ratio: float
    point_tangent_residual_ratio: float
    point_triplane_memory_resolution: int
    point_triplane_points_per_query: int
    points_per_anchor: int
    query_init_std: float
    seed: int
    sh_degree: int
    shared_attention_depth: int
    triplane_activation_checkpoint: bool
    triplane_attention_depth: int
    triplane_attention_heads: int
    triplane_attention_refine: bool
    triplane_attention_stages: tuple
    triplane_feature_dim: int
    triplane_image_context_tokens: int
    triplane_image_refine_chunk_size: int
    triplane_image_refine_dim: int
    triplane_image_refine_heads: int
    triplane_image_refine_stages: tuple
    triplane_mid_channels: tuple
    triplane_out_resolution: int
    triplane_pos_freqs: int
    triplane_resolution: int
    model_type: str
    znear: float
    zfar: float

    @classmethod
    def load(cls, path):
        values = json.loads(Path(path).read_text())
        for name, annotation in cls.__annotations__.items():
            if annotation == "tuple" and name in values:
                values[name] = tuple(values[name])
        result = cls(**values)
        if result.model_type != "geogsplat" or result.encoder_type != "native":
            raise ValueError("Only the released GeoGSplat native model is supported")
        if (result.point_coarse_source, result.point_detail_representation,
                result.point_local_region_type, result.point_hierarchy_type) != (
                "tokens", "triplane", "sphere", "sparse_dense"):
            raise ValueError("Configuration does not match the released spherical Anchor model")
        if result.point_gaussian_feature_source != "triplane" or result.point_gaussian_use_child_features:
            raise ValueError("The released Gaussian head queries Triplane features only")
        if result.anchor_attention_depth != result.shared_attention_depth or result.triplane_attention_depth != result.shared_attention_depth:
            raise ValueError("Anchor and Triplane queries must use the same shared attention blocks")
        return result
