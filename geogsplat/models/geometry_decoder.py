from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch3d.ops import knn_points
from torch.utils.checkpoint import checkpoint

from geogsplat.models.point_attention import PointCrossAttentionBlock, chunked_cross_attention
from geogsplat.models.geometry_types import TriplaneRepresentation, PointDecodingOutput
from geogsplat.models.triplane import TriplaneBranch
from geogsplat.models.anchor_query import TriplaneAnchorQuery


class GeometryDecoder(nn.Module):
    def __init__(self, opt) -> None:
        super().__init__()
        self.coarse_count = int(opt.num_anchors)
        self.children_per_coarse = int(opt.points_per_anchor)
        self.grid_size = int(round(math.sqrt(self.children_per_coarse)))
        if self.grid_size**2 != self.children_per_coarse:
            raise ValueError("Minimal local patch requires a square children-per-coarse count")
        self.feature_dim = int(opt.point_feature_dim)
        self.gaussian_feature_dim = 3 * int(opt.triplane_feature_dim)
        self.coarse_chunk_size = max(int(opt.point_coarse_chunk_size), 1)
        self.query_chunk_size = max(int(opt.point_query_chunk_size), 1)
        self.activation_checkpoint = bool(opt.point_attention_checkpoint)
        self.patch_extent = float(opt.point_patch_extent)
        self.scale_multiplier = float(opt.anchor_radius_scale)
        self.scale_min_multiplier = float(opt.anchor_radius_min_multiplier)
        self.scale_max_multiplier = float(opt.anchor_radius_max_multiplier)
        self.tangent_residual_ratio = float(opt.point_tangent_residual_ratio)
        self.normal_residual_ratio = float(opt.point_normal_residual_ratio)
        self.direct_offset_radius = float(opt.point_direct_offset_radius)
        self.sphere_residual_ratio = float(opt.point_sphere_residual_ratio)
        self.gaussian_spacing_multiplier = float(opt.gaussian_local_spacing_multiplier)
        self.use_geometry_base_scale = str(opt.gaussian_scale_parameterization) != "absolute"
        self.coarse_source = str(opt.point_coarse_source)
        self.detail_representation = str(opt.point_detail_representation)
        self.local_region_type = str(opt.point_local_region_type)
        self.hierarchy_type = str(opt.point_hierarchy_type)
        self.gaussian_feature_source = str(opt.point_gaussian_feature_source)
        self.legacy_uv_projection = bool(opt.point_legacy_uv_projection)

        embed_dim = int(opt.image_feature_dim)
        self.embed_dim = embed_dim
        self.dense_plane = str(opt.point_dense_plane)
        plane_dim = int(
            opt.triplane_mid_channels[1] if self.dense_plane == "f128" else opt.triplane_feature_dim
        )

        if self.coarse_source == "triplane":
            self.anchor_head = TriplaneAnchorQuery(
                coarse_count=self.coarse_count,
                points_per_query=int(opt.point_triplane_points_per_query),
                in_channels=int(opt.triplane_mid_channels[0]),
                embed_dim=embed_dim,
                num_heads=int(opt.point_attention_heads),
                num_layers=int(opt.point_coarse_attention_layers),
                memory_resolution=int(opt.point_triplane_memory_resolution),
                position_frequencies=int(opt.triplane_pos_freqs),
                token_std=float(opt.query_init_std),
                seed=int(opt.seed),
            )
        elif self.coarse_source == "detail_tokens":
            self.detail_anchor_projection = nn.Sequential(
                nn.LayerNorm(3 * embed_dim),
                nn.Linear(3 * embed_dim, embed_dim),
            )
            self.anchor_center_head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 3))
        else:
            self.anchor_queries = nn.Parameter(
                float(opt.query_init_std) * torch.randn(self.coarse_count, embed_dim)
            )
            if self.hierarchy_type != "direct_dense":
                self.anchor_center_head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 3))

        if self.hierarchy_type == "direct_dense":
            self.direct_slot_embeddings = nn.Parameter(
                float(opt.query_init_std) * torch.randn(self.children_per_coarse, embed_dim)
            )
            self.direct_dense_head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 3))
            if self.gaussian_feature_source == "child":
                self.direct_feature_projection = nn.Linear(embed_dim, self.gaussian_feature_dim)
            engine = torch.quasirandom.SobolEngine(3, scramble=True, seed=int(opt.seed) + 41)
            references = engine.draw(self.coarse_count * self.children_per_coarse)
            references = references.mul(1.8).sub(0.9).clamp(-0.95, 0.95)
            self.register_buffer(
                "direct_reference_raw",
                torch.atanh(references).reshape(self.coarse_count, self.children_per_coarse, 3),
                persistent=True,
            )
            nn.init.normal_(self.direct_dense_head[-1].weight, std=1e-4)
            nn.init.zeros_(self.direct_dense_head[-1].bias)
            return

        self.frame_head = None
        self.scale_head = None
        if self.local_region_type == "patch" or self.detail_representation == "tokens":
            self.frame_head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 6))
            self.scale_head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 2))
        elif self.local_region_type == "sphere":
            self.anchor_radius_head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 1))

        if self.local_region_type != "direct":
            self.anchor_feature_projection = nn.Linear(embed_dim, self.feature_dim)
        self.point_queries = nn.Parameter(
            float(opt.query_init_std) * torch.randn(self.children_per_coarse, self.feature_dim)
        )
        self.point_offset_head = nn.Sequential(nn.LayerNorm(self.feature_dim), nn.Linear(self.feature_dim, 3))
        if self.gaussian_feature_source == "child":
            self.child_gaussian_projection = nn.Linear(self.feature_dim, self.gaussian_feature_dim)

        if self.detail_representation == "tokens":
            self.anchor_position_projection = nn.Sequential(
                nn.Linear(3, embed_dim),
                nn.SiLU(),
                nn.Linear(embed_dim, embed_dim),
            )
            self.anchor_detail_blocks = nn.ModuleList(
                [
                    PointCrossAttentionBlock(
                        query_dim=embed_dim,
                        context_dim=embed_dim,
                        heads=int(opt.point_attention_heads),
                    )
                    for _ in range(int(opt.point_anchor_detail_attention_layers))
                ]
            )
            self.uv_projection = nn.Sequential(
                nn.Linear(2, self.feature_dim),
                nn.SiLU(),
                nn.Linear(self.feature_dim, self.feature_dim),
            )
        elif self.local_region_type == "direct":
            self.direct_anchor_projection = nn.Sequential(
                nn.LayerNorm(3 * int(opt.triplane_feature_dim)),
                nn.Linear(3 * int(opt.triplane_feature_dim), self.feature_dim),
            )
        else:
            self.triplane_feature_projection = nn.Linear(plane_dim, self.feature_dim)
            local_position_dim = 5 if self.local_region_type == "patch" else 6
            self.local_position_projection = nn.Sequential(
                nn.Linear(local_position_dim, self.feature_dim),
                nn.SiLU(),
                nn.Linear(self.feature_dim, self.feature_dim),
            )
            if self.local_region_type == "patch" and self.legacy_uv_projection:
                self.uv_projection = nn.Sequential(
                    nn.Linear(2, self.feature_dim),
                    nn.SiLU(),
                    nn.Linear(self.feature_dim, self.feature_dim),
                )
            self.point_attention_blocks = nn.ModuleList(
                [
                    PointCrossAttentionBlock(
                        query_dim=self.feature_dim,
                        context_dim=self.feature_dim,
                        heads=int(opt.point_attention_heads),
                    )
                    for _ in range(int(opt.point_dense_attention_layers))
                ]
            )

        engine = torch.quasirandom.SobolEngine(3, scramble=True, seed=int(opt.seed) + 17)
        references = engine.draw(self.coarse_count).mul(1.8).sub(0.9).clamp(-0.95, 0.95)
        self.register_buffer("anchor_reference_raw", torch.atanh(references), persistent=True)
        child_coordinates = torch.linspace(-1.0, 1.0, self.grid_size)
        child_v, child_u = torch.meshgrid(child_coordinates, child_coordinates, indexing="ij")
        child_uv = torch.stack([child_u, child_v], dim=-1).reshape(self.children_per_coarse, 2)
        self.register_buffer("child_uv", child_uv, persistent=True)
        context_coordinates = torch.linspace(-self.patch_extent, self.patch_extent, self.grid_size)
        context_v, context_u = torch.meshgrid(context_coordinates, context_coordinates, indexing="ij")
        context_uv = torch.stack([context_u, context_v], dim=-1).reshape(self.children_per_coarse, 2)
        self.register_buffer("context_uv", context_uv, persistent=True)
        if self.local_region_type == "sphere":
            sphere_engine = torch.quasirandom.SobolEngine(3, scramble=True, seed=int(opt.seed) + 29)
            sphere_sample = sphere_engine.draw(self.children_per_coarse).clamp(1e-6, 1.0 - 1e-6)
            radius = sphere_sample[:, 0].pow(1.0 / 3.0)
            azimuth = 2.0 * math.pi * sphere_sample[:, 1]
            cosine = 2.0 * sphere_sample[:, 2] - 1.0
            sine = (1.0 - cosine.square()).clamp_min(0.0).sqrt()
            sphere_offsets = torch.stack(
                [radius * sine * torch.cos(azimuth), radius * sine * torch.sin(azimuth), radius * cosine],
                dim=-1,
            )
            self.register_buffer("sphere_offsets", sphere_offsets, persistent=True)

        if hasattr(self, "anchor_center_head"):
            nn.init.normal_(self.anchor_center_head[-1].weight, std=1e-4)
            nn.init.zeros_(self.anchor_center_head[-1].bias)
        if self.frame_head is not None:
            nn.init.normal_(self.frame_head[-1].weight, std=1e-4)
            with torch.no_grad():
                self.frame_head[-1].bias.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
        if self.scale_head is not None:
            nn.init.zeros_(self.scale_head[-1].weight)
            nn.init.zeros_(self.scale_head[-1].bias)
        if hasattr(self, "anchor_radius_head"):
            nn.init.zeros_(self.anchor_radius_head[-1].weight)
            nn.init.zeros_(self.anchor_radius_head[-1].bias)
        nn.init.normal_(self.point_offset_head[-1].weight, std=1e-4)
        nn.init.zeros_(self.point_offset_head[-1].bias)

    @staticmethod
    def _orthonormal_frame(raw_frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tangent_u = F.normalize(raw_frame[..., :3], dim=-1, eps=1e-6)
        raw_v = raw_frame[..., 3:]
        tangent_v = F.normalize(
            raw_v - (raw_v * tangent_u).sum(dim=-1, keepdim=True) * tangent_u,
            dim=-1,
            eps=1e-6,
        )
        normal = F.normalize(torch.cross(tangent_u, tangent_v, dim=-1), dim=-1, eps=1e-6)
        return tangent_u, tangent_v, normal

    def _coarse_spacing(self, points: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            distances = knn_points(
                points.float(),
                points.float(),
                K=min(5, self.coarse_count),
                return_nn=False,
                return_sorted=True,
            ).dists
            spacing = distances[..., 1:].clamp_min(1e-12).sqrt().median(dim=-1).values
        return spacing.to(points.dtype).clamp_min(1e-3)

    def _decode_structure_features(self, encoder_latent, decoder_blocks, depth: int) -> torch.Tensor:
        features = self.anchor_queries.unsqueeze(0).expand(encoder_latent.keys.shape[0], -1, -1)
        for layer in decoder_blocks[:depth]:
            features = layer(features, encoder_latent.keys, encoder_latent.values)
        return features

    def decode_coarse(
        self,
        encoder_latent,
        decoder_blocks,
        depth: int,
        representation: TriplaneRepresentation,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.coarse_source == "triplane":
            if representation.pyramid is None:
                raise ValueError("Triplane coarse decoding requires a triplane pyramid")
            return self.anchor_head(representation.pyramid.f64)
        if self.coarse_source == "detail_tokens":
            detail_tokens = representation.detail_tokens.reshape(
                representation.detail_tokens.shape[0], 3, self.coarse_count, self.embed_dim
            )
            features = self.detail_anchor_projection(
                detail_tokens.permute(0, 2, 1, 3).reshape(
                    representation.detail_tokens.shape[0], self.coarse_count, 3 * self.embed_dim
                )
            )
        else:
            features = self._decode_structure_features(encoder_latent, decoder_blocks, depth)
        raw = self.anchor_reference_raw.unsqueeze(0) + self.anchor_center_head(features).float()
        return torch.tanh(raw).to(features.dtype), features

    def _project_output_features(self, features: torch.Tensor) -> torch.Tensor:
        if self.gaussian_feature_source == "child":
            return self.child_gaussian_projection(features)
        return features

    def _direct_dense(self, encoder_latent, decoder_blocks, depth: int) -> PointDecodingOutput:
        features = self._decode_structure_features(encoder_latent, decoder_blocks, depth)
        slot_features = features[:, :, None] + self.direct_slot_embeddings[None, None]
        raw = self.direct_reference_raw[None] + self.direct_dense_head(slot_features).float()
        points = torch.tanh(raw).to(slot_features.dtype).reshape(features.shape[0], -1, 3)
        point_features = slot_features
        if self.gaussian_feature_source == "child":
            point_features = self.direct_feature_projection(point_features)
        point_features = point_features.reshape(features.shape[0], -1, point_features.shape[-1])
        return PointDecodingOutput(
            coarse_points=None,
            points=points,
            point_features=point_features,
            base_scales=None,
        )

    def _frame_and_scale(self, coarse_points: torch.Tensor, coarse_tokens: torch.Tensor):
        tangent_u, tangent_v, normals = self._orthonormal_frame(self.frame_head(coarse_tokens))
        spacing = self._coarse_spacing(coarse_points) * self.scale_multiplier
        multipliers = self.scale_min_multiplier + (
            self.scale_max_multiplier - self.scale_min_multiplier
        ) * torch.sigmoid(self.scale_head(coarse_tokens))
        return tangent_u, tangent_v, normals, spacing.unsqueeze(-1) * multipliers

    def _token_detail_dense(
        self,
        coarse_points: torch.Tensor,
        coarse_tokens: torch.Tensor,
        representation: TriplaneRepresentation,
    ) -> PointDecodingOutput:
        tangent_u, tangent_v, normals, patch_scales = self._frame_and_scale(coarse_points, coarse_tokens)
        anchor_queries = coarse_tokens + self.anchor_position_projection(
            coarse_points.to(coarse_tokens.dtype)
        )
        anchor_features = chunked_cross_attention(
            anchor_queries,
            representation.detail_tokens,
            self.anchor_detail_blocks,
            self.query_chunk_size,
            self.activation_checkpoint,
        )
        child_uv = self.child_uv.to(device=coarse_points.device, dtype=coarse_points.dtype)
        child_features = (
            self.anchor_feature_projection(anchor_features)[:, :, None]
            + self.point_queries[None, None]
            + self.uv_projection(child_uv)[None, None]
        )
        residual = torch.tanh(self.point_offset_head(child_features).float())
        base = (
            coarse_points[:, :, None]
            + child_uv[None, None, :, :1] * patch_scales[:, :, None, :1] * tangent_u[:, :, None]
            + child_uv[None, None, :, 1:] * patch_scales[:, :, None, 1:] * tangent_v[:, :, None]
        )
        tangent_offset = self.tangent_residual_ratio * (
            residual[..., :1] * patch_scales[:, :, None, :1] * tangent_u[:, :, None]
            + residual[..., 1:2] * patch_scales[:, :, None, 1:] * tangent_v[:, :, None]
        )
        normal_offset = (
            self.normal_residual_ratio
            * residual[..., 2:]
            * patch_scales.mean(dim=-1, keepdim=True)[:, :, None]
            * normals[:, :, None]
        )
        points = (base + tangent_offset + normal_offset).clamp(-1.0, 1.0)
        projected_features = self._project_output_features(child_features)
        return PointDecodingOutput(
            coarse_points=coarse_points,
            points=points.reshape(points.shape[0], -1, 3),
            point_features=projected_features.reshape(
                points.shape[0], -1, projected_features.shape[-1]
            ),
            base_scales=None,
        )

    def _direct_anchor_dense(
        self,
        coarse_points: torch.Tensor,
        representation: TriplaneRepresentation,
    ) -> PointDecodingOutput:
        if representation.pyramid is None:
            raise ValueError("Direct anchor decoding requires a triplane pyramid")
        sampled = TriplaneBranch.sample_planes(
            representation.pyramid.f256,
            coarse_points.to(representation.pyramid.f256.dtype),
        ).reshape(coarse_points.shape[0], self.coarse_count, -1)
        anchor_features = self.direct_anchor_projection(sampled)
        child_features = anchor_features[:, :, None] + self.point_queries[None, None]
        offsets = torch.tanh(self.point_offset_head(child_features).float()) * self.direct_offset_radius
        points = (coarse_points[:, :, None].float() + offsets).clamp(-1.0, 1.0)
        projected_features = self._project_output_features(child_features)
        return PointDecodingOutput(
            coarse_points=coarse_points,
            points=points.to(child_features.dtype).reshape(points.shape[0], -1, 3),
            point_features=projected_features.reshape(
                points.shape[0], -1, projected_features.shape[-1]
            ),
            base_scales=None,
        )

    def _spatial_dense(
        self,
        coarse_points: torch.Tensor,
        coarse_tokens: torch.Tensor,
        representation: TriplaneRepresentation,
    ) -> PointDecodingOutput:
        if representation.pyramid is None:
            raise ValueError("Spatial local decoding requires a triplane pyramid")
        dense_planes = (
            representation.pyramid.f128 if self.dense_plane == "f128" else representation.pyramid.f256
        )
        plane_identity = F.one_hot(
            torch.arange(3, device=coarse_points.device), num_classes=3
        ).to(coarse_points.dtype)
        coarse_features = self.anchor_feature_projection(coarse_tokens)
        child_template = self.point_queries
        point_chunks = []
        feature_chunks = []
        scale_chunks = []
        batch_size = coarse_points.shape[0]

        if self.local_region_type == "patch":
            tangent_u, tangent_v, normals, patch_scales = self._frame_and_scale(coarse_points, coarse_tokens)
            child_uv = self.child_uv.to(device=coarse_points.device, dtype=coarse_points.dtype)
            if self.legacy_uv_projection:
                child_template = child_template + self.uv_projection(child_uv)
            context_uv = self.context_uv.to(device=coarse_points.device, dtype=coarse_points.dtype)
            local_position = torch.cat(
                [
                    context_uv[:, None, :].expand(-1, 3, -1),
                    plane_identity[None].expand(self.children_per_coarse, -1, -1),
                ],
                dim=-1,
            ).reshape(self.children_per_coarse * 3, 5)
            local_position = self.local_position_projection(local_position).to(coarse_features.dtype)
        else:
            spacing = self._coarse_spacing(coarse_points) * self.scale_multiplier
            radius_multiplier = self.scale_min_multiplier + (
                self.scale_max_multiplier - self.scale_min_multiplier
            ) * torch.sigmoid(self.anchor_radius_head(coarse_tokens).squeeze(-1))
            radii = spacing * radius_multiplier
            sphere_offsets = self.sphere_offsets.to(device=coarse_points.device, dtype=coarse_points.dtype)
            local_position = torch.cat(
                [
                    sphere_offsets[:, None, :].expand(-1, 3, -1),
                    plane_identity[None].expand(self.children_per_coarse, -1, -1),
                ],
                dim=-1,
            ).reshape(self.children_per_coarse * 3, 6)
            local_position = self.local_position_projection(local_position).to(coarse_features.dtype)

        for start in range(0, self.coarse_count, self.coarse_chunk_size):
            end = min(start + self.coarse_chunk_size, self.coarse_count)
            count = end - start
            chunk_points = coarse_points[:, start:end]
            if self.local_region_type == "patch":
                chunk_u = tangent_u[:, start:end]
                chunk_v = tangent_v[:, start:end]
                chunk_n = normals[:, start:end]
                chunk_scales = patch_scales[:, start:end]
                context_points = (
                    chunk_points[:, :, None]
                    + context_uv[None, None, :, :1] * chunk_scales[:, :, None, :1] * chunk_u[:, :, None]
                    + context_uv[None, None, :, 1:] * chunk_scales[:, :, None, 1:] * chunk_v[:, :, None]
                ).clamp(-1.0, 1.0)
            else:
                chunk_radii = radii[:, start:end]
                context_points = (
                    chunk_points[:, :, None]
                    + sphere_offsets[None, None] * chunk_radii[:, :, None, None]
                ).clamp(-1.0, 1.0)
            sampled = TriplaneBranch.sample_planes(
                dense_planes,
                context_points.reshape(batch_size, count * self.children_per_coarse, 3).to(dense_planes.dtype),
            ).reshape(batch_size, count, self.children_per_coarse, 3, -1)
            context = self.triplane_feature_projection(sampled).reshape(
                batch_size * count, self.children_per_coarse * 3, self.feature_dim
            )
            context = context + local_position[None]
            child_features = (
                coarse_features[:, start:end, None] + child_template[None, None]
            ).reshape(batch_size * count, self.children_per_coarse, self.feature_dim)
            for block in self.point_attention_blocks:
                if self.activation_checkpoint and torch.is_grad_enabled():
                    child_features = checkpoint(block, child_features, context, use_reentrant=False)
                else:
                    child_features = block(child_features, context)
            child_features = child_features.reshape(
                batch_size, count, self.children_per_coarse, self.feature_dim
            )
            residual = torch.tanh(self.point_offset_head(child_features).float())
            if self.local_region_type == "patch":
                base = (
                    chunk_points[:, :, None]
                    + child_uv[None, None, :, :1] * chunk_scales[:, :, None, :1] * chunk_u[:, :, None]
                    + child_uv[None, None, :, 1:] * chunk_scales[:, :, None, 1:] * chunk_v[:, :, None]
                )
                tangent_offset = self.tangent_residual_ratio * (
                    residual[..., :1] * chunk_scales[:, :, None, :1] * chunk_u[:, :, None]
                    + residual[..., 1:2] * chunk_scales[:, :, None, 1:] * chunk_v[:, :, None]
                )
                normal_offset = (
                    self.normal_residual_ratio
                    * residual[..., 2:]
                    * chunk_scales.mean(dim=-1, keepdim=True)[:, :, None]
                    * chunk_n[:, :, None]
                )
                dense_points = (base + tangent_offset + normal_offset).clamp(-1.0, 1.0)
                if self.use_geometry_base_scale:
                    adjacent_spacing = 2.0 * chunk_scales / max(self.grid_size - 1, 1)
                    base_scales = self.gaussian_spacing_multiplier * adjacent_spacing.mean(dim=-1, keepdim=True)
                    scale_chunks.append(
                        base_scales.expand(-1, -1, 3)[:, :, None].expand(
                            -1, -1, self.children_per_coarse, -1
                        )
                    )
            else:
                dense_points = (
                    context_points.float()
                    + self.sphere_residual_ratio * residual * chunk_radii[:, :, None, None]
                ).clamp(-1.0, 1.0)
                if self.use_geometry_base_scale:
                    base_scale = (
                        self.gaussian_spacing_multiplier
                        * 2.0
                        * chunk_radii[..., None]
                        / max(self.children_per_coarse ** (1.0 / 3.0), 1.0)
                    )
                    scale_chunks.append(
                        base_scale.expand(-1, -1, 3)[:, :, None].expand(
                            -1, -1, self.children_per_coarse, -1
                        )
                    )
            point_chunks.append(dense_points.to(child_features.dtype))
            feature_chunks.append(child_features)

        points = torch.cat(point_chunks, dim=1).reshape(batch_size, -1, 3)
        point_features = torch.cat(feature_chunks, dim=1).reshape(batch_size, -1, self.feature_dim)
        base_scales = None
        if scale_chunks:
            base_scales = torch.cat(scale_chunks, dim=1).reshape(batch_size, -1, 3).clamp_min(1e-5)
        return PointDecodingOutput(
            coarse_points=coarse_points,
            points=points,
            point_features=self._project_output_features(point_features),
            base_scales=base_scales,
        )

    def forward(
        self,
        encoder_latent,
        decoder_blocks,
        depth: int,
        representation: TriplaneRepresentation,
    ) -> PointDecodingOutput:
        if self.hierarchy_type == "direct_dense":
            return self._direct_dense(encoder_latent, decoder_blocks, depth)
        coarse_points, coarse_tokens = self.decode_coarse(
            encoder_latent, decoder_blocks, depth, representation
        )
        if self.detail_representation == "tokens":
            return self._token_detail_dense(coarse_points, coarse_tokens, representation)
        if self.local_region_type == "direct":
            return self._direct_anchor_dense(coarse_points, representation)
        return self._spatial_dense(coarse_points, coarse_tokens, representation)
