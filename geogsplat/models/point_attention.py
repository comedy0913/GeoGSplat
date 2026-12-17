from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class PointCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        query_dim: int,
        context_dim: int,
        heads: int,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(query_dim)
        self.context_norm = nn.LayerNorm(context_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=query_dim,
            num_heads=heads,
            dropout=0.0,
            batch_first=True,
            kdim=context_dim,
            vdim=context_dim,
        )
        self.ffn_norm = nn.LayerNorm(query_dim)
        self.ffn = nn.Sequential(
            nn.Linear(query_dim, query_dim * int(mlp_ratio)),
            nn.GELU(),
            nn.Linear(query_dim * int(mlp_ratio), query_dim),
        )

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        normalized_context = self.context_norm(context)
        attended, _ = self.attention(
            self.query_norm(queries),
            normalized_context,
            normalized_context,
            need_weights=False,
        )
        queries = queries + attended
        return queries + self.ffn(self.ffn_norm(queries))


def chunked_cross_attention(
    queries: torch.Tensor,
    context: torch.Tensor,
    blocks: nn.ModuleList,
    chunk_size: int,
    activation_checkpoint: bool = False,
) -> torch.Tensor:
    chunk_size = max(int(chunk_size), 1)
    for block in blocks:
        chunks = []
        for start in range(0, queries.shape[1], chunk_size):
            query_chunk = queries[:, start:start + chunk_size]
            if activation_checkpoint and torch.is_grad_enabled():
                chunks.append(
                    checkpoint(block, query_chunk, context, use_reentrant=False)
                )
            else:
                chunks.append(block(query_chunk, context))
        queries = torch.cat(chunks, dim=1)
    return queries
