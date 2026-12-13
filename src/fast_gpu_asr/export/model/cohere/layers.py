#!/usr/bin/env python3
# Copyright 2026 Cohere
# Based on the Hugging Face Transformers cohere_asr_v2 model; see NOTICE.

"""Shared Cohere ASR layers: RMSNorm, rotary embeddings, SwiGLU and attention."""

import torch


class RMSNorm(torch.nn.Module):
    """Root-mean-square normalization computed in FP32."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(x.dtype)


class SwiGLU(torch.nn.Module):
    """SiLU-gated feed-forward block."""

    def __init__(self, dim: int, hidden_dim: int, bias: bool) -> None:
        super().__init__()
        self.gate_proj = torch.nn.Linear(dim, hidden_dim, bias=bias)
        self.up_proj = torch.nn.Linear(dim, hidden_dim, bias=bias)
        self.down_proj = torch.nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
        )


def rotary_table(head_dim: int, max_positions: int, theta: float) -> torch.Tensor:
    """Return the FP32 ``(max_positions, 2, head_dim)`` default RoPE cos/sin table."""

    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    freqs = torch.arange(max_positions, dtype=torch.float32)[:, None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return torch.stack((emb.cos(), emb.sin()), dim=1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``(batch, heads, time, head_dim)`` by half-split RoPE."""

    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Scaled dot-product attention with a boolean keep-mask.

    Inputs are ``(batch, heads, time, head_dim)``; key and value may have fewer
    heads (grouped-query attention). ONNX export emits opset-23 ``Attention``,
    which TensorRT lowers to its fused ``IAttention`` layer.
    """

    if torch.onnx.is_in_onnx_export():
        return torch.onnx.ops.attention(query, key, value, attn_mask=mask)[0]
    return torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=mask,
        enable_gqa=query.shape[1] != key.shape[1],
    )
