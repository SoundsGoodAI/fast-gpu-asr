#!/usr/bin/env python3
# Copyright 2026 Cohere
# Based on the Hugging Face Transformers cohere_asr_v2 model; see NOTICE.

"""Cohere ASR Transformer decoder split into cross-attention K/V and a cached step."""

import torch

from ....constants import (
    DECODE_ATTENTION_PLUGIN_NAME,
    DECODE_SELF_ATTENTION_PLUGIN_NAME,
    ONNX_OPSET_VERSION,
    TENSORRT_PLUGIN_NAMESPACE,
)
from .layers import RMSNorm, SwiGLU, apply_rotary, attention, rotary_table


class CrossKeyValues(torch.nn.Module):
    """Project encoder states into every layer's cross-attention keys and values."""

    def __init__(self, dim: int, n_layers: int, n_heads: int, eps: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.kv_proj = torch.nn.ModuleList(
            torch.nn.Linear(dim, 2 * dim, bias=False) for _ in range(n_layers)
        )
        self.k_norm = torch.nn.ModuleList(
            RMSNorm(dim // n_heads, eps) for _ in range(n_layers)
        )

    def forward(self, encoder_output: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return ``keys_0, values_0, keys_1, ...``.

        Each has shape ``(batch, heads, frames, head_dim)``.
        """

        batch, time, _ = encoder_output.shape
        outputs = []
        for kv_proj, k_norm in zip(self.kv_proj, self.k_norm, strict=True):
            k, v = (
                kv_proj(encoder_output).view(batch, time, 2, self.n_heads, -1).unbind(2)
            )
            outputs += [k_norm(k).transpose(1, 2), v.transpose(1, 2)]
        return tuple(outputs)


def update_cache(
    cache: torch.Tensor, update: torch.Tensor, write_indices: torch.Tensor
) -> torch.Tensor:
    """Write ``update`` into ``cache`` along time at each row's ``write_indices``."""

    for row, start in enumerate(write_indices.tolist()):
        cache[row, :, start : start + update.shape[2]] = update[row]
    return cache


def decode_attention(
    query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, lengths: torch.Tensor
) -> torch.Tensor:
    """Attend ``(batch, heads, 1, head_dim)`` queries to each row's first
    ``lengths`` positions of ``(batch, kv_heads, positions, head_dim)`` keys and
    values (grouped-query attention when ``kv_heads < heads``).

    ONNX export emits the ``decode_attention`` TensorRT plugin, which reads only
    the valid positions; ``lengths`` is int32.
    """

    if torch.onnx.is_in_onnx_export():
        return torch.onnx.ops.symbolic(
            DECODE_ATTENTION_PLUGIN_NAME,
            (query, keys, values, lengths),
            {"plugin_namespace": TENSORRT_PLUGIN_NAMESPACE},
            dtype=query.dtype,
            shape=query.shape,
            version=ONNX_OPSET_VERSION,
        )
    positions = torch.arange(keys.shape[2], dtype=lengths.dtype, device=keys.device)
    mask = (positions[None, :] < lengths[:, None])[:, None, None, :]
    return attention(query, keys, values, mask)


def decode_self_attention(
    query: torch.Tensor,
    new_keys: torch.Tensor,
    new_values: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    write_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write one key/value step per row at ``write_indices`` into the caches and
    attend to positions ``0..write_indices``. Return the attention output and the
    updated caches.

    ONNX export emits the ``decode_self_attention`` TensorRT plugin, which updates
    the caches in place (its cache outputs alias the inputs) and reads only the
    valid positions.
    """

    if torch.onnx.is_in_onnx_export():
        return torch.onnx.ops.symbolic_multi_out(
            DECODE_SELF_ATTENTION_PLUGIN_NAME,
            (query, new_keys, new_values, keys, values, write_indices),
            {"plugin_namespace": TENSORRT_PLUGIN_NAMESPACE},
            dtypes=(query.dtype, keys.dtype, values.dtype),
            shapes=(query.shape, keys.shape, values.shape),
            version=ONNX_OPSET_VERSION,
        )
    keys = update_cache(keys, new_keys, write_indices)
    values = update_cache(values, new_values, write_indices)
    return decode_attention(query, keys, values, write_indices + 1), keys, values


class DecoderLayer(torch.nn.Module):
    """Pre-RMSNorm layer: cached causal GQA self-attention, cross-attention, SwiGLU."""

    def __init__(
        self,
        dim: int,
        ff_dim: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        eps: float,
    ) -> None:
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = n_heads, n_kv_heads, head_dim
        self.input_layernorm = RMSNorm(dim, eps)
        self.qkv_proj = torch.nn.Linear(
            dim, (n_heads + 2 * n_kv_heads) * head_dim, bias=False
        )
        self.q_norm = RMSNorm(head_dim, eps)
        self.k_norm = RMSNorm(head_dim, eps)
        self.o_proj = torch.nn.Linear(n_heads * head_dim, dim, bias=False)
        self.post_attention_layernorm = RMSNorm(dim, eps)
        self.cross_q_proj = torch.nn.Linear(dim, n_heads * head_dim, bias=False)
        self.cross_q_norm = RMSNorm(head_dim, eps)
        self.cross_o_proj = torch.nn.Linear(n_heads * head_dim, dim, bias=False)
        self.final_layernorm = RMSNorm(dim, eps)
        self.mlp = SwiGLU(dim, ff_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        write_indices: torch.Tensor,
        self_keys: torch.Tensor,
        self_values: torch.Tensor,
        cross_keys: torch.Tensor,
        cross_values: torch.Tensor,
        cross_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, steps, dim = x.shape
        q, k, v = (
            self.qkv_proj(self.input_layernorm(x))
            .view(batch, steps, -1, self.head_dim)
            .split((self.n_heads, self.n_kv_heads, self.n_kv_heads), dim=2)
        )
        q = apply_rotary(self.q_norm(q).transpose(1, 2), cos, sin)
        k = apply_rotary(self.k_norm(k).transpose(1, 2), cos, sin)
        y, self_keys, self_values = decode_self_attention(
            q, k, v.transpose(1, 2), self_keys, self_values, write_indices
        )
        x = x + self.o_proj(y.transpose(1, 2).reshape(batch, steps, dim))

        q = self.cross_q_proj(self.post_attention_layernorm(x)).view(
            batch, steps, self.n_heads, self.head_dim
        )
        y = decode_attention(
            self.cross_q_norm(q).transpose(1, 2),
            cross_keys,
            cross_values,
            cross_lengths,
        )
        x = x + self.cross_o_proj(y.transpose(1, 2).reshape(batch, steps, dim))
        return x + self.mlp(self.final_layernorm(x)), self_keys, self_values


class DecoderStep(torch.nn.Module):
    """Decode one token per row and return greedy next tokens.

    Each row has its own position (``write_indices``), so prompts are fed one
    token per step and rows may be at different positions; the decode attention
    plugins take a single query position, hence no multi-token prefill.
    ``input_ids`` is ``(1, batch)`` so the runtime can feed rows of a time-major
    token history buffer. Self-attention caches have shape
    ``(batch, kv_heads, capacity, head_dim)`` and are updated in place.
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        ff_dim: int,
        n_layers: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        eps: float,
        rope_theta: float,
        max_positions: int,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab_size, dim)
        self.layers = torch.nn.ModuleList(
            DecoderLayer(dim, ff_dim, n_heads, n_kv_heads, head_dim, eps)
            for _ in range(n_layers)
        )
        self.norm = RMSNorm(dim, eps)
        self.register_buffer(
            "rotary",
            rotary_table(head_dim, max_positions, rope_theta),
            persistent=False,
        )
        self.to(dtype=dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        write_indices: torch.Tensor,
        encoder_lengths: torch.Tensor,
        self_cache: tuple[torch.Tensor, ...],
        cross_cache: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        """Return ``(batch, vocab)`` next-token logits and the updated caches.

        Greedy selection happens outside the engine: a fused CUDA argmax is
        faster than TensorRT's top-k for this vocabulary. Logits keep the model
        dtype, as in Transformers, which also keeps the output GEMM fast.

        ``write_indices`` holds the int64 position of ``input_ids`` for every row,
        ``self_cache`` and ``cross_cache`` alternate keys and values per layer.
        TensorRT requires the updated caches as outputs; bind them to the input
        cache memory, which is updated in place.
        """

        x = self.embed_tokens(input_ids).transpose(0, 1)
        rotary = self.rotary[write_indices].to(x.dtype)
        cos, sin = rotary[:, None, None, 0], rotary[:, None, None, 1]
        updated = []
        for index, layer in enumerate(self.layers):
            x, keys, values = layer(
                x,
                cos,
                sin,
                write_indices,
                *self_cache[2 * index : 2 * index + 2],
                *cross_cache[2 * index : 2 * index + 2],
                encoder_lengths,
            )
            updated += [keys, values]
        logits = torch.nn.functional.linear(
            self.norm(x[:, -1]), self.embed_tokens.weight
        )
        return logits, *updated
