#!/usr/bin/env python3
# Copyright 2026 Cohere
# Based on the Hugging Face Transformers cohere_asr_v2 model; see NOTICE.

"""Cohere ASR waveform encoder: log-mel frontend, subsampling and Conformer layers."""

import torch

from ....constants import COHERE_SAMPLE_RATE
from ..parakeet.features import FeatureExtractor
from ..parakeet.parakeet import ConformerConvolution, ConvSubsampling
from .layers import RMSNorm, SwiGLU, apply_rotary, attention, rotary_table


class RotarySelfAttention(torch.nn.Module):
    """Bidirectional multi-head self-attention with per-head QK RMSNorm and RoPE."""

    def __init__(self, dim: int, n_heads: int, eps: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv_proj = torch.nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = torch.nn.Linear(dim, dim, bias=True)
        self.q_norm = RMSNorm(self.head_dim, eps)
        self.k_norm = RMSNorm(self.head_dim, eps)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        batch, time, dim = x.shape
        q, k, v = self.qkv_proj(x).view(batch, time, 3, self.n_heads, -1).unbind(2)
        q = apply_rotary(self.q_norm(q).transpose(1, 2), cos, sin)
        k = apply_rotary(self.k_norm(k).transpose(1, 2), cos, sin)
        y = attention(q, k, v.transpose(1, 2), mask)
        return self.o_proj(y.transpose(1, 2).reshape(batch, time, dim))


class ConformerLayer(torch.nn.Module):
    """Macaron Conformer block with pre-RMSNorm and no output norm.

    Checkpoint loading folds the 0.5 feed-forward residual scale into both
    feed-forward output projections.
    """

    def __init__(
        self, dim: int, ff_dim: int, n_heads: int, kernel_size: int, eps: float
    ) -> None:
        super().__init__()
        self.norm_feed_forward1 = RMSNorm(dim, eps)
        self.feed_forward1 = SwiGLU(dim, ff_dim, bias=True)
        self.norm_self_att = RMSNorm(dim, eps)
        self.self_attn = RotarySelfAttention(dim, n_heads, eps)
        self.norm_conv = RMSNorm(dim, eps)
        self.conv = ConformerConvolution(dim, kernel_size, use_bias=True)
        self.norm_feed_forward2 = RMSNorm(dim, eps)
        self.feed_forward2 = SwiGLU(dim, ff_dim, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), cos, sin, mask)
        x = x + self.conv(self.norm_conv(x), lengths)
        return x + self.feed_forward2(self.norm_feed_forward2(x))


class CohereEncoder(torch.nn.Module):
    """Padded waveforms to decoder-width encoder states.

    The output is the final-normalized Conformer output after the decoder's
    encoder bridge projection, i.e. the ``key_value_states`` of every
    cross-attention layer.
    """

    def __init__(
        self,
        n_mels: int,
        n_layers: int,
        dim: int,
        ff_dim: int,
        n_heads: int,
        kernel_size: int,
        subsampling_channels: int,
        decoder_dim: int,
        eps: float,
        rope_theta: float,
        max_frames: int,
        subsampling_batch_partitions: int,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.feature_extractor = FeatureExtractor(
            samp_freq=COHERE_SAMPLE_RATE,
            frame_shift_ms=10,
            frame_length_ms=25,
            n_mels=n_mels,
            preemph=0.97,
            low_freq=0,
            high_freq=COHERE_SAMPLE_RATE // 2,
        )
        self.subsampling = ConvSubsampling(
            n_mels, dim, subsampling_channels, subsampling_batch_partitions
        )
        # Cohere ASR uses SiLU; every activation follows a masked convolution and
        # SiLU(0) = 0.
        self.subsampling.relu = torch.nn.SiLU()
        self.layers = torch.nn.ModuleList(
            ConformerLayer(dim, ff_dim, n_heads, kernel_size, eps)
            for _ in range(n_layers)
        )
        self.final_norm = RMSNorm(dim, eps)
        self.bridge = torch.nn.Linear(dim, decoder_dim, bias=False)
        self.register_buffer(
            "rotary",
            rotary_table(dim // n_heads, max_frames, rope_theta),
            persistent=False,
        )
        for module in (self.subsampling, self.layers, self.final_norm, self.bridge):
            module.to(dtype=dtype)

    def forward(
        self, audio: torch.Tensor, audio_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``(batch, samples)`` FP32 audio with int64 valid lengths.

        Returns ``(batch, frames, decoder_dim)`` states and int32 frame counts.
        """

        features, feature_lengths = self.feature_extractor(audio, audio_lengths)
        x, lengths = self.subsampling(
            features.to(self.bridge.weight.dtype), feature_lengths
        )
        rotary = self.rotary[: x.shape[1]].to(x.dtype)
        cos, sin = rotary[None, None, :, 0], rotary[None, None, :, 1]
        mask = (
            torch.arange(x.shape[1], dtype=lengths.dtype, device=x.device)[None, :]
            < lengths[:, None]
        )[:, None, None, :]
        for layer in self.layers:
            x = layer(x, cos, sin, mask, lengths)
        return self.bridge(self.final_norm(x)), lengths
