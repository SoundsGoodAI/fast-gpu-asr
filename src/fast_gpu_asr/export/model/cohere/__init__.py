#!/usr/bin/env python3
# Copyright 2026 Cohere

"""Export-oriented PyTorch components for Cohere ASR (``cohere_asr_v2``).

The modules follow the Hugging Face Transformers ``cohere_asr_v2`` implementation:
a Conformer encoder with rotary self-attention and SwiGLU feed-forward blocks, and an
attention encoder-decoder (AED) Transformer decoder. They reuse the Parakeet waveform
frontend, convolutional subsampling and convolution plugin. Encoder attention lowers to
TensorRT IAttention through ONNX ``Attention``; decoder attention and KV-cache updates
use the ``decode_attention`` and ``decode_self_attention`` plugins.
"""
