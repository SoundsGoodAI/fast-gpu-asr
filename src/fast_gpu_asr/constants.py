#!/usr/bin/env python3
# Copyright SoundsGoodAI 2026 - Daniil Kulko
"""Shared constants for model export and inference."""

import torch

# Model and decoder configuration.
DECODER_TYPES = (
    "transducer_modified_beam_search",
    "transducer_greedy_search",
    "ctc_greedy_search",
)
COHERE_SAMPLE_RATE = 16000
MODEL_TYPE_COHERE = "cohere_asr"
MODEL_TYPE_PARAKEET = "parakeet_asr"
MODEL_TYPE_ZIPFORMER = "zipformer_asr"
PRECISION_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}
TRANSDUCER_DECODER_TYPES = DECODER_TYPES[:2]

# Model bundle artifacts.
COHERE_CROSS_KV_ONNX_FILE = "cross_kv.onnx"
COHERE_CROSS_KV_TENSORRT_FILE = "cross_kv.trt"
COHERE_DECODER_ONNX_FILE = "aed_decoder_{capacity}.onnx"
COHERE_DECODER_TENSORRT_FILE = "aed_decoder_{capacity}.trt"
COHERE_FP8_SCALES_FILE = "fp8_scales.safetensors"
COHERE_FP8_SCALES_FORMAT = "fast-gpu-asr.cohere-fp8-scales.v2"
# v2 adds the ``keep_layers`` metadata: comma-separated linear layers left in the
# model precision, which have no amax. v1 files quantize every linear layer.
COHERE_FP8_SCALES_FORMATS = (
    "fast-gpu-asr.cohere-fp8-scales.v1",
    COHERE_FP8_SCALES_FORMAT,
)
COHERE_ENCODER_ONNX_FILE = "cohere_encoder.onnx"
COHERE_ENCODER_TENSORRT_FILE = "cohere_encoder.trt"
COHERE_TAIL_ENCODER_ONNX_FILE = "cohere_encoder_tail.onnx"
COHERE_TAIL_ENCODER_TENSORRT_FILE = "cohere_encoder_tail.trt"
COHERE_TOKENIZER_FILE = "tokenizer.json"
MODEL_CONFIG_FILE = "model_config.yaml"
PARAKEET_DECODER_ONNX_FILE = "tdt_decoder.onnx"
PARAKEET_DECODER_TENSORRT_FILE = "tdt_decoder.trt"
PARAKEET_ONNX_FILE = "parakeet.onnx"
PARAKEET_TENSORRT_FILE = "parakeet.trt"
TOKENIZER_FILE = "bpe.model"
ZIPFORMER_DECODER_CONTEXTS_FILE = "decoder_contexts.pt"
ZIPFORMER_DECODER_ONNX_FILE = "decoder.onnx"
ZIPFORMER_DECODER_TENSORRT_FILE = "decoder.trt"
ZIPFORMER_ONNX_FILE = "zipformer.onnx"
ZIPFORMER_TENSORRT_FILE = "zipformer.trt"

# ONNX and TensorRT plugin identifiers.
ONNX_OPSET_VERSION = 20
# ONNX Attention (opset 23+) maps to TensorRT IAttention.
COHERE_ONNX_OPSET_VERSION = 24
DECODE_ATTENTION_PLUGIN_NAME = "decode_attention"
DECODE_SELF_ATTENTION_PLUGIN_NAME = "decode_self_attention"
PARAKEET_CONFORMER_CONVOLUTION_PLUGIN_NAME = "parakeet_conformer_convolution"
PARAKEET_FEATURE_PLUGIN_NAME = "parakeet_feature_extractor"
PARAKEET_RELATIVE_ATTENTION_PLUGIN_NAME = "parakeet_relative_attention"
TENSORRT_PLUGIN_NAMESPACE = "fast_gpu_asr"
ZIPFORMER_ATTENTION_VALUE_PLUGIN_NAME = "zipformer_attention_value"
ZIPFORMER_CONVOLUTION_PLUGIN_NAME = "zipformer_convolution"
ZIPFORMER_DOWNSAMPLE_PLUGIN_NAME = "zipformer_downsample"
ZIPFORMER_FEATURE_PLUGIN_NAME = "zipformer_feature_extractor"
ZIPFORMER_OUTPUT_ASSEMBLY_PLUGIN_NAME = "zipformer_output_assembly"
ZIPFORMER_RELATIVE_ATTENTION_PLUGIN_NAME = "zipformer_relative_attention"
ZIPFORMER_UPSAMPLE_BYPASS_PLUGIN_NAME = "zipformer_upsample_bypass"

# Runtime limits and tuning values.
# Amortize thread scheduling over roughly 64 MB of float32 waveform data.
AUDIO_SAMPLES_PER_WORKER = 16_000_000
# CUDA allows 48 KiB per block by default; larger allocations require explicit opt-in.
CUDA_DEFAULT_SHARED_MEMORY_BYTES = 48 * 1024
FLOAT32_MAX = torch.finfo(torch.float32).max
INT32_MAX = (1 << 31) - 1
TDT_BEAM_SEARCH_THREADS = 256
# Keep this even so each graph replay restores canonical ping-pong buffer roles.
TDT_BEAM_SEARCH_CHUNK_STEPS = 8
# Power-of-two entries holding exact, verified node pairs; 2 KiB per utterance.
TDT_HISTORY_CACHE_SIZE = 256
TDT_PREPARE_INPUTS_THREADS = 256
TDT_SELECT_TOKENS_THREADS = 512
ZIPFORMER_BEAM_SEARCH_THREADS = 512
ZERO_LOG = -20.7233
