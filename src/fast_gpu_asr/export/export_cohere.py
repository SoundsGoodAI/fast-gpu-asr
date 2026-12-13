#!/usr/bin/env python3
# Copyright 2026 Cohere

"""Export a Cohere ASR (``cohere_asr_v2``) Transformers model directory to TensorRT.

The bundle holds three engines: the waveform encoder (fixed batch, dynamic
duration), the cross-attention K/V projection and the cached decoder step (both
dynamic in batch so the runtime can compact finished rows), plus the tokenizer and
``model_config.yaml`` with the decoder prompt vocabulary.
"""

import argparse
import json
import logging
import math
import shutil
from pathlib import Path

import torch
from cupy.cuda import Device
from huggingface_hub import HfApi, snapshot_download
from omegaconf import DictConfig, OmegaConf
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

from ..constants import (
    COHERE_CROSS_KV_ONNX_FILE,
    COHERE_CROSS_KV_TENSORRT_FILE,
    COHERE_DECODER_ONNX_FILE,
    COHERE_DECODER_TENSORRT_FILE,
    COHERE_ENCODER_ONNX_FILE,
    COHERE_ENCODER_TENSORRT_FILE,
    COHERE_FP8_SCALES_FILE,
    COHERE_FP8_SCALES_FORMATS,
    COHERE_SAMPLE_RATE,
    COHERE_TAIL_ENCODER_ONNX_FILE,
    COHERE_TAIL_ENCODER_TENSORRT_FILE,
    COHERE_TOKENIZER_FILE,
    MODEL_CONFIG_FILE,
    MODEL_TYPE_COHERE,
    ONNX_OPSET_VERSION,
    PRECISION_DTYPES,
)
from .export_parakeet import get_subsampling_batch_partitions
from .export_utils import (
    build_tensorrt_engine,
    onnx_export_logging,
    remove_onnx_artifacts,
)
from .model.cohere.decoder import CrossKeyValues, DecoderStep
from .model.cohere.encoder import CohereEncoder
from .model.cohere.fp8 import quantize_linears_fp8

logger = logging.getLogger(__name__)

# The frontend reuses the Parakeet feature plugin, which implements exactly this
# extractor.
EXPECTED_FEATURE_EXTRACTOR = {
    "feature_extractor_type": "CohereAsrFeatureExtractor",
    "feature_size": 128,
    "sampling_rate": COHERE_SAMPLE_RATE,
    "n_fft": 512,
    "win_length": 400,
    "hop_length": 160,
    "preemphasis": 0.97,
}
# Applied by the Transformers processor when prompt slots are absent (older exports).
DEFAULT_PROMPT_TEMPLATE = [
    "▁",
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|pnc|>",
    "<|{transcript_mode}|>",
    "<|{language}|>",
]
DEFAULT_LANGUAGES = [
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
]
DEFAULT_PROMPT_SLOTS = {
    "language": {
        "values": DEFAULT_LANGUAGES,
        "default": None,
        "auto": "unklang",
    },
    "transcript_mode": {"values": ["verbatim", "clean"], "default": "verbatim"},
}


def parse_args() -> argparse.Namespace:
    """Parse Cohere ASR TensorRT export arguments.

    Returns
    -------
    argparse.Namespace
        Command-line values consumed by :func:`export_cohere`.
    """

    parser = argparse.ArgumentParser(
        description="Export a Cohere ASR Transformers model directory to TensorRT.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--model-dir", type=Path, help="Local Transformers model directory."
    )
    source.add_argument("--model-id", help="Hugging Face Hub model repository ID.")
    parser.add_argument(
        "--revision",
        help="Hugging Face revision (branch, tag or commit); resolved to a commit.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--batch-size", type=int, required=True, help="Fixed encoder batch capacity."
    )
    parser.add_argument(
        "--tail-batch-size",
        type=int,
        default=None,
        help="Also build an encoder engine with this batch size, used for the last "
        "partial batch of a call when that pads fewer rows.",
    )
    parser.add_argument(
        "--decoder-batch-size",
        type=int,
        default=None,
        help="Maximum rows of the decoder step engine; defaults to --batch-size. "
        "Decoding is continuous across encoder batches, so it may be larger.",
    )
    parser.add_argument("--precision", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument(
        "--fp8",
        action="store_true",
        help="Run the Conformer linear layers in FP8 (SM89 or newer) using "
        f"the activation scales in {COHERE_FP8_SCALES_FILE}.",
    )
    parser.add_argument("--min-audio-seconds", type=float, default=0.1)
    parser.add_argument("--opt-audio-seconds", type=float, default=10.0)
    parser.add_argument("--optimization-level", type=int, default=5)
    parser.add_argument("--debug", action="store_true", help="Keep ONNX intermediates.")
    return parser.parse_args()


def read_json(path: Path) -> dict:
    """Read a JSON object."""

    return json.loads(path.read_text())


def resolve_model_source(args: argparse.Namespace) -> dict | None:
    """Resolve a Hub model to an immutable snapshot before loading any files."""
    if args.model_id is None:
        if args.revision is not None:
            raise ValueError("--revision requires --model-id")
        return None
    revision = HfApi().model_info(args.model_id, revision=args.revision).sha
    if not revision:
        raise ValueError(f"No resolved commit for {args.model_id}")
    args.model_dir = Path(snapshot_download(repo_id=args.model_id, revision=revision))
    return {"repo_id": args.model_id, "revision": revision, "source": "huggingface_hub"}


def load_cohere_config(model_dir: Path) -> dict:
    """Normalize HF nested and historical flat configs for the single exporter path."""
    config = read_json(model_dir / "config.json")
    decoder = config.get("decoder_config")
    if decoder is None:
        return config
    if not isinstance(decoder, dict):
        raise ValueError("decoder_config must be a mapping")
    for key in ("vocab_size", "pad_token_id", "bos_token_id", "eos_token_id"):
        if key in config and key in decoder and config[key] != decoder[key]:
            raise ValueError(f"Conflicting top-level and decoder {key}")
    encoder_dim = decoder.get("encoder_hidden_size")
    if (
        encoder_dim is not None
        and encoder_dim != config["encoder_config"]["hidden_size"]
    ):
        raise ValueError("decoder encoder_hidden_size does not match the encoder")
    # Preserve top-level model_type and extra word_timestamp/word_boundary fields.
    return {**{k: v for k, v in decoder.items() if k != "model_type"}, **config}


def encoder_frames(samples: int) -> int:
    """Encoder frames for padded audio.

    STFT frames are halved by three stride-2 convolutions.
    """

    frames = samples // 160 + 1
    for _ in range(3):
        frames = (frames + 1) // 2
    return frames


def state_dict_for_export(
    weights: dict[str, torch.Tensor], n_encoder_layers: int, n_decoder_layers: int
) -> tuple[dict, dict, dict]:
    """Map checkpoint tensors onto the encoder, cross-K/V and decoder-step modules.

    Fuses the QKV, encoder K/V and decoder QKV projections and folds the 0.5
    Macaron feed-forward scale into the output projections.
    """

    def take(name: str) -> torch.Tensor:
        return weights.pop(name)

    encoder = {}
    for target, source in (
        ("conv1", "conv.0"),
        ("conv2", "conv.2"),
        ("pointwise_conv1", "conv.3"),
        ("conv3", "conv.5"),
        ("pointwise_conv2", "conv.6"),
        ("out", "out"),
    ):
        for kind in ("weight", "bias"):
            encoder[f"subsampling.{target}.{kind}"] = take(
                f"encoder.pre_encode.{source}.{kind}"
            )
    for i in range(n_encoder_layers):
        src, dst = f"encoder.layers.{i}.", f"layers.{i}."
        for norm in (
            "norm_feed_forward1",
            "norm_self_att",
            "norm_conv",
            "norm_feed_forward2",
        ):
            encoder[f"{dst}{norm}.weight"] = take(f"{src}{norm}.weight")
        for ff in ("feed_forward1", "feed_forward2"):
            for proj in ("gate_proj", "up_proj"):
                for kind in ("weight", "bias"):
                    encoder[f"{dst}{ff}.{proj}.{kind}"] = take(
                        f"{src}{ff}.{proj}.{kind}"
                    )
            for kind in ("weight", "bias"):
                encoder[f"{dst}{ff}.down_proj.{kind}"] = 0.5 * take(
                    f"{src}{ff}.down_proj.{kind}"
                )
        attn = f"{src}self_attn."
        encoder[f"{dst}self_attn.qkv_proj.weight"] = torch.cat(
            [take(f"{attn}linear_{x}.weight") for x in "qkv"]
        )
        encoder[f"{dst}self_attn.o_proj.weight"] = take(f"{attn}linear_out.weight")
        encoder[f"{dst}self_attn.o_proj.bias"] = take(f"{attn}linear_out.bias")
        for norm in ("q_norm", "k_norm"):
            encoder[f"{dst}self_attn.{norm}.weight"] = take(f"{attn}{norm}.weight")
        conv = f"{src}conv."
        for proj in ("pointwise_conv1", "pointwise_conv2"):
            encoder[f"{dst}conv.{proj}.weight"] = take(f"{conv}{proj}.weight").squeeze(
                -1
            )
            encoder[f"{dst}conv.{proj}.bias"] = take(f"{conv}{proj}.bias")
        for kind in ("weight", "bias"):
            encoder[f"{dst}conv.depthwise_conv.{kind}"] = take(
                f"{conv}depthwise_conv.{kind}"
            )
        for kind in (
            "weight",
            "bias",
            "running_mean",
            "running_var",
            "num_batches_tracked",
        ):
            encoder[f"{dst}conv.batch_norm.{kind}"] = take(f"{conv}batch_norm.{kind}")
    encoder["final_norm.weight"] = take("encoder.final_norm.weight")
    decoder = "transf_decoder._decoder."
    encoder["bridge.weight"] = take(f"{decoder}encoder_bridge.weight")

    cross_kv, step = {}, {}
    step["embed_tokens.weight"] = take(f"{decoder}embedding.token_embedding.weight")
    step["norm.weight"] = take(f"{decoder}final_norm.weight")
    for i in range(n_decoder_layers):
        src, dst = f"{decoder}layers.{i}.", f"layers.{i}."
        cross = f"{src}cross_attention."
        cross_kv[f"kv_proj.{i}.weight"] = torch.cat(
            [take(f"{cross}k_proj.weight"), take(f"{cross}v_proj.weight")]
        )
        cross_kv[f"k_norm.{i}.weight"] = take(f"{cross}k_norm.weight")
        step[f"{dst}cross_q_proj.weight"] = take(f"{cross}q_proj.weight")
        step[f"{dst}cross_q_norm.weight"] = take(f"{cross}q_norm.weight")
        step[f"{dst}cross_o_proj.weight"] = take(f"{cross}o_proj.weight")
        attn = f"{src}self_attention."
        step[f"{dst}qkv_proj.weight"] = torch.cat(
            [take(f"{attn}{x}_proj.weight") for x in "qkv"]
        )
        step[f"{dst}o_proj.weight"] = take(f"{attn}o_proj.weight")
        for norm in ("q_norm", "k_norm"):
            step[f"{dst}{norm}.weight"] = take(f"{attn}{norm}.weight")
        for dst_norm, src_norm in (
            ("input_layernorm", "self_norm"),
            ("post_attention_layernorm", "cross_norm"),
            ("final_layernorm", "ffn_norm"),
        ):
            step[f"{dst}{dst_norm}.weight"] = take(f"{src}{src_norm}.weight")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            step[f"{dst}mlp.{proj}.weight"] = take(f"{src}ffn.{proj}.weight")

    # Timestamp heads and the training-time featurizer are not used for ASR.
    unused = [k for k in weights if not k.startswith(("aux_ctc.", "preprocessor."))]
    if unused:
        raise ValueError(f"Unexpected checkpoint tensors: {sorted(unused)[:8]}")
    return encoder, cross_kv, step


def make_models(
    args: argparse.Namespace, config: dict, max_frames: int
) -> tuple[CohereEncoder, CrossKeyValues, DecoderStep]:
    """Build the encoder, cross-K/V and decoder step modules with checkpoint weights."""

    enc_cfg = config["encoder_config"]
    if config["model_type"] != "cohere_asr_v2" or enc_cfg["subsampling_factor"] != 8:
        raise ValueError(f"Unsupported model {config['model_type']} / {enc_cfg}.")
    dtype = PRECISION_DTYPES[args.precision]
    partitions = get_subsampling_batch_partitions(
        OmegaConf.create(
            {
                "preprocessor": {
                    "sample_rate": COHERE_SAMPLE_RATE,
                    "window_stride": 0.01,
                    "features": 128,
                },
                "encoder": {
                    "subsampling_conv_channels": enc_cfg["subsampling_conv_channels"]
                },
            }
        ),
        args,
    )
    encoder = CohereEncoder(
        n_mels=enc_cfg["num_mel_bins"],
        n_layers=enc_cfg["num_hidden_layers"],
        dim=enc_cfg["hidden_size"],
        ff_dim=enc_cfg["intermediate_size"],
        n_heads=enc_cfg["num_attention_heads"],
        kernel_size=enc_cfg["conv_kernel_size"],
        subsampling_channels=enc_cfg["subsampling_conv_channels"],
        decoder_dim=config["hidden_size"],
        eps=enc_cfg["rms_norm_eps"],
        rope_theta=enc_cfg["rope_parameters"]["rope_theta"],
        max_frames=max_frames,
        subsampling_batch_partitions=partitions,
        dtype=dtype,
    )
    cross_kv = CrossKeyValues(
        config["hidden_size"],
        config["num_hidden_layers"],
        config["num_attention_heads"],
        config["rms_norm_eps"],
    ).to(dtype)
    step = DecoderStep(
        vocab_size=config["vocab_size"],
        dim=config["hidden_size"],
        ff_dim=config["intermediate_size"],
        n_layers=config["num_hidden_layers"],
        n_heads=config["num_attention_heads"],
        n_kv_heads=config["num_key_value_heads"],
        head_dim=config["head_dim"],
        eps=config["rms_norm_eps"],
        rope_theta=config["rope_parameters"]["rope_theta"],
        max_positions=args.max_positions,
        dtype=dtype,
    )
    weights = load_file(args.model_dir / "model.safetensors")
    encoder_sd, cross_sd, step_sd = state_dict_for_export(
        weights, enc_cfg["num_hidden_layers"], config["num_hidden_layers"]
    )
    # BatchNorm statistics and the frontend stay FP32 like the Parakeet export.
    encoder.load_state_dict(
        {k: v.to(encoder.state_dict()[k].dtype) for k, v in encoder_sd.items()}
    )
    cross_kv.load_state_dict(cross_sd)
    step.load_state_dict(step_sd)
    return encoder.eval(), cross_kv.eval(), step.eval()


def quantize_encoder_fp8(encoder: CohereEncoder, model_dir: Path) -> None:
    """Quantize the Conformer linear layers to FP8 with the checkpoint's scales."""

    path = model_dir / COHERE_FP8_SCALES_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found; --fp8 needs a checkpoint that ships FP8 "
            "activation scales."
        )
    with safe_open(path, framework="pt") as file:
        metadata = file.metadata() or {}
    if metadata.get("format") not in COHERE_FP8_SCALES_FORMATS:
        raise ValueError(f"{path} is not in a {COHERE_FP8_SCALES_FORMATS} format.")
    amax = {name: value.item() for name, value in load_file(path).items()}
    keep = [name for name in metadata.get("keep_layers", "").split(",") if name]
    count = quantize_linears_fp8(encoder.layers, amax, keep)
    logger.info(
        "FP8 encoder: %d linear layers (%d kept unquantized) from %s.",
        count,
        len(keep),
        path,
    )


def prompt_config(processor: dict, tokenizer: Tokenizer) -> dict:
    """Resolve the prompt template and slot values into token ids."""

    def token_id(token: str) -> int:
        index = tokenizer.token_to_id(token)
        if index is None:
            raise ValueError(f"Prompt token {token} is not in the tokenizer.")
        return index

    template = processor.get("prompt_template", DEFAULT_PROMPT_TEMPLATE)
    slots = processor.get("prompt_slots", DEFAULT_PROMPT_SLOTS)
    if [t for t in template if "{" in t] != ["<|{transcript_mode}|>", "<|{language}|>"]:
        raise ValueError(f"Unsupported prompt template {template}.")
    languages = {lang: token_id(f"<|{lang}|>") for lang in slots["language"]["values"]}
    languages["auto"] = token_id(f"<|{slots['language']['auto']}|>")
    return {
        "prefix_ids": [token_id(t) for t in template[:4]],
        "transcript_mode_ids": {
            m: token_id(f"<|{m}|>") for m in slots["transcript_mode"]["values"]
        },
        "default_transcript_mode": slots["transcript_mode"]["default"],
        "language_ids": languages,
    }


def kv_names(prefix: str, n_layers: int) -> list[str]:
    """Tensor names ``{prefix}_keys_0, {prefix}_values_0, {prefix}_keys_1, ...``."""

    return [
        f"{prefix}_{kind}_{i}" for i in range(n_layers) for kind in ("keys", "values")
    ]


def audio_shape(seconds: float) -> tuple[int, int]:
    """Samples and encoder frames of ``seconds`` of audio."""

    samples = round(seconds * COHERE_SAMPLE_RATE)
    return samples, encoder_frames(samples)


def make_runtime_config(
    args: argparse.Namespace,
    config: dict,
    generation: dict,
    features: dict,
    prompt: dict,
    source: dict | None,
) -> DictConfig:
    """Build the ``model_config.yaml`` content of the bundle."""

    runtime_config = OmegaConf.create(
        {
            "model_type": MODEL_TYPE_COHERE,
            "decoder_type": "aed_greedy_search",
            "model_samplerate": COHERE_SAMPLE_RATE,
            "vocab_size": config["vocab_size"],
            "eos_id": generation["eos_token_id"],
            "prompt": prompt,
            "audio_encoder_params": {
                "frame_shift_ms": 10,
                "subsampling_factor": 8,
                "min_audio_seconds": args.min_audio_seconds,
                "opt_audio_seconds": args.opt_audio_seconds,
                "max_audio_seconds": args.max_audio_seconds,
                "precision": args.precision,
                "fp8_linear_layers": args.fp8,
            },
            "decoder_params": {
                "n_layers": config["num_hidden_layers"],
                "n_heads": config["num_attention_heads"],
                "n_kv_heads": config["num_key_value_heads"],
                "head_dim": config["head_dim"],
                "max_positions": args.max_positions,
                "cache_capacities": args.cache_capacities,
            },
            "long_audio": {
                "max_audio_clip_s": features["max_audio_clip_s"],
                "overlap_chunk_second": features["overlap_chunk_second"],
                "min_energy_window_samples": features.get(
                    "min_energy_window_samples", 1600
                ),
            },
        }
    )
    if source is not None:
        runtime_config["model_source"] = source
    return runtime_config


def encoder_batch_sizes(args: argparse.Namespace) -> dict[str, int]:
    """Batch size of the encoder engine and, if requested, of the tail encoder."""

    sizes = {"encoder": args.batch_size}
    if args.tail_batch_size:
        sizes["tail_encoder"] = args.tail_batch_size
    return sizes


def onnx_paths(args: argparse.Namespace) -> dict[str, Path]:
    """ONNX files of the encoders and the cross-K/V projection."""

    files = {
        "encoder": COHERE_ENCODER_ONNX_FILE,
        "cross_kv": COHERE_CROSS_KV_ONNX_FILE,
        "tail_encoder": COHERE_TAIL_ENCODER_ONNX_FILE,
    }
    sizes = encoder_batch_sizes(args)
    return {
        name: args.output_dir / file
        for name, file in files.items()
        if name in sizes or name == "cross_kv"
    }


def decoder_onnx_paths(args: argparse.Namespace) -> dict[int, Path]:
    """ONNX file of the decoder step engine of every cache capacity."""

    return {
        capacity: args.output_dir / COHERE_DECODER_ONNX_FILE.format(capacity=capacity)
        for capacity in args.cache_capacities
    }


def export_models_to_onnx(
    args: argparse.Namespace,
    config: dict,
    encoder: CohereEncoder,
    cross_kv: CrossKeyValues,
    step: DecoderStep,
) -> None:
    """Export the encoders, the cross-K/V projection and the decoder steps."""

    batch = args.batch_size
    opt_samples, opt_frames = audio_shape(args.opt_audio_seconds)
    dim, heads = config["hidden_size"], config["num_attention_heads"]
    kv_heads, head_dim = config["num_key_value_heads"], config["head_dim"]
    n_layers = config["num_hidden_layers"]
    dtype = PRECISION_DTYPES[args.precision]
    dyn = torch.export.Dim.DYNAMIC
    paths = onnx_paths(args)
    decoder_paths = decoder_onnx_paths(args)
    self_names = kv_names("self", n_layers)
    cross_names = kv_names("cross", n_layers)
    with torch.inference_mode(), onnx_export_logging(args.debug):
        for name, rows in encoder_batch_sizes(args).items():
            torch.onnx.export(
                encoder,
                (torch.zeros(rows, opt_samples), torch.full((rows,), opt_samples)),
                paths[name],
                dynamic_shapes={"audio": {1: dyn}, "audio_lengths": {}},
                input_names=("audio", "audio_lengths"),
                output_names=("encoder_output", "encoder_output_lengths"),
                opset_version=ONNX_OPSET_VERSION,
            )
        torch.onnx.export(
            cross_kv,
            (torch.zeros(batch, opt_frames, dim, dtype=dtype),),
            paths["cross_kv"],
            dynamic_shapes={"encoder_output": {0: dyn, 1: dyn}},
            input_names=("encoder_output",),
            output_names=tuple(cross_names),
            opset_version=ONNX_OPSET_VERSION,
        )
        cross_cache = tuple(
            torch.zeros(batch, heads, opt_frames, head_dim, dtype=dtype)
            for _ in cross_names
        )
        for capacity in args.cache_capacities:
            self_cache = tuple(
                torch.zeros(batch, kv_heads, capacity, head_dim, dtype=dtype)
                for _ in self_names
            )
            torch.onnx.export(
                step,
                (
                    torch.zeros(1, batch, dtype=torch.int32),
                    torch.zeros(batch, dtype=torch.int64),
                    torch.full((batch,), opt_frames, dtype=torch.int32),
                    self_cache,
                    cross_cache,
                ),
                decoder_paths[capacity],
                dynamic_shapes={
                    "input_ids": {1: dyn},
                    "write_indices": {0: dyn},
                    "encoder_lengths": {0: dyn},
                    "self_cache": tuple({0: dyn} for _ in self_names),
                    "cross_cache": tuple({0: dyn, 2: dyn} for _ in cross_names),
                },
                input_names=(
                    "input_ids",
                    "write_indices",
                    "encoder_lengths",
                    *self_names,
                    *cross_names,
                ),
                output_names=(
                    "logits",
                    *(f"updated_{name}" for name in self_names),
                ),
                opset_version=ONNX_OPSET_VERSION,
            )


def decoder_profiles(
    args: argparse.Namespace, config: dict, capacity: int
) -> dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]:
    """Min/opt/max shapes of the decoder step engine inputs."""

    rows = args.decoder_batch_size or args.batch_size
    _, opt_frames = audio_shape(args.opt_audio_seconds)
    _, max_frames = audio_shape(args.max_audio_seconds)
    heads, head_dim = config["num_attention_heads"], config["head_dim"]
    cache_shape = (config["num_key_value_heads"], capacity, head_dim)
    n_layers = config["num_hidden_layers"]
    profiles = {
        "input_ids": ((1, 1), (1, rows), (1, rows)),
        "write_indices": ((1,), (rows,), (rows,)),
        "encoder_lengths": ((1,), (rows,), (rows,)),
    }
    for name in kv_names("self", n_layers):
        profiles[name] = ((1, *cache_shape), (rows, *cache_shape), (rows, *cache_shape))
    for name in kv_names("cross", n_layers):
        profiles[name] = (
            (1, heads, 1, head_dim),
            (rows, heads, opt_frames, head_dim),
            (rows, heads, max_frames, head_dim),
        )
    return profiles


def build_engines(args: argparse.Namespace, config: dict) -> None:
    """Build the TensorRT engines of every exported ONNX graph."""

    batch = args.batch_size
    dim = config["hidden_size"]
    opt_samples, opt_frames = audio_shape(args.opt_audio_seconds)
    max_samples, max_frames = audio_shape(args.max_audio_seconds)
    paths = onnx_paths(args)
    engine_files = {
        "encoder": COHERE_ENCODER_TENSORRT_FILE,
        "tail_encoder": COHERE_TAIL_ENCODER_TENSORRT_FILE,
    }
    for name, rows in encoder_batch_sizes(args).items():
        build_tensorrt_engine(
            paths[name],
            args.output_dir / engine_files[name],
            {
                "audio": (
                    (rows, round(args.min_audio_seconds * COHERE_SAMPLE_RATE)),
                    (rows, opt_samples),
                    (rows, max_samples),
                )
            },
            args.optimization_level,
            strongly_typed=True,
        )
    build_tensorrt_engine(
        paths["cross_kv"],
        args.output_dir / COHERE_CROSS_KV_TENSORRT_FILE,
        {
            "encoder_output": (
                (1, 1, dim),
                (batch, opt_frames, dim),
                (batch, max_frames, dim),
            )
        },
        args.optimization_level,
        strongly_typed=True,
    )
    for capacity, path in decoder_onnx_paths(args).items():
        build_tensorrt_engine(
            path,
            args.output_dir / COHERE_DECODER_TENSORRT_FILE.format(capacity=capacity),
            decoder_profiles(args, config, capacity),
            # Levels 4-5 build slower decoder steps with TensorRT 11.3 (0.76 vs
            # 0.66 ms at batch 256), and failed with IKVCacheUpdate.
            min(args.optimization_level, 3),
            strongly_typed=True,
        )


def export_cohere(args: argparse.Namespace) -> None:
    """Export a Cohere ASR model to a TensorRT bundle in ``args.output_dir``.

    Parameters
    ----------
    args : argparse.Namespace
        Validated command-line values from :func:`parse_args`; the resolved
        audio duration, decoder positions and cache capacities are stored on it.

    Raises
    ------
    ValueError
        The model, feature extractor or prompt template is unsupported, or
        FP8 was requested on a GPU below SM89.
    """

    if args.fp8:
        capability = int(Device().compute_capability)
        if capability < 89:
            raise ValueError(
                f"--fp8 requires SM89 or newer, but the current GPU is SM{capability}. "
                "Omit --fp8 to export without quantization."
            )

    source = resolve_model_source(args)
    config = load_cohere_config(args.model_dir)
    generation = read_json(args.model_dir / "generation_config.json")
    processor = read_json(args.model_dir / "processor_config.json")
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    features = processor["feature_extractor"]
    for key, value in EXPECTED_FEATURE_EXTRACTOR.items():
        if features[key] != value:
            raise ValueError(
                f"Unsupported feature extractor {key}={features[key]}, "
                f"expected {value}."
            )
    max_audio_seconds = features["max_audio_clip_s"]
    audio_seconds = (
        args.min_audio_seconds,
        args.opt_audio_seconds,
        max_audio_seconds,
    )
    if (
        not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in audio_seconds
        )
        or not 0.0 < audio_seconds[0] <= audio_seconds[1] <= audio_seconds[2]
        or round(args.min_audio_seconds * COHERE_SAMPLE_RATE) < 1
    ):
        raise ValueError(
            "Expected 0 < min_audio_seconds <= opt_audio_seconds <= "
            f"max_audio_clip_s, got {audio_seconds}."
        )
    prompt = prompt_config(processor, tokenizer)
    prompt_length = len(prompt["prefix_ids"]) + 2
    max_positions = generation["max_length"]
    if (
        not isinstance(max_positions, int)
        or isinstance(max_positions, bool)
        or max_positions <= prompt_length
    ):
        raise ValueError(
            f"Expected generation_config max_length > prompt length ({prompt_length}), "
            f"got {max_positions}."
        )
    args.max_audio_seconds = max_audio_seconds
    args.max_positions = max_positions
    # The decode attention plugins read only valid cache positions, so one step
    # engine with the full capacity is as fast as smaller ones.
    args.cache_capacities = [args.max_positions]
    _, max_frames = audio_shape(args.max_audio_seconds)

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True)
    encoder, cross_kv, step = make_models(args, config, max_frames)
    if args.fp8:
        quantize_encoder_fp8(encoder, args.model_dir)

    runtime_config = make_runtime_config(
        args, config, generation, features, prompt, source
    )
    OmegaConf.save(runtime_config, args.output_dir / MODEL_CONFIG_FILE)
    shutil.copyfile(
        args.model_dir / "tokenizer.json", args.output_dir / COHERE_TOKENIZER_FILE
    )

    export_models_to_onnx(args, config, encoder, cross_kv, step)
    del encoder, cross_kv, step
    build_engines(args, config)
    if not args.debug:
        for path in (*onnx_paths(args).values(), *decoder_onnx_paths(args).values()):
            remove_onnx_artifacts(path)
    logger.info("Cohere ASR TensorRT export completed in %s.", args.output_dir)


def main() -> None:
    """Configure logging and run the command-line Cohere ASR exporter."""

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    export_cohere(parse_args())


if __name__ == "__main__":
    main()
