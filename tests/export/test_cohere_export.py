#!/usr/bin/env python3
# Copyright 2026 Cohere

"""Tests for the Cohere ASR exporter on a tiny synthetic checkpoint."""

import json
import re
import wave
from argparse import Namespace
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
import torch
from omegaconf import OmegaConf
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

import fast_gpu_asr.export.export_cohere as cohere_exporter
from fast_gpu_asr.constants import (
    COHERE_CROSS_KV_TENSORRT_FILE,
    COHERE_DECODER_TENSORRT_FILE,
    COHERE_ENCODER_TENSORRT_FILE,
    COHERE_FP8_SCALES_FILE,
    COHERE_FP8_SCALES_FORMAT,
    COHERE_TAIL_ENCODER_TENSORRT_FILE,
    COHERE_TOKENIZER_FILE,
    DECODE_ATTENTION_PLUGIN_NAME,
    DECODE_SELF_ATTENTION_PLUGIN_NAME,
    MODEL_CONFIG_FILE,
    ONNX_OPSET_VERSION,
)
from fast_gpu_asr.export.calibrate_cohere import calibrate_cohere
from fast_gpu_asr.export.export_cohere import (
    DEFAULT_PROMPT_SLOTS,
    EXPECTED_FEATURE_EXTRACTOR,
    export_cohere,
    parse_args,
    prompt_config,
    state_dict_for_export,
)
from fast_gpu_asr.export.model.cohere.decoder import CrossKeyValues, DecoderStep
from fast_gpu_asr.export.model.cohere.encoder import CohereEncoder

HIDDEN = 32
HEADS = 2
KV_HEADS = 1
HEAD_DIM = 16
CHANNELS = 8
KERNEL = 5
MAX_POSITIONS = 16
PROMPT_TOKENS = [
    "▁",
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|pnc|>",
    "<|verbatim|>",
    "<|clean|>",
    "<|unklang|>",
    *(f"<|{lang}|>" for lang in DEFAULT_PROMPT_SLOTS["language"]["values"]),
    "<|endoftext|>",
]
SUBSAMPLING = (
    ("conv1", "conv.0"),
    ("conv2", "conv.2"),
    ("pointwise_conv1", "conv.3"),
    ("conv3", "conv.5"),
    ("pointwise_conv2", "conv.6"),
    ("out", "out"),
)


@pytest.fixture(autouse=True)
def seeded_rng() -> Iterator[None]:
    state = torch.get_rng_state()
    torch.manual_seed(0)
    yield
    torch.set_rng_state(state)


def hf_config() -> dict:
    n_mels = EXPECTED_FEATURE_EXTRACTOR["feature_size"]
    return {
        "model_type": "cohere_asr_v2",
        "encoder_config": {
            "hidden_size": HIDDEN,
            "intermediate_size": 2 * HIDDEN,
            "num_hidden_layers": 1,
            "num_attention_heads": HEADS,
            "num_mel_bins": n_mels,
            "conv_kernel_size": KERNEL,
            "subsampling_factor": 8,
            "subsampling_conv_channels": CHANNELS,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        "decoder_config": {
            "model_type": "cohere_asr_v2_decoder",
            "hidden_size": HIDDEN,
            "encoder_hidden_size": HIDDEN,
            "intermediate_size": 2 * HIDDEN,
            "num_hidden_layers": 1,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "vocab_size": len(PROMPT_TOKENS),
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 10000.0},
        },
    }


def random_state_dicts() -> tuple[dict, dict, dict]:
    """State dicts of randomly initialized encoder, cross-K/V and step modules."""

    encoder = CohereEncoder(
        n_mels=EXPECTED_FEATURE_EXTRACTOR["feature_size"],
        n_layers=1,
        dim=HIDDEN,
        ff_dim=2 * HIDDEN,
        n_heads=HEADS,
        kernel_size=KERNEL,
        subsampling_channels=CHANNELS,
        decoder_dim=HIDDEN,
        eps=1e-5,
        rope_theta=10000.0,
        max_frames=64,
        subsampling_batch_partitions=1,
        dtype=torch.float32,
    )
    cross_kv = CrossKeyValues(HIDDEN, 1, HEADS, 1e-5)
    step = DecoderStep(
        vocab_size=len(PROMPT_TOKENS),
        dim=HIDDEN,
        ff_dim=2 * HIDDEN,
        n_layers=1,
        n_heads=HEADS,
        n_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        eps=1e-5,
        rope_theta=10000.0,
        max_positions=MAX_POSITIONS,
        dtype=torch.float32,
    )
    # Distinct values per tensor, so a mixed-up mapping cannot go unnoticed.
    states = [module.state_dict() for module in (encoder, cross_kv, step)]
    for state in states:
        for key, value in state.items():
            if key.endswith("running_var"):
                value.uniform_(0.5, 2.0)
            elif value.is_floating_point():
                value.copy_(torch.randn_like(value))
    return tuple(states)


def checkpoint_from_state_dicts(
    encoder: dict, cross_kv: dict, step: dict
) -> dict[str, torch.Tensor]:
    """The Transformers checkpoint layout that maps onto the given state dicts."""

    weights = {}
    for target, source in SUBSAMPLING:
        for kind in ("weight", "bias"):
            weights[f"encoder.pre_encode.{source}.{kind}"] = encoder[
                f"subsampling.{target}.{kind}"
            ]
    src, dst = "encoder.layers.0.", "layers.0."
    for key, value in encoder.items():
        if not key.startswith(dst):
            continue
        name = key.removeprefix(dst)
        if name == "self_attn.qkv_proj.weight":
            for part, chunk in zip("qkv", value.chunk(3), strict=True):
                weights[f"{src}self_attn.linear_{part}.weight"] = chunk
        elif name.startswith("self_attn.o_proj."):
            weights[f"{src}self_attn.linear_out.{name.split('.')[-1]}"] = value
        elif re.fullmatch(r"feed_forward\d\.down_proj\.(weight|bias)", name):
            weights[src + name] = 2 * value
        elif re.fullmatch(r"conv\.pointwise_conv\d\.weight", name):
            weights[src + name] = value[..., None]
        else:
            weights[src + name] = value
    decoder = "transf_decoder._decoder."
    weights["encoder.final_norm.weight"] = encoder["final_norm.weight"]
    weights[f"{decoder}encoder_bridge.weight"] = encoder["bridge.weight"]
    weights[f"{decoder}embedding.token_embedding.weight"] = step["embed_tokens.weight"]
    weights[f"{decoder}final_norm.weight"] = step["norm.weight"]
    src, dst = f"{decoder}layers.0.", "layers.0."
    keys, values = cross_kv["kv_proj.0.weight"].chunk(2)
    weights[f"{src}cross_attention.k_proj.weight"] = keys
    weights[f"{src}cross_attention.v_proj.weight"] = values
    weights[f"{src}cross_attention.k_norm.weight"] = cross_kv["k_norm.0.weight"]
    for name in ("q_proj", "q_norm", "o_proj"):
        weights[f"{src}cross_attention.{name}.weight"] = step[
            f"{dst}cross_{name}.weight"
        ]
    sizes = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM)
    qkv = step[f"{dst}qkv_proj.weight"].split(sizes)
    for part, chunk in zip("qkv", qkv, strict=True):
        weights[f"{src}self_attention.{part}_proj.weight"] = chunk
    for name in ("o_proj", "q_norm", "k_norm"):
        weights[f"{src}self_attention.{name}.weight"] = step[f"{dst}{name}.weight"]
    for source, target in (
        ("self_norm", "input_layernorm"),
        ("cross_norm", "post_attention_layernorm"),
        ("ffn_norm", "final_layernorm"),
    ):
        weights[f"{src}{source}.weight"] = step[f"{dst}{target}.weight"]
    for name in ("gate_proj", "up_proj", "down_proj"):
        weights[f"{src}ffn.{name}.weight"] = step[f"{dst}mlp.{name}.weight"]
    return {key: value.clone() for key, value in weights.items()}


def write_model_dir(directory: Path) -> Path:
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(hf_config()))
    (directory / "generation_config.json").write_text(
        json.dumps(
            {"max_length": MAX_POSITIONS, "eos_token_id": len(PROMPT_TOKENS) - 1}
        )
    )
    (directory / "processor_config.json").write_text(
        json.dumps(
            {
                "feature_extractor": {
                    **EXPECTED_FEATURE_EXTRACTOR,
                    "max_audio_clip_s": 1.0,
                    "overlap_chunk_second": 0.25,
                }
            }
        )
    )
    vocab = {token: index for index, token in enumerate(PROMPT_TOKENS)}
    Tokenizer(WordLevel(vocab, unk_token="▁")).save(str(directory / "tokenizer.json"))
    save_file(
        checkpoint_from_state_dicts(*random_state_dicts()),
        directory / "model.safetensors",
    )
    return directory


def export_args(model_dir: Path, output_dir: Path, **overrides) -> Namespace:
    args = {
        "model_dir": model_dir,
        "model_id": None,
        "revision": None,
        "output_dir": output_dir,
        "batch_size": 2,
        "tail_batch_size": 1,
        "decoder_batch_size": 4,
        "precision": "bf16",
        "fp8": False,
        "min_audio_seconds": 0.1,
        "opt_audio_seconds": 0.5,
        "optimization_level": 5,
        "debug": True,
    }
    return Namespace(**{**args, **overrides})


def test_state_dict_for_export_maps_the_checkpoint_layout() -> None:
    expected = random_state_dicts()
    weights = checkpoint_from_state_dicts(*expected)

    mapped = state_dict_for_export(weights, 1, 1)

    for actual, wanted in zip(mapped, expected, strict=True):
        assert actual.keys() == wanted.keys()
        for key in wanted:
            torch.testing.assert_close(actual[key], wanted[key], rtol=0, atol=0)
    assert not weights


def test_state_dict_for_export_ignores_timestamp_heads_and_rejects_others() -> None:
    weights = checkpoint_from_state_dicts(*random_state_dicts())
    weights["aux_ctc.decoder.weight"] = torch.zeros(1)
    weights["preprocessor.featurizer.window"] = torch.zeros(1)
    state_dict_for_export(dict(weights), 1, 1)

    weights["encoder.unexpected.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="encoder.unexpected.weight"):
        state_dict_for_export(weights, 1, 1)


def test_prompt_config_resolves_ids_and_rejects_unknown_templates() -> None:
    vocab = {token: index for index, token in enumerate(PROMPT_TOKENS)}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="▁"))

    config = prompt_config({}, tokenizer)

    assert config["prefix_ids"] == [vocab[token] for token in PROMPT_TOKENS[:4]]
    assert config["transcript_mode_ids"] == {"verbatim": 4, "clean": 5}
    assert config["default_transcript_mode"] == "verbatim"
    assert config["language_ids"]["auto"] == vocab["<|unklang|>"]
    assert config["language_ids"]["en"] == vocab["<|en|>"]
    with pytest.raises(ValueError, match="Unsupported prompt template"):
        prompt_config({"prompt_template": ["{x}"]}, tokenizer)
    with pytest.raises(ValueError, match="<\\|ar\\|> is not in the tokenizer"):
        prompt_config({}, Tokenizer(WordLevel({"▁": 0}, unk_token="▁")))


def test_export_writes_runtime_config_and_builds_every_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builds = []
    monkeypatch.setattr(
        cohere_exporter,
        "build_tensorrt_engine",
        lambda *args, **kwargs: builds.append((args, kwargs)),
    )
    model_dir = write_model_dir(tmp_path / "model")
    output_dir = tmp_path / "bundle"

    export_cohere(export_args(model_dir, output_dir, debug=False))

    config = OmegaConf.load(output_dir / MODEL_CONFIG_FILE)
    assert config.model_type == "cohere_asr"
    assert config.eos_id == len(PROMPT_TOKENS) - 1
    assert config.audio_encoder_params.max_audio_seconds == 1.0
    assert config.decoder_params.max_positions == MAX_POSITIONS
    assert list(config.decoder_params.cache_capacities) == [MAX_POSITIONS]
    assert config.prompt.language_ids.auto == PROMPT_TOKENS.index("<|unklang|>")
    assert (output_dir / COHERE_TOKENIZER_FILE).read_bytes() == (
        model_dir / "tokenizer.json"
    ).read_bytes()
    assert sorted(path.name for path in output_dir.iterdir()) == [
        MODEL_CONFIG_FILE,
        COHERE_TOKENIZER_FILE,
    ]

    engines = {args[1].name: args for args, _ in builds}
    assert set(engines) == {
        COHERE_ENCODER_TENSORRT_FILE,
        COHERE_TAIL_ENCODER_TENSORRT_FILE,
        COHERE_CROSS_KV_TENSORRT_FILE,
        COHERE_DECODER_TENSORRT_FILE.format(capacity=MAX_POSITIONS),
    }
    assert all(kwargs == {"strongly_typed": True} for _, kwargs in builds)
    encoder_profile = engines[COHERE_ENCODER_TENSORRT_FILE][2]["audio"]
    assert encoder_profile == ((2, 1600), (2, 8000), (2, 16000))
    decoder = engines[COHERE_DECODER_TENSORRT_FILE.format(capacity=MAX_POSITIONS)]
    # Decoder step engines are built at a lower optimization level than the rest.
    assert decoder[3] == 3
    assert engines[COHERE_CROSS_KV_TENSORRT_FILE][3] == 5
    assert decoder[2]["input_ids"] == ((1, 1), (1, 4), (1, 4))
    assert decoder[2]["self_keys_0"][1] == (4, KV_HEADS, MAX_POSITIONS, HEAD_DIM)


def test_export_keeps_onnx_graphs_with_decode_attention_plugins_in_debug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cohere_exporter, "build_tensorrt_engine", lambda *a, **k: None)
    output_dir = tmp_path / "bundle"

    export_cohere(
        export_args(
            write_model_dir(tmp_path / "model"), output_dir, tail_batch_size=None
        )
    )

    graph = onnx.load(output_dir / f"aed_decoder_{MAX_POSITIONS}.onnx").graph
    nodes = {node.op_type: node for node in graph.node}
    assert {DECODE_ATTENTION_PLUGIN_NAME, DECODE_SELF_ATTENTION_PLUGIN_NAME} <= set(
        nodes
    )
    assert [output.name for output in graph.output] == [
        "logits",
        "updated_self_keys_0",
        "updated_self_values_0",
    ]
    assert not (output_dir / "cohere_encoder_tail.onnx").exists()
    opsets = {
        opset.version
        for opset in onnx.load(output_dir / "cohere_encoder.onnx").opset_import
    }
    assert ONNX_OPSET_VERSION in opsets


ENCODER_LINEARS = {
    f"0.{name}"
    for name in (
        "feed_forward1.gate_proj",
        "feed_forward1.up_proj",
        "feed_forward1.down_proj",
        "self_attn.qkv_proj",
        "self_attn.o_proj",
        "conv.pointwise_conv1",
        "conv.pointwise_conv2",
        "feed_forward2.gate_proj",
        "feed_forward2.up_proj",
        "feed_forward2.down_proj",
    )
}


def calibration_args(
    model_dir: Path, calibration_dir: Path, output: Path | None = None, **overrides
) -> Namespace:
    return Namespace(
        model_dir=model_dir,
        calibration_dir=calibration_dir,
        output=output,
        **({"keep_layers": []} | overrides),
    )


def write_calibration_dir(directory: Path) -> Path:
    directory.mkdir()
    rng = np.random.default_rng(0)
    # The second clip is longer than max_audio_clip_s and gets truncated.
    for name, seconds in (("a.wav", 0.5), ("b.wav", 1.5)):
        pcm = (rng.standard_normal(round(seconds * 16000)) * 3000).astype(np.int16)
        with wave.open(str(directory / name), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(16000)
            file.writeframes(pcm.tobytes())
    (directory / "manifest.jsonl").write_text("{}\n")
    return directory


def test_calibrate_writes_scales_of_every_encoder_linear(tmp_path: Path) -> None:
    model_dir = write_model_dir(tmp_path / "model")
    calibration_dir = write_calibration_dir(tmp_path / "calibration")

    calibrate_cohere(calibration_args(model_dir, calibration_dir))

    path = model_dir / COHERE_FP8_SCALES_FILE
    with safe_open(path, framework="pt") as file:
        metadata = file.metadata()
    scales = load_file(path)
    assert set(scales) == ENCODER_LINEARS
    assert all(s.shape == () and s.dtype == torch.float32 for s in scales.values())
    assert all(s.item() > 0 for s in scales.values())
    assert metadata["format"] == COHERE_FP8_SCALES_FORMAT
    assert metadata["keep_layers"] == ""
    assert metadata["calibration_clips"] == "2"
    assert len(metadata["calibration_sha256"]) == 64

    output = tmp_path / "scales.safetensors"
    calibrate_cohere(calibration_args(model_dir, calibration_dir, output=output))
    with safe_open(output, framework="pt") as file:
        assert file.metadata() == metadata


def mock_device(monkeypatch: pytest.MonkeyPatch, capability: str) -> None:
    """Run export checks against a simulated CUDA device without requiring a GPU."""
    device = SimpleNamespace(compute_capability=capability)
    monkeypatch.setattr(cohere_exporter, "Device", lambda: device)


@pytest.mark.parametrize(
    ("keep_layers", "kept"),
    [
        ([], set()),
        (["pointwise_conv2"], {"0.conv.pointwise_conv2"}),
        (
            ["0.self_attn.o_proj", "conv.pointwise_conv2"],
            {"0.self_attn.o_proj", "0.conv.pointwise_conv2"},
        ),
    ],
)
def test_export_fp8_keeps_the_scales_files_kept_layers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keep_layers: list[str],
    kept: set[str],
) -> None:
    mock_device(monkeypatch, "89")
    monkeypatch.setattr(cohere_exporter, "build_tensorrt_engine", lambda *a, **k: None)
    model_dir = write_model_dir(tmp_path / "model")
    calibrate_cohere(
        calibration_args(
            model_dir,
            write_calibration_dir(tmp_path / "calibration"),
            keep_layers=keep_layers,
        )
    )
    path = model_dir / COHERE_FP8_SCALES_FILE
    with safe_open(path, framework="pt") as file:
        metadata = file.metadata()
    assert metadata["keep_layers"] == ",".join(sorted(kept))
    assert set(load_file(path)) == ENCODER_LINEARS - kept
    output_dir = tmp_path / "bundle"

    export_cohere(export_args(model_dir, output_dir, tail_batch_size=None, fp8=True))

    config = OmegaConf.load(output_dir / MODEL_CONFIG_FILE)
    assert config.audio_encoder_params.fp8_linear_layers is True
    graph = onnx.load(output_dir / "cohere_encoder.onnx").graph
    ops = [n.op_type for n in graph.node]
    quantized = len(ENCODER_LINEARS - kept)
    # Each feed-forward's gate and up projections share one input quantization.
    assert ops.count("QuantizeLinear") == quantized - 2
    assert ops.count("DequantizeLinear") == 2 * quantized - 2
    fp8_weights = {
        i.name
        for i in graph.initializer
        if i.data_type == onnx.TensorProto.FLOAT8E4M3FN and i.name.endswith(".weight")
    }
    assert fp8_weights == {f"layers.{n}.weight" for n in ENCODER_LINEARS - kept}


def test_export_fp8_reads_v1_scales(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_device(monkeypatch, "120")
    monkeypatch.setattr(cohere_exporter, "build_tensorrt_engine", lambda *a, **k: None)
    model_dir = write_model_dir(tmp_path / "model")
    calibrate_cohere(
        calibration_args(model_dir, write_calibration_dir(tmp_path / "calibration"))
    )
    path = model_dir / COHERE_FP8_SCALES_FILE
    with safe_open(path, framework="pt") as file:
        metadata = file.metadata()
    del metadata["keep_layers"]
    save_file(
        load_file(path),
        path,
        metadata=metadata | {"format": "fast-gpu-asr.cohere-fp8-scales.v1"},
    )
    output_dir = tmp_path / "bundle"

    export_cohere(export_args(model_dir, output_dir, tail_batch_size=None, fp8=True))

    ops = [n.op_type for n in onnx.load(output_dir / "cohere_encoder.onnx").graph.node]
    assert ops.count("QuantizeLinear") == len(ENCODER_LINEARS) - 2
    assert ops.count("DequantizeLinear") == 2 * len(ENCODER_LINEARS) - 2


def test_calibrate_rejects_keep_layers_that_match_nothing(tmp_path: Path) -> None:
    model_dir = write_model_dir(tmp_path / "model")
    args = calibration_args(
        model_dir,
        write_calibration_dir(tmp_path / "calibration"),
        keep_layers=["pointwise_conv2", "conv2"],
    )

    with pytest.raises(ValueError, match=r"\['conv2'\]"):
        calibrate_cohere(args)
    assert not (model_dir / COHERE_FP8_SCALES_FILE).exists()


@pytest.mark.parametrize("capability", ("75", "80", "88"))
def test_export_fp8_rejects_older_gpus_before_loading_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capability: str
) -> None:
    mock_device(monkeypatch, capability)
    output_dir = tmp_path / "bundle"
    output_dir.mkdir()
    existing = output_dir / MODEL_CONFIG_FILE
    existing.write_text("original")
    args = export_args(tmp_path / "missing", output_dir, fp8=True)

    with pytest.raises(ValueError, match=rf"--fp8 requires SM89 .*SM{capability}"):
        export_cohere(args)
    assert existing.read_text() == "original"


def test_export_fp8_requires_valid_shipped_scales(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_device(monkeypatch, "90")
    monkeypatch.setattr(cohere_exporter, "build_tensorrt_engine", lambda *a, **k: None)
    model_dir = write_model_dir(tmp_path / "model")
    args = export_args(model_dir, tmp_path / "bundle", fp8=True)

    with pytest.raises(FileNotFoundError, match=COHERE_FP8_SCALES_FILE):
        export_cohere(args)
    save_file(
        {"0.self_attn.o_proj": torch.tensor(1.0)}, model_dir / COHERE_FP8_SCALES_FILE
    )
    with pytest.raises(ValueError, match=COHERE_FP8_SCALES_FORMAT):
        export_cohere(args)


@pytest.mark.parametrize("flag", ("--max-audio-seconds", "--max-positions"))
def test_parse_args_rejects_removed_profile_override_flags(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "fast-gpu-asr-export-cohere",
            "--model-dir",
            "model",
            "--output-dir",
            "out",
            "--batch-size",
            "8",
            flag,
            "10",
        ],
    )
    with pytest.raises(SystemExit):
        parse_args()


@pytest.mark.parametrize(
    ("min_s", "opt_s"),
    [
        (0.0, 0.5),
        (-0.1, 0.5),
        (0.6, 0.5),
        (0.1, 1.5),
        (float("nan"), 0.5),
        (0.1, float("inf")),
    ],
)
def test_export_validates_audio_profile_seconds_before_export(
    tmp_path: Path, min_s: float, opt_s: float
) -> None:
    model_dir = write_model_dir(tmp_path / "model")
    output_dir = tmp_path / "bundle"
    output_dir.mkdir()
    sentinel = output_dir / "keep.txt"
    sentinel.write_text("intact")

    with pytest.raises(ValueError, match="min_audio_seconds <= opt_audio_seconds"):
        export_cohere(
            export_args(
                model_dir,
                output_dir,
                min_audio_seconds=min_s,
                opt_audio_seconds=opt_s,
            )
        )
    assert sentinel.read_text() == "intact"


@pytest.mark.parametrize("max_length", (5, 6))
def test_export_rejects_max_length_not_exceeding_prompt_length(
    tmp_path: Path, max_length: int
) -> None:
    model_dir = write_model_dir(tmp_path / "model")
    (model_dir / "generation_config.json").write_text(
        json.dumps({"max_length": max_length, "eos_token_id": len(PROMPT_TOKENS) - 1})
    )
    output_dir = tmp_path / "bundle"
    output_dir.mkdir()
    sentinel = output_dir / "keep.txt"
    sentinel.write_text("intact")

    with pytest.raises(ValueError, match="max_length > prompt length"):
        export_cohere(export_args(model_dir, output_dir))
    assert sentinel.read_text() == "intact"
