#!/usr/bin/env python3
# Copyright 2026 Cohere

"""Calibrate the FP8 activation scales of a Cohere ASR model directory.

``fast-gpu-asr-export-cohere --fp8`` reads the activation scales of the
Conformer linear layers from ``fp8_scales.safetensors`` in the model directory.
This tool writes that file: it runs the FP32 encoder on calibration audio, one
utterance at a time so that padding never sets a scale, and records the maximum
absolute input of every linear layer. The scales therefore do not depend on the
inference precision.

Calibration data is a directory of ``*.wav`` files, each one utterance of 16 kHz
mono 16-bit PCM. Files are read in name order and truncated to the processor's
``max_audio_clip_s``; other files in the directory are ignored. Use audio that
covers the languages and acoustic conditions the model serves.

``--keep-layers`` names linear layers that stay in the model precision: a name
selects every layer whose qualified name equals it or ends with ``.`` and the
name, so ``pointwise_conv2`` selects the second pointwise convolution of every
Conformer layer and ``0.conv.pointwise_conv2`` only that of the first.

The output holds one FP32 scalar per quantized linear layer, keyed by its
qualified name within the encoder's Conformer layers (for example
``0.self_attn.qkv_proj``), and the metadata ``format``, ``keep_layers`` (the
comma-separated kept layers), ``calibration_clips``, ``calibration_sha256``
(over the sorted file names and bytes) and ``max_audio_seconds``.
"""

# Cohere's shipped scales were calibrated on multilingual training audio, not on
# validation data drawn i.i.d. with the target test sets.

import argparse
import hashlib
import logging
import time
import wave
from collections.abc import Collection, Iterable
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from ..constants import (
    COHERE_FP8_SCALES_FILE,
    COHERE_FP8_SCALES_FORMAT,
    COHERE_SAMPLE_RATE,
)
from .export_cohere import audio_shape, load_cohere_config, make_models, read_json
from .model.cohere.encoder import CohereEncoder
from .model.cohere.fp8 import observe_linear_amax

logger = logging.getLogger(__name__)

# Calibration WAV format: sampling rate, channels and bytes per sample.
WAV_FORMAT = (COHERE_SAMPLE_RATE, 1, 2)


def parse_args() -> argparse.Namespace:
    """Parse Cohere FP8 calibration arguments.

    Returns
    -------
    argparse.Namespace
        Command-line values consumed by :func:`calibrate_cohere`.
    """

    parser = argparse.ArgumentParser(
        description="Calibrate the FP8 activation scales of a Cohere ASR model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-dir", type=Path, required=True, help="Transformers model directory."
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        required=True,
        help="Directory of 16 kHz mono 16-bit PCM WAV files, one utterance each.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Scales file; defaults to MODEL_DIR/{COHERE_FP8_SCALES_FILE}.",
    )
    parser.add_argument(
        "--keep-layers",
        nargs="+",
        default=[],
        metavar="NAME",
        help="Linear layer names or name suffixes left in the model precision.",
    )
    return parser.parse_args()


def kept_layers(names: Collection[str], keep: Iterable[str]) -> list[str]:
    """Layer names equal to or ending with ``.`` + a ``keep`` entry, sorted.

    Raises
    ------
    ValueError
        A ``keep`` entry selects no layer.
    """

    selected = {k: [n for n in names if n == k or n.endswith("." + k)] for k in keep}
    unused = [k for k, matches in selected.items() if not matches]
    if unused:
        raise ValueError(f"--keep-layers {unused} match no linear layer.")
    return sorted({n for matches in selected.values() for n in matches})


def read_wav(path: Path, max_samples: int) -> np.ndarray:
    """Read a 16 kHz mono 16-bit WAV file as an FP32 waveform of at most max_samples."""

    with wave.open(str(path)) as file:
        params = file.getparams()
        if (params.framerate, params.nchannels, params.sampwidth) != WAV_FORMAT:
            raise ValueError(f"{path} is not 16 kHz mono 16-bit PCM.")
        pcm = np.frombuffer(file.readframes(max_samples), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def calibrate_encoder(
    encoder: CohereEncoder, paths: list[Path], max_samples: int
) -> tuple[dict[str, float], str]:
    """Observe the Conformer linear input amax over the calibration files.

    Parameters
    ----------
    encoder : CohereEncoder
        FP32 encoder with checkpoint weights.
    paths : list[Path]
        Calibration WAV files, one utterance each.
    max_samples : int
        Samples kept from the start of each file.

    Returns
    -------
    tuple[dict[str, float], str]
        Input amax keyed by layer name within ``encoder.layers`` and the SHA-256
        of the file names and bytes.
    """

    digest = hashlib.sha256()

    def calibrate() -> None:
        with torch.inference_mode():
            for path in paths:
                digest.update(path.name.encode() + b"\0")
                digest.update(hashlib.sha256(path.read_bytes()).digest())
                audio = read_wav(path, max_samples)
                encoder(torch.from_numpy(audio)[None], torch.tensor([audio.size]))

    return observe_linear_amax(encoder.layers, calibrate), digest.hexdigest()


def calibrate_cohere(args: argparse.Namespace) -> None:
    """Write the FP8 activation scales of ``args.model_dir`` to ``args.output``.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line values from :func:`parse_args`.

    Raises
    ------
    ValueError
        The calibration directory has no WAV files or a file has another format.
    """

    paths = sorted(args.calibration_dir.glob("*.wav"))
    if not paths:
        raise ValueError(f"No WAV files in {args.calibration_dir}.")
    generation = read_json(args.model_dir / "generation_config.json")
    processor = read_json(args.model_dir / "processor_config.json")
    max_audio_seconds = processor["feature_extractor"]["max_audio_clip_s"]
    max_samples, max_frames = audio_shape(max_audio_seconds)
    model_args = argparse.Namespace(
        model_dir=args.model_dir,
        precision="fp32",
        batch_size=1,
        max_audio_seconds=max_audio_seconds,
        max_positions=generation["max_length"],
    )
    encoder, _, _ = make_models(
        model_args, load_cohere_config(args.model_dir), max_frames
    )

    start = time.perf_counter()
    amax, sha256 = calibrate_encoder(encoder, paths, max_samples)
    elapsed = time.perf_counter() - start
    keep = kept_layers(amax, args.keep_layers)
    for name in keep:
        del amax[name]
    output = args.output or args.model_dir / COHERE_FP8_SCALES_FILE
    save_file(
        {name: torch.tensor(value) for name, value in amax.items()},
        output,
        metadata={
            "format": COHERE_FP8_SCALES_FORMAT,
            "keep_layers": ",".join(keep),
            "calibration_clips": str(len(paths)),
            "calibration_sha256": sha256,
            "max_audio_seconds": str(max_audio_seconds),
        },
    )
    logger.info(
        "Wrote %d FP8 scales (%d layers kept) from %d clips (%.2f s per clip) to %s.",
        len(amax),
        len(keep),
        len(paths),
        elapsed / len(paths),
        output,
    )


def main() -> None:
    """Configure logging and run the command-line Cohere FP8 calibration."""

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    calibrate_cohere(parse_args())


if __name__ == "__main__":
    main()
