#!/usr/bin/env python3
# Copyright 2026 Cohere

"""Continuous batching of a Cohere ASR bundle on real speech.

Set ``FAST_GPU_ASR_COHERE_BUNDLE`` to an exported bundle and
``FAST_GPU_ASR_COHERE_AUDIO`` to a directory of 16 kHz mono PCM16 WAV files.
"""

import os
import wave
from pathlib import Path

import numpy as np
import pytest

from fast_gpu_asr import CohereASR

BUNDLE = os.environ.get("FAST_GPU_ASR_COHERE_BUNDLE")
AUDIO = os.environ.get("FAST_GPU_ASR_COHERE_AUDIO")

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not (BUNDLE and AUDIO),
        reason="set FAST_GPU_ASR_COHERE_BUNDLE and FAST_GPU_ASR_COHERE_AUDIO",
    ),
]


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as file:
        assert (file.getframerate(), file.getnchannels()) == (16000, 1)
        samples = np.frombuffer(file.readframes(file.getnframes()), np.int16)
    return samples.astype(np.float32) / 32768.0


def test_refilled_rows_keep_their_transcripts() -> None:
    """Clips repeated over more than two engine batches decode like one batch."""

    asr = CohereASR(BUNDLE)
    clips = [read_wav(path) for path in sorted(Path(AUDIO).glob("*.wav"))]
    assert clips
    repeats = 2 * asr.batch_size // len(clips) + 2
    assert asr.prompt_ids("auto", "verbatim")[-1] == asr.tokenizer.token_to_id(
        "<|unklang|>"
    )
    assert asr.prompt_ids("auto", "verbatim") != asr.prompt_ids("en", "verbatim")
    for language in ("en", "auto"):
        reference = asr(clips, language=language)
        texts = asr(clips * repeats, language=language)

        assert len(texts) == len(clips) * repeats
        expected = reference * repeats
        # Batch composition changes bf16 rounding, which rarely flips a greedy token.
        same = np.mean([a == b for a, b in zip(texts, expected, strict=True)])
        assert same >= 0.95, language
        assert all(texts), language
