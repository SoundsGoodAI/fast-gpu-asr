#!/usr/bin/env python3
# Copyright 2026 Cohere

"""Tests for Cohere ASR long-audio splitting and chunk joining."""

import numpy as np
import pytest
from omegaconf import OmegaConf
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from fast_gpu_asr.cohere_asr import CohereASR, is_chinese_or_japanese, split_long_audio
from fast_gpu_asr.decoder import aed_decoder
from fast_gpu_asr.export.export_cohere import prompt_config

SAMPLE_RATE = 16000
MAX_CLIP_S, OVERLAP_S, WINDOW = 35.0, 5.0, 1600


def test_inactive_decoder_rows_have_valid_initial_embedding_ids(monkeypatch) -> None:
    class PoisonedAllocator:
        int32 = np.int32
        int64 = np.int64
        zeros = staticmethod(np.zeros)
        ones = staticmethod(np.ones)

        @staticmethod
        def empty(shape, dtype):
            return np.full(shape, np.iinfo(np.int32).max, dtype=dtype)

    monkeypatch.setattr(aed_decoder, "cp", PoisonedAllocator)
    rows = aed_decoder._Rows(batch=16, max_positions=32)
    # TensorRT's embedding runs on inactive rows too: all IDs must be in range.
    np.testing.assert_array_equal(rows.current, np.zeros((1, 16), dtype=np.int32))
    np.testing.assert_array_equal(rows.finished, np.ones(16, dtype=np.int32))


def test_auto_language_uses_the_unknown_language_prompt_token() -> None:
    tokens = [
        "▁",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|verbatim|>",
        "<|clean|>",
        "<|en|>",
        "<|unklang|>",
    ]
    tokenizer = Tokenizer(WordLevel({token: i for i, token in enumerate(tokens)}))
    processor = {
        "prompt_slots": {
            "language": {"values": ["en"], "auto": "unklang"},
            "transcript_mode": {"values": ["verbatim", "clean"], "default": "verbatim"},
        }
    }
    asr = CohereASR.__new__(CohereASR)
    asr.config = OmegaConf.create({"prompt": prompt_config(processor, tokenizer)})

    assert "auto" in asr.languages
    assert asr.prompt_ids("auto", None) == [0, 1, 2, 3, 4, 7]
    assert asr.prompt_ids("auto", "clean") == [0, 1, 2, 3, 5, 7]
    assert asr.prompt_ids("en", "verbatim") == [0, 1, 2, 3, 4, 6]


def noise(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.1, round(seconds * SAMPLE_RATE)).astype(np.float32)


def split(audio: np.ndarray) -> list[np.ndarray]:
    return split_long_audio(audio, SAMPLE_RATE, MAX_CLIP_S, OVERLAP_S, WINDOW)


@pytest.mark.parametrize("seconds", (0.5, 29.9, 30.0))
def test_short_audio_is_not_split(seconds: float) -> None:
    audio = noise(seconds)
    (chunk,) = split(audio)
    assert chunk is audio


def test_long_audio_splits_in_the_quietest_window() -> None:
    audio = noise(100.0)
    # Silence inside the first chunk's search region (30-35 s), window aligned.
    quiet = 32 * SAMPLE_RATE
    audio[quiet : quiet + WINDOW] = 0.0
    chunks = split(audio)
    assert len(chunks[0]) == quiet
    assert all(len(chunk) <= MAX_CLIP_S * SAMPLE_RATE for chunk in chunks)
    np.testing.assert_array_equal(np.concatenate(chunks), audio)


def test_audio_just_over_the_threshold_stays_whole_up_to_max_clip() -> None:
    audio = noise(34.0)
    (chunk,) = split(audio)
    assert chunk is audio


@pytest.mark.parametrize(
    "text,expected",
    (
        ("こんにちは世界", True),
        ("今日は良い天気です。", True),
        ("hello world", False),
        ("Hello 世界", False),
        ("", False),
    ),
)
def test_is_chinese_or_japanese(text: str, expected: bool) -> None:
    assert is_chinese_or_japanese(text) is expected
