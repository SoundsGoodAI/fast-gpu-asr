#!/usr/bin/env python3
# Copyright 2026 Cohere

"""Cohere AED decoder compaction on a CUDA device (no TensorRT engines)."""

import cupy as cp
import numpy as np
import pytest

from fast_gpu_asr.decoder.aed_decoder import AEDGreedyDecoder, _Rows

pytestmark = pytest.mark.cuda


def test_compaction_grows_staging_smaller_than_the_remaining_rows() -> None:
    """A call of only tail batches leaves staging too small for compaction."""

    decoder = AEDGreedyDecoder.__new__(AEDGreedyDecoder)
    decoder.n_layers, decoder.n_heads, decoder.n_kv_heads, decoder.head_dim = 2, 2, 1, 4
    decoder.capacity, decoder.capacity_batch, decoder.max_positions = 8, 16, 8
    decoder.dtype = cp.dtype(cp.float16)
    decoder.stream = cp.cuda.get_current_stream()
    decoder.compaction_cache, decoder.staged = None, []
    decoder.compact_decoder = object()
    decoder._bind = lambda *args: None
    batch, frames = 2, 3
    decoder._staging(batch * decoder.n_heads * frames * decoder.head_dim)

    rng = np.random.default_rng(0)
    rows = _Rows(decoder.capacity_batch, decoder.max_positions)
    cache = [
        cp.asarray(rng.standard_normal((16, 1, 8, 4)).astype(np.float16))
        for _ in range(4)
    ]
    cross = [
        cp.asarray(rng.standard_normal((16, 2, 6, 4)).astype(np.float16))
        for _ in range(4)
    ]
    expected_cache = [array.copy() for array in cache]
    logits = cp.zeros((16, 10), dtype=cp.float16)
    keep = np.array([1, 3, 4, 7])
    frames_host = np.array([5, 2, 1, 4, 5, 3, 6, 2, 1, 1, 1, 1, 1, 1, 1, 1])

    _, compacted_cache, compacted_cross, compacted_logits = decoder._compact(
        rows, cache, cross, logits, keep, frames_host
    )

    assert compacted_logits.shape == (4, 10)
    for compacted, original in zip(compacted_cross, cross, strict=True):
        cp.testing.assert_array_equal(compacted, original[keep, :, :5])
    for compacted, original in zip(compacted_cache, expected_cache, strict=True):
        cp.testing.assert_array_equal(compacted, original[keep])
    assert decoder.staged[0].size >= 4 * 2 * 5 * 4
