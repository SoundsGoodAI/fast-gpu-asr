#!/usr/bin/env python3
# Copyright 2026 Cohere

"""Batched greedy attention encoder-decoder (AED) decoding with TensorRT and CuPy."""

from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import cupy as cp
import numpy as np
import tensorrt as trt

from ..utils import ASRInferenceError, get_engine
from .gpu_kernels import AED_ADVANCE_MODULE, AED_GATHER_CROSS_KERNEL

# Steps per CUDA graph replay; end-of-sequence is checked on the host after each.
STEPS_PER_GRAPH = 8
# Once no input is left and at most this fraction of the rows is unfinished,
# they are gathered into a smaller batch so a few long outputs do not keep the
# whole batch decoding.
COMPACT_FRACTION = 0.25

# Threads per block of the advance kernel; its shared reduction buffers hold 256.
ADVANCE_THREADS = 256
GATHER_CROSS_THREADS = 256
_ADVANCE_KERNELS = {
    cp.dtype("bfloat16"): "advance<__nv_bfloat16>",
    cp.dtype(cp.float16): "advance<__half>",
}


def _dtype(engine: trt.ICudaEngine, name: str) -> cp.dtype:
    trt_dtype = engine.get_tensor_dtype(name)
    return (
        cp.dtype("bfloat16")
        if trt_dtype == trt.bfloat16
        else cp.dtype(trt.nptype(trt_dtype))
    )


class _Rows:
    """Per-row decoding state on the GPU (time-major token history)."""

    def __init__(self, batch: int, max_positions: int) -> None:
        self.history = cp.empty((max_positions + 1, batch), dtype=cp.int32)
        # TensorRT evaluates every row, including finished/unassigned rows, so
        # even inactive input IDs must be valid embedding indices on first use.
        self.current = cp.zeros((1, batch), dtype=cp.int32)
        self.positions = cp.zeros(batch, dtype=cp.int64)
        self.finished = cp.ones(batch, dtype=cp.int32)
        self.encoder_lengths = cp.zeros(batch, dtype=cp.int32)

    def start(
        self, rows: cp.ndarray, encoder_lengths: cp.ndarray, prompt: cp.ndarray
    ) -> None:
        """Reset ``rows`` to the first position of the ``(length, 1)`` prompt."""

        self.history[: prompt.shape[0], rows] = prompt
        self.current[0, rows] = prompt[0, 0]
        self.positions[rows] = 0
        self.finished[rows] = 0
        self.encoder_lengths[rows] = encoder_lengths

    def take(self, keep: cp.ndarray) -> "_Rows":
        """Rows ``keep`` as a new, smaller state."""

        rows = _Rows.__new__(_Rows)
        rows.history, rows.current = self.history[:, keep], self.current[:, keep]
        rows.positions, rows.finished = self.positions[keep], self.finished[keep]
        rows.encoder_lengths = self.encoder_lengths[keep]
        return rows


class _State(NamedTuple):
    """Full-batch rows, self-attention caches, cross-K/V slots and logits."""

    rows: _Rows
    cache: list[cp.ndarray]
    cross: list[cp.ndarray]
    logits: cp.ndarray


class AEDGreedyDecoder:
    """Greedy decoding with a cross-K/V engine and a KV-cached decoder step engine.

    The step engine decodes one token per row; prompts are fed one token per
    step and every row has its own position. Decoding is continuous: when rows
    finish, they are refilled with the next utterances, so long outputs do not
    stall a batch. The step engine with the largest self-attention cache
    capacity is used (the decode attention plugins read only valid positions,
    so their cost does not depend on the capacity). Once the input is exhausted
    and few rows remain unfinished, they continue as a smaller batch.
    """

    def __init__(
        self,
        cross_kv_path: Path,
        decoder_paths: dict[int, Path],
        n_layers: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        max_positions: int,
        eos_id: int,
        device: cp.cuda.Device,
        stream: cp.cuda.Stream,
        use_graphs: bool = True,
    ) -> None:
        """Load the cross-K/V and decoder step engines.

        Parameters
        ----------
        cross_kv_path : Path
            Cross-attention K/V projection engine.
        decoder_paths : dict[int, Path]
            Decoder step engines by self-attention cache capacity.
        n_layers, n_heads, n_kv_heads, head_dim : int
            Decoder dimensions.
        max_positions : int
            Decoder positions including the prompt.
        eos_id : int
            End-of-sequence token ID.
        device : cupy.cuda.Device
            CUDA device of the engines.
        stream : cupy.cuda.Stream
            Stream on which all work is enqueued.
        use_graphs : bool, default=True
            Replay the decoding steps as CUDA graphs.

        Raises
        ------
        ASRInferenceError
            The largest cache capacity is below ``max_positions`` or TensorRT
            cannot create an execution context.
        """

        self.device, self.stream = device, stream
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.max_positions, self.eos_id = max_positions, eos_id
        self.use_graphs = use_graphs
        self.capacity = max(decoder_paths)
        if self.capacity < max_positions:
            raise ASRInferenceError(
                f"The largest decoder cache capacity {self.capacity} is below "
                f"max_positions {max_positions}."
            )
        with self.device:
            self.cross_kv_engine = get_engine(cross_kv_path)
            self.cross_kv = self.cross_kv_engine.create_execution_context()
            self.decoder_engine = get_engine(decoder_paths[self.capacity])
            self.decoder = self.decoder_engine.create_execution_context()
            self.compact_decoder = self.decoder_engine.create_execution_context()
            if (
                self.cross_kv is None
                or self.decoder is None
                or self.compact_decoder is None
            ):
                raise ASRInferenceError(
                    "TensorRT could not create the AED decoder contexts."
                )
            self.dtype = _dtype(self.cross_kv_engine, "cross_keys_0")
            self.advance = AED_ADVANCE_MODULE.get_function(_ADVANCE_KERNELS[self.dtype])
            self.cross_names = [
                f"cross_{kind}_{i}"
                for i in range(n_layers)
                for kind in ("keys", "values")
            ]
            self.self_names = [
                f"self_{kind}_{i}"
                for i in range(n_layers)
                for kind in ("keys", "values")
            ]
            self.vocab_size = self.decoder_engine.get_tensor_shape("logits")[1]
            self.capacity_batch = self.decoder_engine.get_tensor_profile_shape(
                "input_ids", 0
            )[2][1]
            self.max_frames = self.cross_kv_engine.get_tensor_profile_shape(
                "encoder_output", 0
            )[2][1]
            self.staged: list[cp.ndarray] = []
            # Full-batch state and its step graphs (by prompt length), reused by
            # every call so replays need no recapture.
            self.state: _State | None = None
            self.warm = False
            self.graphs: dict[int, cp.cuda.Graph] = {}
            self.compaction_cache = None

    def _set(
        self,
        context: trt.IExecutionContext,
        name: str,
        array: cp.ndarray,
        is_input: bool,
    ) -> None:
        if is_input and not context.set_input_shape(name, array.shape):
            raise ASRInferenceError(f"TensorRT rejected {name} shape {array.shape}.")
        if not context.set_tensor_address(name, array.data.ptr):
            raise ASRInferenceError(f"TensorRT rejected the {name} address.")

    def _staging(self, size: int) -> list[cp.ndarray]:
        """Reusable per-layer cross-K/V buffers of at least ``size`` elements."""

        if not self.staged or self.staged[0].size < size:
            if self.staged:
                # The old contents have been copied out before the buffers
                # grow. Drain those copies, then release the old pool blocks
                # before allocating larger buffers (otherwise growth briefly
                # requires both full sets of cross-K/V buffers).
                self.stream.synchronize()
                self.staged = []
                cp.get_default_memory_pool().free_all_blocks()
            self.staged = [
                cp.empty(size, dtype=self.dtype) for _ in range(2 * self.n_layers)
            ]
        return self.staged

    def _stage(self, encoder_output: cp.ndarray) -> list[cp.ndarray]:
        """Cross-attention K/V of one encoder batch, in reusable buffers."""

        batch, frames, _ = encoder_output.shape
        size = batch * self.n_heads * frames * self.head_dim
        shape = (batch, self.n_heads, frames, self.head_dim)
        staged = [buffer[:size].reshape(shape) for buffer in self._staging(size)]
        self._set(self.cross_kv, "encoder_output", encoder_output, True)
        for name, array in zip(self.cross_names, staged, strict=True):
            self._set(self.cross_kv, name, array, False)
        if not self.cross_kv.execute_async_v3(self.stream.ptr):
            raise ASRInferenceError("TensorRT cross-K/V execution failed.")
        return staged

    def _allocate(self) -> _State:
        batch = self.capacity_batch
        cache = [
            cp.empty((batch, self.n_kv_heads, self.capacity, self.head_dim), self.dtype)
            for _ in self.self_names
        ]
        # Frames past a row's encoder length are never read.
        cross = [
            cp.empty((batch, self.n_heads, self.max_frames, self.head_dim), self.dtype)
            for _ in self.cross_names
        ]
        logits = cp.empty((batch, self.vocab_size), dtype=self.dtype)
        return _State(_Rows(batch, self.max_positions), cache, cross, logits)

    def _bind(
        self,
        context: trt.IExecutionContext,
        rows: _Rows,
        cache: list[cp.ndarray],
        cross: list[cp.ndarray],
        logits: cp.ndarray,
    ) -> None:
        for name, array in zip(self.self_names, cache, strict=True):
            self._set(context, name, array, True)
            self._set(context, f"updated_{name}", array, False)
        for name, array in zip(self.cross_names, cross, strict=True):
            self._set(context, name, array, True)
        self._set(context, "encoder_lengths", rows.encoder_lengths, True)
        self._set(context, "input_ids", rows.current, True)
        self._set(context, "write_indices", rows.positions, True)
        self._set(context, "logits", logits, False)

    def _steps(
        self,
        context: trt.IExecutionContext,
        rows: _Rows,
        logits: cp.ndarray,
        prompt_length: int,
    ) -> None:
        batch = rows.positions.shape[0]
        for _ in range(STEPS_PER_GRAPH):
            if not context.execute_async_v3(self.stream.ptr):
                raise ASRInferenceError("TensorRT decoder step failed.")
            self.advance(
                (batch,),
                (ADVANCE_THREADS,),
                (logits, np.int32(logits.shape[1]), np.int32(prompt_length))
                + (np.int32(batch), np.int32(self.eos_id))
                + (np.int64(self.max_positions - 1), rows.positions, rows.current)
                + (rows.history, rows.finished),
                stream=self.stream,
            )

    def _compact(
        self,
        rows: _Rows,
        cache: list[cp.ndarray],
        cross: list[cp.ndarray],
        logits: cp.ndarray,
        keep: np.ndarray,
        frames_host: np.ndarray,
    ) -> tuple[_Rows, list[cp.ndarray], list[cp.ndarray], cp.ndarray]:
        """Gather the rows ``keep`` into a smaller batch and bind it."""

        remaining = len(keep)
        keep_gpu = cp.asarray(keep, dtype=cp.int32)
        rows = rows.take(keep_gpu)
        if self.compaction_cache is None:
            self.compaction_cache = cp.empty(
                (
                    max(1, int(self.capacity_batch * COMPACT_FRACTION)),
                    self.n_kv_heads,
                    self.capacity,
                    self.head_dim,
                ),
                dtype=self.dtype,
            )
        # Compact in place via one reusable KV scratch buffer; allocating a
        # per-layer gather peaks at an extra GiB for a 1024-row decoder.
        shape = (remaining, self.n_kv_heads, self.capacity, self.head_dim)
        scratch = self.compaction_cache.ravel()[: int(np.prod(shape))].reshape(shape)
        compacted_cache = []
        for array in cache:
            cp.take(array, keep_gpu, axis=0, out=scratch)
            array[:remaining] = scratch
            compacted_cache.append(array[:remaining])
        frames = max(int(frames_host[keep].max()), 1)
        # The encoder-batch staging buffers are no longer needed after
        # exhaustion; reuse them for contiguous compacted cross-K/V instead of
        # allocating another full batch. The remaining rows can outnumber the
        # largest staged encoder batch (e.g. a call of only tail batches), so
        # the buffers grow when needed.
        shape = (remaining, self.n_heads, frames, self.head_dim)
        total = int(np.prod(shape))
        staging = self._staging(total)
        compacted_cross = []
        for index, array in enumerate(cross):
            scratch = staging[index][:total].reshape(shape)
            AED_GATHER_CROSS_KERNEL(
                (-(-total // GATHER_CROSS_THREADS),),
                (GATHER_CROSS_THREADS,),
                (
                    array,
                    scratch,
                    keep_gpu,
                    np.int32(self.n_heads),
                    np.int32(array.shape[2]),
                    np.int32(frames),
                    np.int32(self.head_dim),
                    np.int64(total),
                ),
                stream=self.stream,
            )
            compacted_cross.append(scratch)
        logits = logits[:remaining]
        self._bind(self.compact_decoder, rows, compacted_cache, compacted_cross, logits)
        return rows, compacted_cache, compacted_cross, logits

    def _collect_finished(
        self,
        rows: _Rows,
        owners: np.ndarray,
        prompt_length: int,
        outputs: list[list[int]],
    ) -> None:
        """Move the tokens of finished rows to ``outputs`` and free the rows."""

        done = np.flatnonzero((cp.asnumpy(rows.finished) != 0) & (owners >= 0))
        if len(done):
            done_gpu = cp.asarray(done)
            ends = cp.asnumpy(rows.positions[done_gpu]) + 1
            tokens = cp.asnumpy(rows.history[:, done_gpu]).T
            for owner, row, end in zip(owners[done], tokens, ends, strict=True):
                row = row[prompt_length:end].tolist()
                outputs[owner] = (
                    row[: row.index(self.eos_id)] if self.eos_id in row else row
                )
            owners[done] = -1

    def decode_batches(
        self,
        batches: Iterator[tuple[cp.ndarray, cp.ndarray]],
        prompt_ids: list[int],
    ) -> list[list[int]]:
        """Greedy-decode a stream of encoder batches with continuous batching.

        ``batches`` yields ``(encoder_output, encoder_lengths)`` on the decoder
        stream, at most the engine batch size each; the next batch is requested
        only after the previous one has been consumed, so it may reuse its
        buffers. Returns the tokens after the prompt for every input row, in
        order, without EOS.
        """

        prompt_length = len(prompt_ids)
        outputs: list[list[int]] = []
        with self.device, self.stream:
            if self.state is None:
                self.state = self._allocate()
                self._bind(self.decoder, *self.state)
            rows, cache, cross, logits = self.state
            batch = logits.shape[0]
            rows.finished.fill(1)
            prompt = cp.asarray(np.asarray(prompt_ids, dtype=np.int32)[:, None])
            owners, frames_host = np.full(batch, -1), np.zeros(batch, dtype=np.int64)
            staged, staged_lengths, next_row, base = None, None, 0, 0
            exhausted, compacted = False, False
            context = self.decoder
            warm = self.warm
            graph = self.graphs.get(prompt_length) if self.use_graphs else None
            while True:
                free = np.flatnonzero(owners < 0)
                while len(free) and not exhausted:
                    if staged is None or next_row == staged[0].shape[0]:
                        item = next(batches, None)
                        if item is None:
                            # Drop the last batch's views so that compaction
                            # can release the staging buffers if it grows them.
                            exhausted, staged = True, None
                            break
                        base += 0 if staged is None else staged[0].shape[0]
                        # Drop the views of the previous batch's buffers so that
                        # staging can release them when it grows.
                        staged = None
                        staged = self._stage(item[0])
                        staged_lengths = item[1].copy()
                        staged_frames = cp.asnumpy(staged_lengths)
                        next_row = 0
                        outputs += [[] for _ in range(staged[0].shape[0])]
                    count = min(len(free), staged[0].shape[0] - next_row)
                    slots, free = free[:count], free[count:]
                    sources = cp.arange(next_row, next_row + count)
                    targets = cp.asarray(slots)
                    frames = staged[0].shape[2]
                    for target, source in zip(cross, staged, strict=True):
                        target[targets, :, :frames] = source[sources]
                    rows.start(targets, staged_lengths[sources], prompt)
                    owners[slots] = base + np.arange(next_row, next_row + count)
                    frames_host[slots] = staged_frames[next_row : next_row + count]
                    next_row += count
                active = owners >= 0
                remaining = int(active.sum())
                if remaining == 0:
                    break
                if (
                    exhausted
                    and not compacted
                    and 0 < remaining <= batch * COMPACT_FRACTION
                ):
                    keep = np.flatnonzero(active)
                    rows, cache, cross, logits = self._compact(
                        rows, cache, cross, logits, keep, frames_host
                    )
                    owners, frames_host = owners[keep], frames_host[keep]
                    batch = remaining
                    context = self.compact_decoder
                    graph, compacted, warm = None, True, False
                if graph is not None:
                    graph.launch(self.stream)
                elif not self.use_graphs or not warm:
                    # The first steps after a shape change run uncaptured
                    # (TensorRT setup).
                    self._steps(context, rows, logits, prompt_length)
                    warm = True
                    if not compacted:
                        self.warm = True
                else:
                    # Replays reuse the bound buffers: one capture per binding.
                    self.stream.begin_capture()
                    self._steps(context, rows, logits, prompt_length)
                    graph = self.stream.end_capture()
                    graph.launch(self.stream)
                    if not compacted:
                        self.graphs[prompt_length] = graph
                self._collect_finished(rows, owners, prompt_length, outputs)
        return outputs
