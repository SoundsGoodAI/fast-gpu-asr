#!/usr/bin/env python3
# Copyright 2026 Cohere

"""Tests for Cohere ASR runtime helpers, warmup, chunk joining, and AED graphs."""

import weakref
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import cupy as cp
import numpy as np
import pytest
from cuda.bindings.runtime import cudaError_t, cudaStreamCaptureStatus
from omegaconf import OmegaConf
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

import fast_gpu_asr.cohere_asr as cohere_asr_module
from fast_gpu_asr.cohere_asr import CohereASR, is_chinese_or_japanese, split_long_audio
from fast_gpu_asr.constants import (
    COHERE_TOKENIZER_FILE,
    MODEL_CONFIG_FILE,
    MODEL_TYPE_COHERE,
)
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
        ("ｶﾀｶﾅ", True),
        ("ﾊﾝｶｸｶﾀｶﾅ", True),
        ("hello world", False),
        ("Hello 世界", False),
        ("", False),
    ),
)
def test_is_chinese_or_japanese(text: str, expected: bool) -> None:
    assert is_chinese_or_japanese(text) is expected


def test_auto_language_joins_halfwidth_katakana_chunks_without_spaces() -> None:
    asr = CohereASR.__new__(CohereASR)
    asr.config = OmegaConf.create(
        {
            "model_samplerate": SAMPLE_RATE,
            "prompt": {
                "prefix_ids": [0, 1, 2, 3],
                "transcript_mode_ids": {"verbatim": 4},
                "default_transcript_mode": "verbatim",
                "language_ids": {"auto": 5, "en": 6},
            },
            "long_audio": {
                "max_audio_clip_s": 1.0,
                "overlap_chunk_second": 0.25,
                "min_energy_window_samples": 160,
            },
        }
    )
    asr.call_lock = Lock()
    asr.device = nullcontext()
    asr.stream = nullcontext()
    long_audio = np.zeros(round(1.5 * SAMPLE_RATE), dtype=np.float32)

    asr.transcribe_chunks = lambda chunks, prompt_ids: ["ｶﾀ", "ｶﾅ"]
    assert asr([long_audio], language="auto") == ["ｶﾀｶﾅ"]

    asr.transcribe_chunks = lambda chunks, prompt_ids: ["hello", "world"]
    assert asr([long_audio], language="auto") == ["hello world"]


@pytest.mark.parametrize(
    ("enc_range", "tail_range", "expected_samples"),
    (
        ((1600, 560000), None, 16000),
        ((1600, 8000), None, 8000),
        ((32000, 560000), None, 32000),
        ((1600, 560000), (24000, 48000), 24000),
    ),
)
def test_init_clamps_warmup_duration_and_syncs_on_model_device_and_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enc_range: tuple[int, int],
    tail_range: tuple[int, int] | None,
    expected_samples: int,
) -> None:
    events: list[tuple[str, object]] = []
    active_device = [0]
    active_stream = [None]

    class FakeDevice:
        def __init__(self, device_id: int) -> None:
            self.id = device_id
            self._prev = 0

        def __enter__(self) -> "FakeDevice":
            self._prev = active_device[0]
            active_device[0] = self.id
            return self

        def __exit__(self, *args: object) -> None:
            active_device[0] = self._prev

    class FakeStream:
        def __init__(self, **kwargs: object) -> None:
            self._prev = None

        def __enter__(self) -> "FakeStream":
            self._prev = active_stream[0]
            active_stream[0] = self
            return self

        def __exit__(self, *args: object) -> None:
            active_stream[0] = self._prev

        def synchronize(self) -> None:
            events.append(("stream_sync", active_device[0]))

    class FakePool:
        def free_all_blocks(self) -> None:
            events.append(("free_all_blocks", active_device[0]))

    class FakeRuntime:
        @staticmethod
        def deviceSynchronize() -> None:
            events.append(("device_sync", active_device[0]))

    class FakeCuPy:
        cuda = SimpleNamespace(
            Device=FakeDevice, Stream=FakeStream, runtime=FakeRuntime
        )

        @staticmethod
        def get_default_memory_pool() -> FakePool:
            events.append(("get_pool", active_device[0]))
            return FakePool()

    class FakeEncoder:
        def __init__(self, path: Path, *args: object, **kwargs: object) -> None:
            is_tail = path.name.endswith("tail.trt")
            lo, hi = tail_range if is_tail and tail_range is not None else enc_range
            self.batch_size = 2 if is_tail else 4
            self.min_samples = lo
            self.max_samples = hi

    class FakeDecoder:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

    model_dir = tmp_path / "bundle"
    model_dir.mkdir()
    OmegaConf.save(
        OmegaConf.create(
            {
                "model_type": MODEL_TYPE_COHERE,
                "model_samplerate": SAMPLE_RATE,
                "eos_id": 6,
                "prompt": {
                    "prefix_ids": [0, 1, 2, 3],
                    "transcript_mode_ids": {"verbatim": 4},
                    "default_transcript_mode": "verbatim",
                    "language_ids": {"en": 5},
                },
                "decoder_params": {
                    "n_layers": 1,
                    "n_heads": 2,
                    "n_kv_heads": 1,
                    "head_dim": 8,
                    "max_positions": 16,
                    "cache_capacities": [16],
                },
            }
        ),
        model_dir / MODEL_CONFIG_FILE,
    )
    Tokenizer(WordLevel({"▁": 0}, unk_token="▁")).save(
        str(model_dir / COHERE_TOKENIZER_FILE)
    )
    if tail_range is not None:
        (model_dir / "cohere_encoder_tail.trt").write_bytes(b"")

    warmup_lengths: list[int] = []

    def fake_transcribe_chunks(
        self: CohereASR, audios: list[np.ndarray], prompt_ids: list[int]
    ) -> list[str]:
        events.append(
            ("transcribe", (active_device[0], active_stream[0] is self.stream))
        )
        warmup_lengths.extend(len(audio) for audio in audios)
        return [""] * len(audios)

    monkeypatch.setattr(cohere_asr_module, "cp", FakeCuPy)
    monkeypatch.setattr(cohere_asr_module, "load_tensorrt_plugins", lambda: None)
    monkeypatch.setattr(cohere_asr_module, "Encoder", FakeEncoder)
    monkeypatch.setattr(cohere_asr_module, "AEDGreedyDecoder", FakeDecoder)
    monkeypatch.setattr(CohereASR, "transcribe_chunks", fake_transcribe_chunks)

    CohereASR(model_dir, device_id=1)

    expected_clips = 4 + (2 if tail_range is not None else 0)
    assert warmup_lengths == [expected_samples] * expected_clips
    assert events == [
        ("get_pool", 1),
        ("transcribe", (1, True)),
        ("stream_sync", 1),
        ("free_all_blocks", 1),
    ]


@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("runtime_oom", [False, True])
def test_oom_releases_buffers_before_retry(
    monkeypatch: pytest.MonkeyPatch, tail: bool, runtime_oom: bool
) -> None:
    asr = CohereASR.__new__(CohereASR)
    asr.decoder, _ = _make_fake_aed_decoder(monkeypatch, use_graphs=True)
    asr.stream = asr.decoder.stream
    monkeypatch.setattr(asr.stream, "synchronize", Mock())
    asr.batch_size = asr.decoder.capacity_batch
    encoded = _encode_specs([(5, 10, 3)], 1)
    asr.encoder = Mock(return_value=encoded)
    asr.tail_encoder = Mock(batch_size=1, return_value=encoded) if tail else None
    encoders = [asr.encoder, asr.tail_encoder] if tail else [asr.encoder]
    for encoder in encoders:
        encoder.cuda_graph = object()
        encoder.cuda_graph_shape = (16, 32000)
        encoder.audio = encoder.audio_host = encoder.encoder_output = object()
        encoder.context_memory, encoder.context_memory_size = object(), 1024
    error = (
        cp.cuda.runtime.CUDARuntimeError(cudaError_t.cudaErrorMemoryAllocation)
        if runtime_oom
        else cp.cuda.memory.OutOfMemoryError(2, 1, 1)
    )
    refs = []

    def fail_after_staging(stream_ptr):
        assert asr.decoder.staged
        # The caller keeps the exception, so this frame would retain the buffer.
        buffer = np.zeros(8)
        refs.append(weakref.ref(buffer))
        raise error

    asr.tokenizer = Mock()
    asr.tokenizer.decode_batch.return_value = ["ok"]
    with monkeypatch.context() as patch:
        patch.setattr(asr.decoder.cross_kv, "execute_async_v3", fail_after_staging)
        with pytest.raises(type(error)) as caught:
            asr.transcribe_chunks([noise(2)], [1])
    assert caught.value is error
    (asr.tail_encoder if tail else asr.encoder).assert_called_once()
    asr.stream.synchronize.assert_called_once_with()
    assert refs[0]() is None
    assert not asr.decoder.staged
    for encoder in encoders:
        assert encoder.cuda_graph is None and encoder.cuda_graph_shape is None
        assert encoder.audio is None and encoder.audio_host is None
        assert encoder.encoder_output is None
        assert encoder.context_memory is None and encoder.context_memory_size == 0
    assert asr.transcribe_chunks([noise(1)], [1]) == ["ok"]
    (tokens,) = asr.tokenizer.decode_batch.call_args.args[0]
    assert len(tokens) == 10
    assert asr.decoder.staged


@pytest.mark.parametrize("invalidated", [False, True])
def test_oom_during_compact_capture_allows_retry(
    monkeypatch: pytest.MonkeyPatch, invalidated: bool
) -> None:
    asr = CohereASR.__new__(CohereASR)
    decoder, _ = _make_fake_aed_decoder(monkeypatch, use_graphs=True)
    asr.decoder = decoder
    asr.stream = decoder.stream
    asr.batch_size = decoder.capacity_batch
    asr.encoder = Mock(return_value=_encode_specs([(5, 10, 3)], 1))
    asr.tail_encoder = None
    asr.tokenizer = Mock()
    asr.tokenizer.decode_batch.return_value = ["ok"]
    error = cp.cuda.memory.OutOfMemoryError(2, 1, 1)
    execute = decoder.compact_decoder.execute_async_v3

    def fail_during_capture(stream_ptr: int) -> bool:
        if asr.stream.capturing:
            assert decoder.compaction_cache is not None
            asr.stream.invalidated = invalidated
            raise error
        return execute(stream_ptr)

    def discard_capture(ptr: int) -> object:
        assert ptr == asr.stream.ptr
        graph = asr.stream.end_capture()
        if asr.stream.invalidated:
            asr.stream.invalidated = False
            raise cp.cuda.runtime.CUDARuntimeError(
                cudaError_t.cudaErrorStreamCaptureInvalidated
            )
        return graph

    destroy = Mock()
    with monkeypatch.context() as patch:
        patch.setattr(decoder.compact_decoder, "execute_async_v3", fail_during_capture)
        patch.setattr(cp.cuda.runtime, "streamEndCapture", discard_capture)
        patch.setattr(cp.cuda.runtime, "graphDestroy", destroy)
        with pytest.raises(type(error)) as caught:
            asr.transcribe_chunks([noise(1)], [1])

    assert caught.value is error
    if invalidated:
        destroy.assert_not_called()
    else:
        destroy.assert_called_once()
    assert not asr.stream.capturing
    assert not decoder.staged
    assert decoder.compaction_cache is None
    assert asr.transcribe_chunks([noise(1)], [1]) == ["ok"]
    assert decoder.compaction_cache is not None
    (tokens,) = asr.tokenizer.decode_batch.call_args.args[0]
    assert len(tokens) == 10


def test_oom_cleanup_failure_preserves_error_and_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asr = CohereASR.__new__(CohereASR)
    asr.decoder, _ = _make_fake_aed_decoder(monkeypatch, use_graphs=True)
    asr.stream = asr.decoder.stream
    asr.encoder, asr.tail_encoder = Mock(), None
    scratch = asr.decoder.compaction_cache = object()
    error = cp.cuda.memory.OutOfMemoryError(2, 1, 1)
    monkeypatch.setattr(asr.decoder, "decode_batches", Mock(side_effect=error))
    monkeypatch.setattr(
        asr.stream, "synchronize", Mock(side_effect=RuntimeError("busy"))
    )

    with pytest.raises(type(error)) as caught:
        asr.transcribe_chunks([noise(1)], [1])

    assert caught.value is error
    assert "busy" in error.__notes__[0]
    assert asr.decoder.compaction_cache is scratch


def test_non_oom_cuda_error_propagates_without_cleanup() -> None:
    asr = CohereASR.__new__(CohereASR)
    asr.stream = Mock()
    asr.decoder = Mock()
    error = cp.cuda.runtime.CUDARuntimeError(cudaError_t.cudaErrorInvalidValue)
    asr.decoder.decode_batches.side_effect = error
    with pytest.raises(cp.cuda.runtime.CUDARuntimeError) as caught:
        asr.transcribe_chunks([noise(1)], [1])
    assert caught.value is error
    asr.stream.synchronize.assert_not_called()


def _make_fake_aed_decoder(
    monkeypatch: pytest.MonkeyPatch,
    *,
    use_graphs: bool,
    capacity_batch: int = 8,
    max_frames: int = 6,
    max_positions: int = 48,
    vocab_size: int = 32,
    eos_id: int = 31,
) -> tuple[aed_decoder.AEDGreedyDecoder, list[dict[str, object]]]:
    """Build an ``AEDGreedyDecoder`` backed by NumPy arrays and strict graph checks."""

    registry: dict[int, object] = {}

    def unwrap(index: object) -> object:
        if isinstance(index, FakeArray):
            return index.values
        if isinstance(index, tuple):
            return tuple(unwrap(part) for part in index)
        return index

    class FakeArray:
        def __init__(self, values: object) -> None:
            self.values = np.asarray(values)
            self.data = SimpleNamespace(ptr=self.values.ctypes.data)
            registry[self.data.ptr] = self

        @property
        def shape(self) -> tuple[int, ...]:
            return self.values.shape

        @property
        def size(self) -> int:
            return self.values.size

        @property
        def dtype(self) -> np.dtype:
            return self.values.dtype

        def ravel(self) -> "FakeArray":
            return FakeArray(self.values.ravel())

        def reshape(self, shape: tuple[int, ...]) -> "FakeArray":
            return FakeArray(self.values.reshape(shape))

        def fill(self, value: object) -> None:
            self.values.fill(value)

        def copy(self) -> "FakeArray":
            return FakeArray(self.values.copy())

        def __getitem__(self, key: object) -> "FakeArray":
            return FakeArray(self.values[unwrap(key)])

        def __setitem__(self, key: object, value: object) -> None:
            self.values[unwrap(key)] = (
                value.values if isinstance(value, FakeArray) else value
            )

    class FakeGraph:
        def __init__(self, ops: list[object]) -> None:
            self.ops = ops

        def launch(self, stream: object) -> None:
            for op in self.ops:
                op()

    class FakeStream:
        def __init__(self) -> None:
            self.ptr = 1
            self.capturing = False
            self.invalidated = False
            self.captured_ops: list[object] = []

        def __enter__(self) -> "FakeStream":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def synchronize(self) -> None:
            assert not self.capturing

        def capture_status(
            self, ptr: int
        ) -> tuple[cudaError_t, cudaStreamCaptureStatus]:
            assert ptr == self.ptr
            status = cudaStreamCaptureStatus.cudaStreamCaptureStatusNone
            if self.capturing and self.invalidated:
                status = cudaStreamCaptureStatus.cudaStreamCaptureStatusInvalidated
            elif self.capturing:
                status = cudaStreamCaptureStatus.cudaStreamCaptureStatusActive
            return cudaError_t.cudaSuccess, status

        def begin_capture(self) -> None:
            assert not self.capturing
            self.capturing = True
            self.captured_ops = []

        def end_capture(self) -> FakeGraph:
            assert self.capturing
            self.capturing = False
            return FakeGraph(list(self.captured_ops))

    class FakePool:
        def free_all_blocks(self) -> None:
            pass

    class FakeCuPy:
        int32 = np.int32
        int64 = np.int64
        float32 = np.float32
        dtype = np.dtype

        @staticmethod
        def empty(shape: object, dtype: object = np.float32) -> FakeArray:
            return FakeArray(np.zeros(shape, dtype=dtype))

        @staticmethod
        def zeros(shape: object, dtype: object = np.float32) -> FakeArray:
            return FakeArray(np.zeros(shape, dtype=dtype))

        @staticmethod
        def ones(shape: object, dtype: object = np.float32) -> FakeArray:
            return FakeArray(np.ones(shape, dtype=dtype))

        @staticmethod
        def asarray(value: object, dtype: object = None) -> FakeArray:
            arr = value.values if isinstance(value, FakeArray) else value
            return FakeArray(np.asarray(arr, dtype=dtype))

        @staticmethod
        def asnumpy(value: object) -> np.ndarray:
            return np.asarray(value.values if isinstance(value, FakeArray) else value)

        @staticmethod
        def arange(*args: object, **kwargs: object) -> FakeArray:
            return FakeArray(np.arange(*args, **kwargs))

        @staticmethod
        def take(
            array: FakeArray,
            indices: FakeArray,
            axis: int = 0,
            out: FakeArray | None = None,
        ) -> FakeArray:
            result = np.take(
                array.values,
                indices.values,
                axis=axis,
                out=out.values if out is not None else None,
            )
            return out if out is not None else FakeArray(result)

        @staticmethod
        def get_default_memory_pool() -> FakePool:
            return FakePool()

    stream = FakeStream()
    monkeypatch.setattr(
        cohere_asr_module.runtime, "cudaStreamIsCapturing", stream.capture_status
    )
    context_log: list[dict[str, object]] = []

    class FakeContext:
        def __init__(self, role: str) -> None:
            self.role = role
            self.shapes: dict[str, tuple[int, ...]] = {}
            self.ptrs: dict[str, int] = {}
            self.bindings: dict[str, FakeArray] = {}
            self.version = 0
            self.warm_version: int | None = None
            self.bind_count = 0

        def set_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
            if self.shapes.get(name) != shape:
                self.shapes[name] = shape
                self.version += 1
            return True

        def set_tensor_address(self, name: str, ptr: int) -> bool:
            if name == "logits":
                self.bind_count += 1
            if self.ptrs.get(name) != ptr:
                self.ptrs[name] = ptr
                self.version += 1
            self.bindings[name] = registry[ptr]
            return True

        def _run_cross_kv(self, bindings: dict[str, FakeArray]) -> None:
            enc = bindings["encoder_output"].values
            batch, frames, dim = enc.shape
            # Broadcast utterance metadata (sig, target_len) into cross K/V.
            bindings["cross_keys_0"].values[:] = enc[:, None, :, :4]
            bindings["cross_values_0"].values[:] = enc[:, None, :, :4]

        def _run_decoder(
            self,
            bindings: dict[str, FakeArray],
            shapes: dict[str, tuple[int, ...]],
        ) -> None:
            input_ids = bindings["input_ids"].values
            write_indices = bindings["write_indices"].values
            encoder_lengths = bindings["encoder_lengths"].values
            cross_k = bindings["cross_keys_0"].values
            self_k = bindings["self_keys_0"].values
            logits = bindings["logits"].values
            batch = shapes["write_indices"][0]
            logits.fill(-10.0)
            for row in range(batch):
                pos = int(write_indices[row])
                assert 0 <= pos < max_positions
                frames = int(encoder_lengths[row])
                sig = int(round(float(cross_k[row, 0, 0, 0])))
                target_len = int(round(float(cross_k[row, 0, 0, 1])))
                prompt_len = int(round(float(cross_k[row, 0, 0, 2])))
                tok = int(input_ids[0, row])
                # Record and check KV cache continuity across compaction.
                self_k[row, 0, pos, 0] = float(tok + 1)
                cache_sum = int(round(float(self_k[row, 0, : pos + 1, 0].sum())))
                gen_idx = pos - (prompt_len - 1)
                if gen_idx == target_len:
                    next_tok = eos_id
                else:
                    next_tok = 1 + (
                        (sig * 7 + max(gen_idx, 0) * 3 + frames + tok + cache_sum)
                        % (vocab_size - 2)
                    )
                logits[row, next_tok] = 10.0

        def execute_async_v3(self, stream_ptr: int) -> bool:
            if self.role == "cross_kv":
                self._run_cross_kv(self.bindings)
                return True
            if stream.capturing:
                # TensorRT requires an uncaptured execution after every shape
                # or binding change before capturing a CUDA graph.
                assert self.warm_version == self.version, (
                    f"{self.role} captured without uncaptured warmup after rebind"
                )
                captured_version = self.version
                captured_bindings = dict(self.bindings)
                captured_shapes = dict(self.shapes)

                def replay() -> None:
                    assert self.version == captured_version, (
                        f"{self.role} graph replayed after context was rebound"
                    )
                    context_log.append(
                        {
                            "role": self.role,
                            "mode": "replay",
                            "batch": captured_shapes["write_indices"][0],
                        }
                    )
                    self._run_decoder(captured_bindings, captured_shapes)

                stream.captured_ops.append(replay)
                return True

            self.warm_version = self.version
            context_log.append(
                {
                    "role": self.role,
                    "mode": "uncaptured",
                    "batch": self.shapes["write_indices"][0],
                }
            )
            self._run_decoder(self.bindings, self.shapes)
            return True

    def fake_advance(
        grid: tuple[int, ...],
        block: tuple[int, ...],
        args: tuple[object, ...],
        stream: FakeStream,
    ) -> None:
        (
            logits,
            vocab,
            prompt_length,
            batch,
            eos,
            last_position,
            positions,
            current,
            history,
            finished,
        ) = args

        def step() -> None:
            for row in range(int(batch)):
                if finished.values[row]:
                    continue
                pos = int(positions.values[row]) + 1
                if pos >= int(prompt_length):
                    best = int(np.argmax(logits.values[row]))
                    history.values[pos, row] = best
                    finished.values[row] = int(
                        best == int(eos) or pos >= int(last_position)
                    )
                current.values[0, row] = history.values[pos, row]
                positions.values[row] = pos

        if stream.capturing:
            stream.captured_ops.append(step)
        else:
            step()

    def fake_gather_cross(
        grid: tuple[int, ...],
        block: tuple[int, ...],
        args: tuple[object, ...],
        stream: FakeStream,
    ) -> None:
        src, dst, keep, heads, input_frames, frames, dim, total = args
        dst.values[:] = src.values[keep.values, :, : int(frames), :]

    monkeypatch.setattr(aed_decoder, "cp", FakeCuPy)
    monkeypatch.setattr(aed_decoder, "AED_GATHER_CROSS_KERNEL", fake_gather_cross)

    decoder = aed_decoder.AEDGreedyDecoder.__new__(aed_decoder.AEDGreedyDecoder)
    decoder.device = nullcontext()
    decoder.stream = stream
    decoder.n_layers = 1
    decoder.n_heads = 1
    decoder.n_kv_heads = 1
    decoder.head_dim = 4
    decoder.max_positions = max_positions
    decoder.eos_id = eos_id
    decoder.use_graphs = use_graphs
    decoder.capacity = max_positions
    decoder.dtype = np.dtype(np.float32)
    decoder.cross_kv = FakeContext("cross_kv")
    decoder.decoder = FakeContext("full")
    decoder.compact_decoder = FakeContext("compact")
    decoder.advance = fake_advance
    decoder.cross_names = ["cross_keys_0", "cross_values_0"]
    decoder.self_names = ["self_keys_0", "self_values_0"]
    decoder.vocab_size = vocab_size
    decoder.capacity_batch = capacity_batch
    decoder.max_frames = max_frames
    decoder.staged = []
    decoder.state = None
    decoder.warm = False
    decoder.graphs = {}
    decoder.compaction_cache = None
    return decoder, context_log


def _encode_specs(
    specs: list[tuple[int, int, int]], prompt_length: int
) -> tuple[object, object]:
    """Encode ``(sig, target_len, frames)`` rows for the fake AED decoder."""

    max_frames = max(frames for _, _, frames in specs)
    enc = np.zeros((len(specs), max_frames, 4), dtype=np.float32)
    lengths = np.zeros(len(specs), dtype=np.int32)
    for row, (sig, target_len, frames) in enumerate(specs):
        enc[row, :, 0] = sig
        enc[row, :, 1] = target_len
        enc[row, :, 2] = prompt_length
        lengths[row] = frames
    return aed_decoder.cp.asarray(enc), aed_decoder.cp.asarray(lengths)


def test_aed_decoder_full_compact_full_matches_non_graph_and_warms_after_shape_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt_ids = [1, 2, 3, 4]
    prompt_len = len(prompt_ids)
    # Call 1: full batch (8) refills with 2 long utterances -> compacts to 2.
    call1_batches = [
        [(10 + i, 10 + (i % 4), 2 + (i % 3)) for i in range(6)],
        [(20, 12, 3), (21, 13, 4), (30, 32, 5), (31, 36, 4)],
    ]
    # Call 2: different inputs, full batch (8) -> compacts to 1 (new shape).
    call2_batches = [
        [(40 + i, 10 + (i % 3), 2 + (i % 4)) for i in range(7)] + [(99, 34, 6)]
    ]
    # Call 3: different inputs, full batch (8) -> replays cached full graph.
    call3_batches = [[(60 + i, 14 + (i % 5), 3 + (i % 3)) for i in range(8)]]

    graph_decoder, log = _make_fake_aed_decoder(monkeypatch, use_graphs=True)
    graph_outputs = [
        graph_decoder.decode_batches(
            (_encode_specs(batch, prompt_len) for batch in batches), prompt_ids
        )
        for batches in (call1_batches, call2_batches, call3_batches)
    ]

    plain_decoder, _ = _make_fake_aed_decoder(monkeypatch, use_graphs=False)
    plain_outputs = [
        plain_decoder.decode_batches(
            (_encode_specs(batch, prompt_len) for batch in batches), prompt_ids
        )
        for batches in (call1_batches, call2_batches, call3_batches)
    ]

    assert graph_outputs == plain_outputs
    assert graph_outputs[0][:8] != graph_outputs[1] != graph_outputs[2]
    assert graph_decoder.decoder.bind_count == 1
    assert graph_decoder.compact_decoder.bind_count == 2
    assert list(graph_decoder.graphs) == [prompt_len]
    # Compacted batches ran uncaptured warmup steps before replaying a graph.
    compact_events = [
        (entry["mode"], entry["batch"]) for entry in log if entry["role"] == "compact"
    ]
    assert ("uncaptured", 2) in compact_events
    assert ("replay", 2) in compact_events
    assert ("uncaptured", 1) in compact_events
    assert ("replay", 1) in compact_events


def test_aed_decoder_compact_first_call_warms_full_context_on_next_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt_ids = [1, 2, 3, 4]
    prompt_len = len(prompt_ids)
    # Call 1 has 1 row (<= 25% of 8), so it compacts before full context runs.
    call1 = [[(5, 22, 3)]]
    call2 = [[(50 + i, 18 + (i % 3), 2 + (i % 4)) for i in range(8)]]

    graph_decoder, log = _make_fake_aed_decoder(monkeypatch, use_graphs=True)
    graph_out1 = graph_decoder.decode_batches(
        (_encode_specs(batch, prompt_len) for batch in call1), prompt_ids
    )
    assert graph_decoder.warm is False
    graph_out2 = graph_decoder.decode_batches(
        (_encode_specs(batch, prompt_len) for batch in call2), prompt_ids
    )
    assert graph_decoder.warm is True

    plain_decoder, _ = _make_fake_aed_decoder(monkeypatch, use_graphs=False)
    plain_out1 = plain_decoder.decode_batches(
        (_encode_specs(batch, prompt_len) for batch in call1), prompt_ids
    )
    plain_out2 = plain_decoder.decode_batches(
        (_encode_specs(batch, prompt_len) for batch in call2), prompt_ids
    )

    assert graph_out1 == plain_out1
    assert graph_out2 == plain_out2
    full_modes = [entry["mode"] for entry in log if entry["role"] == "full"]
    assert full_modes[0] == "uncaptured"
    assert "replay" in full_modes
