#!/usr/bin/env python3
# Copyright 2026 Cohere

"""Batched offline TensorRT pipeline for Cohere ASR (``cohere_asr_v2``) bundles."""

import traceback
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from threading import Lock

import cupy as cp
import numpy as np
from cuda.bindings import runtime
from omegaconf import OmegaConf
from tokenizers import Tokenizer

from .constants import (
    COHERE_CROSS_KV_TENSORRT_FILE,
    COHERE_DECODER_TENSORRT_FILE,
    COHERE_ENCODER_TENSORRT_FILE,
    COHERE_TAIL_ENCODER_TENSORRT_FILE,
    COHERE_TOKENIZER_FILE,
    MODEL_CONFIG_FILE,
    MODEL_TYPE_COHERE,
)
from .decoder.aed_decoder import AEDGreedyDecoder
from .encoder.encoder import Encoder
from .tensorrt_plugins import load_tensorrt_plugins
from .utils import ASRInferenceError, ASRInitializationError

# Joined without spaces when long audio is split into chunks, as in the
# Transformers processor.
NO_SPACE_LANGUAGES = ("ja", "zh")


def _is_chinese_or_japanese_char(char: str) -> bool:
    """Whether ``char`` is a CJK ideograph or Japanese kana (including halfwidth)."""

    codepoint = ord(char)
    return (
        (0x4E00 <= codepoint <= 0x9FFF)
        or (0x3400 <= codepoint <= 0x4DBF)
        or (0x20000 <= codepoint <= 0x2A6DF)
        or (0x2A700 <= codepoint <= 0x2B73F)
        or (0x2B740 <= codepoint <= 0x2B81F)
        or (0x2B820 <= codepoint <= 0x2CEAF)
        or (0xF900 <= codepoint <= 0xFAFF)
        or (0x2F800 <= codepoint <= 0x2FA1F)
        or (0x3040 <= codepoint <= 0x30FF)
        or (0x31F0 <= codepoint <= 0x31FF)
        or (0xFF66 <= codepoint <= 0xFF9F)
    )


def is_chinese_or_japanese(text: str) -> bool:
    """Whether most letters are CJK ideographs or kana.

    This is the processor's guess for ``language="auto"``.
    """

    letters = [c for c in text if unicodedata.category(c).startswith("L")]
    return 2 * sum(_is_chinese_or_japanese_char(c) for c in letters) > len(letters)


def split_long_audio(
    audio: np.ndarray,
    sample_rate: int,
    max_clip_s: float,
    overlap_s: float,
    window: int,
) -> list[np.ndarray]:
    """Split audio longer than ``max_clip_s - overlap_s`` at low-energy points.

    This matches the Transformers processor.

    Each chunk is at most ``max_clip_s`` long and ends at the quietest
    ``window``-sample block of its last ``overlap_s`` seconds.
    """

    if audio.size / sample_rate <= max(0.0, max_clip_s - overlap_s):
        return [audio]
    chunk = max(1, round(max_clip_s * sample_rate))
    context = max(1, round(overlap_s * sample_rate))
    if audio.size <= chunk:
        return [audio]
    chunks, start = [], 0
    while start < audio.size:
        if start + chunk >= audio.size:
            chunks.append(audio[start:])
            break
        lo, hi = max(start, start + chunk - context), min(start + chunk, audio.size)
        segment = audio[lo:hi]
        if segment.size <= window:
            split = (lo + hi) // 2
        else:
            blocks = (segment.size - 1) // window
            energy = []
            for i in range(blocks):
                block = segment[i * window : (i + 1) * window]
                energy.append(np.sqrt(np.mean(np.square(block, dtype=np.float32))))
            split = lo + int(np.argmin(energy)) * window
        split = max(start + 1, min(split, audio.size))
        chunks.append(audio[start:split])
        start = split
    return chunks


class CohereASR:
    """Transcribe 16 kHz mono float32 audio with an exported Cohere ASR bundle."""

    def __init__(self, model_dir: str | Path, device_id: int = 0) -> None:
        """Load the engines of an exported Cohere ASR bundle and warm them up.

        Parameters
        ----------
        model_dir : str | Path
            Directory produced by ``fast-gpu-asr-export-cohere``.
        device_id : int, default=0
            CUDA device ordinal used by the encoder and decoder.

        Raises
        ------
        ASRInitializationError
            The directory is not a Cohere ASR bundle.
        """

        model_dir = Path(model_dir)
        self.config = OmegaConf.load(model_dir / MODEL_CONFIG_FILE)
        if self.config.model_type != MODEL_TYPE_COHERE:
            raise ASRInitializationError(f"{model_dir} is not a Cohere ASR bundle.")
        self.device = cp.cuda.Device(device_id)
        with self.device:
            load_tensorrt_plugins()
            self.stream = cp.cuda.Stream(null=False, non_blocking=True, ptds=False)
            self.encoder = Encoder(
                model_dir / COHERE_ENCODER_TENSORRT_FILE,
                self.config.model_samplerate,
                self.device,
                self.stream,
                right_padding_samples=0,
            )
            # Optional smaller encoder for a call's last partial batch.
            tail_path = model_dir / COHERE_TAIL_ENCODER_TENSORRT_FILE
            self.tail_encoder = (
                Encoder(
                    tail_path,
                    self.config.model_samplerate,
                    self.device,
                    self.stream,
                    right_padding_samples=0,
                )
                if tail_path.exists()
                else None
            )
            params = self.config.decoder_params
            self.decoder = AEDGreedyDecoder(
                model_dir / COHERE_CROSS_KV_TENSORRT_FILE,
                {
                    capacity: model_dir
                    / COHERE_DECODER_TENSORRT_FILE.format(capacity=capacity)
                    for capacity in params.cache_capacities
                },
                params.n_layers,
                params.n_heads,
                params.n_kv_heads,
                params.head_dim,
                params.max_positions,
                self.config.eos_id,
                self.device,
                self.stream,
            )
        self.tokenizer = Tokenizer.from_file(str(model_dir / COHERE_TOKENIZER_FILE))
        self.batch_size = self.encoder.batch_size
        self.call_lock = Lock()
        # TRT deserializes, sizes its device-memory stacks and instantiates
        # engines lazily, and CUDA-graph capture needs a first execution; warm
        # the whole pipeline once so the peak footprint is hit during this init
        # and later calls only replay.
        language = "en" if "en" in self.languages else self.languages[0]
        clips = self.batch_size + (
            self.tail_encoder.batch_size if self.tail_encoder else 0
        )
        min_samples = max(
            self.encoder.min_samples,
            self.tail_encoder.min_samples if self.tail_encoder else 0,
        )
        max_samples = min(
            self.encoder.max_samples,
            self.tail_encoder.max_samples
            if self.tail_encoder
            else self.encoder.max_samples,
        )
        warmup_samples = min(
            max(self.config.model_samplerate, min_samples), max_samples
        )
        with self.device, self.stream:
            pool = cp.get_default_memory_pool()
            self.transcribe_chunks(
                [np.zeros(warmup_samples, dtype=np.float32)] * clips,
                self.prompt_ids(language, self.transcript_modes[0]),
            )
            self.stream.synchronize()
            pool.free_all_blocks()

    @property
    def languages(self) -> tuple[str, ...]:
        """Language codes accepted by :meth:`__call__`, including ``"auto"``."""

        return tuple(self.config.prompt.language_ids)

    @property
    def transcript_modes(self) -> tuple[str, ...]:
        """Transcript modes accepted by :meth:`__call__`."""

        return tuple(self.config.prompt.transcript_mode_ids)

    def prompt_ids(self, language: str, transcript_mode: str | None) -> list[int]:
        """Decoder prompt token IDs for a language and transcript mode.

        Raises
        ------
        ASRInferenceError
            The language or transcript mode is not supported by the bundle.
        """

        prompt = self.config.prompt
        transcript_mode = transcript_mode or prompt.default_transcript_mode
        if language not in prompt.language_ids:
            raise ASRInferenceError(
                f"Unsupported language {language!r}; expected one of {self.languages}."
            )
        if transcript_mode not in prompt.transcript_mode_ids:
            raise ASRInferenceError(
                f"Unsupported transcript_mode {transcript_mode!r}; "
                f"expected one of {self.transcript_modes}."
            )
        return [
            *prompt.prefix_ids,
            prompt.transcript_mode_ids[transcript_mode],
            prompt.language_ids[language],
        ]

    def transcribe_chunks(
        self, audios: list[np.ndarray], prompt_ids: list[int]
    ) -> list[str]:
        """Transcribe audio of at most the engine's maximum duration.

        Audio is encoded in batches of the encoder engine's batch size and
        decoded with continuous batching across them. Call with the pipeline's
        device and stream current.
        """

        try:
            tokens = self.decoder.decode_batches(self.encode(audios), prompt_ids)
        except (
            cp.cuda.memory.OutOfMemoryError,
            cp.cuda.runtime.CUDARuntimeError,
        ) as exc:
            if (
                isinstance(exc, cp.cuda.runtime.CUDARuntimeError)
                and exc.status != runtime.cudaError_t.cudaErrorMemoryAllocation
            ):
                raise
            try:
                self._release_oom_buffers()
            except Exception as cleanup_error:
                exc.add_note(f"Cohere OOM cleanup failed: {cleanup_error}")
            else:
                # Only release local views after the stream has drained. A caller
                # may keep the original exception while retrying.
                traceback.clear_frames(exc.__traceback__)
            raise
        decoded = self.tokenizer.decode_batch(tokens, skip_special_tokens=True)
        return [text.strip() for text in decoded]

    def _release_oom_buffers(self) -> None:
        """Let the next call allocate scratch buffers for its own input sizes."""

        # CuPy's is_capturing() raises if the capture has already been invalidated.
        status, capture = runtime.cudaStreamIsCapturing(self.stream.ptr)
        if status != runtime.cudaError_t.cudaSuccess:
            raise ASRInferenceError(f"Failed to query CUDA stream capture: {status}.")
        if capture != runtime.cudaStreamCaptureStatus.cudaStreamCaptureStatusNone:
            # Discard the partial graph without allocating a graph executable.
            try:
                graph = cp.cuda.runtime.streamEndCapture(self.stream.ptr)
            except cp.cuda.runtime.CUDARuntimeError as error:
                if (
                    error.status
                    != runtime.cudaError_t.cudaErrorStreamCaptureInvalidated
                ):
                    raise
            else:
                cp.cuda.runtime.graphDestroy(graph)

        self.stream.synchronize()
        for encoder in (self.encoder, self.tail_encoder):
            if encoder is not None:
                # A captured graph still points at the old input and output.
                encoder.cuda_graph = encoder.cuda_graph_shape = None
                encoder.audio = encoder.audio_host = encoder.encoder_output = None
                # TensorRT's workspace is allocated outside the CuPy pool.
                encoder.context_memory, encoder.context_memory_size = None, 0
        self.decoder.staged.clear()
        self.decoder.compaction_cache = None

    def encode(
        self, audios: list[np.ndarray]
    ) -> Iterator[tuple[cp.ndarray, cp.ndarray]]:
        """Encoder outputs of ``audios`` in engine batches.

        A short last batch runs on the tail encoder instead when its padded
        tail batches hold at most half the rows of a full batch.
        """

        tail = self.tail_encoder
        for start in range(0, len(audios), self.batch_size):
            batch = audios[start : start + self.batch_size]
            tail_rows = (
                -(-len(batch) // tail.batch_size) * tail.batch_size
                if tail
                else self.batch_size
            )
            if 2 * tail_rows > self.batch_size:
                yield self.encoder(batch)
                continue
            for offset in range(0, len(batch), tail.batch_size):
                yield tail(batch[offset : offset + tail.batch_size])

    def __call__(
        self,
        audios: list[np.ndarray],
        language: str,
        transcript_mode: str | None = None,
    ) -> list[str]:
        """Transcribe waveforms normalized to [-1, 1].

        Parameters
        ----------
        audios : list[numpy.ndarray]
            Mono waveforms at the bundle's sampling rate. Audio longer than the
            encoder's maximum duration is split at low-energy points and the
            transcripts are joined.
        language : str
            Language code from :attr:`languages`; ``"auto"`` lets the model
            detect the language.
        transcript_mode : str | None, default=None
            One of :attr:`transcript_modes`; ``None`` selects the bundle default.

        Returns
        -------
        list[str]
            One transcript per input waveform.
        """

        prompt_ids = self.prompt_ids(language, transcript_mode)
        long_audio = self.config.long_audio
        chunks, owners = [], []
        for index, audio in enumerate(audios):
            pieces = split_long_audio(
                np.asarray(audio, dtype=np.float32),
                self.config.model_samplerate,
                long_audio.max_audio_clip_s,
                long_audio.overlap_chunk_second,
                long_audio.min_energy_window_samples,
            )
            chunks += pieces
            owners += [index] * len(pieces)
        with self.call_lock, self.device, self.stream:
            texts = self.transcribe_chunks(chunks, prompt_ids)
        if len(chunks) == len(audios):
            return texts
        parts: list[list[str]] = [[] for _ in audios]
        for owner, text in zip(owners, texts, strict=True):
            if text:
                parts[owner].append(text)
        joined = []
        for pieces in parts:
            no_space = language in NO_SPACE_LANGUAGES or (
                language == "auto" and is_chinese_or_japanese("".join(pieces))
            )
            joined.append(("" if no_space else " ").join(pieces))
        return joined
