#!/usr/bin/env python3
# Copyright SoundsGoodAI 2026 - Daniil Kulko

"""Tests for SentencePiece text and word-timestamp postprocessing."""

import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import sentencepiece as spm

import fast_gpu_asr.decoder.postprocessor as postprocessor_module
from fast_gpu_asr.decoder.postprocessor import PostProcessor
from fast_gpu_asr.utils import ASRInferenceError


class FakeTokenizer:
    """Provide deterministic SentencePiece behavior and decode-call tracking."""

    pieces = ("<blk>", "1", "▁2", "<unk>", "▁", "x")

    def __init__(self, model_file: str) -> None:
        """Initialize decode-call tracking for the in-memory vocabulary.

        Parameters
        ----------
        model_file : str
            Tokenizer path accepted for compatibility with SentencePiece.
        """

        self.decode_calls: list[list[list[int]]] = []
        self.decode_pools: list[spm.ThreadPool | None] = []

    def vocab_size(self) -> int:
        """Return the number of pieces in the deterministic vocabulary.

        Returns
        -------
        int
            Number of tokenizer pieces.
        """

        return len(self.pieces)

    def id_to_piece(self, token_id: int) -> str:
        """Map a token ID to its deterministic SentencePiece surface.

        Parameters
        ----------
        token_id : int
            Token ID to resolve.

        Returns
        -------
        str
            Piece surface corresponding to the token ID.
        """

        return self.pieces[token_id]

    def is_unknown(self, token_id: int) -> bool:
        """Identify the token whose surface introduces unknown-word whitespace."""

        return self.pieces[token_id] == "<unk>"

    def is_control(self, token_id: int) -> bool:
        """Report that the deterministic vocabulary contains no control tokens."""

        return False

    def is_byte(self, token_id: int) -> bool:
        """Report that the deterministic vocabulary contains no byte tokens."""

        return False

    def piece_to_id(self, piece: str) -> int:
        """Return the ID of one deterministic SentencePiece surface.

        Parameters
        ----------
        piece : str
            Piece surface to resolve.

        Returns
        -------
        int
            Token ID of the requested piece, or the unknown ID when absent.
        """

        return self.pieces.index(piece if piece in self.pieces else "<unk>")

    def decode(
        self,
        tokens: list[int] | list[list[int]],
        *,
        thread_pool: spm.ThreadPool | None = None,
    ) -> str | list[str]:
        """Decode one or more sequences and record calls as batches.

        Parameters
        ----------
        tokens : list[int] or list[list[int]]
            Token IDs supplied to SentencePiece.
        thread_pool : spm.ThreadPool or None
            Optional workers supplied for batched decoding.

        Returns
        -------
        str or list[str]
            Decoded text for each sequence. Unknown tokens introduce whitespace
            to exercise word-boundary fallback without a real tokenizer.
        """

        single = not tokens or isinstance(tokens[0], int)
        token_batches = [tokens] if single else tokens
        self.decode_calls.append(token_batches)
        self.decode_pools.append(thread_pool)
        texts = []
        for token_ids in token_batches:
            text = "".join(self.pieces[token_id] for token_id in token_ids)
            text = text.replace("▁", " ").replace("<unk>", " <unk> ")
            texts.append(" ".join(text.split()))
        return texts[0] if single else texts


@pytest.fixture
def postprocessor(monkeypatch: pytest.MonkeyPatch) -> PostProcessor:
    """Construct a postprocessor with the deterministic test tokenizer.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to replace the SentencePiece processor constructor.

    Returns
    -------
    PostProcessor
        Postprocessor backed by ``FakeTokenizer``.
    """

    monkeypatch.setattr(
        postprocessor_module.spm, "SentencePieceProcessor", FakeTokenizer
    )
    return PostProcessor(Path("bpe.model"))


@pytest.fixture(scope="module")
def real_postprocessor(tmp_path_factory: pytest.TempPathFactory) -> PostProcessor:
    """Build a minimal real SentencePiece-backed postprocessor.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Factory used to create the module-scoped tokenizer workspace.

    Returns
    -------
    PostProcessor
        Postprocessor backed by a trained byte-fallback SentencePiece model.
    """

    model_dir = tmp_path_factory.mktemp("postprocessor-sentencepiece")
    corpus_path = model_dir / "corpus.txt"
    corpus_path.write_text("é b hello world\nhello b é world\n", encoding="utf-8")
    model_prefix = model_dir / "tokenizer"
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        vocab_size=300,
        byte_fallback=True,
        control_symbols=["<ctrl>"],
        hard_vocab_limit=False,
        bos_id=-1,
        eos_id=-1,
        pad_id=-1,
        minloglevel=2,
    )
    return PostProcessor(model_prefix.with_suffix(".model"))


def postprocess_one(
    postprocessor: PostProcessor, token_ids: list[int], timestamps: list[float]
) -> tuple[str, list[tuple[str, float, float]]]:
    """Postprocess one 100 ms utterance.

    Parameters
    ----------
    postprocessor : PostProcessor
        Postprocessor under test.
    token_ids : list[int]
        Decoder token IDs for the utterance.
    timestamps : list[float]
        Token start times in seconds.

    Returns
    -------
    tuple[str, list[tuple[str, float, float]]]
        Decoded text and word-level ``(word, start, end)`` tuples.
    """

    texts, word_timestamps = postprocessor([0.1], [token_ids], [timestamps])
    return texts[0], word_timestamps[0]


def test_postprocessor_groups_sentencepiece_words(postprocessor: PostProcessor) -> None:
    assert postprocess_one(postprocessor, [1, 5, 2], [0.0, 0.02, 0.04]) == (
        "1x 2",
        [("1x", 0.0, 0.04), ("2", 0.04, 0.1)],
    )
    assert postprocessor.tokenizer.decode_calls == [[[1, 5, 2]]]
    assert postprocessor.tokenizer.decode_pools == [None]


@pytest.mark.parametrize(
    ("token_ids", "timestamps", "expected"),
    [
        (
            [4, 2, 4],
            [0.04, 0.08, 0.09],
            ("2", [("2", 0.04, 0.1)]),
        ),
        (
            [4, 4, 2, 4],
            [0.01, 0.02, 0.04, 0.08],
            ("2", [("2", 0.01, 0.1)]),
        ),
        (
            [4, 4, 4, 2],
            [0.01, 0.02, 0.03, 0.04],
            ("2", [("2", 0.01, 0.1)]),
        ),
        (
            [1, 4, 5],
            [0.0, 0.03, 0.04],
            ("1 x", [("1", 0.0, 0.03), ("x", 0.03, 0.1)]),
        ),
        (
            [4, 2, 5],
            [0.01, 0.02, 0.04],
            ("2x", [("2x", 0.01, 0.1)]),
        ),
        ([4, 4], [0.01, 0.02], ("", [])),
    ],
    ids=[
        "trailing-marker",
        "repeated-markers",
        "three-markers",
        "continuation",
        "word-with-subword",
        "markers-only",
    ],
)
def test_postprocessor_handles_standalone_boundaries(
    postprocessor: PostProcessor,
    token_ids: list[int],
    timestamps: list[float],
    expected: tuple[str, list[tuple[str, float, float]]],
) -> None:
    assert postprocess_one(postprocessor, token_ids, timestamps) == expected


def test_postprocessor_batches_fallback_words(postprocessor: PostProcessor) -> None:
    token_ids = [[1, 5, 2], [1, 3, 4, 2, 5, 4], [1, 3]]
    timestamps = [[0.0, 0.02, 0.04], [0.0, 0.02, 0.04, 0.06, 0.08, 0.1], [0.0, 0.02]]

    assert postprocessor([0.1, 0.2, 0.3], token_ids, timestamps) == (
        ["1x 2", "1 <unk> 2x", "1 <unk>"],
        [
            [("1x", 0.0, 0.04), ("2", 0.04, 0.1)],
            [("1 <unk>", 0.0, 0.04), ("2x", 0.04, 0.2)],
            [("1 <unk>", 0.0, 0.3)],
        ],
    )
    assert postprocessor.tokenizer.decode_calls == [token_ids, [[1, 3], [2, 5], [1, 3]]]
    first, fallback = postprocessor.tokenizer.decode_pools
    assert first is not None and fallback is first
    postprocessor([0.1, 0.2, 0.3], token_ids, timestamps)
    assert postprocessor.tokenizer.decode_pools[-1] is first


def test_postprocessor_handles_empty_inputs(postprocessor: PostProcessor) -> None:
    texts, word_timestamps = postprocessor(
        [0.1] * 4, [[], [1], [], [1]], [[], [0.01], [], [0.02]]
    )
    assert texts == ["", "1", "", "1"]
    assert word_timestamps == [[], [("1", 0.01, 0.1)], [], [("1", 0.02, 0.1)]]

    word_timestamps[0].append(("word", 0.0, 0.1))
    assert word_timestamps[2] == []
    calls = len(postprocessor.tokenizer.decode_calls)
    assert postprocessor([], [], []) == ([], [])
    assert len(postprocessor.tokenizer.decode_calls) == calls
    assert postprocess_one(postprocessor, [1], [0.0]) == ("1", [("1", 0.0, 0.1)])


@pytest.mark.parametrize(
    ("pieces", "timestamps", "expected"),
    [
        ((), [], ("", [])),
        (
            ("▁", "<0xC3>", "<0xA9>", "▁", "b"),
            [0.01, 0.02, 0.02, 0.04, 0.05],
            ("é b", [("é", 0.01, 0.04), ("b", 0.04, 0.1)]),
        ),
        (
            ("▁", "<ctrl>", "▁", "b"),
            [0.01, 0.02, 0.04, 0.05],
            ("b", [("b", 0.04, 0.1)]),
        ),
        (
            ("▁", "b", "<ctrl>", "▁", "b"),
            [0.01, 0.02, 0.03, 0.04, 0.05],
            ("b b", [("b", 0.01, 0.04), ("b", 0.04, 0.1)]),
        ),
        (
            ("<unk>", "▁", "b"),
            [0.0, 0.04, 0.05],
            (" ⁇  b", [("⁇", 0.0, 0.04), ("b", 0.04, 0.1)]),
        ),
        (
            ("▁", "<ctrl>", "▁", "b", "<unk>"),
            [0.01, 0.02, 0.04, 0.05, 0.06],
            ("b ⁇ ", [("b ⁇", 0.04, 0.1)]),
        ),
        (
            ("▁", "<0x20>", "▁", "b", "<0x20>", "b"),
            [0.01, 0.02, 0.04, 0.05, 0.06, 0.07],
            ("  b b", [("b b", 0.04, 0.1)]),
        ),
    ],
    ids=[
        "empty-transcript",
        "byte-fallback",
        "control-only-word",
        "control-within-word",
        "unknown-surface",
        "matching-counts-with-control-and-unknown",
        "matching-counts-with-byte-whitespace",
    ],
)
def test_postprocessor_handles_real_sentencepiece_special_tokens(
    real_postprocessor: PostProcessor,
    monkeypatch: pytest.MonkeyPatch,
    pieces: tuple[str, ...],
    timestamps: list[float],
    expected: tuple[str, list[tuple[str, float, float]]],
) -> None:
    token_ids = [real_postprocessor.tokenizer.piece_to_id(piece) for piece in pieces]
    decode = Mock(wraps=real_postprocessor.tokenizer.decode)
    monkeypatch.setattr(real_postprocessor.tokenizer, "decode", decode)

    assert postprocess_one(real_postprocessor, token_ids, timestamps) == expected
    assert decode.call_count == (2 if pieces else 1)


def test_postprocessor_repeats_and_copies_mixed_batches(
    real_postprocessor: PostProcessor,
) -> None:
    tokenizer = real_postprocessor.tokenizer
    pieces = (["▁", "b"], [], ["▁", "<0xC3>", "<0xA9>"], ["<unk>", "▁", "b"])
    tokens = [[tokenizer.piece_to_id(p) for p in row] for row in pieces]
    times = [[0.01 * i for i in range(len(row))] for row in tokens]
    expected = [
        postprocess_one(real_postprocessor, ids, ts)
        for ids, ts in zip(tokens, times, strict=True)
    ]
    for repeats in (8, 2, 1):
        texts, words = real_postprocessor(
            [0.1] * (len(tokens) * repeats), tokens * repeats, times * repeats
        )
        assert list(zip(texts, words, strict=True)) == expected * repeats

    for copy in (
        pickle.loads(pickle.dumps(real_postprocessor)),
        deepcopy(real_postprocessor),
    ):
        texts, words = copy([0.1] * len(tokens), tokens, times)
        assert list(zip(texts, words, strict=True)) == expected


def _check_decode_across_fork(processor: PostProcessor) -> None:
    token = processor.tokenizer.piece_to_id("b")
    args = ([0.1, 0.1], [[token], [token]], [[0.0], [0.0]])
    expected = processor(*args)

    def check_child() -> None:
        assert processor(*args) == expected

    child = multiprocessing.get_context("fork").Process(target=check_child)
    child.start()
    try:
        child.join(timeout=10)
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()
    assert processor(*args) == expected


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="requires fork"
)
def test_postprocessor_can_fork_after_batched_decode(
    real_postprocessor: PostProcessor,
) -> None:
    # Fork in a fresh interpreter, isolated from threads started by other tests.
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as executor:
        executor.submit(_check_decode_across_fork, real_postprocessor).result()


def test_postprocessor_missing_standalone_marker_does_not_hide_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        FakeTokenizer, "pieces", ("<blk>", "1", "▁2", "<unk>", "y", "x")
    )
    monkeypatch.setattr(
        postprocessor_module.spm, "SentencePieceProcessor", FakeTokenizer
    )
    postprocessor = PostProcessor(Path("bpe.model"))

    assert postprocess_one(postprocessor, [3, 2], [0.0, 0.04]) == (
        "<unk> 2",
        [("<unk>", 0.0, 0.04), ("2", 0.04, 0.1)],
    )


@pytest.mark.parametrize("column", range(3))
def test_postprocessor_rejects_unaligned_batches(
    postprocessor: PostProcessor, column: int
) -> None:
    inputs = [[0.1], [[]], [[]]]
    inputs[column] = []
    with pytest.raises(ASRInferenceError, match="batch size differs"):
        postprocessor(*inputs)


@pytest.mark.parametrize("column", range(2))
def test_postprocessor_rejects_unaligned_token_metadata(
    postprocessor: PostProcessor, column: int
) -> None:
    inputs = [[[1], [1]], [[0.0], [0.01]]]
    inputs[column][1] = []
    with pytest.raises(ASRInferenceError, match="counts differ for utterance 1"):
        postprocessor([0.1, 0.2], *inputs)


@pytest.mark.parametrize("token_id", [1, 4], ids=["word", "standalone-marker"])
@pytest.mark.parametrize(
    "timestamps", [[-0.01], [float("nan")], [float("inf")], [0.04, 0.02]]
)
def test_postprocessor_rejects_invalid_timestamps(
    postprocessor: PostProcessor, token_id: int, timestamps: list[float]
) -> None:
    with pytest.raises(ASRInferenceError, match="finite, non-negative, nondecreasing"):
        postprocess_one(postprocessor, [token_id] * len(timestamps), timestamps)


def test_postprocessor_clamps_float32_endpoint_drift(
    postprocessor: PostProcessor,
) -> None:
    utterance_end_sec = 1_656 / 16_000

    assert postprocessor(
        [utterance_end_sec], [[1]], [[float(np.float32(utterance_end_sec))]]
    ) == (["1"], [[("1", 0.103, 0.103)]])


def test_postprocessor_rounds_and_clamps_word_boundaries(
    postprocessor: PostProcessor,
) -> None:
    assert postprocessor(
        [0.1006, 0.1, 0.1],
        [[1, 2], [1, 2], [1, 4, 2]],
        [[0.0016, 0.0236], [0.0, 0.2], [0.0, 0.2, 0.2]],
    ) == (
        ["1 2", "1 2", "1 2"],
        [
            [("1", 0.002, 0.024), ("2", 0.024, 0.101)],
            [("1", 0.0, 0.1), ("2", 0.1, 0.1)],
            [("1", 0.0, 0.1), ("2", 0.1, 0.1)],
        ],
    )
