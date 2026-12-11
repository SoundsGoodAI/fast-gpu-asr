#!/usr/bin/env python3
# Copyright 2026 Cohere

"""Tests for Cohere model config normalization and Hub source resolution."""

import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

import fast_gpu_asr.export.export_cohere as cohere_exporter
from fast_gpu_asr.export.export_cohere import load_cohere_config, resolve_model_source


def test_nested_hf_config_normalizes_once_and_preserves_aux_fields(
    tmp_path: Path,
) -> None:
    original = {
        "model_type": "cohere_asr_v2",
        "encoder_config": {"hidden_size": 768},
        "decoder_config": {
            "model_type": "cohere_asr_v2_decoder",
            "hidden_size": 1024,
            "encoder_hidden_size": 768,
            "vocab_size": 16384,
        },
        "vocab_size": 16384,
        "word_timestamp_layer": 8,
        "word_boundary_dilations": [1, 2, 4, 8],
    }
    (tmp_path / "config.json").write_text(json.dumps(original))
    config = load_cohere_config(tmp_path)
    assert config["model_type"] == "cohere_asr_v2"
    assert config["hidden_size"] == 1024
    assert config["word_timestamp_layer"] == 8
    assert config["word_boundary_dilations"] == [1, 2, 4, 8]
    assert config["decoder_config"] == original["decoder_config"]


def test_legacy_flat_config_and_conflicts(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    flat = {"model_type": "cohere_asr_v2", "hidden_size": 1024}
    path.write_text(json.dumps(flat))
    assert load_cohere_config(tmp_path) == flat
    path.write_text(
        json.dumps(
            {
                "encoder_config": {"hidden_size": 768},
                "vocab_size": 10,
                "decoder_config": {"vocab_size": 11},
            }
        )
    )
    with pytest.raises(ValueError, match="vocab_size"):
        load_cohere_config(tmp_path)
    path.write_text(
        json.dumps(
            {
                "encoder_config": {"hidden_size": 768},
                "decoder_config": {"encoder_hidden_size": 769},
            }
        )
    )
    with pytest.raises(ValueError, match="encoder_hidden_size"):
        load_cohere_config(tmp_path)


def test_remote_resolves_sha_then_downloads_exact_commit(
    monkeypatch, tmp_path: Path
) -> None:
    seen = []
    sha = "f" * 40

    class Api:
        def model_info(self, repo_id, revision):
            seen.append(("info", repo_id, revision))
            return SimpleNamespace(sha=sha)

    def download(*, repo_id, revision):
        seen.append(("download", repo_id, revision))
        return str(tmp_path)

    monkeypatch.setattr(cohere_exporter, "HfApi", Api)
    monkeypatch.setattr(cohere_exporter, "snapshot_download", download)
    args = Namespace(model_id="org/model", revision="main", model_dir=None)
    source = resolve_model_source(args)
    assert seen == [("info", "org/model", "main"), ("download", "org/model", sha)]
    assert args.model_dir == tmp_path
    assert source == {
        "repo_id": "org/model",
        "revision": sha,
        "source": "huggingface_hub",
    }
    with pytest.raises(ValueError, match="requires --model-id"):
        resolve_model_source(Namespace(model_id=None, revision="main", model_dir=None))
