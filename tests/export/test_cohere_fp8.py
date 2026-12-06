#!/usr/bin/env python3
# Copyright 2026 Cohere

"""Tests for FP8 quantization of Cohere encoder linear layers."""

import onnx
import pytest
import torch

from fast_gpu_asr.constants import COHERE_ONNX_OPSET_VERSION
from fast_gpu_asr.export.model.cohere.fp8 import (
    FP8_MAX,
    FP8Linear,
    observe_linear_amax,
    quantize_linears_fp8,
)


def test_observed_amax_quantizes_linears_and_matches_linear() -> None:
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 128), torch.nn.SiLU(), torch.nn.Linear(128, 32)
    )
    inputs = torch.randn(8, 64)
    with torch.inference_mode():
        reference = model(inputs)
        hidden_amax = model[1](model[0](inputs)).abs().max().item()

    amax = observe_linear_amax(model, lambda: model(inputs))
    assert amax == pytest.approx({"0": inputs.abs().max().item(), "2": hidden_amax})
    assert not model[0]._forward_pre_hooks
    count = quantize_linears_fp8(model, amax)

    assert count == 2
    assert all(type(model[i]) is FP8Linear for i in (0, 2))
    assert model[0].weight.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(
        model[0].input_scale, torch.tensor(inputs.abs().max().item() / FP8_MAX)
    )
    torch.testing.assert_close(
        model[2].input_scale, torch.tensor(hidden_amax / FP8_MAX)
    )
    with torch.inference_mode():
        error = (model(inputs) - reference).norm() / reference.norm()
    assert error < 0.08  # E4M3 keeps 3 mantissa bits


def test_observe_linear_amax_rejects_unused_and_non_finite_layers() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))

    with pytest.raises(ValueError, match=r"\['1'\]"):
        observe_linear_amax(model, lambda: model[0](torch.ones(1, 4)))
    with pytest.raises(ValueError, match=r"\['0', '1'\]"):
        observe_linear_amax(model, lambda: model(torch.full((1, 4), torch.nan)))


def test_quantize_linears_fp8_rejects_mismatched_scales() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))

    with pytest.raises(ValueError, match=r"missing \['1'\], unexpected \['2'\]"):
        quantize_linears_fp8(model, {"0": 1.0, "2": 1.0})
    with pytest.raises(ValueError, match=r"missing \[\], unexpected \['1'\]"):
        quantize_linears_fp8(model, {"0": 1.0, "1": 1.0}, keep_layers={"1"})
    with pytest.raises(ValueError, match=r"unexpected \['2'\]"):
        quantize_linears_fp8(model, {"0": 1.0, "1": 1.0}, keep_layers={"2"})
    assert all(type(layer) is torch.nn.Linear for layer in model)


def test_quantize_linears_fp8_keeps_layers_in_their_precision() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    model = model.to(torch.bfloat16)
    kept = model[1]

    count = quantize_linears_fp8(model, {"0": 1.0}, keep_layers={"1"})

    assert count == 1
    assert type(model[0]) is FP8Linear
    assert model[1] is kept and model[1].weight.dtype == torch.bfloat16


@pytest.mark.parametrize(
    ("dtype", "onnx_dtype"),
    [
        (torch.bfloat16, onnx.TensorProto.BFLOAT16),
        (torch.float16, onnx.TensorProto.FLOAT16),
    ],
)
def test_fp8_linear_exports_fp32_scales(tmp_path, dtype, onnx_dtype) -> None:
    linear = torch.nn.Linear(16, 8).to(dtype)
    model = FP8Linear(linear, input_amax=3.0)
    path = tmp_path / "fp8.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (torch.zeros(4, 16, dtype=dtype),),
            path,
            input_names=("x",),
            output_names=("y",),
            opset_version=COHERE_ONNX_OPSET_VERSION,
        )

    graph = onnx.load(path).graph
    ops = [node.op_type for node in graph.node]
    assert ops.count("QuantizeLinear") == 1
    assert ops.count("DequantizeLinear") == 2
    initializers = {init.name: init.data_type for init in graph.initializer}
    assert (
        initializers["weight_scale"]
        == initializers["input_scale"]
        == onnx.TensorProto.FLOAT
    )
    for node in graph.node:
        if node.op_type == "DequantizeLinear":
            attrs = {attr.name: attr.i for attr in node.attribute}
            assert attrs["output_dtype"] == onnx_dtype


def test_fp8_linear_keeps_weight_scales_below_the_fp16_normal_range() -> None:
    torch.manual_seed(0)
    linear = torch.nn.Linear(64, 32)
    with torch.no_grad():
        linear.weight.mul_(1e-4)
    inputs = torch.randn(8, 64)
    with torch.inference_mode():
        reference = linear(inputs)
    model = FP8Linear(linear.to(torch.float16), input_amax=inputs.abs().max().item())

    assert model.weight_scale.max() < torch.finfo(torch.float16).tiny
    with torch.inference_mode():
        output = model(inputs.half()).float()
    assert (output - reference).norm() / reference.norm() < 0.08
