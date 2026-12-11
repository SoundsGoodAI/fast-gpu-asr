#!/usr/bin/env python3
# Copyright 2026 Cohere

"""TensorRT integration tests for the single-query decode attention plugin."""

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest
import tensorrt as trt
import torch
from tensorrt_plugin_utils import compile_and_load_plugin

from fast_gpu_asr.constants import (
    DECODE_ATTENTION_PLUGIN_NAME,
    DECODE_SELF_ATTENTION_PLUGIN_NAME,
    TENSORRT_PLUGIN_NAMESPACE,
)

pytestmark = pytest.mark.cuda

PLUGIN_VERSION = "1"
HEAD_DIM = 128
KV_HEADS = 2
INPUT_NAMES = ("query", "keys", "values", "lengths")
SELF_INPUT_NAMES = ("query", "new_keys", "new_values", "keys", "values", "positions")
SELF_CASES = (
    pytest.param(1, (0,), id="first-position"),
    pytest.param(17, (16, 4), id="mixed-positions"),
    pytest.param(64, (63, 0, 31), id="full-cache"),
    pytest.param(300, (299, 7, 150, 1), id="long"),
)
# (trt dtype, cupy dtype, torch dtype, tolerance)
DTYPES = {
    "fp32": (trt.float32, cp.float32, torch.float32, 1e-5),
    "fp16": (trt.float16, cp.float16, torch.float16, 2e-3),
    "bf16": (trt.bfloat16, cp.dtype("bfloat16"), torch.bfloat16, 1.6e-2),
}
ENGINE_CASES = tuple(
    pytest.param(
        (dtype, group),
        id=f"{dtype}-group{group}",
        marks=(pytest.mark.sm80,) if dtype == "bf16" else (),
    )
    for dtype in DTYPES
    for group in (1, 2, 8)
)
SHAPE_CASES = (
    pytest.param(1, (1,), id="one-position"),
    pytest.param(17, (17, 5), id="mixed-lengths"),
    pytest.param(9, (0, 9, 3), id="empty-row"),
    pytest.param(66, (-3, 33, 2**31 - 1), id="clamped-lengths"),
    pytest.param(437, (437, 120, 64, 1), id="long"),
)


@pytest.fixture(scope="module")
def plugin_creator(tmp_path_factory: pytest.TempPathFactory):
    """Compile, load and look up the decode attention plugin creator."""

    library = compile_and_load_plugin(
        tmp_path_factory,
        "decode_attention_plugin.cu",
        "initFastGpuAsrDecodeAttentionPlugin",
        ("cudart",),
    )
    registry = trt.get_builder_plugin_registry(trt.EngineCapability.STANDARD)
    creator = registry.get_creator(
        DECODE_ATTENTION_PLUGIN_NAME, PLUGIN_VERSION, TENSORRT_PLUGIN_NAMESPACE
    )
    self_creator = registry.get_creator(
        DECODE_SELF_ATTENTION_PLUGIN_NAME, PLUGIN_VERSION, TENSORRT_PLUGIN_NAMESPACE
    )
    assert creator is not None and self_creator is not None
    return library, creator, self_creator


def build_engine(creator, dtype: str, group: int) -> trt.ICudaEngine:
    """Build an engine with dynamic batch and cache positions."""

    trt_dtype = DTYPES[dtype][0]
    heads = KV_HEADS * group
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    specs = (
        (trt_dtype, (-1, heads, 1, HEAD_DIM)),
        (trt_dtype, (-1, KV_HEADS, -1, HEAD_DIM)),
        (trt_dtype, (-1, KV_HEADS, -1, HEAD_DIM)),
        (trt.int32, (-1,)),
    )
    inputs = [
        network.add_input(name, spec_dtype, shape)
        for name, (spec_dtype, shape) in zip(INPUT_NAMES, specs, strict=True)
    ]
    plugin = creator.create_plugin(
        DECODE_ATTENTION_PLUGIN_NAME,
        trt.PluginFieldCollection([]),
        trt.TensorRTPhase.BUILD,
    )
    output = network.add_plugin_v3(inputs, [], plugin).get_output(0)
    output.name = "output"
    network.mark_output(output)
    profile = builder.create_optimization_profile()
    profile.set_shape(
        "query",
        (1, heads, 1, HEAD_DIM),
        (2, heads, 1, HEAD_DIM),
        (4, heads, 1, HEAD_DIM),
    )
    for name in ("keys", "values"):
        profile.set_shape(
            name,
            (1, KV_HEADS, 1, HEAD_DIM),
            (2, KV_HEADS, 64, HEAD_DIM),
            (4, KV_HEADS, 512, HEAD_DIM),
        )
    profile.set_shape("lengths", (1,), (2,), (4,))
    config = builder.create_builder_config()
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    assert serialized is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    assert engine is not None
    return engine


@pytest.fixture(scope="module", params=ENGINE_CASES)
def attention_engine(request, plugin_creator):
    dtype, group = request.param
    return build_engine(plugin_creator[1], dtype, group), dtype, group


def reference(query, keys, values, lengths) -> np.ndarray:
    """FP32 scaled dot-product attention over each row's valid positions."""

    query, keys, values = (torch.from_numpy(value) for value in (query, keys, values))
    group = query.shape[1] // keys.shape[1]
    keys = keys.repeat_interleave(group, dim=1)
    values = values.repeat_interleave(group, dim=1)
    output = torch.zeros_like(query)
    for row, length in enumerate(np.clip(lengths, 0, keys.shape[2])):
        if length:
            output[row] = torch.nn.functional.scaled_dot_product_attention(
                query[row], keys[row, :, :length], values[row, :, :length]
            )
    return output.numpy()


def make_inputs(positions: int, lengths: tuple[int, ...], dtype: str, group: int):
    rng = np.random.default_rng(positions * 10 + group)
    torch_dtype = DTYPES[dtype][2]
    batch = len(lengths)

    def rounded(*size: int) -> np.ndarray:
        values = torch.from_numpy(rng.normal(0.0, 1.0, size).astype(np.float32))
        return values.to(torch_dtype).float().numpy()

    query = rounded(batch, KV_HEADS * group, 1, HEAD_DIM)
    keys = rounded(batch, KV_HEADS, positions, HEAD_DIM)
    values = rounded(batch, KV_HEADS, positions, HEAD_DIM)
    return query, keys, values, np.array(lengths, np.int32)


def run_engine(engine: trt.ICudaEngine, inputs, cupy_dtype) -> np.ndarray:
    context = engine.create_execution_context()
    for name, value in zip(INPUT_NAMES, inputs, strict=True):
        context.set_input_shape(name, value.shape)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        buffers = [
            cp.asarray(value, dtype=cp.int32 if name == "lengths" else cupy_dtype)
            for name, value in zip(INPUT_NAMES, inputs, strict=True)
        ]
        output = cp.full(tuple(context.get_tensor_shape("output")), cp.nan, cupy_dtype)
    for name, buffer in zip(INPUT_NAMES, buffers, strict=True):
        context.set_tensor_address(name, buffer.data.ptr)
    context.set_tensor_address("output", output.data.ptr)
    assert context.execute_async_v3(stream.ptr)
    stream.synchronize()
    return cp.asnumpy(output).astype(np.float32)


@pytest.mark.parametrize("positions,lengths", SHAPE_CASES)
def test_decode_attention_matches_reference(
    attention_engine, positions: int, lengths: tuple[int, ...]
) -> None:
    engine, dtype, group = attention_engine
    _, cupy_dtype, _, tolerance = DTYPES[dtype]
    query, keys, values, row_lengths = make_inputs(positions, lengths, dtype, group)
    expected = reference(query, keys, values, row_lengths)
    # Positions past each row's length must never be read.
    for row, length in enumerate(np.clip(row_lengths, 0, positions)):
        keys[row, :, length:] = np.nan
        values[row, :, length:] = np.nan
    np.testing.assert_allclose(
        run_engine(engine, (query, keys, values, row_lengths), cupy_dtype),
        expected,
        rtol=tolerance,
        atol=tolerance,
    )


def test_decode_attention_creator_rejects_fields(plugin_creator) -> None:
    field = trt.PluginField(
        "scale", np.array([1.0], np.float32), trt.PluginFieldType.FLOAT32
    )
    plugin = plugin_creator[1].create_plugin(
        DECODE_ATTENTION_PLUGIN_NAME,
        trt.PluginFieldCollection([field]),
        trt.TensorRTPhase.BUILD,
    )
    assert plugin is None


def build_self_engine(creator, dtype: str, group: int) -> trt.ICudaEngine:
    """Build a self-attention engine whose updated caches alias the inputs."""

    trt_dtype = DTYPES[dtype][0]
    heads = KV_HEADS * group
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    shapes = {
        "query": (heads, 1),
        "new_keys": (KV_HEADS, 1),
        "new_values": (KV_HEADS, 1),
        "keys": (KV_HEADS, -1),
        "values": (KV_HEADS, -1),
    }
    inputs = [
        network.add_input(name, trt_dtype, (-1, *shape, HEAD_DIM))
        for name, shape in shapes.items()
    ]
    inputs.append(network.add_input("positions", trt.int64, (-1,)))
    plugin = creator.create_plugin(
        DECODE_SELF_ATTENTION_PLUGIN_NAME,
        trt.PluginFieldCollection([]),
        trt.TensorRTPhase.BUILD,
    )
    layer = network.add_plugin_v3(inputs, [], plugin)
    for index, name in enumerate(("output", "updated_keys", "updated_values")):
        layer.get_output(index).name = name
        network.mark_output(layer.get_output(index))
    profile = builder.create_optimization_profile()
    for name, (count, steps) in shapes.items():
        if steps == 1:
            shape = (count, 1, HEAD_DIM)
            profile.set_shape(name, (1, *shape), (2, *shape), (4, *shape))
        else:
            profile.set_shape(
                name,
                (1, count, 1, HEAD_DIM),
                (2, count, 64, HEAD_DIM),
                (4, count, 512, HEAD_DIM),
            )
    profile.set_shape("positions", (1,), (2,), (4,))
    config = builder.create_builder_config()
    config.set_preview_feature(trt.PreviewFeature.ALIASED_PLUGIN_IO_10_03, True)
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    assert serialized is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    assert engine is not None
    return engine


@pytest.fixture(scope="module", params=ENGINE_CASES)
def self_attention_engine(request, plugin_creator):
    dtype, group = request.param
    return build_self_engine(plugin_creator[2], dtype, group), dtype, group


@pytest.mark.parametrize("positions,write_indices", SELF_CASES)
def test_decode_self_attention_updates_cache_in_place(
    self_attention_engine, positions: int, write_indices: tuple[int, ...]
) -> None:
    engine, dtype, group = self_attention_engine
    _, cupy_dtype, _, tolerance = DTYPES[dtype]
    query, keys, values, _ = make_inputs(positions, write_indices, dtype, group)
    new_keys, new_values = (
        make_inputs(1, write_indices, dtype, 1)[index] for index in (1, 2)
    )
    indices = np.array(write_indices, np.int64)
    expected_keys, expected_values = keys.copy(), values.copy()
    for row, index in enumerate(indices):
        expected_keys[row, :, index] = new_keys[row, :, 0]
        expected_values[row, :, index] = new_values[row, :, 0]
    expected = reference(query, expected_keys, expected_values, indices + 1)
    # Positions past each row's write index must never be read.
    for row, index in enumerate(indices):
        keys[row, :, index + 1 :] = np.nan
        values[row, :, index + 1 :] = np.nan

    context = engine.create_execution_context()
    arrays = (query, new_keys, new_values, keys, values, indices)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        buffers = [
            cp.asarray(value, dtype=cp.int64 if name == "positions" else cupy_dtype)
            for name, value in zip(SELF_INPUT_NAMES, arrays, strict=True)
        ]
        output = cp.full(query.shape, cp.nan, cupy_dtype)
    for name, buffer in zip(SELF_INPUT_NAMES, buffers, strict=True):
        context.set_input_shape(name, buffer.shape)
        context.set_tensor_address(name, buffer.data.ptr)
    context.set_tensor_address("output", output.data.ptr)
    context.set_tensor_address("updated_keys", buffers[3].data.ptr)
    context.set_tensor_address("updated_values", buffers[4].data.ptr)
    assert context.execute_async_v3(stream.ptr)
    stream.synchronize()

    np.testing.assert_allclose(
        cp.asnumpy(output).astype(np.float32), expected, rtol=tolerance, atol=tolerance
    )
    for buffer, cache in ((buffers[3], expected_keys), (buffers[4], expected_values)):
        updated = cp.asnumpy(buffer).astype(np.float32)
        for row, index in enumerate(indices):
            np.testing.assert_array_equal(
                updated[row, :, : index + 1], cache[row, :, : index + 1]
            )
