#!/usr/bin/env python3
# Copyright SoundsGoodAI 2026 - Daniil Kulko

"""Shared compilation helpers for native TensorRT plugin tests."""

from __future__ import annotations

import ctypes
from pathlib import Path

import cupy as cp
import pytest

from fast_gpu_asr.tensorrt_plugins.build import build_plugin, prepare_build
from fast_gpu_asr.tensorrt_plugins.constants import (
    CUDA_ARCHITECTURE_OPTIONS,
    NVCC_OPTIONS,
    PLUGIN_SUFFIX,
)


def compile_and_load_plugin(
    tmp_path_factory: pytest.TempPathFactory,
    source_name: str,
    initializer_name: str,
    cuda_libraries: tuple[str, ...],
) -> ctypes.CDLL:
    """Compile, load, and initialize one plugin for the active CUDA device.

    The helper deliberately resolves the compiler, headers, and exact shared
    libraries through ``cuda-pathfinder``. This mirrors wheel installations,
    where CUDA development components come from Python packages rather than a
    system-wide toolkit. Tests compile only for the active device architecture
    to avoid paying the production fat-binary build cost for every test module.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Factory used to isolate the compiled test library.
    source_name : str
        Plugin source filename in ``src/fast_gpu_asr/tensorrt_plugins``.
    initializer_name : str
        Exported registration function called after loading the library.
    cuda_libraries : tuple[str, ...]
        CUDA libraries required by the plugin, such as ``cudart`` or ``cublas``.

    Returns
    -------
    ctypes.CDLL
        Loaded library handle; retain it while TensorRT uses its creators or engines.

    Raises
    ------
    FileNotFoundError
        Raised when the requested source, TensorRT library, or compiler output
        is missing.
    RuntimeError
        Raised when the CUDA compiler or headers are unavailable, the active
        compute capability is malformed, compiler output is empty, or
        registration fails.
    ValueError
        Raised when ``source_name`` is not a filename relative to the plugin
        source directory.
    """

    if Path(source_name).name != source_name:
        raise ValueError(f"Plugin source must be a filename: {source_name}")

    source_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "fast_gpu_asr"
        / "tensorrt_plugins"
        / source_name
    )
    if not source_path.is_file():
        raise FileNotFoundError(f"Plugin source not found: {source_path}")

    output_dir = tmp_path_factory.mktemp("tensorrt_plugins")
    nvcc, tensorrt, includes, libraries = prepare_build(output_dir, cuda_libraries)
    compute_capability = str(cp.cuda.Device().compute_capability)
    if not compute_capability.isdecimal():
        raise RuntimeError(f"Invalid CUDA compute capability: {compute_capability!r}")
    architecture_start = NVCC_OPTIONS.index(CUDA_ARCHITECTURE_OPTIONS[0])
    architecture_end = architecture_start + len(CUDA_ARCHITECTURE_OPTIONS)
    nvcc_options = (
        *NVCC_OPTIONS[:architecture_start],
        (
            f"--generate-code=arch=compute_{compute_capability},"
            f"code=sm_{compute_capability}"
        ),
        *NVCC_OPTIONS[architecture_end:],
    )
    build_plugin(
        nvcc,
        source_path.parent,
        output_dir,
        tensorrt,
        includes,
        source_name,
        tuple(libraries.values()),
        nvcc_options=nvcc_options,
    )
    output_path = output_dir / source_path.with_suffix(PLUGIN_SUFFIX).name
    if not output_path.is_file():
        raise FileNotFoundError(f"Compiler output not found: {output_path}")
    if output_path.stat().st_size == 0:
        raise RuntimeError(f"Compiler output is empty: {output_path}")

    library = ctypes.CDLL(str(output_path), mode=ctypes.RTLD_GLOBAL)
    initializer = getattr(library, initializer_name)
    initializer.argtypes = ()
    initializer.restype = ctypes.c_bool
    if not initializer():
        raise RuntimeError(f"Plugin registration failed: {output_path}")
    if not initializer():
        raise RuntimeError(f"Plugin registration is not idempotent: {output_path}")
    return library
