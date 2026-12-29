#!/usr/bin/env python3
# Copyright SoundsGoodAI 2026 - Daniil Kulko

"""Constants shared by TensorRT plugin building and loading."""

import sys

WINDOWS = sys.platform == "win32"
PLUGIN_SUFFIX = ".dll" if WINDOWS else ".so"
TENSORRT_LIBRARY = "nvinfer_11.dll" if WINDOWS else "libnvinfer.so.11"

CUDA_ARCHITECTURE_OPTIONS = (
    "--generate-code=arch=compute_75,code=sm_75",
    "--generate-code=arch=compute_80,code=sm_80",
    "--generate-code=arch=compute_86,code=sm_86",
    "--generate-code=arch=compute_87,code=sm_87",
    "--generate-code=arch=compute_88,code=sm_88",
    "--generate-code=arch=compute_89,code=sm_89",
    "--generate-code=arch=compute_90,code=sm_90",
    "--generate-code=arch=compute_100,code=sm_100",
    "--generate-code=arch=compute_103,code=sm_103",
    "--generate-code=arch=compute_110,code=sm_110",
    "--generate-code=arch=compute_120,code=sm_120",
    "--generate-code=arch=compute_121,code=sm_121",
    "--generate-code=arch=compute_80,code=compute_80",
)
_HOST_OPTIONS = (
    (
        "--use-local-env",
        "--cudart=hybrid",
        "-DNOMINMAX",
        "-DWIN32_LEAN_AND_MEAN",
        "-Xcompiler=/MD,/utf-8,/EHsc",
    )
    if WINDOWS
    else ("-Xcompiler=-fPIC",)
)
NVCC_OPTIONS = (
    "--std=c++20",
    "-O3",
    "-DNDEBUG",
    *_HOST_OPTIONS,
    *CUDA_ARCHITECTURE_OPTIONS,
    "-shared",
)

# Dependencies use cuda-pathfinder's short names rather than linker search flags.
PLUGIN_BUILDS = (
    ("zipformer_attention_value_plugin.cu", ("cublas", "cudart")),
    ("zipformer_relative_attention_plugin.cu", ("cublas", "cudart")),
    ("zipformer_convolution_plugin.cu", ("cudart",)),
    ("zipformer_feature_plugin.cu", ("cublas", "cufft", "cudart")),
    ("zipformer_resampling_plugin.cu", ("cudart",)),
    ("zipformer_output_assembly_plugin.cu", ("cudart",)),
    ("parakeet_feature_plugin.cu", ("cublas", "cufft", "cudart")),
    ("parakeet_relative_attention_plugin.cu", ("cublas", "cudart")),
    ("parakeet_convolution_plugin.cu", ("cudart",)),
    ("decode_attention_plugin.cu", ("cudart",)),
)
CUDA_BUILD_LIBRARIES = ("cudart", "cublas", "cufft")
CUDA_RUNTIME_LIBRARIES = ("cudart", "cublasLt", "cublas", "cufft")

PLUGIN_INITIALIZERS = (
    (
        f"zipformer_attention_value_plugin{PLUGIN_SUFFIX}",
        "initFastGpuAsrZipformerAttentionValuePlugin",
    ),
    (
        f"zipformer_relative_attention_plugin{PLUGIN_SUFFIX}",
        "initFastGpuAsrZipformerRelativeAttentionPlugin",
    ),
    (
        f"zipformer_convolution_plugin{PLUGIN_SUFFIX}",
        "initFastGpuAsrZipformerConvolutionPlugin",
    ),
    (
        f"zipformer_feature_plugin{PLUGIN_SUFFIX}",
        "initFastGpuAsrZipformerFeaturePlugin",
    ),
    (
        f"zipformer_resampling_plugin{PLUGIN_SUFFIX}",
        "initFastGpuAsrZipformerResamplingPlugins",
    ),
    (
        f"zipformer_output_assembly_plugin{PLUGIN_SUFFIX}",
        "initFastGpuAsrZipformerOutputAssemblyPlugin",
    ),
    (f"parakeet_feature_plugin{PLUGIN_SUFFIX}", "initFastGpuAsrParakeetFeaturePlugin"),
    (
        f"parakeet_relative_attention_plugin{PLUGIN_SUFFIX}",
        "initFastGpuAsrParakeetRelativeAttentionPlugin",
    ),
    (
        f"parakeet_convolution_plugin{PLUGIN_SUFFIX}",
        "initFastGpuAsrParakeetConvolutionPlugin",
    ),
    (f"decode_attention_plugin{PLUGIN_SUFFIX}", "initFastGpuAsrDecodeAttentionPlugin"),
)
