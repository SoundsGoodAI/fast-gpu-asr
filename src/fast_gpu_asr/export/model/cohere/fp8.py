#!/usr/bin/env python3
# Copyright 2026 Cohere

"""FP8 (E4M3) weight and activation quantization of encoder linear layers.

Weights use per-output-channel scales; activations use one per-tensor scale
from max calibration on real audio. ONNX export emits ``QuantizeLinear`` /
``DequantizeLinear`` pairs that TensorRT fuses into FP8 GEMMs. Scales stay FP32
and ``DequantizeLinear`` emits the activation dtype: Cohere weight scales reach
about 3e-6, below the FP16 normal range, and an FP16 encoder engine with FP16
scales decoded garbage on B200.
"""

from collections.abc import Callable, Collection, Mapping
from math import inf

import torch

FP8_MAX = 448.0
QDQ_OPSET_VERSION = 24
ONNX_FLOAT_TYPES = {torch.float16: 10, torch.bfloat16: 16, torch.float32: 1}


def _qdq_symbolic(
    op: str, x: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype, axis: int
) -> torch.Tensor:
    attrs = {} if scale.dim() == 0 else {"axis": axis}
    if op == "DequantizeLinear":
        attrs["output_dtype"] = ONNX_FLOAT_TYPES[dtype]
    zero = torch.zeros(scale.shape, dtype=torch.float8_e4m3fn)
    return torch.onnx.ops.symbolic(
        op,
        (x, scale, zero),
        attrs,
        dtype=dtype,
        shape=x.shape,
        version=QDQ_OPSET_VERSION,
    )


class FP8Linear(torch.nn.Module):
    """``torch.nn.Linear`` with FP8 weights and a static FP8 input scale."""

    def __init__(self, linear: torch.nn.Linear, input_amax: float) -> None:
        super().__init__()
        weight = linear.weight.detach().float()
        self.dtype = linear.weight.dtype
        weight_scale = weight.abs().amax(1).clamp_min(1e-12) / FP8_MAX
        self.register_buffer(
            "weight", (weight / weight_scale[:, None]).to(torch.float8_e4m3fn)
        )
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer(
            "input_scale", torch.tensor(max(input_amax, 1e-12) / FP8_MAX)
        )
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.onnx.is_in_onnx_export():
            x = _qdq_symbolic(
                "DequantizeLinear",
                _qdq_symbolic(
                    "QuantizeLinear", x, self.input_scale, torch.float8_e4m3fn, 0
                ),
                self.input_scale,
                x.dtype,
                0,
            )
            weight = _qdq_symbolic(
                "DequantizeLinear", self.weight, self.weight_scale, x.dtype, 0
            )
        else:
            x = (x.float() / self.input_scale).clamp(-FP8_MAX, FP8_MAX)
            x = (x.to(torch.float8_e4m3fn).float() * self.input_scale).to(self.dtype)
            weight = (self.weight.float() * self.weight_scale[:, None]).to(self.dtype)
        return torch.nn.functional.linear(x, weight, self.bias)


def _linears(module: torch.nn.Module) -> dict[str, torch.nn.Linear]:
    return {
        name: child
        for name, child in module.named_modules()
        if type(child) is torch.nn.Linear
    }


def observe_linear_amax(
    module: torch.nn.Module, calibrate: Callable[[], None]
) -> dict[str, float]:
    """Return the maximum absolute input of every ``Linear`` under ``module``.

    Parameters
    ----------
    module : torch.nn.Module
        Module whose ``torch.nn.Linear`` descendants are observed.
    calibrate : Callable[[], None]
        Runs the model on calibration inputs.

    Returns
    -------
    dict[str, float]
        Input amax keyed by the layer's qualified name within ``module``.

    Raises
    ------
    ValueError
        A layer saw no input, only zeros, or a non-finite value.
    """

    linears = _linears(module)
    amax = {name: torch.tensor(0.0) for name in linears}

    def observer(name: str) -> Callable:
        def observe(_: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:
            # torch.maximum propagates NaN, unlike the builtin max.
            amax[name] = torch.maximum(amax[name], inputs[0].abs().max().float())

        return observe

    hooks = [
        linear.register_forward_pre_hook(observer(name))
        for name, linear in linears.items()
    ]
    try:
        calibrate()
    finally:
        for hook in hooks:
            hook.remove()
    values = {name: value.item() for name, value in amax.items()}
    invalid = sorted(name for name, value in values.items() if not 0 < value < inf)
    if invalid:
        raise ValueError(f"Invalid activation amax of {invalid[:3]}.")
    return values


def quantize_linears_fp8(
    module: torch.nn.Module,
    input_amax: Mapping[str, float],
    keep_layers: Collection[str] = (),
) -> int:
    """Replace the ``Linear`` layers under ``module`` by :class:`FP8Linear` in place.

    Parameters
    ----------
    module : torch.nn.Module
        Module whose ``torch.nn.Linear`` descendants are quantized.
    input_amax : Mapping[str, float]
        Activation amax per qualified layer name, as returned by
        :func:`observe_linear_amax`; it must name exactly the linear layers not
        in ``keep_layers``.
    keep_layers : Collection[str]
        Qualified names of linear layers left in the module's precision.

    Returns
    -------
    int
        Number of replaced layers.

    Raises
    ------
    ValueError
        ``input_amax`` and ``keep_layers`` do not match the module's linear layers.
    """

    linears = _linears(module)
    keep = set(keep_layers)
    quantized = linears.keys() - keep
    if quantized != input_amax.keys() or not keep <= linears.keys():
        missing = sorted(quantized - input_amax.keys())
        unexpected = sorted((input_amax.keys() - quantized) | (keep - linears.keys()))
        raise ValueError(
            f"FP8 scales do not match the model: missing {missing[:3]}, "
            f"unexpected {unexpected[:3]}."
        )
    for name in sorted(quantized):
        parent, _, attr = name.rpartition(".")
        layer = FP8Linear(linears[name], input_amax[name])
        setattr(module.get_submodule(parent), attr, layer)
    return len(quantized)
