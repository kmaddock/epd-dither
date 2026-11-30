"""Optional fused Metal backend operating directly on PyTorch MPS tensors."""

from __future__ import annotations

import functools
import warnings
from pathlib import Path

import torch


@functools.cache
def load_extension() -> MetalBilateral | None:
    """Compile once, falling back to PyTorch when Metal shaders are unavailable."""
    if not torch.backends.mps.is_available():
        return None
    compile_shader = getattr(torch.mps, "compile_shader", None)
    if compile_shader is None:
        warnings.warn(
            "this PyTorch lacks torch.mps.compile_shader; using PyTorch bilateral phases",
            stacklevel=2,
        )
        return None
    try:
        source = Path(__file__).with_name("csrc") / "anneal_bilateral.metal"
        return MetalBilateral(compile_shader(source.read_text()))
    except Exception as error:
        warnings.warn(
            f"fused annealing Metal kernel unavailable ({error}); using PyTorch phases",
            stacklevel=2,
        )
        return None


class MetalBilateral:
    def __init__(self, library) -> None:
        self.library = library

    def bilateral_phase(
        self, residuals, indices, target, palette, kernels, quadratic, channels,
        proposed, uniform, weights, row_offset, col_offset, sigma, temperature,
        greedy, controls=None, use_range=True,
    ):
        if (
            indices.device.type != "mps" or indices.dtype != torch.int32
            or not indices.is_contiguous()
        ):
            raise RuntimeError("indices must be contiguous MPS int32")
        if indices.ndim != 2 or min(indices.shape) <= 0:
            raise RuntimeError("indices must be a nonempty (H, W) frame")

        def check_float(tensor):
            if (
                tensor.device != indices.device or tensor.dtype != torch.float32
                or not tensor.is_contiguous()
            ):
                raise RuntimeError("expected contiguous float32 on indices device")

        for tensor in (target, palette, kernels, quadratic, channels, uniform, *residuals):
            check_float(tensor)
        scales = len(residuals)
        if not 1 <= scales <= 8 or len(weights) != scales:
            raise RuntimeError("expected one weight per residual, at most 8 scales")
        if kernels.ndim != 3 or kernels.shape[0] != scales or kernels.shape[1] != kernels.shape[2]:
            raise RuntimeError("kernels must be (S, W, W)")
        window = kernels.shape[1]
        if not 3 <= window <= 31 or window % 2 != 1:
            raise RuntimeError("window must be odd, 3..31")
        if not (0 <= row_offset < window and 0 <= col_offset < window):
            raise RuntimeError("invalid phase offset")
        if sigma <= 0:
            raise RuntimeError("range sigma must be positive")
        height, width = indices.shape
        radius = window // 2
        if target.shape != (3, height + 2 * radius, width + 2 * radius):
            raise RuntimeError("target must be padded (3, H+2r, W+2r)")
        if any(residual.shape != target.shape for residual in residuals):
            raise RuntimeError("residual must match padded target")
        if palette.ndim != 2 or palette.shape[1] != 3 or channels.numel() != 3:
            raise RuntimeError("palette must be (N, 3), channels must have 3 weights")
        if quadratic.shape != (scales, height, width):
            raise RuntimeError("quadratic must be (S, H, W)")
        if controls is not None:
            check_float(controls)
            if controls.numel() not in (scales + 1, scales + 3):
                raise RuntimeError(
                    "controls must contain weights, temperature, and optional offsets"
                )
        rows = max(0, (height - 1 - row_offset) // window + 1)
        columns = max(0, (width - 1 - col_offset) // window + 1)
        count = rows * columns
        if (
            proposed.device != indices.device or proposed.dtype != torch.int32
            or not proposed.is_contiguous() or proposed.numel() != count
        ):
            raise RuntimeError("proposed must contain one contiguous MPS int32 ink per phase pixel")
        if not greedy and uniform.numel() != count:
            raise RuntimeError("uniform must have one draw per phase pixel")
        deltas = torch.empty(count, device=indices.device, dtype=torch.float32)
        accepted = torch.empty(count, device=indices.device, dtype=torch.bool)
        if count:
            dimensions = (
                height, width, window, columns, row_offset, col_offset, scales,
                int(greedy), int(controls is not None),
                int(controls is not None and controls.numel() == scales + 3),
                int(use_range),
            )
            parameters = tuple(float(weight) for weight in weights) + (0.0,) * (8 - scales)
            parameters += (2.0 * sigma * sigma, float(temperature))
            buffers = list(residuals) + [residuals[-1]] * (8 - scales)
            self.library.bilateral_phase(
                *buffers, indices, target, palette, kernels, quadratic, channels,
                proposed, uniform, deltas, accepted,
                channels if controls is None else controls, dimensions, parameters,
                threads=count * 256, group_size=256,
            )
        return deltas, accepted
