"""Modified for single-device execution of four-way W4A8 projections."""

from __future__ import annotations

import os

import torch
from torch import Tensor, nn


def _project_partitions(module, x, fn, fused_rows=None):
    # Each row shard has an independent input smoother and activation scale.
    # Reproduce the four products first, then reduce, as in the distributed path.
    column = module.local_tp == "column"
    if column and x.shape[-1] != module.in_features:
        raise ValueError("Column projection input width does not match the export")
    if not column and x.shape[-1] != module.inv_smooth.shape[-1] * 4:
        raise ValueError("Row projection requires all four (possibly padded) input blocks")
    if not column and fused_rows is not None and os.environ.get("VIDU_MERGE_SLICES") == "1":
        # One fused quantize + one GEMM over all row slices (triton_ops/parts.py).
        return fused_rows(x, module.weight, module.group_scale, module.channel_scale, module.inv_smooth)
    parts = [x] * 4 if column else x.chunk(4, dim=-1)
    outputs = [fn(part.contiguous(), module.weight[i], module.group_scale[i],
                  module.channel_scale[i], module.inv_smooth if column else module.inv_smooth[i])
               for i, part in enumerate(parts)]
    return torch.cat(outputs, dim=-1) if column else torch.stack(outputs).sum(dim=0)


class Int8Linear(nn.Module):
    """Groupwise W8A8 with [out_features, in_features / group_size] FP32 scales."""

    def __init__(
        self, in_features: int, out_features: int, *, group_size: int = 64,
        bias: bool = False, dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0 or group_size <= 0 or in_features % group_size:
            raise ValueError("INT8 dimensions must be positive and in_features divisible by group_size")
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(out_features, in_features // group_size, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        from ..triton_ops.int8 import int8_linear

        out = int8_linear(x, self.weight, self.weight_scale)
        return out if self.bias is None else out + self.bias


class W4A8Linear(nn.Module):
    """Sign-magnitude W4, G16 integer scales, per-channel scale and input smoothing.

    Each K128 block stores its first 64 columns in low nibbles and the next
    64 columns in high nibbles. The input dimension is padded to 128 in storage.
    """

    def __init__(self, in_features: int, out_features: int, *, bias: bool = False, dtype: torch.dtype | None = None):
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("W4A8 dimensions must be positive")
        self.in_features = in_features
        padded = (in_features + 127) // 128 * 128
        self.register_buffer("weight", torch.empty(out_features, padded // 2, dtype=torch.uint8))
        self.register_buffer("group_scale", torch.empty(out_features, padded // 16, dtype=torch.uint8))
        self.register_buffer("channel_scale", torch.empty(out_features, dtype=torch.float32))
        self.register_buffer("inv_smooth", torch.empty(padded, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        from ..triton_ops.w4a8 import w4a8_linear

        if getattr(self, "local_tp", None):
            from ..triton_ops.parts import w4a8_linear_parts
            out = _project_partitions(self, x, w4a8_linear, w4a8_linear_parts)
            return out if self.bias is None else out + self.bias
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input channels, got {x.shape[-1]}")
        out = w4a8_linear(x, self.weight, self.group_scale, self.channel_scale, self.inv_smooth)
        return out if self.bias is None else out + self.bias

    def forward_prequantized(self, quantized: Tensor, row_scale: Tensor, *, dtype: torch.dtype) -> Tensor:
        """Project rows already quantized with this layer's inverse smoothing."""
        from ..triton_ops.w4a8 import w4a8_linear_prequantized

        out = w4a8_linear_prequantized(quantized, row_scale, self.weight, self.group_scale, self.channel_scale, dtype=dtype)
        return out if self.bias is None else out + self.bias


class GroupedW4A8Linear(nn.Module):
    """Complete expert matrices with a leading expert axis in the final state dict."""

    def __init__(self, num_experts: int, in_features: int, out_features: int):
        super().__init__()
        if min(num_experts, in_features, out_features) <= 0:
            raise ValueError("Grouped W4A8 dimensions must be positive")
        self.in_features = in_features
        padded = (in_features + 127) // 128 * 128
        self.register_buffer("weight", torch.empty(num_experts, out_features, padded // 2, dtype=torch.uint8))
        self.register_buffer("group_scale", torch.empty(num_experts, out_features, padded // 16, dtype=torch.uint8))
        self.register_buffer("channel_scale", torch.empty(num_experts, out_features, dtype=torch.float32))
        self.register_buffer("inv_smooth", torch.empty(num_experts, padded, dtype=torch.float32))

    def forward(self, x: Tensor, routing, *, gather: bool = False) -> Tensor:
        from ..triton_ops.moe import grouped_w4a8_linear

        if getattr(self, "local_tp", None):
            from ..triton_ops.parts import grouped_w4a8_linear_parts
            return _project_partitions(
                self, x, lambda *args: grouped_w4a8_linear(*args, routing, gather=gather),
                lambda *args: grouped_w4a8_linear_parts(*args, routing, gather=gather))
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input channels, got {x.shape[-1]}")
        return grouped_w4a8_linear(x, self.weight, self.group_scale, self.channel_scale, self.inv_smooth,
                                  routing, gather=gather)
