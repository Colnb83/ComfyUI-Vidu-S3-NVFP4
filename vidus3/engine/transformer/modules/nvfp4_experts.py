"""NVFP4 routed experts (local addition, VIDU_NVFP4_EXPERTS=<dir> from tools/quantize_nvfp4_experts.py)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn

from ..triton_ops.moe import ExpertRouting
from ..triton_ops.nvfp4 import grouped_nvfp4_linear


class NVFP4GroupedMLP(nn.Module):
    """Drop-in for GroupedMLP: fc1 on gathered tokens, GELU fused into fc2's activation quantization."""

    def __init__(self, tensors: dict[str, Tensor]):
        super().__init__()
        for layer in ("linear_fc1", "linear_fc2"):
            for part in ("fp4", "scale", "global"):
                self.register_buffer(f"{layer}_{part}", tensors[f"{layer}.{part}"])

    def forward(self, x: Tensor, routing: ExpertRouting) -> Tensor:
        hidden = grouped_nvfp4_linear(x, self.linear_fc1_fp4, self.linear_fc1_scale, self.linear_fc1_global,
                                      routing, gather=True)
        return grouped_nvfp4_linear(hidden, self.linear_fc2_fp4, self.linear_fc2_scale, self.linear_fc2_global,
                                    routing, gelu=True)


def install(model: nn.Module) -> int:
    """Replace each block's x_mlp.experts with NVFP4 weights from $VIDU_NVFP4_EXPERTS; returns blocks replaced."""
    folder = os.environ.get("VIDU_NVFP4_EXPERTS")
    if not folder:
        return 0
    folder = Path(folder)
    index = json.loads((folder / "experts.index.json").read_text())["weight_map"]
    replaced = 0
    for i, block in enumerate(model.vidu_blocks):
        prefix = f"vidu_blocks.{i}.x_mlp.experts."
        if prefix + "linear_fc1.fp4" not in index:
            continue
        tensors = {}
        with safe_open(str(folder / index[prefix + "linear_fc1.fp4"]), "pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    tensors[key[len(prefix):]] = f.get_tensor(key)
        old = block.x_mlp.experts
        if tensors["linear_fc1.fp4"].shape[0] != old.linear_fc1.weight.shape[-3]:
            raise ValueError(f"{prefix}: NVFP4 expert count does not match the model")
        block.x_mlp.experts = NVFP4GroupedMLP(tensors)
        replaced += 1
    return replaced
