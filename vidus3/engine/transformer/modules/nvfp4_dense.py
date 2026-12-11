"""NVFP4 dense projections (local addition, VIDU_NVFP4_DENSE=<dir> from nvfp4_tools/quantize_nvfp4_dense.py).

Replaces the W4A8 attention and MLP projections with whole (slice-merged) NVFP4 matrices. The MLPs run at their
true width (e.g. 16320) instead of the W4A8 export's per-slice padding, so fc1 and fc2 are always replaced together.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from safetensors import safe_open
from torch import Tensor, nn

from ..triton_ops.nvfp4 import nvfp4_linear
from .quantized import W4A8Linear


class NVFP4Linear(nn.Module):
    """y = x W^T with W [N, K] stored as E2M1 codes, E4M3 scales per 16 inputs and one FP32 scale."""

    def __init__(self, fp4: Tensor, scale: Tensor, global_scale: Tensor):
        super().__init__()
        self.register_buffer("fp4", fp4)
        self.register_buffer("scale", scale)
        self.register_buffer("global_scale", global_scale.reshape(1))
        self.out_features, self.in_features = fp4.shape[0], fp4.shape[1] * 2

    def forward(self, x: Tensor) -> Tensor:
        return nvfp4_linear(x, self.fp4, self.scale, self.global_scale)


def replaced_prefixes() -> set[str]:
    """Module names that the NVFP4 experts and projections will replace, from $VIDU_NVFP4_EXPERTS / $VIDU_NVFP4_DENSE."""
    prefixes = set()
    experts = os.environ.get("VIDU_NVFP4_EXPERTS")
    if experts:
        index = json.loads((Path(experts) / "experts.index.json").read_text())["weight_map"]
        prefixes |= {k.split(".linear_fc")[0] for k in index}
    dense = os.environ.get("VIDU_NVFP4_DENSE")
    if dense:
        prefixes |= {k.rsplit(".", 1)[0] for k in json.loads((Path(dense) / "dense.index.json").read_text())["weight_map"]}
    return prefixes


def install(model: nn.Module) -> int:
    """Replace every W4A8 projection listed in $VIDU_NVFP4_DENSE/dense.index.json; returns layers replaced."""
    folder = os.environ.get("VIDU_NVFP4_DENSE")
    if not folder:
        return 0
    folder = Path(folder)
    index = json.loads((folder / "dense.index.json").read_text())["weight_map"]
    names = sorted({k.rsplit(".", 1)[0] for k in index})
    for name in names:
        if not isinstance(model.get_submodule(name), W4A8Linear):
            raise ValueError(f"{name}: expected a W4A8 projection in the model")
    pairs = {".linear_fc1": ".linear_fc2", ".linear_fc2": ".linear_fc1"}
    for name in names:  # MLP widths change, so both halves must be present
        for end, other in pairs.items():
            if name.endswith(end) and name[:-len(end)] + other not in names:
                raise ValueError(f"{name}: NVFP4 MLPs need both linear_fc1 and linear_fc2")
    files = {}
    for key, filename in index.items():
        files.setdefault(filename, []).append(key)
    tensors = {}
    for filename, keys in files.items():
        with safe_open(str(folder / filename), "pt", device="cpu") as f:
            for key in keys:
                tensors[key] = f.get_tensor(key)
    for name in names:
        parent, attr = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), attr,
                NVFP4Linear(tensors[name + ".fp4"], tensors[name + ".scale"], tensors[name + ".global"]))
    return len(names)
