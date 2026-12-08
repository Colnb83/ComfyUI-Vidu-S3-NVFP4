"""Save the input and routing of one MoE layer during a real Avatar Pro run, for offline quantization studies.

Run (from this repository): CUDA_VISIBLE_DEVICES=0 python nvfp4_tools/capture_moe.py [block] [forward_index]
Writes captures/moe_block{block}_fwd{n}.pt with x [tokens, 4096] bf16, top-k indices and weights.
"""
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

NODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NODE))
from vidus3.engine.transformer.modules import moe as moe_module  # noqa: E402
from vidus3.inference import run  # noqa: E402
from vidus3.request import example  # noqa: E402

block = int(sys.argv[1]) if len(sys.argv) > 1 else 14
target = int(sys.argv[2]) if len(sys.argv) > 2 else 20  # which backbone forward (all 28 MoE layers each)
calls = [0]
original = moe_module.MoE.forward


def forward(self, x, counts=None):
    index = calls[0]
    calls[0] += 1
    if index == target * 28 + (block - 1) and len(x) > 256:
        weights, indices = self.router(x)
        out = Path(os.environ.get("VIDU_OUTPUT_DIR", ".")) / f"moe_block{block}_fwd{target}.pt"
        out.parent.mkdir(exist_ok=True)
        torch.save({"x": x.detach().cpu(), "indices": indices.cpu(), "weights": weights.cpu(), "block": block}, out)
        print("captured", out, tuple(x.shape), flush=True)
    return original(self, x, counts)


moe_module.MoE.forward = forward
out = Path(os.environ.get("VIDU_OUTPUT_DIR", ".")) / f"capture_{time.strftime('%H%M%S')}.mp4"
run(replace(example("avatar-pro", Path(os.environ["VIDU_MODEL_ROOT"]), out, duration=5.0), placement="resident"))
print("MoE calls", calls[0])
