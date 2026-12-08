"""Quantize Vidu S3 Pro routed experts from the bf16 export to NVFP4 (local tool, not part of the upstream release).

For each MoE block the four TP slices are merged (exact: bf16 has no per-slice scales) and stored as
  {p}linear_fc1.fp4    uint8 [E, 1920, 2048]  two E2M1 codes per byte, low nibble = lower K index
  {p}linear_fc1.scale  float8_e4m3fn [E, 1920, 256]  one scale per 16 inputs
  {p}linear_fc1.global float32 [E]  per-expert-matrix scale, amax / (6 * 448)
  {p}linear_fc2.*      same for [E, 4096, 1920]
where p = vidu_blocks.{i}.x_mlp.experts. Value = code * scale * global. Each 16-wide block scale is
amax/6 times the factor in FACTORS that minimises the block's squared error.

usage: quantize_nvfp4_experts.py <avatar-pro|editing-pro backbone/bf16 dir> <out dir>
"""
import json
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FACTORS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def quantize(w: torch.Tensor, group: int = 16):
    """w [E, N, K] (any float) on CUDA -> (codes uint8 [E, N, K/2], scale e4m3 [E, N, K/group], global f32 [E])."""
    grid = torch.tensor(E2M1, device=w.device)
    edges = (grid[1:] + grid[:-1]) / 2
    e, n, k = w.shape
    g = w.float().reshape(e, n, k // group, group)
    outer = g.abs().amax(dim=(1, 2, 3)).clamp(min=1e-12) / (6 * 448)  # [E]
    o = outer[:, None, None, None]
    amax = g.abs().amax(-1, keepdim=True)
    best_err = best_code = best_scale = None
    for f in FACTORS:
        scale = (amax * f / 6 / o).to(torch.float8_e4m3fn)
        s = scale.float().clamp(min=2 ** -9)
        v = g / (s * o)
        mag = torch.bucketize(v.abs().clamp(max=6.0), edges)  # 0..7, nearest; ties go up, rare
        deq = torch.sign(v) * grid[mag] * s * o
        err = (deq - g).square().sum(-1, keepdim=True)
        code = mag.to(torch.uint8) | ((v < 0) & (mag > 0)).to(torch.uint8) << 3
        if best_err is None:
            best_err, best_code, best_scale = err, code, scale
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_code = torch.where(take, code, best_code)
            best_scale = torch.where(take, scale.view(torch.uint8), best_scale.view(torch.uint8)).view(torch.float8_e4m3fn)
    code = best_code.reshape(e, n, k)
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    return packed.contiguous(), best_scale.reshape(e, n, k // group).contiguous(), outer.contiguous()


def dequantize(packed, scale, outer, group: int = 16):
    grid = torch.tensor(E2M1 + tuple(-v for v in E2M1), device=packed.device)
    codes = torch.stack([packed & 15, packed >> 4], -1).flatten(-2).long()
    vals = grid[codes]
    return vals * scale.float().repeat_interleave(group, -1) * outer[:, None, None]


def main():
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    dev = torch.device("cuda", 0)
    blocks = sorted({int(k.split(".")[1]) for k in index if ".x_mlp.experts." in k})
    weight_map, t0 = {}, time.time()
    for b in blocks:
        p = f"vidu_blocks.{b}.x_mlp.experts."
        tensors = {}
        for name, axis, transpose in (("linear_fc1", -1, True), ("linear_fc2", 1, True)):
            key = p + name + ".weight"
            with safe_open(str(source / index[key]), "pt", device="cpu") as f:
                slices = f.get_tensor(key)  # [4, E, in, out] split along out (fc1) or in (fc2)
            w = torch.cat(slices.to(dev).unbind(0), dim=axis)
            w = w.transpose(1, 2).contiguous() if transpose else w  # -> [E, out, in] = [E, N, K]
            parts = [quantize(w[i:i + 32]) for i in range(0, len(w), 32)]  # bounded GPU temporaries
            packed, scale, outer = (torch.cat(t) for t in zip(*parts))
            err = sum((dequantize(*q) - w[i * 32:(i + 1) * 32].float()).square().sum().item() for i, q in enumerate(parts))
            rel = (err ** 0.5) / w.float().norm().item()
            del parts
            tensors[p + name + ".fp4"], tensors[p + name + ".scale"], tensors[p + name + ".global"] = (
                packed.cpu(), scale.cpu(), outer.cpu())
            print(f"block {b:2d} {name}: [E,N,K]={tuple(w.shape)} weight rel err {rel:.4f}  ({time.time() - t0:.0f}s)",
                  flush=True)
            del w, slices
        filename = f"experts-block{b:02d}.safetensors"
        save_file(tensors, str(out / filename), metadata={"format": "nvfp4-e2m1-e4m3x16", "source": "bf16"})
        weight_map.update({k: filename for k in tensors})
    (out / "experts.index.json").write_text(json.dumps({"weight_map": weight_map, "factors": FACTORS}, indent=1))
    print("done", out)


if __name__ == "__main__":
    main()
