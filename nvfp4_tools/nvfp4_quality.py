"""Expert-layer error on captured real inputs: current W4A8 vs simulated NVFP4, both against the bf16 weights.

Run (from this repository): CUDA_VISIBLE_DEVICES=1 python nvfp4_tools/nvfp4_quality.py captures/moe_block14_fwd20.pt
"""
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

NODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NODE))
from vidus3.engine.transformer.triton_ops.moe import combine, dispatch, grouped_w4a8_linear  # noqa: E402
from vidus3.engine.transformer.triton_ops.parts import grouped_w4a8_linear_parts  # noqa: E402

dev = torch.device("cuda", 0)
cap = torch.load(sys.argv[1])
block = cap["block"]
x = cap["x"].to(dev)
indices, weights = cap["indices"].to(dev), cap["weights"].to(dev)
root = Path(os.environ["VIDU_MODEL_ROOT"]) / "avatar-pro/backbone"  # needs bf16/ and quantized/


def load(kind, name):
    index = json.loads((root / kind / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(root / kind / index[name]), "pt", device="cpu") as f:
        return f.get_tensor(name)


p = f"vidu_blocks.{block}.x_mlp.experts."
w1 = torch.cat(load("bf16", p + "linear_fc1.weight").unbind(0), dim=-1).transpose(1, 2).contiguous().to(dev)  # [E, 1920, 4096]
w2 = torch.cat(load("bf16", p + "linear_fc2.weight").unbind(0), dim=1).transpose(1, 2).contiguous().to(dev)  # [E, 4096, 1920]
E = w1.shape[0]
tokens, top_k = indices.shape
print(f"block {block}: {tokens} tokens, top-{top_k} of {E} experts")

# Rows grouped by expert, as the kernels see them.
flat = indices.flatten()
order = torch.argsort(flat, stable=True)
token_of_row = order // top_k
counts = torch.bincount(flat, minlength=E).tolist()


def moe(fc1, fc2, act=None):
    """fc1/fc2: per-expert callables on fp32 [rows, K] -> [rows, N]; act quantizes activations (or None)."""
    out = torch.zeros(tokens, w2.shape[1], device=dev, dtype=torch.float64)
    start = 0
    for e, n in enumerate(counts):
        if n:
            rows = order[start:start + n]
            xe = x[token_of_row[start:start + n]].float()
            h = F.gelu(fc1(e, act(xe) if act else xe))
            y = fc2(e, act(h) if act else h)
            out.index_add_(0, rows // top_k, (y * weights.flatten()[rows, None]).double())
            start += n
    return out


E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev)


def fp4_round(v):
    # nearest E2M1 magnitude, ties to the even code (matches cvt.rn on Blackwell)
    a = v.abs().clamp(max=6.0)
    i = torch.bucketize(a, (E2M1[1:] + E2M1[:-1]) / 2, right=False)
    lo = (a - E2M1[(i - 1).clamp(min=0)]).abs(); hi = (E2M1[i] - a).abs()
    return torch.sign(v) * E2M1[i]


def nvfp4(t, group=16):
    """Fake-quantize the last axis: FP32 per-tensor (per row of t's leading axes) scale, E4M3 per 16, E2M1 values."""
    shape = t.shape
    g = t.float().reshape(*shape[:-1], shape[-1] // group, group)
    outer = g.abs().amax(dim=(-1, -2), keepdim=True).clamp(min=1e-12) / (6 * 448)
    block = (g.abs().amax(-1, keepdim=True) / 6 / outer).to(torch.float8_e4m3fn).float().clamp(min=2 ** -9)
    return (fp4_round(g / (block * outer)) * block * outer).reshape(shape)


def nvfp4_rows(t, group=16):
    return torch.stack([nvfp4(r, group) for r in t]) if t.ndim == 1 else nvfp4(t.unsqueeze(1), group).squeeze(1)


ref = moe(lambda e, a: a @ w1[e].float().T, lambda e, a: a @ w2[e].float().T)
norm = ref.norm()


def report(label, out):
    out = out.double()
    rel = ((out - ref).norm() / norm).item()
    cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    print(f"  {label:44s} rel err {rel:.4f}   cosine {cos:.6f}")


w1q = torch.stack([nvfp4(w1[e]) for e in range(E)])
w2q = torch.stack([nvfp4(w2[e]) for e in range(E)])
report("NVFP4 weights, bf16 activations (W4A16)", moe(lambda e, a: a @ w1q[e].T, lambda e, a: a @ w2q[e].T))
report("NVFP4 weights + NVFP4 activations (W4A4)",
       moe(lambda e, a: a @ w1q[e].T, lambda e, a: a @ w2q[e].T, act=lambda a: nvfp4_rows(a)))
report("bf16 weights, NVFP4 activations only",
       moe(lambda e, a: a @ w1[e].float().T, lambda e, a: a @ w2[e].float().T, act=lambda a: nvfp4_rows(a)))

# Shipping W4A8 checkpoint through the production kernels (merged column / fused row slices).
q = lambda name: load("quantized", p + name).to(dev)
fc1 = {a: q(f"linear_fc1.{a}") for a in ("weight", "group_scale", "channel_scale")}
fc1 = {a: torch.cat(v.unbind(0), dim=-1 if a == "channel_scale" else -2) for a, v in fc1.items()}
fc1["inv_smooth"] = q("linear_fc1.inv_smooth")
fc2 = {a: q(f"linear_fc2.{a}") for a in ("weight", "group_scale", "channel_scale", "inv_smooth")}
routing = dispatch(indices.to(torch.int32) if indices.dtype != torch.int32 else indices, E)
h = grouped_w4a8_linear(x, fc1["weight"], fc1["group_scale"], fc1["channel_scale"], fc1["inv_smooth"], routing, gather=True)
y = grouped_w4a8_linear_parts(F.gelu(h), fc2["weight"], fc2["group_scale"], fc2["channel_scale"], fc2["inv_smooth"], routing)
report("shipping W4A8 (production kernels)", combine(y, weights.to(y.dtype), routing))


def nvfp4_mse(t, group=16, factors=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)):
    """Weight fake-quant with a per-block scale search: amax/6 times the factor that minimises block MSE."""
    shape = t.shape
    g = t.float().reshape(*shape[:-1], shape[-1] // group, group)
    outer = g.abs().amax(dim=(-1, -2), keepdim=True).clamp(min=1e-12) / (6 * 448)
    best, best_err = None, None
    for f in factors:
        block = (g.abs().amax(-1, keepdim=True) * f / 6 / outer).to(torch.float8_e4m3fn).float().clamp(min=2 ** -9)
        deq = fp4_round(g / (block * outer)) * block * outer
        err = (deq - g).square().sum(-1, keepdim=True)
        if best is None:
            best, best_err = deq, err
        else:
            take = err < best_err
            best = torch.where(take, deq, best); best_err = torch.where(take, err, best_err)
    return best.reshape(shape)


w1m = torch.stack([nvfp4_mse(w1[e]) for e in range(E)])
w2m = torch.stack([nvfp4_mse(w2[e]) for e in range(E)])
report("MSE-scaled NVFP4 weights, bf16 activations", moe(lambda e, a: a @ w1m[e].T, lambda e, a: a @ w2m[e].T))
report("MSE-scaled NVFP4 weights + NVFP4 activations",
       moe(lambda e, a: a @ w1m[e].T, lambda e, a: a @ w2m[e].T, act=lambda a: nvfp4_rows(a)))
report("MSE W + NVFP4 act on fc1 input only",
       moe(lambda e, a: nvfp4_rows(a) @ w1m[e].T, lambda e, a: a @ w2m[e].T))
report("MSE W + NVFP4 act on fc2 input only",
       moe(lambda e, a: a @ w1m[e].T, lambda e, a: nvfp4_rows(a) @ w2m[e].T))


def hadamard(n):
    h = torch.ones(1, 1, device=dev)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / h.shape[0] ** 0.5


for size in (16, 32, 128):
    H = hadamard(size)
    rot = lambda t: (t.float().reshape(*t.shape[:-1], -1, size) @ H).reshape(t.shape)  # block-diagonal along K
    # (x H)(W H)^T = x W^T for orthonormal H.
    w1r = torch.stack([nvfp4_mse(rot(w1[e])) for e in range(E)])
    w2r = torch.stack([nvfp4_mse(rot(w2[e])) for e in range(E)])
    report(f"Hadamard-{size} + MSE W + NVFP4 activations",
           moe(lambda e, a: nvfp4_rows(rot(a)) @ w1r[e].T, lambda e, a: nvfp4_rows(rot(a)) @ w2r[e].T))
    report(f"Hadamard-{size} + MSE W, bf16 activations",
           moe(lambda e, a: rot(a) @ w1r[e].T, lambda e, a: rot(a) @ w2r[e].T))
