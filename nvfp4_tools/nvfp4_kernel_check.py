"""NVFP4 grouped expert kernel vs a torch reference with identical quantization; speed vs the W4A8 kernels.

Run (from this repository): CUDA_VISIBLE_DEVICES=0 python nvfp4_tools/nvfp4_kernel_check.py
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

NODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantize_nvfp4_experts import dequantize, quantize  # noqa: E402
from vidus3.engine.transformer.triton_ops.moe import dispatch, grouped_w4a8_linear  # noqa: E402
from vidus3.engine.transformer.triton_ops.nvfp4 import grouped_nvfp4_linear, quantize_nvfp4_rows  # noqa: E402

dev = torch.device("cuda", 0)
torch.manual_seed(0)
E, top_k = 256, 8


def bench(fn, reps=10):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1e3


ok = True
for tokens, k, n, gather, gelu in ((3096, 4096, 1920, True, False), (3096, 1920, 4096, False, True), (40, 4096, 1920, True, False)):
    routing = dispatch(torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(tokens)]).to(torch.int32), E)
    rows = routing.token_indices.numel()
    x = torch.randn(tokens if gather else rows, k, device=dev, dtype=torch.bfloat16)
    w = torch.randn(E, n, k, device=dev) * 0.02
    wq = [quantize(w[i:i + 32]) for i in range(0, E, 32)]
    w_codes, w_scales, w_global = (torch.cat(t) for t in zip(*wq))
    out = grouped_nvfp4_linear(x, w_codes, w_scales, w_global, routing, gather=gather, gelu=gelu)
    # Reference: the kernel's own activation codes, dequantized in torch, times dequantized weights, per expert.
    codes, scales, row_scale = quantize_nvfp4_rows(x, rows, routing.token_indices if gather else None, gelu=gelu)
    a = dequantize(codes[None], scales[None], torch.ones(1, device=dev))[0] * row_scale[:, None]
    wd = torch.cat([dequantize(*q) for q in wq])
    ref = torch.empty(rows, n, device=dev)
    offsets = routing.row_offsets.tolist()
    for e in range(E):
        lo, hi = offsets[e], offsets[e + 1]
        if hi > lo:
            ref[lo:hi] = a[lo:hi] @ wd[e].T
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    # And against unquantized maths, to see the total quantization error.
    src = x[routing.token_indices.long()] if gather else x
    src = F.gelu(src.float()) if gelu else src.float()
    exact = torch.empty(rows, n, device=dev)
    for e in range(E):
        lo, hi = offsets[e], offsets[e + 1]
        if hi > lo:
            exact[lo:hi] = src[lo:hi] @ w[e].T
    qerr = ((out.float() - exact).norm() / exact.norm()).item()
    ok &= rel < 1e-2
    ms = bench(lambda: grouped_nvfp4_linear(x, w_codes, w_scales, w_global, routing, gather=gather, gelu=gelu))
    # W4A8 kernel at the same shape (random weights; timing only).
    kp = (k + 127) // 128 * 128
    w8 = torch.randint(0, 256, (E, n, kp // 2), device=dev, dtype=torch.uint8)
    g8 = torch.randint(1, 16, (E, n, kp // 16), device=dev, dtype=torch.uint8)
    c8, s8 = torch.rand(E, n, device=dev), torch.rand(E, kp, device=dev)
    xs = x if not gelu else x
    ms8 = bench(lambda: grouped_w4a8_linear(xs, w8, g8, c8, s8, routing, gather=gather))
    print(f"tokens={tokens} rows={rows} k={k} n={n} gather={gather} gelu={gelu}: kernel vs ref {rel:.1e}, "
          f"vs unquantized {qerr:.3f} | nvfp4 {ms:.2f} ms ({2*rows*k*n/ms/1e9:.0f} TOPS) vs w4a8 {ms8:.2f} ms")
print("ALL OK" if ok else "FAILED")
