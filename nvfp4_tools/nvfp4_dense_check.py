"""Dense NVFP4 GEMM: correctness against a dequantised reference, tile sweep and timing (one GPU).

Run (from this repository): CUDA_VISIBLE_DEVICES=0 python nvfp4_tools/nvfp4_dense_check.py
"""
import sys
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantize_nvfp4_experts import dequantize, quantize  # noqa: E402
from vidus3.engine.transformer.triton_ops.nvfp4 import nvfp4_linear, quantize_nvfp4_rows  # noqa: E402

torch.manual_seed(0)
dev = torch.device("cuda", 0)
# (name, N, K) of the Avatar Pro dense layers after merging the four slices.
SHAPES = [("qkv", 12288, 4096), ("proj", 4096, 4096), ("mlp fc1", 16320, 4096), ("mlp fc2", 4096, 16320),
          ("x_mlp fc1", 24576, 4096), ("x_mlp fc2", 4096, 24576)]
ok = True


def deq_rows(codes, scales, row_scale):
    return dequantize(codes[None], scales[None], torch.ones(1, device=codes.device))[0] * row_scale[:, None]


for name, n, k in SHAPES:
    w = torch.randn(1, n, k, device=dev) * 0.02
    wc, ws, wg = quantize(w)
    wc, ws = wc[0], ws[0]
    for m in (37, 1000):
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        for gelu in (False, True):
            out = nvfp4_linear(x, wc, ws, wg, gelu=gelu).float()
            xin = torch.nn.functional.gelu(x.float()) if gelu else x.float()
            codes, scales, rs = quantize_nvfp4_rows(xin.to(torch.bfloat16) if gelu else x, m, None)
            # Reference: exactly the quantized operands, multiplied in FP32.
            ref = deq_rows(codes, scales, rs) @ (dequantize(wc[None], ws[None], wg)[0]).T
            err = ((out - ref).norm() / ref.norm()).item()
            exact = (xin @ w[0].T)
            q_err = ((out - exact).norm() / exact.norm()).item()
            good = err < 2e-2 if not gelu else err < 5e-2
            ok &= good
            print(f"{name:10s} m={m:5d} gelu={gelu!s:5s} kernel-vs-ref {err:.2e}  vs bf16 maths {q_err:.3f}  {'ok' if good else 'FAIL'}")

print("\ntiming (ms), M = 3096 video tokens:")
m = 3096
for name, n, k in SHAPES:
    w = torch.randn(1, n, k, device=dev) * 0.02
    wc, ws, wg = quantize(w)
    wc, ws = wc[0], ws[0]
    x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
    wb = w[0].to(torch.bfloat16)
    t_bf16 = triton.testing.do_bench(lambda: x @ wb.T)
    best = None
    for tiles in [(128, 128, 256, 8, 3), (128, 128, 128, 8, 3), (128, 256, 128, 8, 3), (64, 128, 256, 4, 3), (128, 64, 256, 4, 3), (256, 128, 128, 8, 3)]:
        try:
            t = triton.testing.do_bench(lambda: nvfp4_linear(x, wc, ws, wg, tiles=tiles))
        except Exception as e:  # out of shared memory etc.
            continue
        if best is None or t < best[0]:
            best = (t, tiles)
    t_default = triton.testing.do_bench(lambda: nvfp4_linear(x, wc, ws, wg))
    print(f"{name:10s} N={n:5d} K={k:5d}  bf16 cuBLAS {t_bf16:.3f}  nvfp4 default {t_default:.3f}  best {best[0]:.3f} {best[1]}")
print("ALL OK" if ok else "FAILED")
