"""Fused row-slice W4A8 kernels vs the per-slice path (quantize + GEMM per slice, summed in fp32).

Run (from this repository): CUDA_VISIBLE_DEVICES=0 python nvfp4_tools/parts_check.py
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidus3.engine.transformer.triton_ops.moe import dispatch, grouped_w4a8_linear  # noqa: E402
from vidus3.engine.transformer.triton_ops.parts import grouped_w4a8_linear_parts, w4a8_linear_parts  # noqa: E402
from vidus3.engine.transformer.triton_ops.w4a8 import w4a8_linear  # noqa: E402

torch.manual_seed(0)
dev = torch.device("cuda", 0)
P = 4


def weights(*lead, n, kp):
    return (torch.randint(0, 256, (*lead, n, kp // 2), device=dev, dtype=torch.uint8),
            torch.randint(1, 16, (*lead, n, kp // 16), device=dev, dtype=torch.uint8),
            torch.rand(*lead, n, device=dev) * 1e-3 + 1e-4,
            torch.rand(*lead, kp, device=dev) + 0.5)


def timed(fn):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(10):
        out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t) / 10 * 1e3


ok = True
for m, k_part, n in ((17, 1024, 4096), (8192, 1024, 4096), (8192, 6144, 4096)):
    x = torch.randn(m, P * k_part, device=dev, dtype=torch.bfloat16)
    w, g, c, s = weights(P, n=n, kp=k_part)

    def ref():
        return sum(w4a8_linear(x[:, i * k_part:(i + 1) * k_part].contiguous(), w[i], g[i], c[i], s[i]).float()
                   for i in range(P))

    r, t_ref = timed(ref)
    f, t_fused = timed(lambda: w4a8_linear_parts(x, w, g, c, s))
    rel = ((f.float() - r).norm() / r.norm()).item()
    ok &= rel < 5e-3
    print(f"dense m={m} k={P}x{k_part} n={n}: rel {rel:.1e}  per-slice {t_ref:.2f} ms  fused {t_fused:.2f} ms")

E, top_k, hidden, k_part = 256, 8, 4096, 512
for tokens in (64, 8192):
    x = torch.randn(tokens * top_k, P * k_part, device=dev, dtype=torch.bfloat16)  # expert-ordered rows (fc2 input)
    routing = dispatch(torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(tokens)]), E)
    w, g, c, s = weights(P, E, n=hidden, kp=k_part)
    s = s.reshape(P, E, k_part)

    def ref():
        return sum(grouped_w4a8_linear(x[:, i * k_part:(i + 1) * k_part].contiguous(), w[i], g[i], c[i], s[i],
                                       routing).float() for i in range(P))

    r, t_ref = timed(ref)
    f, t_fused = timed(lambda: grouped_w4a8_linear_parts(x, w, g, c, s, routing))
    rel = ((f.float() - r).norm() / r.norm()).item()
    ok &= rel < 5e-3
    print(f"grouped tokens={tokens} k={P}x{k_part} n={hidden}: rel {rel:.1e}  per-slice {t_ref:.2f} ms  fused {t_fused:.2f} ms")
print("ALL OK" if ok else "FAILED")
