"""Time NVFP4 quantize vs GEMM separately and sweep GEMM tiles (3096 tokens, top-8 of 256)."""
import sys, time
from pathlib import Path
import torch, triton
NODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NODE))
from vidus3.engine.transformer.triton_ops.moe import dispatch  # noqa: E402
from vidus3.engine.transformer.triton_ops import nvfp4 as N  # noqa: E402
dev = torch.device("cuda", 0); torch.manual_seed(0); E = 256


def bench(fn, reps=20):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps * 1e3


tokens = 3096
idx = torch.stack([torch.randperm(E, device=dev)[:8] for _ in range(tokens)]).to(torch.int32)
routing = dispatch(idx, E); rows = routing.token_indices.numel()
counts = routing.row_offsets[1:] - routing.row_offsets[:-1]
for k, n, gather in ((4096, 1920, True), (1920, 4096, False)):
    x = torch.randn(tokens if gather else rows, k, device=dev, dtype=torch.bfloat16)
    wc = torch.randint(0, 256, (E, n, k // 2), device=dev, dtype=torch.uint8)
    ws = (torch.rand(E, n, k // 16, device=dev) + .5).to(torch.float8_e4m3fn); wg = torch.rand(E, device=dev)
    q = lambda: N.quantize_nvfp4_rows(x, rows, routing.token_indices if gather else None)
    print(f"k={k} n={n}: quantize {bench(q):.3f} ms")
    codes, scales, rs = q()
    out = torch.empty(rows, n, device=dev, dtype=torch.bfloat16)
    for bm, bn, bk, w, s in ((64,128,256,4,3),(64,64,256,4,3),(64,128,512,8,2),(64,64,512,4,3),(128,128,256,8,3),(128,64,256,4,3),(128,128,256,4,3),(32,128,256,4,3),(32,64,512,4,3)):
        to = torch.zeros(E + 1, device=dev, dtype=torch.int32); to[1:] = torch.cumsum((counts + bm - 1) // bm, 0)
        rt = min(rows, triton.cdiv(rows, bm) + E - 1)
        try:
            f = lambda: N.grouped_nvfp4_matmul[(triton.cdiv(n, bn), rt)](codes, scales.view(torch.uint8), rs, wc, ws.view(torch.uint8), wg, out, routing.row_offsets, to, E, n, k, E.bit_length(), bm, bn, bk, num_warps=w, num_stages=s)
            ms = bench(f); print(f"   gemm {bm}x{bn}x{bk} w{w} s{s}: {ms:.3f} ms {2*rows*k*n/ms/1e9:.0f} TOPS")
        except Exception as e:
            print(f"   gemm {bm}x{bn}x{bk} w{w} s{s}: {type(e).__name__} {str(e).splitlines()[0][:100] if str(e) else ''}")
