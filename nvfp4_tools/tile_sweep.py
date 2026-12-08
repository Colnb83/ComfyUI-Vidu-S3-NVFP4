"""Sweep tile sizes for the W4A8 dense and grouped GEMMs at Avatar Pro shapes. Results must be bit-identical.

Run (from this repository): CUDA_VISIBLE_DEVICES=0 python nvfp4_tools/tile_sweep.py
"""
import sys
import time
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidus3.engine.transformer.triton_ops import moe as M  # noqa: E402
from vidus3.engine.transformer.triton_ops import w4a8 as W  # noqa: E402

dev = torch.device("cuda", 0)
torch.manual_seed(0)


def bench(fn, reps=10):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1e3


CONFIGS = [(16, 64, 128, 4, 3), (32, 64, 128, 4, 3), (64, 64, 128, 4, 3), (64, 128, 128, 4, 3), (64, 128, 128, 8, 3),
           (128, 64, 128, 4, 3), (128, 128, 128, 8, 3), (128, 128, 64, 8, 4), (128, 256, 64, 8, 3), (256, 128, 64, 8, 3)]

print("dense packed_matmul")
for m, k, n in ((5632, 4096, 3072), (5632, 1024, 4096), (5632, 4096, 16320), (5632, 4096, 4096)):
    padded = (k + 127) // 128 * 128
    q = torch.randint(-127, 128, (m, padded), device=dev, dtype=torch.int8)
    rs = torch.rand(m, device=dev)
    w = torch.randint(0, 256, (n, padded // 2), device=dev, dtype=torch.uint8)
    g = torch.randint(1, 16, (n, padded // 16), device=dev, dtype=torch.uint8)
    c = torch.rand(n, device=dev)
    ref = None
    for bm, bn, bk, warps, stages in CONFIGS:
        out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
        run = lambda: W.packed_matmul[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            q, rs, w, g, c, out, m, n, padded, bm, bn, bk, num_warps=warps, num_stages=stages, enable_fp_fusion=False)
        try:
            ms = bench(run)
        except Exception as e:  # out of shared memory etc.
            print(f"  m={m} k={k} n={n} {bm}x{bn}x{bk} w{warps} s{stages}: {type(e).__name__}"); continue
        same = ref is None or torch.equal(out, ref)
        ref = out.clone() if ref is None else ref
        print(f"  m={m} k={k} n={n} {bm}x{bn}x{bk} w{warps} s{stages}: {ms:6.3f} ms {2*m*padded*n/ms/1e9:5.0f} TOPS {'' if same else 'MISMATCH'}")

print("grouped_matmul (256 experts, top-8)")
E = 256
for tokens, k, n in ((5632, 4096, 2048), (5632, 2048, 4096)):
    routing = M.dispatch(torch.stack([torch.randperm(E, device=dev)[:8] for _ in range(tokens)]), E)
    rows = routing.token_indices.numel()
    padded = k
    q = torch.randint(-127, 128, (rows, padded), device=dev, dtype=torch.int8)
    rs = torch.rand(rows, device=dev)
    w = torch.randint(0, 256, (E, n, padded // 2), device=dev, dtype=torch.uint8)
    g = torch.randint(1, 16, (E, n, padded // 16), device=dev, dtype=torch.uint8)
    c = torch.rand(E, n, device=dev)
    ref = None
    for bm, bn, bk, warps, stages in CONFIGS:
        if bm not in (16, 32, 64, 128):
            continue
        # Tile offsets depend on BLOCK_M: rebuild the routing prefix for this tile height.
        counts = torch.bincount(routing.expert_indices.long(), minlength=E)
        tiles = (counts + bm - 1) // bm
        tile_offsets = torch.zeros(E + 1, device=dev, dtype=torch.int32); tile_offsets[1:] = tiles.cumsum(0)
        out = torch.empty(rows, n, device=dev, dtype=torch.bfloat16)
        row_tiles = min(rows, triton.cdiv(rows, bm) + E - 1)
        col_tiles = triton.cdiv(n, bn)
        grid = (col_tiles, row_tiles) if bm == 64 else (row_tiles, col_tiles)
        run = lambda: M.grouped_matmul[grid](q, rs, w, g, c, out, routing.row_offsets, tile_offsets, E, n, padded,
                                             E.bit_length(), bm, bn, bk, num_warps=warps, num_stages=stages,
                                             enable_fp_fusion=False)
        try:
            ms = bench(run)
        except Exception as e:
            print(f"  rows={rows} k={k} n={n} {bm}x{bn}x{bk} w{warps} s{stages}: {type(e).__name__}"); continue
        same = ref is None or torch.equal(out, ref)
        ref = out.clone() if ref is None else ref
        print(f"  rows={rows} k={k} n={n} {bm}x{bn}x{bk} w{warps} s{stages}: {ms:6.3f} ms {2*rows*padded*n/ms/1e9:5.0f} TOPS {'' if same else 'MISMATCH'}")
