"""NVFP4 routed experts (local addition for VIDU_NVFP4_EXPERTS, not part of the upstream release).

Weights come from tools/quantize_nvfp4_experts.py: E2M1 codes [E, N, K/2] (low nibble = lower K),
E4M3 scales per 16 inputs [E, N, K/16] and one FP32 scale per expert matrix [E].
Activations are quantized per routed row the same way (FP32 row scale = amax / (6 * 448)) and the
product runs on Blackwell's block-scaled FP4 tensor cores through tl.dot_scaled.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from .moe import ExpertRouting, expert_tile_rows


@triton.jit
def _e2m1_code(v):
    """Nearest E2M1 code (sign in bit 3) for values already divided by their block scale."""
    a = tl.abs(v)
    mag = ((a > 0.25).to(tl.int32) + (a > 0.75).to(tl.int32) + (a > 1.25).to(tl.int32) + (a > 1.75).to(tl.int32)
           + (a > 2.5).to(tl.int32) + (a > 3.5).to(tl.int32) + (a > 5.0).to(tl.int32))
    return (mag | (((v < 0) & (mag > 0)).to(tl.int32) << 3)).to(tl.uint8)


@triton.jit
def quantize_rows_nvfp4(
    X, TOKEN_INDICES, CODES, SCALES, ROW_SCALE,
    K: tl.constexpr, GATHER: tl.constexpr, GELU: tl.constexpr, HALF: tl.constexpr,
):
    """One routed row: optional gather and GELU, then E2M1 codes [K/2], E4M3 scales [K/16], FP32 row scale."""
    row = tl.program_id(0)
    source = tl.load(TOKEN_INDICES + row).to(tl.int64) if GATHER else row.to(tl.int64)
    j = tl.arange(0, HALF)
    ok = j < K // 2
    even = tl.load(X + source * K + 2 * j, ok, other=0).to(tl.float32)
    odd = tl.load(X + source * K + 2 * j + 1, ok, other=0).to(tl.float32)
    if GELU:  # exact erf GELU, as F.gelu
        even = 0.5 * even * (1.0 + tl.math.erf(even * 0.7071067811865476))
        odd = 0.5 * odd * (1.0 + tl.math.erf(odd * 0.7071067811865476))
    # Blocks of 16 inputs = 8 (even, odd) pairs.
    e2 = tl.reshape(even, (HALF // 8, 8))
    o2 = tl.reshape(odd, (HALF // 8, 8))
    block_amax = tl.maximum(tl.max(tl.abs(e2), axis=1), tl.max(tl.abs(o2), axis=1))
    outer = tl.maximum(tl.max(block_amax, axis=0), 1.0e-12) / (6.0 * 448.0)
    scale = (block_amax / 6.0 / outer).to(tl.float8e4nv)
    s = tl.maximum(scale.to(tl.float32), 0.001953125)[:, None] * outer
    codes = _e2m1_code(e2 / s) | (_e2m1_code(o2 / s) << 4)
    tl.store(CODES + row.to(tl.int64) * (K // 2) + j, tl.reshape(codes, (HALF,)), ok)
    b = tl.arange(0, HALF // 8)
    tl.store(SCALES + row.to(tl.int64) * (K // 16) + b, scale, b < K // 16)
    tl.store(ROW_SCALE + row, outer)


@triton.jit
def quantize_rows_nvfp4_chunked(
    X, CODES, SCALES, ROW_SCALE, K: tl.constexpr, GELU: tl.constexpr, CHUNK: tl.constexpr,
):
    """Same output as quantize_rows_nvfp4 for wide rows: pass 1 finds the row amax, pass 2 writes CHUNK pairs at a time."""
    row = tl.program_id(0).to(tl.int64)
    amax = tl.zeros((), tl.float32)
    for start in range(0, K // 2, CHUNK):
        j = start + tl.arange(0, CHUNK)
        ok = j < K // 2
        even = tl.load(X + row * K + 2 * j, ok, other=0).to(tl.float32)
        odd = tl.load(X + row * K + 2 * j + 1, ok, other=0).to(tl.float32)
        if GELU:
            even = 0.5 * even * (1.0 + tl.math.erf(even * 0.7071067811865476))
            odd = 0.5 * odd * (1.0 + tl.math.erf(odd * 0.7071067811865476))
        amax = tl.maximum(amax, tl.maximum(tl.max(tl.abs(even), axis=0), tl.max(tl.abs(odd), axis=0)))
    outer = tl.maximum(amax, 1.0e-12) / (6.0 * 448.0)
    for start in range(0, K // 2, CHUNK):
        j = start + tl.arange(0, CHUNK)
        ok = j < K // 2
        even = tl.load(X + row * K + 2 * j, ok, other=0).to(tl.float32)
        odd = tl.load(X + row * K + 2 * j + 1, ok, other=0).to(tl.float32)
        if GELU:
            even = 0.5 * even * (1.0 + tl.math.erf(even * 0.7071067811865476))
            odd = 0.5 * odd * (1.0 + tl.math.erf(odd * 0.7071067811865476))
        e2 = tl.reshape(even, (CHUNK // 8, 8))
        o2 = tl.reshape(odd, (CHUNK // 8, 8))
        block_amax = tl.maximum(tl.max(tl.abs(e2), axis=1), tl.max(tl.abs(o2), axis=1))
        scale = (block_amax / 6.0 / outer).to(tl.float8e4nv)
        sc = tl.maximum(scale.to(tl.float32), 0.001953125)[:, None] * outer
        codes = _e2m1_code(e2 / sc) | (_e2m1_code(o2 / sc) << 4)
        tl.store(CODES + row * (K // 2) + j, tl.reshape(codes, (CHUNK,)), ok)
        b = start // 8 + tl.arange(0, CHUNK // 8)
        tl.store(SCALES + row * (K // 16) + b, scale, b < K // 16)
    tl.store(ROW_SCALE + row, outer)


@triton.jit
def grouped_nvfp4_matmul(
    CODES, SCALES, ROW_SCALE, W_CODES, W_SCALES, W_GLOBAL, OUTPUT, ROW_OFFSETS, TILE_OFFSETS,
    EXPERTS: tl.constexpr, N: tl.constexpr, K: tl.constexpr, SEARCH_STEPS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    tile = tl.program_id(1)
    if tile < tl.load(TILE_OFFSETS + EXPERTS):
        lower = 0
        upper = EXPERTS
        for _ in tl.static_range(SEARCH_STEPS):
            middle = (lower + upper) // 2
            go_right = tl.load(TILE_OFFSETS + middle) <= tile
            lower = tl.where(go_right, middle, lower)
            upper = tl.where(go_right, upper, middle)
        expert = lower.to(tl.int64)
        local_tile = tile - tl.load(TILE_OFFSETS + expert)
        first_row = tl.load(ROW_OFFSETS + expert)
        last_row = tl.load(ROW_OFFSETS + expert + 1)
        rows = first_row + local_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        columns = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        row_ok, column_ok = rows < last_row, columns < N
        w_rows = (expert * N + columns).to(tl.int64)
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for start in range(0, K, BLOCK_K):
            kb = start // 2 + tl.arange(0, BLOCK_K // 2)
            ks = start // 16 + tl.arange(0, BLOCK_K // 16)
            k_ok, s_ok = kb < K // 2, ks < K // 16
            # Scales are read as bytes so masked lanes are 0 (an FP8 zero): a zero code times a zero scale
            # contributes nothing, which lets BLOCK_K exceed a K that is only a multiple of 128.
            a = tl.load(CODES + rows[:, None].to(tl.int64) * (K // 2) + kb[None, :],
                        row_ok[:, None] & k_ok[None, :], other=0)
            a_s = tl.load(SCALES + rows[:, None].to(tl.int64) * (K // 16) + ks[None, :],
                          row_ok[:, None] & s_ok[None, :], other=0).to(tl.float8e4nv, bitcast=True)
            b = tl.load(W_CODES + w_rows[:, None] * (K // 2) + kb[None, :], column_ok[:, None] & k_ok[None, :], other=0)
            b_s = tl.load(W_SCALES + w_rows[:, None] * (K // 16) + ks[None, :],
                          column_ok[:, None] & s_ok[None, :], other=0).to(tl.float8e4nv, bitcast=True)
            accumulator = tl.dot_scaled(a, a_s, "e2m1", b.T, b_s, "e2m1", accumulator)
        row_scale = tl.load(ROW_SCALE + rows, row_ok, other=0)
        result = accumulator * row_scale[:, None] * tl.load(W_GLOBAL + expert)
        tl.store(OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :], result,
                 row_ok[:, None] & column_ok[None, :])


def quantize_nvfp4_rows(x: Tensor, rows: int, token_indices: Tensor | None, *, gelu: bool = False):
    k = x.shape[-1]
    if k % 16:
        raise ValueError("NVFP4 rows need a multiple of 16 inputs")
    codes = torch.empty((rows, k // 2), device=x.device, dtype=torch.uint8)
    scales = torch.empty((rows, k // 16), device=x.device, dtype=torch.float8_e4m3fn)
    row_scale = torch.empty(rows, device=x.device, dtype=torch.float32)
    if rows:
        half = triton.next_power_of_2(k // 2)
        if half > 2048 and token_indices is None:
            # Wide rows (dense MLP down-projections, K up to 24576): one register tile per row stops being correct.
            quantize_rows_nvfp4_chunked[(rows,)](x, codes, scales, row_scale, k, gelu, 1024, num_warps=8)
        else:
            if half > 2048:
                raise ValueError("Gathered NVFP4 rows support at most 4096 inputs")
            quantize_rows_nvfp4[(rows,)](
                x, token_indices if token_indices is not None else row_scale, codes, scales, row_scale,
                k, token_indices is not None, gelu, half, num_warps=4 if half <= 1024 else 8,
            )
    return codes, scales, row_scale


def grouped_nvfp4_linear(
    x: Tensor, w_codes: Tensor, w_scales: Tensor, w_global: Tensor, routing: ExpertRouting,
    *, gather: bool = False, gelu: bool = False,
) -> Tensor:
    """Routed rows of x (gathered from tokens if gather) times expert weights [E, N, K]; gelu applies to x first."""
    x = x.contiguous()
    experts, n, packed_k = w_codes.shape
    k = 2 * packed_k
    if x.shape[-1] != k:
        raise ValueError(f"Expected {k} input channels, got {x.shape[-1]}")
    rows = routing.token_indices.numel()
    output = torch.empty((rows, n), device=x.device, dtype=x.dtype)
    if rows:
        # 64x128x256 tiles: at ~100 rows per expert the GEMM is bound by reading the expert weights
        # (tests/nvfp4_tile_sweep.py: every tile shape lands at ~0.9 ms). Reuse the dispatch tiling when it is 64.
        block_m = expert_tile_rows(rows, experts)
        with torch.cuda.device(x.device):
            codes, scales, row_scale = quantize_nvfp4_rows(x, rows, routing.token_indices if gather else None, gelu=gelu)
            tile_offsets = routing.tile_offsets
            if block_m != 64:
                counts = routing.row_offsets[1:] - routing.row_offsets[:-1]
                tile_offsets = torch.zeros_like(routing.tile_offsets)
                tile_offsets[1:] = torch.cumsum((counts + 63) // 64, 0)
            row_tiles = min(rows, triton.cdiv(rows, 64) + experts - 1)
            grouped_nvfp4_matmul[(triton.cdiv(n, 128), row_tiles)](
                codes, scales.view(torch.uint8), row_scale, w_codes, w_scales.view(torch.uint8), w_global, output,
                routing.row_offsets, tile_offsets,
                experts, n, k, experts.bit_length(), 64, 128, 256, num_warps=4, num_stages=3,
            )
    return output


@triton.jit
def nvfp4_matmul(
    CODES, SCALES, ROW_SCALE, W_CODES, W_SCALES, W_GLOBAL, OUTPUT, M,
    N: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Dense rows [M, K] (NVFP4) times one weight matrix [N, K] (NVFP4); M is runtime so token counts do not recompile."""
    pid = tl.program_id(0)
    tiles_m, tiles_n = tl.cdiv(M, BLOCK_M), tl.cdiv(N, BLOCK_N)
    # Grouped launch order so consecutive programs reuse the same weight tiles from L2.
    group = pid // (GROUP_M * tiles_n)
    first_m = group * GROUP_M
    size_m = tl.minimum(tiles_m - first_m, GROUP_M)
    tile_m = first_m + (pid % (GROUP_M * tiles_n)) % size_m
    tile_n = (pid % (GROUP_M * tiles_n)) // size_m
    rows = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row_ok, column_ok = rows < M, columns < N
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for start in range(0, K, BLOCK_K):
        kb = start // 2 + tl.arange(0, BLOCK_K // 2)
        ks = start // 16 + tl.arange(0, BLOCK_K // 16)
        k_ok, s_ok = kb < K // 2, ks < K // 16
        a = tl.load(CODES + rows[:, None].to(tl.int64) * (K // 2) + kb[None, :], row_ok[:, None] & k_ok[None, :], other=0)
        a_s = tl.load(SCALES + rows[:, None].to(tl.int64) * (K // 16) + ks[None, :],
                      row_ok[:, None] & s_ok[None, :], other=0).to(tl.float8e4nv, bitcast=True)
        b = tl.load(W_CODES + columns[:, None].to(tl.int64) * (K // 2) + kb[None, :], column_ok[:, None] & k_ok[None, :], other=0)
        b_s = tl.load(W_SCALES + columns[:, None].to(tl.int64) * (K // 16) + ks[None, :],
                      column_ok[:, None] & s_ok[None, :], other=0).to(tl.float8e4nv, bitcast=True)
        accumulator = tl.dot_scaled(a, a_s, "e2m1", b.T, b_s, "e2m1", accumulator)
    row_scale = tl.load(ROW_SCALE + rows, row_ok, other=0)
    result = accumulator * row_scale[:, None] * tl.load(W_GLOBAL)
    tl.store(OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :], result, row_ok[:, None] & column_ok[None, :])


def nvfp4_tiles(m: int):
    """(BLOCK_M, BLOCK_N, BLOCK_K, warps, stages) for the dense NVFP4 GEMM (nvfp4_tools/nvfp4_dense_check.py sweep)."""
    return (128, 128, 128, 8, 3) if m >= 512 else (64, 128, 256, 4, 3)


def nvfp4_linear(x: Tensor, w_codes: Tensor, w_scales: Tensor, w_global: Tensor, *, gelu: bool = False,
                 tiles=None) -> Tensor:
    """x [..., K] (bf16) times W [N, K] stored as NVFP4; gelu applies to x before quantization."""
    n, packed_k = w_codes.shape
    k = 2 * packed_k
    if x.shape[-1] != k:
        raise ValueError(f"Expected {k} input channels, got {x.shape[-1]}")
    lead = x.shape[:-1]
    x2 = x.reshape(-1, k).contiguous()
    m = x2.shape[0]
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        with torch.cuda.device(x.device):
            codes, scales, row_scale = quantize_nvfp4_rows(x2, m, None, gelu=gelu)
            bm, bn, bk, warps, stages = tiles or nvfp4_tiles(m)
            grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
            nvfp4_matmul[grid](codes, scales.view(torch.uint8), row_scale, w_codes, w_scales.view(torch.uint8), w_global,
                               output, m, n, k, bm, bn, bk, 8, num_warps=warps, num_stages=stages)
    return output.reshape(*lead, n)

