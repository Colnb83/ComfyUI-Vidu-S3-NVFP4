"""Fused W4A8 row-parallel projections for a four-way TP export run on one device.

Added for VIDU_MERGE_SLICES=1 (not part of the upstream release). A row-parallel
layer stores P slices, each with its own input smoothing, per-row activation scale
and per-channel weight scale, so the slices cannot be merged into one matrix.
Instead one kernel quantizes every slice of a row and one GEMM loops over the
slices, scaling each slice's exact INT32 accumulator and summing in FP32. This
replaces P quantize launches, P GEMM launches, P-1 bf16 adds and the input chunk
copies of the per-slice path, and rounds once instead of after every slice.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from .moe import ExpertRouting, expert_tile_rows


@triton.jit
def quantize_rows_parts(
    X, TOKEN_INDICES, EXPERT_INDICES, INV_SMOOTH, QUANTIZED, ROW_SCALE,
    K: tl.constexpr, PART_K: tl.constexpr, PADDED_K: tl.constexpr, PARTS: tl.constexpr, EXPERTS_STRIDE: tl.constexpr,
    GROUPED: tl.constexpr, GATHER: tl.constexpr, BLOCK: tl.constexpr,
):
    # Program (row, part). X row has K = PARTS * PART_K values; slice p is columns [p*PART_K, (p+1)*PART_K).
    row = tl.program_id(0)
    part = tl.program_id(1)
    source = tl.load(TOKEN_INDICES + row) if GATHER else row
    columns = tl.arange(0, BLOCK)
    values = tl.load(X + source.to(tl.int64) * K + part * PART_K + columns, columns < PART_K, other=0).to(tl.float32)
    if GROUPED:
        expert = tl.load(EXPERT_INDICES + row).to(tl.int64)
        smooth = INV_SMOOTH + (part * EXPERTS_STRIDE + expert) * PADDED_K
    else:
        smooth = INV_SMOOTH + part * PADDED_K
    values = values * tl.load(smooth + columns, columns < PART_K, other=0)
    scale = tl.maximum(tl.max(tl.abs(values), axis=0), 1.0e-8) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    tl.store(QUANTIZED + (row.to(tl.int64) * PARTS + part) * PADDED_K + columns, quantized, columns < PADDED_K)
    tl.store(ROW_SCALE + row * PARTS + part, scale)


@triton.jit
def _slice_product(QUANTIZED, WEIGHT, GROUP_SCALE, rows, row_ok, columns, column_ok, weight_row,
                   part, PARTS: tl.constexpr, PADDED_K: tl.constexpr, BLOCK_M: tl.constexpr,
                   BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    lanes = tl.arange(0, BLOCK_K)
    accumulator = tl.full((BLOCK_M, BLOCK_N), 0, tl.int32)
    for start in range(0, PADDED_K, BLOCK_K):
        k = start + lanes
        a = tl.load(QUANTIZED + (rows[:, None].to(tl.int64) * PARTS + part) * PADDED_K + k[None, :],
                    row_ok[:, None], other=0)
        byte = (k // 128) * 64 + k % 64
        packed = tl.load(WEIGHT + weight_row[None, :] * (PADDED_K // 2) + byte[:, None],
                         column_ok[None, :], other=0).to(tl.int32)
        nibble = (packed >> (((k % 128) // 64) * 4)[:, None]) & 15
        scale = tl.load(GROUP_SCALE + weight_row[None, :] * (PADDED_K // 16) + (k // 16)[:, None],
                        column_ok[None, :], other=0).to(tl.int32)
        magnitude = (nibble & 7) * scale
        b = tl.where((nibble & 8) != 0, -magnitude, magnitude).to(tl.int8)
        accumulator = tl.dot(a, b, accumulator, out_dtype=tl.int32)
    return accumulator


@triton.jit
def packed_matmul_parts(
    QUANTIZED, ROW_SCALE, WEIGHT, GROUP_SCALE, CHANNEL_SCALE, OUTPUT,
    M: tl.constexpr, N: tl.constexpr, PADDED_K: tl.constexpr, PARTS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_ok, column_ok = rows < M, columns < N
    result = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for part in tl.static_range(PARTS):
        weight_row = (part * N + columns).to(tl.int64)
        accumulator = _slice_product(QUANTIZED, WEIGHT, GROUP_SCALE, rows, row_ok, columns, column_ok, weight_row,
                                     part, PARTS, PADDED_K, BLOCK_M, BLOCK_N, BLOCK_K)
        row_scale = tl.load(ROW_SCALE + rows * PARTS + part, row_ok, other=0)
        channel_scale = tl.load(CHANNEL_SCALE + part * N + columns, column_ok, other=0)
        result += (accumulator.to(tl.float32) * row_scale[:, None]) * channel_scale[None, :]
    tl.store(OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :], result,
             row_ok[:, None] & column_ok[None, :])


@triton.jit
def grouped_matmul_parts(
    QUANTIZED, ROW_SCALE, WEIGHT, GROUP_SCALE, CHANNEL_SCALE, OUTPUT, ROW_OFFSETS, TILE_OFFSETS,
    EXPERTS: tl.constexpr, N: tl.constexpr, PADDED_K: tl.constexpr, PARTS: tl.constexpr, SEARCH_STEPS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    tile = tl.program_id(1 if BLOCK_M == 64 else 0)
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
        columns = tl.program_id(0 if BLOCK_M == 64 else 1) * BLOCK_N + tl.arange(0, BLOCK_N)
        row_ok, column_ok = rows < last_row, columns < N
        result = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for part in tl.static_range(PARTS):
            # Weight layout [PARTS, EXPERTS, N, PADDED_K / 2].
            weight_row = ((part * EXPERTS + expert) * N + columns).to(tl.int64)
            accumulator = _slice_product(QUANTIZED, WEIGHT, GROUP_SCALE, rows, row_ok, columns, column_ok,
                                         weight_row, part, PARTS, PADDED_K, BLOCK_M, BLOCK_N, BLOCK_K)
            row_scale = tl.load(ROW_SCALE + rows * PARTS + part, row_ok, other=0)
            channel_scale = tl.load(CHANNEL_SCALE + (part * EXPERTS + expert) * N + columns, column_ok, other=0)
            result += (accumulator.to(tl.float32) * row_scale[:, None]) * channel_scale[None, :]
        tl.store(OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :], result,
                 row_ok[:, None] & column_ok[None, :])


def _quantize(x, inv_smooth, rows, parts, padded_k, *, routing=None, gather=False):
    part_k = x.shape[-1] // parts
    quantized = torch.empty((rows, parts * padded_k), device=x.device, dtype=torch.int8)
    row_scale = torch.empty((rows, parts), device=x.device, dtype=torch.float32)
    block = triton.next_power_of_2(padded_k)
    grouped = routing is not None
    dummy = row_scale  # unused pointer when not grouped
    quantize_rows_parts[(rows, parts)](
        x, routing.token_indices if grouped else dummy, routing.expert_indices if grouped else dummy,
        inv_smooth, quantized, row_scale, x.shape[-1], part_k, padded_k, parts,
        inv_smooth.shape[1] if grouped else 1, grouped, gather, block,
        num_warps=8 if block >= 8192 else 4, enable_fp_fusion=False,
    )
    return quantized, row_scale


def w4a8_linear_parts(x: Tensor, weight: Tensor, group_scale: Tensor, channel_scale: Tensor, inv_smooth: Tensor) -> Tensor:
    """x [..., P*k]; weight [P, N, Kp/2], group_scale [P, N, Kp/16], channel_scale [P, N], inv_smooth [P, Kp]."""
    parts, n, packed_k = weight.shape
    padded_k = 2 * packed_k
    if x.shape[-1] % parts or x.shape[-1] // parts > padded_k:
        raise ValueError(f"Row slices: input width {x.shape[-1]} does not split into {parts} slices of <= {padded_k}")
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    m = flat.shape[0]
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        with torch.cuda.device(x.device):
            quantized, row_scale = _quantize(flat, inv_smooth, m, parts, padded_k)
            # The FP32 slice sum doubles the accumulator registers: 64x64 tiles beat larger ones here
            # (5632 rows: 123 -> ~320 TOPS; 256x128 spills). Bit-identical for every tile choice.
            import os
            bm, bn, bk, warps, stages = ((64, 64, 128, 4, 3) if os.environ.get("VIDU_GEMM_TILES") == "1" and m >= 256
                                         else (16, 64, 128, 4, 3))
            packed_matmul_parts[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                quantized, row_scale, weight, group_scale, channel_scale, output,
                m, n, padded_k, parts, bm, bn, bk, num_warps=warps, num_stages=stages, enable_fp_fusion=False,
            )
    return output.reshape(*x.shape[:-1], n)


def grouped_w4a8_linear_parts(
    x: Tensor, weight: Tensor, group_scale: Tensor, channel_scale: Tensor, inv_smooth: Tensor,
    routing: ExpertRouting, *, gather: bool = False,
) -> Tensor:
    """weight [P, E, N, Kp/2], group_scale [P, E, N, Kp/16], channel_scale [P, E, N], inv_smooth [P, E, Kp]."""
    x = x.contiguous()
    parts, experts, n, packed_k = weight.shape
    padded_k = 2 * packed_k
    if x.shape[-1] % parts or x.shape[-1] // parts > padded_k:
        raise ValueError(f"Row slices: input width {x.shape[-1]} does not split into {parts} slices of <= {padded_k}")
    rows = routing.token_indices.numel()
    output = torch.empty((rows, n), device=x.device, dtype=x.dtype)
    if rows:
        block_m = expert_tile_rows(rows, experts)
        row_tiles = min(rows, triton.cdiv(rows, block_m) + experts - 1)
        col_tiles = triton.cdiv(n, 64)
        grid = (col_tiles, row_tiles) if block_m == 64 else (row_tiles, col_tiles)
        with torch.cuda.device(x.device):
            quantized, row_scale = _quantize(x, inv_smooth, rows, parts, padded_k, routing=routing, gather=gather)
            grouped_matmul_parts[grid](
                quantized, row_scale, weight, group_scale, channel_scale, output,
                routing.row_offsets, routing.tile_offsets, experts, n, padded_k, parts, experts.bit_length(),
                block_m, 64, 128, num_warps=4, num_stages=3, enable_fp_fusion=False,
            )
    return output
