"""Single-device placement and cancellation. Never patch global torch/Comfy state."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable
import os
import torch
from torch import nn


@dataclass(frozen=True)
class Policy:
    mode: str = "auto"
    check: Callable = lambda: None
    progress: Callable = lambda *_: None
    attention: str = "auto"
    live: bool = False
    headroom_gib: float = 0.0  # extra VRAM kept free for activations and KV cache (low-VRAM presets)


active = ContextVar("vidus3_policy", default=Policy())


@contextmanager
def running(policy):
    token = active.set(policy)
    try:
        yield
    finally:
        active.reset(token)


def footprint(module):
    return sum(t.numel() * t.element_size() for t in (*module.parameters(), *module.buffers()))


class ShardReader:
    """Bound the CPU working set when a Pro backbone is larger than physical RAM."""
    def __init__(self):
        self.buffers = [torch.empty(32 << 20, dtype=torch.uint8, device="cpu", pin_memory=True)
                        for _ in range(2)]
        self.events = [None, None]
        self.index = 0

    def copy(self, tensor, device):
        source = getattr(tensor, "_vidu_source", None)
        if source is None or not tensor.is_contiguous():
            return tensor.detach().to(device)
        filename, offset, identity = source
        data = torch.empty(tensor.shape, dtype=tensor.dtype, device=device)
        dest = data.view(torch.uint8).reshape(-1)
        with open(filename, "rb", buffering=0) as f:
            info = os.fstat(f.fileno())
            if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != identity:
                raise RuntimeError("模型文件在生成过程中发生了变化，请重新加载")
            f.seek(offset)
            for chunk in dest.split(self.buffers[0].numel()):
                active.get().check()
                i = self.index
                self.index = 1 - i
                if self.events[i] is not None:
                    self.events[i].synchronize()
                buf = self.buffers[i][:chunk.numel()]
                if f.readinto(memoryview(buf.numpy())) != chunk.numel():
                    raise EOFError("模型分片读取不完整，请检查磁盘和文件校验值")
                chunk.copy_(buf, non_blocking=True)
                self.events[i] = torch.cuda.current_stream(device).record_event()
        return data


@contextmanager
def stage_module(block, device, reader=None):
    """Retain the original mmap-backed CPU tensors, including nonpersistent buffers."""
    held = []
    try:
        for module in block.modules():
            for is_param, table in ((True, module._parameters), (False, module._buffers)):
                for key, tensor in table.items():
                    if tensor is None or tensor.device == device:
                        continue
                    held.append((table, key, tensor))
                    data = reader.copy(tensor, device) if reader is not None else tensor.detach().to(device)
                    table[key] = nn.Parameter(data, requires_grad=False) if is_param else data
        yield block
    finally:
        for table, key, tensor in reversed(held):
            table[key] = tensor


class StreamingBlocks(nn.ModuleList):
    def __init__(self, blocks, device, resident, reader=None):
        super().__init__(blocks)
        self.device = device
        self.resident = resident
        self.reader = reader

    def __iter__(self):
        for i, block in enumerate(super().__iter__()):
            active.get().check()
            if i < self.resident:
                yield block
            else:
                with stage_module(block, self.device, self.reader):
                    yield block


def place(model):
    """Run blocks in original order, keep a safe resident prefix and stream the remainder."""
    policy = active.get()
    model.eval().requires_grad_(False)
    # Triton on Windows may reject CUDA-graph pointers allocated by the
    # ComfyUI async pool. Never change the host allocator to work around it.
    model.capture_graphs = (model.device.type == "cuda" and os.name != "nt"
                            and torch.cuda.get_allocator_backend() == "native")
    if policy.mode == "resident" or model.device.type != "cuda" or getattr(model, "tp_group", None) is not None or getattr(model, "cp_group", None) is not None:
        model.to(device=model.device)
        return
    blocks = model.vidu_blocks
    for name, module in model.named_children():
        if name != "vidu_blocks":
            module.to(device=model.device)
    sizes = [footprint(block) for block in blocks]
    free, total = torch.cuda.mem_get_info(model.device)
    # Reserve activation, KV cache and one streamed block, separate from the weights.
    reserve = max(int(total * 0.20), 3 * 2**30)
    if policy.live:
        # Two stages, the VAE, and both sets of KV buffers coexist in live mode.
        reserve = max(reserve, (14 if getattr(model, "task", None) == "avatar" else 10) * 2**30)
    backbone = hasattr(model, "window_chunks") or hasattr(model, "cache_frames")
    if backbone and getattr(model, "task", None) == "avatar":
        # The 19-frame speech/video window fills after the first six chunks.
        # Leaving only the short-clip budget causes WDDM to page every denoise step.
        gib = 12 if getattr(model, "gemm_backend", None) == "w4a8" else 10
        reserve = max(reserve, (gib + (4 if policy.live else 0)) * 2**30)
    elif backbone and getattr(model, "gemm_backend", None) == "w4a8":
        reserve = max(reserve, 8 * 2**30)
    reserve += int(policy.headroom_gib * 2**30)
    budget = max(0, free - reserve - max(sizes, default=0))
    resident = 0
    if policy.mode != "stream":
        for size in sizes:
            if size > budget:
                break
            budget -= size
            resident += 1
    for i in range(resident):
        policy.check()
        blocks[i].to(device=model.device)
    if resident < len(blocks):
        model.capture_graphs = False
        reader = ShardReader() if os.name == "nt" and getattr(model, "gemm_backend", None) == "w4a8" else None
        model.vidu_blocks = StreamingBlocks(blocks, model.device, resident, reader)
    policy.progress("placement", resident, len(blocks))
