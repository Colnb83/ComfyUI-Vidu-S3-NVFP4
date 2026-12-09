"""Profile the Pro backbone denoise steps on one card (t8star node pipeline, all blocks resident).

Run (from this repository): CUDA_VISIBLE_DEVICES=0 python nvfp4_tools/profile_backbone.py [model] [seconds]
The profiler runs only from the first to the last backbone step; kernels are grouped by kind.
"""
import collections
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

NODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NODE))
from vidus3.inference import run  # noqa: E402
from vidus3.request import example  # noqa: E402

model = sys.argv[1] if len(sys.argv) > 1 else "avatar-pro"
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
out = Path(os.environ.get("VIDU_OUTPUT_DIR", ".")) / f"profile_{model}_{seconds:g}s_{time.strftime('%H%M%S')}.mp4"

PROFILE = os.environ.get("VIDU_PROFILE", "1") == "1"  # VIDU_PROFILE=0 times the same window without the profiler


class _NoProfile:
    def start(self): pass
    def stop(self): pass
    def key_averages(self): return []


prof = profile(activities=[ProfilerActivity.CUDA]) if PROFILE else _NoProfile()
window = {}
t0 = time.time()


def progress(stage, done, total, *rest):
    # Backbone steps report "backbone i/N" with N > 1; the outer stage reports N == 1.
    if stage == "backbone" and total > 1 and done == 1 and "start" not in window:
        torch.cuda.synchronize()
        prof.start()
        window["start"], window["first"] = time.perf_counter(), done
    elif stage == "backbone" and total > 1 and done == total - 1 and "start" in window and "seconds" not in window:
        torch.cuda.synchronize()
        window["seconds"] = time.perf_counter() - window["start"]
        window["steps"] = done - window["first"]
        prof.stop()
    print(f"[{time.time() - t0:7.1f}s] {stage} {done}/{total}", flush=True)


job = replace(example(model, Path(os.environ["VIDU_MODEL_ROOT"]), out, duration=seconds), placement="resident")
run(job, progress=progress)

KINDS = (
    ("moe grouped gemm (W4A8 / NVFP4)", ("grouped_matmul", "grouped_nvfp4_matmul")),
    ("dense gemm (W4A8)", ("packed_matmul",)),
    ("activation quantize", ("quantize_rows", "quantize_expert_rows", "quantize_grouped_rows")),
    ("moe routing/combine", ("count_routes", "prefix_routes", "scatter_routes", "combine_routes", "topk", "sort")),
    ("attention", ("flash", "sage", "attn", "fmha", "sdpa", "softmax")),
    ("bf16 gemm (cublas)", ("gemm", "cutlass", "sm90", "sm100", "sm120", "nvjet", "cublas")),
    ("nccl", ("nccl",)),
)
totals, top = collections.Counter(), collections.Counter()
for event in prof.key_averages():
    us = event.device_time_total if hasattr(event, "device_time_total") else event.cuda_time_total
    if us <= 0:
        continue
    name = event.key
    kind = next((k for k, pats in KINDS if any(p in name.lower() for p in pats)), "other (elementwise/norm/copy)")
    totals[kind] += us
    top[name] += us
gpu = sum(totals.values()) / 1e6
print(f"\nwindow {window.get('seconds', 0):.1f}s over {window.get('steps')} steps "
      f"({window.get('seconds', 0) / max(window.get('steps', 1), 1):.2f} s/step); kernel time {gpu:.1f}s")
for kind, us in totals.most_common():
    print(f"  {kind:34s} {us / 1e6:7.2f}s  {100 * us / 1e6 / gpu:5.1f}%")
print("\ntop kernels:")
for name, us in top.most_common(20):
    print(f"  {us / 1e6:7.2f}s  {name[:110]}")
