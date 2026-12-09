"""Run another test script as if on a smaller card (test harness only; the node is unchanged).

usage: VIDU_SIM_TOTAL_GIB=32 VIDU_SIM_USABLE_GIB=28 python nvfp4_tools/sim_card.py nvfp4_tools/render_avatar.py [args...]
The process gets a hard PyTorch cap of USABLE GiB, and torch.cuda.mem_get_info reports a TOTAL-GiB card with
USABLE minus what this process has reserved as free, so the node's auto placement plans for that card.
Host RAM is limited outside, with systemd-run --user --scope -p MemoryMax=...
"""
import os
import runpy
import sys

import torch

total = float(os.environ.get("VIDU_SIM_TOTAL_GIB", "32")) * 2**30
usable = float(os.environ.get("VIDU_SIM_USABLE_GIB", "28")) * 2**30
torch.cuda.set_per_process_memory_fraction(usable / torch.cuda.get_device_properties(0).total_memory, 0)
_real = torch.cuda.mem_get_info


def mem_get_info(device=None):
    real_free, _ = _real(device)
    return int(min(real_free, usable - torch.cuda.memory_reserved(device))), int(total)


torch.cuda.mem_get_info = mem_get_info
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
