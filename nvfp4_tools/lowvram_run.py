"""Run the official example for a Pro model and report peak VRAM per stage (pair with sim_card.py).

usage: VIDU_MODEL_ROOT=<models/Vidu-S3> python nvfp4_tools/lowvram_run.py <avatar-pro|editing-pro> <speedups> <out.mp4>
       [placement auto|stream|resident] [text_device auto|cpu|cuda] [headroom GiB]
"""
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this repository
from vidus3.inference import run  # noqa: E402
from vidus3.request import example  # noqa: E402

model, speedups, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
placement = sys.argv[4] if len(sys.argv) > 4 else "auto"
text_device = sys.argv[5] if len(sys.argv) > 5 else "auto"
headroom = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
job = replace(example(model, Path(os.environ["VIDU_MODEL_ROOT"]), out), speedups=speedups, placement=placement,
              text_device=text_device, headroom_gib=headroom, seed=42)
t0 = time.time()
try:
    result = run(job, progress=lambda s, d, t, *_: print(f"[{time.time() - t0:6.1f}s] {s} {d}/{t}", flush=True))
    status = result["status"]
except Exception as e:  # report the failure point, then re-raise for the traceback
    print(f"FAILED after {time.time() - t0:.1f}s: {type(e).__name__}: {str(e)[:300]}", flush=True)
    raise
report = json.loads(out.with_suffix(".json").read_text()) if out.with_suffix(".json").exists() else {}
for rank in report.get("ranks", []):
    for st in rank.get("stages", []):
        print(f"  stage {st.get('name', '?'):16s} peak reserved {st.get('peak_reserved_bytes', 0) / 2**30:5.1f} GiB")
print(f"done {status} {time.time() - t0:.1f}s {model} {speedups} placement={placement} headroom={headroom} text={report.get('text_device', text_device)}")
