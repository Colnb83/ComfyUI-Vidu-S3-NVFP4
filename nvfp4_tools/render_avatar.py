"""Render an Avatar Pro clip from a first frame, driving audio and prompt timeline (one card, t8star pipeline).

usage: render_avatar.py image audio prompt.json seconds out.mp4 [seed] [resolution] [precision quantized|bf16]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this repository
import os  # noqa: E402
MODELS = Path(os.environ["VIDU_MODEL_ROOT"])  # your models/Vidu-S3 folder
import torch  # noqa: E402
if os.environ.get("VIDU_MAX_GIB"):  # hard VRAM cap, e.g. on the card that drives the display
    torch.cuda.set_per_process_memory_fraction(float(os.environ["VIDU_MAX_GIB"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
from vidus3.inference import run  # noqa: E402
from vidus3.request import Request  # noqa: E402

image, audio, prompt, seconds, out = sys.argv[1:6]
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 42
resolution = sys.argv[7] if len(sys.argv) > 7 else "512"
precision = sys.argv[8] if len(sys.argv) > 8 else "quantized"
t0 = time.time()
job = Request("avatar-pro", MODELS, Path(out).resolve(), Path(prompt).read_text(encoding="utf-8"),
              image=Path(image), audio=Path(audio), duration=float(seconds), seed=seed, resolution=resolution,
              precision=precision, placement="stream" if precision == "bf16" or resolution not in ("512", "384") else "auto")
result = run(job, progress=lambda stage, done, total, *_: print(f"[{time.time() - t0:6.1f}s] {stage} {done}/{total}", flush=True))
print("done", result["status"], f"{time.time() - t0:.1f}s", out)
