"""Render an Editing Pro clip from a source video and a single static prompt (one card, t8star pipeline).

usage: render_edit.py source.mp4 prompt.txt out.mp4 [seed]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this repository
import os  # noqa: E402
MODELS = Path(os.environ["VIDU_MODEL_ROOT"])  # your models/Vidu-S3 folder
from vidus3.inference import run  # noqa: E402
from vidus3.request import Request  # noqa: E402

source, prompt, out = sys.argv[1:4]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
t0 = time.time()
job = Request("editing-pro", MODELS, Path(out).resolve(), Path(prompt).read_text(encoding="utf-8"),
              video=Path(source), seed=seed, keep_audio=True)
result = run(job, progress=lambda stage, done, total, *_: print(f"[{time.time() - t0:6.1f}s] {stage} {done}/{total}", flush=True))
print("done", result["status"], f"{time.time() - t0:.1f}s", out)
