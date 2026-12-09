"""Quantize Vidu S3 Pro dense projections (attention QKV/proj, MLP fc1/fc2) from the bf16 export to NVFP4.

Every layer that the shipped W4A8 export quantizes (except the routed experts) is merged across its four
tensor-parallel slices (exact in bf16: column layers stack on the output axis, row layers on the input axis)
and stored as {name}.fp4 uint8 [N, K/2], {name}.scale float8_e4m3fn [N, K/16], {name}.global float32 [1].

usage: quantize_nvfp4_dense.py <backbone dir containing bf16/ and quantized/> <out dir>
"""
import json
import struct
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantize_nvfp4_experts import dequantize, quantize  # noqa: E402

COLUMN = (".linear_fc1", "_qkv")
ROW = (".linear_fc2", "_proj")


def quantized_layers(qdir: Path):
    names = set()
    index = json.loads((qdir / "model.safetensors.index.json").read_text())["weight_map"]
    for key in index:
        if key.endswith(".group_scale") and ".experts." not in key:
            names.add(key[:-len(".group_scale")])
    return sorted(names)


def main():
    backbone, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    bf16 = backbone / "bf16"
    index = json.loads((bf16 / "model.safetensors.index.json").read_text())["weight_map"]
    dev = torch.device("cuda", 0)
    by_block = {}
    for name in quantized_layers(backbone / "quantized"):
        by_block.setdefault(int(name.split(".")[1]) if name.startswith("vidu_blocks.") else -1, []).append(name)
    weight_map, t0, errs = {}, time.time(), []
    for block, names in sorted(by_block.items()):
        tensors = {}
        for name in names:
            with safe_open(str(bf16 / index[name + ".weight"]), "pt", device="cpu") as f:
                w = f.get_tensor(name + ".weight").to(dev)
            if w.dim() == 3:  # four tensor-parallel slices on a leading axis
                if name.endswith(COLUMN):
                    w = torch.cat(w.unbind(0), dim=0)
                elif name.endswith(ROW):
                    w = torch.cat(w.unbind(0), dim=1)
                else:
                    raise ValueError(f"{name}: unknown partition for shape {tuple(w.shape)}")
            codes, scale, outer = quantize(w[None])
            rel = ((dequantize(codes, scale, outer)[0] - w.float()).norm() / w.float().norm()).item()
            errs.append(rel)
            tensors[name + ".fp4"], tensors[name + ".scale"], tensors[name + ".global"] = (
                codes[0].cpu(), scale[0].cpu(), outer.cpu())
            del w
        filename = f"dense-block{block:02d}.safetensors" if block >= 0 else "dense-other.safetensors"
        save_file(tensors, str(out / filename), metadata={"format": "nvfp4-e2m1-e4m3x16", "source": "bf16"})
        weight_map.update({k: filename for k in tensors})
        print(f"block {block:2d}: {len(names)} layers, weight rel err {sum(errs[-len(names):]) / len(names):.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    (out / "dense.index.json").write_text(json.dumps({"weight_map": weight_map}, indent=1))
    print(f"done {out}: {len(errs)} layers, mean weight rel err {sum(errs) / len(errs):.4f}")


if __name__ == "__main__":
    main()
