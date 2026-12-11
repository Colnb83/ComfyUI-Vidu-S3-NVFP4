"""Copy the backbone tensors that NVFP4 does not replace into <nvfp4 dir>/rest, so fast+nvfp4-all needs no W4A8 backbone.

usage: export_nvfp4_rest.py <model>/backbone/quantized <model>/backbone/nvfp4

Skips the routed experts listed in experts.index.json and the projections listed in dense.index.json; every other
tensor (router, norms, embeddings, AdaLN and the remaining bf16 layers) is copied byte for byte, unchanged. The
result is a normal checkpoint folder (config.json, export_manifest.json, model.safetensors.index.json, shards).
"""
import json
import shutil
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

SHARD_BYTES = 4 << 30


def replaced_prefixes(nvfp4: Path) -> set[str]:
    prefixes = set()
    experts = nvfp4 / "experts.index.json"
    if experts.is_file():
        prefixes |= {k.split(".linear_fc")[0] for k in json.loads(experts.read_text())["weight_map"]}
    dense = nvfp4 / "dense.index.json"
    if dense.is_file():
        prefixes |= {k.rsplit(".", 1)[0] for k in json.loads(dense.read_text())["weight_map"]}
    return prefixes


def main():
    source, nvfp4 = Path(sys.argv[1]), Path(sys.argv[2])
    out = nvfp4 / "rest"
    prefixes = replaced_prefixes(nvfp4)
    if not prefixes:
        raise SystemExit(f"no experts.index.json or dense.index.json in {nvfp4}")
    weight_map = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    keep = [k for k in weight_map if not any(k.startswith(p + ".") for p in prefixes)]
    used = {p for p in prefixes if any(k.startswith(p + ".") for k in weight_map)}
    if used != prefixes:
        raise SystemExit(f"{len(prefixes - used)} NVFP4 layers have no W4A8 counterpart, e.g. {sorted(prefixes - used)[:3]}")
    out.mkdir(parents=True, exist_ok=True)
    new_map, shard, size, count = {}, {}, 0, 0

    def flush():
        nonlocal shard, size, count
        if shard:
            count += 1
            name = f"model-{count:05d}.safetensors"
            save_file(shard, str(out / name), metadata={"format": "pt", "note": "W4A8 export minus NVFP4-replaced layers"})
            new_map.update({k: name for k in shard})
            print(f"{name}: {len(shard)} tensors, {size / 2**30:.2f} GiB", flush=True)
        shard, size = {}, 0

    by_file = {}
    for k in keep:
        by_file.setdefault(weight_map[k], []).append(k)
    for filename in sorted(by_file):
        with safe_open(str(source / filename), "pt", device="cpu") as f:
            for k in by_file[filename]:
                t = f.get_tensor(k)
                shard[k] = t
                size += t.numel() * t.element_size()
                if size >= SHARD_BYTES:
                    flush()
    flush()
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": new_map}, indent=1))
    for name in ("config.json", "export_manifest.json"):
        shutil.copyfile(source / name, out / name)
    print(f"kept {len(keep)} of {len(weight_map)} tensors; skipped {len(prefixes)} NVFP4 layers -> {out}")


if __name__ == "__main__":
    main()
