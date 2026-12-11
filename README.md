# Vidu S3 Pro on one GPU: NVFP4 experts and faster W4A8

**This product is based on Vidu S3.** This is a fork of [T8mars/Comfyui-Vidu-S3-T8](https://github.com/T8mars/Comfyui-Vidu-S3-T8), the native ComfyUI nodes for [Vidu S3](https://github.com/shengshu-ai/Vidu-S3). It adds faster single-GPU kernels for the **Pro** models. All the original nodes and workflows are unchanged; the original README follows below.

## What it adds

A **speedups** setting on the **Load Model** node, for the Pro models with quantized weights on one GPU:

| speedups | What it does | Output |
|---|---|---|
| `off` (default) | the original node | – |
| `fast` | fuses the four tensor-parallel slices of the Pro W4A8 export into whole matrices, and uses larger W4A8 GEMM tiles for big batches | same up to rounding order; no visible difference |
| `fast+nvfp4` | also runs the 256 routed experts in NVFP4 × NVFP4 on Blackwell's FP4 tensor cores | no perceptible difference in a side-by-side |
| `fast+nvfp4-all` | also runs the 289 attention and MLP projections in NVFP4 (fastest) | no perceptible difference in a side-by-side |

The Avatar and Editing nodes pick it up from Load Model.

Two simpler loaders do the same with fewer choices: **Load Avatar Pro (NVFP4)** and **Load Editing Pro (NVFP4)**.
- `speedups = fastest available` picks `fast+nvfp4-all` when the NVFP4 files are present, otherwise `fast`.
- `vram` is `auto`, `96 GB (RTX PRO 6000)` (everything resident) or `32 GB (RTX 5090)` (streams blocks and keeps 2 GiB of headroom for the attention cache).

**Requirements:** a Blackwell GPU (FP4 tensor cores) with 32 GB or more, and Triton 3.6+.

Example workflows: `09_avatar_pro_nvfp4.json` and `10_editing_pro_nvfp4.json`, plus the 32 GB versions `11_avatar_pro_32gb.json` and `12_editing_pro_32gb.json`.

## Results

All measured on Linux with an RTX PRO 6000 Blackwell (96 GB), PyTorch 2.11 (CUDA 13.0) and Triton 3.6.

![Avatar Pro backbone step time](docs/step_time_card.png)

**Backbone step time.** Avatar Pro, official 5 s example, 512, all blocks resident, mean of denoise steps 1–10:

| Setting | s/step | vs original |
|---|---|---|
| Original node | 1.63 | – |
| fused slices | 1.36 | 1.20× |
| + larger W4A8 tiles (`fast`) | 1.08 | 1.51× |
| + NVFP4 experts (`fast+nvfp4`) | 0.87 | 1.87× |
| + NVFP4 projections (`fast+nvfp4-all`) | **0.80** | **2.04×** |

**Whole clip through ComfyUI.** The official 5 s Avatar Pro example, run as a ComfyUI workflow, including the model load on every run (measured before the projections were added):

| speedups | seed 42 | seed 43 |
|---|---|---|
| `off` | 54.2 s | 48.6 s |
| `fast+nvfp4` | 42.1 s | 40.1 s |

**Editing Pro.** Official Editing Pro example, one card, all blocks resident, seed 42, mean of denoise steps 1–10. The whole-edit time includes the model load, encoders and decoder:

| speedups | s/step | Whole edit |
|---|---|---|
| `off` (original node) | 0.54 | 213 s |
| `fast` | 0.47 | 214 s |
| `fast+nvfp4-all` | **0.26 (2.08×)** | **177 s** |

Editing Pro has 28 NVFP4 expert blocks and 173 NVFP4 projections. A side-by-side with the original showed no perceptible difference.

**Higher resolutions** (5.5 s clip, blocks streamed, `fast+nvfp4`): 720p in 269 s and 1080p in 522 s. The same 720p clip with the shipped W4A8 experts took 324 s, but on the second card, which also drives a display, so treat that gap as approximate.

**Small card, simulated RTX 5090 with 64 GB RAM.** Run on the 96 GB card with the card reported to the node as 32 GB (`nvfp4_tools/sim_card.py`), a hard VRAM cap and host RAM capped at 54 GB. Blocks stream from RAM and SSD.

Avatar Pro, full official example (30 s, 768×1376), `fast+nvfp4-all`, vram preset `32 GB` (`nvfp4_tools/lowvram_run.py`), whole process held under 28 GiB including the CUDA context: **finished in 830 s**. The process peaked at 25.8 GiB. 5 of 29 blocks stayed on the GPU, and each of the 61 chunks took about 10.8 s.

Editing Pro, full official edit (30 s, 832×1248), same setup: **finished in 1,358 s**. The process peaked at 27.6 GiB, 7 of 29 blocks stayed on the GPU and each backbone step took about 6.3 s.

Without the preset's 2 GiB headroom, the same Avatar Pro run ran out of memory at chunk 7. That's when Avatar's 19-frame window fills and the attention cache reaches full size. The original node fails at the same point, as in the 5 s test below.

Earlier test, official example cut to 5 s, 28 GiB PyTorch cap, before the projections were in NVFP4:

| speedups | Result | Time per chunk (3 steps) | Peak RAM | Peak VRAM |
|---|---|---|---|---|
| `fast+nvfp4` | finished in 130 s | 8.6 s | 38 GB | 28 GiB (cap) |
| `off` | out of VRAM at chunk 7 of 11 | 10.5 s | – | over 28 GiB |

The original node plans its blocks for the reported 32 GB card but, with only 28 GiB usable, runs out during the MoE layers. A real 5090 has the full 32 GB, so this is a conservative test. It has not been run on a physical 5090.

**Memory.** VRAM to keep everything resident (official 5 s example, 512, `fast+nvfp4-all`). The stages run one after another:

| Stage | Peak reserved |
|---|---|
| Text encoder (T5Gemma) | 17.3 GiB |
| Image/audio encoding | 2.9 GiB |
| Backbone, all blocks resident | 80.7 GiB |
| Refiner and decode | 22.4 GiB |

The backbone weights are about 75 GiB: 55.9 GiB NVFP4 experts, 6.7 GiB NVFP4 projections and about 12 GiB of layers still in bf16. The original W4A8 backbone peaks at 85.3 GiB. NVFP4 projections are the same size as W4A8 (about 0.56 bytes per parameter), so they add speed, not memory savings. Cards with less VRAM keep fewer blocks resident and stream the rest, as in the 5090 test above.

**Quality.**
- The fused slices change only the order of floating-point additions.
- The larger tiles are bit-identical to the fused-slice output.
- NVFP4 weights are within about 8.8% relative error of the bf16 weights per matrix, for experts and projections alike. On real block-14 activations (3,096 tokens), the expert layer's error against bf16 is 7.6%, against 5.6% for the shipped W4A8.
- Full clips, compared side by side by eye, showed no perceptible difference.

**Kernel checks.** All pass:
- `nvfp4_tools/parts_check.py`: fused-slice kernels against the original per-slice path.
- `nvfp4_tools/nvfp4_kernel_check.py`: grouped NVFP4 kernels against a dequantised reference.
- `nvfp4_tools/nvfp4_dense_check.py`: dense NVFP4 kernels, within 0.2% of the reference on every projection shape and 2.0–2.4× faster than bf16 cuBLAS.

**Where the time goes now.** With `fast+nvfp4-all`, backbone kernel time is about 45% small operations (norms, copies, KV concatenation), 21% NVFP4 expert GEMMs, 17% attention, 7% NVFP4 projection GEMMs, 5% bf16 GEMMs, 3% activation quantization and 2% routing. Fusing the small operations is the next target.

## Use

1. Install this fork the same way as the original node (see below), on a Blackwell GPU (sm_120 or sm_100) with Triton 3.6 or newer.
2. Download the NVFP4 weights: [colinb83/Vidu-S3-Avatar-Pro-NVFP4](https://huggingface.co/colinb83/Vidu-S3-Avatar-Pro-NVFP4) into `ComfyUI/models/Vidu-S3/avatar-pro/backbone/nvfp4/`, and [colinb83/Vidu-S3-Editing-Pro-NVFP4](https://huggingface.co/colinb83/Vidu-S3-Editing-Pro-NVFP4) into `ComfyUI/models/Vidu-S3/editing-pro/backbone/nvfp4/`. Each repo is a complete backbone: the experts, the projections and, in `rest/`, every other backbone layer copied unchanged from the W4A8 export. With `fast+nvfp4-all` (what the NVFP4 loaders pick) you do not need the original `quantized/` or `bf16/` backbone at all. You still need the shared parts of the original release: `refiner/`, `local/` (text encoder, wav2vec, video VAE), `lightvae/` and, for Avatar, `audio_vae/`. The `off`, `fast` and `fast+nvfp4` settings still need `quantized/`.
3. In **Load Model**, pick a Pro model and set `speedups`, or open example workflow 09 or 10.

You do not need this to run the models. To make the NVFP4 files yourself from the bf16 export (Avatar Pro or Editing Pro), run:
- `python nvfp4_tools/quantize_nvfp4_experts.py <bf16 backbone dir> <model folder>/<model>/backbone/nvfp4` (about 3 minutes on one card).
- `python nvfp4_tools/quantize_nvfp4_dense.py <backbone dir with bf16/ and quantized/> <same nvfp4 dir>` (about 20 seconds).
- `python nvfp4_tools/export_nvfp4_rest.py <backbone dir>/quantized <same nvfp4 dir>` (a few minutes). This copies the remaining layers into `rest/`, after which the NVFP4 folder runs on its own and the bf16 and W4A8 backbones can be deleted.

The environment variables `VIDU_MERGE_SLICES=1`, `VIDU_GEMM_TILES=1`, `VIDU_NVFP4_EXPERTS=<dir>` and `VIDU_NVFP4_DENSE=<dir>` still work for scripts. The tools in `nvfp4_tools/` take `VIDU_MODEL_ROOT=<models/Vidu-S3>`:
- `render_avatar.py` and `render_edit.py`: command-line renders.
- `profile_backbone.py`: kernel breakdown.
- `sim_card.py`: the small-card test above.

Not yet tested: Windows, and a physical 32 GB card.

## Licence

This fork keeps the original licensing: the Vidu S3 Community Model License Agreement (`LICENSE`), `NOTICE` and `THIRD_PARTY_NOTICES.md`. Every modification is listed in `MODIFICATIONS.md`.

---

# Vidu S3 · Native ComfyUI nodes

[Original Chinese README](README_ZH.md) · **English**　|　[Model downloads](https://huggingface.co/t8star/Vidu-S3-Comfy) · [Example workflows](example_workflows) · [Upstream project](https://github.com/shengshu-ai/Vidu-S3)

Animate a portrait with speech or edit a video with text and reference images. **10 native nodes and 8 workflows** cover Mini and Pro, timed prompts, reference changes and live sessions. Video inference runs inside ComfyUI. No desktop bundle, external inference server or other custom nodes are required.

## Install

For the standalone Windows app, download `Vidu-S3-Portable-Setup.zip` from [GitHub Releases](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/latest). Extract the ZIP and run the setup script. It downloads pinned runtimes from their publishers. The app can download compatible updates and apply them when you restart. [Desktop guide](https://github.com/T8mars/Comfyui-Vidu-S3-T8/blob/main/desktop/README.md)

In ComfyUI Manager, search for **Vidu S3**, install [Vidu S3 · T8star-Aix](https://registry.comfy.org/nodes/comfyui-vidu-s3-t8) by **t8star**, then restart. For manual installation, run these commands from the ComfyUI directory with its Python interpreter. Keep the host's CUDA build of PyTorch.

```bash
git clone https://github.com/T8mars/Comfyui-Vidu-S3-T8.git custom_nodes/Comfyui-Vidu-S3-T8
python -m pip install -r custom_nodes/Comfyui-Vidu-S3-T8/requirements.txt
```

Use a V3-compatible ComfyUI build, an NVIDIA GPU with BF16 support, compatible Triton and FFmpeg. Start with **Mini at 384 for 3 seconds**. If VRAM runs low, set placement to `stream` and `text_device` to `cpu`. A fast SSD helps with Pro.

## First run

1. Follow the [model card](https://huggingface.co/t8star/Vidu-S3-Comfy) to download one variant and its shared files. Keep `editing-mini/` or `avatar-mini/`, `refiner/`, `local/` and the other folders directly under `ComfyUI/models/Vidu-S3/`. To reuse an existing folder, register it as `vidu_s3` in `extra_model_paths.yaml`.
2. Open [workflow 06](example_workflows/06_editing_inspect.json), select the matching model and run `check`. Use `download` for missing files or `verify-and-repair` to check hashes and replace damaged files. The node downloads from the original sources. For the upstream text encoder, request [T5Gemma access](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) and run `hf auth login`.
3. Drag [04 Two-reference editing](example_workflows/04_editing_two_references.json) or [03 Avatar](example_workflows/03_avatar_example.json) onto the canvas and run it. Both include sample media. Find the MP4 and matching JSON report in `ComfyUI/output/ViduS3/`.

| Workflows | What to try |
| --- | --- |
| 01 / 02 | Supply a portrait and audio, or a video and edit instructions. Editing can keep the original audio. |
| 03 / 04 | Try Avatar or two-reference editing with bundled examples. |
| 05 / 06 | Time actions and reference changes, or check models and release resources. |
| 07 / 08 | Run the graph, then open the live panel for microphone, camera or file input. |

Browser capture usually requires localhost or HTTPS. The live preview updates as frames are generated. Playback is 24 fps. The online director is off by default. To enable it, set `DASHSCOPE_API_KEY` in the environment.

## License

This product is based on Vidu S3.

Use and redistribution are subject to the [license](LICENSE), [notices](NOTICE) and [third-party terms](THIRD_PARTY_NOTICES.md). The EU, UK, US and South Korea require separate written authorization. Review the commercial terms, use media you have rights to process and retain AI-generated labels. [Modifications](MODIFICATIONS.md)

## T8star

[Bilibili](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [Hugging Face](https://huggingface.co/t8star) · [Free gallery](https://www.openzhenzhen.com)<br>
[Online AI apps](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI bundle](https://pan.quark.cn/s/264edb7e36bd) · [API](https://api.seedance.nz/sign-up?aff=5f4w)
