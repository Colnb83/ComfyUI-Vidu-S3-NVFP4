# Vidu S3 Pro on one GPU: NVFP4 experts and faster W4A8

**This product is based on Vidu S3.** This is a fork of [T8mars/Comfyui-Vidu-S3-T8](https://github.com/T8mars/Comfyui-Vidu-S3-T8), the native ComfyUI nodes for [Vidu S3](https://github.com/shengshu-ai/Vidu-S3). It adds faster single-GPU kernels for the **Pro** models. All the original nodes and workflows are unchanged; the original README follows below.

## What it adds

These are the backbone denoise step times for Avatar Pro on one RTX PRO 6000 Blackwell (96 GB), with all blocks resident. The test uses the official 5 s example, timing the mean of steps 1–10:

| Setting | s/step | Output |
|---|---|---|
| Original node | 1.63 | – |
| `VIDU_MERGE_SLICES=1` | 1.36 | rounding-order drift only, no visible difference |
| + `VIDU_GEMM_TILES=1` | 1.08 | bit-identical to the row above |
| + `VIDU_NVFP4_EXPERTS=<dir>` | **0.87** | no perceptible difference in a side-by-side |

The NVFP4 experts also lower peak backbone memory from 85.3 to 80.8 GiB.

## Use

1. Install this fork the same way as the original node (see below), on a Blackwell GPU (sm_120 or sm_100) with Triton 3.6 or newer.
2. Download the original Vidu S3 Pro weights as usual. For NVFP4, also download [colinb83/Vidu-S3-Avatar-Pro-NVFP4](https://huggingface.co/colinb83/Vidu-S3-Avatar-Pro-NVFP4).
3. Start ComfyUI with:

```bash
VIDU_MERGE_SLICES=1 VIDU_GEMM_TILES=1 VIDU_NVFP4_EXPERTS=/path/to/Vidu-S3-Avatar-Pro-NVFP4 python main.py
```

`VIDU_NVFP4_EXPERTS` applies to Avatar Pro only. To make NVFP4 experts from another bf16 Pro export, run `python nvfp4_tools/quantize_nvfp4_experts.py <bf16 backbone dir> <out dir>`, which takes about 3 minutes on one card.

Kernel checks:
- `python nvfp4_tools/parts_check.py`
- `python nvfp4_tools/nvfp4_kernel_check.py`

To profile, set `VIDU_MODEL_ROOT=<models/Vidu-S3>` and run `python nvfp4_tools/profile_backbone.py`.

Status: tested on Linux with one RTX PRO 6000 Blackwell, PyTorch 2.11 (CUDA 13.0) and Triton 3.6. It is not tested on Windows or on 32 GB cards. With the NVFP4 experts, Avatar Pro needs about 81 GiB to stay fully resident; smaller cards fall back to the node's block streaming.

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
