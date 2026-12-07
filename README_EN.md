# Vidu S3 · Native ComfyUI nodes

[简体中文](README.md) · **English**　|　[Model downloads](https://huggingface.co/t8star/Vidu-S3-Comfy) · [Example workflows](example_workflows) · [Upstream project](https://github.com/shengshu-ai/Vidu-S3)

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
