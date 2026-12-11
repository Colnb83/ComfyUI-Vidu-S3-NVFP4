# Vidu S3 modification notice

This product is based on Vidu S3.

## Modifications in this fork (Colnb83/ComfyUI-Vidu-S3-NVFP4)

This product is based on Vidu S3. This fork is based on [T8mars/Comfyui-Vidu-S3-T8](https://github.com/T8mars/Comfyui-Vidu-S3-T8) at commit 6148bbe. Changes, all off by default and enabled by environment variables:

- `VIDU_MERGE_SLICES=1`: on one device, the four tensor-parallel slices of the Pro W4A8 export are combined:
  - Column slices are concatenated at load, which is exact.
  - Row slices run in one fused quantize kernel and one GEMM that sums each slice's scaled INT32 result in FP32. New file: `vidus3/engine/transformer/triton_ops/parts.py`.
  - Changed files: `models/weights.py` and `modules/quantized.py`.
- `VIDU_GEMM_TILES=1`: the dense W4A8 GEMM uses larger tiles for large batches. Output is bit-identical. Changed file: `triton_ops/w4a8.py`.
- `VIDU_NVFP4_EXPERTS=<dir>`: the routed experts are replaced by NVFP4 weights and run as NVFP4 × NVFP4 through Triton `tl.dot_scaled`.
  - New files: `triton_ops/nvfp4.py` and `modules/nvfp4_experts.py`.
  - Changed file: a load hook in `models/moe_backbone.py`.
  - The weights are at https://huggingface.co/colinb83/Vidu-S3-Avatar-Pro-NVFP4. They were made with `nvfp4_tools/quantize_nvfp4_experts.py` from the official bf16 export.
- `VIDU_NVFP4_DENSE=<dir>`: the 289 W4A8 attention and MLP projections are replaced by slice-merged NVFP4 matrices (new file `modules/nvfp4_dense.py`, dense kernel and chunked activation quantizer in `triton_ops/nvfp4.py`, hook in `models/moe_backbone.py`), made with `nvfp4_tools/quantize_nvfp4_dense.py`.
- **Load Model › speedups** (`off` by default, `fast`, `fast+nvfp4`, `fast+nvfp4-all`) sets the switches above for one run and restores them afterwards. Changed files: `nodes_v3.py`, `vidus3/request.py` (validation; NVFP4 experts are read from `<model folder>/<model>/backbone/nvfp4`) and `vidus3/inference.py`.
- Self-contained NVFP4 backbone: `nvfp4_tools/export_nvfp4_rest.py` copies every backbone tensor that NVFP4 does not replace into `nvfp4/rest/`, unchanged. With `fast+nvfp4-all`, `vidus3/inference.py` loads the backbone from there when it exists, and `load_weights` (`models/weights.py`, new `deferred` argument, fed by `replaced_prefixes()` in `modules/nvfp4_dense.py`) leaves the replaced W4A8 layers unloaded until the NVFP4 modules take their place. Output is identical to loading from `quantized/`.
- **Load Avatar Pro (NVFP4)** and **Load Editing Pro (NVFP4)** nodes (`nodes_v3.py`): a fixed model, a `vram` preset and `speedups = fastest available`.
- `headroom_gib` (default 0, original behaviour): extra VRAM that block placement keeps free. The 32 GB preset sets 2 GiB so Avatar Pro's attention cache fits once its window fills. Changed files: `engine/placement.py`, `vidus3/request.py` and `vidus3/inference.py`. The run report now records `speedups` and `headroom_gib`.
- Example workflows `09_avatar_pro_nvfp4.json`, `10_editing_pro_nvfp4.json`, `11_avatar_pro_32gb.json` and `12_editing_pro_32gb.json`.
- `nvfp4_tools/`: the conversion tool, kernel checks, the quality study, the profiling scripts, command-line renders and the small-card simulation.

## Modifications by the T8star node (T8mars/Comfyui-Vidu-S3-T8), English translation

This product is based on Vidu S3.

The baseline is the [official shengshu-ai repository](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85) at commit 8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85. The project was adapted by a third party. Model weights were not retrained or republished by that project.

- **Packaging and inference:**
  - Engine and Director moved into the package namespace.
  - Added single-device VRAM management, per-layer offloading, a PyTorch SDPA fallback, quantized shard loading, single-device aggregation of the Pro parallel projections, and streaming media output with feedback.
  - The upstream model's inference entry points and distributed modules were modified to match.
- **Interfaces and tooling:**
  - Added a Python API; hardware and input checks; downloading and verification; job control; native ComfyUI extensions; a portable app; UI translations; workflows; and a local session panel.
  - Director's video client uses an in-process queue.
  - Studio's resource paths follow the host.
  - External director, moderation and streaming must be configured explicitly.
- **Output labelling:** finished and live video keep the AI-generated label. The keep-original-audio option for offline video editing is a local extension.
- **Examples, rights and licences:**
  - Uses the official example media and preset prompts published upstream.
  - The original project's code, models, trademarks and third-party rights belong to their respective owners.
  - LICENSE, NOTICE and THIRD_PARTY_NOTICES.md are kept with the package.
  - Use of this project and the related models must follow the included agreement and third-party licences, including the terms on applicable territories, use, labelling, redistribution, downstream terms and commercial authorization.
- **Bundled components:**
  - The desktop icons use Lucide; the licence is LUCIDE-LICENSE in the UI folder.
  - Notices for Electron, Chromium, Python and the installed libraries are kept in their distribution folders.
  - FFmpeg is provided by imageio-ffmpeg; its code and build materials are at [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) and [FFmpeg](https://ffmpeg.org/).
  - Check the licences and source-code obligations of the bundled runtimes and encoders before redistributing.

## Original text of the T8star modification notice (Chinese, kept as published)

This product is based on Vidu S3.

基线来自 [shengshu-ai 官方仓库](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85)，对应提交 8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85。本地项目由第三方适配。未重新训练或重新发布模型权重。

- 将 Engine 和 Director 置于包内命名空间。新增单设备显存管理、按层卸载、PyTorch SDPA 回退、量化分片加载、单设备 Pro 并行投影聚合、流式媒体输出与反馈。上游模型的推理入口和分布式模块在本包中作了相应修改。
- 增加 Python 调用接口、硬件与素材检查、下载和校验、任务控制、原生 ComfyUI 扩展、便携应用、界面翻译、工作流和本机会话面板。Director 的视频客户端改用进程内队列。Studio 的资源路径跟随宿主。外发导演、审核及推流需要明确配置。
- 成片和实时画面保留 AI-generated 标识。离线视频编辑的保留原声选项为本地扩展。
- 使用上游发布的官方示例素材及预置提示。原项目代码、模型、商标和第三方权利归各自权利人。随包保留 LICENSE、NOTICE 和 THIRD_PARTY_NOTICES.md。使用本项目及相关模型必须遵守所附协议及第三方许可，包括适用地区、用途、标识、再分发、下游条款及商业授权条件。
- 桌面图标使用 Lucide，授权见界面目录中的 LUCIDE-LICENSE。Electron、Chromium、Python 及已安装库的声明保留在其分发目录。FFmpeg 由 imageio-ffmpeg 提供，相关代码和构建资料见 [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) 和 [FFmpeg](https://ffmpeg.org/)。对外分发前应另核对随附运行时及编码器的许可和源代码提供义务。
