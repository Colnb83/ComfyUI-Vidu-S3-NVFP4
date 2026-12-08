> **This fork (Colnb83/ComfyUI-Vidu-S3-NVFP4)** makes Vidu S3 Pro faster on one GPU: Avatar Pro goes from 1.63 to 0.87 s per denoise step, using NVFP4 experts and faster W4A8 kernels. See [README_EN.md](README_EN.md) for the details and [MODIFICATIONS.md](MODIFICATIONS.md) for every change. This product is based on Vidu S3.

# Vidu S3 · ComfyUI 原生节点

**简体中文** · [English](README_EN.md)　|　[模型下载](https://huggingface.co/t8star/Vidu-S3-Comfy) · [示例工作流](example_workflows) · [上游项目](https://github.com/shengshu-ai/Vidu-S3)

在 ComfyUI 内直接运行 Vidu S3。用一张人像和一段语音生成数字人，或用文字和参考图编辑视频。包含 **10 个原生节点、8 个工作流**，支持 Mini、Pro、动作时间轴和实时面板。视频推理在本机完成，无需桌面整合包、外部推理服务或其他自定义节点。

## 安装

Windows 独立版可在 [GitHub Releases](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/latest) 下载 `Vidu-S3-Portable-Setup.zip`。解压后双击安装脚本，首次安装会从官方源下载运行时。后续兼容版本可在整合包的设置中自动下载，重启后生效。[桌面说明](https://github.com/T8mars/Comfyui-Vidu-S3-T8/blob/main/desktop/README.md)

在 ComfyUI Manager 中搜索 **Vidu S3**，选择发布者 **t8star** 的 [Vidu S3 · T8star-Aix](https://registry.comfy.org/nodes/comfyui-vidu-s3-t8)，安装后重启。手动安装时，在 ComfyUI 根目录使用宿主的 Python 执行以下命令，保留现有 CUDA 版 PyTorch。

```bash
git clone https://github.com/T8mars/Comfyui-Vidu-S3-T8.git custom_nodes/Comfyui-Vidu-S3-T8
python -m pip install -r custom_nodes/Comfyui-Vidu-S3-T8/requirements.txt
```

需要支持 V3 节点的 ComfyUI、支持 BF16 的 NVIDIA 显卡、匹配的 Triton 和 FFmpeg。建议先用 **Mini、384 档、3 秒**。显存不足时选 `stream` 并把 `text_device` 设为 `cpu`。Pro 建议使用高速 SSD。

## 第一次生成

1. 从[模型仓库](https://huggingface.co/t8star/Vidu-S3-Comfy)按需下载，保留目录结构。模型根目录为 `ComfyUI/models/Vidu-S3/`，其下直接放置 `editing-mini/` 或 `avatar-mini/`、`refiner/`、`local/` 等目录。也可通过 `extra_model_paths.yaml` 的 `vidu_s3` 注册已有目录。
2. 打开[工作流 06](example_workflows/06_editing_inspect.json)，选中对应版本并运行 `check`。切换至 `download` 可从上游补齐缺失文件，`verify-and-repair` 会校验并修复。通过上游下载文本编码器时，先取得 [Google T5Gemma](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) 访问权限并运行 `hf auth login`。
3. 将 [04 双参考图编辑](example_workflows/04_editing_two_references.json) 或 [03 数字人](example_workflows/03_avatar_example.json) 拖入画布，点击运行。示例自带素材，成片和参数保存在 `ComfyUI/output/ViduS3/` 下的 MP4 和 JSON 文件中。

| 工作流 | 输入与用途 |
| --- | --- |
| 01 / 02 | 换用自己的人像与音频，或输入视频和编辑提示。编辑可保留原声。 |
| 03 / 04 | 用内置素材试跑数字人或双参考图编辑。 |
| 05 / 06 | 分段设置动作与参考图，或检查模型、释放资源。 |
| 07 / 08 | 运行后打开实时面板，使用麦克风、相机或本地文件。 |

浏览器采集设备通常需要 localhost 或 HTTPS。实时面板按推理进度更新，24 fps 是视频播放帧率。联网导演默认关闭，启用时请通过环境变量配置 `DASHSCOPE_API_KEY`。

## 授权

This product is based on Vidu S3.

使用与再分发须遵守 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和[第三方许可](THIRD_PARTY_NOTICES.md)。欧盟、英国、美国及韩国需另获书面授权。请核对商业授权条件，使用有权处理的素材并保留 AI 生成标识。[修改说明](MODIFICATIONS.md)

## T8star

[B站](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [Hugging Face](https://huggingface.co/t8star) · [免费画廊](https://www.openzhenzhen.com)<br>
[在线 AI 应用](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI 整合包](https://pan.quark.cn/s/264edb7e36bd) · [API](https://api.seedance.nz/sign-up?aff=5f4w)
