<p align="center">
  <img src="assets/banner.svg" alt="SS-Avatar · 单张消费级显卡实时生成，语音驱动、文本控制的数字人" width="100%">
</p>

<p align="center"><a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong></p>
<p align="center">
  <a href="#演示"><img src="assets/nav-demos.svg" width="16" height="16" alt="" align="absmiddle">&nbsp;<strong>演示</strong></a> &nbsp;·&nbsp;
  <a href="#模型路径"><img src="assets/nav-model.svg" width="16" height="16" alt="" align="absmiddle">&nbsp;<strong>模型路径</strong></a> &nbsp;·&nbsp;
  <a href="#快速开始"><img src="assets/nav-quick-start.svg" width="16" height="16" alt="" align="absmiddle">&nbsp;<strong>快速开始</strong></a>
</p>

**SS-Avatar** 基于 Wan2.2 5B，在**单张消费级显卡**（如 GeForce RTX 5090）上即可实时生成数字人视频。用一张照片或一段短视频设定人物，**语音驱动口型**，**文本控制表情与动作**。

<!-- SLOT:links | 项目主页、模型权重、技术报告 -->

## 最新动态

<!-- SLOT:news | 将新条目插在列表顶部，按日期倒序排列。
- **[YYYY-MM-DD]** 更新摘要。[查看详情](URL)
-->

- **即将发布** — 基于 SS-Avatar 的**实时互动问答系统**将支持语音对话。你可以直接开口提问，数字人会实时作答，口型和表情随语音同步变化。
- **近期计划** — 我们将发布新版 SS-Avatar，支持在**单张 NVIDIA GeForce RTX 5090** 上实现 **720p 实时推理**。
- **[2026-12-21]** **SS-Avatar v0.1 正式发布！** 本版本内置**两个角色 LoRA**，暂名 `***` 和 `###`。在**单张消费级显卡 NVIDIA GeForce RTX 5090** 上即可实时生成 **640 × 960** 竖屏数字人视频。语音驱动口型，文本提示词控制表情和手势。支持[本地生成 MP4](#2-本地推理)，也可以[通过 WebSocket 流式推理](#3-流式推理)，边发送语音边接收视频。

## 推理框架

<p align="center">
  <img src="assets/architecture.svg" width="100%" alt="参考素材、动作提示词与语音经编码后输入 Wan2.2 5B DiT。KV 缓存保留视觉历史，解码画面与原始语音合成视频流。">
</p>

[DiT](ss_avatar/models/dit.py) 分块生成视频，通过滑动 KV 缓存保留视觉上下文。生成下一块时，[流式引擎](ss_avatar/engine.py) 使用团队微调的 **TAEHV** 解码器还原已生成的画面，再将画面与原始语音合成视频流。

## 演示

<table>
<thead>
<tr>
<th width="33%" align="center">长时说话<br><sub>5 分钟 · 形象稳定</sub></th>
<th width="33%" align="center">连续动作切换<br><sub>1 分 23 秒 · 文本控制</sub></th>
<th width="33%" align="center">实时互动问答<br><sub>即将发布 · 暂用动作演示</sub></th>
</tr>
</thead>
<tbody>
<tr>
<td width="33%" align="center" valign="middle">

https://github.com/user-attachments/assets/0173990c-11b1-4183-a98f-c155be2aa382

</td>
<td width="33%" align="center" valign="middle">

https://github.com/user-attachments/assets/0f7ec297-f13c-4229-ad14-02341cec7b23

</td>
<td width="33%" align="center" valign="middle">

https://github.com/user-attachments/assets/f388140f-8919-4c1b-a0d6-275fc623aafc

</td>
</tr>
</tbody>
</table>

## 模型路径

请将模型文件放在仓库根目录的 `checkpoints/` 下。

<!-- SLOT:weights -->
| 模型 | 相对于 `checkpoints/` 的路径 | 下载 |
|---|---|---|
| **SS-Avatar DiT · FP8** | `avatar-fp8.safetensors` | **Coming Soon** |
| **TAEHV** · 团队微调的 Wan2.2 Super 解码器 | `tae.pth` | **Coming Soon** |
| **Wan2.2-TI2V-5B** · VAE + UMT5 | `Wan2.2-TI2V-5B/` | [Hugging Face](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) |
| **Wav2Vec2** · XLSR-53 English | `wav2vec2-large-xlsr-53-english/` | [Hugging Face](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-english) |
<!-- END:weights -->

请使用支持每块 6 个 latent 的模型权重。升级后请重新生成视频参考缓存，详见[模型兼容性与校验](docs/models.md)。

分词器和处理器随对应模型一起准备，保留原目录结构即可，无需单独下载。可用 `AVATAR_MODELS` 指定其他模型根目录，详见[完整目录结构](docs/models.md)。

基础模式为自然说话（Talking）。已发布权重中的挥手等动作来自针对特定角色的 LoRA 微调，换用其他形象时可能无法稳定复现。

## 快速开始

### 1. 安装环境

使用 Linux、Python 3.12 和支持逐行 FP8 运算的 NVIDIA GPU。编译 FlashAttention 需要与 PyTorch 2.8.0 + CUDA 12.8 兼容的 CUDA 工具链和编译器。

```bash
git clone https://github.com/SmartSens-FMD/SS-Avatar.git
cd SS-Avatar
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel packaging ninja psutil
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

### 2. 本地推理

按[模型路径](#模型路径)放好权重，并自备以下素材。输出分辨率与参考图一致。例如，竖屏可用 **640 × 960**、**576 × 1024** 或 **480 × 832**，横屏可用 **960 × 640**（宽 × 高）。

- `inputs/portrait.png` — 人物参考图，建议在人物身侧留出挥手空间
- `inputs/speech.wav` — 16、24 或 48 kHz 单声道 PCM16 WAV 音频

```bash
source configs/rtx5090.sh
export A2V_DECODER=tae
python -m ss_avatar.infer \
  --reference inputs/portrait.png \
  --audio inputs/speech.wav \
  --prompt "The speaker waves hello with one hand while talking to the camera. Static camera." \
  --seed 42 --output outputs/speech.mp4
```

如需按视频块切换动作，可将 `--prompt "..."` 替换为 `--motion presenter_weighted`。每次运行请使用新的输出文件名。

### 3. 流式推理

**终端 1 · 启动服务端**

```bash
source .venv/bin/activate
source configs/rtx5090.sh
export A2V_DECODER=tae
python -m ss_avatar.server --reference inputs/portrait.png
```

**终端 2 · 在仓库根目录发送音频**

```bash
source .venv/bin/activate
python -m examples.stream \
  --audio inputs/speech.wav --pace \
  --prompt "The speaker waves hello with one hand. Static camera." \
  --output outputs/stream.mp4
```

启用 `--pace` 后，[WebSocket 客户端](docs/streaming.md)按播放速度发送 100 毫秒的音频包，同时将返回的视频片段写入 `outputs/stream.mp4`。

## 性能

<details>
<summary>当前版本推理配置</summary>

| 配置项 | 当前取值 |
|---|---|
| 去噪 | 每块 4 步，完成后将去噪结果写入 KV 缓存 |
| 视觉历史 | 1 个固定首块 + 最近 2 个视频块，参考帧单独保留 |
| 视频块大小 | 从首块起，每块固定为 6 个 latent，对应 24 帧视频（24 fps 下为 1 秒） |
| 解码 | 每次最多解码 8 帧，视频播放帧率为 24 fps |

</details>

<!-- SLOT:benchmarks | 补充实测环境与性能数据 -->

### 首帧 A2V 任务

| GPU | 分辨率（宽 × 高） | 平均首帧延迟 | 峰值显存 | 平均 FPS |
|---|---|---:|---:|---:|
| RTX 5090 | 640 × 960 | 698 ms | 19.83 GiB | 25.45 |
| RTX 5090 | 576 × 1024 | 674 ms | 19.11 GiB | 28.96 |
| RTX PRO 6000D | 480 × 832 | 613.6 ms | 16.20 GiB | 31.43 |

[推理加速说明](docs/acceleration.md)

## 社区交流

> 交流群入口即将开放。

<!-- SLOT:community | 在此添加社区链接或交流群二维码 -->

## 致谢

感谢 [Wan2.2](https://github.com/Wan-Video/Wan2.2)、[Self Gradient Forcing (SGF)](https://github.com/zhuang2002/Self_Gradient_Forcing)、[LightVAE](https://github.com/ModelTC/LightVAE)、[wav2vec 2.0](https://arxiv.org/abs/2006.11477) 和 [TAEHV](https://github.com/madebyollin/taehv) 团队的研究与开源贡献。

## 许可协议

SS-Avatar 的自有代码、模型权重和文档采用 [CC BY-NC-SA 4.0](LICENSE)（署名－非商业性使用－相同方式共享 4.0 国际）许可。您可以出于**非商业目的**分享和改编这些内容。分享时请注明作者、附上许可协议链接并说明所作的修改。分享改编作品时，须采用相同或兼容的许可协议。

第三方组件沿用各自的许可协议，详见[第三方声明](NOTICE.md)。
