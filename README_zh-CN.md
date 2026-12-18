<p align="center"><img src="assets/banner.svg" alt="FMD-Avatar · 流式音频驱动数字人视频生成" width="100%"></p>

<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="#视频演示">视频演示</a> · <a href="#推理架构">推理架构</a> · <a href="#模型下载">模型下载</a> · <a href="#快速开始">快速开始</a> · <a href="#推理性能">推理性能</a> · <a href="docs/streaming.md">流式接口</a></p>

<!-- SLOT:links | 补充已公开的项目主页、模型卡和技术报告链接。 -->

**FMD-Avatar** 用语音驱动参考图或短视频中的人物说话。输入语音驱动口型，并保留为视频原声。你可以用文字控制表情和手势，将结果保存为 MP4，也可以边发送音频边接收视频片段。

| 去噪 | 线性层 | 帧率 | 分片 |
|---|---|---|---|
| 四步 | FP8 W8A8 | 24 fps | ≤ 8 帧 |

> **预览版** · 模型下载链接和演示视频待发布。独立推理入口与显卡预设仍待实机验证。

<!-- SLOT:news | 发布后将预览提示换为带日期、版本号及链接的更新记录。 -->

## 视频演示

### 语音驱动与流式生成

主演示将同步展示输入语音波形与生成画面。打开声音，可以对照语速变化和停顿观察口型。

<!-- SLOT:stream -->
<p align="center"><img src="assets/demo-stream.svg" alt="语音驱动与流式生成演示，视频待发布" width="100%"></p>
<!-- END:stream -->

### 同一段语音，两种动作

这组对比将固定参考图、音频和随机种子，只改变动作提示词，方便观察人物的表情与手势。

<table>
<tr>
<td width="50%" valign="top">
<!-- SLOT:subtle -->
<img src="assets/demo-subtle.svg" width="100%" alt="轻微动作演示，视频待发布">
<!-- END:subtle -->
<p><strong>轻微动作</strong><br>说话人看向镜头，自然眨眼，双手保持不动。</p>
</td>
<td width="50%" valign="top">
<!-- SLOT:gesture -->
<img src="assets/demo-gesture.svg" width="100%" alt="讲解手势演示，视频待发布">
<!-- END:gesture -->
<p><strong>讲解手势</strong><br>说话人抬起一只手强调重点，然后自然放下。</p>
</td>
</tr>
</table>

<!-- SLOT:long-form | 可选。同一次连续生成的多个时间点样片，注明时间码及完整视频地址。 -->

## 推理架构

<!-- SLOT:architecture -->
<p align="center"><img src="assets/architecture.svg" alt="参考素材、动作文本和语音经过编码进入四步 DiT。KV 缓存保留视觉历史，解码画面与输入语音合成 MP4。" width="100%"></p>
<!-- END:architecture -->

[DiT](fmd_avatar/models/dit.py) 对每个视频块执行四步去噪，再将去噪结果写入定长 KV 缓存。[流式引擎](fmd_avatar/engine.py) 用两条 CUDA 流并行处理视频生成和解码，CPU 线程将 H.264 画面和 AAC 音频封装成分片 MP4。

| 参考素材 | 首个生成块 | 后续每块 | 首块音频时长 |
|---|---:|---:|---:|
| 单张图片 | 24 帧 | 32 帧 | 1.00 秒 |
| 含视觉历史的短视频 | 32 帧 | 32 帧 | 1.33 秒 |

表中的秒数表示输入语音的长度。短语音在收到输入结束信号后即可开始生成。最后一块按音频时长裁剪，向上取整到一帧。

## 模型下载

<!-- SLOT:weights -->
| DiT 主模型 | 精度 | 文件大小 | Hugging Face | ModelScope |
|---|---|---:|---|---|
| `avatar-fp8.safetensors` | 线性层 FP8 W8A8 | 5.79 GiB | 待发布 | 待发布 |
<!-- END:weights -->

主模型已融合并完成量化，可直接放入 `checkpoints/`。请按[模型目录说明](docs/models.md)准备 Wan VAE、UMT5、Wav2Vec2 和一种视频解码器。表中大小仅统计 DiT 主模型文件。

<details>
<summary>用 SHA-256 校验主模型文件</summary>

```bash
echo "1d9decdf876c88155cb5f8feb03ab147f00be424047f5af41deb628438c109de  checkpoints/avatar-fp8.safetensors" | sha256sum -c -
```

</details>

<!-- SLOT:download | 发布后填入下载命令，并按托管文件复核校验值。 -->

## 快速开始

使用 Linux、Python 3.12 和支持逐行 FP8 矩阵乘法的 NVIDIA GPU。在仓库根目录执行以下命令。编译 FlashAttention 需要兼容的 CUDA 工具链和编译器。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel packaging ninja psutil
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

按[模型说明](docs/models.md)准备 `checkpoints/` 目录。自备宽高为偶数的参考图和 16、24 或 48 kHz 单声道 PCM16 WAV 音频。建议从 832 × 480 开始。以下路径为示例。

```bash
python -m fmd_avatar.infer \
  --reference inputs/portrait.png --audio inputs/speech.wav \
  --prompt "The speaker gently nods once while speaking. Static camera." \
  --output outputs/speech.mp4
```

若需按块切换动作，可把 `--prompt "..."` 换成 `--motion presenter_weighted --seed 42`。另一个策略 `--motion binary` 在轻微说话动作和讲解手势之间切换。

### 流式推理

在一个终端启动服务，在另一个终端激活相同环境并运行客户端。

```bash
python -m fmd_avatar.server --reference inputs/portrait.png
```

```bash
python examples/stream.py --audio inputs/speech.wav --output outputs/stream.mp4 --pace
```

消息格式、取消和时间统计见[流式接口说明](docs/streaming.md)。

## 推理性能

<!-- SLOT:benchmarks -->
计划在单卡、832 × 480、LightVAE 解码条件下对比以下两套配置。表中的横线表示尚无实测值。24 fps 是输出视频的播放帧率。

| 显卡 | 自注意力 / 交叉注意力 | 首片延迟（ms） | 生成吞吐（fps） | 峰值显存（GiB） |
|---|---|---:|---:|---:|
| [H200](configs/h200.sh) | SageAttention2++ / FA3 | — | — | — |
| [RTX 5090](configs/rtx5090.sh) | FA2 / FA2 | — | — | — |
<!-- END:benchmarks -->

<details>
<summary>性能指标如何统计</summary>

- **首片延迟**从首个音频窗口就绪算起，到编码器产出首个媒体片段为止，不含网络传输。
- **生成吞吐**用实际输出帧数除以生成过程的总耗时，音频按最快速度输入。日志中的块级 `fps` 只统计采样和 KV 提交。
- **峰值显存**记录生成期间 PyTorch 分配的最高显存。每组结果需注明参考素材类型、音频时长、软件版本与预热条件。

</details>

默认使用 FA2。H200 预设需要额外安装 SageAttention 和 FlashAttention 3。CUDA Graph、Triton 融合、解码器与显存选项见[推理加速说明](docs/acceleration.md)。

## 使用提示

- **素材准备**　参考素材宽高需为偶数。短视频至少需要 89 帧，帧率为 24 fps，只使用画面。重复使用同一人物时可提前[缓存参考素材](docs/models.md)。
- **服务范围**　示例服务只监听本机回环地址，同时处理一个会话，未配置鉴权或 TLS。
- **问题反馈**　建议提供显卡、驱动、PyTorch 和 CUDA 版本、注意力后端、输入尺寸和脱敏后的报错信息，避免公开私人影像或录音。

<!-- SLOT:citation | 在论文或软件版本正式发布后补充经核对的 BibTeX 引用。 -->

## 致谢与许可

本项目使用了 Wan、DiffSynth-Studio、LongLive 和 TAEHV 的相关组件。第三方代码来源和随附许可见[第三方声明](NOTICE.md)。

<!-- SLOT:license -->
项目自身的许可证待确定。权重和素材分别适用各自的授权条款。请确保有权使用所提供的人物形象与声音，分享时请标明内容由 AI 生成。
<!-- END:license -->
