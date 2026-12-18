# Vidu S3 Avatar Mini 测试复现包

本仓库记录 Vidu S3-Avatar Mini 在 A800 GPU 服务器上的开环测试代码、prompt、测试输入说明、验证脚本和测试报告。

仓库快照日期：2026-12-11。测试报告日期：2026-12-08 至 2026-12-09。

## 1. 仓库内容

```text
.
├── README.md                         # 本配置与复现说明
├── CP_ANALYZE.md                     # checkpoint / 并行相关分析
├── CP_SCALING_REPORT.md              # checkpoint 并行扩展报告
├── dl.py                             # 模型/文件下载辅助脚本
├── hf_manifest.tsv                   # Hugging Face 下载清单
├── ms_manifest.tsv                   # ModelScope 下载清单
├── ms_vidu_manifest.tsv              # Vidu 模型下载清单
├── Vidu-S3/                          # 推理代码、服务代码、Studio、配置与官方示例
│   ├── director/                     # S3-Director
│   ├── engine/                       # S3-Engine 与离线推理入口
│   ├── studio/                       # 浏览器工作台
│   ├── configs/                      # 推理和服务配置
│   ├── scripts/                      # 启动与离线推理脚本
│   ├── assets/                       # 官方示例素材与注意力 wheel 构建补丁
│   ├── pyproject.toml
│   └── requirements.txt
└── testcases/
    ├── REPORT.md                     # 开环测试报告
    ├── PLAN_avatar_5cases.md         # 测试规划与审计记录
    ├── assets/                       # 测试参考图
    ├── audio/                        # 音频规格、句级时间戳和 JSON 配置
    ├── prompts/                      # Avatar timeline prompt
    └── scripts/                      # TTS、推理、校验和指标脚本
```

没有上传以下内容：

- 模型权重：`models/`，包括 `.safetensors`、`.pth` 等文件。
- Python 虚拟环境：`.venv/`。
- 运行日志：根目录和 `testcases/runs/` 中的 `*.log`。
- 推理输出：`outputs/`、`testcases/runs/`。
- 测试首帧图片：`testcases/images/`。
- 演示文稿：`testcases/presentation/`。
- 原始音频 wav：`testcases/audio/*.wav`；只保留 audio 目录下的 JSON。
- 根目录临时图片和压缩包：`avatar_example.png`、`数字人图片.zip`。

## 2. 实测环境

| 项目 | 实测值 |
| --- | --- |
| 操作系统 | Linux 5.15 |
| Python | 3.14.8 |
| 虚拟环境 | `.venv/`（不随仓库上传） |
| Python 来源 | uv 管理的 CPython 3.14 |
| PyTorch | `2.11.0+cu130` |
| CUDA runtime | 13.0 |
| GPU | 8 × NVIDIA A800-SXM4-80GB |
| NVIDIA Driver | 580.126.20 |
| Transformers | 4.57.6 |
| FlashAttention | 2.8.3.post2 |
| SageAttention | 2.2.0 |
| 项目安装方式 | editable install，`vidu-s3==1.0.0` |

关键 Python 包版本：

```text
av==18.1.1
fastapi==0.165.2
flash_attn==2.8.3.post2
huggingface_hub==0.36.2
imageio-ffmpeg==0.8.2
numpy==2.5.5
pillow==12.3.0
PyYAML==6.0.4
safetensors==0.8.0
sageattention==2.2.0
torch==2.11.0+cu130
transformers==4.57.6
uvicorn==0.56.0
websockets==15.0.1
```

检查环境：

```bash
source .venv/bin/activate
python -c "import torch, transformers; print(torch.__version__, torch.version.cuda, transformers.__version__)"
nvidia-smi
```

当前代码对 A800（SM80）增加了 SageAttention 回退处理：SM80 使用 FlashAttention，避免调用仅适用于更高架构的 SageAttention FP8 kernel。

## 3. 目录与路径约定

以下命令沿用测试机器上的项目布局：

```text
.
├── .venv/
├── Vidu-S3/
├── models/
└── testcases/
```

除特别说明外，本文命令均以仓库根目录为当前目录。模型、首帧图片、音频、prompt 和输出均使用相对路径；如果目录布局不同，请同步调整这些相对路径。`testcases/scripts/run_all.sh` 中的 `ROOT` 应设置为当前仓库根目录后再执行。

## 4. 安装虚拟环境

本机已经准备好 `.venv`，可直接使用：

```bash
source .venv/bin/activate
cd Vidu-S3
../.venv/bin/python -m pip install -r requirements.txt
```

如果从空环境复建，需要 Python 3.14、CUDA 13.0 兼容驱动，以及 Linux x86_64：

```bash
uv venv --python 3.14 .venv
source .venv/bin/activate
cd Vidu-S3
../.venv/bin/python -m pip install -r requirements.txt
```

`requirements.txt` 使用预编译的 PyTorch、SageAttention 和 FlashAttention wheel。下载依赖时请按运行环境自身的网络策略配置网络。

不要把任何 GitHub token、API key 或其他凭据写入仓库或长期配置文件。

## 5. 模型权重配置

权重不进入仓库。本次 Avatar Mini 离线推理使用如下 `models/` 布局：

```text
models/
├── avatar-mini/backbone/quantized/
├── refiner/avatar/quantized/
├── local/text_encoder/
├── local/video_vae/
├── local/wav2vec/
├── audio_vae/
└── lightvae/
```

运行时通过 `--model-root` 指向该目录：

```bash
cd Vidu-S3
../.venv/bin/python -m engine.apps.offline_inference avatar \
  --variant mini \
  --model-root ../models \
  --image ../testcases/images/portrait.png \
  --audio ../testcases/audio/audio.wav \
  --prompt-file ../testcases/prompts/timeline.json \
  --duration 30 \
  --check-only
```

上游模型可从 `GensPI/Vidu-S3` 获取；ModelScope 和 Hugging Face 下载入口见 [Vidu-S3/README.md](Vidu-S3/README.md)。

## 6. 运行 Avatar Mini 离线推理

以两卡推理为例：

```bash
cd Vidu-S3
CUDA_VISIBLE_DEVICES=0,2 \
VIDU_NPROC=2 \
HF_HUB_OFFLINE=1 \
PYTHON=../.venv/bin/python \
bash scripts/run_avatar.sh \
  --variant mini \
  --model-root ../models \
  --image ../testcases/images/半身女1.png \
  --audio ../testcases/audio/caseB.wav \
  --prompt-file ../testcases/prompts/caseB.json \
  --duration 30 \
  --output ../testcases/runs/caseB/avatar.mp4
```

当前改动允许 `VIDU_NPROC=1/2/4`；原上游代码固定为 4 卡。分辨率、帧率和音轨格式由测试报告记录的链路决定：

```text
768 × 1376, 24 fps, H.264 + AAC 48 kHz
```

时间参数约束：

- `--duration` 必须是 0.5 秒的整数倍。
- `duration` 必须覆盖音频完整时长，否则音频尾部会被截断。
- prompt timeline 分段不能重叠，最后一段会延续到 `duration`。
- prompt 更新通常比段起点晚一个 0.5 秒 chunk。

## 7. 测试输入缺失项

为了遵守仓库上传要求，以下测试输入没有上传：

- `testcases/images/` 中的首帧图片。
- `testcases/audio/*.wav`。
- `testcases/runs/` 中的视频、metrics、缩略图、条带图和日志。
- `testcases/presentation/`。

需要复现时，请把原始首帧图片放回对应路径，例如：

```text
testcases/images/全身女1.png
testcases/images/半身女1.png
testcases/images/半身女2.png
testcases/images/半身男1.png
testcases/images/半身男2.png
```

也可以根据 `testcases/audio/spec/*.json` 重新生成 24 kHz 单声道 wav。TTS 测试环境为：

```text
独立的 PaddleSpeech Python 环境（不随仓库上传）
PaddleSpeech 1.4.1
PaddlePaddle 2.6.2
fastspeech2_csmsc-zh
hifigan_csmsc-zh
```

激活该环境后，从仓库根目录运行：

```bash
python \
  testcases/scripts/tts_gen.py \
  testcases/audio/spec/caseA.json \
  testcases/audio/caseA.wav \
  testcases/audio/caseA.timing.json
```

`tts_gen.py` 已包含 PaddleSpeech 1.4.1 与当前 numpy/paddle 组合所需的兼容处理。

## 8. 验证与指标

生成视频后执行：

```bash
cd testcases
../.venv/bin/python scripts/verify_case.py \
  --video runs/caseA/avatar.mp4 \
  --prompt prompts/caseA.json \
  --duration 30 \
  --outdir runs/caseA
```

其他脚本：

- `scripts/dialogue_metrics.py`：统计对话/静音段的动作差异。
- `scripts/text_stability.py`：分析文字区域稳定性。
- `scripts/run_all.sh`：串行执行 A–E case；运行前需恢复被排除的图片和 wav。

完整结果和结论见：

- [testcases/REPORT.md](testcases/REPORT.md)
- [testcases/PLAN_avatar_5cases.md](testcases/PLAN_avatar_5cases.md)
- [CP_ANALYZE.md](CP_ANALYZE.md)
- [CP_SCALING_REPORT.md](CP_SCALING_REPORT.md)

## 9. 注意事项

- 本仓库是测试快照，不包含上游完整 Git 历史。
- 模型权重受上游许可和访问条件约束，本仓库不分发权重。
- `Vidu-S3/` 保持上游的 Vidu S3 Community Model License 和第三方声明；使用前请阅读 [Vidu-S3/LICENSE](Vidu-S3/LICENSE) 与 [Vidu-S3/THIRD_PARTY_NOTICES.md](Vidu-S3/THIRD_PARTY_NOTICES.md)。
- 测试报告中的主观结论来自单次运行和人工抽帧复核，不等同于多 seed 统计评测。


---

## A800 + Denos CPU INT8 T5Gemma 移植说明

本目录在原有 A800/Vidu S3 Avatar Mini 快照基础上，移植了 Denos-S3 的 CPU INT8 T5Gemma 路径。权重位于 `models/`：

```text
models/
├── avatar-mini/backbone/quantized/      # Vidu S3 官方 Mini INT8 backbone
├── refiner/avatar/quantized/            # Vidu S3 官方 INT8 refiner
├── lightvae/decoder.safetensors
├── audio_vae/
├── local/text_encoder/                  # ModelScope T5Gemma 原始 BF16 + encoder_int8.safetensors
├── local/video_vae/Wan2.2_VAE.pth
└── local/wav2vec/
```

### 关键改动

- `Vidu-S3/engine/text_encoder/t5gemma.py`：加入 Denos 的逐行 INT8 打包、`_CpuInt8Embedding`、`_CpuInt8Linear`、packed `encoder_int8.safetensors` 加载路径；Linux 优先用 `torch._weight_int8pack_mm`，不可用时回退到分块反量化线性。
- `Vidu-S3/scripts/export_cpu_text.py`：从 ModelScope 下载的 T5Gemma 分片生成 `models/local/text_encoder/encoder_int8.safetensors`。
- `Vidu-S3/configs/engine/avatar_mini_infer.yaml`：文本编码器改为 `device: cpu`、`pipeline_parallel: false`、`cpu_int8_from_layer: 0`、`packed_encoder: local/text_encoder/encoder_int8.safetensors`、`attn_implementation: eager`。
- `engine/runtime/front.py`、`engine/runtime/backbone.py`、`engine/apps/video_server.py`：CPU 文本编码器不占用 refiner GPU、不注册 GPU 分时 hook，也不再强制创建 `--text-socket`。
- `engine/apps/validate_transformers.py`：离线 CLI 从 YAML 读取 text_encoder 配置，可选依赖元数据缺失时写入 `null`。
- `engine/transformer/modules/attention.py`：无 FlashAttention/SageAttention 扩展时自动回退 PyTorch SDPA，适配 SM80。
- `engine/transformer/triton_ops/rope.py`：`GRIDS` 改为扁平 constexpr，兼容 Triton 3.4 与 3.6。
- 工程内补充了测试环境：`.venv-a800/`（A800 推理）和 `.venv-cpu-text/`（纯 CPU 文本编码器验证）。

### 已完成的验证

1. Vidu 官方 `avatar-mini/backbone/quantized`（4 份分片）和 `refiner/avatar/quantized`（3 份分片）全部下载并通过 SHA-256 校验。
2. ModelScope 的 `google/t5gemma-9b-9b-prefixlm-it` 9 个 BF16 分片 + tokenizer 全部下载并通过 SHA-256 校验。
3. 生成 `encoder_int8.safetensors`，大小 8.61 GiB；CPU 加载耗时约 1.22 秒，单条 prompt 编码约 0.33 秒，输出 BF16 `(1, 7, 3584)`。
4. 2 卡 A800 端到端最小 Avatar 推理通过：`prepare_inputs`（含 CPU INT8 T5Gemma）约 3.4 秒，生成 1 秒 768×1376/24 FPS 视频并通过工程内置校验。

示例命令：

```bash
cd /root/paddlejob/workspace/env_run/denos-s3/Vidu_S3_Avatar_Mini_test/Vidu-S3
CUDA_VISIBLE_DEVICES=0,1 VIDU_NPROC=2 HF_HUB_OFFLINE=1   ../.venv-a800/bin/python -m engine.apps.offline_inference avatar   --variant mini --model-root ../models --duration 1   --image assets/avatar_example_image.png   --audio assets/avatar_example_audio.wav   --prompt 'A person faces the camera and speaks.'   --output ../testcases/runs/cpu_text_smoke.mp4
```
