# Vidu S3 Avatar-Mini 多卡并行实测报告（CP = 1 / 2 / 4）

- 日期：2026-12-08
- 模型：`GensPI/Vidu-S3` → `avatar-mini/backbone/quantized`（Dense 19.2B，INT8）+ `refiner/avatar/quantized`（12.9B，INT8）
- 代码：`Vidu-S3` 官方仓库，附带 4 处最小补丁（见第 2 节）
- 硬件：8× NVIDIA A800-SXM4-80GB，NVSwitch 全互联（`nvidia-smi topo -m` 全部 `NV8`）
- 软件：驱动 580.126.20 / CUDA 13.0 / PyTorch 2.11.0+cu130 / Python 3.14.8 / Triton 3.6.0 / flash-attn 2.8.3.post2
- 输入：官方 Avatar 示例（首帧 941×1672，30 s 48 kHz 音频，10 段 prompt 时间线），seed=42
- 输出：768×1376，24 fps，721 帧，H.264 + AAC 48 kHz

---

## 0. 结论摘要

| 指标 | CP=2（之前） | CP=4（本次） | 提升 |
|---|---|---|---|
| 30 s 视频总耗时（进程组初始化后） | 216.3 s | **149.3 s** | **1.45x** |
| 30 s 视频墙钟（含进程启动） | — | **159.7 s** | — |
| backbone 稳态 | 1.000 s/chunk | **0.727 s/chunk** | **1.38x** |
| refiner 稳态 | 1.495 s/window | **0.809 s/window** | **1.85x** |
| backbone 峰值显存 | 20.30 GiB | **17.93 GiB** | −2.37 GiB |
| refiner 峰值显存 | 12.88 GiB | **11.73 GiB** | −1.15 GiB |
| 输出帧率（生成阶段） | 3.33 fps | **4.83 fps** | 1.45x |

三点值得注意：

1. **CP=4 就是官方 CLI 配置**（官方 README 要求 4 卡，原始代码硬编码 `--nproc_per_node=4`），本次未改并行结构，只是把卡补齐。
2. **refiner 扩展接近线性，backbone 在 2 卡后饱和**。相对 CP=1，4 卡时 refiner 拿到 3.27x（效率 82%），backbone 只有 1.98x（效率 50%）。
3. 输出通过全部校验（张量有限、帧间有变化、码流元数据匹配），与 CP=2 成片平均像素差 4.93/255（1.9%），内容一致。

---

## 1. 测试条件与方法

三档配置使用**完全相同的输入、模型、seed 和输出分辨率**，仅改变参与的 GPU 数与 `VIDU_NPROC`：

| 配置 | `CUDA_VISIBLE_DEVICES` | `VIDU_NPROC` | 并行方式 |
|---|---|---|---|
| CP=1 | `0` | 1 | backbone / refiner 各用 1 卡，串行 |
| CP=2 | `0,2` | 2 | backbone / refiner 各用 2 卡，串行 |
| CP=4 | `0,2,6,7` | 4 | backbone / refiner 各用 4 卡，串行（官方 CLI 形态） |

说明：

- CLI（`engine/apps/offline_inference.py`）是**先跑完全部 backbone chunk，再逐个 refine**，两个阶段之间没有重叠。Studio 的 8 卡 4+4 流水不在本报告范围内。
- CP 的机制是 Ulysses 式序列并行：线性层按 token 切分（权重复制），attention 通过 `sequence_to_heads` 的 all-to-all 转成按 head 切分，KV cache 也按 head 分片。
- 稳态单位耗时用「10 s → 30 s（CP=2/4）」或「10 s → 20 s（CP=1）」的**斜率**计算，以剔除模型加载、Triton JIT、CUDA Graph 捕获等一次性开销。端到端总耗时则直接取实测值。

---

## 2. 代码改动说明

为在 A800 上跑通，仓库有 4 处最小改动（共 11 行，`git diff` 可查）：

| 文件 | 改动 | 原因 |
|---|---|---|
| `engine/transformer/modules/attention.py` | SM80 回退到 FlashAttention | 官方 SageAttention 轮子不含 sm_80 kernel（`cuobjdump` 仅见 sm_89/90/120/121），A800 上会 `no kernel image` |
| `engine/text_encoder/t5gemma.py` | 流水线并行支持 1/2/4 段 | 2 卡时需要 |
| `engine/apps/validate_transformers.py` | 允许 1/2/4 rank；T5Gemma 用实际可见卡数 | 2 卡时需要 |
| `engine/apps/offline_inference.py` | `VIDU_NPROC` 环境变量覆盖，默认 4 | 2 卡时需要 |

**CP=4 时后三项与官方行为完全等价**（`device_count()=4` → PP4，`nproc=4`），只有 attention 的 SM80 回退仍然必要。

---

## 3. 端到端结果

| 视频时长 | CP=1 | CP=2 | CP=4 | CP2→4 |
|---|---|---|---|---|
| 10 s（241 帧） | 127.13 s | 81.20 s | **58.61 s** | **1.39x** |
| 30 s（721 帧） | — | 216.26 s | **149.25 s** | **1.45x** |

输出帧率（生成阶段，不含进程启动）：

| 配置 | 10 s | 30 s |
|---|---|---|
| CP=1 | 1.90 fps | — |
| CP=2 | 2.97 fps | 3.33 fps |
| CP=4 | **4.11 fps** | **4.83 fps** |

CP=4 跑 30 s 视频的墙钟为 **159.66 s**（`/usr/bin/time`），其中约 10.4 s 是 torchrun 启动、模块导入和进程组初始化。

---

## 4. 分阶段耗时（30 s 视频）

| 阶段 | CP=2 | CP=4 | 加速比 |
|---|---|---|---|
| `prepare_inputs`（T5Gemma 编码 10 段 prompt） | 17.70 s | 16.98 s | 1.04x |
| `encode_pixels`（Wan2.2 VAE 编码首帧/参考图） | 1.23 s | 1.05 s | 1.17x |
| `backbone`（61 个 chunk） | 61.41 s | **44.89 s** | **1.37x** |
| `refiner_decode_feedback`（60 个 window + VAE 解码/反馈编码） | 99.93 s | **55.48 s** | **1.80x** |
| 收尾编码 + 报告（残差） | ~35.99 s | ~30.85 s | — |
| **合计** | **216.26 s** | **149.25 s** | **1.45x** |

`prepare_inputs` 几乎不随卡数变化，因为 T5Gemma 的 PP4 相对 PP2 只省了一半层数，而这段本身受 tokenizer、文本长度和流水线气泡影响，计算占比不高。

---

## 5. 稳态单位耗时与扩展效率

稳态口径（斜率，剔除一次性开销）：

| 指标 | CP=1 | CP=2 | CP=4 | CP1→2 | CP2→4 | CP1→4 |
|---|---|---|---|---|---|---|
| backbone（s/chunk） | 1.440 | 1.000 | **0.727** | 1.44x | 1.38x | **1.98x** |
| refiner（s/window） | 2.642 | 1.495 | **0.809** | 1.77x | 1.85x | **3.27x** |

并行效率（相对 CP=1 的加速比 ÷ GPU 数）：

| 配置 | GPU 数 | backbone 效率 | refiner 效率 |
|---|---|---|---|
| CP=1 | 1 | 100% | 100% |
| CP=2 | 2 | 72% | 88% |
| CP=4 | 4 | **50%** | **82%** |

用 Amdahl 定律反推不可并行比例：

- backbone：由 `S(2)=1.44` 或 `S(4)=1.98` 拟合，串行比例约 **34%–39%**
- refiner：由 `S(2)=1.77` 或 `S(4)=3.27` 拟合，串行比例约 **7%–13%**

即 backbone 有三分之一强的耗时无法被 CP 摊掉，而 refiner 只有一成左右。

---

## 6. 显存

| 阶段峰值 | CP=1 | CP=2 | CP=4 |
|---|---|---|---|
| `prepare_inputs` | 17.5 GiB | 9.41 GiB | **6.46 GiB** |
| `backbone` | 25.02 GiB | 20.30 GiB | **17.93 GiB** |
| `refiner_decode_feedback` | 15.12 GiB | 12.88 GiB | **11.73 GiB** |

- backbone 权重本身约 **15.43 GiB**（INT8），在 CP 各档都是全量复制，**不随卡数下降**。
- CP 省的是激活和 KV cache：backbone 从 25.02 → 17.93 GiB，refiner 从 15.12 → 11.73 GiB。
- KV cache 上限为 19 帧（`kv_cache_max_frames=19`），所以 10 s 和 30 s 的 backbone 峰值相同（CP=2 都是 20.30 GiB），显存不随会话长度增长。
- 80 GB 卡上，即使 CP=1 的 25 GiB 也远未触顶；**加卡在这里买的是速度，不是显存**。

---

## 7. 数值一致性

同一输入、同一 seed，不同并行度的成片逐像素比较（0–255）：

| 对比 | 平均绝对差 | p99 | 首帧 | 中段 | 尾帧 |
|---|---|---|---|---|---|
| CP=1 vs CP=2（2 s 片段，49 帧） | 3.26 | 24 | 2.09 | 3.27（第 20 帧） | 3.33（第 48 帧） |
| CP=2 vs CP=4（30 s 片段，721 帧） | 4.93 | 45 | 2.73 | 3.22（第 360 帧） | 4.55（第 720 帧） |

差异来源是不同切分下 kernel 的 tiling 和 FP 累加顺序不同，经 24 层 × 多步去噪逐 chunk 放大。表现为纹理细节层面的差别，内容、构图、口型和运镜一致，不是质量退化。

两条成片均通过 `validate_transformers.py` 的全部断言：张量有限、生成帧非常量、帧间有变化、H.264 帧数/帧率/分辨率匹配、Avatar 输出含音轨。

---

## 8. 分析：为什么 refiner 近线性、backbone 饱和

| 因素 | backbone | refiner |
|---|---|---|
| 每单位 token 数 | 3 096（3 latent frame × 43×24） | 12 384（3 × 86×48） |
| 每单位网络前向次数 | **3 次**（Euler step：0→0.75→0.953→1.0） | **1 次**（单步 upscaler） |
| QKV 投影 | 全量权重、按 token 切 | 权重按 head band `narrow`，head 并行 |
| KV cache | 按 head 分片，19 帧滑动窗口 | 无跨 window KV（有 HR 参考帧反馈） |
| 单位内含的串行工作 | embedding、rope、KV concat、condition gather、chunk 收尾 gather、final layer | VAE 解码/编码（按时空 2D 切分，可并行） |

- backbone 的 token 量只有 refiner 的 1/4，且每 chunk 要跑 3 次网络，**每层 all-to-all 的固定延迟被重复 3 次**，摊薄能力更差。这直接对应 Amdahl 反推出的 ~35% 串行比例。
- refiner 的 token 多、单次前向、qkv 又按 head 切权重，计算密度高，所以 4 卡仍有 82% 效率。
- 这也解释了为什么 CP=2→4 时，refiner 的收益（1.85x）大于 backbone（1.38x）。

**实践含义**：如果 GPU 预算有限，把卡优先给 refiner 收益更高；如果要做阶段拆分（Studio 形态），refiner 是瓶颈，应给它更多卡或更强的卡。

---

## 9. 与官方 Studio 配置的关系

- **本次 = 官方 CLI 配置**：4 卡、CP=4、backbone → refiner 串行。官方 README 对 CLI 的硬件要求就是 4 张 GPU。
- **官方 Studio = 8 卡、4+4 两级流水**：backbone 服务（GPU 4–7）与 front 服务（GPU 0–3，refiner + streaming VAE + H.264）通过 `SharedChunkQueue`（2 slot × 16 MB）连接，稳态吞吐为 `max(T_backbone, T_refiner)` 而非两者之和。
- 用本次 CP=4 的单阶段数据**粗略估算** Studio 形态（未实测，需 8 卡）：30 s 视频的生成阶段约为 `max(44.89, 55.48) ≈ 55.5 s`，即约 13 fps。这比继续把 CP 开大更划算——受 Amdahl 限制，CP=8 对 backbone 的额外收益很小。

---

## 10. 复现命令

```bash
cd /root/paddlejob/workspace/env_run/vidu/Vidu-S3

# CP=4（官方 CLI 配置）
CUDA_VISIBLE_DEVICES=0,2,6,7 VIDU_NPROC=4 \
/root/paddlejob/workspace/env_run/vidu/.venv/bin/python -m engine.apps.offline_inference \
  avatar --variant mini \
  --model-root /root/paddlejob/workspace/env_run/vidu/models \
  --duration 30 --output /root/paddlejob/workspace/env_run/vidu/outputs/avatar-mini-30s-cp4.mp4

# CP=2（对比用）
CUDA_VISIBLE_DEVICES=0,2 VIDU_NPROC=2 \
/root/paddlejob/workspace/env_run/vidu/.venv/bin/python -m engine.apps.offline_inference \
  avatar --variant mini \
  --model-root /root/paddlejob/workspace/env_run/vidu/models \
  --duration 30 --output /root/paddlejob/workspace/env_run/vidu/outputs/avatar-mini-30s.mp4
```

---

## 11. 附录：原始数据

| 配置 | 输出视频 | 校验报告 | 运行日志 |
|---|---|---|---|
| CP=1 10 s | `outputs/avatar-mini-10s-cp1.mp4` | `outputs/avatar-mini-10s-cp1.json` | `run_cp1_10.log` |
| CP=1 20 s | `outputs/avatar-mini-20s-cp1.mp4` | `outputs/avatar-mini-20s-cp1.json` | `run_cp1_20.log` |
| CP=2 10 s | `outputs/avatar-mini-10s-cp2.mp4` | `outputs/avatar-mini-10s-cp2.json` | `run_cp2_10.log` |
| CP=2 30 s | `outputs/avatar-mini-30s.mp4` | `outputs/avatar-mini-30s.json` | `run_30s.log` |
| CP=4 10 s | `outputs/avatar-mini-10s-cp4.mp4` | `outputs/avatar-mini-10s-cp4.json` | `run_cp4_10.log` |
| CP=4 30 s | `outputs/avatar-mini-30s-cp4.mp4` | `outputs/avatar-mini-30s-cp4.json` | `run_cp4_30.log` |

JSON 报告包含每个 rank 的阶段耗时、峰值显存、张量统计、prompt 时间线、输入 sha256 和输出码流探测结果。

CP=4 30 s 成片 sha256 前 16 位：`4fb51a232fe6cad7`；CP=2 为 `5b465d37849ff304`。