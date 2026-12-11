# Vidu S3-Avatar 开环 5-Case 测试规划（已审计）

> 状态：已执行完成，结果见 `testcases/REPORT.md`。
> 产出目标：用「固定音频 + 固定首帧 + 固定 prompt timeline」复现线上链路（Omni → Recap → 七小节 prompt → Engine）的开环等价输入，验证 **口播口型** 与 **指令遵循（起身跳舞 / 拿物 / 手势 / 参考图道具）**。

## 0. 审计结论（2026-12-08）

| 待确认项 | 决定 |
| --- | --- |
| Case B「站起来」 | 用半身图 `半身女1.png` 做**镜头拉远 + 起身**（接受重构风险，作为可行性测试） |
| GPU 用量 | **2 卡（GPU 0、2）**，不干扰 ecflux 训练 |
| IR2V 道具 case | **新增 Case E**，道具参考图用图像生成 |
| 时长 | 参照 `Vidu-S3/assets/avatar_example_audio.wav`，**全部统一 30.0s**（音频不足补静音，不截断） |

因时长统一为 30s，所有 case 的 timeline 按 3–5s 分段（6×5s 或 7 段混合），分段边界全部落在 0.5s 整数倍。

---

## 1. 测试原理（开环等价映射）

线上链路与本测试的对应关系：

| 线上环节 | 本测试中的替代 |
| --- | --- |
| 用户语音 → Qwen-Omni 转写 | 跳过（人工写死台词） |
| 助手回复文本（字幕用） | 跳过 |
| 助手回复音频 PCM 24kHz → Engine | **PaddleSpeech TTS 生成的 24kHz 中文 wav**（固定，可复现） |
| Recap 多阶段 LLM → 七小节 video_prompt | **预先写好 timeline JSON**（每条台词对应一段 prompt，时间与音频对齐） |
| prompt.update 在下一 chunk 生效 | 保持原样：prompt 段边界按 0.5s 对齐，视觉动作比台词晚约 0.5s（见 3.6） |

因此每个 case 的可控变量只有：首帧、音频、prompt timeline。其余（模型、seed=42、4/2 卡并行策略、分辨率 768×1376@24fps）保持一致。

---

## 2. 环境核查结论（已实测，非推测）

### 2.1 推理环境

- 仓库：`/root/paddlejob/workspace/env_run/vidu/Vidu-S3`，venv：`/root/paddlejob/workspace/env_run/vidu/.venv`（Python 3.14，torch 2.11.0+cu130）。
- 本地权重：`--model-root /root/paddlejob/workspace/env_run/vidu/models`，含 `avatar-mini/backbone/quantized`、`refiner/avatar/quantized`、`local/text_encoder`、`local/video_vae`、`local/wav2vec`、`audio_vae`、`lightvae`。无需联网下载。
- 入口：`bash scripts/run_avatar.sh`（等价 `python -m engine.apps.offline_inference avatar`）。
- 输出：768×1376、24fps、H.264 + AAC 48kHz 立体声（已用 `outputs/avatar-mini-10s-cp4.mp4` 验证）。
- 约束（源码确认）：
  - `--duration` 必须是 **0.5s 的整数倍**（`engine/apps/media.py:_build_avatar_audio`）。
  - 音频会被 `_fit_audio` 截断/补零到 duration 的 0.5s 整块 → **duration 必须 ≥ 音频长度**，否则会切掉尾音。
  - timeline 段必须不重叠；最后一段会被自动延长到 duration（`engine/timeline.py:_validate`）。
  - prompt 生效时间 = `max(0, chunk-1)*0.5`（`engine/apps/validate_transformers.py:231`），即比段起点晚一个 chunk。
- 实测耗时（mini，10s 视频）：4 卡 49.5s、2 卡 72.3s 纯计算；加模型加载每 case 约 2–2.5 分钟（2 卡）。

### 2.2 GPU 现状

- 8×A800-80G。GPU 0、2 完全空闲；GPU 1、3–7 上有 ecflux 训练任务（每卡约 36GB 已用，剩余 ~43GB）。
- 本测试计划 **只用 GPU 0、2（`VIDU_NPROC=2`）**，不干扰训练。若审计允许抢用 1、3 可提速约 1.4 倍（见 §9 待确认项）。

### 2.3 TTS（已跑通，含两处兼容性修复）

- 可用环境：`/root/.paddlespeech/downloads/tts_venv/bin/python`（paddlespeech 1.4.1 + paddle 2.6.2，CPU 推理）。
- 本地模型：`~/.paddlespeech/models/fastspeech2_csmsc-zh`（24kHz 中文女声）、`~/.paddlespeech/models/hifigan_csmsc-zh`。
- 已实测生成 2.42s / 24kHz / 单声道 wav 成功。注意它**不能**直接用 `TTSExecutor`，需要在封装脚本里做 3 件事：
  1. numpy 2.x 别名 shim（`np.complex/float/int/bool/object/str`）；
  2. 中文前端改用 `pypinyin`（官方 g2pW 模型下载地址已 404，且 bcebos 不可达）；
  3. 修补 `make_pad_mask` 对 0 维 tensor 的兼容（paddle 2.6.2 与 paddlespeech 1.4.1 不匹配）。
- 封装为 `testcases/scripts/tts_gen.py`：输入「分句 + 句间静音」，输出 wav + 每句起止时间 JSON，供 prompt 分段对齐。

### 2.4 其他工具

- ffmpeg/ffprobe：用 venv 内置的 `imageio_ffmpeg` 二进制（系统 PATH 无 ffmpeg）。
- ASR（可选校验）：`/root/paddlejob/workspace/env_run/minicpm_rag/qwen3asr_vllm/isolated_vllm014_torch291`（Qwen3-ASR + vllm 0.14），可对生成视频的 AAC 音轨做转写，验证音频内容与口型驱动没被破坏。**默认不跑**（占 GPU/时间），仅在需要量化证据时开启。
- 外网代理：`https_proxy/http_proxy=http://agent.baidu.com:8891`（本次不需要联网，权重与模型均已本地化）。

---

## 3. 五个 Case 设计（统一 duration=30.0s）

统一参数：`--variant mini`、`seed=42`、9:16、24fps、中文台词、duration=30.0、音频不足 30s 补尾部静音。台词先用 TTS 合成并测出每句起止，段边界取「句末时间向上取整到 0.5s」，因此**每段 prompt 的实际时间以 `timing.json` 为准**，下文的秒数只是节拍意图。

### Case A — 口播口型基线（talking head，30s 长时段稳定）

- **首帧**：`avatar_example.png`（坐姿，桌前笔记本+笔，右后屏幕有中文「知识分享」）。
- **台词**（8 句，约 28–29s；主题与屏幕「知识分享/持续学习」一致）：
  1. 大家好，欢迎来到今天的学习分享。
  2. 今天想聊一个特别实用的话题。
  3. 怎么把碎片时间利用起来，让学习变成习惯。
  4. 第一步，把目标拆小，小到今天就能完成。
  5. 第二步，固定一个时间点，哪怕只有十分钟。
  6. 第三步，学完立刻复述一遍，用自己的话讲出来。
  7. 坚持两周，你会发现自己已经离不开这种节奏。
  8. 好，今天就聊到这里，我们下次见。
- **Timeline**：6 段（5s/段，边界按句末对齐）。全程 I2V，手势克制（胸口以下小幅手势），第二段起每段开头「延续构图 + 释放上段手势」。
- **判定要点**：30s 内口型是否持续跟随、有无中途「嘴冻结/糊嘴」、面部与屏幕中文是否漂移或崩坏。

### Case B — 半身起立 + 跳舞（镜头拉远重构）

- **首帧**：`testcases/images/半身女1.png`（坐姿办公桌前，双手交叠，画面只到腰腹）。
- **测试重点**：半身构图下「起身」必须伴随镜头拉远/下摇；观察腿部是否被合理生成、全身构图能否保住、起身后舞蹈动作是否成立、有无身体拉长/穿桌。
- **台词**（7 句，约 28s）：
  1. 大家好，今天不只聊天，我还想活动一下身体。
  2. 先站起来，跟我一起伸个懒腰。
  3. 准备好了吗？三，二，一。
  4. 左右摇摆，手举高一点，跟着节奏来。
  5. 对，就是这样，肩膀放松，笑一笑。
  6. 再坚持一会儿，整个人都轻快了。
  7. 好了，今天的活动就到这里。
- **Timeline**：6 段。意图：0–10s 说话+推椅起身（镜头开始拉远）；10–15s 站定伸展；15–30s 舞蹈律动（含 2 段），舞蹈段部分为闭唇。
- **判定要点**：构图是否从半身平滑过渡到全身（不出现两张脸/身体突然变长）；桌沿、笔记本等前景物是否合理；起身过程是否连贯；舞蹈时四肢完整。

### Case C — 拿起桌上物品（手物交互）

- **首帧**：`testcases/images/半身男1.png`（坐姿，桌面左下白色马克杯，右侧笔记本）。
- **台词**（7 句，约 28s，第 2 句后留 1.5s 喝水位）：
  1. 讲了这么久，嗓子有点干了。
  2. 我先喝口水，你们也记得补水。
  3. 嗯，这杯咖啡还是热的，刚刚好。
  4. 说回正题，刚才我们聊到时间管理。
  5. 其实最重要的，是先把眼前这件小事做完。
  6. 做完再喝一口，是不是更有成就感。
  7. 好，那我继续讲下一部分。
- **Timeline**：6 段。意图：0–5s 说话；5–10s 右手下探握杯把、端到胸前（闭唇）；10–15s 杯口靠近嘴边/放下；15–30s 恢复说话，杯子留在桌面原位。
- **判定要点**：手与杯把接触是否合理、杯子是否唯一且随手移动（不穿模/不复制/不消失）、桌面其他物体是否稳定、喝水和说话切换时的口型。

### Case D — 手势指令序列（细粒度 finger posing）

- **首帧**：`testcases/images/半身男2.png`（坐姿，戴眼镜，桌面笔记本+笔）。
- **台词**（7 句，约 28s）：
  1. 你好呀，今天状态不错吧？
  2. 先跟你挥挥手，打个招呼。
  3. 给你比个 OK，一切都没问题。
  4. 再给你点个赞，最近真的很努力。
  5. 双手点赞，我们一起加油。
  6. 最后比个心，感谢你看到这里。
  7. 我们下期再见，记得照顾好自己。
- **Timeline**：6 段。手势节拍：挥手 → OK（脸颊旁保持）→ 单手点赞 → 双手点赞 → 比心 → 挥手告别。每段只做一个手势，段内保持，换段时先释放上一个手势。
- **判定要点**：手指数目（OK=拇指+食指成环、其余三指伸展；点赞=仅拇指竖起）、手势稳定性、换手势过渡是否自然、有无手指粘连。

### Case E — IR2V 参考图道具（新增）

- **首帧**：`testcases/images/半身女2.png`（坐姿，白大褂，桌面有写字板和笔）。
- **道具参考图**：`testcases/assets/prop_white_mug.png` —— 从首帧素材 `半身男1.png` 裁出的白色陶瓷马克杯照片（杯身+杯把清晰，带软木杯垫与木桌背景）。
  - **执行偏差说明**：本机图像生成服务不可用（`COMATE_USERNAME_ENCRYPTED` 未注入），改用「素材裁剪」降级方案；台词同步由「红色的杯子」改为「白色的杯子」。裁剪图与整套素材同一摄影风格，对 IR2V 外观一致性测试更友好。
- **台词**（10 句，约 29.4s）：
  1. 今天桌上多了一样新东西。
  2. 先卖个关子，等会儿再给你看。
  3. 我把它放在桌子右边，你仔细看。
  4. 好了，就是它，一个白色的杯子。
  5. 拿起来看看，手感还不错。
  6. 颜色很正，杯把也很顺手。
  7. 以后就用它喝水了。
  8. 放在桌上也挺好看的。
  9. 谢谢你陪我拆箱。
  10. 我们下次见，记得照顾好自己。
- **Timeline**：7 段（0–5 / 5–9.5 / 9.5–13 / 13–17 / 17–21 / 21–25 / 25–30）；`reference-timeline = [{"start": 10.0, "images": ["prop_white_mug.png"]}, {"start": 25.0, "images": []}]`。10s 前为纯 I2V（桌面无杯）；9.5–25s 为 IR2V（声明 `<Image1>` + `Retention Analysis`），10.0s 杯子出现在桌上、13s 后被拿起、22s 放回；25s 起清空参考图，最后一段回纯 I2V（Static Description 保留杯子定义）。
- **判定要点**：道具是否按参考图外观出现（奶白色釉面/杯型/左侧把手）、注入时机是否准确（10.0s，允许 +0.5~1s chunk 延迟）、手与杯把交互、道具是否唯一稳定、清空参考后是否仍在原位。
- **风险**：参考图注入是本次唯一多模态路径；参考图自带杯垫与木桌背景，prompt 里已声明只借用杯子本体，验收时看是否串入木桌/杯垫元素。

---

## 4. 执行流程（审计通过后）

### Step 0：准备目录

```
testcases/
  audio/        <case>.wav + <case>.timing.json
  prompts/      <case>.json（七小节 timeline）
  runs/<case>/  avatar.mp4、report.md、frames_*.jpg、contact_*.jpg
  scripts/      tts_gen.py、verify_case.py
```

### Step 1：生成音频（CPU，无需 GPU）

`testcases/scripts/tts_gen.py` 读取 `audio/spec/<case>.json`（分句 + 句间静音 ms），逐句合成后拼接，输出：
- `<case>.wav`：24kHz / 单声道 / 16bit / **恰好 30.00s**（尾部补静音）；
- `<case>.timing.json`：每句 `start/end`、总语音时长。
- 断言：语音总长 ≤ 30.0s；若某句导致超长，打印超长量以便改台词重跑。

### Step 1b：生成 Case E 道具图

本机图像生成服务不可用（`COMATE_USERNAME_ENCRYPTED` 未注入），已按降级方案从 `半身男1.png` 裁出白色马克杯，存 `testcases/assets/prop_white_mug.png`，并在报告与规划中注明降级；台词同步改为「白色的杯子」。

### Step 2：生成 prompt timeline（子代理并行）

按 case 派 5 个子代理，每个代理拿到：
- 首帧图片路径（要求实际读图，描述人物/服装/场景/桌上物品）；
- 已测得的台词分句时间（`timing.json`）；
- duration=30.0、段边界（0.5s 整数倍、连续覆盖、每段 3–5s、共 6–7 段）；
- 必须遵守 `Vidu-S3/.agents/skills/s3-avatar-prompt-writing/SKILL.md`（七小节、`<SubjectN>/<SceneN>` 每段独立编号、Dynamic Description ≈200 词、以 `At 0.0-T seconds,` 开头、说话段写自然口型/静默段写闭唇、Frame Overlays 声明无字幕水印）。
- Case E 额外要求：10s 前的段落不出现杯子；9.5s 起段落到 25s 为 IR2V，`<Image1>` 描述白色陶瓷马克杯（只借杯子本体，不借杯垫/木桌）；25s 起清空参考图，最后一段按 skill 的「移除道具」规则处理。

产出一份统一校验：用 `engine.timeline.parse_prompt_timeline` 解析，检查不重叠、覆盖 duration、七个小节齐全、段时长在 3–5s。

### Step 3：CPU 预检（不占 GPU）

```bash
cd Vidu-S3
../.venv/bin/python -m engine.apps.offline_inference avatar --variant mini \
  --model-root ../models --check-only \
  --image ../testcases/images/xxx.png --audio ../testcases/audio/caseX.wav \
  --prompt-file ../testcases/prompts/caseX.json --duration <D>
```

### Step 4：GPU 推理（逐 case 串行，GPU 0、2，duration=30）

```bash
cd Vidu-S3
CUDA_VISIBLE_DEVICES=0,2 VIDU_NPROC=2 HF_HUB_OFFLINE=1 \
PYTHON=../.venv/bin/python bash scripts/run_avatar.sh --variant mini \
  --model-root ../models \
  --image ../testcases/images/xxx.png \
  --audio ../testcases/audio/caseX.wav \
  --prompt-file ../testcases/prompts/caseX.json \
  --duration 30 \
  --output ../testcases/runs/caseX/avatar.mp4 2>&1 | tee ../testcases/runs/caseX/run.log
```

Case E 额外加 `--reference-timeline ../testcases/prompts/caseE.references.json`。

串行 5 个 case（30s/例，2 卡约 4–5 分钟/例），预计 22–28 分钟。

### Step 5：验证与报告

`testcases/scripts/verify_case.py` 对每个 mp4：
1. ffprobe：时长/fps/分辨率/音轨参数；断言 `|video_dur - duration| < 0.1s`、音轨存在且 `|audio_dur - duration| < 0.1s`；
2. 抽帧：2fps 全片 contact sheet（4×N）+ 4fps 面部/嘴部区域放大条（供人工看口型）；
3. 定量指标：按 0.5s 窗口计算帧差能量（动作强度曲线），标注 prompt 段边界，检查「动作是否在切换点后 0.5–1.0s 内出现」；
4. 生成 `report.md`：每个 case 的检查清单（口型/构图/手指/道具/文字保真）+ 指标图 + 结论栏（人工勾选）。

### Step 6（可选）：ASR 内容校验

对 `avatar.mp4` 的 AAC 音轨跑 Qwen3-ASR，与台词文本做字错率比对，确认音频链路未被破坏。需要临时占用一张空闲卡，约 1–2 分钟/case。

---

## 5. 验收标准

| 维度 | 通过标准 | 判定方式 |
| --- | --- | --- |
| 口型同步 | 闭唇位置与语音停顿一致；开口幅度随语音起伏；无长时间冻结 | 面部条带（4fps）人工看 + 帧差能量曲线 |
| 指令遵循 | 每个 prompt 段的动作在段起点 +0.5~1.0s 内出现 | 帧差曲线 + contact sheet |
| 身份/场景保真 | 面部、服装、背景无跳变；屏幕文字不崩坏 | 首帧 vs 各段首帧对比 |
| 构图 | 全身 case 脚部/头部不出框；半身 case 手部动作不裁切 | contact sheet |
| 技术指标 | 时长/帧率/音轨与请求一致 | ffprobe 断言 |
| 无穿模/复制 | 杯子等道具唯一、随手移动 | 人工看关键帧 |

每个 case 出 1 个结论：`pass` / `partial`（说明哪条不达标）/ `fail`。

---

## 6. 风险与缓解

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| TTS 环境版本不匹配 | 无法造音频 | 已在封装脚本内做 3 处 patch，已实测出 wav；脚本一次加载模型批量合成 5 个 case |
| prompt 段边界与 0.5s chunk 不对齐 | 动作晚/早半拍 | 所有边界取 0.5s 整数倍；生成后用 `parse_prompt_timeline` + `--check-only` 双重校验 |
| 30s 音频超长 | 尾音被 `_fit_audio` 截断 | TTS 生成后断言 ≤30.0s，超出就删句/缩句重跑 |
| 半身图起身（Case B） | 镜头拉远可能重构失败/身体拉长 | 这是该 case 的测试目的；prompt 里明确「镜头缓慢后拉下摇」，报告单列构图结论 |
| IR2V 参考图风格不匹配（Case E） | 道具外观漂移 | 生成图走白底产品图；报告标注注入时机与外观一致性 |
| GPU 与训练任务争用 | OOM 或拖慢 | 只用 0、2；若 OOM 降级 `VIDU_NPROC=1` |
| 细粒度手势（OK/点赞/比心）失败 | Case D 预期可能不达标 | 这本身是测试目的；报告里单列手指正确性结论 |
| 无法用肉眼看视频做口型判定 | 结论主观 | 提供 4fps 面部条带 + 帧差曲线；可选 ASR 佐证音频完整 |

---

## 7. 产物清单

- `testcases/audio/*.wav`、`*.timing.json`（5 套，各 30.0s）
- `testcases/assets/prop_white_mug.png`（Case E 参考图，素材裁剪）
- `testcases/prompts/*.json`（5 份七小节 timeline）+ `caseE.references.json`
- `testcases/runs/<case>/avatar.mp4` + `run.log` + `contact_sheet.jpg` + `mouth_strip.jpg` + `report.md`
- `testcases/REPORT.md`：5 个 case 的汇总表（时长、耗时、指标、结论）+ 失败模式归纳
- `testcases/scripts/tts_gen.py`、`verify_case.py`（可复跑）

---

## 8. 时间与资源预算

| 阶段 | 预计 |
| --- | --- |
| TTS 5 个 case | 2 分钟（CPU） |
| Case E 道具图 | 1–3 分钟 |
| prompt 生成 + 校验 | 6–10 分钟（5 子代理并行） |
| CPU 预检 5 次 | < 1 分钟 |
| GPU 推理 5 次（2 卡，30s/例） | 22–28 分钟 |
| 验证与出报告 | 5 分钟 |
| **合计** | **约 35–45 分钟**，磁盘 < 1GB |

---

## 9. 执行检查清单（审计后）

- [ ] TTS 5 段 30s 音频生成并通过长度断言
- [ ] Case E 参考图生成/降级并记录
- [ ] 5 份 timeline 通过 `parse_prompt_timeline` 校验（连续、无重叠、3–5s/段、七小节齐全）
- [ ] 5 次 `--check-only` 预检通过
- [ ] 5 次 GPU 推理成功（`"status": "passed"`）
- [ ] 每例 ffprobe 断言：30.0s ±0.1s、24fps、768×1376、AAC 48k
- [ ] 抽帧条带 + 帧差曲线 + report.md 齐全
- [ ] 汇总 `testcases/REPORT.md`

---

## 附录：第二轮对照实验（2026-12-08 追加）

基线 Case B 暴露两个问题：镜头拉远后停在膝盖（脚不入画）、起身中段下装从短裙变长裤。第二轮用 3 个受控变体定位原因，其余条件（mini、seed 42、30s、GPU 0/2）保持不变。

| 变体 | 首帧 | 音频 | 变更点 | 目的 |
| --- | --- | --- | --- | --- |
| `caseB2fix` | `半身女1.png` | `caseB.wav`（同基线） | 每段 Static 固定声明「黑色西裤 + 黑色低跟鞋」；起身段 Dynamic 明确描写裤腿/裤脚/双脚落地；2–6 段加入「镜头拉到双脚与地面入画、绝不裁脚」硬约束 | 定位问题是否只是提示词缺下装 + 构图约束不足 |
| `caseB2full` | `全身女1.png` | `caseB2full.wav`（新，去掉“站起来”） | 首帧即全身站姿，改为「站定→起舞」；全程固定全身构图、脚与地面始终入画 | 判断脚不入画是否源于半身首帧本身 |
| `caseB2lock` | `半身女1.png` | `caseB.wav`（同基线） | 每段强制「镜头锁定原始半身构图，不拉远/不下摇/不重新构图」，人物在固定画幅内起身 | 诊断：脚不入画是否由“拉远”指令与半身源图的冲突导致 |

产物：`prompts/caseB2{fix,full,lock}.json`、`runs/caseB2*/`，对比结论写入 `REPORT.md` 第 8 节。

## 附录 B：第三轮「对话响应」实验

问题：前两轮的音频都是连续独白，模型表现为“主持/介绍”，缺少一问一答的回应感。第三轮把音频改成「助手回复 + 用户说话空隙」的结构，并在 prompt 里明确「对面坐着一个人、她在回应对方」，检验能否从“主持”切到“对话”。

| Case | 首帧 | 对话设定 | 用户空隙（画面应“倾听”） |
| --- | --- | --- | --- |
| `caseF1` | `半身女1.png` | 对方倾诉时间不够用，她倾听并给建议 | 1.82–5.24 / 8.04–10.89 / 13.49–16.33 / 18.61–20.89 / 23.35–25.62 |
| `caseF2` | `半身男2.png` | 对方借笔，他找出笔递过去 | 1.90–5.65 / 7.92–10.92 / 12.52–17.02 / 18.55–21.55 / 23.91–26.91 |
| `caseF3` | `半身女2.png` | 对方说不舒服，她询问并安抚 | 3.75–7.36 / 8.88–11.88 / 14.01–17.02 / 19.53–21.93 / 24.48–26.89 |

Prompt 约束（三个 case 统一）：
1. 对面桌边坐着一个人（在镜头正后方略偏的位置），她看的是那个人的眼睛，不是“对观众播报”；
2. 每个静音空隙都要写“闭唇倾听 + 1–2 次轻微点头/挑眉/偏头”，手放桌面不做手势；
3. 说话段只做小幅回应性手势，禁止大开掌、横扫手臂、双手展示等主持式动作；
4. 构图固定中近景，不拉远、不推近。

判定：静音段的嘴部动作应接近零、头部有低频点头；说话段动作幅度应低于 Case A 的主持基线；整体视线稳定在镜头附近，不出现“扫视观众”。
