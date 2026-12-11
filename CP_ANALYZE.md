

The user wants:
1. Explanation of jargon terms like all-to-all
2. Overall picture: what backbone and refiner each do
3. More detail on the sharding methods and comparisons

I should write a tutorial-style explanation, grounded in the actual code. No need for more tool calls probably, but let me make sure I have the details right about backbone vs refiner roles.

Let me recall from the code:
- Backbone: generates low-res latent video chunks (512 area preset), conditioned on audio (DAC latents + wav2vec features), caption (T5Gemma), first frame, reference images. It's a diffusion transformer with 3 Euler steps per chunk, causal with KV cache. Output: video_latent [1,48,3,43,24] per chunk.
- Refiner: takes the low-res latent window (3 latent frames at 43x24), plus a high-res reference (hr_reference, 86x48), plus audio_ref, and produces a refined latent [1,48,3,86,48] → then VAE decodes to 1376x768 pixels. So the refiner does 2x spatial upsampling (43x24 → 86x48) plus detail refinement. It's a separate 12.9B dense model. It runs one pass per window (no multi-step Euler in the refiner? Let me verify).
- LightVAE decoder: decodes the refined latent to RGB frames.

Let me verify the refiner's step count and function. From `dense_refiner.py` the `infer` probably does a single forward. Let me check to be accurate. Also the refiner takes `reference_latent` = the high-res reference encoded from the last decoded frame (feedback), i.e., HR conditioning.

Let me quickly check `ViduS3AvatarRefinerRequest` and the refiner's infer to describe it correctly.

Also the video VAE: `hr_reference` is encoded by WVAE from the 2x image (2*height, 2*width) → [1,48,1,86,48].

Let me confirm: in validate_transformers `encode_pixels`, for avatar:
```
data["source_latent"] = vae.encode_single_image(pixels)  # 43x24
data["hr_reference"] = vae.encode_single_image(hr_image)  # 2x → 86x48
```
Then `refine_decode`:
```
windows = [torch.cat(low_res[:2], dim=2), *low_res[2:]]
reference = data["hr_reference"]
request = ViduS3AvatarRefinerRequest(video_latent=window, audio_ref=..., reference_latent=reference, latent_start=start, seed=...)
refined = model.infer(request).video_latent
frames = vae.streaming_decode_chunk(refined[0])
...
reference = vae.encode_single_image(frames[-1:]).transpose(1,2)  # feedback from decoded frame
```
So the refiner outputs 86x48 latents (2x the backbone's 43x24), and the VAE decodes to 1376x768 (2x of 688x384).

The refiner is a 12.9B dense model, one forward per window (no iterative denoising). Let me verify by checking `dense_refiner.py` infer.

Let me also check whether the refiner uses timesteps. Earlier grep showed no "timesteps" in dense_refiner.py, so it's single-pass. Good.

Now, for the explanation of all-to-all vs all-reduce vs all-gather vs reduce-scatter vs broadcast, I should give a clear "communication primitives 101" section with a small table and an intuitive diagram in text.

Let me define:
- All-reduce: every rank ends with the sum of all ranks' tensors. (e.g., 4 ranks each with a partial sum of the same shape → all get the total)
- Reduce-scatter: the sum is computed, but each rank only keeps its 1/P slice. Total data movement is lower than all-reduce (which is reduce-scatter + all-gather).
- All-gather: every rank gets all ranks' slices concatenated.
- All-to-all: every rank sends a different chunk to every other rank (a transpose of a distributed matrix). Used to convert between "split by sequence" and "split by heads".
- Broadcast: one rank sends to all.

Then explain with a concrete 2-rank example using token/head shapes:
- Rank0 has tokens 0..1547, all 32 heads; Rank1 has tokens 1548..3095, all 32 heads.
- After all-to-all: Rank0 has all 3096 tokens, heads 0..15; Rank1 has all tokens, heads 16..31.
- This is a "matrix transpose" of the 2D distribution (tokens × heads).

That's the heart of Ulysses. A diagram:

```
before:            rank0: [T0 T1 | H0..H31]     rank1: [T2 T3 | H0..H31]
after all-to-all:  rank0: [T0 T1 T2 T3 | H0..H15]  rank1: [T0 T1 T2 T3 | H16..H31]
```

Then why: attention needs each query to see all keys, so you can't split the sequence for the attention op (unless you do ring attention). But you CAN split heads, because heads are independent. So you transpose the layout.

Now, the overall pipeline:
- Audio → DAC (audio VAE) → audio latents; wav2vec → speech features.
- Text → T5Gemma → caption embeddings.
- Backbone: per 0.5s chunk, takes noisy latent (3 frames at 43×24 = 3096 tokens), conditions on caption/audio/first frame/reference, runs 3 Euler steps of a 24-layer DiT, outputs clean low-res latent [1,48,3,43,24].
- Refiner: takes the chunk's latent + high-res reference (86×48) + audio_ref, runs one pass of a 24-layer 12.9B DiT, outputs [1,48,3,86×48] = 2x spatial.
- LightVAE decoder: decodes to RGB 1376×768 at 24fps.
- The whole thing is chunk-by-chunk causal with a KV cache bounded at 19 frames.

I should explain why two models: the backbone at 512 area preset is cheap enough to run 3 steps per chunk; the refiner only needs 1 step because it's doing detail/upsampling from a good low-res latent. This division of labor is why the refiner is 12.9B (bigger than expected) but single-step.

Wait — is the refiner really bigger? Mini backbone 19.2B, refiner 12.9B. Yes, refiner is large but single-pass.

Let me verify the refiner is single-pass by checking `dense_refiner.py` infer.

Let me read the infer function.

Also, I want to explain the "sequence parallel" vs "tensor parallel" distinction with a concrete weight-matrix picture:
- TP column-parallel: W [out, in] split along out → each rank computes a slice of output features. Input replicated.
- TP row-parallel: W split along in → each rank computes a partial sum; need all-reduce.
- Sequence parallel: W replicated; input split along tokens (rows of X). No comm for the linear itself, but attention needs the transpose.

And for MoE: 
- TP-over-experts: each expert's weights split 4 ways; all GPUs compute every token's expert? Or each token's top-k experts are computed with each rank doing 1/4 of the expert's neurons → needs all-reduce/combine.
- EP: different experts live on different GPUs; tokens are routed via all-to-all.

Let me check the MoE code to describe correctly. From moe.py:
- `self.experts.linear_fc1.tp_partition = "column"`, `linear_fc2 = "row"`.
- `reduce_scatter_sequence(partial, counts, self.tp_group)` after fc2.
- There's `ExpertRouting`, `grouped_w4a8_linear`.

Let me look at the MoE forward to see whether tokens are gathered to all ranks (i.e., each rank computes all tokens' experts on its shard). If weights are sharded by TP and tokens are sharded by SP, then each rank has its token shard, but expert routing is per token; each rank computes its own tokens' experts using its weight shard → partial sums → reduce-scatter across TP ranks. That works without all-to-all routing. So it's TP, not EP.

Let me verify by reading moe.py forward around 193-240.

Let me do a quick read to be accurate.

Also `gather_sequence` in moe.py:181 (`paired`) suggests they gather tokens across TP ranks for some fused operation. Let me look.

Let me read the relevant section.

I'll also check `dense_refiner.py` infer for step count.

Let me run these reads.

我先把几个关键概念和 backbone/refiner 的分工用代码确认一遍，再展开讲。

```run_command
{"description":"Read MoE expert computation and routing","command":"cd /root/paddlejob/workspace/env_run/vidu/Vidu-S3 && sed -n '160,240p' engine/transformer/modules/moe.py"}
```

```run_command
{"description":"Check refiner forward passes","command":"cd /root/paddlejob/workspace/env_run/vidu/Vidu-S3 && grep -n \"def infer\" -A 40 engine/transformer/models/dense_refiner.py | head -60"}
```

Let me see more of the refiner infer to confirm single-pass.

The `upscaler(window)` suggests the refiner is a deterministic upscaler network (not a diffusion sampler). It takes the LR window and produces the HR latent in one pass. Let me confirm by looking further.

Let me read lines 165-200.

Also the MoE details: `MLP.forward` gathers the sequence across TP before the column-parallel fc1, then reduce-scatters after fc2. That's "TP + sequence parallel" exactly: activations are token-sharded between layers, and gather_sequence before the MLP (because column-parallel needs the full tokens? Actually column-parallel can work on sharded tokens too; but they gather to full tokens to make the GEMM bigger? Interesting.)

Hmm: `MLP.forward` does `x = gather_sequence(x, counts, self.tp_group)` then `fc1` (column) then `fc2` (row) then `reduce_scatter_sequence`. So they all-gather the token shards before the FFN and reduce-scatter after. That's Megatron SP exactly (all-gather before, reduce-scatter after), with the difference that the all-gather is explicit.

Wait, Megatron SP: after a row-parallel linear you have token-sharded activations. Before the next column-parallel linear you all-gather. After row-parallel you reduce-scatter. Yes, exactly.

For the MoE block (`MoEAttention`/`MoEBlock`), the code at lines ~160-181 shows:
- `paired` buffer with 2*local rows per rank, all-to-all? Let me look at lines 130-165 to see. It seems they use a "paired" buffer and `dist.all_to_all_single` to exchange tokens for routing balance (to ensure each rank sees all tokens' routing? Or to balance experts?).

Let me read lines 120-165.

Actually, the exact MoE routing isn't essential for the user's question. I can describe it at a high level: expert weights are TP-sharded (each GPU holds 1/4 of every expert), routing decisions are computed with the gate replicated, tokens are exchanged so each rank has the tokens it needs, and the results are reduce-scattered back. The paper says communication is fused with expert computation.

Let me not overclaim details. I'll describe:
- MoE is TP-over-experts: each expert's fc1 column-parallel, fc2 row-parallel.
- Routing (gate) is row-parallel with all-reduce on logits (`dist.all_reduce(logits, group=self.tp_group)` per line 107).
- The `reduce_scatter_sequence` at the end combines partial expert outputs and returns token shards.

Let me check the refiner's remaining code to confirm single-pass upscaler.

Let me read 165-200.

Then I'll write the answer.

The answer should be a tutorial:
1. 整体图景: 从音频/文本/首帧到视频的一整条流水线, backbone 和 refiner 各自干什么, 为什么这么分.
2. 通信原语扫盲: all-reduce / reduce-scatter / all-gather / all-to-all / broadcast, 配一个 2 卡的 token×head 转置例子.
3. 切分方法: 逐层讲五种切法 (replicate, token/sequence parallel, tensor column, tensor row, head parallel), 用矩阵图说明每种切法的输入/权重/输出/通信.
4. 映射回 Vidu: Mini 每层怎么切, Pro 每层怎么切, 一张表.
5. 对比: Ulysses vs Ring vs TP vs EP vs PP, 各自通信量和适用条件.
6. 用一张"两个 chunk 的时间线"解释 Studio 的流水.

Let me make the explanation concrete with numbers from our run: 3096 tokens, 32 heads, 128 dim, 4096 hidden.

Let me read the refiner remainder first.

```run_command
{"description":"Confirm refiner single pass and MoE token exchange","command":"cd /root/paddlejob/workspace/env_run/vidu/Vidu-S3 && sed -n '165,205p' engine/transformer/models/dense_refiner.py; echo \"=== 120-160 moe ===\"; sed -n '120,160p' engine/transformer/modules/moe.py"}
```



Confirmed:
- The refiner is a **single-pass upscaler** with noise injection: `state = self.upscaler(window)`, then per-frame noise mixing `0.5*state + 0.5*noise`, then one network pass `velocity = self.forward_cuda_graph(state, audio, first=first)`, then `new.sub_(0.5*velocity)`. So it's essentially a one-step refinement (a single "velocity" evaluation), not a multi-step diffusion sampler. That's why it's 12.9B but only one pass — it's an upscaler/refiner.
- The refiner also uses a CUDA graph (`forward_cuda_graph`) — matches the paper.
- MoE: full tokens are gathered across TP ranks (`gather_sequence`), the router computes over all tokens, and expert MLPs are column/row parallel, then `reduce_scatter_sequence` returns token shards. So each rank computes all tokens' selected experts but only its 1/4 of each expert's neurons. This is TP-over-experts, and the gather is needed because routing is global.

Now I have everything.

Let me write a tutorial-style answer.

Key sections:

### 0. 先建立整体图景：这一整套东西在干什么
A pipeline diagram:

```
麦克风音频 ──DAC──> audio latent ─┐
            └─wav2vec2─> speech ──┤
文本 ──T5Gemma──> caption ─────────┤
首帧图 ──Wan2.2 VAE──> latent ─────┤
参考图 ──VAE──> ref latent ────────┤
                                   ▼
                    ┌──────────────────────────┐
                    │ Backbone (Mini 19B/Pro 133B) │  每 0.5s 一个 chunk
                    │ 3 步 Euler 去噪，24 层 DiT   │  输出 43×24 的 LR latent
                    └──────────────────────────┘
                                   ▼  [1,48,3,43,24]
                    ┌──────────────────────────┐
                    │ Refiner (12.9B dense)      │  单步 upscaler
                    │ 2× 空间上采样 + 细节        │  输出 86×48 的 HR latent
                    └──────────────────────────┘
                                   ▼
                    ┌──────────────────────────┐
                    │ LightVAE decoder           │
                    └──────────────────────────┘
                                   ▼
                          1376×768 RGB @24fps
```

Why split: backbone does the expensive temporal/semantic work at low res (512 area), refiner does a single-pass 2x upscale with detail. Splitting them lets you run them on separate GPU groups and pipeline chunks.

Explain the numbers: 43×24 latent = 688×384 pixels; 2x = 86×48 = 1376×768.

### 1. 五个通信原语，用 4 个数的例子讲清楚
Use 4 ranks, each with a vector of 4 numbers? Better: a simple table.

Let me use the analogy of 4 people each holding a slice of a spreadsheet.

- **Broadcast**: rank0 的数据发给所有人. 图: A→[A,A,A,A]
- **All-reduce**: 每人有一份同形状的部分和, 最后每人都拿到总和. 图: [a,b,c,d] → a+b+c+d on every rank.
- **Reduce-scatter**: 先求和, 但每人只保留自己那 1/P. 图: 结果同上, 但 rank_i 只拿到第 i 段.
- **All-gather**: 每人有一片, 最后每人都拼出完整.
- **All-to-all**: 每人有一整块, 要发不同的片给不同人; 等价于把 (P × 块) 的矩阵转置. 图: 2 卡时 rank0 的 [A|B] 和 rank1 的 [C|D] → rank0 拿 [A|C], rank1 拿 [B|D].

The all-to-all matrix transpose picture is key:
```
初始（按 token 切）:        all-to-all 后（按 head 切）:
rank0: T0 T1 | H0..H31      rank0: T0 T1 T2 T3 | H0..H15
rank1: T2 T3 | H0..H31      rank1: T0 T1 T2 T3 | H16..H31
```
每一格是一个 [token, head] 的块。all-to-all 就是沿对角线交换块。

Cost: each rank sends its whole tensor (split across peers), so comm volume = tensor size, same as all-gather, but no rank ends with the full tensor.

### 2. 五种切分方法，用矩阵画出来
For a linear Y = XW, X [T, K], W [K, N]:

(a) **Replicate（数据并行）**: X 和 W 都全量, 每个 rank 算不同 batch. 这里不用.

(b) **Sequence parallel（序列并行）**: W 全量, X 按 T 切. 每个 rank 算自己的 token 行, 无通信. 输出也是 token 切的. 省激活和计算, 不省权重.
```
rank0: X[0:T/2] × W → Y[0:T/2]
rank1: X[T/2:T] × W → Y[T/2:T]
```

(c) **Tensor parallel, column**: W 按 N 切, X 全量. 每个 rank 算一半输出列. 无通信, 但输出是 N 切的.
```
rank0: X × W[:, 0:N/2] → Y[:, 0:N/2]
rank1: X × W[:, N/2:N] → Y[:, N/2:N]
```

(d) **Tensor parallel, row**: W 按 K 切, X 也按 K 切. 每个 rank 算部分和, 需要 all-reduce.
```
rank0: X[:, 0:K/2] × W[0:K/2, :] → Y_partial0
rank1: X[:, K/2:K] × W[K/2:K, :] → Y_partial1
Y = Y_partial0 + Y_partial1  (all-reduce)
```

(e) **Head parallel（注意力头切分）**: 只对 attention 的 QKV 有效. 每个 head 独立, 所以可以把 head 分给不同 rank; 但每个 head 需要看到所有 token, 所以 X 必须全量.
```
rank0: 所有 token × head 0..15
rank1: 所有 token × head 16..31
```

Then: **Ulysses = (b) + (e), 用 all-to-all 在两者之间切换**.
Megatron TP = (c) + (d), 用 all-reduce 连接.
SP (Megatron) = 把 (d) 的 all-reduce 换成 reduce-scatter, 让层间激活保持 token 切分.

### 3. 回到 Vidu：每层到底怎么切
Table with layer types and which method.

Mini backbone:
| 算子 | 输入布局 | 权重 | 通信 |
|---|---|---|---|
| x_qkv / FFN | token 切 | 全量 | 无 |
| attention | token 切 → head 切 | - | all-to-all ×2 |
| x_proj | head 切 → token 切 | 全量 | all-to-all |
| KV cache | head 切 | - | 无（不收集） |

Mini refiner:
| qkv | 全 token | 按 head band narrow | all-to-all of quantized rows |
| attention | head 切 | - | - |
| out proj | head → token | 全量 | all-to-all |

Pro(MoE):
| qkv/attention | 同 Mini? | 权重按 head 切（column） | all-reduce/reduce-scatter |
| FFN | token 切 | column + row | gather + reduce-scatter |
| MoE experts | 全 token | 每个 expert 的 fc1 column / fc2 row | gather + reduce-scatter |

Note: Pro's attention also uses head parallel via weight sharding (x_qkv column) + `gather_heads`. Let me check moe.py's attention forward — it uses `gather_heads` and `reduce_scatter_sequence`. I saw `gather_heads` imported. So Pro's attention is TP-style: each rank computes its head subset with local weights, then `gather_heads` to assemble. Yes.

### 4. 为什么 Mini 不切权重，Pro 必须切
- Mini 19.2B INT8 → 15.4 GiB, fits in 24-32GB. No need.
- Pro 133B W4A8 → ~70GB, must split 4 ways → 17.5GB/card.
- So the parallelism choice is driven by whether the weights fit.

### 5. 对比：Ulysses / Ring / TP / EP / PP
Table with comm volume and when to use.

- Ulysses: comm O(N) per layer, all-to-all burst; efficient when N/P large; needs fast interconnect.
- Ring: comm O(N) but P2P streaming, overlapping; good for very long sequences / PCIe.
- TP: comm O(N×hidden) all-reduce per layer; weights sharded; good when weights don't fit.
- EP: all-to-all routing of tokens; good for large MoE with many experts and big batches; bad for small batch.
- PP: stage split by layers; good for throughput, bad for latency (bubbles).

### 6. Studio 的两级流水，用时间线画
```
时间 →
backbone:  [c0][c1][c2][c3]...
refiner:      [c0][c1][c2]...
```
稳态每 chunk 时间 = max(T_bb, T_rf).
Offline CLI: backbone 全做完再 refiner, 时间 = sum.

With our numbers: max(1.0, 1.5) = 1.5s vs sum 2.5s.

### 7. 一张总表：Vidu 的三层并行
| 层 | 范围 | 切法 | 目的 |
|---|---|---|---|
| 层内 attention | 每层 | head 并行 + all-to-all | 降单层延迟 |
| 层内 linear | 每层 | token 切分（Mini）/ column+row（Pro） | 降计算和激活 |
| 模型间 | backbone/refiner | 阶段拆分 + shm 队列 | overlap，提吞吐 |
| 卡组间 | Studio 8 卡 | 4+4 | 两组独立 |

I should also explicitly answer "backbone 和 refiner 的功能" with numbers.

Let me get the exact latent/pixel dims:
- Backbone resolution preset 512 → for 941×1672 input, ~384×688 pixels, latent 24×43.
- Each chunk: 3 latent frames → 0.5s at 24fps? 12 pixel frames per 0.5s. The VAE temporal compression is 4x (causal: 1+4N). 3 latent frames → 12 pixel frames = 0.5s at 24fps. Yes.
- Refiner: 2x spatial → 86×48 latent → 1376×768 pixels, 12 frames per window.

Wait: 43×24 latent × 16 (spatial compression) = 688×384. Yes. Refiner 86×48 ×16 = 1376×768.

Good.

The audio: 48kHz, DAC 960x downsampling → 50 tokens/s. Audio ref 64 channels.

Caption: T5Gemma 9B, ~600 tokens, hidden 3584.

Let me now also explain why the KV cache is 19 frames: `kv_cache_max_frames=19`, sink 4 + window 15, chunk_frames=3. So it keeps the first 4 frames as "sink" plus a 15-frame sliding window. This bounds attention cost and memory. Good detail for "整体感知".

Actually `chunk_frames` for avatar = 3? `BODY_FRAMES = 3`. Yes.

Now, let me write the answer. It should be long but well-structured, with diagrams in text.

I'll avoid excessive jargon without definition. Let me define every term when first used.

Let me produce the final answer.

One more consideration: the user said "缺乏一个整体的感知（比如backbone和refiner的功能）". So I should lead with the pipeline picture, then the primitives, then the sharding methods.

Let me write.

For the all-to-all example, I need to be precise:
With 2 ranks, rank0 has tokens T0,T1 for both head groups A and B; rank1 has T2,T3.
`sequence_to_heads` sends: rank0's block (T0T1, A) stays at rank0; rank0's block (T0T1, B) goes to rank1; rank1's (T2T3, A) goes to rank0; rank1's (T2T3, B) stays.
Result: rank0 has (T0T1T2T3, A), rank1 has (T0T1T2T3, B).
So each rank ends with all tokens but half the heads. Yes.

Communication volume: each rank sends half its tensor to the peer = total tensor/2 each way. Equivalent to a transpose.

For 4 ranks: rank r sends block (its tokens, head group g) to rank g.

Good.

Let me also make an intuitive analogy: 4 people each hold a page of a book split by chapters (tokens); all-to-all rearranges so each person holds all chapters but only their assigned sections. It's a transpose.

Now writing.

I'll keep the code references light but present.

Length: probably ~1500-2000 words in Chinese. That's appropriate for a tutorial request.

Let me make sure to explain "all-reduce" vs "reduce-scatter" vs "all-gather" with a concrete numeric example:
4 ranks each have a vector [1], [2], [3], [4] → all-reduce gives [10] to all; reduce-scatter gives rank0 [1+2]? Hmm, reduce-scatter is over slices: each rank holds a full vector of 4 elements? Let me define properly:

reduce-scatter: input is a list of P chunks per rank (each rank has a full vector of P chunks). Output: rank i has the sum over ranks of chunk i. E.g., 2 ranks, each with vector [a0,a1] and [b0,b1] → rank0 gets [a0+b0], rank1 gets [a1+b1].

all-gather: 2 ranks, rank0 [a0], rank1 [a1] → both get [a0,a1].

all-reduce = reduce-scatter + all-gather.

all-to-all: 2 ranks, rank0 [a0,a1], rank1 [b0,b1] → rank0 [a0,b0], rank1 [a1,b1].

That's clean and consistent.

Let me write the final answer now.

Note: the user's IDE focused file is an unrelated ecflux planning file — ignore it.

Let me write.

理解，这次从"这套系统整体在干什么"讲起，再把通信原语和切分方式逐个拆开。所有数字都来自我们实际跑的那次（3096 token/chunk、32 heads、head_dim 128、hidden 4096）。

## 一、先建立整体图景：backbone 和 refiner 各干什么

Vidu 是个"两段式"生成器，不是一个模型从头跑到尾：

```
48kHz 音频 ──DAC(音频VAE)──> audio latent [64ch, 50/s] ─┐
           └─wav2vec2──────> speech feature [768]        │
文本 prompt ──T5Gemma-9B───> caption embedding [~600,3584]┤
首帧图 ──Wan2.2 VAE encode──> latent [1,48,1,43,24] ──────┤
参考图 ──Wan2.2 VAE encode──> ref latent ─────────────────┤
                                                          ▼
                              ┌───────────────────────────────────┐
                              │ Backbone（Mini 19B / Pro 133B MoE）│
                              │ 24 层 DiT，每 chunk 跑 3 步 Euler   │
                              │ 输入 3096 token（3 帧 ×43×24）      │
                              └───────────────────────────────────┘
                                                          ▼  LR latent [1,48,3,43,24]
                              ┌───────────────────────────────────┐
                              │ Refiner（12.9B dense，单步）        │
                              │ 2× 空间上采样 + 细节 + 加噪去噪一步   │
                              └───────────────────────────────────┘
                                                          ▼  HR latent [1,48,3,86,48]
                              ┌───────────────────────────────────┐
                              │ LightVAE decoder（流式因果解码）     │
                              └───────────────────────────────────┘
                                                          ▼
                                              1376×768 RGB @ 24fps
```

几个关键数字：

- **分辨率**：latent 43×24，VAE 空间压缩 16 倍 → 688×384 像素；refiner 再 2× → 86×48 latent → 1376×768。
- **时间**：latent 时间压缩 4 倍（因果 VAE，1+4N 帧）。一个 chunk 3 个 latent frame → 12 个像素帧 → 0.5 秒。
- **backbone 每 chunk 跑 3 步 Euler**（`timesteps=(0.0, 0.75, 0.953125, 1.0)`），所以 24 层 × 3 次前向。
- **refiner 只跑 1 次**：`dense_refiner.py:166-178` 先 `upscaler(window)` 做 2× 上采样，然后给每帧混 50% 噪声，再跑一次网络得到 velocity，最后 `new.sub_(0.5*velocity)`。它不是多步扩散采样器，而是"一次到位的细节修复器"，所以 12.9B 但只算一遍。
- **KV cache 上限 19 帧**：`kv_cache_max_frames=19`，其中前 4 帧作为 sink 永久保留，后面 15 帧滑动窗口。这决定了 attention 的 kv 长度上限约 2 万 token，也决定了显存不随会话变长而涨。

**为什么要拆成两个模型**：backbone 在低分辨率上做最贵的时空建模（语义、口型、动作），refiner 只做一次 2× 的空间细节修复。拆开之后两者可以放到不同的 GPU 组上，用流水线重叠（第五节）。

## 二、通信原语扫盲（这部分是看懂后面所有切分的基础）

假设有 2 张卡，每张卡手里有一个由 2 个小块组成的向量。

| 原语 | 输入 | 输出 | 直觉 |
|---|---|---|---|
| **Broadcast** | rank0: `[a0,a1]`，rank1: 空 | 两张卡都是 `[a0,a1]` | 一对多复制 |
| **All-reduce** | rank0: `[a0,a1]`，rank1: `[b0,b1]` | 两张卡都是 `[a0+b0, a1+b1]` | 各自的部分和加总，人人有份 |
| **Reduce-scatter** | 同上 | rank0: `[a0+b0]`，rank1: `[a1+b1]` | 先加总，再按块分给各人 |
| **All-gather** | rank0: `[a0]`，rank1: `[b0]` | 两张卡都是 `[a0,b0]` | 各人的碎片拼成完整 |
| **All-to-all** | rank0: `[a0,a1]`，rank1: `[b0,b1]` | rank0: `[a0,b0]`，rank1: `[a1,b1]` | **每个 rank 给每个 rank 发不同的块，本质是矩阵转置** |

两个要点：

1. **all-reduce = reduce-scatter + all-gather**。所以能只用 reduce-scatter 的时候（下一层本来就需要 token 切片），就省掉一次 all-gather。Megatron 的序列并行就是干这个的。
2. **all-to-all 是唯一一个"换布局"的原语**。它不是把数据汇总，而是把"按 A 维切"变成"按 B 维切"。

用 2 卡、4 个 token、2 组 head 画出来：

```
切分前（按 token 切）               all-to-all 后（按 head 切）
rank0: [T0 T1] × [H0 H1]           rank0: [T0 T1 T2 T3] × [H0]
rank1: [T2 T3] × [H0 H1]           rank1: [T0 T1 T2 T3] × [H1]
```

rank0 把自己手里的 `(T0T1, H1)` 块发给 rank1，rank1 把 `(T2T3, H0)` 发给 rank0。每张卡发出去一半、收进来一半，最后每人都是"全 token、半 head"。这就是 `parallel.py:56` 的 `sequence_to_heads`；反向的 `heads_to_sequence`（`:74`）再做一次转置变回去。

## 三、五种切分方法，用矩阵画清楚

对一个线性层 $Y = XW$，$X$ 是 $[T, K]$（T 个 token，每个 K 维），$W$ 是 $[K, N]$。

**(a) 复制（数据并行）**：X、W 都全量，每张卡算不同 batch。这里不用，因为流式只有一路视频。

**(b) 序列并行（Sequence Parallel）**：W 全量，X 按 T 切。

```
rank0: X[0:T/2] × W  →  Y[0:T/2]
rank1: X[T/2:T] × W  →  Y[T/2:T]
```

- 计算量减半，激活减半，**权重一点没省**，线性层本身零通信。
- 问题：输出也是按 token 切的，而 attention 需要每个 query 看到所有 key。

**(c) 张量并行-列切（Column Parallel）**：X 全量，W 按输出维 N 切。

```
rank0: X × W[:, 0:N/2]  →  Y[:, 0:N/2]
rank1: X × W[:, N/2:N]  →  Y[:, N/2:N]
```

- 权重省一半，计算省一半，无通信。输出按 N 切。
- 对 attention 来说，按输出维切 QKV 就等于**按 head 切**。

**(d) 张量并行-行切（Row Parallel）**：X 按 K 切，W 按输入维 K 切。

```
rank0: X[:, 0:K/2] × W[0:K/2, :]  →  Y_partial0
rank1: X[:, K/2:K] × W[K/2:K, :]  →  Y_partial1
Y = Y_partial0 + Y_partial1        ← 需要 all-reduce
```

- 权重省一半，但输出是部分和，必须通信。

**(e) Head 并行**：只对 attention 有意义。每个 head 是独立的 $Q_h K_h^T V_h$，所以可以把 head 分给不同卡；代价是每张卡都要有**全部 token**。这正是 (c) 在 attention 上的表现形式。

现在把三个方案对上号：

| 方案 | 组合 | 通信 | 省什么 |
|---|---|---|---|
| **Megatron TP** | (c) 列切 → (d) 行切 | 每层 1 次 all-reduce | 权重 + 计算 |
| **Megatron TP + SP** | (d) 后接 reduce-scatter，下一层前接 all-gather | 每层 reduce-scatter + all-gather | 权重 + 计算 + 激活 |
| **Ulysses（Vidu Mini 用的）** | (b) 序列切 → all-to-all → (e) head 切 → all-to-all | 每层 2 次 all-to-all | 计算 + 激活，**不省权重** |

所以你的直觉"它更像 TP"是对的：attention 那一段确实是 (e) head 切。但它和 Megatron TP 的区别是——**Mini 的权重根本没切，通信也不是 all-reduce 而是 all-to-all**。它更准确的名字是 Ulysses 式序列并行。

## 四、回到 Vidu：Mini 的一层到底怎么走

用 2 卡、3096 token、32 head 举例：

```
① 输入：rank0 有 token 0..1547，rank1 有 1548..3095   （布局 b：按 token 切）

② x_qkv：本 rank 的 1548 个 token × 全量权重 [4096, 12288]
   → 无通信，输出仍是 token 切

③ sequence_to_heads：all-to-all
   → rank0 变成「全部 3096 token × head 0..15」
   → rank1 变成「全部 3096 token × head 16..31」      （布局 e：按 head 切）

④ attention：每个 rank 在自己 16 个 head 上，对全部 3096 个 query
   和最多 2 万个 KV 做注意力。KV cache 也是按 head 存的，
   所以下一 chunk 直接用，不需要收集历史。

⑤ heads_to_sequence：all-to-all 转回去
   → 恢复「本地 1548 token × 全部 32 head」

⑥ x_proj / FFN：本 rank token × 全量权重，无通信
```

每层只有 ③ 和 ⑤ 两次通信，其余都是本地 GEMM。

**为什么 KV cache 可以按 head 存**：因为 attention 里 head 之间完全独立。rank0 只需要自己 16 个 head 的历史 K/V，永远不需要 rank1 的。这是这套设计能用在流式 AR 上的核心——如果按 token 切 KV，每步都得 all-gather 历史，那就不可能实时。

**refiner 多切了一刀**：`refiner.py:56-63` 里 qkv 投影直接只算自己的 head band：

```python
heads = self.heads // len(counts)     # 32/2 = 16
width = heads * 3 * self.head_dim     # 16*3*128 = 6144
projected = int8_linear_prequantized(..., projection.weight.narrow(0, rank*width, width), ...)
```

等于把 (c) 列切也用上了。所以 refiner 的并行度比 backbone 高，这也是它 2 卡能拿到 1.77x、backbone 只有 1.44x 的原因之一。

## 五、Pro(MoE) 是另一套：真正的权重切分

Pro 133B W4A8 约 70GB，单卡放不下，必须切权重。`moe_backbone.py:113-114` 硬性要求 `tp_size in (1, 4)`，加载时 `weights.py:80` 用 `view[tp_rank]` 只取 1/4。每层的切法：

| 算子 | 切法 | 通信 |
|---|---|---|
| QKV 投影 | 列切（= 按 head 切） | 每层 all-reduce |
| Attention | head 切，`gather_heads` 汇总 | all-gather |
| FFN fc1 | 列切 | 无 |
| FFN fc2 | 行切 | reduce-scatter |
| MoE expert fc1 | 列切（每个 expert 都切 1/4） | 无 |
| MoE expert fc2 | 行切 | reduce-scatter |

注意 `moe.py:133-144` 的写法：

```python
if counts is not None:
    x = gather_sequence(x, counts, self.tp_group)   # 先把 token 拼全
...
partial = combine(self.experts(x, routing), weights, routing)
if counts is not None:
    return reduce_scatter_sequence(partial, counts, self.tp_group)  # 加总 + 切回 token
```

先 all-gather 再 reduce-scatter，就是 Megatron SP 的标准形态：层与层之间的激活始终保持"按 token 切"，通信只在需要的时候发生。

**MoE 用的是 TP-over-experts，不是 EP**：每张卡都持有**每一个** expert 的 1/4 权重，所有卡一起算同一批 token 的不同神经元切片。而 EP（专家并行）是把不同 expert 放到不同卡上，token 要按路由 all-to-all 发过去。论文原话 "Each GPU also holds a shard of every MoE expert's weights" 说的就是前者。流式小 batch 下，EP 的路由 all-to-all 摊不薄，而且容易专家负载不均；TP 每卡负载天然均衡，代价是单卡显存高一些（133B 的 1/4 ≈ 17GB，32GB 消费卡刚好够）。

## 六、Studio 的"流水线"：两级，不是层间 PP

这是最容易被"流水线并行"这个词误导的地方。Vidu 内部**没有**把 24 层切成 stage 分到不同卡（那是 GPipe/PP）。它做的是**模型级拆分**：

```
GPU 0-3:  backbone 服务（4 卡，内部 CP=4）
              │
              │  SharedChunkQueue，2 个 slot，每个 16MB
              ▼
GPU 4-7:  front 服务 = refiner + streaming VAE + H.264 编码（4 卡，内部 CP=4）
```

时间线（每个格子 0.5 秒的 chunk）：

```
        chunk0   chunk1   chunk2   chunk3
backbone  ███      ███      ███      ███
refiner            ███      ███      ███
```

稳态下每 0.5 秒视频的耗时 = **max(backbone, refiner)**，而不是两者相加。用我们实测的数：backbone 1.0s/chunk、refiner 1.5s/window，流水后是 1.5s，而不是 2.5s。

离线 CLI（[`validate_transformers.py`](/root/paddlejob/workspace/env_run/vidu/Vidu-S3/engine/apps/validate_transformers.py)）没有这个队列，是先把 61 个 chunk 全部生成，再逐个 refine，所以是相加关系：61.4 + 99.9 + 固定开销 = 216s。如果按 Studio 的方式，大约是 `max(61,100) + 启动 ≈ 110-120s`，比把 CP 从 2 开到 4（外推 ~150s）还划算。

这也解释了为什么 Studio 要 8 卡而 CLI 只要 4 卡：多出来的 4 卡买的不是更多并行度，是**重叠**。

## 七、一张总表

| 层级 | 范围 | 切法 | 通信 | 目的 |
|---|---|---|---|---|
| 层内 linear（Mini） | 每层 | X 按 token 切，W 全量 | 无 | 降计算和激活 |
| 层内 attention（Mini） | 每层 | X 按 head 切，KV 按 head 存 | 每层 2 次 all-to-all | 降单层延迟 |
| 层内 linear（Pro） | 每层 | W 列切 + 行切 | reduce-scatter / all-reduce | 降权重显存 |
| 层内 MoE（Pro） | 每层 | 每个 expert 切 1/4 | gather + reduce-scatter | 降权重显存 |
| 模型间 | backbone → refiner | 阶段拆分 | 共享内存队列（2 slot） | overlap，提吞吐 |
| 卡组间 | Studio 8 卡 | 4 + 4 | 无（异步队列） | 两组独立 |

## 八、和其他方案比，各自赢在哪

| 方案 | 通信模式 | 通信量/层 | 什么时候赢 | 什么时候输 |
|---|---|---|---|---|
| **Ulysses**（Vidu Mini） | all-to-all | 约 1× 激活大小 | 单卡放得下权重、序列/卡足够长、有 NVLink | 权重放不下；PCIe；序列太短 |
| **Ring Attention** | 环形 P2P | 约 1× 激活，但可重叠 | 超长序列、跨节点、PCIe | 短序列（环转不满一圈） |
| **Megatron TP**（Vidu Pro） | all-reduce | 1× 激活 | 单卡放不下权重 | 小 batch / 小 token，all-reduce 延迟摊不薄 |
| **Megatron TP + SP** | reduce-scatter + all-gather | 约 1× 激活（省一半） | 同上，且想要更小激活 | 同上 |
| **EP（专家并行）** | all-to-all 路由 | 与 token 数 × top-k 成正比 | expert 极多、batch 大 | 流式小 batch（Vidu 因此不用） |
| **PP（层间流水）** | 点对点 | 1× 激活/边界 | 吞吐优先、层数多 | 延迟敏感，有 bubble |

一句话总结这套系统的取舍：

> 单卡放得下的 Mini → 用 Ulysses（不切权重，只切 token 和 head，避免 all-reduce）；单卡放不下的 Pro → 用 Megatron TP+SP（切权重，用 reduce-scatter 省激活）；两个模型 → 拆成两个 4 卡服务，用共享内存队列做 chunk 级流水。

小 chunk 确实让层内并行的效率打折（2 卡只有 1.44x），所以官方的实时性主要不是靠"把 CP 开到 8"，而是靠这套**三层叠加**：层内切 token/head 降延迟，层间用 TP 降显存，模型间用流水提吞吐。

ReportID: d913e844-d5ae-47e6-ac2d-9775017448f5
ConversationID: 3e49418f-da28-4148-97d1-1d0e495b6593