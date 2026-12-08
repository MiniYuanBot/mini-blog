---
title: "Inference Systems Optimization Technique Landscape"
description: "A cheatsheet of optimization techniques for Inference Systems."
published: 2026-11-22
# draft: true
tags: ["llm", "inference-system"]
lang: zh-CN
---

本文是 [Optimizing LLM Inference Systems](/explorations/optimizing-llm-inference-systems)（下称主文）的配套 cheatsheet。主文 Level 1 把指标拆成了六个关系，这里按技术**主要改善的是哪一个关系中的哪一项**来组织：诊断出瓶颈之后，可以直接翻到对应的小节。

## 阅读说明

查表时先选观测尺度。一个副本的一步里，$b$ 数参加 decode 的请求，$n_p$ 数同批处理的 prefill token。每条 decode 请求每步平均确认 $\tau$ 个输出 token，因此整批平均产出 $b\tau$ 个。各符号的单位和计数范围见[主文 Level 1 的符号约定](/explorations/optimizing-llm-inference-systems/#符号约定)。

| 章节 | 关系（简写） | 怎么读 |
| --- | --- | --- |
| 1. Step Time | $T_{step}\approx\max(T_{compute},T_{mem})+T_{comm}+T_{ovh}$ | 计算和显存读写哪项更慢，通信和调度还额外占用多久？ |
| 2. Memory Capacity | $b\le b_{max}$ | 给权重和运行时留出显存后，剩余空间能装下多少条请求的 KV？ |
| 3. Request Latency | $L_{in}-L_{hit}$，$\mathrm{TPOT}\approx\bar T_{step}/\tau$ | 首 token 前还要处理多少输入？之后这条请求平均多久拿到一个 token？ |
| 4. Queueing | $\rho=\lambda/\mu_{eff}$ | 到达率占集群服务能力的多少？流量是否集中在高利用率的副本上？ |
| 5. Throughput & Cost | $b_j\tau_j/T_{step,j}$ | 副本 $j$ 每秒交付多少输出 token？所有计费副本的费用平摊到每个输出 token 是多少？ |
| 6. Supply | $\mu_{eff}(t)\approx N_{ready}(t)\,\mu_{replica}$ | 此刻有多少副本就绪，合计每秒能完成多少条请求？ |

每项技术都标注为：

```txt
算子 · 作用的项 · 主要缓解的瓶颈 · 主要涉及的 components
```

然后从四个方面剖析：

- **机制**：它是怎么工作的；
- **收益**：它改善了哪个关系中的哪一项，从而改善哪些指标；
- **代价**：它消耗了什么资源，副作用落在哪些项上（对照 T1–T10）；
- **适用**：在怎样的 workload 下真正有效，什么时候无效甚至有害。

算子、瓶颈与矛盾的名称沿用主文：

- **算子**（主文 1.4 节）：Eliminate、Approximate、Amortize、Overlap、Partition、Specialize、Reorder、Relocate、Tier、Speculate、Provision、Recover、Shape。
- **瓶颈**（主文 1.3 节）：B1 排队、B2 算力、B3 访存、B4 容量、B5 通信、B6 开销、B7 干扰、B8 串行依赖、B9 冗余、B10 失衡、B11 供给缺口。
- **矛盾**（主文 1.5 节）：T1 Batch、T2 TTFT vs TPOT、T3 Store vs Recompute、T4 Locality vs Balance、T5 Exactness vs Efficiency、T6 Utilization vs Headroom、T7 Specialization vs Flexibility、T8 Speculation、T9 Sharing vs Isolation、T10 Granularity。

一项技术往往不止作用在一项上，这里按"主要作用的项"归类，次要影响在正文中说明。

## 1. Step Time：让每一步更快

先按单卡、稠密权重、普通自回归解码估算。一步有 $b+n_p$ 个位置经过线性层，每个位置用到 $P_{act}$ 个参数，一次乘加计两次浮点运算。attention 的额外运算量是 $F_{attn}$。显存流量中，整批共读一份权重 $W$，还要为每条 decode 请求读回 $c_i$ 个历史 token 的 KV，每个 token 占 $s_{kv}$ 字节。

$$
\begin{aligned}
T_{compute} &\approx \frac{2P_{act}(b+n_p)+F_{attn}}{\eta_c C},\\
T_{mem} &\approx \frac{W+s_{kv}\sum_{i=1}^{b}c_i}{\eta_m B_{mem}},\\
T_{step} &\approx \max(T_{compute}, T_{mem}) + T_{comm} + T_{ovh}.
\end{aligned}
$$

$\eta_c C$ 是实际算力（FLOP/s），$\eta_m B_{mem}$ 是实际显存带宽（B/s），所以前两行都算出秒数。decode 常受访存限制，长 prefill 常受计算限制。多卡时按各卡实际工作量估算，再计入关键路径上的通信 $T_{comm}$。当 GPU 步时很短时，调度与 kernel 启动的开销 $T_{ovh}$ 也可能占去相当一部分时间。

### 1.1 计算与访存项：每步少算、少读

这一组技术要么减少 compute / memory 项的分子（更少的 FLOPs、更少的字节），要么提高分母中的利用率 $\eta_c$、$\eta_m$。其中量化与模型原生的设计改变的是工作量本身，其余几项只消除实现中的浪费。

#### Weight / Activation Quantization

Approximate · $W$、compute 项 · B3、B4、B2 · Weight Manager、GPU Workers

- **机制**：用更低的精度表示权重（和激活）。常见组合：
  - **Weight-only**（如 W4A16，[AWQ][awq]、[GPTQ][gptq]）：权重以 INT4 存储，计算前反量化为 FP16 / BF16。只减少 $W$，不加速计算。
  - **W8A8**（FP8 或 INT8，[SmoothQuant][smoothquant]）：权重与激活都低精度，可以使用低精度 Tensor Core。Hopper 上 FP8 的峰值算力约为 BF16 的 2 倍。
  - **更低精度**：如 W4A8（[QServe][qserve]），以及 Blackwell 上原生支持的 FP4。
- **收益**：decode 的 $T_{step}$ 约与 $W$ 成正比，权重字节减半，memory-bound decode 的 TPOT 近似减半（B3）；省下的显存转化为更大的 $b_{max}$（B4）；W8A8 还能加速 compute-bound 的 prefill（B2）；对放不下的模型，量化可能是唯一可行方案。
- **代价**：Quality 损失，需要处理激活与权重中的离群值，需要校准；weight-only 量化在大 batch 时变成 compute-bound，反量化开销反而可能让它比 FP16 更慢；kernel 支持与硬件强相关。
- **适用**：decode 主导、batch 不大时选 weight-only；prefill 主导或 batch 很大时选 W8A8。上线前必须在目标任务上评估 Quality。

#### Model-native Efficiency: GQA / MLA / MoE / Sliding Window

模型设计 · $s_{kv}$、$P_{act}$ · B3、B4 · 全部

这些不是系统能"施加"的优化，而是模型在设计时就决定的工作量，但系统必须知道如何利用它们：

- **GQA / MQA**：多个 query head 共享 KV head，$s_{kv}$ 按 group size 缩小。
- **MLA**：把 KV 压缩为低秩 latent，DeepSeek-V3 中每层每 token 只存 576 维，$s_{kv}$ 约 70 KB，远小于同规模的 GQA 模型；代价是 attention kernel 需要重新设计（[FlashMLA][flashmla]），TP 切分 KV 也不再自然。[DeepSeek-V2][deepseek-v2]
- **MoE**：$P_{act} \ll P$，计算量按激活参数算，但显存仍按总参数算，带来 EP 与负载均衡问题（见 1.2 的 EP 与 EPLB）。
- **Sliding Window / 混合 local-global attention**：部分层只保留最近 $w$ 个 token 的 KV，容量有界。系统需要支持不同层使用不同的 KV 布局与回收规则。
- **Linear attention / SSM 混合模型**：部分层的状态大小与上下文长度无关，Prefix Caching 需要缓存"某个位置的状态快照"而不是逐 token 的 KV。

#### Attention Kernel Optimization

Eliminate · attention 的 $\eta_c$、$\eta_m$ · B2、B3 · GPU Workers

- **机制**：attention 的优化针对不同的形状与瓶颈：
  - **IO-aware Attention**（[FlashAttention][flashattention] 系列）：分块计算 + online softmax，不在 HBM 中物化 $L\times L$ 的 score 矩阵。FlashAttention-3 进一步利用 Hopper 的异步特性与 FP8。[FlashAttention-3][flashattention3]
  - **Paged Attention Kernel**：通过块表读取不连续的 KV，配合 PagedAttention 的存储管理。
  - **Split-KV / Flash-Decoding**：decode 时，如果 batch 小但上下文长，并行度只有 $\text{batch} \times \text{heads}$，填不满 GPU。Flash-Decoding 沿 KV 长度方向再切分，最后做一次归约。[Flash-Decoding][flash-decoding]
  - **Cascade Attention**：多个请求共享一个长前缀时，先让所有 query 一起对共享前缀的 KV 做一次 attention（共享 KV 只读一次，算术强度高），再各自对私有后缀做 attention，最后用 log-sum-exp 合并。[Cascade Attention][cascade-attention]
  - **Kernel 库与 JIT**：[FlashInfer][flashinfer] 等库为不同的 KV layout、mask、head 配置生成定制 kernel；MLA 需要 [FlashMLA][flashmla] 等专门实现。
- **收益**：prefill 的 $\eta_c$ 提高；decode 的 $\eta_m$ 提高；长上下文小 batch 的并行度问题得到解决。
- **代价**：kernel 与硬件、模型结构、KV layout 强耦合，维护成本高。
- **适用**：普遍适用。Cascade Attention 需要并发请求共享前缀；Split-KV 针对长上下文小 batch。注意 Prefix Caching 与 Cascade Attention 的区别：前者避免**重复生成**前缀 KV，后者避免**重复读取**前缀 KV。

#### Kernel Fusion

Eliminate · memory 项、$T_{ovh}$ · B3、B6 · GPU Workers

- **机制**：把多个相邻的算子合成一个 kernel，中间结果留在寄存器或 shared memory，不写回 HBM。常见的融合：residual add + RMSNorm、SiLU × gate、RoPE + KV 写入、量化 + GEMM epilogue、all-reduce + RMSNorm、MoE 的 gating + grouped GEMM。
- **收益**：减少额外的 HBM 读写（$\eta_m$ 提高）与 launch 次数（$T_{ovh}$ 降低）。memory-bound 的 elementwise 算子收益最大。
- **代价**：每一种组合都要专门实现；融合后的 kernel 更难复用与调试。
- **适用**：普遍适用，尤其是 decode 中大量小的 elementwise 算子。

#### Sequence Packing

Eliminate · compute 项 · B2 · Executor、GPU Workers

- **机制**：不把变长序列 pad 到同一长度组成 `[B, L]` 张量，而是把所有 token 拼成一维，用 `cu_seqlens` 之类的元数据标记边界，由支持变长输入的 attention kernel 处理。
- **收益**：消除 padding 上的无效计算。长度差异越大收益越大，例如一条 100 token 和一条 4000 token 的请求 pad 在一起，近一半计算是无效的。它也是 continuous batching 与 mixed batching 的前提。
- **代价**：kernel 必须支持不规则输入；CUDA Graph 的 batch 维度仍然需要 padding。
- **适用**：几乎所有现代推理系统的默认做法。

### 1.2 并行：把模型与请求分到多张 GPU 上

原文表中的 Model Parallelism (TP, PP, EP)、Sequence / Context Parallelism、Data Parallelism 都是 Partition 算子在不同维度上的应用。一个直观的比较：

| 并行方式 | 切分维度 | 每 GPU 的权重       | 通信                       | 对单 token 时延         | 主要用途                 |
| -------- | -------- | ------------------- | -------------------------- | ----------------------- | ------------------------ |
| TP       | 层内张量 | $W/d_{TP}$          | 每层 2 次 all-reduce       | 降低（memory-bound 时） | 降低 TPOT、放下大模型    |
| PP       | 层间     | $W/p$               | stage 间点对点传激活       | 不降低，甚至增加        | 跨节点放下大模型、吞吐   |
| EP       | MoE 专家 | 专家 / $e$          | 每层 2 次 all-to-all       | 取决于通信              | 大 MoE、提高每专家 batch |
| CP / SP  | 序列     | 不变（与其他组合）  | KV 环形传递 / all-gather   | 降低长 prefill 的 TTFT  | 超长上下文               |
| DP       | 请求     | $W$（完整 replica） | 无（MoE 中与 EP 组合时有） | 不变                    | 扩展吞吐                 |

TP、EP、CP 直接改变 Step Time；PP 主要用来放下更大的模型（Memory Capacity）；DP 不改变 Step Time，扩展的是 service rate $\mu_{eff}$（Queueing、Throughput & Cost）。它们放在一起，是因为实际部署中总是组合使用。EPLB 与 Attention–FFN Disaggregation 也放在这里：前者让一步不再被最慢的 rank 拖住，后者把 attention 与 FFN 拆到不同的 GPU 上。

#### Tensor Parallelism (TP)

Partition · $W/d_{TP}$ · B3、B4 · Cluster Manager、Weight Manager、Executor、GPU Workers

- **机制**：把每一层的权重矩阵按行或列切到 $d_{TP}$ 张卡上，每层需要两次 all-reduce 合并结果。
- **收益**：每张卡只读 $W/d_{TP}$ 的权重，memory-bound decode 的步时近似降为原来的 $1/d_{TP}$（TPOT 降低）；每张卡也有更多空间存放 KV。
- **代价**：每层的 all-reduce（B5），decode 时受延迟主导，需要 NVLink 级别的互联；$d_{TP}$ 越大，每张卡的 GEMM 越小，效率越低（T10）；$d_{TP}$ 超过 KV head 数后，KV 需要复制。
- **适用**：单节点 NVLink 域内，追求低 TPOT 时。

#### Pipeline Parallelism (PP)

Partition · $W/p$（容量） · B4 · Cluster Manager、Weight Manager、Scheduler、Executor、GPU Workers

- **机制**：把模型的层按顺序切成若干个 stage，每个 stage 放在一组 GPU 上，stage 之间只传递激活。
- **收益**：通信量小、只需要点对点传输，适合跨节点；可以放下单节点放不下的模型。
- **代价**：单个 token 仍然要依次经过所有 stage，单 token 时延不会降低；需要足够多的 micro-batch 同时在流水线中才能填满各 stage，否则出现 bubble；各 stage 负载不均会拖慢整条流水线。
- **适用**：跨节点部署大模型、追求吞吐而非最低时延时。

#### Expert Parallelism (EP)

Partition · 每专家 batch、$W/e$ · B4、B3 · Cluster Manager、Weight Manager、Executor、GPU Workers

- **机制**：把 MoE 的专家分布到 $e$ 张卡上。每层先用 all-to-all 把 token 发送（dispatch）到它选中的专家所在的卡，计算后再用 all-to-all 收回（combine）。attention 部分通常采用 DP（每个 rank 处理不同的请求），避免 MLA 等结构在 TP 下的 KV 复制问题。
- **收益**：每张卡存放的专家更少；更重要的是，在大规模 EP（wide EP）中，来自所有 DP rank 的 token 汇集到每个专家上，单个专家的有效 batch 变大，decode 中的专家 GEMM 从 memory-bound 向 compute-bound 移动，效率提高。
- **代价**：all-to-all 通信（B5）；专家负载不均（B10），最慢的那张卡决定整层的时间；参与的 GPU 越多，一张卡故障影响的范围越大（Supply）。
- **适用**：大规模 MoE 模型，需要高带宽互联（大 NVLink 域或高速 RDMA）。

#### Sequence / Context Parallelism (SP, CP)

Partition · 长 prefill 的 compute 项 · B2、B4 · Executor、GPU Workers、KV Manager

- **机制**：沿序列维度切分。CP 把超长输入切到多张卡上，各卡计算自己那段的 attention，并通过 ring 方式交换 KV（或者 all-gather KV）；causal mask 会导致负载不均，通常用 zigzag 切分来平衡。在 Megatron 的语境下，SP 指在 TP 区域外把 LayerNorm 等算子的激活沿序列维度切分。[Megatron Context Parallelism][megatron-cp]
- **收益**：超长 prompt（数十万到百万 token）的 prefill 被并行化，TTFT 降低；每张卡的 KV 与激活变少。
- **代价**：KV 的交换通信；decode 阶段 KV 分布在多张卡上，每步都要跨卡计算 attention；实现复杂。[LoongServe][loongserve] 提出根据请求长度弹性地调整序列并行度。
- **适用**：超长上下文。普通长度下不值得。

#### Data Parallelism (DP)

Partition · $\mu_{eff}$（service rate） · B1 · Router、Cluster Manager、Scheduler

- **机制**：部署多个完整 replica，把请求分给不同的 replica。每个 replica 内部还可以组合 TP / PP；MoE 中 attention 的 DP 与专家的 EP 组合。
- **收益**：吞吐近似线性扩展；replica 之间没有通信。
- **代价**：权重被复制，同样的显存中，权重占比更高、KV 占比更低；需要 Router 做负载均衡（B10）。
- **适用**：单个 replica 已经满足时延要求，需要扩展吞吐时。

#### Expert Load Balancing (EPLB)

Relocate · 各 rank 的负载 · B10 · Weight Manager、Executor、GPU Workers

- **机制**：统计一段时间内每个专家处理的 token 数，为热门专家增加冗余 replica，并重新安排专家到 GPU 的映射，使每张卡的负载接近。DeepSeek 的 [EPLB][eplb] 采用分层策略：先在节点之间平衡专家组，再在节点内平衡。[vLLM EPLB][vllm-ep]
- **收益**：消除专家热点，降低整层的完成时间。注意它处理的是**模型内部**的负载，与 Router 的请求级负载均衡不同。
- **代价**：冗余专家占用显存；重新放置需要移动权重，可能造成短暂停顿；统计信息存在滞后，负载分布变化快时效果下降。
- **适用**：大规模 EP 部署，专家负载分布明显不均时。

#### Attention–FFN Disaggregation

Specialize · compute / memory 项 · B3、B5 · Cluster Manager、GPU Workers

- **机制**：把 P/D 分离的思想推进到层内：attention（memory-bound，持有 KV）与 FFN / 专家（compute-heavy，持有权重）放在不同的 GPU 上，用 ping-pong 流水的 micro-batch 在两者之间来回传递激活。[MegaScale-Infer][megascale-infer]
- **收益**：两类计算可以分别扩缩容、选择硬件；专家端汇集了更多 token，batch 更大。
- **代价**：每层两次跨设备通信，对互联要求极高；需要足够多的 micro-batch 隐藏通信。
- **适用**：大规模 MoE。

### 1.3 Communication 项

切分带来了通信。这一组技术降低通信本身的耗时，或者把它藏到计算后面，或者让需要通信的分片离得更近。

#### Collective Communication Optimization

Specialize · $T_{comm}$ · B5 · GPU Workers

- **机制**：decode 时 TP 的 all-reduce 消息很小（$b \times d_{model}$），主要受**延迟**而非带宽限制，通用的 NCCL ring 算法并不合适。常见优化包括：节点内基于 NVLink P2P 的 custom all-reduce（one-shot / two-shot）；与 RMSNorm 等算子融合；MoE 的 all-to-all 使用专门的通信库，例如 [DeepEP][deepep] 为 prefill 提供高吞吐 kernel、为 decode 提供低延迟 kernel。
- **收益**：$T_{comm}$ 降低。
- **代价**：与硬件拓扑强相关；需要额外的通信缓冲区。
- **适用**：TP、EP 部署，尤其是 decode。

#### Compute–Communication Overlap

Overlap · $T_{comm}$ · B5 · Executor、GPU Workers、Scheduler

- **机制**：把一个 batch 拆成两个 micro-batch，一个在通信（TP all-reduce、MoE all-to-all）时，另一个在计算，交替进行。vLLM 称为 Dual Batch Overlap，SGLang 称为 Two-Batch Overlap。[vLLM DBO][vllm-dbo] 更细粒度的做法是把 GEMM 与通信融合在同一个 kernel 中，或像 [NanoFlow][nanoflow] 那样把 batch 拆成更多 nano-batch，让计算、访存、网络三类操作在同一张卡上重叠。
- **收益**：$T_{comm}$ 被隐藏在计算之后。
- **代价**：micro-batch 变小，GEMM 效率下降（T10）；更多的显存；两个 micro-batch 需要切得均匀，否则重叠不充分。
- **适用**：通信与计算耗时相当时收益最大，典型是大规模 EP 的 MoE。通信很少或远大于计算时收益有限。

#### Topology-aware / Heterogeneity-aware Placement

Relocate · $T_{comm}$、$T_{xfer}$ · B5、B10 · Cluster Manager

- **机制**：在集群层面决定 replica 与分片放在哪里。TP 组放在同一个 NVLink 域内；PP 的 stage 可以跨节点；EP 尽量放在高带宽域（如机柜级的 NVLink 域）内；P/D 的配对放在网络距离近的位置。异构集群中，还可以按阶段选择硬件，例如 prefill 用算力强的卡，decode 用带宽与显存大的卡（[Splitwise][splitwise]）。
- **收益**：$T_{comm}$ 与 $T_{xfer}$ 降低；每类工作跑在合适的硬件上。
- **代价**：约束越多，集群的装箱问题越难，可能产生资源碎片；放置变化需要重启或迁移 replica。
- **适用**：多节点、异构集群。

### 1.4 Overhead 项：CPU 与运行时

Overhead 项与 batch 大小、模型大小基本无关，所以**模型越小、GPU 越快，它的占比越高**。其中 Frontend 的几项（tokenize、detokenize、结构化输出）落在 Request Latency 的 $T_{fe}$ 上，但本质相同：都是 CPU 侧的开销，并且会与调度循环争抢 CPU。

#### CUDA Graphs

Amortize · $T_{ovh}$ · B6 · GPU Workers

- **机制**：一次 decode step 包含数百个 kernel，每次 launch 都有微秒级的 CPU 开销。CUDA Graph 把一整段 kernel 序列捕获下来，之后用一次 launch 重放。它要求 shape 和内存地址固定，因此通常为若干个 batch size 分别捕获，运行时把实际 batch 填充（pad）到最近的已捕获大小。attention 等难以静态化的部分可以留在图外（piecewise graph）。[vLLM Compilation][vllm-compilation]
- **收益**：消除 launch 开销，decode 场景下的提升非常明显。
- **代价**：显存（每个图都要占用）；启动时的捕获耗时会延长冷启动（影响 Supply）；padding 造成浪费；动态控制流难以捕获。
- **适用**：decode 及小 batch。prefill 中每个 kernel 本身足够长，launch 开销占比很小。

#### Graph Compilation / Shape Specialization

Specialize · $T_{ovh}$、memory 项 · B6、B3 · GPU Workers

- **机制**：用 `torch.compile` 等编译器捕获计算图，做算子融合、生成专用 kernel，并针对常见 shape 生成特化版本。它与 CUDA Graphs 是互补的：编译优化"图里有什么"，CUDA Graph 优化"图怎么提交"。[vLLM Compilation][vllm-compilation]
- **收益**：kernel 数量减少，中间张量的读写减少。
- **代价**：编译时间（冷启动，需要编译缓存）；特化版本越多，占用的缓存与编译时间越多；调试难度增加。
- **适用**：模型结构稳定、部署周期长、启动时间不敏感的场景。

#### Asynchronous Execution / CPU–GPU Overlap

Overlap · $T_{ovh}$ · B6 · Scheduler、Executor、GPU Workers、Frontend

原表中 Executor 的 **Asynchronous Execution** 与跨组件的 **CPU–GPU Overlap / Async Scheduling** 是同一件事的两个层次，放在一起分析。

- **机制**：同步执行时，一个 step 的时间线是"CPU 调度 → CPU 准备输入 → GPU 执行 → CPU 处理输出"，GPU 在 CPU 工作时空闲。异步执行让 CPU 在 GPU 执行第 $n$ 步时就开始调度第 $n+1$ 步。难点是第 $n+1$ 步的输入依赖第 $n$ 步采样出的 token：解决办法是让 token 留在 GPU 上，下一步的输入直接引用它（future token），而"是否结束"等需要读取 token 的判断推迟一步再做。[SGLang Overlap Scheduler][sglang-overlap]
- **收益**：把 $T_{ovh}$ 藏在 GPU 执行时间之后，消除 kernel 之间的空隙。
- **代价**：判断推迟一步，已经结束的请求会多跑一步（少量浪费），KV 分配也要预留这一步；与 speculative decoding、结构化输出组合时需要额外同步，因为它们依赖上一步的具体 token。
- **适用**：$T_{ovh}$ 与 GPU 步时相当的场景：小模型、快 GPU、decode 主导。大模型的 GPU 步时远大于 CPU 开销时收益较小。

#### Low-overhead Worker Dispatch

Eliminate · $T_{ovh}$ · B6 · Executor、GPU Workers

- **机制**：每一步都要把 step plan 分发给多个 Worker（如 TP 的每张卡一个进程）。降低开销的做法包括：Worker 端维护持久化的请求状态，每步只发送**增量**（新加入、已结束、新 token），而不是完整的元数据；避免序列化大的 Python 对象；用共享内存广播代替逐个发送。[vLLM Architecture][vllm-architecture]
- **收益**：每步的 CPU 开销降低，对 TP 度高、GPU 步时短的小模型尤其重要。
- **代价**：状态在多处维护，需要保证一致性。
- **适用**：小模型、高 TP 度、decode 主导。

#### IPC Optimization

Overlap · $T_{ovh}$、$T_{fe}$ · B6 · Frontend、Engine、Executor

- **机制**：把 API server、Engine core、Workers 拆成独立进程，避免 Python GIL 的争用；进程之间用 ZeroMQ 等消息队列、零拷贝或高效序列化格式通信，大块数据走共享内存。
- **收益**：各进程的 CPU 工作可以并行，互不阻塞；减少序列化与拷贝。
- **代价**：进程拓扑更复杂，故障处理与调试更难；多一跳通信。
- **适用**：Frontend 处理量大（tokenize、detokenize、结构化输出），与调度循环相互拖累时。

#### Batch Tokenization

Amortize · $T_{fe}$ · B6 · Frontend

- **机制**：把同时到达的多条请求合并起来批量 tokenize，利用快速 tokenizer 的批量接口与多线程；或者把 tokenize 放到独立的进程池中，不与调度循环抢 CPU。
- **收益**：降低 $T_{fe}$，并提高 Frontend 的处理能力。10 万 token 级别的 RAG prompt，单次 tokenize 就可能耗费数十毫秒。
- **代价**：凑批会带来很小的等待；多进程需要传输 token IDs。
- **适用**：高 QPS、长 prompt。小流量下几乎看不出差别。

#### Incremental Detokenization

Eliminate · $T_{fe}$ · B6 · Frontend

- **机制**：朴素做法是每生成一个 token 就把整个输出序列重新 decode 成文本，总开销 $O(L_{out}^2)$。增量做法维护偏移量，每次只解码最近的一小段窗口。难点在于：一个 UTF-8 字符可能跨多个 token；BPE 的合并可能使前一个 token 的显示结果改变；stop string 可能跨越 token 边界。因此需要在"能确定的文本"出现时才输出。
- **收益**：每 token 的 CPU 开销变成 $O(1)$，支持大量并发流。把 detokenize 放到独立进程还能与 GPU 执行重叠。
- **代价**：边界情况多，正确性比性能更难保证。
- **适用**：所有流式服务，尤其是长输出、高并发、小模型（GPU 步时短，CPU 开销占比高）。

#### Efficient Structured Decoding

Overlap · $T_{ovh}$ · B6 · Frontend、Scheduler、GPU Workers

- **机制**：结构化输出（JSON schema、正则、工具调用格式）需要在每步采样前根据 grammar 状态屏蔽非法 token。朴素实现每步在 CPU 上遍历整个词表（十几万个 token），会让 GPU 等待 CPU。[XGrammar][xgrammar] 的做法是：
  - 把 grammar 编译为下推自动机，并缓存编译结果；
  - 把词表分为"与上下文无关"的 token（合法性只取决于自动机状态，可以预计算 bitmask）与"与上下文相关"的少量 token（运行时检查）；
  - 把 bitmask 的生成与 GPU 的 forward 重叠，在 GPU 上采样前应用 mask。
- **收益**：消除结构化输出带来的每步 CPU 开销。
- **代价**：新 schema 第一次编译有延迟（体现在 TTFT 上）；mask 依赖上一步的 token，与 async scheduling、speculative decoding 组合时需要额外同步。
- **适用**：工具调用、agent、数据抽取等结构化输出占比高的服务。

## 2. Memory Capacity：让一步装下更多请求

设一个副本把权重和 KV 均匀切到 $d_{TP}$ 张 GPU 上，各请求独立保存 KV。每张卡能分配 $\eta_{cap}M$ 字节，其中 $W/d_{TP}$ 给权重，$M_{act}$ 给激活和运行时。求和要遍历所有 KV 仍在显存中的请求（集合 $\mathcal R$），包括本步暂未执行的请求。

$$
\begin{aligned}
\frac{W}{d_{TP}}+M_{act}+\frac{s_{kv}}{d_{TP}}\sum_{i\in\mathcal R}c_i &\le \eta_{cap}M,\\
b_{max} &\approx \frac{d_{TP}(\eta_{cap}M-M_{act})-W}{s_{kv}\bar c}.
\end{aligned}
$$

第二行用所有卡剩余的 KV 空间除以一条请求的平均 KV 占用。$\bar c$ 越长，同样的显存能容纳的请求就越少。本节的技术分别减少碎片、压缩每个 token 的 KV、把暂时不用的状态移出 HBM，或在容量不足时回收空间。缩小权重 $W$ 的量化见 1.1，改变张量并行卡数 $d_{TP}$ 的方法见 1.2。

### 2.1 提高显存利用率

#### PagedAttention / Paged KV Management

Eliminate · $\eta_{cap}$ · B4 · KV Manager、GPU Workers

原表中 KV Manager 的 **Paged KV Management** 与跨组件的 **PagedAttention** 是同一机制的两端：前者是分配，后者是 kernel 访问。

- **机制**：早期系统按"最大可能长度"为每个请求预分配连续的 KV 空间，造成严重的内部碎片（预留了但没用）与外部碎片。PagedAttention 借鉴虚拟内存：KV 被切成固定大小的 block，按需分配，通过 block table 记录逻辑块到物理块的映射，attention kernel 通过块表访问不连续的 KV。[PagedAttention][paged-attention-paper]
- **收益**：Memory Capacity 约束中的 $\eta_{cap}$ 大幅提高。论文中统计，已有系统 KV 显存的有效利用率只有约 20%–38%，PagedAttention 把浪费限制在每个请求的最后一个 block 内。$b_{max}$ 随之成倍增加，吞吐提升 2–4 倍。它同时让 block 级的共享（Prefix Caching、parallel sampling）成为可能。
- **代价**：kernel 需要通过块表间接寻址；block size 是一个粒度权衡（T10）：越小内部碎片越少，但元数据更多、kernel 访存效率更低。
- **适用**：普遍适用，已是事实标准。另一种思路 [vAttention][vattention] 利用 CUDA 虚拟内存接口，让 KV 在虚拟地址上保持连续，从而不必修改 kernel。

### 2.2 缩小每个请求的状态

#### KV Cache Quantization

Approximate · $s_{kv}$ · B4、B3 · KV Manager、GPU Workers

- **机制**：用 FP8 / INT8 甚至 INT4 / INT2 存储 K 和 V。由于 Key 的离群值集中在少数 channel，[KIVI][kivi] 对 Key 按 channel 量化、对 Value 按 token 量化。
- **收益**：$s_{kv}$ 减半或更多，Memory Capacity 约束中的 $b_{max}$ 相应增大（B4）；长上下文 decode 中 KV 读取占主导时，带宽压力也随之下降（B3）；P/D 分离与 KV offloading 的传输量也同步减小。
- **代价**：长上下文检索类任务对 KV 精度敏感；attention kernel 内需要反量化；量化后的 KV 进入 prefix cache 后会被反复复用，误差会影响所有命中它的请求。
- **适用**：容量是 binding constraint 的长上下文、高并发负载。FP8 KV 通常是性价比最高的第一步。

#### Approximate KV Compression / Sparsification

Approximate · 有效上下文长度 · B4、B3 · KV Manager、GPU Workers

- **机制**：利用 attention 的稀疏性，只保留或只读取"重要"的 KV。按作用方式可以分为：
  - **永久丢弃**：[H₂O][h2o] 保留累计 attention 分数高的 heavy-hitter token；[StreamingLLM][streamingllm] 保留开头的 attention sink 与最近的窗口；[SnapKV][snapkv] 根据 prompt 末尾观察窗口的 attention 一次性压缩 prompt KV。同时减少容量与带宽。
  - **保留但稀疏读取**：[Quest][quest] 保留全部 KV，每步只加载与当前 query 最相关的若干 page。只减少带宽、不减少容量，但可以与 offloading 结合（完整 KV 放 CPU，热点放 GPU）。
  - **按 head 区分**：[DuoAttention][duoattention] 只让少数检索型 head 保留完整 KV，其余 head 只保留窗口。
  - **模型训练时就学会稀疏**：如 DeepSeek 的 [NSA][nsa]。这实际上更接近模型原生的设计，因为训练与推理一致。
- **收益**：长上下文下 KV 是容量与带宽的主导项，压缩比可以很高。
- **代价**：lossy，并且误差往往在"当时不重要、之后变得重要"的 token 上暴露，例如多轮对话中用户回头追问早期内容；不同 head 保留不同长度，破坏了 paged layout 的规整性；压缩结果依赖于 query，不同请求无法共享，与 Prefix Caching 冲突。
- **适用**：超长上下文、单请求为主、对质量有一定容忍度的场景。需要与两种 lossless 机制区分：Cache Replacement 淘汰的是**不再被活跃请求引用**的缓存；模型原生的 sliding window 回收的是**模型本来就不会看**的 KV。

### 2.3 把状态移出 HBM

Tier 算子只扩大**非活跃**状态可用的容量：活跃 batch 的 KV 必须在 HBM 中，所以它不能直接增大 $b$。权重则每一步都要用，卸载它的代价完全不同。

#### Hierarchical KV Caching / KV Offloading / Tiered Caching

Tier · 非活跃状态的容量、$L_{hit}$ · B4、B9 · KV Manager、KV Connector、GPU Workers、Shared KV（可选）

原表中 KV Manager 的 **KV Offloading**、Shared KV 的 **Tiered Caching** 与跨组件的 **Hierarchical KV Caching / Offloading** 是同一思路在不同范围上的体现。

- **机制**：把 KV 放在 GPU HBM → CPU DRAM → 本地 SSD → 远端存储的多级层次中。被淘汰的前缀缓存不再直接丢弃，而是下沉到下一级；被抢占的请求换出到 CPU；需要时再取回，并尽量与计算重叠（例如逐层载入）。[LMCache][lmcache]、[Mooncake][mooncake]、[CachedAttention][cachedattention]
- **收益**：缓存容量扩大一到两个数量级，命中率随之提高（B9）；需要重算的场景变成了载入（T3）。
- **代价**：PCIe 与网络带宽，并可能与其他传输争用；载入延迟需要与计算重叠，否则会直接进入 TTFT；传输完成之前，依赖这些 KV 的 step 不能执行，块也不能被重用；CPU 内存与管理复杂度。
- **适用**：主文 1.5 节的 $T_{recompute}/T_{load} > 1$，并且前缀的复用间隔超出了 HBM 的保留时间（例如多轮对话中用户思考了几分钟才回复）。

#### Weight Offloading / Prefetching

Tier · $W$ 的驻留 · B4（可行性） · Weight Manager、GPU Workers

- **机制**：把部分权重放在 CPU 内存，在需要时逐层传到 GPU，并预取下一层，使传输与计算重叠。
- **收益**：让放不下的模型变得可以运行。
- **代价**：**每一步**都要把被卸载的权重传一遍。例如 70B BF16 模型权重约 140 GB，全部卸载时，在约 50 GB/s 的 PCIe 上每步至少需要约 2.8 s。只有在 batch 非常大、传输被大量 token 分摊时（离线吞吐场景，如 [FlexGen][flexgen]），或者只卸载不常用的部分（如 MoE 中的冷门专家）时才可接受。
- **适用**：离线批处理、显存严重不足的场景。与 KV Offloading 的区别：权重每步都要用，KV 只在对应请求被调度时才要用，两者的访问模式完全不同。

### 2.4 乐观接收与回收

#### Preemption

Reorder · $b$（乐观接收） · B4 · Scheduler、KV Manager

- **机制**：decode 过程中 KV 会不断增长，乐观地接收请求后，可能出现容量不足。此时需要选出被抢占的请求（通常是优先级最低或最晚到达的），释放它的 KV。恢复方式有两种，正好是 T3 的两端：
  - **Recompute**：直接丢弃 KV，之后重新 prefill（prompt + 已生成的 token）。消耗算力。
  - **Swap**：把 KV 换出到 CPU 内存，之后再换入。消耗 PCIe 带宽与 CPU 内存。
- **收益**：允许系统乐观地接收请求，平时以更大的 $b$ 运行。
- **代价**：被抢占请求的时延出现尖刺；重算或换出都是额外的工作。
- **适用**：Preemption 是"乐观接收"的代价。另一种选择是保守接收（按最大输出长度预留 KV），从不抢占，但平时 $b$ 更小。选择哪种取决于输出长度的可预测性与抢占的实际频率。Recompute 与 Swap 的选择则可以用[主文](/explorations/optimizing-llm-inference-systems) 1.5 节的 $T_{recompute}/T_{load}$ 比值判断。

## 3. Request Latency：减少每条请求的工作与步数

首 token 到达前，请求要经过前端处理（$T_{fe}$）、等候调度（$T_{queue}$），再为输入 $L_{in}$ 中未命中前缀缓存的 $L_{in}-L_{hit}$ 个 token 做 prefill。若首 token 的交付依赖跨设备搬运 KV，未被计算掩盖的传输时间计入 $T_{xfer}$。

$$
\begin{aligned}
\mathrm{TTFT} &\approx T_{fe}+T_{queue}+T_{prefill}(L_{in}-L_{hit})+T_{xfer},\\
\mathrm{TPOT} &\approx \frac{\bar T_{step}}{\tau},\\
\mathrm{E2E} &= \mathrm{TTFT}+(L_{out}-1)\,\mathrm{TPOT}.
\end{aligned}
$$

首 token 之后，$\bar T_{step}$ 取这条请求实际经历的 decode 轮次的平均步时。同批有长 prefill 会拉长一步，一轮能确认更多 token 则会增大 $\tau$。输出共 $L_{out}$ 个 token，首尾间有 $L_{out}-1$ 个间隔。本节关注前缀复用、每轮产出、同批干扰、KV 传输和结果交付。前端开销见 1.4，排队见第 4 节。

### 3.1 少算：复用已有的结果

一个 token 的 KV 取决于它之前的所有 token，所以复用的关键是**相同的前缀**。Prefix Caching 是基础，后面几项分别解决"缓存在复用之前被淘汰"、"请求没有被送到有缓存的地方"、"缓存放不下"、"载入时间进入 TTFT"等问题；最后两项则在请求进入推理系统之前就减少工作。

#### Prefix Caching

Eliminate · $L_{hit}$ · B2、B9 · KV Manager、Scheduler、Router、KV Connector 与 Shared KV（可选）

原表中 KV Manager 的 **Prefix Indexing**、**Block Sharing / Reference Counting**、**Cache Replacement** 都是 Prefix Caching 的组成部分，这里放在一起分析。

- **机制**：一个 token 的 KV 取决于它之前的所有 token（causal attention + 位置编码），所以只有**完全相同的前缀**才能精确复用。系统把已经计算过的 KV 保留下来，新请求到来时查找最长匹配前缀，只计算剩余部分：
  - **Prefix Indexing**：建立"前缀 → 物理块"的索引。vLLM 对每个填满的 block 计算链式哈希（父块哈希 + 本块 token），按块查找；SGLang 的 RadixAttention 用 radix tree 以 token 粒度组织前缀。[SGLang][sglang-paper] 哈希表查找快、实现简单，但粒度是整块；radix tree 粒度更细，并天然支持按节点做 LRU。
  - **Block Sharing / Reference Counting**：多个请求共享同一个物理块，块的引用计数决定它何时可以回收。当共享的、尚未填满的块需要分叉（如 parallel sampling、beam search）时使用 Copy-on-Write。
  - **Cache Replacement**：引用计数归零的块不会被立即释放，而是作为"可复用缓存"保留，直到空间不足时按策略淘汰。常见策略是 LRU；在前缀树中应优先淘汰叶子，因为淘汰父节点会让所有子节点失效；也可以考虑重算代价（越深的前缀越贵）或业务优先级。[TensorRT-LLM KV Cache][trt-kv-cache]
- **收益**：TTFT 中的 $T_{prefill}(L_{in}-L_{hit})$ 直接缩短；省下的算力转化为吞吐。这相当于对"所有请求组成的全局计算图"做公共子表达式消除。
- **代价**：保留缓存占用显存，但它占用的是本来空闲的块，可以随时淘汰，所以代价很低；哈希与查找有 CPU 开销；命中率高度依赖外部因素：Workload 的前缀结构、路由（请求是否被送到有缓存的 replica）、调度（是否在缓存被淘汰前调度）。
- **适用**：多轮对话、共享 system prompt、few-shot、agent 的长轨迹、RAG 中的热门文档。对每条 prompt 都独一无二的负载几乎没有收益。

#### Non-prefix KV Reuse

Approximate · $L_{hit}$ · B9 · KV Manager、GPU Workers

- **机制**：RAG 中同一文档可能出现在不同位置、前面拼接的内容也不同，严格的前缀匹配会失效。CacheBlend 复用各文档单独预计算的 KV，再只重算一小部分对跨文档 attention 影响最大的 token 来修正。[CacheBlend][cacheblend]
- **收益**：把复用范围从"前缀"扩展到"片段"。
- **代价**：lossy（近似修正）；需要选择重算哪些 token。
- **适用**：RAG 文档复用率高但位置不固定的场景。

#### Cache-aware Scheduling

Reorder · $L_{hit}$ · B9 · Scheduler、KV Manager

- **机制**：在单个 Engine 内，按前缀命中情况安排等待队列的顺序。例如 SGLang 优先调度与缓存匹配最长的请求，让共享同一前缀的请求在缓存还"热"的时候集中执行，避免缓存在被复用之前就被淘汰。[SGLang Scheduling][sglang-scheduling]
- **收益**：在显存紧张时显著提高命中率，减少重复 prefill。
- **代价**：没有命中的请求可能长期得不到调度（饥饿），需要与等待时间结合；每步对整个队列做前缀匹配有开销，队列很长时通常退回 FCFS。
- **适用**：前缀共享多、且缓存容量不足以保留所有热前缀的负载。

#### Cache-aware Routing

Relocate · $L_{hit}$ · B9（与 B10 权衡） · Router、Shared KV（KV Events / Cache Index）

- **机制**：Router 维护一个全局的前缀索引（通过 KV Events 增量更新，或在 Router 本地维护一棵近似的 radix tree），把请求送到前缀命中最长的 replica。为了不制造热点，通常把命中长度与负载结合起来打分，例如 $\text{score} = \alpha\cdot L_{hit} - \beta\cdot \text{load}$，或者在负载超过阈值时退回 load-aware 策略。[Dynamo KV Router][dynamo-router]、[Preble][preble]
- **收益**：每个 replica 的缓存只需要覆盖"分配给它的那部分前缀"，整体命中率大幅提高，TTFT 下降。随机路由下，replica 越多，命中率越低；cache-aware routing 让命中率不随 replica 数下降。
- **代价**：T4：热门前缀会把流量集中到少数 replica；索引的维护（事件流、内存）与过时问题（Router 以为命中，实际已被淘汰）。
- **适用**：前缀共享多的多 replica 部署，如多轮对话（同一会话的请求应该回到同一 replica）、共享 system prompt、agent。

#### Shared KV Store

Tier · $L_{hit}$（集群范围） · B9、B4 · Shared KV（KV Store / Store Transfer）、KV Connector

- **机制**：把多个节点的 DRAM / SSD 组成一个共享的 KV 池，任何 Engine 都可以经 Store Transfer 存入或取出 KV；Block Directory 记录每个块在哪里。
- **收益**：前缀在整个集群范围内去重与复用，而不是每个 replica 各存一份；Engine 的缓存容量与计算资源解耦，可以单独扩容。
- **代价**：多一跳网络；目录的一致性（块已经被淘汰，目录还没更新）；容量规划。
- **适用**：replica 多、前缀重复多、单机缓存放不下热点前缀的集群。

#### KV Prefetching

Speculate · 载入时间 · B4、B9 · Scheduler、KV Manager、KV Connector、Shared KV

- **机制**：请求进入等待队列（甚至 Router 刚完成分配）时，就开始把它需要的前缀 KV 从下级存储搬到 HBM，等到被调度时 KV 已经就位。
- **收益**：把载入延迟藏在排队时间里，TTFT 中不再出现载入时间。
- **代价**：请求在被调度前被取消、或者预取的块又被淘汰时，传输就浪费了；提前占用 HBM。
- **适用**：有排队、且下级存储的命中率高时。

#### Response / Semantic Caching

Eliminate · 整个请求 · B9 · Frontend

- **机制**：在 Frontend 之前缓存完整的响应。Exact-match cache 对完全相同的请求（且采样确定，如 temperature = 0）直接返回结果；semantic cache 用 embedding 相似度匹配"意思相近"的请求。[GPTCache][gptcache]
- **收益**：命中时完全不进入推理系统，TTFT 与成本都趋近于零。
- **代价**：exact-match 的命中率通常很低；semantic cache 是 lossy 的，可能返回不合适的答案，属于 Quality 风险。
- **适用**：FAQ、搜索补全等重复度极高的场景。与 Prefix Caching 的区别是：这里复用的是整个输出，而 Prefix Caching 复用的是前缀的中间状态。

#### Prompt Compression

Approximate · $L_{in}$ · B2、B4 · Frontend

- **机制**：用一个小模型删除 prompt 中信息量低的 token，在尽量保持语义的前提下缩短 $L_{in}$。[LLMLingua][llmlingua]
- **收益**：$L_{in}$ 直接减小，prefill 计算量与 KV 容量都随之下降。
- **代价**：lossy；压缩本身要算；压缩后的 prompt 往往破坏前缀一致性，导致 Prefix Caching 失效。
- **适用**：RAG 等长 prompt、低复用的场景。

### 3.2 少走几步：每步产出更多 token

当 $b$ 条请求共读一份权重时，每条请求本步平均确认 $\tau$ 个 token，整批就能产出 $b\tau$ 个。普通 decode 的 $\tau=1$。

#### Speculative Decoding

Speculate · $\tau$ · B8、B3 · Scheduler、Executor、GPU Workers、KV Manager

- **机制**：decode 每步必须读一遍全部权重，每条请求各产出一个 token。Speculative Decoding 先用低成本方式猜出 $k$ 个候选 token，再让目标模型在**一次** forward 中并行验证这 $k+1$ 个位置，用 rejection sampling 决定接受多少个。这一步骤保证输出分布与原模型完全一致，因此是 lossless 的。[Leviathan et al.][spec-leviathan]
  - 若每个候选被接受的概率为 $\alpha$（近似独立），每条请求每步期望产出 $\tau = \frac{1-\alpha^{k+1}}{1-\alpha}$ 个 token。例如 $\alpha=0.8,\ k=4$ 时 $\tau\approx3.4$。
  - 候选的生成方式：独立的小 draft model；目标模型上附加的预测头（[Medusa][medusa]）；在特征层面做自回归的轻量 drafter（[EAGLE][eagle] 系列）；模型原生的 Multi-Token Prediction 模块（[DeepSeek-V3][deepseek-v3]）；以及完全不需要模型的 n-gram / prompt lookup（从上下文中查找已经出现过的片段）。
  - 候选的结构：一条链，或者一棵树（一次验证多个分支，[SpecInfer][specinfer]）。树能提高 $\tau$，但验证的 token 数更多。
- **收益**：$\mathrm{TPOT} \approx \bar T_{step}/\tau$。在 memory-bound 区间，验证 $k+1$ 个 token 的步时与验证 1 个 token 相差不大，所以 TPOT 显著降低（B8）。
- **代价**：draft 的计算与被拒绝的验证计算都是浪费（T8）；需要为候选预留 KV 槽位，并在拒绝后回滚；每个请求每步的 token 数可变，使调度、CUDA Graph 与结构化输出的实现更复杂；draft model 本身占显存。
- **适用**：低到中等 batch、对 TPOT 敏感、输出可预测（代码、抽取、改写、摘要中大量复制原文）的负载。**batch 很大时，算力变成 binding resource**（Step Time 的 compute 项接管），被浪费的验证计算不再免费，收益会下降甚至变负。因此成熟的系统会按负载动态调整 $k$，甚至关闭推测。

#### Jump-forward Decoding

Eliminate · 串行步数 · B8 · Scheduler、GPU Workers

- **机制**：结构化输出中，grammar 有时只允许唯一的后续字符串（比如 JSON 的 `"name": `）。此时不需要模型逐 token 生成，直接把这些 token 追加进去，用一次 prefill 处理。[SGLang][sglang-paper]
- **收益**：减少串行步数。
- **代价**：直接追加的 token 化方式可能与模型自己生成的不同，需要处理 tokenization 边界问题。
- **适用**：schema 中固定文本较多的结构化输出。

### 3.3 少受干扰：控制 co-batched work

TPOT 是条件期望：一个请求的出字速度取决于它和谁在同一个 batch 里。Continuous Batching（见 5.1）让新请求的 prefill 与正在进行的 decode 出现在同一步中，于是产生了干扰。下面三项依次是：限制每步的 prefill 量、动态调整这个上限、把两个阶段彻底分开。

#### Chunked Prefill / Mixed Prefill–Decode Batching

Partition · $n_p$ · B7 · Scheduler、Executor、GPU Workers

- **机制**：把长 prompt 的 prefill 切成若干个不超过 token budget 的 chunk，每一步只做一个 chunk，并与正在 decode 的请求放在同一个 batch 里。[Sarathi-Serve][sarathi] 把这种做法称为 stall-free batching：decode 不会因为一个长 prefill 而停顿。
- **收益**：
  - 每步的工作量有上界，$T_{step}$ 有界，TPOT / ITL 的尾部不再被长 prefill 撑大（B7）。
  - decode 是 memory-bound，prefill 是 compute-bound，两者在同一步中恰好互补：decode 的步时主要花在读权重上，期间闲置的算力被 prefill chunk 利用（算力利用率提高）。
- **代价**：长 prompt 本身的 TTFT 增加：它要跨越多步完成，每一步都要重新读一遍权重，后面的 chunk 还要读前面 chunk 的 KV（T2）。chunk 大小是一个粒度权衡（T10）：chunk 小，TPOT 平稳，但 prefill 效率低；chunk 大则相反。
- **适用**：同时有 TPOT SLO 与长 prompt 的混合负载。纯离线吞吐场景可以把 chunk 设得很大。

#### Adaptive Token Budgeting

Partition · $n_p$（动态） · B7、B1 · Scheduler

- **机制**：每步的 token budget 不再是常数，而是根据当前状态动态决定：根据 TPOT SLO 反推单步的最大时长，再用 profiling 得到的步时模型 $T_{step}(b, n_p, \sum c_i)$ 求出可以容纳的 prefill token 数；等待队列很长而 TPOT 仍有余量时，多做 prefill；decode 请求的 TPOT 接近上限时，少做 prefill。
- **收益**：在 T2 上动态取点，而不是用一个固定的 chunk 大小兼顾所有负载。
- **代价**：依赖准确的性能模型；反馈控制可能振荡。
- **适用**：负载构成随时间变化大的服务。

#### Prefill/Decode Disaggregation

Specialize · co-batched work · B7 · Router、Cluster Manager、Discovery、Scheduler、KV Connector、Shared KV（Peer Transfer）

- **机制**：prefill 与 decode 由不同的资源池执行。请求先在 prefill 实例上完成 prefill 并生成首 token，KV 通过 Peer Transfer 交给 decode 实例，后者继续生成。[DistServe][distserve]、[Splitwise][splitwise]、[Mooncake][mooncake]
- **收益**：
  - 彻底消除两阶段之间的干扰（B7）：decode 实例的 batch 中不再出现 prefill。
  - 两阶段可以分别选择最优配置：prefill 用更高的 TP 降低 TTFT，decode 用更大的 batch 提高吞吐；甚至使用不同型号的硬件。
  - P 与 D 的数量可以根据 TTFT、TPOT 两个 SLO 分别调整，Goodput 可以显著高于 Aggregated 部署。
- **代价**：
  - $T_{xfer}$ 进入 TTFT。以 Llama-3-70B 为例，16K prompt 的 KV 约为 $16384 \times 320\ \text{KiB} \approx 5.4\ \text{GB}$，在 50 GB/s 的 RDMA 上需要约 100 ms；而在 3 GB/s 的网络上需要近 2 s。通常要逐层流水传输，与 prefill 计算重叠。
  - P:D 比例必须与负载匹配，负载构成变化后，一侧会闲置而另一侧排队（B10）。
  - 资源的灵活性下降（T7）；故障处理要考虑两端。
- **适用**：TTFT 与 TPOT SLO 都很严格、prompt 较长、互联足够快的场景。prompt 很短或网络很慢时，Chunked Prefill 等调度层面的方案通常更划算。判断时可以使用主文 1.5 节的比值。

### 3.4 少传：降低 KV 的传输时间

P/D 分离、跨 replica 复用、offloading 与迁移都要搬运 KV。$T_{xfer}$ 一旦不能被计算掩盖，就会直接进入 TTFT。

#### KV Transfer

Relocate · $T_{xfer}$ · B5 · Shared KV（Store / Peer Transfer）、KV Connector、GPU Workers

- **机制**：KV Transfer 是 P/D 分离、跨 replica 前缀复用、offloading、迁移共同依赖的传输能力。按搬运的两端分为两类：Store Transfer 在 Engine 与 KV Store 之间搬运（offloading、跨 replica 前缀复用），需要先查 Block Directory 寻址；Peer Transfer 在 Engine 之间直接搬运（P/D 交接、请求迁移，以及从持有前缀的 Engine 直接拉取前缀），只需要知道源和目的端。在 Engine 一侧，传输由 KV Connector 发起：Scheduler-side 负责查询外部命中与规划搬运，Worker-side 在每层前后实际加载或保存 K/V（见 [Understanding LLM Inference Systems](/explorations/understanding-llm-inference-systems) 的 KV Connector 一节）。下面的优化对两者都适用，关键点包括：GPU 到 GPU 直接传输（NVLink、GPUDirect RDMA），避免经过 CPU 中转；KV 在 paged layout 下分散成大量小块（每层、每个 block 各一块），需要合并成大的传输，或调整 layout 让同一请求的数据连续；逐层流水，计算第 $i+1$ 层时传输第 $i$ 层。[Mooncake Transfer Engine][mooncake-transfer]、[NIXL][nixl]
- **收益**：降低 $T_{xfer}$，让主文 1.5 节的比值向"载入"一侧移动。
- **代价**：对网络硬件与驱动的依赖；需要在源端和目的端都维护传输状态与完成通知。

#### Topology-aware Transfer

Relocate · $T_{xfer}$ · B5 · Shared KV

- **机制**：为每次传输选择合适的路径：使用与 GPU 处在同一 PCIe switch / NUMA 节点下的网卡；能走 NVLink 就不走网络；避免跨 CPU socket。
- **收益**：有效带宽提高、延迟降低。
- **代价**：需要感知硬件拓扑。

#### Multi-NIC Bandwidth Aggregation

Partition · $T_{xfer}$ · B5 · Shared KV

- **机制**：一个节点通常有多张 RDMA 网卡（例如每张 GPU 配一张）。把一次大的传输切片，同时通过多张网卡发送。[Mooncake Transfer Engine][mooncake-transfer]
- **收益**：单次传输的带宽接近所有网卡带宽之和。
- **代价**：需要处理切片、乱序与部分失败。

### 3.5 早看到：降低感知时延

#### Token Streaming

Overlap · 输出传递 · TTFT（感知时延） · Frontend

- **机制**：通过 SSE 等方式，在 token 生成后立刻推送给客户端，而不是等全部生成完毕。
- **收益**：它不改变 E2E，但让用户感知到的时延从 E2E 变成了 TTFT，相当于把输出传递与生成过程重叠。它还让用户能更早地发现输出不对而取消（配合 Request Cancellation）。
- **代价**：每 token 一次的网络发送与 detokenize 开销，通常把多个 token 合并成一个 chunk 来摊销；网关和代理需要支持流式。
- **适用**：所有交互式服务。

## 4. Queueing：让请求少等

在同一时间窗内，用集群每秒接收的请求数 $\lambda$ 除以就绪副本每秒能完成的请求数 $\mu_{eff}$，得到集群利用率 $\rho$。要看某条队列，则用分给副本 $j$ 的到达率和该副本的服务能力计算 $\rho_j$。把这个副本近似为单服务台，在 $\rho_j<1$ 的稳态下，Kingman 公式给出平均等待时间。

$$
\mathbb E[T_{queue}] \approx
\frac{\rho_j}{1-\rho_j}\,\frac{c_a^2+c_s^2}{2}\,\mathbb E[S] .
$$

$\mathbb E[S]$ 是该服务台处理一条请求的平均服务时间。$c_a$ 和 $c_s$ 分别是到达间隔与服务时间的变异系数（标准差除以均值）。当副本接近满载，同样的流量波动会带来更长的排队。本节的技术分别控制进入系统的工作、调整服务顺序、均衡各副本的负载。

### 4.1 控制进入的工作

这一组技术位于入口处。系统无法决定用户发来什么，但可以决定**以什么方式接收**。它们排在代价阶梯的最末端，因为副作用直接落在用户身上；但在过载时，它们是唯一能保证 Goodput 不崩塌的手段。

#### Admission Control

Shape · $\lambda$ · B1、B11 · Frontend、Router、Scheduler

- **机制**：在入口处估计接收这条请求后的系统状态（队列长度、待处理 prefill token 数、KV 使用率、预计等待时间），如果预计无法满足 SLO，就直接拒绝（HTTP 429）、降级（换小模型、截断上下文）或者放入低优先级队列。
- **收益**：保护已接收请求的 Goodput。过载时（$\rho>1$），Queueing 模型中的等待时间无界增长，**所有**请求都会违约，Goodput 趋近于 0。Admission Control 把 $\rho$ 压回 1 以下，使 Goodput 停留在系统容量附近，而不是崩塌。
- **代价**：被拒绝的用户；估计不准时会误拒或漏拒；客户端的自动重试可能形成重试风暴，需要配合 `Retry-After` 与指数退避。
- **适用**：突发流量超过容量、而扩容还没跟上的窗口期。它不是容量不足的长期解法。

#### Backpressure

Shape · $\lambda$（逐级传递） · B1 · Frontend、Router、Engine

- **机制**：用有界队列与流控，把下游的拥塞信号逐级传回上游。Engine 的队列满了，就不再从 Router 接单；Router 发现所有候选都满了，就让 Frontend 停止接收或返回拒绝。对于读得很慢的客户端，输出缓冲有上限，超过后要么暂停生成，要么断开连接。
- **收益**：系统各处的队列长度与内存占用有界，过载不会以 OOM 或超时的方式在系统深处爆发；拥塞信号让 Router 能够把请求转向其他 replica。
- **代价**：暂停生成意味着请求一直占着 KV 却不产出（容量浪费）；不暂停则需要缓冲。阈值设置不当会让系统在还有余量时提前拒绝。
- **适用**：多级组件串联的系统，尤其是 Frontend、Router、Engine 分属不同进程或机器时。它与 Admission Control 是一对：Admission Control 决定"入口收不收"，Backpressure 决定"中间怎么传递拥塞"。

#### Request Cancellation

Eliminate · 无效工作 · B9、B4 · Frontend、Scheduler、KV Manager

- **机制**：客户端断开连接、用户点击停止、或 agent 框架放弃某个分支时，尽快把 abort 传到 Engine，从 batch 中移除该请求并释放 KV blocks。
- **收益**：停止为没人要的输出消耗算力（B9），并立刻回收容量（B4）。
- **代价**：abort 要跨进程、跨机器异步传播，存在与正在执行的 step 的竞态；P/D 分离时要同时取消两端，并释放传输中的 KV。
- **适用**：用户放弃率高、agent 推测式并行调用多、或使用 hedged requests 的场景。在流式输出中它的价值更大，因为用户看到开头不对就会停止。

### 4.2 改变服务顺序

重排不改变总工作量，只改变 $T_{queue}$ 在请求之间的分配（SJF 类策略还能降低均值）。它们共同的代价是饥饿与预测误差。

#### Priority / Length / SLO-aware Scheduling

Reorder · $T_{queue}$ 的分配 · B1、B7 · Scheduler、Router

- **机制**：按照某种依据决定谁先执行：
  - **Priority**：显式的优先级，例如交互请求优先于批处理请求。
  - **Length-aware**：短作业优先（SJF / SRPT）可以显著降低平均时延，避免长请求造成的队头阻塞。但输出长度事先未知，需要预测（分类、learning-to-rank），或者像 [FastServe][fastserve] 那样使用多级反馈队列，根据已执行的时长逐渐降级，从而不依赖预测。
  - **SLO-aware**：按 deadline 或剩余 slack 排序（EDF）；对于已经注定违约的请求，降低其优先级甚至放弃，把资源留给还来得及的请求，从而最大化 Goodput。也有工作把用户体验（如流式阅读速度）建模为目标，例如 [Andes][andes]。
- **收益**：短请求、紧急请求的 TTFT 下降，Goodput 提高。
- **代价**：饥饿（需要 aging 机制）；长度预测误差；频繁抢占带来的开销。
- **适用**：请求长度差异大、存在多个 SLO 等级的服务。

#### Token-based Fair Scheduling

Reorder · 租户间的 $T_{queue}$ · B7 · Scheduler、Frontend

- **机制**：多租户场景下，按请求数量计算公平是不够的，因为一条长请求消耗的资源可能是短请求的几十倍。[VTC][vtc] 为每个租户维护一个虚拟 token 计数器，记录它已经获得的服务量（输入与输出 token 加权，输出通常权重更高），每次优先调度计数器最小的租户，并且是 work-conserving 的（没有其他人排队时不会限制任何人）。
- **收益**：重度用户无法挤占其他租户的资源（T9），并且不公平程度有理论上界。
- **代价**：相比纯 FCFS 可能降低总吞吐与缓存命中率；服务量的权重需要定义。
- **适用**：共享集群上的多租户 API 服务。

#### Program-level Scheduling for Agents

Reorder · 程序级的 $T_{queue}$ · B1、B9 · Router、Scheduler

- **机制**：agent 的一次任务由多次 LLM 调用和工具调用组成，单次调用的等待时间并不等于用户感知的时延。程序级调度把整个程序（一条轨迹）作为调度单位，例如按程序已获得的累计服务量做优先级，避免长程序的后续调用不断被新程序插队。[Autellix][autellix] 另一个相关问题是：工具调用期间，请求的 KV 该保留、卸载还是丢弃？这是 T3 在时间维度上的体现：保留占用容量，丢弃则在工具返回后需要重算。
- **收益**：降低端到端的程序完成时间；保持轨迹前缀的缓存命中率。
- **代价**：需要知道调用属于哪个程序（API 需要携带程序 ID）；工具调用时长难以预测。
- **适用**：agent 类负载。

### 4.3 均衡各 replica 的负载

总资源够、但部分 replica 排队而其他 replica 空闲时（B10），问题在于各 replica 的 $\rho_j$ 不均。这一组技术决定请求去哪里，或者事后把请求搬走。它们的核心矛盾是 T4（局部性 vs 均衡）。

#### Load-aware Routing

Relocate · $\rho_j$ · B10、B1 · Router

- **机制**：根据各 replica 的负载信号选择目标。信号可以是运行中的请求数、队列长度、KV 使用率，或更准确的"待处理 token 数 / 预计等待时间"。策略可以是选最空闲的，或者 power-of-two-choices：随机抽两个 replica，选较空闲的那个。
- **收益**：各 replica 的 $\rho_j$ 趋于一致，避免某个 replica 排队而其他 replica 空闲。
- **代价**：负载信息总是有延迟的。如果所有 Router 都选"当前最空闲"的 replica，会在同一时刻把请求涌向同一个目标（herding）。power-of-two-choices 对过时信息更鲁棒。另外按请求数衡量负载会忽略长度差异，应该按 token 数衡量。
- **适用**：多 replica 部署的基础能力。

#### Heterogeneity-aware Routing

Relocate · $\rho_j$、单位成本 · B10 · Router、Cluster Manager

- **机制**：replica 之间并不相同：GPU 型号、并行配置、是否为 prefill / decode 专用、加载了哪些 LoRA。Router 需要按能力过滤，并按"该请求在该 replica 上的预计成本与时延"选择。例如长上下文请求送到显存大的 replica，时延敏感的短请求送到快的 replica。[Mélange][melange] 分析了不同请求长度下各种 GPU 的性价比差异。
- **收益**：让每类请求跑在性价比最高的硬件上。
- **代价**：需要每类 replica 的性能模型；类型之间的流量比例变化时，需要配合 Cluster Manager 调整 replica 组成。
- **适用**：异构集群、多种部署配置并存。

#### Live Request Migration / Runtime Rescheduling

Relocate · $\rho_j$ · B10、B11 · Router 或全局调度器、Scheduler、KV Manager、KV Connector

- **机制**：把正在运行的请求从一个 Engine 迁移到另一个 Engine。[Llumnix][llumnix] 借鉴虚拟机的热迁移：请求继续在源端 decode，同时把已有的 KV 逐步复制到目标端，最后只需短暂停顿，复制最后几个块并交接。
- **收益**：
  - 负载纠偏（B10）：路由时的决策可能因为输出长度不可预测而变差，迁移可以事后修正。
  - 碎片整理：把小请求移走，为长请求腾出连续的容量。
  - 优先级隔离：把高优先级请求移到空闲 replica。
  - 缩容排空（Supply）：迁走请求后再关闭实例，而不是等待或中断。
- **代价**：传输带宽；迁移期间两端都占用内存；实现复杂（状态、输出流的衔接）。
- **适用**：输出长度差异大、负载不均明显、需要频繁扩缩容的场景。

## 5. Throughput & Cost：让同样的资源服务更多请求

取一个 batch 大小和步时较稳定的短时间窗。用副本 $j$ 的每步产出 $b_j\tau_j$ 除以该副本的步时 $T_{step,j}$，就得到它每秒确认的输出 token 数。decode 主导时，把各就绪副本的这一项相加即可估算集群输出吞吐。

$$
\begin{aligned}
\text{Throughput}(t) &\approx \sum_{j=1}^{N_{ready}(t)}\frac{b_j\tau_j}{T_{step,j}},\\
\text{Cost per token} &= \frac{p_{replica}\int_{t_0}^{t_1}N_{bill}(t)\,dt}{K_{out}} .
\end{aligned}
$$

成本按从 $t_0$ 到 $t_1$ 的同一窗口核算。$N_{bill}(t)$ 数所有正在计费的副本，也包括启动中的副本。积分得到副本秒数，乘以统一的每副本每秒单价 $p_{replica}$，再除以实际交付的输出 token 总数 $K_{out}$，就是单位输出成本。本节讨论如何持续填满 decode batch、跨租户或模型共享资源，以及如何选择资源。

### 5.1 让 batch 保持在高位

#### Continuous Batching

Amortize · $b$ · B1、B3 · Scheduler、Executor、GPU Workers

- **机制**：静态批处理（request-level batching）要等一批请求全部完成才能开始下一批：先结束的请求留下空槽，新请求只能等待。Continuous batching（iteration-level scheduling）在**每一步**重新组 batch：结束的请求立刻离开，新请求立刻加入。[Orca][orca] 同时提出了 selective batching：linear 层跨请求批处理，attention 按请求分别计算。
- **收益**：$b(t)$ 始终保持在高位，memory-bound 的 decode 吞吐近似与 $b$ 成正比（B3）；新请求不必等待整批结束，排队时间下降（B1）。
- **代价**：每步都要调度，增加 $T_{ovh}$；要求 kernel 支持不规则输入（Sequence Packing）与动态内存（PagedAttention）；新请求的 prefill 与正在进行的 decode 混在同一步里，引入了干扰（B7），这是 Chunked Prefill 要解决的问题（见 3.3）。
- **适用**：普遍适用，已是事实标准。

### 5.2 共享资源

为每个模型单独预留峰值容量是最常见的浪费。共享提高了利用率（统计复用），代价是 T9 中的干扰与隔离问题。

#### Multi-LoRA Serving

Amortize · $W$（基础权重） · B10、B4 · Router、Scheduler、Weight Manager、Executor、GPU Workers

- **机制**：大量 LoRA 微调模型共享同一个基础模型。基础权重只加载一份，adapter（秩为 $r$ 的小矩阵）按需加载到显存中；[S-LoRA][slora] 把 adapter 与 KV 放在统一的分页内存池中管理；[Punica][punica] 提供 SGMV 等 kernel，让同一个 batch 中的不同请求使用不同的 adapter。Router 优先把请求送到已经加载了对应 adapter 的 replica。
- **收益**：一份基础模型可以服务成千上万个微调模型，避免为每个模型单独部署、并分别预留峰值容量（T9 中"共享"一侧的收益）。
- **代价**：冷门 adapter 第一次被请求时需要加载，增加 TTFT；LoRA 的计算是低算术强度的小 GEMM，batch 中 adapter 越多越分散；adapter 与 KV 争用显存。
- **适用**：多租户微调平台，adapter 数量多、单个 adapter 流量小。

#### Multi-model Placement

Amortize · 峰值余量 · B10、B11 · Cluster Manager

- **机制**：一个集群需要服务多个模型时，可以把多个模型放在同一组 GPU 上，利用各模型流量峰值不同时出现的特点做统计复用。[AlpaServe][alpaserve] 发现，即使单个模型放得下一张卡，用模型并行把多个模型分散到更多卡上，也能更好地吸收突发流量。
- **收益**：减少为每个模型单独预留峰值容量带来的浪费。
- **代价**：模型之间的干扰（T9）；显存在多个模型之间分配。
- **适用**：模型数多、单个模型流量小且突发的平台。

### 5.3 选择资源

调整资源意味着直接花钱，但"花在哪里"同样有讲究：不同的瓶颈需要不同形状的资源。

#### SLO-aware Capacity Planning

Provision · 资源配置 · 所有 · Cluster Manager

- **机制**：先离线 profiling 得到各种配置下的性能模型（例如 $T_{step}$ 随 $b$、$n_p$、$\sum c_i$ 的变化曲线），再结合负载模型，搜索满足 SLO 且成本最低的配置：replica 数、GPU 型号、并行方式、P:D 比例。[DistServe][distserve] 的放置搜索与 [Dynamo Planner][dynamo-planner] 都属于这一类。
- **收益**：这是"直接求解主文 Level 0 中的目标函数"的做法，其他技术都只是局部改善。
- **代价**：性能模型与负载模型都可能不准；负载变化后需要重新规划。
- **适用**：容量规划、上线前的部署选型。

#### Choosing the Shape of Resources

Provision · $C$、$B_{mem}$、$M$、$B_{net}$ · B2、B3、B4、B5 · Cluster Manager

按 Step Time 与 Memory Capacity 两个关系选择资源形状：

- **B3 主导**（decode、TPOT）：看 $B_{mem}$，以及每美元的带宽。
- **B4 主导**（长上下文、大模型）：看显存容量，例如选择 141 GB 的 H200 而不是 80 GB 的 H100，可能直接改变是否需要多卡、需要多大的 TP。
- **B2 主导**（prefill、TTFT）：看算力，以及是否支持 FP8 / FP4。
- **B5 主导**（大 TP、大 EP、P/D）：看互联。机柜级的大 NVLink 域让 wide EP 可以完全在 NVLink 内完成。
- **B9 + 容量**（前缀复用）：便宜的 DRAM / SSD 层级可能比更多 GPU 更划算，因为它扩大的是缓存容量（Tier 算子）。

## 6. Supply：让资源在需要时可用

在一次扩容中，从提出目标副本数 $N_{target}$ 到新副本可接收请求需要 $T_{scale}$ 秒。把这段时延近似为常数，到时刻 $t$，还要从预计已启动的副本中扣掉因故障仍不可用的 $N_{failed}(t)$ 个副本。

$$
\begin{aligned}
N_{ready}(t) &\approx N_{target}(t-T_{scale}) - N_{failed}(t),\\
\mu_{eff}(t) &\approx N_{ready}(t)\,\mu_{replica}.
\end{aligned}
$$

若各副本在当前 workload 下有相同的单副本服务率 $\mu_{replica}$（请求/s），乘以就绪数就得到集群有效服务率。需求突增时，缩短 $T_{scale}$ 能更快补足服务能力。发生故障时，检测与恢复影响的是有多少副本不可用，以及这段时间持续多久。

### 6.1 跟上需求

#### Reactive / Predictive Autoscaling

Provision / Speculate · $N_{ready}$ · B11、B1 · Cluster Manager

- **机制**：
  - **Reactive**：根据观测指标扩缩容。对 LLM 来说，GPU 利用率是一个误导性的指标（memory-bound 时利用率可能不高，但已经无法接收更多请求），应该使用队列长度、KV 使用率、TTFT 分位数、SLO attainment 等信号。
  - **Predictive**：根据历史规律（日周期、周周期）预测 $\lambda(t)$，提前 $T_{scale}$ 扩容。
- **收益**：使 $N_{ready}(t)$ 跟随 $\lambda(t)$，在满足 SLO 的同时避免为峰值长期预留资源（T6）。
- **代价**：Reactive 永远滞后 $T_{scale}$，突发时会有一段违约窗口；Predictive 预测错误时，要么浪费，要么违约；两者都需要防止振荡（冷却时间、滞回）。
- **适用**：流量有明显规律或可以容忍短暂违约的服务。$T_{scale}$ 越短，Reactive 越可行，这正是下面几项技术的意义。

#### Warm Pools

Provision · $T_{scale}$ · B11 · Cluster Manager

- **机制**：预先准备一些已经完成初始化的实例：机器已申请、镜像已拉取、权重已在内存甚至显存中、CUDA Graph 已捕获。需要扩容时，它们可以在秒级就绪。一种更省资源的形式是让实例"休眠"：把权重卸载到 CPU 内存并释放 KV 空间，唤醒时只需把权重搬回来。
- **收益**：$T_{scale}$ 从分钟级降到秒级。
- **代价**：闲置资源本身就是成本（T6）。
- **适用**：突发流量频繁、扩容延迟直接导致违约的服务。

#### Fast Model Loading / Checkpoint Caching

Relocate + Eliminate · $T_{scale}$ · B11 · Cluster Manager、Weight Manager、Checkpoint Store

- **机制**：缩短冷启动中最耗时的几步：
  - 使用加载友好的 checkpoint 格式，支持直接、并行、流水地加载到 GPU；
  - 在本地 SSD / DRAM 中缓存 checkpoint，并让调度器优先把实例放到已经有缓存的节点上（[ServerlessLLM][serverlessllm]）；
  - 从已经运行的实例上通过 NVLink / RDMA 直接复制权重，而不是从存储读取（[BlitzScale][blitzscale]）；
  - 复用编译缓存与 CUDA Graph，避免每次启动都重新编译。
- **收益**：$T_{scale}$ 降低，使 Reactive Autoscaling 变得可行；也缩短故障恢复时间。
- **代价**：本地缓存占用存储；从运行中的实例复制权重会占用它的网络带宽。
- **适用**：Serverless、多模型平台、频繁扩缩容的场景。

#### Graceful Shutdown

Recover · 计划内下线 · B11 · Cluster Manager、Discovery、Router

- **机制**：缩容或升级时，先从 Discovery 中注销（或把 readiness 设为 false），让 Router 不再发来新请求；然后等待正在执行的请求完成（drain），或者把它们迁移出去；最后关闭实例。对于超过等待时限的长请求，需要决定迁移还是中断。
- **收益**：缩容和升级不会中断用户请求。
- **代价**：排空期间实例仍在计费；长生成请求可能拖慢缩容。
- **适用**：所有需要扩缩容或滚动升级的服务。

### 6.2 应对故障

#### Readiness Probes

Recover · $N_{failed}$ 的检测 · B11 · Discovery、Engine

- **机制**：区分 liveness（进程还活着）与 readiness（模型已加载、预热已完成、可以按 SLO 接单）。正在加载模型的实例可以持续心跳，但保持未就绪状态，不会被 Router 选中。过载时，也可以通过把 readiness 设为 false 主动卸载流量。
- **收益**：避免把请求送到无法服务的实例，造成超时。
- **代价**：探测频率与准确性之间的权衡；readiness 的定义需要反映真实能力，否则仍会出现"就绪但服务不了"。

#### Leases

Recover · $N_{failed}$ 的检测 · B11 · Discovery

- **机制**：实例注册时获得一个有 TTL 的租约，通过心跳续租。实例崩溃后不需要显式注销，租约过期后自动退出可用集合。
- **收益**：自动处理异常退出。
- **代价**：TTL 的权衡：TTL 短，故障检测快，但网络抖动或长时间停顿会造成误判；TTL 长，误判少，但故障实例会在更长时间内"黑洞"请求。

#### List/Watch

Recover · 状态的传播延迟 · B11、B10 · Discovery、Router、Cluster Manager

- **机制**：消费者先获取一次全量快照，再订阅后续的增量变化，而不是周期性轮询。
- **收益**：成员变化（新实例就绪、旧实例失效）可以很快传到 Router，减少"路由到已经失效的实例"或"新实例迟迟没有流量"。
- **代价**：大量订阅连接的扩展性；错过事件后需要重新同步（基于版本号）。

#### Stateful Recovery

Recover · 丢失的工作 · B11 · Cluster Manager、Router、Scheduler、KV Manager、GPU Workers

- **机制**：一个关键事实是：**生成的状态完全由 token 决定**。请求的全部状态 = prompt + 已生成的 token + 采样参数与随机数状态，KV 只是可以重算的缓存。因此恢复的基本做法是：把 prompt 与已输出的 token 一起作为新的输入，在另一个 replica 上重新 prefill，然后继续生成，并从上一次输出的位置衔接流式输出，避免重复。保存或复制 KV 只是加速恢复的一种选择（T3）。对于 spot 实例这类有预警的回收，[SpotServe][spotserve] 利用宽限期迁移状态，并根据剩余资源重新选择并行配置。
- **收益**：故障对用户透明，长生成与 agent 任务不必从头开始。
- **代价**：重算需要时间；保存 KV replica 需要存储与带宽；客户端协议需要支持断点续传。
- **适用**：长生成、agent 任务、使用 spot 实例的部署。

#### Large-group Fault Tolerance

Recover · 故障影响范围 · B11 · Cluster Manager、GPU Workers

- **机制**：TP / EP 组越大，任何一张卡的故障都会让整个 replica 不可用，故障的影响范围与组的大小成正比。相应的做法包括：通信库的超时与看门狗，检测 collective 的挂起；监控 GPU 的硬件错误并提前隔离；支持在缺少部分 rank 时重新分配专家、继续服务的弹性 EP。
- **收益**：降低大规模部署的故障影响范围与恢复时间。
- **代价**：冗余与复杂度。
- **适用**：wide EP 等大规模部署。

## 7. Technique Index

最后，把所有技术汇总成一张索引表。"小节"一列是它在本文中的位置，"Case"一列对应主文 Level 3 中主要用到它的案例。

| Technique                                                 | 小节 | 算子 · 作用的项                             | 瓶颈              | Case            |
| --------------------------------------------------------- | ---- | ------------------------------------------- | ----------------- | --------------- |
| Weight / Activation Quantization                          | 1.1  | Approximate · $W$、compute 项               | B3、B4、B2        | 3.6             |
| Model-native Efficiency: GQA / MLA / MoE / Sliding Window | 1.1  | 模型设计 · $s_{kv}$、$P_{act}$              | B3、B4            | 3.3、3.8        |
| Attention Kernel Optimization                             | 1.1  | Eliminate · attention 的 $\eta_c$、$\eta_m$ | B2、B3            | 3.3、3.4、3.5   |
| Kernel Fusion                                             | 1.1  | Eliminate · memory 项、$T_{ovh}$            | B3、B6            | 3.5             |
| Sequence Packing                                          | 1.1  | Eliminate · compute 项                      | B2                | 3.2             |
| Tensor Parallelism (TP)                                   | 1.2  | Partition · $W/d_{TP}$                      | B3、B4            | 3.7、3.8        |
| Pipeline Parallelism (PP)                                 | 1.2  | Partition · $W/p$（容量）                   | B4                | 3.8             |
| Expert Parallelism (EP)                                   | 1.2  | Partition · 每专家 batch、$W/e$             | B4、B3            | 3.8             |
| Sequence / Context Parallelism (SP, CP)                   | 1.2  | Partition · 长 prefill 的 compute 项        | B2、B4            | —               |
| Data Parallelism (DP)                                     | 1.2  | Partition · $\mu_{eff}$（service rate）     | B1                | 3.8             |
| Expert Load Balancing (EPLB)                              | 1.2  | Relocate · 各 rank 的负载                   | B10               | 3.8             |
| Attention–FFN Disaggregation                              | 1.2  | Specialize · compute / memory 项            | B3、B5            | 3.8             |
| Collective Communication Optimization                     | 1.3  | Specialize · $T_{comm}$                     | B5                | 3.8             |
| Compute–Communication Overlap                             | 1.3  | Overlap · $T_{comm}$                        | B5                | 3.8             |
| Topology-aware / Heterogeneity-aware Placement            | 1.3  | Relocate · $T_{comm}$、$T_{xfer}$           | B5、B10           | 3.8、3.9        |
| CUDA Graphs                                               | 1.4  | Amortize · $T_{ovh}$                        | B6                | 3.5             |
| Graph Compilation / Shape Specialization                  | 1.4  | Specialize · $T_{ovh}$、memory 项           | B6、B3            | 3.5             |
| Asynchronous Execution / CPU–GPU Overlap                  | 1.4  | Overlap · $T_{ovh}$                         | B6                | 3.5             |
| Low-overhead Worker Dispatch                              | 1.4  | Eliminate · $T_{ovh}$                       | B6                | 3.5             |
| IPC Optimization                                          | 1.4  | Overlap · $T_{ovh}$、$T_{fe}$               | B6                | 3.5             |
| Batch Tokenization                                        | 1.4  | Amortize · $T_{fe}$                         | B6                | 3.1             |
| Incremental Detokenization                                | 1.4  | Eliminate · $T_{fe}$                        | B6                | 3.1             |
| Efficient Structured Decoding                             | 1.4  | Overlap · $T_{ovh}$                         | B6                | 3.1、3.5        |
| PagedAttention / Paged KV Management                      | 2.1  | Eliminate · $\eta_{cap}$                    | B4                | 3.3             |
| KV Cache Quantization                                     | 2.2  | Approximate · $s_{kv}$                      | B4、B3            | 3.3、3.6        |
| Approximate KV Compression / Sparsification               | 2.2  | Approximate · 有效上下文长度                | B4、B3            | 3.3、3.6        |
| Hierarchical KV Caching / KV Offloading / Tiered Caching  | 2.3  | Tier · 非活跃状态的容量、$L_{hit}$          | B4、B9            | 3.3、3.4        |
| Weight Offloading / Prefetching                           | 2.3  | Tier · $W$ 的驻留                           | B4（可行性）      | 3.6             |
| Preemption                                                | 2.4  | Reorder · $b$（乐观接收）                   | B4                | 3.3、3.10       |
| Prefix Caching                                            | 3.1  | Eliminate · $L_{hit}$                       | B2、B9            | 3.4             |
| Non-prefix KV Reuse                                       | 3.1  | Approximate · $L_{hit}$                     | B9                | 3.4             |
| Cache-aware Scheduling                                    | 3.1  | Reorder · $L_{hit}$                         | B9                | 3.4             |
| Cache-aware Routing                                       | 3.1  | Relocate · $L_{hit}$                        | B9（与 B10 权衡） | 3.4             |
| Shared KV Store                                           | 3.1  | Tier · $L_{hit}$（集群范围）                | B9、B4            | 3.4、3.9        |
| KV Prefetching                                            | 3.1  | Speculate · 载入时间                        | B4、B9            | 3.4             |
| Response / Semantic Caching                               | 3.1  | Eliminate · 整个请求                        | B9                | 3.4             |
| Prompt Compression                                        | 3.1  | Approximate · $L_{in}$                      | B2、B4            | 3.6             |
| Speculative Decoding                                      | 3.2  | Speculate · $\tau$                          | B8、B3            | 3.7             |
| Jump-forward Decoding                                     | 3.2  | Eliminate · 串行步数                        | B8                | 3.1、3.7        |
| Chunked Prefill / Mixed Prefill–Decode Batching           | 3.3  | Partition · $n_p$                           | B7                | 3.2             |
| Adaptive Token Budgeting                                  | 3.3  | Partition · $n_p$（动态）                   | B7、B1            | 3.2             |
| Prefill/Decode Disaggregation                             | 3.3  | Specialize · co-batched work                | B7                | 3.9             |
| KV Transfer                                               | 3.4  | Relocate · $T_{xfer}$                       | B5                | 3.9             |
| Topology-aware Transfer                                   | 3.4  | Relocate · $T_{xfer}$                       | B5                | 3.9             |
| Multi-NIC Bandwidth Aggregation                           | 3.4  | Partition · $T_{xfer}$                      | B5                | 3.9             |
| Token Streaming                                           | 3.5  | Overlap · 输出传递                          | TTFT（感知时延）  | 3.1             |
| Admission Control                                         | 4.1  | Shape · $\lambda$                           | B1、B11           | 3.1、3.11       |
| Backpressure                                              | 4.1  | Shape · $\lambda$（逐级传递）               | B1                | 3.1             |
| Request Cancellation                                      | 4.1  | Eliminate · 无效工作                        | B9、B4            | 3.1             |
| Priority / Length / SLO-aware Scheduling                  | 4.2  | Reorder · $T_{queue}$ 的分配                | B1、B7            | 3.2、3.10       |
| Token-based Fair Scheduling                               | 4.2  | Reorder · 租户间的 $T_{queue}$              | B7                | 3.10            |
| Program-level Scheduling for Agents                       | 4.2  | Reorder · 程序级的 $T_{queue}$              | B1、B9            | 3.4             |
| Load-aware Routing                                        | 4.3  | Relocate · $\rho_j$                         | B10、B1           | 3.4、3.8        |
| Heterogeneity-aware Routing                               | 4.3  | Relocate · $\rho_j$、单位成本               | B10               | 3.8、3.10       |
| Live Request Migration / Runtime Rescheduling             | 4.3  | Relocate · $\rho_j$                         | B10、B11          | 3.4、3.11、3.12 |
| Continuous Batching                                       | 5.1  | Amortize · $b$                              | B1、B3            | 3.2             |
| Multi-LoRA Serving                                        | 5.2  | Amortize · $W$（基础权重）                  | B10、B4           | 3.10            |
| Multi-model Placement                                     | 5.2  | Amortize · 峰值余量                         | B10、B11          | 3.10            |
| SLO-aware Capacity Planning                               | 5.3  | Provision · 资源配置                        | 所有              | 3.9、3.11       |
| Choosing the Shape of Resources                           | 5.3  | Provision · $C$、$B_{mem}$、$M$、$B_{net}$  | B2、B3、B4、B5    | 3.6、3.8        |
| Reactive / Predictive Autoscaling                         | 6.1  | Provision / Speculate · $N_{ready}$         | B11、B1           | 3.11            |
| Warm Pools                                                | 6.1  | Provision · $T_{scale}$                     | B11               | 3.11            |
| Fast Model Loading / Checkpoint Caching                   | 6.1  | Relocate + Eliminate · $T_{scale}$          | B11               | 3.11、3.12      |
| Graceful Shutdown                                         | 6.1  | Recover · 计划内下线                        | B11               | 3.11、3.12      |
| Readiness Probes                                          | 6.2  | Recover · $N_{failed}$ 的检测               | B11               | 3.12            |
| Leases                                                    | 6.2  | Recover · $N_{failed}$ 的检测               | B11               | 3.12            |
| List/Watch                                                | 6.2  | Recover · 状态的传播延迟                    | B11、B10          | 3.12            |
| Stateful Recovery                                         | 6.2  | Recover · 丢失的工作                        | B11               | 3.12            |
| Large-group Fault Tolerance                               | 6.2  | Recover · 故障影响范围                      | B11               | 3.12            |

## 8. Recent Directions (2025–2026)

上面的技术大多在 2023–2024 年就已经成形。最近一两年的新进展同样可以放进"算子 × 项"这张网格里，下表是一些代表性的方向。由于其中不少工作较新，这里只概括机制，不引用它们报告的具体加速比。

| 方向                           | 代表工作                                                          | 算子 · 作用的项                                            | 机制                                                                                |
| ------------------------------ | ----------------------------------------------------------------- | ---------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| 训练时学会的稀疏 attention     | [DSA][dsa]、[NSA][nsa]                                            | Approximate · attention 的 compute / memory 项（模型原生） | 轻量的 indexer 为每个 query 选出 top-k 个 token，只对它们做 attention               |
| 混合 linear attention 模型     | [Kimi Linear][kimi-linear]                                        | 模型设计 · $s_{kv}$                                        | 大部分层使用状态大小恒定的 linear attention，少数层保留 full attention              |
| 混合模型的内存与前缀缓存       | [Jenga][jenga]、[Marconi][marconi]                                | Eliminate · $\eta_{cap}$、$L_{hit}$                        | 统一管理不同层的 KV 与 SSM 状态；为循环状态设计准入与淘汰策略                       |
| 无模型的推测                   | [SuffixDecoding][suffixdecoding]、[Lookahead Decoding][lookahead] | Speculate · $\tau$                                         | 用后缀树或 n-gram 池从历史输出中生成候选，特别适合 agent 的重复循环                 |
| 特征层面 / 并行的 drafter      | [EAGLE-3][eagle3]、[DFlash][dflash]                               | Speculate · $\tau$                                         | drafter 融合多层特征直接预测；或用 block diffusion 一次并行生成整段候选             |
| Megakernel                     | [Mirage Persistent Kernel][mpk]                                   | Overlap · $T_{ovh}$                                        | 把整个模型编译成一个常驻 kernel，在 SM 级别调度任务，消除 launch 与算子间的空隙     |
| 混合 batch 的 attention kernel | [POD-Attention][pod-attention]                                    | Overlap · compute 与 memory 项                             | 同一个 kernel 中同时执行 prefill 与 decode 的 attention，同时利用算力与带宽         |
| GPU 内的 P/D 分离              | [semi-PD][semi-pd]                                                | Specialize · co-batched work                               | 按 SM 划分 prefill 与 decode，共享权重与 KV，不需要传输                             |
| 多模态的三段分离               | [EPD Disaggregation][epd]                                         | Specialize · co-batched work                               | 把视觉编码器从 prefill / decode 中再拆出来，单独扩缩容                              |
| 按层切换并行方式               | [Helix Parallelism][helix-parallelism]                            | Partition · 长上下文的 memory 项                           | attention 部分沿 KV 维度并行（超长上下文），FFN 部分用 TP / EP，同一组 GPU 逐层切换 |
| KV 传输的 I/O 效率             | [Strata][strata]、[CacheGen][cachegen]                            | Eliminate / Approximate · $T_{xfer}$                       | 解耦 GPU 与主机上的 KV layout 以保持大块传输；把 KV 编码压缩后再在网络上传输        |
| Agent 的 KV 保留               | [Continuum][continuum]、[KVFlow][kvflow]                          | Reorder + Tier · $L_{hit}$                                 | 工具调用期间按 TTL 保留 KV；根据 workflow 结构做淘汰与预取                          |
| 程序级调度                     | [Parrot][parrot]、[Autellix][autellix]                            | Reorder · 程序级的 $T_{queue}$                             | 暴露应用的调用 DAG，按程序而不是按单次调用调度                                      |
| 长度预测调度                   | [Learning to Rank][ltr-scheduling]                                | Reorder · $T_{queue}$ 的分配                               | 用小模型预测输出长度的相对排序，近似 SJF                                            |
| Token 粒度的模型切换           | [Aegaeon][aegaeon]、[Prism][prism]                                | Amortize · 峰值余量                                        | 在 token 粒度上抢占与切换模型；虚拟显存让共置模型弹性地交换权重与 KV 空间           |
| 执行中加载                     | [BlitzScale][blitzscale]、[λScale][lambdascale]                   | Overlap · $T_{scale}$                                      | 权重通过 GPU 网络组播，新实例在加载完成前就开始按层服务                             |
| 弹性 / 容错 EP                 | [vLLM Elastic EP][vllm-elastic-ep]、[EEP][eep]                    | Provision / Recover · $N_{ready}$                          | 运行中调整 EP 规模；部分 rank 故障时修复专家覆盖并继续服务                          |
| 基于 token 速率的扩缩容        | [TokenScale][tokenscale]                                          | Provision · $N_{ready}$                                    | 用各阶段的 token 处理速率而不是请求数作为扩缩容信号                                 |
| 强弱模型路由                   | [RouteLLM][routellm]                                              | Approximate · $P_{act}$                                    | 训练一个路由器，把简单请求送到小模型                                                |

用主文 Level 1 的框架读这些趋势，可以看到几条清晰的主线：

- **模型设计正在吸收越来越多的 serving 成本。** MLA、DSA、混合 linear attention 都是在模型设计阶段直接缩小 $s_{kv}$ 与 attention 的读取量，也就是从源头缓解 B3 与 B4。系统侧的代价是：KV 的形状越来越不规整，内存管理（Jenga、Marconi）与 kernel（FlashMLA）都要随之重新设计。
- **Specialize 算子被切得越来越细**：从 P/D，到 attention / FFN，再到编码器、SM 级别的划分。每切一次都消除一类干扰，但 T7（比例失调、灵活性下降）的代价也同步上升，于是又需要弹性的 Supply（动态调整比例、角色切换）来补偿。
- **KV 正在成为一种分层的、在网络中流动的数据对象。** 主文 1.5 节的 $T_{recompute}/T_{load}$ 比值决定了这一切是否值得；而模型侧 $s_{kv}$ 的持续缩小，正在让比值进一步偏向"载入"。
- **Agent 改变的是 Workload**：调用之间有工具调用的间隔，调用之间强相关，完成时间比单次时延更重要。于是调度的单位从"请求"变成了"程序"，T3 也多了时间维度（工具调用期间保留还是丢弃 KV）。

[aegaeon]: https://ennanzhai.github.io/pub/sosp25-aegaeon.pdf
[alpaserve]: https://arxiv.org/abs/2302.11665
[andes]: https://arxiv.org/abs/2404.16283
[autellix]: https://arxiv.org/abs/2502.13965
[awq]: https://arxiv.org/abs/2306.00978
[blitzscale]: https://www.usenix.org/conference/osdi25/presentation/zhang-dingyan
[cacheblend]: https://arxiv.org/abs/2405.16444
[cachedattention]: https://www.usenix.org/conference/atc24/presentation/gao-bin-cost
[cachegen]: https://arxiv.org/abs/2310.07240
[cascade-attention]: https://flashinfer.ai/2024/02/02/cascade-inference.html
[continuum]: https://arxiv.org/abs/2511.02230
[deepep]: https://github.com/deepseek-ai/DeepEP
[deepseek-v2]: https://arxiv.org/abs/2405.04434
[deepseek-v3]: https://arxiv.org/abs/2412.19437
[dflash]: https://arxiv.org/abs/2602.06036
[distserve]: https://arxiv.org/abs/2401.09670
[dsa]: https://arxiv.org/abs/2512.02556
[duoattention]: https://arxiv.org/abs/2410.10819
[dynamo-planner]: https://docs.dynamo.nvidia.com/dynamo/knowledge-base/modular-components/planner/overview
[dynamo-router]: https://docs.nvidia.com/dynamo/components/router
[eagle]: https://arxiv.org/abs/2401.15077
[eagle3]: https://arxiv.org/abs/2503.01840
[eep]: https://arxiv.org/abs/2605.10670
[epd]: https://arxiv.org/abs/2501.05460
[eplb]: https://github.com/deepseek-ai/EPLB
[fastserve]: https://arxiv.org/abs/2305.05920
[flash-decoding]: https://pytorch.org/blog/flash-decoding/
[flashattention]: https://arxiv.org/abs/2205.14135
[flashattention3]: https://arxiv.org/abs/2407.08608
[flashinfer]: https://arxiv.org/abs/2501.01005
[flashmla]: https://github.com/deepseek-ai/FlashMLA
[flexgen]: https://arxiv.org/abs/2303.06865
[gptcache]: https://github.com/zilliztech/gptcache
[gptq]: https://arxiv.org/abs/2210.17323
[h2o]: https://arxiv.org/abs/2306.14048
[helix-parallelism]: https://arxiv.org/abs/2507.07120
[jenga]: https://arxiv.org/abs/2503.18292
[kimi-linear]: https://arxiv.org/abs/2510.26692
[kivi]: https://arxiv.org/abs/2402.02750
[kvflow]: https://arxiv.org/abs/2507.07400
[lambdascale]: https://arxiv.org/abs/2502.09922
[llmlingua]: https://arxiv.org/abs/2310.05736
[llumnix]: https://www.usenix.org/conference/osdi24/presentation/sun-biao
[lmcache]: https://arxiv.org/abs/2510.09665
[lookahead]: https://arxiv.org/abs/2402.02057
[loongserve]: https://doi.org/10.1145/3694715.3695948
[ltr-scheduling]: https://arxiv.org/abs/2408.15792
[marconi]: https://arxiv.org/abs/2411.19379
[medusa]: https://arxiv.org/abs/2401.10774
[megascale-infer]: https://arxiv.org/abs/2504.02263
[megatron-cp]: https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html
[melange]: https://arxiv.org/abs/2404.14527
[mooncake]: https://arxiv.org/abs/2407.00079
[mooncake-transfer]: https://kvcache-ai.github.io/Mooncake/design/transfer-engine/index.html
[mpk]: https://arxiv.org/abs/2512.22219
[nanoflow]: https://arxiv.org/abs/2408.12757
[nixl]: https://github.com/ai-dynamo/nixl
[nsa]: https://arxiv.org/abs/2502.11089
[orca]: https://www.usenix.org/system/files/osdi22-yu.pdf
[paged-attention-paper]: https://arxiv.org/abs/2309.06180
[parrot]: https://www.usenix.org/conference/osdi24/presentation/lin-chaofan
[pod-attention]: https://arxiv.org/abs/2410.18038
[preble]: https://arxiv.org/abs/2407.00023
[prism]: https://arxiv.org/abs/2505.04021
[punica]: https://arxiv.org/abs/2310.18547
[qserve]: https://arxiv.org/abs/2405.04532
[quest]: https://arxiv.org/abs/2406.10774
[routellm]: https://openreview.net/forum?id=8sSqNntaMr
[sarathi]: https://www.usenix.org/conference/osdi24/presentation/agrawal
[semi-pd]: https://arxiv.org/abs/2504.19867
[serverlessllm]: https://www.usenix.org/conference/osdi24/presentation/fu
[sglang-overlap]: https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/
[sglang-paper]: https://arxiv.org/abs/2312.07104
[sglang-scheduling]: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_policy.py
[slora]: https://arxiv.org/abs/2311.03285
[smoothquant]: https://arxiv.org/abs/2211.10438
[snapkv]: https://arxiv.org/abs/2404.14469
[spec-leviathan]: https://arxiv.org/abs/2211.17192
[specinfer]: https://arxiv.org/abs/2305.09781
[splitwise]: https://arxiv.org/abs/2311.18677
[spotserve]: https://arxiv.org/abs/2311.15566
[strata]: https://arxiv.org/abs/2508.18572
[streamingllm]: https://arxiv.org/abs/2309.17453
[suffixdecoding]: https://arxiv.org/abs/2411.04975
[tokenscale]: https://arxiv.org/abs/2512.03416
[trt-kv-cache]: https://nvidia.github.io/TensorRT-LLM/features/kvcache.html
[vattention]: https://doi.org/10.1145/3669940.3707256
[vllm-architecture]: https://docs.vllm.ai/en/latest/design/arch_overview/
[vllm-compilation]: https://docs.vllm.ai/en/latest/design/torch_compile/
[vllm-dbo]: https://docs.vllm.ai/en/latest/design/dbo/
[vllm-ep]: https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/
[vllm-elastic-ep]: https://vllm.ai/blog/2026-05-14-elastic-expert-parallelism
[vtc]: https://arxiv.org/abs/2401.00588
[xgrammar]: https://xgrammar.mlc.ai/docs/latest/using_xgrammar/engine_integration.html
