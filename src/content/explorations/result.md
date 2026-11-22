---
title: "Optimizing LLM Inference Systems"
description: "A problem-driven view of the LLM Inference Systems."
published: 2026-11-22
draft: true
tags: ["llm", "inference-system"]
lang: zh-CN
---

<!--
result.md：optimizing-llm-inference-systems.md 的完整笔记草稿（可直接替换原文正文，frontmatter 保持不变）。
说明：
1. Level 3 的 12 个问题根据原表"Level 5"一列的 5.1–5.12 重建，并保留了原稿列出的 8 个 Cases，对应关系见 Level 3 开头的表格。
2. 文中的数字均为基于 roofline 的量级估算，用于说明方向，不是实测结果。
3. Level 2 的技术目录已拆分到 inference-systems-optimization-technique-landscape.md。
-->

作为 [前一篇文章](./understanding-llm-inference-systems.md) 的姊妹篇，我们会在本文中，从 problem-driven 的视角梳理和分析 Inference Systems 中的常见优化技术。

按 component 罗列优化技术（即原稿中的两张大表）有两个根本问题：

1. **问题空间无限**：Workload × Model × Hardware × SLO 的组合是连续且无界的。按"场景"枚举问题，永远列不完。
2. **不具备迁移性**：列表只告诉我们"有什么技术"，却不告诉我们"它为什么有效、什么时候有效、代价落在哪里"。遇到一个新问题时，我们无法从已有技术中推出思路。

本文换一个角度：**不枚举问题，而是枚举问题能够通过的"通道"**。

无论场景多么复杂，Metrics 都只由少数几个物理关系决定：一步要多久、一步能装下多少请求、请求要排多久的队、此刻有多少 replica 可用。这些关系中的"项"是有限的。于是：

- 任何具体问题，都是某一项成为了 binding constraint（**有限的瓶颈分类**）；
- 任何优化技术，都是对某一项施加的某种变换（**有限的算子集合**）；
- 任何副作用，都来自不同的项共享同一些量（**有限的基本矛盾**）。

遇到新问题时的套路就变成了：测量 → 定位主导项 → 追溯决定它的量 → 选择算子 → 检查副作用 → 在真实负载下评估。

本文的结构如下：

- Level 0: Black Box —— 把"优化"形式化，定义什么是一个"问题"。
- Level 1: Problem Space —— 打开黑盒，用六个物理关系写出 $\text{Metrics}=F(\cdot)$，推导瓶颈分类、通用算子与基本矛盾。
- Level 2: Technique Landscape —— 按技术作用的项逐项剖析，单独成文。
- Level 3: Problem-driven Analysis —— 用同一套流程分析 12 个典型问题。

## Level 0: Black Box

我们沿用前文的 Black Box 视角：Inference System 接收 Workload、Model、Resources，在 SLO 的指导下产生 Responses 与 Metrics。

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart TB
    W[Workload] -->|Requests| I[Inference System]
    M[Model] -->|Weights / config| I
    R[Resources] -->|Capacity| I
    S[SLO] -.->|Guides policy| I

    I -->|Generated tokens| O[Responses]
    I -->|Telemetry| P[Metrics]
    P -->|Measured values| G[SLO Attainment]
    S -->|Targets| G
    O -.->|Output distribution| Q[Quality]
```

### 0.1 Metrics

对单条请求 $r$（到达时刻 $t_a$，首 token 时刻 $t_1$，末 token 时刻 $t_n$，输出长度 $L_{out}$）：

- **TTFT** (Time To First Token)：$t_1 - t_a$。交互式应用中用户"等多久才看到反应"。
- **TPOT** (Time Per Output Token)：$(t_n - t_1)/(L_{out}-1)$，即平均出字间隔。与之相关的 **ITL** (Inter-Token Latency) 是逐 token 的间隔，它的尾部决定流式输出是否"卡顿"。
- **E2E Latency**：$\text{TTFT} + (L_{out}-1)\cdot\text{TPOT}$。非流式、或 agent 调用中更重要。
- **Throughput**：系统每秒产出的 token 数或完成的请求数。
- **Goodput**：每秒完成的、**满足 SLO** 的请求数。它把吞吐与时延统一到一个数里：只追求吞吐会把时延推爆，Goodput 不会奖励这种做法。[DistServe][distserve]
- **Cost**：$/1M tokens，即资源价格 × 资源占用时间 ÷ 产出 token 数。
- **Reliability**：成功率、可用性、故障恢复时间。
- **Quality**：输出分布相对原模型的偏差。技术可以分为 lossless（不改变输出分布）与 lossy（改变输出分布）两类。

SLO 通常定义在分位数上，例如 P99 TTFT ≤ 2 s、P99 TPOT ≤ 50 ms。SLO Attainment 是统计窗口内满足 SLO 的请求比例。

### 0.2 Objective

沿用前文的两种形式：

- Resource-constrained Optimization:

$$
\begin{aligned}
\max\quad & \text{Goodput} \\
\text{s.t.}\quad
& \text{Cost} \le B, \\
& \Delta\text{Quality} \le \delta
\end{aligned}
$$

- Performance-constrained Optimization:

$$
\begin{aligned}
\min\quad & \text{Cost} \\
\text{s.t.}\quad
& \text{SLO Attainment} \ge 1-\epsilon, \\
& \Delta\text{Quality} \le \delta
\end{aligned}
$$

### 0.3 什么是一个"问题"

站在 Black Box 外面看，所有"问题"只有三种形态：

| 形态                   | 定义                                               | 例子                                                   |
| ---------------------- | -------------------------------------------------- | ------------------------------------------------------ |
| 违约 (Violation)       | 某个 SLO 没有满足，Attainment < 1 − ε              | 高峰期 P99 TTFT 超过 2 s；流式输出偶尔卡顿 1 s         |
| 浪费 (Inefficiency)    | SLO 满足了，但 Cost 过高 / 给定预算下 Goodput 过低 | GPU 利用率只有 20%；为了扛住峰值，平时闲置一半 replica |
| 不可行 (Infeasibility) | 约束无法同时满足                                   | 模型权重放不进显存；任何 batch 下 TPOT 都高于目标      |

这三种形态是有限的，但"为什么会违约 / 浪费 / 不可行"在 Black Box 层面是看不见的。要回答"为什么"，就必须打开黑盒，写出 Metrics 是怎样由有限个物理关系决定的。这正是 Level 1 的任务。

## Level 1: Problem Space

### 1.1 打开黑盒：F 由什么组成

Black Box 只告诉我们 Metrics 依赖于 Workload、Model、Resources 与系统本身，却没有说明**怎样**依赖。下面直接写出这种依赖：请求的时延、集群的吞吐与成本，都可以由六个近似的物理关系拼出来。

$$
\text{Metrics}=F\big(\ \underbrace{T_{step}}_{\text{Step Time}},\ \underbrace{b_{max}}_{\text{Memory Capacity}},\ \underbrace{T_{queue}}_{\text{Queueing}},\ \underbrace{N_{ready}(t)}_{\text{Supply}}\ \big)
$$

$F$ 本身由 **Request Latency** 与 **Throughput & Cost** 两组关系给出，它们把中间量组装成 Level 0 中的指标；$F$ 的四个输入则各自由一个模型决定。六个关系可以分成三层：

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 40 } }
---
flowchart TB
    WL[Workload]
    MD[Model]
    RS[Resources]

    subgraph Step["Step Layer"]
        ST[Step Time]
        MC[Memory Capacity]
    end

    subgraph Sys["System Layer"]
        Q[Queueing]
        S[Supply]
    end

    subgraph Out["Metrics Layer"]
        L[Request Latency]
        TC["Throughput & Cost"]
    end

    MD --> Step
    RS --> Step
    WL --> Sys
    RS --> Sys

    MC -->|"Concurrency b"| ST
    ST -->|"Service rate μ"| Q
    S -->|"Ready replicas"| Q
    ST -->|"T_step"| L
    Q -->|"T_queue"| L
    ST -->|"T_step"| TC
    MC -->|"Concurrency b"| TC
    S -->|"Replica time"| TC
    L --> M[Metrics]
    TC --> M
```

**Nodes:**

- Step Time：一个 Engine 执行一步要多久。它决定 TPOT，也决定 prefill 的耗时。
- Memory Capacity：一步最多能同时容纳多少条请求，即 concurrency $b$ 的上限。
- Queueing：请求在被服务之前要等多久。它主导高负载下的 TTFT。
- Supply：此刻有多少 replica 真正可用。
- Request Latency：把上面的量组装成 TTFT、TPOT 与 E2E。
- Throughput & Cost：把上面的量组装成 Throughput 与 Cost。

**Flows:**

- Concurrency b：Memory Capacity 给出 $b$ 的上限。$b$ 同时影响 Step Time（要读的 KV、要算的 token）和 Throughput & Cost（每步产出的 token）。
- Service rate μ：单个 replica 每秒能完成的请求数，由 Step Time 与 $b$ 决定，即 Queueing 模型中的服务速率。显存不足正是经由这条边变成排队的。
- Ready replicas：Supply 决定总的 service rate，它与到达率一起决定利用率 $\rho$。
- Replica time：成本按 replica 的占用时长计算。

Step Layer 描述**一个 Engine 的一步**，只与 Model、硬件以及这一步的 batch 有关；System Layer 描述**一段时间内的所有请求**，与 Workload 的到达过程、资源随时间的变化有关；Metrics Layer 把两者组装成最终的指标。

**记号：**

| 记号                                        | 含义                                                                                | 来源                                   |
| ------------------------------------------- | ----------------------------------------------------------------------------------- | -------------------------------------- |
| $\lambda(t)$、$c_a$                         | 到达率、到达的变异系数（突发度）                                                    | Workload                               |
| $L_{in}$、$L_{out}$、$c_s$                  | 输入长度、输出长度；服务时间的变异系数（长度分布越宽，$c_s$ 越大）                  | Workload                               |
| $L_{hit}$                                   | 命中缓存、无需计算的前缀长度                                                        | Workload 的前缀共享 + 系统的缓存与路由 |
| $P$、$P_{act}$                              | 参数量、每 token 激活的参数量（Dense 模型两者相等，MoE 中 $P_{act} \ll P$）         | Model                                  |
| $W = P \cdot b_w$                           | 权重字节数，$b_w$ 为每参数字节数                                                    | Model（精度）                          |
| $s_{kv}$                                    | 每 token 的 KV 字节数                                                               | Model（attention 形式、精度）          |
| $C$、$B_{mem}$、$M$、$B_{net}$              | 峰值算力、显存带宽、显存容量、互联带宽                                              | Resources                              |
| $b$、$n_p$、$c_i$                           | 一步中 decode 的请求数、prefill 的 token 数、请求 $i$ 的当前上下文长度              | 系统（调度）                           |
| $t$                                         | 单个 replica 内切分权重与 KV 的 GPU 数（如 TP 度）                                  | 系统（放置）                           |
| $\tau$                                      | 每步平均产出的 token 数。普通自回归 $\tau=1$，Speculative Decoding 中 $\tau>1$      | 系统（解码算法）                       |
| $\eta_c$、$\eta_m$、$\eta_{cap}$、$T_{ovh}$ | 算力利用率 (MFU)、带宽利用率 (MBU)、显存的有效利用率、非计算开销（调度、launch 等） | 系统（实现）                           |
| $N_{ready}(t)$、$T_{scale}$、$N_{failed}$   | 就绪 replica 数、扩容所需的时间、失效 replica 数                                    | Resources + 控制面                     |

每 token 的 KV 字节数为 $s_{kv} = 2 \cdot n_{layer} \cdot n_{kv\_head} \cdot d_{head} \cdot b_{kv}$。以 Llama-3-70B 为例，$n_{layer}=80$，$n_{kv\_head}=8$（GQA），$d_{head}=128$，BF16 下 $s_{kv} = 2\times80\times8\times128\times2\ \text{B} = 320\ \text{KiB/token}$。一条 8K 上下文的请求就要约 2.5 GiB 的 KV。

"来源"一列决定了改动一个量要付出什么代价：

- 调度、放置与实现决定的量（$b$、$n_p$、$t$、路由、$\eta_c$、$\eta_m$、$\eta_{cap}$、$T_{ovh}$）只改变"何时、何地、多快"，不改变输出（浮点运算顺序带来的微小非确定性除外）；
- 缓存与 Speculative Decoding 改变的是工作量（$L_{hit}$、$\tau$），但同样不改变输出分布；
- Model 的量（$W$、$s_{kv}$）在部署时只能有损地近似（量化、压缩），会改变 Quality；
- Resources 的量（$C$、$M$、$N$）要花钱；
- Workload 的量（$\lambda$、$L_{in}$）系统无法决定，只能整形（拒绝、限流、取消），代价落在用户身上。

1.4 中的代价阶梯就来自这里。

### 1.2 六个关系

下面依次给出这六个关系。它们都是近似的，但足以指导决策。

**Step Time：Roofline + Communication + Overhead**

$$
T_{step} \approx \max\Big(\underbrace{\frac{2P_{act}(b+n_p) + F_{attn}}{\eta_c\, C}}_{\text{compute}},\ \underbrace{\frac{W + s_{kv}\sum_i c_i}{\eta_m\, B_{mem}}}_{\text{memory}}\Big) + \underbrace{T_{comm}}_{\text{communication}} + \underbrace{T_{ovh}}_{\text{overhead}}
$$

其中 $F_{attn}$ 为 attention 的计算量；$T_{comm}$ 取决于并行方式与互联带宽 $B_{net}$。这里的 $\max$ 是粗略近似，更准确的做法是逐算子取 $\max$ 再求和。但它已经能解释最核心的现象：

- **Decode 是 memory-bound**。对 linear 层，每步读一次权重 $W$，做 $2P\cdot b$ 次运算，算术强度约为 $b$ FLOP/B（BF16）。H100 SXM 的 BF16 稠密算力约 989 TFLOPS、带宽约 3.35 TB/s，拐点约为 295 FLOP/B。所以在 $b$ 达到几百之前，decode 的步时几乎由 $W/B_{mem}$ 决定，**增大 batch 几乎是免费的吞吐**。
- **Decode 中的 attention 基本是 memory-bound**。每个请求读自己的 KV，算术强度约为 GQA 的 group size（Llama-3-70B 为 64/8 = 8），与 batch 无关。所以长上下文下，KV 读取会逐渐取代权重读取成为主导。MLA 是一个例外：所有 query head 共享同一份 latent KV，算术强度可以高一个数量级，这也是 FlashMLA 等 kernel 需要重新设计的原因。
- **Prefill 是 compute-bound**。几百 token 以上的 prefill 就越过了拐点，时间约为 $2P\cdot n_p / (\eta_c C)$，还要加上随长度平方增长的 attention。

**Prefill 和 Decode 的瓶颈资源恰好相反**——这是本文后面大量技术（Chunked Prefill、P/D Disaggregation、Speculative Decoding……）的共同根源。

**Memory Capacity：concurrency 的上限**

$$
\frac{W}{t} + \frac{s_{kv}}{t}\sum_{i\in\text{running}} c_i + M_{act} \le \eta_{cap}\cdot M
$$

其中 $M_{act}$ 为每张卡上激活、CUDA Graph 等运行时的占用。碎片会降低 $\eta_{cap}$。它给出了并发上限：

$$
b_{max} \approx \frac{\eta_{cap} M t - W - M_{act}t}{s_{kv}\cdot \bar{c}}
$$

**容量限制 batch，batch 限制吞吐**。在 memory-bound 的 decode 中，吞吐近似与 $b$ 成正比，所以 $s_{kv}$、$W$、$\eta_{cap}$ 的任何改善都会直接转化为吞吐。

**Queueing：利用率与尾延迟**

LLM serving 不是严格的单服务台排队系统，但 Kingman 近似给出的定性结论依然成立：

$$
\mathbb{E}[T_{queue}] \approx \frac{\rho}{1-\rho}\cdot\frac{c_a^2+c_s^2}{2}\cdot\mathbb{E}[S],\qquad \rho = \frac{\lambda}{\mu_{eff}},\qquad \mu_{replica} \approx \frac{b\cdot\tau}{\bar{L}_{out}\cdot T_{step}}
$$

- $\rho$：利用率，即到达率与有效 service rate $\mu_{eff}$ 之比。$\rho\to1$ 时等待时间发散。
- $\mathbb{E}[S]$：一条请求的平均服务时间。
- $\mu_{replica}$：单个 replica 每秒能完成的请求数（忽略 prefill 的近似）。它把 Step Layer 与 System Layer 连接起来：显存不足 → $b$ 变小 → $\mu$ 变小 → $\rho$ 变大 → 排队变长。
- 结论：**高利用率与低尾延迟天然矛盾**；突发（$c_a$）和长尾长度（$c_s$）都会放大排队。

**Supply：可用的 service rate**

$$
\mu_{eff}(t) = N_{ready}(t)\cdot\mu_{replica},\qquad N_{ready}(t) \approx N_{target}(t - T_{scale}) - N_{failed}(t)
$$

就绪 replica 数总是滞后于目标 replica 数 $T_{scale}$（申请机器、加载权重、编译、预热），并且会被故障随时扣减。

**Request Latency：组装 TTFT / TPOT / E2E**

$$
\text{TTFT} = T_{fe} + T_{queue} + T_{prefill}\big(L_{in} - L_{hit}\big) + T_{xfer}
$$

$$
\text{TPOT} \approx \frac{\mathbb{E}\big[T_{step}\ \big|\ \text{co-batched work}\big]}{\tau},\qquad \text{E2E} = \text{TTFT} + (L_{out}-1)\cdot\text{TPOT}
$$

- $T_{fe}$：Frontend 的 CPU 与网络开销，包括校验、tokenize、detokenize 等。
- $T_{prefill}$：prefill 所需的步时，主要由 Step Time 中的 compute 项决定。
- $T_{xfer}$：P/D 分离等场景下的 KV 传输时间（未分离时为 0）。
- 注意 TPOT 是**条件期望**：一个请求的出字速度取决于它和谁在同一个 batch 里。

**Throughput & Cost：组装 Throughput / Cost**

$$
\text{Throughput} \approx \sum_{j=1}^{N_{ready}(t)} \frac{b_j\cdot\tau}{T_{step,j}},\qquad \text{Cost per token} = \frac{\text{price}\cdot\int N(t)\,dt}{\text{tokens served}}
$$

其中 price 为单个 replica 单位时间的价格，$N(t)$ 为正在计费的 replica 数。注意计费的 replica 包括还没有就绪、正在启动的 replica。

### 1.3 有限的问题空间：瓶颈分类

由六个关系可知，任何指标偏差最终都只能来自其中某一项占主导。这些项是**有限**的，于是我们得到一张有限的瓶颈分类表：

| 编号 | 瓶颈                       | 主导项                               | 典型诊断信号                                                           | 可调的量                                                         |
| ---- | -------------------------- | ------------------------------------ | ---------------------------------------------------------------------- | ---------------------------------------------------------------- |
| B1   | Queueing 排队              | $T_{queue}$                          | TTFT 随负载非线性上升；prefill 本身耗时不变                            | $\lambda$、$c_a$、$c_s$、服务顺序、$\mu_{replica}$、$N_{ready}$  |
| B2   | Compute-bound 算力         | compute 项 / $T_{prefill}$           | TTFT 与 $L_{in}$ 成正比，低负载下也高；MFU 高                          | $P_{act}$、计算精度、$\eta_c$、$C$、prefill 的切分               |
| B3   | Bandwidth-bound 访存       | memory 项                            | TPOT 几乎不随 batch 变化；MBU 高                                       | $W$、$s_{kv}\sum c_i$、$\eta_m$、$B_{mem}$、$t$                  |
| B4   | Capacity-bound 容量        | Memory Capacity 约束                 | KV 使用率接近 100%、preemption 频繁、吞吐进入平台期；或模型根本放不下  | $W$、$s_{kv}$、$\eta_{cap}$、$\bar{c}$、$M$、$t$、接收与抢占策略 |
| B5   | Communication-bound 通信   | $T_{comm}$ / $T_{xfer}$              | 加大并行度后时延不降反升；profiler 中 collective 占比高                | 并行方式、$B_{net}$、通信的实现与重叠                            |
| B6   | Overhead-bound 开销        | $T_{ovh}$ / $T_{fe}$                 | GPU 利用率低但 CPU 满载；timeline 上 kernel 之间有空隙                 | CPU 侧的实现（调度、launch、tokenize、IPC）                      |
| B7   | Interference 干扰          | TPOT 的条件期望                      | TPOT / ITL 出现与新请求到达同步的尖刺；某租户拖慢其他租户              | co-batched work（$n_p$ 的上限、阶段是否分离）                    |
| B8   | Serial dependency 串行依赖 | 步数 $L_{out}/\tau$                  | 低负载、资源空闲时 TPOT 依然无法降低                                   | $\tau$                                                           |
| B9   | Redundancy 冗余            | 被重复执行的工作                     | 大量请求共享前缀但命中率低；被取消或被抢占的请求仍在消耗算力           | $L_{hit}$（缓存、路由、调度）、无效请求                          |
| B10  | Imbalance 失衡             | 各 replica / 各 GPU 的 $\rho_j$ 不均 | 总资源够，但部分 replica 队列很长、部分空闲；expert 热点；P/D 比例失调 | 路由与放置                                                       |
| B11  | Supply gap 供给缺口        | $N_{ready}(t)$                       | 突发时违约，几分钟后自行恢复；故障后恢复时间长                         | $T_{scale}$、$N_{failed}$ 及其检测与恢复时间                     |

**问题之间的关系。** 这些瓶颈并不独立，它们通过共享的量互相传导。下图画出了最重要的几条因果链：

```mermaid
---
config: { flowchart: { padding: 6, nodeSpacing: 22, rankSpacing: 40 } }
---
flowchart LR
    M["Memory M, η_cap"] --> BM[b_max]
    SKV["s_kv · c̄"] --> BM
    W["Weights W"] --> BM
    BM --> THR[Per-replica Throughput]
    THR --> RHO["Utilization ρ"]
    LAM["λ, c_a"] --> RHO
    NR["N_ready(t)"] --> RHO
    RT["Routing"] --> RHO
    RHO --> Q[T_queue]
    Q --> TTFT
    HIT["Prefix Hits L_hit"] --> PF[Prefill Work]
    RT --> HIT
    PF --> TTFT
    PF -->|Co-batched| TS[T_step]
    W --> TS
    SKV --> TS
    TS --> TPOT
    TS --> THR
    TAU["τ (Speculative Decoding)"] --> TPOT
```

几个典型的传导：

- **Memory Capacity → Per-replica Throughput → Queueing → TTFT**：TTFT 超标的根因可能是 KV 容量（B4），而不是 prefill 太慢（B2）。只盯着 prefill 优化会找错方向。
- **Interference ↔ Queueing**：为了保护 TPOT 而限制每步的 prefill 量（调度），会让等待队列变长，TTFT 随之上升。
- **Locality ↔ Imbalance**：为了提高命中率把同前缀请求集中路由，会制造热点 replica，使该 replica $\rho_j\to1$。
- **Supply → Queueing**：$N_{ready}(t)$ 跟不上 $\lambda(t)$ 时，$\rho$ 暴涨，Queueing 模型中的 $1/(1-\rho)$ 让所有请求一起违约。

所以诊断一个问题时，症状所在的项不一定就是根因所在的项，需要沿着这张图往上游追。

### 1.4 有限的技术空间：通用算子

如果说瓶颈分类回答了"问题在哪"，那么下面这组算子回答"能做什么"。几乎所有推理优化技术，都可以写成**某个算子作用在某一项上**，也就是对六个关系中的某个公式做了某种变换：

| 算子              | 含义                                     | 对公式做了什么                                                                 | 代表技术                                                             | 代价模式                     |
| ----------------- | ---------------------------------------- | ------------------------------------------------------------------------------ | -------------------------------------------------------------------- | ---------------------------- |
| Eliminate 消除    | 不做不必要的工作                         | 去掉重复或无效的工作：增大 $L_{hit}$、移除无效请求、消除冗余访存与开销         | Prefix Caching、Request Cancellation、Kernel Fusion、PagedAttention  | 识别成本；缓存占用容量       |
| Approximate 近似  | 用更少的工作得到近似的结果               | 减小系数：$W$、$s_{kv}$、$F_{attn}$、$L_{in}$                                  | 量化、KV 压缩 / 稀疏化、Prompt Compression                           | Quality                      |
| Amortize 摊销     | 让固定成本被更多工作分摊                 | 固定成本除以更多的工作：$W/b$、每步一次的 $T_{ovh}$                            | Batching（权重读一次服务 b 个请求）、CUDA Graphs、Batch Tokenization | 单步变长、凑批等待           |
| Overlap 重叠      | 让不同资源同时忙起来                     | 把"+"变成"max"：$T_{GPU}+T_{CPU}$、计算 + 通信、载入 + 计算                    | Async Scheduling、Compute–Communication Overlap、KV Prefetching      | 实现复杂度、额外缓冲区       |
| Partition 切分    | 把一份工作切到多个资源 / 多个时间片      | 除以资源数（$W/t$），或给每步的工作设上限（$n_p \le$ budget）                  | TP / PP / EP / CP、Chunked Prefill                                   | 通信、同步、重复读取         |
| Specialize 专用化 | 为不同类型的工作提供专门的资源或实现     | 把瓶颈不同的工作移出同一个 $\max$，消除 TPOT 条件期望中 co-batched work 的干扰 | P/D Disaggregation、Shape Specialization、异构 GPU 放置              | 碎片化、比例失调、灵活性下降 |
| Reorder 重排      | 改变执行顺序与优先级                     | 不改变总工作量，只改变 $T_{queue}$ 在请求之间的分配（SJF 还能降低均值）        | Priority / SLO-aware Scheduling、Fair Scheduling、Preemption         | 饥饿、预测误差               |
| Relocate 就近     | 把工作移到数据旁，或把数据移到工作旁     | 均衡各 replica 的 $\rho_j$，或增大 $L_{hit}$、减小 $T_{xfer}$                  | Cache-aware Routing、KV Transfer、Live Migration                     | 失衡、传输开销               |
| Tier 分层         | 用更便宜、更慢的存储层级扩充容量         | 扩大**非活跃**状态可用的容量，代价是载入时间                                   | KV / Weight Offloading、Tiered Caching                               | 带宽与延迟                   |
| Speculate 推测    | 预先做可能浪费的工作，打破依赖或隐藏延迟 | 增大 $\tau$，或提前开始等待 $T_{scale}$、载入时间                              | Speculative Decoding、Prefetching、Predictive Autoscaling            | 浪费的工作、预测错误         |
| Provision 供给    | 改变资源的数量与类型                     | 增大 $C$、$B_{mem}$、$M$、$B_{net}$、$N$                                       | Scale-out、换用更大显存的 GPU、Warm Pools                            | 金钱                         |
| Recover 恢复      | 检测失效、隔离故障、恢复状态             | 减小 $N_{failed}$ 及其持续时间，减少丢失的工作                                 | Readiness Probes、Leases、Stateful Recovery                          | 冗余成本、检测延迟           |
| Shape 整形        | 改变需求进入系统的方式                   | 改变 $\lambda$、$c_a$，让 $\rho<1$                                             | Admission Control、Backpressure、Rate Limiting                       | 用户体验                     |

这样，技术空间就变成了一张 **算子 × 项** 的有限网格。即使遇到一个从未听说过的技术，我们也可以问：它是哪个算子？改变了哪个公式中的哪一项？然后立刻知道它大概能改善哪些指标、代价会落在哪里。

**代价阶梯。** 不同的算子消耗不同的东西。结合 1.1 中记号表的"来源"一列，按代价从低到高大致可以排成：

1. **消除实现中的浪费**（$\eta_c$、$\eta_m$、$\eta_{cap}$、$T_{ovh}$）：只花工程时间。
2. **重新安排时间与空间**（调度、路由、放置）：不改变输出，消耗的是某种余量，例如时延余量、带宽、均衡性。
3. **无损地减少工作量**（缓存、推测）：不改变输出分布，消耗容量或闲置的算力。
4. **增加资源**：花钱。
5. **有损近似**（量化、压缩）：消耗 Quality。
6. **整形需求**（拒绝、降级）：代价落在用户身上。

这个顺序不是绝对的。例如 Cost 本身就是目标时，调整资源（缩容、换用更便宜的硬件）反而是首选。

### 1.5 基本矛盾：为什么没有免费的优化

由于不同的项共享同一些量（$b$、$W$、$s_{kv}$、$\rho$……），每个算子都有副作用。下面这些矛盾会反复出现，它们是 trade-off 分析的"不变量"：

| 编号 | 矛盾                          | 说明                                                                                                      |
| ---- | ----------------------------- | --------------------------------------------------------------------------------------------------------- |
| T1   | Batch：吞吐 vs 单步时延       | 增大 $b$ 摊销了权重读取，但 KV 读取与计算随 $b$ 线性增长，越过拐点后 TPOT 上升，同时占用更多显存。        |
| T2   | TTFT vs TPOT                  | Prefill 优先降低 TTFT，但会打断 decode；decode 优先保护 TPOT，但让新请求等待。                            |
| T3   | Store vs Recompute            | 缓存 / 卸载节省计算但占用容量与带宽；重算节省容量但消耗算力。                                             |
| T4   | Locality vs Balance           | 集中路由提高命中率，但制造热点。                                                                          |
| T5   | Exactness vs Efficiency       | 近似变换降低工作量，但损失 Quality，需要单独的质量评估。                                                  |
| T6   | Utilization vs Headroom       | 高 $\rho$ 降低成本，但Queueing 模型中的 $1/(1-\rho)$ 让尾延迟爆炸。为了 SLO 必须留余量，而余量就是成本。  |
| T7   | Specialization vs Flexibility | 专用资源池 / 专用 kernel / 静态图提高效率，但带来资源碎片、需要随负载调整比例、shape padding。            |
| T8   | Speculation 的浪费            | 用额外计算换取更少的串行步数或更低的等待；负载高时，被浪费的计算不再"免费"。                              |
| T9   | Sharing vs Isolation          | 共享资源提高利用率（统计复用），但带来干扰与公平性问题。                                                  |
| T10  | Granularity 粒度              | 切分越细，单个资源的负载越小，但通信、同步与调度开销越大（TP 度、chunk 大小、block 大小、replica 粒度）。 |

把这些矛盾放在一起看，可以抽出一条贯穿全文的原则：

> **用 slack 资源换 binding 资源。** 一项技术只有在它所消耗的资源有余量时才是"免费"的。

几个例子：

- **Batching** 消耗的是 TPOT 的 SLO 余量（时延本身也是一种资源），换取的是吞吐。
- **Speculative Decoding** 消耗的是 memory-bound decode 中闲置的算力，换取串行步数。当 batch 很大、算力变成 binding 时，它的收益会消失甚至变负。
- **量化** 消耗少量算力（反量化）和 Quality 余量，换取带宽与容量。
- **KV Offloading** 消耗 PCIe 带宽与 CPU 内存，换取 HBM 容量。
- **Recompute-based Preemption** 消耗算力，换取容量。
- **Chunked Prefill** 消耗长请求的 TTFT 余量，换取其他请求的 TPOT 平稳。
- **P/D Disaggregation** 消耗网络带宽与资源灵活性，换取干扰的消除。

T3 还可以定量化。重算一个 token 的 KV 大约需要 $2P_{act}/(\eta_c C)$ 的时间，从某个存储层级载入它需要 $s_{kv}/B_{link}$ 的时间。两者之比：

$$
\frac{T_{recompute}}{T_{load}} \approx \frac{2P_{act}\cdot B_{link}}{\eta_c\, C\cdot s_{kv}}
$$

代入 H100、$\eta_c = 0.5$：

| 模型        | $s_{kv}$ | $B_{link}$ = 50 GB/s (PCIe Gen5) | 12.5 GB/s (100 GbE) | 3 GB/s (25 GbE) |
| ----------- | -------- | -------------------------------- | ------------------- | --------------- |
| Llama-3-70B | 320 KiB  | ≈ 43                             | ≈ 11                | ≈ 2.6           |
| Llama-3-8B  | 128 KiB  | ≈ 12                             | ≈ 3.1               | ≈ 0.74          |

比值大于 1 说明"载入比重算快"。可以看到：模型越大、$s_{kv}$ 越小（GQA / MLA）、链路越快，存储和传输 KV 就越划算；反过来，小模型配上慢网络，重算反而更快。并且 prefill 的 attention 随长度平方增长，长上下文会让比值进一步偏向"载入"。这同时回答了 [KV Cache 那篇文章](./kv-cache-as-a-first-class-resource-in-llm-inference-systems.md) 里的问题："为什么要传输或者存储 KV Cache，而不是重新计算？"

### 1.6 使用方法：遇到新问题怎么办

有了上面的模型，Level 3 中每个问题都按同一个流程分析：

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart TB
    P[Problem] -->|"Decompose"| C[Classification]
    C -->|"Which quantities"| V[Root quantities]
    V -->|"Operators"| M[Candidate Techniques]
    M --> G[Benefits]
    M --> T[Trade-offs]
    G --> E[Evaluation]
    T --> E
    W[Workload] --> E
    E --> D[Decision]
```

1. **Problem**：哪个指标、哪个分位数、在什么负载下出了问题？属于违约、浪费还是不可行？
2. **Classification**：用 Request Latency 关系分解时延（queue / prefill / decode / transfer），用 profiler 分解 $T_{step}$（GEMM / attention / communication / 空隙），对照 roofline 判断 compute-bound、memory-bound 还是 overhead-bound，最后归入 B1–B11。
3. **Root quantities**：沿 1.3 的因果图，找出决定该项的量（即瓶颈表中"可调的量"一列）。注意症状所在的项与根因所在的项可能不同。
4. **Candidate Techniques**：对这些量应用算子。优先选择"消耗 slack 资源"的算子，并参考 1.4 的代价阶梯。
5. **Trade-offs**：列出副作用会落在哪些项上，并对照 T1–T10。
6. **Evaluation**：在真实的 Workload 下测 Goodput 与 SLO Attainment，而不是只看平均值。对负载水平、长度分布、命中率等关键参数做敏感性分析。
7. **Decision**：写成条件规则："当 X 成立时采用 Y，参数取 Z；当 X 不成立时不采用。"

下面是一张快速诊断表，把常见的观测信号映射到瓶颈分类：

| 观测信号                                              | 优先怀疑             |
| ----------------------------------------------------- | -------------------- |
| TTFT 随负载急剧上升，但单独测 prefill 耗时不变        | B1，再查 B4、B11     |
| 低负载下 TTFT 就很高，并且与 $L_{in}$ 成正比          | B2、B9               |
| 增大 batch 后 TPOT 几乎不变，MBU 很高                 | B3（batch 还能更大） |
| TPOT 周期性尖刺，与新请求的到达同步                   | B7                   |
| KV 使用率接近 100%，preemption 计数高，吞吐进入平台期 | B4                   |
| GPU 利用率低、CPU 满载，timeline 上 kernel 之间有空隙 | B6                   |
| 加大 TP 度后 TPOT 不降反升                            | B5                   |
| 部分 replica 队列很长、部分 replica 空闲              | B10                  |
| 流量突增时违约，几分钟后自行恢复                      | B11                  |
| 低负载、资源空闲时 TPOT 仍高于目标                    | B8（叠加 B3）        |

## Level 2: Technique Landscape

技术目录较长，单独放在 [Inference Systems Optimization Technique Landscape](./inference-systems-optimization-technique-landscape.md) 中。它按 Level 1 的六个关系组织：每项技术标注它使用的算子、作用的项、缓解的瓶颈与涉及的 components，并从机制、收益、代价、适用条件四个方面剖析。诊断出瓶颈之后，可以直接翻到对应的小节。

## Level 3: Problem-driven Analysis

现在用 1.6 中的流程分析 12 个典型问题。每个问题都先给出一个具体场景，然后依次回答：

> Problem → Classification → Candidate Techniques → Trade-offs → Evaluation → Decision

| Case | 问题                                        | 主要瓶颈    | 主要涉及的关系                                 | 对应原表 |
| ---- | ------------------------------------------- | ----------- | ---------------------------------------------- | -------- |
| 3.1  | Improving Request-level Latency             | B6、B1、B9  | Request Latency（$T_{fe}$）、Queueing          | 5.1      |
| 3.2  | Managing Prefill–Decode Interference        | B7          | Step Time、Request Latency（co-batched work）  | 5.2      |
| 3.3  | Overcoming GPU Memory Constraints           | B4、B3      | Memory Capacity、Step Time                     | 5.3      |
| 3.4  | Reusing Computation Across Requests         | B9、B10     | Request Latency（$L_{hit}$）、Queueing         | 5.4      |
| 3.5  | Eliminating Runtime Overhead                | B6          | Step Time（overhead 项）                       | 5.5      |
| 3.6  | Reducing Model Footprint and Memory Traffic | B4、B3      | Memory Capacity、Step Time                     | 5.6      |
| 3.7  | Accelerating Autoregressive Decoding        | B8、B3      | Request Latency（$\tau$）、Step Time           | 5.7      |
| 3.8  | Scaling Model Execution Across GPUs         | B4、B5、B10 | Memory Capacity、Step Time（communication 项） | 5.8      |
| 3.9  | Disaggregating Prefill and Decode           | B7、B5      | Request Latency（co-batched work、$T_{xfer}$） | 5.9      |
| 3.10 | Allocating GPUs Across Models and Requests  | B10、B7     | Queueing、Throughput & Cost                    | 5.10     |
| 3.11 | Handling Dynamic Workloads                  | B11、B1     | Supply、Queueing                               | 5.11     |
| 3.12 | Maintaining Service Reliability             | B11         | Supply                                         | 5.12     |

除特别说明外，以下估算都基于 H100 SXM（BF16 稠密算力约 989 TFLOPS，显存带宽约 3.35 TB/s，80 GB），prefill 的算力利用率按 $\eta_c=0.5$ 估计。**这些数字只用于说明量级与方向，实际部署必须实测。**

### 3.1 Improving Request-level Latency

> **场景**：一个基于 Llama-3-8B 的 RAG 问答服务，单个 replica、单卡，流式输出，部分请求要求 JSON 格式输出。SLO 为 P99 TTFT ≤ 1 s。监控显示 P50 TTFT 约 350 ms，但 Engine 日志中 prefill 平均只用 60 ms；高峰期部分请求的 TTFT 超过 10 s，客户端大量超时重试；JSON 请求的 TPOT 比普通请求高约 40%。

**1. Problem**

低负载下 TTFT 明显高于 prefill 时间；高峰期严重违约（Violation）；结构化输出请求的 TPOT 偏高。

**2. Classification**

用 Request Latency 关系对 TTFT 做 tracing 分解：

| 项            | 低负载  | 高峰    |
| ------------- | ------- | ------- |
| $T_{fe}$      | ~120 ms | ~300 ms |
| $T_{queue}$   | ~170 ms | > 9 s   |
| $T_{prefill}$ | ~60 ms  | ~60 ms  |

- $T_{fe}$ 偏高：API server 进程中同时执行 chat template 渲染、8K token 的 tokenize、几百个并发流的 detokenize，以及 JSON 请求的 grammar mask 计算。CPU 长期 100%，它还会拖慢 Engine 的调度循环。→ **B6**
- 高峰期 $T_{queue}$ 暴涨：到达率超过容量，$\rho>1$。→ **B1**
- 更隐蔽的是：客户端 10 s 超时后重试，**但原请求并没有被取消**，仍在 Engine 中继续生成。每次超时都让负载翻倍，形成正反馈。→ **B9**
- JSON 请求的 TPOT 偏高：每步采样前，CPU 要遍历整个词表计算 mask，GPU 在等待。→ **B6**

可调的量：Frontend 的 CPU 开销 $T_{fe}$；到达率 $\lambda$（过载与重试）；没有被取消的无效请求。

**3. Candidate Techniques**

| 技术                                                        | 算子 · 作用的项               | 作用                                 |
| ----------------------------------------------------------- | ----------------------------- | ------------------------------------ |
| Batch Tokenization + 独立 tokenizer 进程池                  | Amortize · $T_{fe}$           | 降低 $T_{fe}$                        |
| Incremental Detokenization + 独立 detokenizer 进程          | Eliminate · $T_{fe}$          | 每 token 的 CPU 开销变为 $O(1)$      |
| IPC Optimization（API server 多进程）                       | Overlap · $T_{fe}$、$T_{ovh}$ | Frontend 的 CPU 工作不再拖慢调度循环 |
| Efficient Structured Decoding                               | Overlap · $T_{ovh}$           | mask 预计算、缓存，并与 GPU 执行重叠 |
| Jump-forward Decoding                                       | Eliminate · 串行步数          | schema 中的固定片段不必逐 token 生成 |
| Request Cancellation（客户端断开时传播 abort）              | Eliminate · 无效工作          | 打断"超时 → 重试 → 负载翻倍"的正反馈 |
| Admission Control（按预计等待时间拒绝，返回 `Retry-After`） | Shape · $\lambda$             | 过载时保护已接收请求的 Goodput       |
| Backpressure（Engine 队列有界）                             | Shape · $\lambda$             | 拥塞信号传回 Frontend                |
| Token Streaming 中合并多个 token 为一个 chunk               | Amortize · $T_{fe}$           | 降低每 token 的网络与 CPU 开销       |

**4. Trade-offs**

- Admission Control 会拒绝一部分用户，这是用被拒绝的请求换 Goodput，属于代价阶梯的最末端，只应在容量不足的窗口期起作用。
- 多进程增加了部署与调试复杂度，进程之间多了一跳通信。
- 合并 chunk 会让流式输出的粒度变粗，ITL 的分布更"块状"。
- 结构化输出：新 schema 第一次编译 grammar 有延迟，需要缓存编译结果。

**5. Evaluation**

- 用 py-spy 等工具 profile API server，确认 CPU 时间的分布。
- 回放高峰 trace，把到达率从 0.5 倍扫到 1.5 倍容量，画出 **Goodput vs Offered Load** 曲线。预期：没有 Admission Control 时，Goodput 在 $\rho>1$ 之后迅速崩塌；有了之后，Goodput 停留在容量附近。
- 统计被取消请求实际消耗的 GPU token 数，评估 Cancellation 回收了多少容量。

**6. Decision**

- 无条件采用（只消除实现中的浪费，只花工程时间）：Incremental Detokenization、独立的 tokenizer / detokenizer 进程、abort 传播、结构化输出后端与 grammar 缓存。
- 条件采用：当预计等待时间 $> \text{SLO}_{TTFT} - \hat{T}_{prefill}$ 时拒绝请求；同时要求客户端指数退避。
- 不应该做的：提高客户端超时阈值来"减少重试"，这只是推迟问题。容量缺口要交给 3.11 解决。

### 3.2 Managing Prefill–Decode Interference

> **场景**：Llama-3-70B，4×H100（TP4），一个 replica 同时服务两类请求：80% 是短对话（$L_{in}\approx500$），20% 是文档问答（$L_{in}\approx8\text{K}$）。SLO：P99 TPOT ≤ 50 ms，P99 TTFT ≤ 3 s。已经启用了 continuous batching。观测：TPOT 的 P50 约 14 ms，但 ITL 的 P99 出现约 600 ms 的尖刺，并且与文档请求的到达时刻同步。

**1. Problem**

TPOT 尾部违约；中位数完全正常。

**2. Classification**

按 Step Time 模型估计两种 step 的时间：

- **纯 decode step**：每张卡读 $W/4 = 35\ \text{GB}$ 的权重，约 10.4 ms，加上 KV 读取与开销，约 14 ms。与观测一致。
- **包含一个完整 8K prefill 的 step**：$2\times70\text{B}\times8192 \approx 1.15\times10^{15}$ FLOPs，4 张卡、$\eta_c=0.5$，约 580 ms。

continuous batching 把新到达的文档请求的整段 prefill 塞进了某一步，于是这一步中所有 decode 请求都等了约 580 ms。这正是 Request Latency 中 TPOT 的条件期望：一个请求的出字速度取决于它和谁在同一个 batch 里。→ **B7**

反过来，如果改成"有 decode 在跑时就不做 prefill"，新请求会一直等待，TTFT 爆炸，这就是 T2。可调的量：co-batched work，即每步 prefill 的 token 数 $n_p$。

**3. Candidate Techniques**

一个有用的推导：每个 prefill token 约需 $2P/(\eta_c C_{total}) = 1.4\times10^{11}/1.98\times10^{15} \approx 71\ \mu s$。纯 decode step 中，读权重的约 11.6 ms 内算力是闲着的，可以"免费"处理约 $11.6\ \text{ms}/71\ \mu s\approx160$ 个 prefill token；超过这个量之后，每多一个 token，步时增加约 71 µs。

| 技术                                           | 算子 · 作用的项              | 作用                                                |
| ---------------------------------------------- | ---------------------------- | --------------------------------------------------- |
| Chunked Prefill / Mixed Batching               | Partition · $n_p$            | 每步的 prefill 量有上界，$T_{step}$ 有界            |
| Adaptive Token Budgeting                       | Partition · $n_p$（动态）    | TPOT 有余量时多做 prefill，接近上限时少做           |
| SLO-aware Scheduling                           | Reorder · $T_{queue}$ 的分配 | 文档请求的 TTFT slack 将耗尽时提高其 chunk 的优先级 |
| Sequence Packing、mixed-batch attention kernel | Eliminate · compute 项       | 混合 batch 的前提与效率                             |
| P/D Disaggregation                             | Specialize · co-batched work | 若调度层面找不到可行点，见 3.9                      |

选择 token budget：要求 $T_{step} \le 45\ \text{ms}$（给 50 ms 的 SLO 留余量），可得 budget 约 600 token，取 512。此时混合 step 约 40 ms。

**4. Trade-offs**

- T2：文档请求的 prefill 要分 16 步完成，约 $16\times40\ \text{ms}\approx0.64\ \text{s}$，而不分块时约 0.58 s。TTFT 增加约 10%，仍在 3 s 以内。
- T10：budget 越小，TPOT 越平稳，但 prefill 效率越低，长请求的 TTFT 越长。
- 短对话的平均 TPOT 也会上升，因为很多 step 中都带有 chunk（从约 14 ms 上升到 20 多 ms），但尾部从 600 ms 降到约 40 ms。

**5. Evaluation**

- 扫描 budget ∈ {128, 256, 512, 1024, 2048}，画出 P99 ITL 与 P99 TTFT 的 Pareto 曲线，看哪些点落在 SLO 框内。
- 以两个 SLO 同时满足的 Goodput 作为最终指标。
- 敏感性分析：文档请求占比从 5% 扫到 50%，观察 Pareto 曲线如何移动。

**6. Decision**

- 启用 chunked prefill，budget 取满足 $T_{step}(\text{budget}) \le \text{SLO}_{TPOT}\times$ 安全系数的最大值，这里为 512。
- 负载构成变化大时，启用 adaptive budgeting。
- 如果文档请求占比继续上升，以至于在任何 budget 下都无法同时满足两个 SLO，说明调度的调整空间已经用尽，需要改变放置，转向 3.9。

### 3.3 Overcoming GPU Memory Constraints

> **场景**：同样是 Llama-3-70B、TP4，但服务的是长上下文助手：prompt 约 12K，输出最多 4K，平均上下文约 16K。观测：吞吐只有预期的 1/3 左右；KV 使用率长期 100%；preemption 计数很高，被抢占的请求时延尖刺明显。

**1. Problem**

浪费（吞吐低）与违约（被抢占请求的时延尖刺）。

**2. Classification**

按Memory Capacity 约束计算：4×80 = 320 GB，权重 140 GB，预留约 20 GB 给激活、CUDA Graph 等，KV 可用约 160 GB，即 $160\ \text{GB}/320\ \text{KiB}\approx49$ 万 token。上下文 16K 时，$b_{max}\approx30$。→ **B4**

但这里还有一个更重要的现象。按 Step Time 模型，每张卡每步要读 35 GB 权重，外加每个请求约 1.34 GB 的 KV（$16\text{K}\times320\ \text{KiB}/4$）：

| 配置                              | $b$ | 每卡每步读取 | $T_{step}$ | 吞吐（tok/s） |
| --------------------------------- | --- | ------------ | ---------- | ------------- |
| 连续预分配（按 32K 预留），BF16   | 15  | 55 GB        | 16 ms      | ~900          |
| PagedAttention，BF16              | 30  | 75 GB        | 22 ms      | ~1,300        |
| PagedAttention，FP8 KV            | 60  | 75 GB        | 22 ms      | ~2,700        |
| PagedAttention，FP8 KV + FP8 权重 | 85  | 75 GB        | 22 ms      | ~3,800        |

可以看到：长上下文下，**KV 字节同时是容量与带宽的主导项**。即使显存无限，BF16 KV 下的吞吐上限也只有 $3.35\ \text{TB/s} / 1.34\ \text{GB}\approx2500$ tok/s。所以：

- 减少 $s_{kv}$ 的技术同时缓解 B4 与 B3；
- 扩大容量的技术（增加显存、Tier）只缓解 B4，而增大 $b$ 会让 $T_{step}$ 随之上升（T1）。

关于 preemption：prompt 12K、输出会增长到 16K，乐观接收后，KV 不够时就要抢占。用 1.5 中的比值判断：重算一个 14K 上下文需要整个 replica 约 1 s 的算力（期间所有人都被拖慢），而通过 4 条 PCIe 换出 4.6 GB 的 KV 只需约 23 ms。

可调的量：$s_{kv}$、$\eta_{cap}$、$W$、接收与抢占策略、显存总量 $Mt$。

**3. Candidate Techniques**

| 技术                                           | 算子 · 作用的项                     | 作用                                           |
| ---------------------------------------------- | ----------------------------------- | ---------------------------------------------- |
| PagedAttention                                 | Eliminate · $\eta_{cap}$            | $b$：15 → 30                                   |
| KV Cache Quantization（FP8）                   | Approximate · $s_{kv}$              | $b$：30 → 60，同时减半 KV 读取                 |
| Weight Quantization（FP8）                     | Approximate · $W$                   | 腾出 70 GB 给 KV，同时减少权重读取             |
| Approximate KV Compression（如 SnapKV、Quest） | Approximate · $\bar{c}$             | 长文档下有效 $\bar{c}$ 下降                    |
| Swap-based Preemption                          | Reorder · $b$（T3）                 | 抢占代价从约 1 s 的重算降到约 23 ms 的换出     |
| 基于输出长度预测的接收控制                     | Reorder · $b$                       | 减少抢占频率                                   |
| KV Offloading / Hierarchical KV                | Tier · 非活跃状态的容量             | 只扩大**不活跃**状态（被抢占、多轮之间）的容量 |
| 更大的 TP（如 TP8）或 H200                     | Partition · $W/t$ / Provision · $M$ | 每份权重对应更多的 KV 空间                     |

注意 Tier 的局限：活跃 batch 的 KV 必须在 HBM 中，所以 offloading 不能扩大 $b$，只能让被换出的状态有地方放。

**4. Trade-offs**

- T5：FP8 KV 通常损失很小，但 INT4 / INT2 KV 与稀疏化在长上下文检索类任务上风险明显，必须评估。
- T1：$b$ 增大后吞吐上升，但长上下文时 $T_{step}$ 也会随之上升，要检查 TPOT SLO。
- T3：swap 消耗 PCIe 带宽，可能与 KV offloading、权重加载争用。
- 更大的 TP 或更大显存的 GPU 意味着更高的成本。

**5. Evaluation**

- 画出 $b$ 与吞吐、$b$ 与 TPOT 的曲线，找到 TPOT SLO 允许的最大 $b$。
- 统计 preemption 频率以及被抢占请求的 E2E 分布。
- 在长上下文 benchmark（needle-in-a-haystack、RULER 等）与真实任务上评估 KV 量化与压缩的质量。
- 使用真实的上下文长度分布，而不是固定长度。

**6. Decision**

1. PagedAttention 是默认选项。
2. FP8 KV 是单项收益最大的选择，因为它同时缓解容量与带宽，通过质量评估后启用。
3. 抢占使用 swap（T3 比值远大于 1），并根据输出长度预测减少乐观接收的程度。
4. 如果仍然受容量限制、并且 TPOT 还有余量，再考虑 FP8 权重、更大的 TP 或换用 H200。
5. 有损的 KV 压缩只在已通过验证的任务类型上启用。

### 3.4 Reusing Computation Across Requests

> **场景**：一个客服 agent 服务。每条请求 = 约 3K token 的 system prompt 与工具定义（所有请求相同）+ 多轮对话历史（逐渐增长到约 10K）+ 本轮用户消息（约 100 token）。8 个 Llama-3-8B replica（各一张 H100），round-robin 路由。观测：prefix cache 命中率只有约 35%，而理论上可复用的比例超过 90%；P50 TTFT 约 400 ms。

**1. Problem**

浪费（大量重复的 prefill）以及 TTFT 偏高。

**2. Classification**

- 10K prompt 在 8B 模型上的 prefill 约 0.39 s；如果只计算新增的约 400 token（本轮消息加上一轮的输出），只需约 13 ms。理论上 TTFT 可以降低一个数量级以上。→ **B9**
- 为什么命中率只有 35%？
  - **路由**：round-robin 下，同一会话的下一轮只有 1/8 的概率回到原 replica。system prompt 在每个 replica 上都能命中，但对话历史基本命中不了：$(3\text{K} + 7\text{K}/8)/10\text{K}\approx39\%$，与观测一致。
  - **容量**：用户两轮之间通常间隔一到几分钟。每个 replica 的 HBM 能留下约 43 万 token 的 KV，而它同时有约 200 个活跃会话、平均 8K 上下文，总计 160 万 token。即使路由正确，缓存也可能在下一轮到来前被淘汰。
  - **调度**：FCFS 调度不考虑缓存是否还"热"。

可调的量：$L_{hit}$，它由路由、缓存容量（包括下级存储）与调度顺序共同决定。

**3. Candidate Techniques**

| 技术                                                | 算子 · 作用的项            | 作用                                                  |
| --------------------------------------------------- | -------------------------- | ----------------------------------------------------- |
| Cache-aware Routing（会话亲和 + 前缀树 + 负载阈值） | Relocate · $L_{hit}$       | 同一会话回到持有其 KV 的 replica                      |
| Hierarchical KV Caching（CPU DRAM / NVMe）          | Tier · $L_{hit}$           | 覆盖用户的思考时间；1.6M token 约 200 GB，放得进 DRAM |
| KV Prefetching                                      | Speculate · 载入时间       | 请求排队时就开始从 DRAM 载入                          |
| Cache-aware Scheduling                              | Reorder · $L_{hit}$        | 显存紧张时，让命中的请求在缓存被淘汰前执行            |
| Program-level Scheduling / 工具调用期间的 KV 保留   | Reorder + Tier · $L_{hit}$ | agent 轨迹的前缀不在工具调用期间被淘汰                |
| Cascade Attention                                   | Eliminate · memory 项      | 并发请求共享的 3K system prompt 的 KV 只读一次        |
| Shared KV Store                                     | Tier · $L_{hit}$           | 任何 replica 都能取到历史 KV，降低对亲和路由的依赖    |
| Live Request Migration                              | Relocate · $\rho_j$        | 亲和路由造成失衡时纠偏                                |
| Response Cache                                      | Eliminate · 整个请求       | 完全相同的 FAQ 问题直接返回                           |

按 1.5 的比值检查 Tier 是否划算：8B 模型在 PCIe（约 50 GB/s）上载入比重算快约 12 倍；如果 DRAM 放不下而退到 NVMe（约 6 GB/s），比值只有约 1.5，优势已经很小。

**4. Trade-offs**

- T4：会话亲和会制造热点，例如某个大客户的会话集中在少数 replica 上。需要负载阈值，超过阈值时退回 load-aware 路由，接受一次缓存未命中。
- T3：DRAM 层消耗 PCIe 带宽与主机内存。
- Router 的前缀索引可能过时（以为命中，实际已被淘汰），需要 KV Events 与容错（未命中就本地 prefill）。
- Cache-aware Scheduling 可能让未命中的请求等待更久，需要与等待时间结合。

**5. Evaluation**

- 用真实的会话 trace 回放，**保留真实的轮间间隔分布**，否则会严重高估命中率。
- 扫描 路由策略 × 缓存容量，观察命中率、P50 / P99 TTFT、各 replica 队列长度的 max / mean。
- 敏感性分析：replica 数（随机路由下，命中率随 replica 数增加而下降）、轮间间隔。

**6. Decision**

- 采用会话亲和的 cache-aware routing，并设置负载阈值（例如某个 replica 的队列超过平均值的 2 倍时退回）。
- 为每个节点配置 DRAM 层，容量按"活跃会话数 × P90 上下文长度"计算，并在路由时触发预取。
- 只有在 replica 经常扩缩容或需要重新平衡（亲和关系经常被打破）时，才引入跨 replica 的 Shared KV Store。

### 3.5 Eliminating Runtime Overhead

> **场景**：用 Llama-3.2-1B 做高 QPS 的改写与分类，单张 H100，batch 约 128。观测：TPOT 约 6 ms；GPU 的 SM 活跃时间只有约 35%；nsys timeline 上，相邻 step 之间有约 3 ms 的空隙；调度进程的 CPU 100%。

**1. Problem**

浪费（GPU 大部分时间在等待），TPOT 也比 GPU 实际能达到的高一倍以上。

**2. Classification**

按 Step Time 模型，这个模型的权重只有约 2.5 GB，读一遍只需不到 1 ms；加上 KV 与实际 kernel 效率，GPU 每步的实际执行约 2.5 ms。剩下约 3.5 ms 都是 $T_{ovh}$：

| 开销                                | 估计    |
| ----------------------------------- | ------- |
| Python 调度（128 个请求的状态更新） | ~1.0 ms |
| 输入准备（构造张量、block table）   | ~0.8 ms |
| kernel launch（数百个小 kernel）    | ~1.0 ms |
| 采样后处理、detokenize、输出        | ~0.7 ms |

→ **B6**。可调的量：CPU 侧的实现。

对比一下：同样的开销放在 70B 模型上，GPU 步时约 15 ms，开销只占约 15%；而在 1B 模型上，开销超过一半。**模型越小、GPU 越快，B6 越突出。**

**3. Candidate Techniques**

| 技术                                                       | 算子 · 作用的项       | 作用                             |
| ---------------------------------------------------------- | --------------------- | -------------------------------- |
| CUDA Graphs                                                | Amortize · $T_{ovh}$  | 消除约 1 ms 的 launch 开销       |
| Graph Compilation、Kernel Fusion                           | Eliminate · $T_{ovh}$ | kernel 数量减少                  |
| Async Scheduling / CPU–GPU Overlap                         | Overlap · $T_{ovh}$   | 调度与输入准备藏到 GPU 执行之后  |
| Low-overhead Worker Dispatch（增量状态更新、持久化 batch） | Eliminate · $T_{ovh}$ | 减少 CPU 工作本身                |
| IPC Optimization（detokenize、输出处理移到独立进程）       | Overlap · $T_{ovh}$   | 减少调度进程的 CPU 工作          |
| Efficient Structured Decoding                              | Overlap · $T_{ovh}$   | 如果有结构化输出，消除 mask 开销 |

这里有一个关键的推导：overlap 之后，$T_{step}\approx\max(T_{GPU}, T_{CPU})$，而不是 $T_{GPU}+T_{CPU}$。所以**overlap 最多只能把开销藏到与 GPU 时间相同的程度**。用 CUDA Graph 去掉 launch 开销后，CPU 侧仍有约 2.5 ms 的工作，与 GPU 时间相当，overlap 之后 $T_{step}$ 约 2.5–3 ms。如果 CPU 工作仍然大于 GPU 时间，就必须减少 CPU 工作本身，overlap 已经无能为力。

**4. Trade-offs**

- CUDA Graph：额外的显存；启动时的捕获时间（延长冷启动，影响 3.11）；batch 需要 pad 到已捕获的大小。
- Async Scheduling：停止判断推迟一步，已结束的请求会多跑一步；与 speculative decoding、结构化输出组合时需要额外同步。
- 把逻辑移到独立进程或 C++ 层，增加了工程复杂度。

**5. Evaluation**

- 用 nsys / torch profiler 看 timeline：GPU 空闲比例、相邻 step 之间的空隙。
- 测量每步 CPU 时间的分解。
- 在不同的 batch 下比较 TPOT 与吞吐：开销与 batch 大致无关，所以 batch 越小，开销占比越高。

**6. Decision**

- decode 场景默认启用 CUDA Graph 与 async scheduling。
- 开启后若 $T_{CPU} > T_{GPU}$，继续减少 CPU 工作本身（增量更新、独立的输出处理进程）。
- 优化优先级按 $T_{ovh}/T_{GPU}$ 的比值决定：对小模型这是第一优先级，对大模型则可以往后放。

### 3.6 Reducing Model Footprint and Memory Traffic

> **场景**：预算只有 2×H100（160 GB），需要部署 Llama-3-70B 做在线服务；另有一个离线批处理任务，只能使用 1 张 H100。

**1. Problem**

BF16 权重约 140 GB：在 2×H100 上，每张卡只剩约 5 GB 给 KV，总共约 3 万 token，8K 上下文只能并发约 3 个请求（浪费，接近不可行）；在 1 张卡上根本放不下（不可行）。

**2. Classification**

- 在Memory Capacity 约束中，权重 $W$ 挤占了几乎所有的 KV 空间。→ **B4**
- 在 Step Time 模型中，TP2 时每张卡每步要读 70 GB 权重，TPOT 下限约 21 ms。→ **B3**

可调的量：$W$（每参数的字节数）、权重放在哪里、显存总量。

**3. Candidate Techniques**

| 方案                                  | 配置        | 每卡权重 | KV 空间            | 8K 并发 | TPOT 下限   | 主要代价                                |
| ------------------------------------- | ----------- | -------- | ------------------ | ------- | ----------- | --------------------------------------- |
| BF16（基线）                          | 2×H100，TP2 | 70 GB    | ~10 GB             | ~3      | ~21 ms      | —                                       |
| FP8 W8A8                              | 2×H100，TP2 | 35 GB    | ~80 GB             | ~30     | ~10 ms      | 少量 Quality，需要硬件支持              |
| FP8 W8A8 + FP8 KV                     | 2×H100，TP2 | 35 GB    | ~80 GB（容量翻倍） | ~60     | ~10 ms      | 同上，并需评估 KV 精度                  |
| INT4 weight-only（AWQ / GPTQ）        | 1×H100      | ~38 GB   | ~37 GB             | ~14     | ~11 ms      | Quality 损失更大；大 batch 下反量化开销 |
| Weight Offloading（BF16，卸载 80 GB） | 1×H100      | 60 GB    | 极少               | —       | ~1.6 s/step | 每步都要通过 PCIe 传 80 GB              |
| 换用 2×H200（加资源）                 | 2×H200，TP2 | 70 GB    | ~130 GB            | ~50     | ~15 ms      | 成本                                    |

其他可选：Prompt Compression 减小 $L_{in}$；Approximate KV Compression 减小 $\bar{c}$。

**4. Trade-offs**

- T5：量化越激进，Quality 风险越大，而且风险依赖于任务（推理、代码、多语言通常更敏感）。
- weight-only 量化只减少字节、不加速计算：在 decode 的 memory-bound 区间几乎等比例加速；在 prefill 或大 batch 的 compute-bound 区间，反量化开销可能让它比 FP16 更慢。
- Weight Offloading：权重每步都要用，所以每一步都要承担 PCIe 传输，每步至少约 1.6 s。即使像 [FlexGen][flexgen] 那样把 KV 也一起卸载、把 batch 做到几百，吞吐也只有每秒一两百 token；而同一张卡上的 INT4 方案在 batch 14 时就能达到约 600 tok/s。

**5. Evaluation**

- 在目标任务上评估 Quality，而不仅仅是 perplexity。
- 画出每种配置的吞吐–时延曲线，计算满足 SLO 时的 $/1M tokens。
- 区分 prefill 主导与 decode 主导的负载，分别测试。

**6. Decision**

选择精度的规则来自 Step Time 模型：**memory-bound 的瓶颈要减少字节，compute-bound 的瓶颈要低精度计算**。

- 在线、时延敏感：2×H100 + FP8 W8A8 + FP8 KV。
- 极度压缩成本、batch 较小、可接受一定的质量损失：1×H100 + INT4 weight-only，上线前严格评估。
- 离线批处理且不允许任何质量损失：Weight Offloading 配合非常大的 batch，或者干脆等待更多的 GPU。
- Quality 是硬约束时：花钱，增加资源（H200 或更多 GPU）。

### 3.7 Accelerating Autoregressive Decoding

> **场景**：IDE 中的代码补全，Llama-3-70B，TP4。每个 replica 的并发很低（$b$ 约 4–8）。SLO：200 token 的补全在 1.5 s 内完成，即 TPOT 需要在 6 ms 左右。观测：TPOT 约 13 ms，GPU 的算力利用率只有百分之几。

**1. Problem**

违约；资源却很空闲。

**2. Classification**

按 Step Time 模型，每张卡每步读 35 GB 权重，约 10.4 ms，加上开销约 12–13 ms。这是**与负载无关的下限**：降低负载不会让 TPOT 变快，增大 batch 只会提高吞吐。→ **B8 + B3**

可调的量：$\tau$（每产出一个 token 就要读一遍全部权重，即串行步数）。另外两条路：减少每步读取的字节 $W$（量化），或者让更多的带宽服务一个 token（更大的 TP，即增大 $t$）。

**3. Candidate Techniques**

| 技术                                              | 算子 · 作用的项                   | 作用                                   |
| ------------------------------------------------- | --------------------------------- | -------------------------------------- |
| Speculative Decoding（n-gram + EAGLE 类 drafter） | Speculate · $\tau$                | 每步产出 $\tau>1$ 个 token             |
| FP8 权重                                          | Approximate · $W$                 | 下限从约 10.4 ms 降到约 5.2 ms         |
| TP8                                               | Partition · $W/t$                 | 下限减半，但 all-reduce 增加，GPU 翻倍 |
| CUDA Graph、custom all-reduce、kernel fusion      | Eliminate · $T_{ovh}$、$T_{comm}$ | 让实际步时逼近下限                     |

估算 Speculative Decoding 的效果：设 $k=4$、$\alpha=0.8$，则 $\tau\approx3.4$。验证时一个 batch 有 $8\times5=40$ 个 token，仍远低于 roofline 的拐点，步时约 12.5 ms；EAGLE 类 drafter 只有约一层，4 次 draft 约 2 ms。每轮约 14.5 ms 产出 3.4 个 token，TPOT 约 4.3 ms，加速约 3 倍。代码补全中大量内容是重复或可以从上下文复制的，$\alpha$ 往往较高。

**4. Trade-offs**

T8 是这里的核心：推测只有在算力有余量时才是免费的。考虑高峰期 $b=128$、上下文 2K：

- 不开启推测：每步约 17 ms（memory-bound），吞吐约 7,500 tok/s。
- 开启推测（$k=4$）：验证 $128\times5=640$ 个 token，越过了拐点，变成 compute-bound，每步约 45 ms，加上 draft 约 47 ms。
  - $\alpha=0.8$ 时 $\tau\approx3.4$，吞吐约 9,200 tok/s，仍有收益；
  - $\alpha=0.6$ 时 $\tau\approx2.3$，吞吐约 6,300 tok/s，**反而低于不开启**。

其他代价：draft 模型或 drafter 占用显存；KV 槽位的预留与回滚；与 CUDA Graph、async scheduling、结构化输出组合的复杂度。

**5. Evaluation**

- 在真实流量上测量 $\alpha$，并按内容类型分开统计（补全新代码 vs 修改已有代码）。
- 画出"加速比 vs batch size"曲线，找到收益转负的拐点。
- 高峰期开启 / 关闭推测，比较 Goodput。

**6. Decision**

- 启用 speculative decoding，按负载动态调整 $k$：$b\le16$ 时 $k=4$，$16<b\le64$ 时 $k=2$，更高时关闭（具体阈值由上面的曲线决定）。
- 质量评估通过后叠加 FP8 权重。
- 只有在 TPOT 仍然达不到要求时，才考虑 TP8，因为它让每个 token 的 GPU 成本翻倍。

### 3.8 Scaling Model Execution Across GPUs

> **场景**：部署一个 DeepSeek-V3 级别的 MoE 模型（总参数约 671B，激活约 37B，MLA，256 个路由专家、每 token 激活 8 个），面向高吞吐 API。硬件为 H100 节点（每节点 8 卡，节点内 NVLink，节点间 8×400 Gb/s RDMA）。

**1. Problem**

先是不可行，然后是浪费。

**2. Classification**

- **容量**：FP8 权重约 671 GB，已经超过单个 H100 节点的 640 GB，更不用说 KV。→ **B4**，必须跨节点（或使用 H200 节点）。
- **专家的效率**：decode 时，每个专家收到的 token 数约为
  $$
  \text{tokens per expert} \approx \frac{N_{rank}\times b_{rank}\times k_{top}}{E}
  $$
  如果只用 8 张卡、每张卡 batch 64，每个专家每步只有 $512\times8/256=16$ 个 token。FP8 下算术强度约 $2\times16=32$ FLOP/B，远低于约 590 FLOP/B 的拐点，专家 GEMM 严重 memory-bound。→ **B3**
- **通信**：每层两次 all-to-all（dispatch 与 combine）。→ **B5**
- **失衡**：专家的热度不均，最慢的 rank 决定整层的时间；DP-attention 下，各 rank 的 attention 负载不均同样会拖慢所有人。→ **B10**
- **MLA 与 TP 的冲突**：MLA 的所有 head 共享一份 latent KV，TP 切分 attention 时 KV 无法按 head 切开，会被复制到每个 rank 上。

可调的量：并行配置、通信与 kernel 的实现、互联带宽 $B_{net}$，以及故障的影响范围。

**3. Candidate Techniques**

| 技术                                               | 算子 · 作用的项                  | 作用                                                         |
| -------------------------------------------------- | -------------------------------- | ------------------------------------------------------------ |
| Wide EP + DP-attention                             | Partition · 每专家 batch         | attention 用 DP 避免 KV 复制；大规模 EP 增大每个专家的 batch |
| Collective Communication Optimization（如 DeepEP） | Specialize · $T_{comm}$          | prefill 用高吞吐 kernel，decode 用低延迟 kernel              |
| Compute–Communication Overlap（DBO / TBO）         | Overlap · $T_{comm}$             | 一个 micro-batch 通信时，另一个计算                          |
| Expert Load Balancing（冗余专家 + 重新放置）       | Relocate · 各 rank 的负载        | 消除专家热点                                                 |
| Load-aware Routing（跨 DP rank 平衡 token 与 KV）  | Relocate · $\rho_j$              | 避免 attention 侧的失衡                                      |
| P/D 分别配置                                       | Specialize · co-batched work     | prefill 与 decode 使用不同规模的 EP（见 3.9）                |
| Attention–FFN Disaggregation                       | Specialize · compute / memory 项 | attention 与专家分开放置、分别扩缩容                         |
| 机柜级 NVLink 域                                   | Provision · $B_{net}$            | wide EP 完全在 NVLink 内完成                                 |
| FlashMLA 等专用 kernel                             | Eliminate · attention 的访存     | MLA 的 attention 效率                                        |

如果把规模扩大到上百张卡：例如 144 个 rank、每个 rank 的 batch 为 128，加上 32 个冗余专家，每个专家每步约有 $18432\times8/288\approx512$ 个 token，算术强度越过拐点，专家 GEMM 变成 compute-bound。这就是 wide EP 的核心收益。DeepSeek 公开的推理系统中，prefill 与 decode 分别使用了不同规模的 EP，decode 达到上百张卡，并配合冗余专家与双 micro-batch 重叠。[DeepSeek Inference System][deepseek-infra]

**Dense 模型的简化版本**：70B 模型在 8 张卡上，TP8 与 2×TP4 怎么选？TP8 的 TPOT 下限约 5.2 ms，且一份权重对应约 460 GB 的 KV 空间；2×TP4 每个 replica 的 TPOT 下限约 10.4 ms，总 KV 空间约 320 GB，但没有 8 卡 all-reduce 的开销，每卡吞吐通常更高。前者用于时延优先，后者用于吞吐优先。

**4. Trade-offs**

- T10：EP 越大，每个专家的 batch 越大，但 all-to-all 的参与者越多，同步越难，一张卡故障就会让整个组不可用（Supply）。
- 冗余专家占用显存；重新放置要移动权重。
- DBO / TBO 把 batch 一分为二，每个 micro-batch 的效率下降，并需要更多显存。
- 部署单元越大，扩缩容的粒度越粗。

**5. Evaluation**

- 每层的时间分解：attention、dispatch、专家 GEMM、combine。
- 专家负载的直方图，以及各 rank 每步时间的 max / mean。
- 扩展曲线：每 GPU 吞吐随 EP 规模的变化，以及 TPOT 随负载的变化。

**6. Decision**

- 大规模 MoE：DP-attention + wide EP + EPLB + DBO / TBO + 专用通信库；prefill 与 decode 分别配置；部署单元的大小按"每个专家需要的 batch"与"可接受的故障影响范围"共同决定。
- 70B 以内的 dense 模型：节点内 TP，节点间 DP。

### 3.9 Disaggregating Prefill and Decode

> **场景**：长文档分析 API，Llama-3-70B，$L_{in}\approx16\text{K}$，$L_{out}\approx500$。SLO：P99 TTFT ≤ 2 s，P99 TPOT ≤ 40 ms。按 3.2 的方法启用了 chunked prefill，但在目标负载下，任何 budget 都无法同时满足两个 SLO。

**1. Problem**

违约；两个 SLO 不可兼得。

**2. Classification**

- 共置部署 + chunked prefill：要保持 TPOT ≤ 40 ms，budget 约需降到 256，每个混合 step 约 25 ms，16K prompt 需要 64 步，仅 prefill 就约 1.6 s；再加上排队，P99 TTFT 超过 2 s。反过来，增大 budget 会让 TPOT 违约。**调度层面的 Pareto 曲线与 SLO 框没有交点。** → **B7**，并且已经无法在调度层面解决。
- 两个阶段想要的配置也不同：prefill 是 compute-bound，希望更高的 TP 来缩短 TTFT；decode 是 memory-bound，希望尽量大的 batch。

可调的量：两个阶段放在哪里、传输 KV 的网络带宽，以及 P:D 比例随时间的变化。

**3. Candidate Techniques**

| 技术                                           | 算子 · 作用的项                   | 作用                                 |
| ---------------------------------------------- | --------------------------------- | ------------------------------------ |
| P/D Disaggregation                             | Specialize · co-batched work      | 两阶段在不同的资源池中执行，互不干扰 |
| KV Transfer（GPUDirect RDMA，逐层流水）        | Relocate · $T_{xfer}$             | 交接 KV，传输与 prefill 计算重叠     |
| Multi-NIC Aggregation、Topology-aware Transfer | Partition / Relocate · $T_{xfer}$ | 降低 $T_{xfer}$                      |
| KV Cache Quantization（FP8）                   | Approximate · $s_{kv}$            | 传输量减半，decode 端的 batch 翻倍   |
| SLO-aware Capacity Planning（P:D 比例）        | Provision · P:D 比例              | 按负载确定比例                       |
| 动态调整 P:D（例如 Dynamo Planner）            | Provision · P:D 比例（随时间）    | 负载构成变化时重新分配               |
| Shared KV Store（可选）                        | Tier · $L_{hit}$                  | 同时支持 prefill 端的前缀复用        |

**估算传输成本**：16K prompt 的 KV 约 5.4 GB。一张 400 Gb/s 网卡（约 50 GB/s）需要约 107 ms；4 张网卡聚合约 27 ms；逐层流水时大部分可以藏在 prefill 计算之后。而 prefill 本身约 1.35 s，传输只占其 2%–8%。但如果网络只有 25 GbE（约 3 GB/s），传输需要约 1.7 s，分离反而不可行。注意 $T_{xfer}/T_{prefill}$ 与 $L_{in}$ 几乎无关（两者都与长度成正比），它与 1.5 中的比值是同一个量（取倒数，并按网卡与 GPU 的数量比例换算）。

**估算 P:D 比例**：

- Prefill 实例（TP4）：每条请求约 1.35 s，约 0.74 req/s。
- Decode 实例（TP4，BF16 KV）：上下文约 16.5K 时 $b\approx30$，每步约 22.5 ms，500 个 token 约 11 s，约 2.7 req/s。
- 所以 P:D ≈ 3.6 : 1。如果负载变成普通对话（$L_{in}\approx1\text{K}$），比例会完全倒过来。

**4. Trade-offs**

- T7：P:D 比例是刚性的，负载构成变化时，一侧排队、另一侧闲置（B10）。
- 粒度问题（T10）：实例很少时，比例无法精确匹配。例如只有 3 个实例，就无法实现 3.6 : 1，取整带来的浪费可能抵消分离的收益。
- prefill 端要持有 KV 直到 decode 端接收完成；decode 端满了时，prefill 端会被阻塞，需要 backpressure。
- 故障处理要考虑两端与传输中的状态。

**5. Evaluation**

- 指标：每 GPU 的 Goodput，即同时满足两个 SLO 的请求率除以 GPU 数。[DistServe][distserve]
- 对比：共置 + chunked prefill vs 分离部署在不同 P:D 下的表现。
- 敏感性分析：$L_{in}$ / $L_{out}$ 分布的漂移、网络带宽（用限速模拟）。

**6. Decision**

同时满足以下条件时采用 P/D 分离：

1. TTFT 与 TPOT 的 SLO 都很严格，并且调度层面找不到可行点；
2. prompt 较长，prefill 占比大；
3. $T_{xfer}$ 远小于 TTFT 预算（需要 RDMA 级别的互联）；
4. 流量足够大，每个池都有多个实例，比例取整的浪费可以忽略。

否则继续使用 chunked prefill。负载构成会漂移时，配合动态的 P:D 调整。

### 3.10 Allocating GPUs Across Models and Requests

> **场景**：公司内部的推理平台。(a) 有 200 个基于 Llama-3-8B 的 LoRA 微调模型，分属不同团队，大多数流量很小，目前每个单独部署；(b) 有 3 个基础模型（8B、70B、一个代码模型），流量高峰出现在一天中的不同时段；(c) 交互式产品流量（SLO 严格）与批量评测任务（只要吞吐）共享集群。某天一个评测任务一次性提交了 5 万条长 prompt 请求，交互流量的 TTFT 从 300 ms 涨到 8 s。

**1. Problem**

浪费（200 个独立部署大多空闲）与违约（交互流量被批量任务淹没）。

**2. Classification**

- 200 个独立部署：每个都要为自己的峰值预留容量，平均利用率极低。→ **B10**（资源总量够，分布不合理）
- 批量任务淹没交互流量：同一个队列、同一个 batch 中，长 prompt 的批量请求挤占了交互请求。→ **B7**（租户间的干扰）+ **B1**

可调的量：模型、adapter 与租户放在哪里，以及共享资源上的执行顺序。

**3. Candidate Techniques**

| 技术                                                | 算子 · 作用的项                | 作用                                             |
| --------------------------------------------------- | ------------------------------ | ------------------------------------------------ |
| Multi-LoRA Serving（adapter 分页 + SGMV 类 kernel） | Amortize · $W$                 | 200 个 adapter 合并到少数几个基础模型 replica 上 |
| Adapter-aware Routing                               | Relocate · adapter 命中        | 请求优先发往已加载对应 adapter 的 replica        |
| Multi-model Placement（统计复用）                   | Amortize · 峰值余量            | 峰值时段不同的模型共享 GPU                       |
| 模型休眠 / 快速加载                                 | Tier · $W$ 的驻留              | 冷门模型不常驻显存                               |
| Priority Scheduling + Preemption                    | Reorder · $T_{queue}$ 的分配   | 交互流量优先，批量请求可被抢占                   |
| Token-based Fair Scheduling（VTC）                  | Reorder · 租户间的 $T_{queue}$ | 同一优先级内，按 token 服务量保证租户公平        |
| 每租户配额（Admission Control）                     | Shape · $\lambda$              | 在入口处限制单个租户的突发                       |
| Heterogeneity-aware Routing                         | Relocate · 单位成本            | 批量任务发往更便宜或更旧的 GPU                   |

估算 adapter 的大小：rank 16、作用于 8B 模型全部 linear 层的 LoRA，参数约 4,200 万，BF16 约 84 MB。200 个 adapter 约 17 GB，完全可以放在 CPU 内存中，热门的几十个常驻显存。

**4. Trade-offs**

- T9：共享提高了利用率，但租户之间的干扰需要靠调度来隔离；对 SLO 极其严格的大租户，独立部署（隔离）可能仍然更合适。
- 一个 batch 中 adapter 越多越分散，LoRA 计算的效率越低；不同 rank 的 adapter 混合会进一步增加 kernel 复杂度。
- 冷门 adapter 第一次被请求时需要加载，TTFT 增加。
- 抢占批量请求意味着浪费已完成的工作；公平调度可能降低总吞吐与缓存命中率。

**5. Evaluation**

- 批量突发下交互流量的 P99 TTFT。
- 批量任务的完成时间。
- 达到相同 SLO 所需的 GPU 数量（合并比）。
- adapter 的命中率与加载延迟分布。
- 公平性：各租户获得的服务量之差。

**6. Decision**

- 长尾 adapter 通过 Multi-LoRA 合并；流量持续很高的少数 adapter 可以把权重合并进基础模型，单独部署。
- 两级调度：优先级（交互 > 批量，批量可被抢占）+ 同级内的 VTC 公平；Frontend 设置每租户配额。
- 批量任务作为"填充负载"使用交互流量留下的空闲容量，这也正好消化了 3.11 中为突发预留的余量。

### 3.11 Handling Dynamic Workloads

> **场景**：一个消费级聊天应用，流量有约 4 倍的日内峰谷差，还有不可预测的突发（例如被社交媒体转发后，2 分钟内流量涨到 3 倍）。每个 replica 是 70B、TP4。观测：日常高峰靠定时扩容可以应付，但每次突发都会带来 5–10 分钟的 SLO 违约；如果按突发预留容量，成本翻倍。

**1. Problem**

突发期违约；按峰值预留则严重浪费。

**2. Classification**

按 Supply 模型，$N_{ready}(t)$ 落后于需求 $T_{scale}$。分解一次扩容的时间：

| 步骤                                       | 耗时       |
| ------------------------------------------ | ---------- |
| 申请机器（云上按需申请，高峰期还可能失败） | 3–5 min    |
| 拉取镜像                                   | 1–2 min    |
| 从对象存储加载 140 GB 权重（约 1 GB/s）    | ~2.5 min   |
| 初始化、编译、CUDA Graph 捕获、预热        | ~1 min     |
| **合计**                                   | **~8 min** |

在这 8 分钟里，$\rho>1$，Queueing 模型中的 $1/(1-\rho)$ 让所有请求一起违约。→ **B11 + B1**，以及 T6（余量即成本）。

可调的量：$T_{scale}$、到达的突发度 $c_a$、预留的余量。

**3. Candidate Techniques**

| 技术                                                             | 算子 · 作用的项              | 作用                                                                   |
| ---------------------------------------------------------------- | ---------------------------- | ---------------------------------------------------------------------- |
| Fast Model Loading（本地 NVMe 缓存、各 rank 并行加载自己的分片） | Relocate · $T_{scale}$       | 权重加载从约 2.5 min 降到十几秒                                        |
| 从运行中的实例复制权重（RDMA / NVLink）                          | Relocate · $T_{scale}$       | 不依赖存储带宽                                                         |
| 编译缓存、CUDA Graph 缓存                                        | Eliminate · $T_{scale}$      | 初始化从约 1 min 降到秒级                                              |
| Warm Pools（预先申请好的节点、休眠的实例）                       | Provision · $T_{scale}$      | 省去申请机器与拉取镜像；休眠实例唤醒时只需把每卡 35 GB 权重从 CPU 搬回 |
| Predictive Autoscaling                                           | Speculate · $N_{ready}$      | 按日周期提前扩容                                                       |
| Reactive Autoscaling（基于队列与 TTFT，而非 GPU 利用率）         | Provision · $N_{ready}$      | 处理不可预测的部分                                                     |
| Admission Control + 降级（缩短 max_tokens、免费用户改用小模型）  | Shape · $\lambda$            | 扩容完成前的安全阀                                                     |
| Priority Scheduling                                              | Reorder · $T_{queue}$ 的分配 | 过载期间优先保证付费用户                                               |
| Live Request Migration                                           | Relocate · $\rho_j$          | 新实例上线后，从满载的旧实例迁移请求                                   |
| Graceful Shutdown（排空 + 迁移）                                 | Recover · 计划内下线         | 缩容时不中断请求                                                       |
| SLO-aware Capacity Planning                                      | Provision · 基线与余量       | 确定基线容量与突发余量                                                 |

Warm Pool 的大小可以这样估计：

$$
N_{warm} \approx \frac{\text{max demand growth within } T_{scale}}{\mu_{replica}}
$$

$T_{scale}$ 越短，需要的 Warm Pool 越小。所以应该**先缩短 $T_{scale}$（纯工程改进），再决定预留多少**。例如流量 2 分钟内从 10 个 replica 的量涨到 30 个：$T_{scale}=8$ min 时，需要预先准备 20 个 replica；$T_{scale}$ 降到 1 min 以内时，大约只需要 10 个。

**4. Trade-offs**

- T6：Warm Pool 本身就是闲置成本。缓解方式是让批量任务使用这部分容量（见 3.10），突发时抢占它们。
- Predictive 的预测错误：要么浪费，要么违约。
- 降级影响用户体验。
- 迁移需要带宽，并有实现复杂度。
- 扩缩容需要冷却时间与滞回，避免振荡。

**5. Evaluation**

- 回放包含突发的历史 trace，统计违约分钟数与 GPU 小时数。
- 画出"成本 vs 余量"曲线，找到满足 SLO attainment 的最小余量。
- 实测 $T_{scale}$ 的各个组成部分，确认优化落在了最耗时的步骤上。

**6. Decision**

1. 先把 $T_{scale}$ 压到 1 分钟以内：节点上缓存镜像与 checkpoint，各 rank 并行加载，复用编译缓存。
2. 日周期用 Predictive Autoscaling；不可预测的部分用 Reactive + Warm Pool，Warm Pool 平时承载可抢占的批量任务。
3. Admission Control 与降级作为扩容完成前的安全阀。
4. 缩容时排空或迁移，不中断请求。

### 3.12 Maintaining Service Reliability

> **场景**：一个由数十个节点组成的推理集群，replica 为 TP8。某天一张 GPU 出现硬件错误，进程卡在 NCCL all-reduce 中，并没有崩溃。心跳由一个独立线程发送，所以 Discovery 一直显示该 replica 就绪，Router 继续向它发送请求。直到 10 分钟后人工介入，期间约 300 个在途请求全部丢失（其中一些是已经生成了 2 万 token 的 agent 长任务），客户端从头重试，又给其他 replica 带来一波负载高峰。

**1. Problem**

违约；可用性下降；大量已完成的工作丢失。

**2. Classification**

- **Supply 减少**：一个 replica 失效，$N_{ready}$ 下降。→ **B11**
- **检测缺口**：liveness（进程活着）≠ readiness（可以接单）≠ progress（真的在推进）。心跳线程活着，但调度循环已经卡住，系统用了错误的信号判断可用性。
- **状态丢失**：在途请求从头重试，已经完成的生成全部重做。→ **B9**
- **级联**：重试风暴让其他 replica $\rho$ 上升。→ **B1**

大规模集群中这并不罕见：公开报告显示，上万张 GPU 的训练集群平均每几个小时就会出现一次意外中断。[Llama 3][llama3] TP / EP 组越大，一张卡的故障影响的范围就越大。

可调的量：故障的检测时间、恢复时间与丢失的工作，以及流量的重新路由。

**3. Candidate Techniques**

| 技术                                                                   | 算子 · 作用的项           | 作用                                   |
| ---------------------------------------------------------------------- | ------------------------- | -------------------------------------- |
| 基于进度的 Readiness Probe（如最近 N 秒完成的 step 数、合成探测请求）  | Recover · 检测时间        | 检测"活着但不推进"                     |
| NCCL 超时与看门狗                                                      | Recover · 检测时间        | 把挂起变成可检测的崩溃                 |
| Leases（心跳来自调度循环本身，而不是独立线程）                         | Recover · 检测时间        | 卡住的实例无法续租，租约过期后自动下线 |
| List/Watch                                                             | Recover · 传播延迟        | 下线信息快速传到所有 Router            |
| Router 的被动健康检查（连续超时则剔除）、尚未输出的请求换 replica 重试 | Recover · 检测时间        | 不依赖 Discovery 的第二道防线          |
| Stateful Recovery（prompt + 已输出 token 重新 prefill）                | Recover · 丢失的工作      | 在其他 replica 上从断点继续生成        |
| Shared KV Store / Prefix Caching                                       | Tier · 恢复时的 $L_{hit}$ | 恢复时载入 KV，而不是重算              |
| Graceful Shutdown、Live Migration                                      | Recover · 计划内下线      | 计划内事件（升级、spot 回收）不丢请求  |
| Fast Model Loading、Warm Spare                                         | Provision · $N_{ready}$   | 尽快恢复容量                           |
| Admission Control、客户端重试预算                                      | Shape · $\lambda$         | 防止容量下降引发级联过载               |
| Large-group Fault Tolerance（缩小组、弹性 EP）                         | Recover · 故障影响范围    | 缩小故障影响范围                       |

Stateful Recovery 有一个很自然的落点：**Frontend**。它本来就记录着 prompt 与已经流式输出的所有 token。Engine 失效后，Frontend 把"prompt + 已输出的 token"作为新的输入、把剩余的 max_tokens 作为新的上限，重新派发到其他 replica，客户端看到的只是一次短暂的停顿。如果有 Shared KV Store，新 replica 可以直接载入 KV；否则就重算。按 3.3 中 70B / TP4 的估算，2 万 token 的上下文重算约需 1.7 s，而从头生成 2 万 token 需要数分钟。

**4. Trade-offs**

- 健康检查过于敏感会误杀正常但繁忙的 replica（例如正在处理一个很长的 prefill），这需要合理的阈值。
- 重算需要时间与算力；保存 KV replica 需要存储与带宽。
- 断点续传要求客户端协议支持。
- 缩小 TP / EP 组可以缩小故障影响范围，但会降低效率（T10）。
- N+1 冗余是持续的成本。

**5. Evaluation**

- 混沌测试：注入 GPU 故障、NCCL 挂起、网络分区、进程被杀。
- 指标：检测时间、恢复时间、丢失的 token 数、恢复期间的 SLO 违约、全年可用性。

**6. Decision**

1. readiness 基于进度，并配置 NCCL 超时，目标是在约 30 秒内检测出故障。
2. Router 侧增加被动健康检查，作为第二道防线。
3. 由 Frontend 驱动的断点续传：有 Shared KV Store 就载入，没有就重算。
4. 计划内事件一律排空或迁移。
5. 每个资源池保留 N+1 的余量；TP / EP 组的大小同时考虑效率与故障影响范围。

### 3.13 Bonus：一个没有列出的新问题

最后用一个上面没有出现过的问题，检验这套方法能否迁移：**服务长思维链的推理模型**。

> **场景**：一个推理模型，平均输出 15K token（以前的对话模型约 500），并且输出长度从几百到几万都有可能。

我们不需要为它新建一套知识，只需要问：**Workload 变了什么？哪些项会因此变成主导？**

| Workload 的变化               | 影响的项                       | 瓶颈   | 已有技术的价值变化                                              |
| ----------------------------- | ------------------------------ | ------ | --------------------------------------------------------------- |
| $L_{out}$ 增大 30 倍          | E2E $\approx L_{out}\cdot$TPOT | B8、B3 | Speculative Decoding、FP8 权重的价值上升                        |
| KV 在 **decode 期间**大量增长 | Memory Capacity                | B4     | 乐观接收的风险上升，抢占发生在生成中途；KV 量化、压缩的价值上升 |
| 输出长度方差极大              | Queueing 模型中的 $c_s$        | B1     | 尾延迟恶化；SJF 依赖的长度预测更难                              |
| 被抢占请求的上下文很长        | T3                             | B4     | recompute 代价很高，应改用 swap / offload                       |
| prefill 占比相对变小          | P:D 比例                       | B10    | P/D 分离的收益下降，大部分资源都在 decode 端                    |
| 每个请求运行时间长达数分钟    | Supply                         | B11    | 故障时丢失的工作更多，Stateful Recovery 的价值上升              |

于是对策几乎可以直接"推导"出来：

1. **Step Time 与 $\tau$**：Speculative Decoding（推理文本中有大量可预测的片段）、FP8 / FP4 权重与 FP8 KV。还可以研究对思维链部分做 KV 压缩（T5，需要评估质量）。
2. **Memory Capacity 与调度**：按预测长度保守地接收请求，预留增长空间；抢占使用 swap 而不是 recompute；必要时用 Live Migration 在 replica 之间平衡长请求。
3. **放置**：重新评估 P/D 分离。prefill 占比小时，分离的收益可能不足以抵消其复杂度。
4. **Supply**：长请求让 Stateful Recovery 与 Graceful Shutdown（排空可能需要几分钟）变得重要，迁移比等待更可行。

这正是本文的目标：**新问题不需要新的清单，只需要沿着 Workload 的变化 → 项 → 瓶颈 → 可调的量 → 算子这条链路重新走一遍。**

## Summary

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart LR
    S[Symptom] -->|"Six relations"| B["Bottleneck B1–B11"]
    B -->|"Causal graph"| V["Quantities W, s_kv, λ, τ, ..."]
    V -->|"13 operators"| T[Techniques]
    T -->|"Tensions T1–T10"| E["Evaluation under real workload"]
    E --> R[Decision rule]
```

- **问题空间是有限的**：所有问题都是违约、浪费、不可行三种形态之一，根因都落在六个关系中的某一项上，即 B1–B11 这 11 类瓶颈。
- **技术空间是有限的**：所有技术都是 13 个算子对这些项所做的变换。
- **副作用是可预测的**：不同的项共享同一些量（$b$、$W$、$s_{kv}$、$\rho$），于是产生 T1–T10 这 10 组基本矛盾。
- **判断收益的原则只有一条**：用 slack 资源换 binding 资源。一项技术是否有效，取决于它消耗的资源在目标 workload 下是否有余量。
- **代价阶梯**：消除实现浪费 → 重新安排时间与空间 → 无损减少工作量 → 增加资源 → 有损近似 → 整形需求。

## Appendix: Component 视角的索引

为了与前文的 component 架构对应，下面按 component 列出技术、它们主要涉及的关系，以及在本文中的案例。各项技术的详细剖析见 [Technique Landscape](./inference-systems-optimization-technique-landscape.md)。

| Component       | 技术                                                                                                                                                  | 主要涉及的关系                                                | Case                 |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | -------------------- |
| Frontend        | Batch Tokenization、Incremental Detokenization、Token Streaming、Admission Control、Backpressure、Request Cancellation、Efficient Structured Decoding | Request Latency（$T_{fe}$）、Queueing                         | 3.1                  |
| Router          | Load-aware Routing、Cache-aware Routing、Heterogeneity-aware Routing、Adapter-aware Routing                                                           | Queueing（$\rho_j$）、Request Latency（$L_{hit}$）            | 3.4、3.8、3.10       |
| Scheduler       | Continuous Batching、Chunked Prefill、Adaptive Token Budgeting、Cache-aware Scheduling、Priority / Length / SLO-aware、Fair Scheduling、Preemption    | Request Latency（co-batched work）、Queueing、Memory Capacity | 3.2、3.3、3.4、3.10  |
| KV Manager      | Paged KV Management、Prefix Indexing、Block Sharing、Cache Replacement、KV Offloading、KV Cache Quantization                                          | Memory Capacity、Request Latency（$L_{hit}$）                 | 3.3、3.4             |
| Executor        | Low-overhead Worker Dispatch、IPC Optimization、Asynchronous Execution                                                                                | Step Time（overhead 项）                                      | 3.5                  |
| GPU Workers     | Sequence Packing、Graph Compilation、CUDA Graphs、Kernel Fusion、Attention Kernels、Quantization、Weight Offloading、Collective Communication         | Step Time、Memory Capacity                                    | 3.5、3.6、3.7、3.8   |
| Cluster Manager | Autoscaling、SLO-aware Capacity Planning、Topology / Heterogeneity-aware Placement、Warm Pools、Graceful Shutdown                                     | Supply、Throughput & Cost                                     | 3.8、3.9、3.11、3.12 |
| Discovery       | Readiness Probes、Leases、List/Watch                                                                                                                  | Supply                                                        | 3.12                 |
| Shared KV       | KV Transfer、Shared KV Store、Tiered Caching、KV Prefetching、Topology-aware Transfer、Multi-NIC Bandwidth Aggregation                                | Request Latency（$L_{hit}$、$T_{xfer}$）                      | 3.4、3.9             |

原表中"Level 5"的编号 5.1–5.12 与本文 Level 3 的 3.1–3.12 一一对应。

[deepseek-infra]: https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md
[distserve]: https://arxiv.org/abs/2401.09670
[flexgen]: https://arxiv.org/abs/2303.06865
[llama3]: https://arxiv.org/abs/2407.21783
