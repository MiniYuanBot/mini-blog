---
title: "Optimizing LLM Inference Systems"
description: "A problem-driven view of the LLM Inference Systems."
published: 2026-11-22
featured: true
# draft: true
tags: ["llm", "inference-system"]
lang: zh-CN
---

作为 [前一篇文章](/explorations/understanding-llm-inference-systems) 的姊妹篇，我们会在本文中，从 problem-driven 的视角梳理和分析 Inference Systems 中的常见优化技术。

## Level 0: Black Box

我们沿用前文的 Black Box 视角与两种形式的 objectives。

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

## Level 1: Problem Space

同一轮 decode 可以让多条请求各生成一个 token。对其中一条请求，这一轮的耗时决定它要等多久才能看到下一个 token。对整个副本，同样长的时间里交付了多少 token，还取决于这一轮有多少条请求一起跑。这里的副本（replica）指能独立服务请求的一份模型实例，可以占用一张或多张 GPU。

图中有两条路径。沿着请求看，先在队列里等，再经历 prefill 和逐轮 decode，得到首 token、后续 token 和整条请求的时延。沿着集群看，显存限制每轮能容纳的请求数，步时决定每秒能跑多少轮，就绪副本数决定总服务能力。把这些量与实际到达的流量、计费时长放在一起，才能估算吞吐与成本，并用 Level 0 的 SLO 判断有多少请求达标。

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

    MC -->|"Decode batch b"| ST
    ST -->|"Service rate μ_replica"| Q
    S -->|"Ready replicas"| Q
    ST -->|"T_step"| L
    Q -->|"T_queue"| L
    ST -->|"T_step"| TC
    MC -->|"Decode batch b"| TC
    S -->|"Ready / billed replicas"| TC
    L --> M[Metrics]
    TC --> M
```

### 符号约定

下标 $i$ 表示请求，$j$ 表示副本，$t$ 表示时刻。时间统一用秒，字节写作 B。上横线表示均值，取哪些请求或哪些步来平均，由相应公式说明。

| 符号 | 含义与单位 |
| --- | --- |
| $b$，$b_{max}$ | $b$ 是一个副本在当前步调度的 decode 请求数（条）。$b_{max}$ 是给定上下文长度和显存预算时，这个副本能同时容纳的请求数上限（条）。 |
| $n_p$，$\tau$ | $n_p$ 数整步合计处理的 prefill token。$\tau$ 数**每条 decode 请求每步**平均确认的输出 token，普通自回归解码取 1。 |
| $c_i$，$\bar c$，$\mathcal R$ | $c_i$ 是请求 $i$ 已缓存的上下文长度（token）。$\mathcal R$ 是 KV 驻留在显存中的请求集合，$\bar c$ 是这些请求的平均缓存长度。 |
| $L_{in}$，$L_{hit}$，$L_{out}$ | 一条请求的输入长度、其中可复用 KV 的前缀长度、最终输出长度，均按 token 计。$\bar L_{out}$ 是每条请求的平均输出长度。 |
| $P$，$P_{act}$，$F_{attn}$ | $P$ 是模型总参数量，$P_{act}$ 是一个 token 实际用到的线性层参数量。$F_{attn}$ 是本步 attention 中打分、加权求和等额外运算的浮点运算量（FLOP）。 |
| $W$，$s_{kv}$ | 切分前，一份模型的权重共占 $W$ B，每缓存一个上下文 token 的各层 key 和 value 共占 $s_{kv}$ B。 |
| $C$，$B_{mem}$，$B_{net}$ | 单卡在所用精度下的峰值算力（FLOP/s）、单卡显存带宽（B/s）、设备间互联带宽（B/s）。 |
| $\eta_c$，$\eta_m$，$\eta_{cap}$ | 实际能用到的峰值算力比例、显存带宽比例，以及扣除碎片等损失后可分配的显存容量比例。 |
| $M$，$M_{act}$，$d_{TP}$ | $M$ 是单卡显存容量（B），$M_{act}$ 是单卡上激活、工作区和 CUDA Graph 等运行时占用（B）。$d_{TP}$ 是张量并行（TP）组的 GPU 数。 |
| $T_{step}$，$T_{compute}$，$T_{mem}$ | 一个副本执行一步的耗时，以及按本步运算量、显存流量分别估算的耗时（s）。$\bar T_{step}$ 取一条请求所经历的 decode 轮次的平均步时。 |
| $T_{comm}$，$T_{ovh}$ | 一步中暴露在关键路径上的卡间通信时间、调度和 kernel 启动等运行时开销（s）。 |
| $T_{fe}$，$T_{queue}$，$T_{prefill}$，$T_{xfer}$ | 首 token 交付前，前端处理与网络、等待调度、执行 prefill、等待 KV 传输分别花的时间（s）。 |
| $\lambda$，$\mu_{replica}$，$\mu_{eff}$ | 集群接收请求的到达率、单副本的服务能力、全部就绪副本的有效服务能力，均以请求/s 计。 |
| $\rho$，$\rho_j$ | 到达率与服务能力之比。$\rho$ 按集群算，$\rho_j$ 只按分给副本 $j$ 的流量和该副本的能力算。 |
| $c_a$，$c_s$，$S$ | 单队列中，$S$ 是一条请求的服务时间（s）。$c_a$、$c_s$ 分别是到达间隔和服务时间的变异系数，即各自的标准差除以均值。 |
| $N_{target}$，$N_{ready}$，$N_{failed}$，$N_{bill}$ | 某一时刻的目标副本数、已就绪副本数、本应就绪却因故障不可用的副本数、正在计费的副本数。$T_{scale}$ 是新增副本从申请到就绪的时间（s）。 |
| $p_{replica}$，$K_{out}$ | 每个副本每秒的单价、观测窗口内实际交付的输出 token 总数。 |

### Step Time

先看单卡上的普通自回归解码。假设一步里有 8 条 decode 请求，同批还要处理 32 个 prefill token。线性层一共要算 40 个位置，其中 8 条 decode 请求各确认一个输出 token。换成符号，本步要算的位置数就是 $b+n_p$。每个位置用到约 $P_{act}$ 个参数，每次乘加按两次浮点运算计。加上 attention 的运算量，再除以实际算力，就得到计算这一步所需的时间。

$$
T_{compute} \approx \frac{2P_{act}(b+n_p)+F_{attn}}{\eta_c C}
$$

访存要另算。对稠密模型，线性层的权重可由整个 batch 共用，粗略按每步从显存读一遍 $W$ 计。decode attention 则要读每条请求自己的历史 KV。请求 $i$ 有 $c_i$ 个历史 token，合计要读的 KV 约为 $s_{kv}\sum_{i=1}^{b}c_i$ 字节。只计权重和 decode 历史 KV 这两项主要流量时，

$$
T_{mem} \approx \frac{W+s_{kv}\sum_{i=1}^{b}c_i}{\eta_m B_{mem}} .
$$

Roofline 用计算和访存耗时中较大的一项估算 GPU 步时，再加上未被重叠隐藏的通信和运行时开销。

$$
T_{step} \approx \max(T_{compute}, T_{mem}) + T_{comm} + T_{ovh}
$$

单卡上 $T_{comm}=0$。多卡时要按各卡分到的运算和字节估算，通信时间取决于并行方式、互联带宽 $B_{net}$ 和通信延迟。MoE 每步只访问选中的专家，访存项也要用本步实际读取的权重字节数。整步取一次最大值是粗估，逐算子分别判断计算和访存瓶颈再累加更准确。

- **Decode 的线性层通常先受权重读取限制。** 以 BF16 稠密权重为例，每个参数占 2 B，一条请求对它做一次乘加。$b$ 条请求共读这份权重，算术强度约为 $b$ FLOP/B。H100 SXM 的 BF16 稠密峰值算力约 989 TFLOP/s，显存带宽约 3.35 TB/s，两者相除得到约 295 FLOP/B 的理论拐点。在权重读取主导的区间，增大 $b$ 可以提高吞吐，步时变化很小。
- **上下文变长时，decode attention 的 KV 读取会逐渐占主导。** 在 BF16 GQA 中，一份 KV 由同组 query head 共用。Llama-3-70B 的 64 个 query head 共用 8 个 KV head，每组 8 个，算术强度约为 8 FLOP/B。加请求也会按比例增加要读的 KV。MLA 让所有 query head 共用 latent KV，算术强度可以高一个数量级，FlashMLA 等 kernel 也相应改变了实现。
- **长 prefill 的线性层通常受算力限制。** 一段长 prompt 可以在一次权重读取后计算许多位置。在上面的硬件和精度下，数百个 prefill token 就可能越过理论拐点，线性层耗时约为 $2P_{act}n_p/(\eta_c C)$。完整 prompt 的全长 attention 另有随长度平方增长的计算量。把长 prefill 混进 decode batch 会拉长这一步，这也是 Chunked Prefill 和 P/D 分离要处理的问题。

### Memory Capacity

设一个副本用 $d_{TP}$ 张卡均匀切分权重和 KV，各请求独立保存 KV。每卡先给权重留出 $W/d_{TP}$ 字节，再留出运行时占用 $M_{act}$。剩余空间要装下**所有驻留请求**的 KV，包括本步没有调度的请求。用 $\mathcal R$ 表示这些请求的集合，单卡的显存约束为

$$
\frac{W}{d_{TP}} + M_{act} + \frac{s_{kv}}{d_{TP}}\sum_{i\in\mathcal R}c_i
\le \eta_{cap}M .
$$

当权重和运行时能放下时，所有卡留给 KV 的空间合计为 $d_{TP}(\eta_{cap}M-M_{act})-W$ 字节。每条驻留请求平均需要 $s_{kv}\bar c$ 字节，两者相除就得到并发上限，实际取整时向下取。

$$
b_{max} \approx \frac{d_{TP}(\eta_{cap}M-M_{act})-W}{s_{kv}\bar c},
\qquad b \le b_{max} .
$$

在给定长度下，压缩 KV 或减少碎片可以让更多请求同时驻留。如果当前 decode 又受权重读取限制，调度器就有机会用接近原来的步时推进更多请求。有共享前缀或跨卡复制 KV 时，要按每卡实际占用的物理字节重算预算。

### Queueing

先把单步产出换成服务率。一个副本每步平均确认 $b\tau$ 个输出 token，除以 $T_{step}$ 得到输出 token/s。再除以每条请求平均输出的 $\bar L_{out}$ 个 token，就得到每秒能完成多少条请求。这个换算适用于 decode 主导、batch 较稳定的长输出负载。此时可略去 prefill 的成本，并把首 token 后平均剩下的 $\bar L_{out}-1$ 个 token 近似为 $\bar L_{out}$ 个。

$$
\mu_{replica} \approx \frac{b\tau}{T_{step}\,\bar L_{out}},
\qquad \rho = \frac{\lambda}{\mu_{eff}} .
$$

即使集群总服务能力 $\mu_{eff}$ 足够，请求也可能集中到少数副本上。看副本 $j$ 的队列时，用它自己的利用率 $\rho_j$。把它近似为一个单服务台，在 $\rho_j<1$ 的稳态下，Kingman 公式估算的是**平均等待时间**。$\mathbb E$ 表示取期望，$\mathbb E[S]$ 是该服务台处理一条请求的平均服务时间。

$$
\mathbb E[T_{queue}] \approx
\frac{\rho_j}{1-\rho_j}\,\frac{c_a^2+c_s^2}{2}\,\mathbb E[S] .
$$

当 $\rho_j$ 接近 1，服务能力稍有下降，等待就会明显增加。到达越突发，$c_a$ 越大。长短请求混跑使服务时间差异增大时，$c_s$ 也会上升。两者都会放大排队。真实系统会动态组批并跨副本路由，尾部请求可能等得更久，P99 需要从实际请求的等待分布中读取。

### Supply

在工作负载相近、各副本服务能力相同的条件下，就绪副本数乘以单副本服务率，就是此刻集群能提供的服务率。一次扩容要经历申请机器、加载权重、编译和预热。若用固定时延 $T_{scale}$ 近似这个过程，当前的就绪数取决于更早的目标数，还要扣掉其中尚未从故障中恢复的副本。

$$
\begin{aligned}
N_{ready}(t) &\approx N_{target}(t-T_{scale}) - N_{failed}(t),\\
\mu_{eff}(t) &\approx N_{ready}(t)\,\mu_{replica}.
\end{aligned}
$$

新副本启动期间可能已经计费，但这段时间里它还不能分担队列。若就绪副本的硬件或所接负载不同，总服务能力应按各副本的服务率求和。

### Request Latency

从请求到达到收到首个 token 的时间是 TTFT。前端校验、分词、将首 token 转回文本和网络传递的耗时计入 $T_{fe}$，请求等候调度计入 $T_{queue}$。输入的 $L_{in}$ 个 token 中已有 $L_{hit}$ 个可以复用 KV，剩余 $L_{in}-L_{hit}$ 个需要执行 prefill。$T_{prefill}(L_{in}-L_{hit})$ 表示在已有前缀和同批负载下处理这些 token 的时间。如果首 token 的交付还要等 KV 跨设备传完，把未被计算掩盖的等待计入 $T_{xfer}$。本地直接使用 KV 时这一项为 0。

$$
\mathrm{TTFT} \approx T_{fe}+T_{queue}+T_{prefill}(L_{in}-L_{hit})+T_{xfer}
$$

首 token 之后，对连续调度的请求，把它经历的 decode 轮次总耗时除以这些轮次实际确认的 token 总数，就得到平均每输出一个 token 的时间（TPOT）。记 $\bar T_{step}$ 为**该请求所经历轮次**的平均步时，$\tau$ 也在这些轮次上取平均。同批加入长 prefill 会增大分子，投机解码一次确认多个 token 可以增大分母，后者的步时要计入起草和验证的耗时。

$$
\mathrm{TPOT} \approx \frac{\bar T_{step}}{\tau},
\qquad \mathrm{E2E} = \mathrm{TTFT} + (L_{out}-1)\,\mathrm{TPOT} .
$$

端到端时延（E2E）从请求到达算到最后一个 token。用这条请求实测的平均 TPOT 回算时，首 token 已经计入 TTFT，后面只剩 $L_{out}-1$ 个间隔。只输出一个 token 时，E2E 就是 TTFT。

### Throughput & Cost

取一个 batch 大小和步时较稳定的短时间窗。副本 $j$ 一步耗时 $T_{step,j}$，有 $b_j$ 条 decode 请求，每条平均确认 $\tau_j$ 个 token。将各就绪副本每秒产出的 token 相加，就得到 decode 主导时的集群输出吞吐（输出 token/s）。

$$
\text{Throughput}(t) \approx \sum_{j=1}^{N_{ready}(t)} \frac{b_j\tau_j}{T_{step,j}}
$$

成本要在同一个观测窗口里对账。从 $t_0$ 到 $t_1$，对正在计费的副本数 $N_{bill}(t)$ 做时间积分，得到占用的副本秒数。设每个副本每秒单价相同，记为 $p_{replica}$，窗口内实际交付了 $K_{out}$ 个输出 token。于是每个输出 token 的成本为

$$
\text{Cost per token} =
\frac{p_{replica}\int_{t_0}^{t_1}N_{bill}(t)\,dt}{K_{out}} .
$$

## Level 2: Technique Landscape

建立技术目录，解释机制与对应的问题

## Level 3: Problem-driven Analysis

Specific Problem → Classification → Candidate Techniques → Trade-offs → Evaluation → Decision

以下是之前的分析范式，你可以采用类似的方式组织。

1. Problem: What problem are we solving?
2. Bottleneck: What causes the problem?
3. Mechanism: How does the techniques work?
4. Benefits: Which mmetrics can it improve?
5. Trade-offs: What costs does it introduce?
6. Evaluation: Under which workload does it actually help?

```mermaid
flowchart TB
    P[Problem] --> B[Bottleneck]
    B --> M[Mechanism]

    M --> G[Benefits]
    M --> T[Trade-offs]

    G --> E[Evaluation]
    T --> E
    W[Workload] --> E

    E --> D[Decision]
```

以下是可能的 Cases

Improving Request-level Latency
Managing Prefill–Decode Interference
Overcoming GPU Memory Constraints
Reusing Computation Across Requests
Accelerating Autoregressive Decoding
Allocating GPUs Across Models and Requests
Handling Dynamic Workloads
Maintaining Service Reliability
