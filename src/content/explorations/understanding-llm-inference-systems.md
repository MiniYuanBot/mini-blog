---
title: "Uderstanding LLM Inference Systems"
description: "A top-down view of the LLM Inference Systems."
published: 2026-11-20
featured: true
# draft: true
tags: ["llm", "inference-system"]
lang: zh-CN
---

这篇文章的目标是采用 top-down 的视角，系统地梳理 LLM Inference Systems 的抽象架构，并不局限于某种特定的实现方式。

全文按如下顺序展开：

- [Level 0: Black Box](#level-0-black-box)：系统与外界的交互，以及优化目标。
- [Level 1: Request Lifecycle](#level-1-request-lifecycle)：一条 request 流经系统的全过程。
- [Level 2: System Architecture](#level-2-system-architecture)：系统划分为哪些 Planes 与 Components，Engine 内部又由哪些 sub-Components 组成。
- [KV Addressing](#kv-addressing)：KV 分散在多个 Components 中，它们靠什么名字、经过哪几张表找到同一份 KV。
- [Level 3: Component Internals](#level-3-component-internals)：逐个拆开 Component 的内部结构。
- [Disaggregated Serving](#disaggregated-serving)：把 prefill 与 decode 拆到不同 Engine 后，上面哪些部分发生了变化。

Level 0 至 Level 3 是主线，层层细化；KV Addressing 与 Disaggregated Serving 是横跨多个 Components 的专题。

## Level 0: Black Box

我们先把 Inference Systems 视为一个 Black box，来看看它与外界的交互以及我们最终的工程目标。

为便于描述，下文把图中的节点称为 Nodes，连线称为 Flows。注意 Flows 中的实线代表 **Data Flow**，比如 tokens, requests, KV Cache, meta data 等数据。虚线代表 **Control Flow**，比如 scheduling, dispatch, completion 等操作。当然不是所有 Flows 都严格遵循这些意思，有些 Flow 表示包含或者依赖关系，具体可以结合语境理解。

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

**Nodes:**

- Workload: 请求到达率，输入/输出长度，并发，流量变化。
- Model: 模型的不同特性要求不同的优化手段。
- SLO: Server Level objective，也即服务目标。
- Resources: Computation, Storage, Communication。
- Metrics: TTFT, TPOT, E2E Latency, Reliability, Throughput, Cost。
- Quality: 我们采用的一些优化技术可能会一定程度上改变输出分布，所以这也会成为我们考虑的因素。

**Flows:**

- Weights / config: 加载模型有关内容。一次加载可以服务多条 request。
- Guides policy: 可以利用 SLO 的要求指导 system 采用的调度、扩缩容策略，后续详细说明。
- Measured values: 在遥测结束后，检查统计窗口内的 metrics 是否满足 SLO。

最终的 Objective 就是在给定 Workload + Model 下，满足 SLO + Quality 条件的同时，最优化 Resources + Metrics。当然在实践的过程中，Resources 本身也会作为和 SLO 一样的限制条件，我们目前先不考虑。

具体来说：

- Resource-constrained Optimization:

$$
\begin{aligned}
\max\ & \text{Goodput} \\
s.t.\quad & \text{Cost} \le B,\quad \Delta\text{Quality} \le \delta
\end{aligned}
$$

- Performance-constrained Optimization:

$$
\begin{aligned}
\min\ & \text{Cost} \\
s.t.\quad & \text{SLO Attainment} \ge 1 - \epsilon,\quad \Delta\text{Quality} \le \delta
\end{aligned}
$$

## Level 1: Request Lifecycle

接下来让我们从一条 Request 的视角，看看它流经 Inference System 的全过程是什么样的。

注意 Level 1 至 Level 3 默认采用 **Aggregated** 部署：同一个 Engine 既做 prefill 也做 decode。把两个阶段拆到不同 Engine 上的 **Disaggregated** 部署会改变其中几个 Components 的行为，我们在最后的 [Disaggregated Serving](#disaggregated-serving) 一章集中对比。

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart TB
    C[Client] -->|Prompt| F[Frontend]
    F -->|Tokenized request| R["Router (optional)"]
    R -->|Request| Q
    R -.->|Dispatch| Q
    F -->|"Direct request (optional)"| Q

    subgraph Engine
        Q[Waiting Queue] -->|Prompt tokens| P[Prefill]
        P -->|First token| O[Token Output]
        O -->|Previous token| D[Decode]
        O -.->|If more needed| D
        D -->|Next token| O
    end

    O -->|Tokens| F
    O -.->|Finish| F
    F -->|Stream| C
```

**Flows:**

- Stream: 通过诸如 SSE 等手段实现的流式输出。
- Tokenized request: 包含输入的 token IDs 和生成参数。以聊天请求为例，Frontend 先按 chat template 组织消息，再用 tokenizer 将其编码为 token IDs。丢给 Decode 的显然不是裸的 prompt。
- Dispath: 将 request 交给合适的 engine 执行。显然在 multi-engine 时才需要。
- If more needed + Next token: 此处为 Decode 的自回归生成过程，需要循环多轮执行。

注意这里 Router 的作用就是在 multi-engine 时进行任务的 Dispatch，以实现 multi-engine 上合理的任务分工与负载均衡。最简单的系统可以没有 Router 或者由 Frontend 兼任，此时就可以直接使用 Direct request flow 了。我们会在后续深入讲解这些 Components。

## Level 2: System Architecture

很好！我们进入到了 System Architecture 的层面！本章先看系统由哪些 Planes 与 Components 组成，再打开其中最复杂的 Engine，最后把所有 Components 整理成一棵树。

### Planes

我们将整个 system 划分为如下两个 planes，每个 plane 包含各自的 components:

- Execution Plane: 最核心的 plane，我们在 Level 1 中看到的 request lifecycle 与它完全相关。
- Control Plane: 主要负责 multi-engine 上的动态部署，并监测运行状态。它不是必须的，对于最基础的 1-engine & static deployment 场景完全可以不使用它。

作为一个独立的服务，Shared KV Component 负责对 KV Cache 进行单独管理。在 [某篇还未完成的文章](/explorations/kv-cache-as-a-first-class-resource-in-llm-inference-systems) 中，我们讨论了这一管理措施的必要性。不过仍然注意它不是必须的。

```mermaid
---
config: { flowchart: { padding: 6, nodeSpacing: 20, rankSpacing: 40 } }
---
flowchart TB
    subgraph Execution["Execution Plane"]
        F[Frontend] -->|Tokenized request| R[Router]
        R -->|Request| E[Engine]
        R -.->|Dispatch| E
        E -->|Load| R
        E -->|Tokens| F
        E -.->|Finish| F
    end

    subgraph Control["Control Plane (optional)"]
        C[Cluster Manager]
        D[Discovery]
    end
    C -.->|Manage replicas| E
    C -->|Launch config| E
    CK[(Checkpoint Store)] -->|Weights| E
    E -->|Telemetry| C
    E -.->|Register / heartbeat| D
    D -->|Ready engines| R
    D -->|Health| C

    subgraph Shared["Shared KV (optional)"]
        subgraph Transfer["KV Transfer"]
            ST[Store Transfer]
            PT[Peer Transfer]
        end
        ST <-->|Store / load| K[KV Store]
        V[KV Events]
    end
    E <-->|Save / fetch KV| ST
    E <-->|Engine-to-engine KV| PT
    E -->|Cache changes| V
    V -->|Locality hints| R
```

先区分一下 engine v.s replica。这里认为两者没有本质区别，不过 engine 是逻辑概念，而 replica 则是现实部署实例。可以认为 replica = engine instance。

**Nodes:**

- Frontend: 负责对 input 的 promopt 做预处理，并对 output 的 response 做后处理。
- Router: 负责 multi-engine 的任务分配与负载均衡。
- Engine: 负责接受若干条 requests 并使用若干张 GPUs 执行对应的自回归。
- Cluster Manager: 负责管理所有的 multi-engine。
- Checkpoint Store: 负责保存模型权重的 storage，例如本地磁盘、共享文件系统或对象存储。可以理解为 Level 0 中 Model 的实例化。
- Discovery: 负责管理所有可用的 replicas。
- Shared KV (optional): 负责 inter-engine 的 KV Management。其中 KV Transfer 负责搬运，KV Store 负责保存，KV Events 负责发布有关事件给订阅者（图中为 Router）。按照搬运的两端，KV Transfer 又分为 Store Transfer（Engine & KV Store）与 Peer Transfer（Engine & Engine）。

**Flows:**

- Manage replicas: Cluster Manager 对 Engine replica 执行启动、停止、替换或重新部署等控制操作。接收方是 Engine replica 本身（实践中通常经由 Kubernetes 等编排系统落实），而非 Engine 内部的某个 sub-component。
- Launch config: Cluster Manager 在启动 replica 时交给 Engine 的启动配置，包含模型、版本、并行策略等信息。接收方是 Engine，在 Engine 内部主要由 Weight Manager 消费。静态部署没有 Cluster Manager 时，Launch config 直接写在 Engine 的启动参数里。
- Weights: Engine 启动时按 Launch config 从 Checkpoint Store 读取模型权重。注意这条 Flow 不依赖 Control Plane [^1]。
- Register / heartbeat: Engine 向 Discovery 注册并定期汇报存活。
- Ready engines: Discovery 向 Router 提供可用 engine 的有关信息。
- Save / fetch KV: Engine 经 Store Transfer 把 KV block 存入 KV Store，或从中取回可复用的 prefix。存取都以 block 的内容身份（block hash）为 key。
- Engine-to-engine KV: Engine 之间经 Peer Transfer 直接搬运 KV block。注意这条 Flow 连接的实际上是两个不同的 replica。它承担两类用途，寻址方式不同：一是从持有某 prefix 的 Engine 拉取这段 prefix KV，按内容寻址；二是 Disaggregated 部署中 prefill → decode 的 KV 交接，按 request 寻址，直接指明对端的 block ids。详见 [KV Addressing](#kv-addressing)。
- Cache changes: Engine 向 KV Events 报告 KV Cache 的变化，包括新增、失效或者驱逐。
- Locality hints: KV Events 向其订阅者 Router 发布 KV Cache 位置提示。Router 以此维护一份 Cache Index，用于更好地分配任务。这份信息总会滞后于 Engine 的真实状态，所以它只是 hint。
- Telemetry: Engine 将遥测数据传给 Cluster Manager，供它判断是否满足 SLO 并做出相应调整。
- Health: Discovery 提交 replicas 的健康状态，可以据此发起故障恢复。

[^1]: 不过也有使用 Control Plane 进行 Weight Prefetching 的技术，此处我们略去不表。

### Inside the Engine

其中比较复杂的 Engine Component 我们在此剖分为更详细的 sub-Components，剩余 Components 会在 Level 3 再进行分析。

```mermaid
---
config: { flowchart: { padding: 6, nodeSpacing: 24, rankSpacing: 52 } }
---
flowchart TB
    R[Router] -->|Request| S
    C["Cluster Manager (optional)"] -->|Launch config| M
    CK[(Checkpoint Store)] -->|Weight files| M

    subgraph Engine
        S[Scheduler] -.->|Reserve / Release / Lookup| K[KV Manager]
        K -->|Prefix hits / Block IDs| S

        S -->|Step plan + block mappings| X[Executor]
        X -->|Step plan + block mappings| W[GPU Workers]
        X -.->|Execute batch| W
        W -->|Step output| X
        X -->|Step output| S

        M[Weight Manager] -->|Memory budget| K
        M -.->|Load / shard weights| MW
        K -.->|Logical block management| B

        subgraph VRAM
            MW[(Model Weights)]
            B[(GPU KV Cache)]
        end

        MW -->|Read weights| W
        B -->|Read cached K/V| W
        W -->|Write new K/V| B

        subgraph Connector["KV Connector (optional)"]
            SC[Scheduler-side Connector]
            WC[Worker-side Connector]
        end

        S -.->|Lookup external KV| SC
        SC -->|External hits| S
        S -->|Allocated blocks| SC
        SC -->|Connector metadata| X
        X -->|Connector metadata| WC
        W -.->|Per-layer hooks| WC
        WC <-->|Load / save K/V| B
        WC -->|Finished transfers| X
    end

    subgraph Transfer["KV Transfer (optional)"]
        ST[Store Transfer]
        PT[Peer Transfer]
    end
    SC <-.->|Query| Transfer
    WC <-->|KV blocks| Transfer
    K -->|Cache changes| V["KV Events (optional)"]

    S -->|Tokens| F[Frontend]
    S -.->|Finish| F
```

先看 VRAM 里装了什么。它主要包含两部分：Model Weights 和 KV Cache，当然还有一些 runtime 开销。其中 Model Weights 在加载后不再变化，大小只取决于 Model 和切分方式；KV Cache 则会随 loop 不断变化。由此可见这两者也会造成一种 trade-off，比如后续我们采用 Weight Quantization 就能提升并发数。

接下来对 block 做一些解释。借鉴 OS 中有关 Virtual Memory + Paging 的思想，我们将 KV Cache 划分为固定大小的 Block，通过 Block Table 维护 Request 中 logical block 到 physical block (VRAM[^2]) 的映射。这样的好处是避免了 **external fragmentation**，同时将 **internal fragmentation** 限制在了每个 request 的 last block 内。这对于 **KV Cache 动态变化**、**multi-request 并发**的场景是有效的。这是 **PagedAttention** 的核心 Storage Management 思想，当然其还有 Computation 等其他层次的优化，我们此处点到为止，后续在 Level 4 深入剖析。

Block Table 只是 KV 寻址中的一张表。要复用其他 request 算过的 prefix，还需要按内容查找 block；Engine 之外的 KV Store 与 Router 也各有一张表。这些表的关系放在 [KV Addressing](#kv-addressing) 一章统一讨论，下面先把 Engine 内部的 Components 介绍完。

[^2]: 此处说 VRAM 其实是不太准确的。后续我们采用多级 KV Cache 存储技术时还要兼容 DRAM, SSD 等更多存储技术，此时 block id 必须带上所在的存储层级，见 [KV Addressing](#kv-addressing)。

**Nodes:**

- Scheduler: 负责 multi-request 的资源分配与调度。
- KV Manager: 负责 intra-engine 的 KV Management，具体包含 block reserve & release, prefix search。
- Weight Manager: 负责 Model Weights 的加载、按并行策略切分并放置到各 GPU，同时核算加载后剩余的 VRAM。
- Executor: 负责将 Scheduler 给出的 plan 组织成具体可执行的 bacth。
- GPU Worker: 读取 Model Weights 与 KV，执行实际的计算并采样 next token，写入 new KV。
- KV Connector (optional): Engine 与外部交换 KV 的唯一出入口。只有 Engine 需要和外部交换 KV 时才需要它，例如 offload、Shared KV Store、跨 Engine 拉取 prefix，以及 Disaggregated 部署中的 KV 交接。同一套接口背后可以接不同的实现，vLLM 的 KV Connector 就是这样设计的。它分为两半：
  - Scheduler-side Connector: 与 Scheduler 运行在同一进程，只处理 meta-data：查询外部命中、规划每一步的搬运、决定 request 结束后其 blocks 何时释放。
  - Worker-side Connector: 运行在每个 GPU Worker 进程中，按计划实际发起 K/V 的加载与保存。

**Flows:**

- Reserve / Release / Lookup: Scheduler 为每条 request 向 KV Manager 请求预留 / 释放 blocks，并用这条 request 的 block hashes 查询可复用的 prefix blocks。
- Block IDs / Prefix hits: 返回本地命中的 block 数以及具体 block ids。
- Step plan + block mappings: 向 Executor 提供这一 execution step 的有关 requests 信息，包含每条 request 的 token budget 以及对应的 KV block ids (old prefix blocks + new allocated blocks)。
- Launch config: 即 Level 2 中交给 Engine 的启动配置，Engine 内部由 Weight Manager 接收，从中取出模型、版本与并行策略。
- Weight files: Weight Manager 按 Launch config 从 Checkpoint Store 读取对应的权重文件。
- Logical block management: KV Manager 间接指挥 GPU Workers 完成了对 VRAM 的改动。注意 KV Manager 管理的是 meta-data 而非直接管理 VRAM。
- Load / shard weights: Weight Manager 把每个 GPU 对应的那份 shard 写入 VRAM。与 KV Manager 类似，它也只是管理 meta-data，实际的拷贝由各 GPU 所在进程完成。
- Memory budget: Weight Manager 告诉 KV Manager 放完权重后还剩多少 VRAM，KV Manager 据此确定可用的 physical block 数量。
- Read weights: GPU Workers 在每个 execution step 读取所需的权重张量。
- Read cached K/V: 利用 old prefix block ids。
- Write new K/V: 利用 new allocated block ids。
- Step output: 返回各 requests 对应的 sampled token ids 。
- Lookup external KV / External hits: 调度一条新 request 时，Scheduler 除了经 KV Manager 查询本地 prefix，还经 Scheduler-side Connector 查询外部（KV Store 或其他 Engine）还能提供多少 token 的 KV，后者返回命中长度。
- Query: Scheduler-side Connector 向 KV Transfer 查询外部 KV 是否存在、位于何处，例如 Store Transfer 会用 store key 查询 KV Store 的 Block Directory。
- Allocated blocks: KV Manager 为这些外部 token 分配好本地 blocks 后，Scheduler 把 block ids 交给 Scheduler-side Connector，作为接收 KV 的目标位置。
- Connector metadata: Scheduler-side Connector 为本 step 生成搬运计划（哪些 request、哪些 blocks、从哪里加载或存到哪里），随 step plan 一起经 Executor 下发给 Worker-side Connector。
- Per-layer hooks: GPU Workers 在 forward 中逐层调用 Worker-side Connector：某层计算前等待该层 K/V 加载完成，计算后把该层新 K/V 交出去保存。这样传输可以与计算重叠。
- Load / save K/V + KV blocks: 实际的 K/V 数据在 GPU KV Cache、Worker-side Connector 与 KV Transfer 之间流动：保存时从本地 blocks 读出，加载时写入事先分配好的 blocks。与 Logical block management 一样，KV Manager 只提供 block ids，数据本身不经过它。
- Finished transfers: Worker-side Connector 报告哪些 request 的加载或保存已经完成，随 Step output 回到 Scheduler。加载完成的 request 才能被调度；保存未完成的 blocks 不能释放。
- Cache changes: KV Manager 在本地 prefix blocks 新增或被驱逐时通知 KV Events，即 Level 2 中 Engine → KV Events 的那条 Flow。

注意 Engine 内部的 KV Manager Component 负责 **Intra-Engine** 的 KV Management（我们此处说的 management 是指管理 meta-data 而非管理 VRAM）。而 Shared KV 则负责进行 **Inter-Engine** 的 KV Management。例如，当一个 Engine 从 KV Store 取回其他 Engine 存入的 prefix 时，KV 经两端的 KV Connector 与 Store Transfer 搬运，各自的 KV Manager 只维护本地块表。Disaggregated 部署中 prefill → decode 的交接也是同样的分工，只是改走 Peer Transfer。

### Component Tree

细分到 Component 的粒度，我们可以画出如下的 System 架构图。

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart LR
    I[Inference System] --> EP[Execution Plane]
    I --> CP["Control Plane (optional)"]
    I --> K["Shared KV (optional)"]

    EP --> F[Frontend]
    EP --> R["Router (optional)"]
    EP --> E[Engine]
    E --> S[Scheduler]
    E --> M[KV Manager]
    E --> WM[Weight Manager]
    E --> X[Executor]
    E --> W[GPU Workers]
    E --> KC["KV Connector (optional)"]
    KC --> SC[Scheduler-side Connector]
    KC --> WC[Worker-side Connector]

    CP --> C[Cluster Manager]
    CP --> D[Discovery]
    K --> KS[KV Store]
    K --> T[KV Transfer]
    K --> V[KV Events]
    T --> ST[Store Transfer]
    T --> PT[Peer Transfer]
```

## KV Addressing

前面多处出现了"查找 KV"：Block Table 把 request 的 logical block 映射到 physical block，Scheduler 向 KV Manager 查本地 prefix，Connector 向 KV Store 查外部 KV，Router 向 Cache Index 查哪个 Engine 缓存了 prefix。它们看起来各自独立，其实属于同一套寻址体系：**只有两类名字，以及若干张把名字解析为位置的表**。

### Two Kinds of Names

**Logical address** $(r, i)$：request $r$ 的第 $i$ 个 block。它只在这条 request 内部有意义，类似 OS 中的虚拟地址。

**Block hash** $h_i$：block 的内容身份。设 block size 为 $B$，token ids 为 $t$，它按链式定义：

$$
h_i = H\left(h_{i-1},\ t_{[iB,\ (i+1)B)},\ e_i\right),\qquad h_{-1} = \text{seed}
$$

其中 $e_i$ 是影响该 block KV 数值的额外信息，例如 LoRA、multi-modal 输入、cache salt。链式定义带来三个性质：

- **与位置无关**：前缀相同的 request 算出相同的 $h_i$，无论 KV 存在哪个 Engine、哪个存储层级。
- **$h_i$ 也标识整段 prefix**：$h_i$ 相同意味着第 $0$ 到第 $i$ 个 block 全部相同，所以 block hash 就是 prefix identity，不需要第二套 key。
- **只有写满的 block 才有 hash**：最后一个未满的 block 内容还在变化，只能私有，不能共享。

两类名字之间由一个纯函数连接：$N: (r, i) \mapsto h_i$。它从 token ids 直接算出，不需要存表。

### Resolution Tables

有了名字，剩下的就是"在某个范围内把名字解析为位置"：

```mermaid
---
config: { flowchart: { padding: 6, nodeSpacing: 22, rankSpacing: 50 } }
---
flowchart LR
    subgraph Req["Request scope"]
        L["Logical block (r, i)"]
        TK["Token IDs + extras"]
    end

    TK -->|"N: hash chain"| H["Block hash h_i"]
    L -.->|"Full blocks only"| H

    subgraph Eng["Engine scope"]
        B["Block ID (tier, b)"]
        A["Physical address"]
    end

    L -->|"① Block Table"| B
    H -->|"② Prefix Index"| B
    B -->|"⓪ base + b × stride"| A

    subgraph Sh["Shared KV scope"]
        SL["Storage location (node, tier, offset)"]
    end
    H -->|"③ Block Directory"| SL

    subgraph Cl["Cluster scope"]
        EH["Engine hints (engine → hit length)"]
    end
    H -->|"④ Cache Index"| EH

    L -->|"⑤ Transfer params"| RB["Remote slots (engine, block IDs)"]
    RB -->|"Peer's ⓪"| A
```

| #   | Table           | Mapping                                        | 范围        | 维护者     | 权威性              |
| --- | --------------- | ---------------------------------------------- | ----------- | ---------- | ------------------- |
| ⓪   | Address         | $b \mapsto \text{base}_\ell + b \cdot S_\ell$  | GPU Worker  | 启动时确定 | 精确                |
| ①   | Block Table     | $(r, i) \mapsto b$                             | request     | KV Manager | 权威                |
| ②   | Prefix Index    | $h_i \mapsto b$                                | Engine      | KV Manager | 权威                |
| ③   | Block Directory | $(\text{ns}, \text{layout}, h_i) \mapsto$ 存储位置 | KV Store | KV Store   | 权威，但可能被驱逐  |
| ④   | Cache Index     | $h_i \mapsto \{(\text{engine}, \text{tier})\}$ | 集群        | Router     | 只是 hint           |
| ⑤   | Transfer params | $r \mapsto (\text{engine}, [b_0, b_1, \dots])$ | 一次 P/D 交接 | Connector | 精确                |

由此可以看出两个寻址家族：②③④ **按内容寻址**，服务于复用；⑤ **按 request 寻址**，服务于交接。① 则是绑定表，记录这条 request 此刻占用了哪些物理块。

- **⓪ Address**：block id $b$ 是整个 Engine 范围内的逻辑页号，不是某块显存的地址。第 $\ell$ 层、每个 TP rank 都有自己的 base 与 stride，同一个 $b$ 在所有层、所有 rank 上指向各自那份 shard。所以 Scheduler 只需下发一份 block ids。
- **① Block Table**：主本在 KV Manager，GPU Workers 持有副本，每步只同步新增的部分。第 $j$ 个 token 写入的位置（slot）由它推出：

$$
\text{slot}(r, j) = \text{BlockTable}[r][\lfloor j / B \rfloor] \cdot B + (j \bmod B)
$$

- **② Prefix Index**：只登记写满的 block。同一个 $h_i$ 可能对应多个 $b$（两条 request 同时算出了相同的 block），查找时任取一个即可。有多个存储层级时，每层各一份，或者让 $b$ 带上层级。
- **③ Block Directory**：key 在 $h_i$ 之外还要带上 namespace（模型、版本）与 layout（TP 切分、dtype）。Engine 内部隐含了"同一个模型、同一种切分"，跨 Engine 共享时这些前提必须写进 key。
- **④ Cache Index**：由 KV Events 异步维护，必然会滞后于 Engine 的真实状态。Router 用它估计命中收益，真正的命中由 Engine 用 ② 与 ③ 确认。
- **⑤ Transfer params**：P/D 交接不经过 hash，Prefill 端直接告诉 Decode 端"去哪个 Engine 取哪些 block"。Decode 端还需要对端的 ⓪ 才能把 block id 换成地址，这一信息在两端首次连接时交换。

### Block States

① 与 ② 指向同一批物理块，它们靠 reference count 联系：ref count 等于引用该块的 Block Table 数量。结合"是否已登记进 ②"，一个块有四种状态：

```mermaid
stateDiagram-v2
    state "Free" as Free
    state "Private" as Private
    state "Cached" as Cached
    state "Cached-free" as CachedFree

    [*] --> Free
    Free --> Private: Allocate (ref = 1)
    Private --> Cached: Block full, register h_i
    Private --> Free: Release (ref = 0)
    Cached --> Cached: Hit (ref + 1) / release (ref > 0)
    Cached --> CachedFree: Release (ref = 0)
    CachedFree --> Cached: Hit (ref = 1)
    CachedFree --> Free: Reused, remove h_i
```

- **Private**：只属于一条 request，还没有 hash，例如未写满的 block，或正在从外部加载的 block。
- **Cached**：已登记进 ②，可以被其他 request 命中共享。
- **Cached-free**：没有 request 引用，但内容仍然有效。它既在 Free Pool 中可以被分配，又能被命中而"复活"。

这就是 lazy eviction：释放时不删 hash，等块真正被重新分配时才从 ② 中移除。所以 Free Pool 与 Prefix Index 并不是两个不相交的集合，驱逐顺序就是 Free Pool 的分配顺序（通常为 LRU）。

搬运会拉长 Private 与 Cached 的持续时间：正在加载的块要等加载完成才能登记 hash，否则别的 request 会命中尚未写入的内容；正在发送的块要延迟释放，否则可能被重新分配而覆盖。

### Lookup Path of a Request

设 $B = 16$，一条 request 的 prompt 有 170 个 token，即 10 个写满的 block（$h_0 \dots h_9$）加 1 个未满的 block：

```mermaid
sequenceDiagram
    participant R as Router
    participant CI as Cache Index
    participant S as Scheduler
    participant K as KV Manager
    participant C as KV Connector
    participant ST as KV Store

    R->>R: Hash tokens into h0 ... h9
    R->>CI: Lookup h0 ... h9
    CI-->>R: E1 has 2 blocks, E2 has 6 blocks
    R->>S: Dispatch request to E2
    S->>K: Longest prefix match in Prefix Index
    K-->>S: 4 local hits (h4, h5 already evicted)
    S->>C: External hits after block 4?
    C->>ST: Lookup store keys of h4 ... h9
    ST-->>C: h4 ... h7 present
    C-->>S: 4 external blocks
    S->>K: Allocate 4 + 3 blocks
    K-->>S: Block Table
    S->>C: Target blocks for h4 ... h7
    C->>ST: Load h4 ... h7 into target blocks
    ST-->>C: Load done
    C-->>S: Finished loading
    S->>K: Register h4 ... h9 when full
    K-->>CI: Cache changes
```

1. **④**：Router 算出 $h_0 \dots h_9$，得知 E2 缓存了 6 个 block，选择 E2。
2. **②**：E2 从 $h_0$ 开始逐个查，遇到第一个 miss 就停，实际只命中 4 个，因为 $h_4, h_5$ 已在事件到达 Router 之后被驱逐。命中长度最多为 prompt 长度减 1，因为至少要算最后一个 token 才能得到 logits。
3. **③**：Connector 从第 4 个 block 接着查外部，又命中 4 个。
4. **①**：命中的 4 个块 ref 加 1，再分配 4 个块作为加载目标、3 个块用于计算。Block Table 变为 `[4 个命中块 | 4 个加载目标 | 3 个新块]`。
5. **加载与登记**：加载完成的块与新算满的块登记进 ②，产生 Cache changes，④ 随之更新。
6. **结束**：释放所有块，没有别人引用的块进入 Cached-free。

可以看出：**正确性只依赖 ① 与 ②**；③ 在加载时会被再次确认，失败的部分退回重算；④ 出错只会降低命中率，不会产生错误的结果。

### Design Choices

- **粒度对齐**：外部存储常用比 Engine 更大的粒度以减少元数据，例如 Engine 用 16 tokens，KV Store 用 256 tokens。通用做法是让外部粒度为 $B$ 的整数倍，并用 chunk 中最后一个 block 的 $h_i$ 作为 chunk 的 key。由于链式定义，它已经标识了整段 prefix，不需要第二套哈希。代价是外部命中只能按 chunk 对齐。
- **哈希一致性**：Router 在派发前就要算 hash，所以 Router 与所有 Engine 必须使用完全相同的哈希规则（算法、seed、$B$、$e_i$ 的编码）。通用做法是把这份 hash spec 作为 Engine 元数据随 Register 上报，Router 只对 spec 一致的 Engine 使用 Cache Index。另一种思路是 Router 按自己派发过的 token 序列维护近似索引，与 Engine 解耦，但更不准确。
- **内容与 layout 分开**：影响 KV **数值**的因素（模型、KV dtype、LoRA 等）进入 hash；只影响 KV **排布**的因素（TP 切分、block layout）进入 ③ 的 key 而不进入 hash。这样同一份内容在不同部署下 $h_i$ 相同，系统能识别"内容存在，只是 layout 不同"，从而选择转换而不是重算。
- **索引结构**：② 与 ④ 都只需要支持最长前缀匹配。用 hash map 存链式 hash（如 vLLM）实现简单、易于跨进程同步；用 radix tree 直接存 token 序列（如 SGLang）天然表达前缀共享，但难以跨进程同步。
- **Hybrid models**：模型混合 full attention、sliding window、Mamba 等层时，各类层对 KV 的需求不同。可以把层分成若干 group，每个 group 各有一份 ① 与 ②，即把名字扩展为 $(r, g, i)$ 与 $(g, h_i)$。

## Level 3: Component Internals

接下来我们将深入每个 Component 看看它们具体负责什么、又是如何完成任务的。表名与 key 的含义见 [KV Addressing](#kv-addressing)。

### Frontend

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart TB
    C[Client Request] -->|API request| A
    E[Engine] -->|Tokens| O
    E -.->|Finish| S

    subgraph Frontend
        A[Validate Request] -->|Valid input| P[Tokenize Input]
        P -->|Token IDs| D[Dispatch]
        O[Detokenize Output] -->|Text chunks| S[Streaming]
    end

    D -->|Tokenized request| R[Router]
    D -->|Direct request| E
    S -->|Stream chunks| CS[Client Stream]
```

**Nodes:**

- Validate Request: 检查请求格式、必需字段与生成参数是否合法。
- Tokenize Input: 按 chat template 组织消息，再编码为 token ids。
- Dispatch: 把准备好的 request 提交给下游。
- Detokenize Output: 把输出的 token ids 增量地转换为文本。一个 token 未必对应完整的字符，所以要等能解码时才输出。
- Streaming: 组织并发送流式响应片段。

**Flows:**

- API request / Valid input / Token IDs: 原始请求经校验、编码，变成 token ids 与生成参数。
- Tokenized request / Direct request: 多 Engine 时交给 Router；单 Engine 部署可以直接交给 Engine。
- Tokens / Text chunks / Stream chunks: Engine 返回的 token 经反分词得到文本片段，再以流式响应发给客户端。一个片段可以包含多个 token 对应的文本。
- Finish: 收到完成信号后，Streaming 发出最后的片段并关闭响应流。

### Router

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 28, rankSpacing: 62 } }
---
flowchart TB
    F[Frontend] -->|Tokenized request| A

    subgraph Router
        A[Candidate Filter] -->|Candidates| S[Selection]
        I[Cache Index]
    end

    Router -.->|Watch engines| D[Discovery]
    D -->|Ready engines| A
    E[Engine] -->|Load| S
    S -.->|Lookup block hashes| I
    I -->|Engine hints| S
    V["KV Events (optional)"] -->|Locality hints| I
    S -->|Request| E
    S -.->|Dispatch| E
```

**Nodes:**

- Candidate Filter: 筛出模型匹配、状态就绪等条件合格的 Engine。
- Selection: 在候选中选出本次派发的目标，综合考虑负载与 prefix 命中。
- Cache Index: 即表 ④，记录每段 prefix 可能在哪些 Engine 上命中。它可以是 Router 进程内的数据结构，也可以是 Router 独占的外部服务。

**Flows:**

- Tokenized request: Frontend 交来 token ids、模型标识与生成参数。
- Watch engines / Ready engines: Router 订阅 Discovery 中就绪 Engine 的变化，一份订阅服务后续所有 request。
- Candidates: 通过筛选的 Engine 及其端点。
- Load: Engine 上报队列长度、运行中的 request 数等负载信息。
- Lookup block hashes / Engine hints: Selection 按 token ids 算出 block hashes，查询各候选 Engine 能命中多长的 prefix。
- Locality hints: KV Events 异步更新 Cache Index，因此 Engine hints 只是 hint，可能已经过期。
- Request / Dispatch: 把 request 交给选定的 Engine，并触发执行。

### Scheduler

```mermaid
---
config: { flowchart: { padding: 6, nodeSpacing: 20, rankSpacing: 38 } }
---
flowchart TB
    Q[Router] -->|Request| W

    subgraph Scheduler
        W[Waiting Queue] -->|Queued requests| P[Batch Selection]
        R[Running Requests] -->|Active requests| P
        P -->|Budgeted batch| A[KV Check]
        A -.->|Defer / preempt| W
        U[State Update] -.->|Continue| R
        U -.->|Stop| Z[Finished]
    end

    A -.->|Reserve / reclaim| K[KV Manager]
    K -->|Block IDs / status| A
    A -->|Prefill / decode plan| E[Executor]
    E -->|Step output| U
    Z -.->|Release on finish| K
    U -->|Tokens| F[Frontend]
    Z -.->|Finish| F
```

**Nodes:**

- Waiting Queue: 尚未开始，或被抢占后需要重新获得资源的 request。
- Running Requests: 已经开始、仍需继续推进的 request。
- Batch Selection: 按本步的 token budget，从两类 request 中挑出这一步要做的工作。
- KV Check: 确认这些工作所需的 KV blocks 能否得到满足。
- State Update: 根据执行结果更新每条 request 的进度。
- Finished: 已经结束、等待释放资源的 request。

**Flows:**

- Request / Queued requests / Active requests: 新 request 先进入 Waiting Queue；Batch Selection 从等待与运行两个集合中取候选。
- Budgeted batch: 满足 token budget 的候选 request 及各自的 token 数。
- Reserve / reclaim / Block IDs / status: KV Check 请求 KV Manager 查找 prefix 并预留 blocks，返回是否成功以及对应的 block ids。
- Defer / preempt: 空间不足时，推迟新 request，或抢占运行中的 request，释放其 blocks 并让它重新等待。
- Prefill / decode plan: 本步每条 request 要计算的 token 与对应的 block ids。
- Step output / Continue / Stop: 未结束的 request 留在 Running Requests；遇到结束 token 或长度上限的转入 Finished。
- Release on finish: 结束后释放该 request 持有的 block 引用。
- Tokens / Finish: 把本步产出的 token 交给 Frontend，并在结束时发出完成信号。

### KV Manager

```mermaid
---
config: { flowchart: { padding: 5, nodeSpacing: 16, rankSpacing: 46 } }
---
flowchart TB
    S[Scheduler] -.->|Check prefix| I
    S -.->|Grow sequence| A
    S -.->|Release refs| X
    T -->|Block IDs| S
    WM[Weight Manager] -->|Memory budget| F
    WM -.->|Load / shard weights| MW

    subgraph KVManager["KV Manager"]
        I[Local Prefix Index] -->|Hit| T[Block Table]
        I -->|Missing blocks| A[Block Allocation]
        F[Free Pool] -->|Free block IDs| A
        A -->|New blocks| T
        A -.->|Pressure| X[Reclaim / Evict]
        X -->|Zero refs| F
        X -.->|Evict| I
    end

    subgraph VRAM
        MW[(Model Weights)]
        G[(GPU KV Blocks)]
    end

    F -.->|Indexes| G
    T -.->|Maps to| G
    G -.->|Index full blocks| I
    W[GPU Workers] <-->|Read / write K/V| G

    G <-->|Load / save K/V| C["KV Connector (optional)"]
    I -->|Cache changes| V["KV Events (optional)"]
```

**Nodes:**

- Scheduler: 发起 prefix 查找、序列扩容或引用释放。
- Local Prefix Index: 即表 ②，block hash → block id。只登记已写满、内容不再变化的 block。
- Block Table: 即表 ①，$(r, i)$ → block id，记录一条 sequence 的 logical block 对应哪个 physical block。
- Block Allocation: 为尚无存储位置的 token 分配块。
- Free Pool: 保存当前可分配的 block ids，其中包括仍在 Local Prefix Index 中的 Cached-free blocks（见 [Block States](#block-states)）。
- Reclaim / Evict: 处理引用释放、容量回收和缓存驱逐。
- Model Weights: 由 Weight Manager 写入的权重，加载后大小固定，决定了 KV 还能用多少显存。
- GPU KV Blocks: 扣除权重和运行时开销后，剩余显存被切分成的固定大小的 physical block，实际承载 K/V 张量。
- GPU Workers: 按 Block IDs 读写 GPU KV Blocks 的唯一对象。KV Manager 本身不读写 VRAM。
- KV Connector: Engine 与外部交换 KV 的出入口。KV Manager 只为它准备目标 blocks，搬运由它驱动，见 [KV Connector](#kv-connector) 一节。
- KV Events: 接收本地 prefix 的新增与驱逐事件。
- Weight Manager: 加载权重，并把剩余显存告知 KV Manager，决定 Free Pool 的大小。

**Flows:**

- Check prefix: Scheduler 用 request 的 block hashes 做本地最长前缀匹配，遇到第一个 miss 即停止。
- Grow sequence: 序列增长到需要更多空间时，Scheduler 请求分配新块。
- Release refs: Scheduler 要求减少该 request 持有的块引用。
- Hit: 命中的 block ids 登记进 Block Table，ref count 加 1，已有块因此被复用。
- Missing blocks: 未命中的部分需要多少块，交给 Block Allocation。
- Free block IDs / New blocks: 分配器从 Free Pool 取块，若取到的是 Cached-free 块则先驱逐其 hash，再把新映射写入 Block Table。
- Block IDs: Block Table 把这条 request 的 block ids 返回 Scheduler，供构造 step plan。
- Pressure / Zero refs / Evict: 空间紧张时触发回收；ref count 归零的块回到 Free Pool；被重新分配的 Cached-free 块从 Local Prefix Index 中移除。
- Memory budget / Load / shard weights: Weight Manager 告诉 KV Manager 扣除权重和运行时开销后剩余的显存，KV Manager 据此确定块的总数并初始化 Free Pool。
- Indexes / Maps to: Free Pool 与 Block Table 中的 block id 都指向 GPU KV Blocks 中的物理块，即表 ⓪。块池在启动时一次性划分好，之后只在元数据层面分配与回收。
- Read / write K/V: GPU Workers 按 block ids 读取历史 K/V，并把新算出的 K/V 写入对应的块。
- Index full blocks: 块写满后，把它的 block hash 登记进 Local Prefix Index。正在从外部加载的块要等加载完成后才登记。
- Load / save K/V: 外部 KV 经 KV Connector 写入事先分配好的块，或从块中读出存往外部。KV Manager 不参与搬运，只负责预先分配目标块，以及在搬运完成前不回收这些块。
- Cache changes: Local Prefix Index 登记或移除条目时通知 KV Events，供 Router 更新 Cache Index。

### KV Connector

```mermaid
---
config: { flowchart: { padding: 6, nodeSpacing: 20, rankSpacing: 42 } }
---
flowchart TB
    S[Scheduler] -.->|Lookup external KV| Q
    Q -->|External hits| S
    S -->|Allocated blocks| P
    S -.->|Request finished| R
    R -->|Free now / delay free| S

    subgraph SC["Scheduler-side Connector"]
        Q[Hit Lookup]
        P[Transfer Planner]
        R[Finish Policy]
    end

    Q <-.->|Query| T[KV Transfer]
    P -->|Connector metadata| X[Executor]
    X -->|Connector metadata| L
    X -->|Connector metadata| V

    subgraph WC["Worker-side Connector"]
        L[Load KV]
        V[Save KV]
        D[Completion Tracker]
    end

    W[GPU Workers] -.->|Before layer i| L
    W -.->|After layer i| V
    T -->|Remote K/V| L
    L -->|K/V into blocks| G[(GPU KV Blocks)]
    G -->|K/V from blocks| V
    V -->|Local K/V| T
    L -.->|Load done| D
    V -.->|Save done| D
    D -->|Finished transfers| X
    X -->|Step output| S
```

KV Connector 把"和外部交换 KV"这件事从 Scheduler 与 GPU Workers 中剥离出来：Scheduler 只需要知道"这条 request 有多少 token 的 KV 可以从外部拿到、什么时候到齐"，GPU Workers 只需要在每层前后调用一次钩子。外部是 KV Store 还是另一个 Engine，由 Connector 的具体实现决定。

**Nodes:**

- Hit Lookup: 查询外部能提供多少 token 的 KV。它与 KV Manager 的 Local Prefix Index 互补：后者只管本地，前者从本地命中的末尾接着查。
- Transfer Planner: 根据 Scheduler 分配好的 blocks，为每个 step 生成搬运计划，即一组"外部位置 ↔ 本地 block id"的对应。
- Finish Policy: request 结束时决定其 blocks 能否立即释放。如果这些 blocks 还在被保存或等待对端读取，就要求延迟释放。
- Load KV / Save KV: 按计划逐层加载或保存 K/V。
- Completion Tracker: 汇总各 request 的搬运进度，只有所有层、所有 GPU Worker 都完成后才报告完成。

**Flows:**

- Lookup external KV / External hits: Scheduler 调度新 request 时询问外部命中长度，命中部分不再需要 prefill。
- Query: Hit Lookup 用 store key 经 KV Transfer 查询外部 KV。它对 Scheduler 隐藏了位置，只返回长度。
- Allocated blocks: KV Manager 为外部命中的部分分配好本地 blocks 后，由 Scheduler 交给 Transfer Planner。
- Connector metadata: 搬运计划随 step plan 一起经 Executor 下发到各 GPU Worker 上的 Worker-side Connector。
- Before / after layer i: GPU Workers 在第 $i$ 层计算前等待该层 K/V 加载完毕，计算后把该层 K/V 交给 Save KV，使传输与计算重叠。
- Remote K/V / Local K/V / K/V into blocks / K/V from blocks: 实际的 K/V 数据，在 KV Transfer 与本地 blocks 之间流动。
- Load done / Save done / Finished transfers: 各层搬运完成后汇总到 Completion Tracker，完成的 request 随 Step output 回到 Scheduler：加载完成的可以进入调度，保存完成的可以释放 blocks。
- Request finished / Free now / delay free: request 结束时 Scheduler 询问 Finish Policy，后者决定立即释放还是等搬运完成后再释放。

### Weight Manager

```mermaid
---
config: { flowchart: { padding: 6, nodeSpacing: 20, rankSpacing: 42 } }
---
flowchart TB
    C["Cluster Manager (optional)"] -->|Launch config| L
    CS[(Checkpoint Store)] -->|Weight files| L

    subgraph WeightManager["Weight Manager"]
        L[Loader] -->|Raw tensors| P[Shard / Convert]
        P -->|Placed shards| A[Memory Accounting]
    end

    P -->|Write params| MW[(Model Weights)]
    MW -->|Parameters| W[GPU Workers]
    A -->|Memory budget| K[KV Manager]
    A -->|Readiness| D[Discovery]
```

**Nodes:**

- Loader: 按 Launch config 中的模型、版本读取权重文件。
- Shard / Convert: 按并行策略（TP、PP 等）切分权重，必要时转换 dtype 或量化格式，并决定每份 shard 放到哪张 GPU。
- Memory Accounting: 统计权重放置后各 GPU 剩余的显存。

**Flows:**

- Launch config / Weight files: Loader 按启动配置从 Checkpoint Store 读取权重文件。静态部署没有 Cluster Manager 时，配置来自启动参数。
- Raw tensors / Write params: 读出的张量经切分后写入各 GPU 的 VRAM。实际的拷贝由各 GPU 所在进程完成，Weight Manager 只决定哪份权重放到哪里。
- Placed shards: 每张 GPU 上实际放置的权重大小。
- Parameters: GPU Workers 在每个 step 读取所需的权重。
- Memory budget: 扣除权重与运行时开销后的剩余显存，决定 KV Manager 的块池大小。
- Readiness: 权重加载完成后，replica 才能向 Discovery 报告就绪。

### Executor

```mermaid
flowchart TB
    S[Scheduler] -->|Step plan| P

    subgraph Executor
        P[Prepare Inputs] -->|Tokens / block tables| D[Dispatch Batch]
        G[Collect Results]
    end

    D -->|Batch inputs| W[GPU Workers]
    D -.->|Execute batch| W
    W -->|Results| G
    G -->|Step output| S
```

**Nodes:**

- Prepare Inputs: 把 step plan 整理成张量：输入 token、位置、Block Table 与 slot mapping。
- Dispatch Batch: 把这一批输入交给所有 GPU Workers 并触发执行。
- Collect Results: 收集 Worker 返回的结果，整理为按 request 组织的输出。

**Flows:**

- Step plan: 本步处理哪些 request、各算哪些 token，以及对应的 block ids。
- Tokens / block tables: 整理好的输入。Block Table 只需增量更新，见 [KV Addressing](#kv-addressing) 中的表 ①。
- Batch inputs / Execute batch: 交付输入并触发 Workers 执行本步。
- Results / Step output: Workers 返回采样出的 token，整理后交回 Scheduler。

### GPU Workers

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart TB
    E[Executor] -->|Batch inputs| R
    E -.->|Run batch| R

    subgraph Workers["GPU Workers"]
        R[Model Runner] -->|Input tensors| K[GPU Kernels]
        R -.->|Launch| K
        K <-->|Intermediate tensors| P[Peer Workers]
        K -->|Logits| S[Sampler]
        R -->|Sampling params| S
    end

    subgraph VRAM
        M[(Model Weights)]
        G[(GPU KV Blocks)]
    end

    M -->|Parameters| K
    K <-->|Read / write| G

    S -->|Token IDs| E
```

**Nodes:**

- Model Runner: 驱动模型完成一次 forward。
- GPU Kernels: 执行矩阵乘、attention 等具体运算。
- Peer Workers: 模型分片时参与同一次计算的其他 Workers。
- Sampler: 根据 logits 与采样参数选出下一个 token。

**Flows:**

- Batch inputs / Run batch: Executor 交来本批输入并发起执行。
- Input tensors / Launch: Model Runner 把 token、位置、Block Table 等输入交给 kernels，并发起 kernel 启动。
- Parameters: kernels 读取本次运算所需的权重。
- Read / write: attention kernel 按 Block Table 读取历史 K/V，并按 slot mapping 写入本步新算出的 K/V。
- Intermediate tensors: 模型分片时，各 Worker 交换激活或部分和，具体内容取决于并行方式。
- Logits / Sampling params: kernels 输出每个候选 token 的分数，Sampler 结合温度、top-p 等参数采样。
- Token IDs: 选出的 token 返回 Executor。

### Cluster Manager

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart TB
    M[Metrics] -->|Serving metrics| P
    S[SLO] -->|Targets| P
    D[Discovery] -->|Health| P

    subgraph Manager["Cluster Manager"]
        P[Planner] -.->|Plan scaling| A[Scaling]
        P -.->|Plan placement| L[Placement]
        P -.->|Plan recovery| R[Recovery]

        A -->|Target count| O[Orchestrator]
        L -->|Assignments| O
        R -->|Recovery plan| O
        O -->|Observed state| P
    end

    O -.->|Manage replicas| X[Engine Replicas]
    O -->|Launch config| X
    X -->|Replica status| O
    X -->|Telemetry| M
```

**Nodes:**

- Metrics / SLO: 观测到的负载、延迟与资源利用率，以及应当满足的服务目标。
- Planner: 比较现状与目标，决定如何调整部署。
- Scaling / Placement / Recovery: 分别决定目标 replica 数、replica 放在哪些 GPU 上，以及如何处理失效的 replica。
- Orchestrator: 执行具体的部署变更，实践中通常经由 Kubernetes 等编排系统落实。
- Engine Replicas: 实际运行的 Engine。

**Flows:**

- Serving metrics / Targets / Health: Planner 的三个输入：实测值、SLO 阈值与 replica 的健康状态。
- Plan scaling / Plan placement / Plan recovery: Planner 按需启动其中一项或几项调整。
- Target count / Assignments / Recovery plan: 三个分支给出的方案，交给 Orchestrator 执行。
- Manage replicas / Launch config: Orchestrator 创建、停止或替换 replica，并在创建时交付启动配置。
- Replica status / Observed state: replica 的实际状态（启动中、就绪、失败）反馈给 Planner。例如目标是三个就绪 replica 而实际只有两个，Planner 据此安排下一轮调整。
- Telemetry: 调整后的运行指标回到 Metrics，形成闭环。

对于整个 Inference System，我们实际上有三个层次的 Scheduling。

- Cluster-level (Planner): 决定 engine 如何使用 resources。
- Request-level (Router): 决定 request 如何使用 engine。
- Engine-level (Scheduler): 决定 request 如何使用 token budget, KV blocks。

### Discovery

```mermaid
---
config: { flowchart: { padding: 6, nodeSpacing: 20, rankSpacing: 42 } }
---
flowchart TB
    X[Service Replicas] -.->|Register / deregister| A
    X -.->|Heartbeat| L
    X -->|Readiness| L

    subgraph Discovery
        A[Registration] -->|Endpoint change| R[Registry]
        L[Lease / Readiness] -.->|Refresh / expire| R
        L -->|Ready flag| R
        R -->|Snapshot / deltas| W[Watch / Lookup]
        W -.->|Read / watch| R
    end

    RT[Router] -.->|Watch engines| W
    F[Frontend] -.->|Lookup router| W
    C[Cluster Manager] -.->|Watch health| W
    W -->|Ready engines| RT
    W -->|Router endpoints| F
    W -->|Health| C
```

**Nodes:**

- Service Replicas: 需要被发现的服务实例，主要是 Engine，也可以是 Router。
- Registration: 处理实例的注册与注销，记录身份、端点与能力（模型、角色等）。
- Lease / Readiness: 跟踪租约是否有效、实例是否已准备好接收 request。
- Registry: 保存当前所有实例记录及其状态。
- Watch / Lookup: 向使用方提供一次性查询或持续订阅。

**Flows:**

- Register / deregister / Endpoint change: 实例上线时注册，正常下线时注销，Registry 随之增删记录。
- Heartbeat / Refresh / expire: 实例定期续租；异常退出的实例因租约过期而被移出可用集合。
- Readiness / Ready flag: 实例是否可以接收 request。正在加载权重的实例可以持续发送 Heartbeat，同时保持未就绪。
- Snapshot / deltas / Read / watch: 一次性查询返回当前快照，持续订阅还会收到后续变更。
- Watch engines / Ready engines: Router 订阅可用的 Engine。
- Lookup router / Router endpoints: Frontend 查询可用的 Router 地址。
- Watch health / Health: Cluster Manager 订阅健康变化，据此决定是否恢复或替换 replica。

### Shared KV

```mermaid
---
config: { flowchart: { padding: 6, nodeSpacing: 20, rankSpacing: 64 } }
---
flowchart TB
    subgraph Store["KV Store"]
        S[Storage Nodes] -->|Block changes| M[Block Directory]
    end
    subgraph Transfer["KV Transfer"]
        ST[Store Transfer]
        PT[Peer Transfer]
    end
    ST -.->|Lookup store keys| M
    M -->|Locations / miss| ST
    ST <-->|Store / load| S

    A[Source Engine] -->|"Save KV (store keys)"| ST
    A -->|Cached blocks| PT

    B[Target Engine] -.->|"Fetch KV (store keys)"| ST
    ST -->|KV / miss| B
    B -.->|"Fetch KV (block hashes)"| PT
    PT -->|KV / miss| B

    A -->|Cache changes| V[KV Events]
    S -->|Store events| V
    V -->|Locality hints| I["Cache Index (in Router)"]
```

图中 Source Engine 产生并持有某段 prefix 的 KV，Target Engine 需要复用它。两端 Engine 与 KV Transfer 之间的交互都经由各自的 KV Connector 完成。

**Nodes:**

- Source Engine / Target Engine: 前者持有某段 prefix 的 KV，后者需要复用它。同一个 Engine 在不同时刻可以扮演两种角色。
- Storage Nodes: 实际保存 KV 数据，可以分布在 DRAM、SSD 或远端存储上。
- Block Directory: 即表 ③，store key → 存储位置。
- Store Transfer: 在 Engine 与 KV Store 之间搬运 KV，必须先查 Block Directory 才能寻址。
- Peer Transfer: 在 Engine 之间直接搬运 KV，不经过 KV Store，只需要知道对端。
- KV Events: 汇集 Engine 与 KV Store 两侧的缓存变化。
- Cache Index: 即表 ④，归属于 Router，记录每段 prefix 在哪些 Engine、哪些存储层级可用。

**Flows:**

- Save KV (store keys) / Store / load: Source Engine 把可复用的 KV 存入 KV Store，按 store key 索引。
- Block changes: Storage Nodes 写入或驱逐数据后更新 Block Directory，使查找反映存储现状。
- Fetch KV (store keys) / Lookup store keys / Locations / miss / KV / miss: Target Engine 按 store key 取回 KV。Store Transfer 先查目录，命中则读取数据，未命中的部分由 Target Engine 本地 prefill。
- Fetch KV (block hashes) / Cached blocks / KV / miss: Target Engine 按 block hashes 直接向 Source Engine 拉取，对端用自己的表 ② 解析。由于对端可能已经驱逐了这些块，同样可能 miss。这样省去了经过存储的一跳，但会占用 Source Engine 的显存带宽与网卡。
- Cache changes / Store events / Locality hints: 两侧的变化经 KV Events 汇入 Cache Index。

这几条 Flow 都是按内容寻址。Disaggregated 部署中 prefill → decode 的交接按 request 寻址（表 ⑤），见下一章。

## Disaggregated Serving

前面所有内容都基于 Aggregated 部署：每个 Engine 同时承担 prefill 与 decode。但两个阶段的特性很不一样：prefill 一次处理整段 prompt，通常是 compute-bound；decode 每步每条 request 只产出一个 token，通常是 memory-bound。放在同一个 batch 里，它们会互相干扰，比如一次长 prefill 会拖慢同 batch 中所有 decode 的 TPOT。

Disaggregated 部署把两个阶段交给不同的 Engine：Prefill Engine 只做 prefill，Decode Engine 只做 decode，中间经 Peer Transfer 交接 KV。它的收益与代价见 [Technique Landscape](/explorations/inference-systems-optimization-technique-landscape) 3.3 节的 Prefill/Decode Disaggregation，这里只关心架构上改变了什么。

由于 KV Connector 已经把"和外部交换 KV"封装好了，改动集中在少数几个 Components 上：

| Component                                                   | Aggregated                                       | Disaggregated                                                                                 |
| ----------------------------------------------------------- | ------------------------------------------------ | --------------------------------------------------------------------------------------------- |
| Router                                                      | 每条 request 选一个 Engine                       | 两阶段派发：先选 Prefill Engine，prefill 完成后再选 Decode Engine                             |
| Scheduler                                                   | 同一个 Engine 内完成 prefill → decode            | Prefill 端生成首 token 后即结束，但 blocks 要等交接完成才释放；Decode 端新增"等待远端 KV"状态 |
| KV Connector                                                | 可选，用于 offload、Shared KV Store、拉取 prefix | 必需，经 Peer Transfer 交接 prompt KV，按 request 寻址（transfer params）                      |
| Peer Transfer                                               | 可选                                             | 必需，且位于 TTFT 的关键路径上                                                                |
| Cluster Manager                                             | 管理同质的 replicas                              | 分别管理 Prefill 池与 Decode 池及其比例，Launch config 带上角色                               |
| Discovery                                                   | 记录 replica 是否就绪                            | 额外记录角色，供 Router 按角色过滤                                                            |
| Frontend、KV Manager、Weight Manager、Executor、GPU Workers | —                                                | 结构不变                                                                                      |

本章的图沿用前文的线型约定（实线为数据，虚线为控制），并用边框标出与 Aggregated 的差异：**橙色粗边框**为新增的节点，**蓝色虚线边框**为行为有变化的节点，**橙色的线**为新增的 Flow。每张图都完整画出该层次的所有 Nodes 与 Flows，但下文只解释新增或有变化的部分，其余与 Aggregated 相同。

### Request Lifecycle

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart TB
    C[Client] -->|Prompt| F[Frontend]
    F -->|Tokenized request| R[Router]
    R e1@-->|Prefill request| PQ
    R e6@-.->|Dispatch| PQ

    subgraph PE["Prefill Engine"]
        PQ[Waiting Queue] -->|Prompt tokens| P[Prefill]
    end

    P e2@-->|Request state| R
    R e3@-->|Decode request| DW
    R e7@-.->|Dispatch| DW
    P e4@-->|Prompt KV| T[Peer Transfer]

    subgraph DE["Decode Engine"]
        DW[Waiting for Remote KV] -.->|KV ready| D[Decode]
        D -->|Next token| O[Token Output]
        O -->|Previous token| D
        O -.->|If more needed| D
    end

    T e5@-->|KV blocks| DW
    O -->|Tokens| F
    O -.->|Finish| F
    F -->|Stream| C

    classDef added stroke:#f76707,stroke-width:2.5px
    classDef changed stroke:#339af0,stroke-width:2px,stroke-dasharray:6 3
    classDef addedEdge stroke:#f76707,stroke-width:2px,fill:none
    class DW,T added
    class R,P changed
    class e1,e2,e3,e4,e5,e6,e7 addedEdge
```

**Nodes:**

- Router: 由可选变为必需，并且一条 request 要派发两次。
- Prefill: 只算 prompt 并产出首个 token，之后这条 request 在 Prefill Engine 上就结束了。
- Waiting for Remote KV: Decode Engine 上的新状态，request 已占有 blocks，但 KV 尚未到齐。
- Peer Transfer: 由可选变为必需，并位于 TTFT 的关键路径上。

**Flows:**

- Prefill request / Request state / Decode request: Router 先把 request 派给 Prefill Engine；prefill 完成后，Prefill Engine 返回接续生成所需的状态（首个 token，以及 decode 端取 KV 所需的 transfer params，即 [KV Addressing](#kv-addressing) 中的表 ⑤）；Router 再据此把 request 派给 Decode Engine。这是 proxy 式的编排。也有系统反过来先把 request 交给 Decode Engine，由它向 Prefill Engine 发起远程 prefill。
- Dispatch: 与 Aggregated 相同的派发控制，只是发生两次。
- Prompt KV + KV blocks: prompt 的 KV 经 Peer Transfer 送达 Decode Engine。可以由 prefill 端逐层推送、与 prefill 计算重叠，也可以由 decode 端在 prefill 完成后主动拉取。
- KV ready: KV 收齐后 request 才能开始 decode，因此 $T_{xfer}$ 中没有被计算掩盖的部分会计入 TTFT。

首个 token 可以由 Prefill Engine 直接返回给 Frontend，也可以交给 Decode Engine 统一输出，图中采用后者。

### System Architecture

```mermaid
---
config: { flowchart: { padding: 6, nodeSpacing: 20, rankSpacing: 40 } }
---
flowchart TB
    subgraph Execution["Execution Plane"]
        F[Frontend] -->|Tokenized request| R[Router]
        R e1@-->|Prefill request| PE[Prefill Engines]
        R e2@-.->|Dispatch| PE
        PE e3@-->|Request state| R
        R e4@-->|Decode request| DE[Decode Engines]
        R e5@-.->|Dispatch| DE
        PE -->|Load| R
        DE -->|Load| R
        DE -->|Tokens| F
        DE -.->|Finish| F
    end

    subgraph Control["Control Plane"]
        C[Cluster Manager]
        D[Discovery]
    end
    C -.->|Manage replicas| PE
    C -.->|Manage replicas| DE
    C -->|"Launch config (role)"| PE
    C -->|"Launch config (role)"| DE
    CK[(Checkpoint Store)] -->|Weights| PE
    CK -->|Weights| DE
    PE -->|Telemetry| C
    DE -->|Telemetry| C
    PE -.->|"Register (role)"| D
    DE -.->|"Register (role)"| D
    D -->|Ready engines by role| R
    D -->|Health| C

    subgraph Shared["Shared KV"]
        subgraph Transfer["KV Transfer"]
            ST["Store Transfer (optional)"]
            PT[Peer Transfer]
        end
        ST <-->|Store / load| K[("KV Store (optional)")]
        V["KV Events (optional)"]
    end
    PE e6@-->|Prompt KV| PT
    PT e7@-->|KV blocks| DE
    DE e8@-.->|Handoff complete| PE
    PE <-->|Save / fetch KV| ST
    DE <-->|Save / fetch KV| ST
    PE -->|Cache changes| V
    DE -->|Cache changes| V
    V -->|Locality hints| R

    classDef changed stroke:#339af0,stroke-width:2px,stroke-dasharray:6 3
    classDef addedEdge stroke:#f76707,stroke-width:2px,fill:none
    class R,PE,DE,PT,C,D changed
    class e1,e2,e3,e4,e5,e6,e7,e8 addedEdge
```

Shared KV 可以与 Disaggregated 共存，例如 Prefill Engine 在交接的同时把可复用的 prefix 存入 KV Store。此时 Shared KV 中只有 Peer Transfer 是必需的。

**Nodes:**

- Prefill Engines / Decode Engines: 同一种 Engine 按角色分成两个池，内部结构不变，运行的负载不同。
- Router、Cluster Manager、Discovery: 都要区分角色，具体变化见下文 [Component Changes](#component-changes)。
- Peer Transfer: 由可选变为必需。

**Flows:**

- Prefill request / Request state / Decode request / Dispatch: 同 Request Lifecycle。
- Prompt KV / KV blocks: P/D 交接按 request 寻址，不经过 block hash。
- Handoff complete: Decode Engine 收齐 KV 后通知 Prefill Engine，后者才能释放这些 blocks。
- Launch config (role): Launch config 中多了角色字段，同一份模型可以按角色选用不同的并行策略，例如 Prefill Engine 用更大的 TP 降低 TTFT，Decode Engine 用更大的 batch 提高吞吐。
- Register (role) / Ready engines by role: Engine 注册时带上角色，Router 据此分别得到两类候选。

### Component Changes

#### Router

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 28, rankSpacing: 52 } }
---
flowchart TB
    F[Frontend] -->|Tokenized request| A

    subgraph Router
        A[Candidate Filter] e1@-->|Prefill candidates| SP[Prefill Selection]
        A e2@-->|Decode candidates| SD[Decode Selection]
        SP e3@-->|Prefill target| O[Two-stage Orchestration]
        SD e4@-->|Decode target| O
        I[Cache Index]
    end

    Router -.->|Watch engines| D[Discovery]
    D -->|Ready engines by role| A
    SP -.->|Lookup block hashes| I
    I -->|Engine hints| SP
    V["KV Events (optional)"] -->|Locality hints| I
    PE[Prefill Engines] -->|Load| SP
    DE[Decode Engines] -->|Load| SD
    O e5@-->|Prefill request| PE
    O e6@-.->|Dispatch| PE
    PE e7@-->|Request state| O
    O e8@-->|Decode request| DE
    O e9@-.->|Dispatch| DE

    classDef added stroke:#f76707,stroke-width:2.5px
    classDef changed stroke:#339af0,stroke-width:2px,stroke-dasharray:6 3
    classDef addedEdge stroke:#f76707,stroke-width:2px,fill:none
    class SD,O added
    class A,SP changed
    class e1,e2,e3,e4,e5,e6,e7,e8,e9 addedEdge
```

**Nodes:**

- Candidate Filter: 按角色把就绪的 Engine 分成两组候选。
- Prefill Selection: 即原来的 Selection，关心 prefix 命中与排队长度，它们决定 TTFT。Cache Index 只为它服务：decode 端的 KV 全部来自交接，不需要查 prefix。
- Decode Selection: 关心剩余 KV 容量与当前 batch 大小，它们决定 TPOT，同时还要考虑与 Prefill Engine 之间的互联以降低 $T_{xfer}$。
- Two-stage Orchestration: 按顺序发起两次派发，并把 Request state 中的 transfer params 转交给 Decode Engine。如果 KV 采用逐层推送，Decode target 必须在 prefill 开始前就确定。

**Flows:**

- Prefill / Decode candidates、Prefill / Decode target: 两路独立的筛选与选择。
- Prefill request / Request state / Decode request / Dispatch: 同 Request Lifecycle，由 Two-stage Orchestration 发起与接收。

#### Scheduler

两类 Engine 运行同一个 Scheduler，只是走不同的分支。先看 Prefill Engine：

```mermaid
---
config: { flowchart: { padding: 6, nodeSpacing: 20, rankSpacing: 38 } }
---
flowchart TB
    RT[Router] -->|Prefill request| W

    subgraph Scheduler["Prefill Engine: Scheduler"]
        W[Waiting Queue] -->|Queued requests| P[Batch Selection]
        R[Running Requests] -->|Active requests| P
        P -->|Budgeted batch| A[KV Check]
        A -.->|Defer / preempt| W
        U[State Update] -.->|Continue| R
        U e1@-.->|Stop after prefill| Z[Finished]
        Z e2@-.->|Delay free| H[Pending Send]
    end

    A -.->|Reserve / reclaim| K[KV Manager]
    K -->|Block IDs / status| A
    A -->|Prefill plan| X[Executor]
    X -->|Step output| U
    Z e3@-.->|Request finished| C[Scheduler-side Connector]
    C e4@-->|Transfer params| RT
    U e5@-->|First token| RT
    X e6@-->|Sends finished| H
    H e7@-.->|Release after handoff| K

    classDef added stroke:#f76707,stroke-width:2.5px
    classDef changed stroke:#339af0,stroke-width:2px,stroke-dasharray:6 3
    classDef addedEdge stroke:#f76707,stroke-width:2px,fill:none
    class H added
    class U,Z,C changed
    class e1,e2,e3,e4,e5,e6,e7 addedEdge
```

**Nodes:**

- State Update: 仍按 step output 推进状态，但 request 产出首个 token 后就停止，即使还没生成完。Running Requests 中留下的只有 chunked prefill 尚未算完的 request。
- Finished: 不再直接释放 blocks，而是询问 Scheduler-side Connector。
- Scheduler-side Connector: 决定延迟释放，并生成 transfer params。
- Pending Send: 已结束、但 blocks 还在等对端读取的 request。它们占着 blocks 却不参与计算。

**Flows:**

- Stop after prefill: 原来的 Stop 条件变为"产出首个 token"。实现上只需把发往 Prefill Engine 的 request 的最大输出长度设为 1，仍是普通的停止条件。
- Request finished / Delay free: request 结束时询问 Connector 是否延迟释放。
- Transfer params / First token: 二者合起来就是 Request state，经 Router 交给 Decode Engine。transfer params 的内容是本 Engine 的 id、地址与这条 request 的 block ids。
- Sends finished / Release after handoff: Step output 报告对端已经读完（即 Handoff complete），blocks 才交还 KV Manager，取代了原来的 Release on finish。

再看 Decode Engine：

```mermaid
---
config: { flowchart: { padding: 6, nodeSpacing: 20, rankSpacing: 38 } }
---
flowchart TB
    RT[Router] e1@-->|Decode request + transfer params| W

    subgraph Scheduler["Decode Engine: Scheduler"]
        W[Waiting Queue] -->|Queued requests| P[Batch Selection]
        R[Running Requests] -->|Active requests| P
        P -->|Budgeted batch| A[KV Check]
        A -.->|Defer / preempt| W
        A e2@-.->|Await KV| DR[Waiting for Remote KV]
        DR e3@-.->|KV ready| W
        U[State Update] -.->|Continue| R
        U -.->|Stop| Z[Finished]
    end

    A e4@-.->|Lookup external KV| C[Scheduler-side Connector]
    C e5@-->|Remote hits| A
    A -.->|Reserve / reclaim| K[KV Manager]
    K -->|Block IDs / status| A
    A e6@-->|Allocated blocks| C
    A -->|Decode plan| X[Executor]
    X -->|Step output| U
    X e7@-->|Receives finished| DR
    Z -.->|Release on finish| K
    U -->|Tokens| F[Frontend]
    Z -.->|Finish| F

    classDef added stroke:#f76707,stroke-width:2.5px
    classDef changed stroke:#339af0,stroke-width:2px,stroke-dasharray:6 3
    classDef addedEdge stroke:#f76707,stroke-width:2px,fill:none
    class DR added
    class A,C changed
    class e1,e2,e3,e4,e5,e6,e7 addedEdge
```

**Nodes:**

- KV Check: 对带 transfer params 的新 request，先经 Connector 得知整段 prompt 的 KV 都能从远端获得，于是只分配 blocks、不安排 prefill。
- Scheduler-side Connector: Remote hits 不需要查询，直接由 transfer params 给出。
- Waiting for Remote KV: 已分配 blocks、等待 KV 到齐的 request。

**Flows:**

- Decode request + transfer params: Router 把 Request state 原样转交过来。
- Lookup external KV / Remote hits: 远端命中长度是整段 prompt 减去本地已命中的部分。
- Allocated blocks: 告诉 Connector 远端 KV 应写入哪些本地 blocks。
- Await KV / Receives finished / KV ready: 接收完成后 request 回到 Waiting Queue，此时它的 prompt 已全部算完，下一次被选中时直接进入 decode。

两端都多出了一个"等待传输"的中间状态，它们占着 blocks 却不参与计算。如果传输变慢，Prefill 端的 KV 容量会先被 Pending Send 耗尽。

#### KV Connector

下图以 decode 端拉取为例，这也是 vLLM NixlConnector 的做法。

```mermaid
---
config: { flowchart: { padding: 6, nodeSpacing: 20, rankSpacing: 40 } }
---
flowchart LR
    subgraph P["Prefill Engine"]
        PS[Scheduler] -.->|Request finished| PF[Finish Policy]
        PF -->|Delay free| PS
        PH[Handshake Listener]
        PG[(GPU KV Blocks)]
        PD[Completion Tracker] -->|Sends finished| PS
    end

    PF e1@-->|"Transfer params (engine, block IDs)"| RT[Router]
    RT e2@-->|Transfer params| DQ

    subgraph D["Decode Engine"]
        DS[Scheduler] -.->|Lookup external KV| DQ[Hit Lookup]
        DQ -->|Remote hits| DS
        DS -->|Allocated blocks| DP[Transfer Planner]
        DP -->|Connector metadata| DX[Executor]
        DX -->|Connector metadata| DL[Load KV]
        DL -->|K/V into blocks| DG[(GPU KV Blocks)]
        DL -.->|Load done| DD[Completion Tracker]
        DD -->|Receives finished| DS
    end

    DL e3@-.->|Layout handshake, once| PH
    PH e4@-->|Base addresses / strides| DL
    DL e5@-.->|Read remote blocks| T[Peer Transfer]
    T e6@-.->|RDMA read| PG
    PG e7@-->|Prompt K/V| T
    T e8@-->|Prompt K/V| DL
    DL e9@-.->|Handoff complete| PD

    classDef added stroke:#f76707,stroke-width:2.5px
    classDef changed stroke:#339af0,stroke-width:2px,stroke-dasharray:6 3
    classDef addedEdge stroke:#f76707,stroke-width:2px,fill:none
    class PH added
    class PF,PD,DQ,DL,T changed
    class e1,e2,e3,e4,e5,e6,e7,e8,e9 addedEdge
```

Connector 的结构与 Aggregated 中相同，图中只画出了这个角色会用到的子组件：Prefill 端的 Hit Lookup、Transfer Planner、Load / Save KV 与 Decode 端的 Save KV 依然存在，同时使用 Shared KV 时才会工作。

**Nodes:**

- Finish Policy（Prefill）: 总是要求延迟释放，并把本端的 engine id 与这条 request 的 block ids 打包为 transfer params。
- Handshake Listener（Prefill）: 新增。对端第一次连接时，告诉它本端 KV 的 layout，即 [KV Addressing](#kv-addressing) 中的 ⓪：每层的 base address、block 大小与 TP 切分方式。
- Completion Tracker（Prefill）: 跟踪的不再是本端的保存，而是对端是否读完。
- Hit Lookup（Decode）: 直接从 transfer params 读出命中长度，不查询外部。
- Load KV（Decode）: 不再按层与计算重叠，而是在 request 被调度之前整段读完，所以 request 才需要 Waiting for Remote KV 状态。
- Peer Transfer: 用单边的 RDMA read 直接读对端显存，Prefill 端的 CPU 不参与搬运。

**Flows:**

- Transfer params: 即表 ⑤，经 Router 从 Prefill 端带到 Decode 端。
- Layout handshake / Base addresses / strides: 对每个对端只做一次，之后 Decode 端就能自己把对端的 block id 换算成地址。
- Read remote blocks / RDMA read / Prompt K/V: Decode 端按"对端 block id → 本地 block id"逐对读取。两端 TP 不同时（例如 Prefill TP=4、Decode TP=2），一个本地 block 要从多个对端 rank 读取并拼接，这就是 Connector 需要知道对端 layout 的原因。
- Handoff complete: 读完后通知 Prefill 端，后者的 Completion Tracker 据此报告 Sends finished。为防止 Decode 端故障导致 blocks 永远不被释放，Prefill 端通常还会设置超时，到期后强制释放。

另一种做法是 prefill 端逐层推送：Prefill 端的 Save KV 在每层计算后把该层 K/V 写入 Decode 端事先分配好的 blocks，传输可以与 prefill 计算重叠。代价是 Decode target 与它的 block ids 必须在 prefill 开始前确定，此时 transfer params 的方向反过来，由 Decode 端交给 Prefill 端。

#### Cluster Manager & Discovery

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart TB
    M[Metrics] -->|TTFT / TPOT per pool| P
    S[SLO] -->|Targets| P

    subgraph Manager["Cluster Manager"]
        P[Planner] -.->|Plan scaling| A[Scaling]
        P -.->|Plan placement| L[Placement]
        P -.->|Plan recovery| RC[Recovery]
        A -->|"Target count (P, D)"| O[Orchestrator]
        L -->|Assignments| O
        RC -->|Recovery plan| O
        O -->|Observed state| P
    end

    O -.->|Manage replicas| PE[Prefill Engines]
    O -.->|Manage replicas| DE[Decode Engines]
    O -->|"Launch config (role=prefill)"| PE
    O -->|"Launch config (role=decode)"| DE
    PE -->|Replica status| O
    DE -->|Replica status| O
    PE -->|Telemetry| M
    DE -->|Telemetry| M

    subgraph Discovery
        RG[Registration] -->|Endpoint change| G[Registry]
        LS[Lease / Readiness] -.->|Refresh / expire| G
        LS -->|Ready flag| G
        G -->|Snapshot / deltas| W[Watch / Lookup]
        W -.->|Read / watch| G
    end

    PE -.->|"Register (role)"| RG
    DE -.->|"Register (role)"| RG
    PE -.->|Heartbeat| LS
    DE -.->|Heartbeat| LS
    RT[Router] -.->|Watch engines| W
    W -->|Ready engines by role| RT
    F[Frontend] -.->|Lookup router| W
    W -->|Health| P

    classDef changed stroke:#339af0,stroke-width:2px,stroke-dasharray:6 3
    class P,A,L,RC,G changed
```

**Nodes:**

- Planner / Scaling: 要分别看两个 SLO：TTFT 主要由 Prefill 池决定，TPOT 主要由 Decode 池决定。两个池独立扩缩容，P:D 比例需要随负载构成（输入与输出长度之比）调整，否则一侧闲置而另一侧排队。
- Placement: 要尽量把会配对的 Prefill 与 Decode Engine 放在高带宽互联的同一域内，以降低 $T_{xfer}$。
- Recovery: 要区分两端：Prefill Engine 故障只需重新 prefill；Decode Engine 故障则会丢失已经交接过去的 KV，而 Prefill 端早已释放了它们。
- Registry: 每条记录多了角色字段。

**Flows:**

- TTFT / TPOT per pool、Target count (P, D): 指标与扩缩容目标都按池区分。
- Launch config (role)、Register (role)、Ready engines by role: 角色从启动配置一路传到 Router 的候选集合。

#### 其余 Components

Frontend 不变；KV Manager、Weight Manager、Executor、GPU Workers 的结构也不变，两类 Engine 只是运行的负载不同。KV Manager 中 blocks 的生命周期变长了（要覆盖交接过程），但这是由 Scheduler 与 KV Connector 控制的，KV Manager 本身的分配与回收逻辑无需修改。
