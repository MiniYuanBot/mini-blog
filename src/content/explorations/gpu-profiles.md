---
title: "GPU Profiles"
description: "A top-down, performance-driven view of GPU architecture, programming model and performance models, with a sourced cheat sheet for CUDA kernel design."
published: 2026-11-25
# featured: true
# draft: true
tags: ["gpu", "cuda", "llm", "inference-system"]
lang: zh-CN
---

这篇文章采用 Top-down、Performance-driven 的视角，梳理 GPU 的硬件架构、编程模型和性能模型，目的是为 CUDA Kernel 的设计与优化提供理论依据和可查的硬件参数。

全文按四层组织，每一层都回答同一个问题：**这个结构会怎样决定 kernel 的上限？**

1. [GPU Architecture](#gpu-architecture)：硬件有哪些资源，它们的数量、容量和带宽各是多少。
2. [GPU Programming](#gpu-programming)：CUDA 的软件抽象分别落在哪些硬件资源上。
3. [GPU Performance](#gpu-performance)：用 Roofline、Little's Law、Occupancy 等模型把资源换算成性能上限。
4. [GPU Optimization](#gpu-optimization)：按瓶颈类型组织优化手段，说明每项手段改变了模型里的哪一项。

最后的 [GPU Performance Cheat Sheet](#gpu-performance-cheat-sheet) 汇总 A10、A100、H20、H100、H200、B200 的参数，写 kernel 时可以直接查。

> [!note] 数据标注约定
> 本文的每个数字都标明性质，因为同一个指标的三种口径可能差 10% 到 50%：
>
> - **[S] Spec**：NVIDIA 产品页或 datasheet 上的规格，通常是 boost clock 下的理论峰值。
> - **[A] Architecture**：架构白皮书、CUDA Programming Guide、Tuning Guide 给出的结构参数，例如 SM 数、寄存器数、共享内存容量。
> - **[M] Measured**：Microbenchmark 论文的实测值，附测试 GPU 型号和条件。
> - **[D] Derived**：我根据上面几类数据推算的值，会给出算式。
> - **[T] Third-party**：没有找到 NVIDIA 公开文档、只能依据第三方整理的数据，可信度最低。
>
> 找不到可靠来源的格子写“未公开”，不做估计。

## GPU Architecture

### 从 GPU 到 SM：层次化的复制结构

GPU 芯片是同一个计算单元被大量复制的结果。以 Hopper 的 GH100 为例，完整芯片的层次如下 [A]：

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart TB
    G["GPU (GH100 full die)"] -->|8 x| GPC["GPC: Graphics Processing Cluster"]
    GPC -->|9 x| TPC["TPC: Texture Processing Cluster"]
    TPC -->|2 x| SM["SM: Streaming Multiprocessor"]
    SM -->|4 x| SMSP["SM sub-partition"]
    G --- L2["L2 cache (60 MB, partitioned)"]
    G --- MC["12 x 512-bit memory controllers"]
    MC --- HBM["HBM stacks"]
    G --- IO["NVLink / PCIe"]
```

![图 1：GH100 完整芯片，含 144 个 SM。中间的 L2 被分成两个分区，周围是 HBM 控制器和 NVLink|credit: [[NVIDIA Hopper Architecture In-Depth|https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/]]](./assets/gpu-gh100-full.png)

完整芯片和实际售卖的产品并不一样。为了提高良率，产品会屏蔽一部分 TPC：

| 配置           | GPC                | TPC | SM  | L2              | 显存控制器       | 来源                                            |
| -------------- | ------------------ | --- | --- | --------------- | ---------------- | ----------------------------------------------- |
| GH100 完整芯片 | 8                  | 72  | 144 | 60 MB           | 12 x 512-bit     | [A] Hopper In-Depth                             |
| H100 SXM5      | 8                  | 66  | 132 | 50 MB           | 10 x 512-bit     | [A] Hopper In-Depth                             |
| H100 PCIe      | 7 或 8             | 57  | 114 | 50 MB           | 10 x 512-bit     | [A] Hopper In-Depth                             |
| A100 SXM4      | —                  | 54  | 108 | 40 MB           | 5120-bit HBM2    | [A] Hopper In-Depth Table 3                     |
| B200           | 8（两颗 die 合计） | —   | 148 | 126 MB（GB200） | 8 个 HBM3e stack | [M] Jarmusch et al.；[A] Blackwell Tuning Guide |

这个层次结构对 kernel 有两个直接影响：

- **SM 是调度和资源分配的基本单位。** 一个 thread block 只会驻留在一个 SM 上，它能用的寄存器、共享内存和 warp 槽位都来自这个 SM。整卡性能约等于单个 SM 的性能乘以 SM 数，所以下面的大部分推导都按 SM 计算。
- **GPC 是 Hopper 之后的一级局部性单元。** Thread Block Cluster 中的 block 保证同时调度在同一个 GPC 内，并通过 GPC 内专用的 SM-to-SM 网络访问彼此的共享内存 [A]。

### SM 内部：四个 sub-partition

![图 2：H100 SM。四个 sub-partition 各自拥有 warp scheduler、寄存器文件和执行单元，共享 L1/Shared Memory 和 TMA|credit: [[NVIDIA Hopper Architecture In-Depth|https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/]]](./assets/gpu-h100-sm.png)

一个 Hopper SM 被分成 4 个 sub-partition（SMSP）。从图 2 可以读出每个 SMSP 的资源 [A]：

| 单元                      | 每 SMSP 数量           | 每 SM 合计       | 对 kernel 的含义                                                     |
| ------------------------- | ---------------------- | ---------------- | -------------------------------------------------------------------- |
| Warp Scheduler + Dispatch | 1（32 thread/clk）     | 4                | 每个 SMSP 每周期最多发射 1 条 warp 指令，这是 **issue bound** 的来源 |
| Register File             | 16384 x 32-bit = 64 KB | 256 KB           | 寄存器是容量最大、带宽最高的片上存储，也是 occupancy 的首要限制      |
| FP32 lane                 | 32                     | 128              | 一条 FFMA warp 指令每周期执行完                                      |
| INT32 lane                | 16                     | 64               | 整数地址计算会和 FP32 争抢发射槽                                     |
| FP64 lane                 | 16                     | 64               | —                                                                    |
| Tensor Core（第 4 代）    | 1                      | 4                | 矩阵乘的主要算力来源                                                 |
| LD/ST                     | 8                      | 32               | 访存指令的地址生成和发射                                             |
| SFU                       | 1 组                   | 每周期 16 个结果 | `exp2`、`rsqrt`、`sin` 等超越函数                                    |

这里最重要的量是 **issue rate**：每个 SMSP 每周期最多发射一条 warp 指令。所以一个 SM 每周期最多发射 4 条 warp 指令。一个 kernel 即使数据都在寄存器里，只要每个有用的 FFMA 或 MMA 旁边跟着太多地址计算、类型转换和分支，它也会先撞上发射带宽，而不是算力上限。

FP32 的峰值可以由这些结构参数直接推出：

$$
P_{\text{FP32}} = N_{\text{SM}} \times 128\ \tfrac{\text{lanes}}{\text{SM}} \times 2\ \tfrac{\text{FLOP}}{\text{FFMA}} \times f_{\text{clk}}
$$

以 A100 为例，$108 \times 64 \times 2 \times 1.41\ \text{GHz} = 19.5\ \text{TFLOPS}$，和 datasheet 一致 [D]。A100 的 SM 只有 64 个 FP32 lane，Hopper 翻倍到 128。

### Tensor Core：算力集中在哪里

Tensor Core 执行矩阵乘累加（MMA）：$D = A \times B + C$。它的吞吐比 CUDA Core 高一个数量级，因此对 GEMM 和 Attention 这类 kernel，**能不能把 Tensor Core 喂饱**决定了性能上限。

用 datasheet 峰值除以 SM 数和时钟，可以反推每个 SM 每周期的 Tensor Core 吞吐 [D]：

$$
\frac{312\ \text{TFLOPS}}{108 \times 1.41\ \text{GHz}} \approx 2048\ \tfrac{\text{FLOP}}{\text{clk}\cdot\text{SM}}\quad(\text{A100, FP16 dense})
$$

Hopper In-Depth 说明 H100 每个 SM 每周期的 MMA 吞吐是 A100 的 2 倍，即 4096 FLOP/clk/SM（FP16/BF16 dense）[A]。用这个值反推，H100 SXM 的 989 TFLOPS 对应的时钟约为 $989 \times 10^{12} / (132 \times 4096) \approx 1.83\ \text{GHz}$；而 FP32 的 67 TFLOPS 反推出约 1.98 GHz [D]。两个峰值用的时钟并不相同，datasheet 没有说明原因。写 kernel 时不要用 FP32 峰值的时钟去推 Tensor Core 峰值。

各代 Tensor Core 在编程接口上的变化比算力变化更值得注意，因为接口决定了操作数从哪里来：

| 架构                | PTX 指令          | 发起粒度               | A / B 操作数来源                  | 累加器位置 | 同步方式                 |
| ------------------- | ----------------- | ---------------------- | --------------------------------- | ---------- | ------------------------ |
| Ampere (sm_80)      | `mma.sync`        | 1 warp                 | 寄存器                            | 寄存器     | 同步                     |
| Hopper (sm_90a)     | `wgmma.mma_async` | 1 warpgroup（4 warp）  | A：寄存器或 smem；B：smem         | 寄存器     | 异步，`wgmma.wait_group` |
| Blackwell (sm_100a) | `tcgen05.mma`     | 单线程发起，支持 2-CTA | smem（经描述符），A 也可来自 TMEM | **TMEM**   | 异步，mbarrier           |

来源：PTX ISA；Luo et al. Table I / VI；Jarmusch et al. Table IV。

这条演进路线的逻辑很清楚：**MMA 的规模越来越大，操作数越来越少经过寄存器。** 寄存器文件的容量和端口带宽是固定的。当 Tensor Core 的吞吐每代翻倍时，再让每个 warp 从寄存器搬运操作数，寄存器就会先成为瓶颈。Hopper 让 B 矩阵直接从 shared memory 读取；Blackwell 进一步把累加器移到专用的 Tensor Memory（TMEM，每 SM 256 KB，512 列 x 128 lane 的 32-bit 单元 [M]），把寄存器留给 epilogue 和其他计算。

### Memory Hierarchy

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 22, rankSpacing: 30 } }
---
flowchart TB
    subgraph SM["Per SM"]
        RF["Register File: 256 KB"]
        TMEM["TMEM: 256 KB (Blackwell only)"]
        L1["L1 / Shared Memory: 256 KB unified (Hopper, B200)"]
    end
    subgraph GPC["Per GPC (Hopper+)"]
        DSM["Distributed Shared Memory via SM-to-SM network"]
    end
    L2["L2 Cache: 40 / 50 / 126 MB, partitioned"]
    HBM["HBM: 80 to 192 GB"]
    HOST["Host memory / peer GPUs"]

    RF <--> L1
    TMEM <--> L1
    L1 <--> DSM
    L1 <--> L2
    L2 <--> HBM
    HBM <-->|"NVLink / PCIe"| HOST
```

下表汇总各级存储，以 Hopper 为例。注意延迟和带宽两列的来源不同：

| 层级              | 容量（H100 SXM）                           | 作用域                        | 实测 load 延迟（H800 PCIe） | 带宽                                                           |
| ----------------- | ------------------------------------------ | ----------------------------- | --------------------------- | -------------------------------------------------------------- |
| Register          | 64K x 32-bit / SM [A]                      | 线程私有                      | —                           | 由指令吞吐决定                                                 |
| Shared Memory     | 最多 228 KB / SM，单 block 最多 227 KB [A] | Block（Cluster 内可远程访问） | 29.0 cycles [M]             | 实测 127.9 B/clk/SM [M]                                        |
| L1 Cache          | 与 smem 共用 256 KB [A]                    | SM                            | 40.7 cycles [M]             | 实测约 124 B/clk/SM（FP32.v4）[M]                              |
| DSMEM（SM-to-SM） | Cluster 内其他 block 的 smem               | Cluster                       | 约 180 cycles [M]           | 实测峰值约 3.27 TB/s（cluster size 2）[M]                      |
| L2 Cache          | 50 MB [A]                                  | 全 GPU                        | 263.0 cycles [M]            | 实测约 4472 B/clk（FP32.v4），为 global 实测带宽的 4.23 倍 [M] |
| HBM（global）     | 80 GB [S]                                  | 全 GPU                        | 478.8 cycles [M]            | 3.35 TB/s [S]                                                  |

实测数据来自 Luo et al.（arXiv:2402.13499），测试卡为 H800 PCIe（114 SM，最高 1755 MHz），CUDA 12.2，driver 535.104.05。延迟通过单线程 pointer chasing 测得，代表**空载**时的 load-to-use 延迟；有负载时延迟会明显上升。

几个从表中读出的规律：

- **Shared memory 比 L1 hit 还快。** smem 不需要 tag 查找，29 cycles 对 40.7 cycles。这是 GEMM 把 tile 显式搬到 smem 的原因之一。
- **每一级大约慢一个量级。** 论文统计三张卡的平均值：L2 延迟约为 L1 的 6.5 倍，global 约为 L2 的 1.9 倍。
- **Shared memory 带宽是 32 bank x 4 B = 128 B/clk/SM。** 三张卡实测都在 128 B/clk/SM 附近，这个数是 bank conflict 分析和 Tensor Core 供数分析的基础。
- **L2 带宽没有官方规格。** NVIDIA 不公布 L2 带宽，只能依赖实测。H800 上 L2 是 global 实测带宽的 4.23 倍，A100 只有 2.01 倍；Hopper 的 L2 带宽提升明显。

L1 和 shared memory 共用同一块 SRAM，比例由 carveout 决定。H100 和 B200 支持的 smem 容量为 0、8、16、32、64、100、132、164、196、228 KB；CUDA 为每个 block 保留 1 KB，所以单 block 最多可用 227 KB；超过 48 KB 的动态 smem 需要显式 opt-in [A]。

### Interconnect

GPU 内部和外部的互连各有一层：

- **片内 crossbar 与 L2 分区。** H100 的 L2 通过分区 crossbar 组织，每个分区优先缓存直连 GPC 的访存 [A]。B200 由两颗 die 组成，通过 NV-HBI 连接，对软件呈现为一个设备，L2 分区数是 Hopper 的两倍 [M]。这意味着跨分区或跨 die 的访问会更慢，但 NVIDIA 没有公布这部分代价。
- **GPC 内 SM-to-SM 网络。** Hopper 新增，用于 DSMEM。Luo et al. 实测其延迟约 180 cycles，比 L2 低 32% [M]。
- **NVLink / NVSwitch。** A100 为 600 GB/s，H100/H200 为 900 GB/s，B200 为 1.8 TB/s，均为每 GPU 的双向总带宽 [S]。
- **PCIe。** Gen4 x16 为 64 GB/s，Gen5 x16 为 128 GB/s，同样是双向总和 [S]。

即使是 NVLink，带宽也只有本卡 HBM 的约四分之一（H100：900 GB/s 对 3.35 TB/s）。所以多卡 kernel 的设计原则和单卡一致：尽量让数据停在更近的层级，并让通信和计算重叠。

## GPU Programming

### Execution：软件层次如何落到硬件

CUDA 的线程层次和硬件层次几乎一一对应。理解这个映射，才能知道每个 launch 参数在约束什么硬件资源：

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart LR
    subgraph SW["Software"]
        T[Thread]
        W["Warp (32 threads)"]
        WG["Warpgroup (4 warps)"]
        B["Thread Block (CTA)"]
        C["Cluster (Hopper+)"]
        GR[Grid]
    end
    subgraph HW["Hardware"]
        LANE["Lane + registers"]
        SMSP["SM sub-partition"]
        SM4["4 sub-partitions of one SM"]
        SM1[SM]
        GPC1[GPC]
        GPU1[GPU]
    end
    T --> LANE
    W --> SMSP
    WG --> SM4
    B --> SM1
    C --> GPC1
    GR --> GPU1
```

- **Warp 是真正的执行单位。** 32 个线程共享一条指令流（SIMT），每条 warp 指令由一个 SMSP 发射。分支发散时，warp 会依次执行每条路径，不走这条路径的 lane 被屏蔽。Volta 之后每个线程有独立的程序计数器（Independent Thread Scheduling），发散的线程可以交错推进，但同一周期内仍只执行一条路径。
- **Block 是资源分配单位。** 一个 block 的所有 warp 驻留在同一个 SM，block 启动时一次性分配寄存器和 smem，结束时一起释放。所以一个 SM 能同时驻留多少个 block，取决于每个 block 要多少资源（见 [Occupancy](#occupancy)）。
- **Warpgroup 是 Hopper 为 `wgmma` 引入的单位。** 4 个连续 warp 分别落在 4 个 SMSP 上，一起驱动整个 SM 的 4 个 Tensor Core。
- **Cluster 是 Hopper 新增的层级。** Cluster 中的 block 保证同时调度到同一个 GPC，可以通过 DSMEM 互相读写 smem，并使用硬件 cluster barrier。可移植的最大 cluster 是 8 个 block；H100 和 B200 opt-in 后最多 16 个 [A]。
- **Grid 中的 block 之间没有执行顺序保证。** Block 按硬件空位分批（wave）调度到 SM 上。

### Memory：变量落在哪里

| 软件中的存储空间               | 硬件位置                                 | 作用域 / 生命周期 | 性能要点                                               |
| ------------------------------ | ---------------------------------------- | ----------------- | ------------------------------------------------------ |
| 局部标量变量                   | 寄存器                                   | 线程              | 最快；数量受每线程最多 255 个寄存器限制 [A]            |
| 寄存器溢出、动态索引的局部数组 | Local memory = **DRAM**（经 L1/L2 缓存） | 线程              | “local” 指作用域，不是位置；溢出时延迟可能变成数百周期 |
| `__shared__`                   | SM 上的 smem SRAM                        | Block             | 可编程的 scratchpad，要注意 bank conflict              |
| Cluster 内远程 smem            | 其他 SM 的 smem，经 SM-to-SM 网络        | Cluster           | 比 L2 快，但比本地 smem 慢得多                         |
| `__constant__`                 | DRAM + 每 SM 的 constant cache           | Grid              | warp 内所有线程读同一地址时最快；地址不同则串行化      |
| Global（`cudaMalloc`）         | HBM，经 L2 和 L1                         | 应用              | 以 32 B sector 为传输粒度，要合并访问                  |
| TMEM（Blackwell）              | SM 上的 Tensor Memory                    | CTA 显式分配      | 只能通过 `tcgen05.*` 指令访问                          |

内存模型的另一面是**可见性**。CUDA 的 memory fence 和原子操作都带作用域：`thread`、`block`（cta）、`cluster`、`gpu`（device）、`system`。作用域越大，需要等待的写回路径越长，代价越高。很多正确性 bug 来自作用域用小了，很多性能问题来自作用域用大了。

### Instruction：从 CUDA C++ 到 SASS

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart LR
    CPP["CUDA C++ / CUTLASS / Triton"] -->|NVCC front end| PTX["PTX (virtual ISA)"]
    PTX -->|"ptxas (per sm_XX)"| SASS["SASS (native ISA)"]
    SASS -->|cuobjdump / nvdisasm| READ[Inspect]
```

PTX 是稳定的虚拟指令集，SASS 才是硬件真正执行的指令。性能分析要看 SASS，因为同一条 PTX 在不同架构上可能被翻译成完全不同的东西。Luo et al. 的反汇编结果是一个典型例子 [M]：

| PTX             | Hopper SASS              | 说明                                  |
| --------------- | ------------------------ | ------------------------------------- |
| `mma`（FP16）   | `HMMA.16816.F32` 等      | 走 Tensor Core                        |
| `wgmma`（FP16） | `HGMMA.64x256x16.F32` 等 | Hopper 专用的 warpgroup MMA           |
| `mma`（INT4）   | 一串 `IMAD`              | **在 Hopper 上退化为 CUDA Core 执行** |

INT4 的例子说明：只看 PTX 会以为用上了 Tensor Core，看了 SASS 才知道没有。常见的 SASS 指令族包括 `FFMA`（FP32 FMA）、`HMMA` / `HGMMA`（Tensor Core）、`LDG` / `STG`（global 访存）、`LDS` / `STS`（smem 访存）、`LDGSTS`（Ampere 的 global 到 smem 异步拷贝）、`LDSM`（`ldmatrix`）和 `BAR`（barrier）。

### Synchronization

同步把并行执行强行串起来，代价随作用域增大而升高：

| 原语                                   | 作用域            | 硬件机制                                                 | 典型用途                         |
| -------------------------------------- | ----------------- | -------------------------------------------------------- | -------------------------------- |
| `__syncwarp()`、shuffle、vote          | Warp              | Warp 内的 lane 交换网络，shuffle 吞吐 32 结果/clk/SM [A] | Warp 级规约、广播                |
| `__syncthreads()`（`bar.sync`）        | Block             | SM 内硬件 barrier；吞吐 16 ops/clk（CC 7.x/8.x）[A]      | smem tile 的生产-消费            |
| Named barrier（`bar.sync id, n`）      | Block 内部分 warp | 同上，最多 16 个                                         | Warp specialization 中的分组同步 |
| `mbarrier`（arrive / wait / tx-count） | Block 或 Cluster  | smem 中的 barrier 对象，Hopper 起可按字节数计数          | TMA 和异步 MMA 的完成通知        |
| Cluster barrier                        | Cluster           | 硬件加速                                                 | DSMEM 读写前后                   |
| Grid sync / kernel 边界                | Grid              | Cooperative launch 或启动新 kernel                       | 全局依赖                         |

Ampere 引入的异步 barrier 把同步拆成两步：线程完成自己的生产后 `arrive`（不阻塞），之后需要数据时再 `wait`。如果两步之间有足够多的独立工作，`wait` 可以立刻返回，barrier 的代价就被隐藏了。Hopper 增加了**事务计数**：barrier 不仅统计到达的线程数，还统计到达的字节数，所以 TMA 搬完数据后可以直接在硬件中完成通知，不需要线程参与 [A]。Hopper 上等待的线程还可以休眠，不必在 smem 上自旋。

### Asynchronous Execution

![图 3：Hopper 上数据搬运、计算与同步的异步重叠|credit: [[NVIDIA Hopper Architecture In-Depth|https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/]]](./assets/gpu-hopper-async.jpg)

异步执行是近几代架构变化最大的部分。每一代都把一件原本由线程逐条完成的事交给专用硬件，让线程去做别的工作：

| 架构      | 机制                          | 原来由谁做                            | 现在由谁做                                                                                    |
| --------- | ----------------------------- | ------------------------------------- | --------------------------------------------------------------------------------------------- |
| Ampere    | `cp.async`（`LDGSTS`）        | 线程先 `LDG` 到寄存器再 `STS` 到 smem | 直接 global 到 smem，不经寄存器；但每个线程仍要生成地址                                       |
| Hopper    | TMA（`cp.async.bulk.tensor`） | 每个线程计算地址、步长、边界          | 一个线程提交描述符，TMA 硬件生成地址、搬运 1D 到 5D tensor，可 multicast 到 cluster 内多个 SM |
| Hopper    | `wgmma.mma_async`             | Warp 同步等待 MMA 完成                | MMA 异步执行，可与下一批数据加载重叠                                                          |
| Blackwell | `tcgen05.mma` + TMEM          | 累加器占用大量寄存器                  | 累加器在 TMEM，单线程发起 MMA                                                                 |

![图 4：A100 上用 LDGSTS 做异步拷贝时，线程仍要负责生成全部地址；H100 的 TMA 由一个线程提交描述符，地址生成由硬件完成|credit: [[NVIDIA Hopper Architecture In-Depth|https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/]]](./assets/gpu-tma-vs-ldgsts.jpg)

在 kernel 之间同样有异步机制：

- **Stream**：同一 stream 内的操作顺序执行，不同 stream 可以并发。H2D/D2H 拷贝由独立的 copy engine 执行，可以和 kernel 重叠。
- **CUDA Graph**：把一串 kernel launch 录制成图，一次提交，摊薄 CPU 端的 launch 开销。LLM decode 这种 kernel 很短、数量很多的场景最受益。
- **Programmatic Dependent Launch（PDL，Hopper+）**：允许下一个 kernel 在上一个 kernel 结束前开始执行 prologue，隐藏 kernel 边界上的空闲。

这些机制带来的模式转变是：**高性能 kernel 从“所有 warp 做同一件事”变成“不同 warp 扮演不同角色”。** 这就是 warp specialization：producer warp 只发 TMA，consumer warp 只发 MMA，二者通过 mbarrier 组成多级流水线。这也是 FlashAttention-3 和 CUTLASS 3.x Hopper kernel 的基本结构。

![图 5：Thread Block Cluster 为 grid 增加一个层级，cluster 内的 block 共同调度在同一个 GPC|credit: [[NVIDIA Hopper Architecture In-Depth|https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/]]](./assets/gpu-h100-clusters.jpg)

## GPU Performance

这一章把前面的资源换算成性能上限。每个模型都回答同一个问题：**kernel 此刻被哪个资源限制，离这个资源的上限还有多远？**

### Roofline 与 Arithmetic Intensity

Roofline 模型 [Williams et al., 2009] 把 kernel 的性能上限写成算力和带宽两者的较小值：

$$
P_{\text{attainable}} = \min\left(P_{\text{peak}},\ I \times \beta\right),\qquad I = \frac{\text{FLOPs}}{\text{Bytes moved}}
$$

其中 $I$ 是 Arithmetic Intensity（算术强度），$\beta$ 是某一级存储的带宽。两条线的交点叫 **ridge point**：

$$
I_{\text{ridge}} = \frac{P_{\text{peak}}}{\beta}
$$

$I < I_{\text{ridge}}$ 的 kernel 是 memory-bound，优化方向是减少数据搬运；$I > I_{\text{ridge}}$ 的 kernel 是 compute-bound，优化方向是提高算力利用率。

![图 6：六款 GPU 的 BF16 dense Roofline（HBM 带宽），圆点是 ridge point。H100 与 H200 算力相同，H200 的带宽更高，所以 ridge point 左移|credit: 根据本文 Cheat Sheet 中的 [S] 数据绘制](./assets/gpu-roofline-bf16.svg)

从图 6 可以读出几个对 LLM inference 很重要的事实 [D]：

- **Ridge point 在 150 到 300 FLOP/B 之间**（H20 除外）。也就是说，每从 HBM 读 1 字节数据，要做 150 次以上的浮点运算才能用满 Tensor Core。
- **Decode 阶段的 GEMV 远在 ridge point 左侧。** Batch size 为 1 时，每个 BF16 权重（2 B）只参与一次乘加（2 FLOP），$I \approx 1$ FLOP/B，比 ridge point 低两个数量级。这时只有 HBM 带宽有意义，H200 比 H100 快的比例接近带宽比 4.8 / 3.35 = 1.43。
- **H20 的 ridge point 只有 37 FLOP/B。** 它的算力约为 H100 的 15%，带宽却更高。所以它在 decode 这类 memory-bound 负载上并不落后多少，在 prefill 这类 compute-bound 负载上则差距很大。

**Hierarchical Roofline。** 只看 HBM 会漏掉片上瓶颈。每一级存储都有自己的屋顶，kernel 的上限是所有屋顶中最低的那个：

$$
P_{\text{attainable}} = \min\left(P_{\text{peak}},\ I_{\text{HBM}}\,\beta_{\text{HBM}},\ I_{\text{L2}}\,\beta_{\text{L2}},\ I_{\text{smem}}\,\beta_{\text{smem}}\right)
$$

同一个 kernel 在不同层级上的算术强度不同，因为每一级的复用程度不同。下面用 GEMM 说明。

### 用 Roofline 设计 GEMM 的 tile

设 $C_{M\times N} = A_{M\times K} B_{K\times N}$，元素大小为 $b$ 字节。

**HBM 层。** 理想情况下每个矩阵只读写一次：

$$
I_{\text{HBM}} = \frac{2MNK}{b\,(MK + KN + MN)}
$$

$M=N=K=4096$、BF16（$b=2$）时，$I_{\text{HBM}} = 4096/3 \approx 1365$ FLOP/B，远高于任何一张卡的 ridge point。所以大 GEMM 从 HBM 的角度看是 compute-bound [D]。

**L2 / tile 层。** 一个 CTA 负责 $B_M \times B_N$ 的输出 tile，沿 K 方向每步加载 $B_M \times B_K$ 的 A 和 $B_K \times B_N$ 的 B：

$$
I_{\text{tile}} = \frac{2 B_M B_N B_K}{b\,(B_M + B_N) B_K} = \frac{2 B_M B_N}{b\,(B_M + B_N)}
$$

这个值和 $B_K$ 无关，只取决于 tile 的形状。BF16 下 [D]：

| Tile $B_M \times B_N$ | $I_{\text{tile}}$（FLOP/B） |
| --------------------- | --------------------------- |
| 64 x 64               | 32                          |
| 128 x 128             | 64                          |
| 256 x 128             | 85                          |
| 256 x 256             | 128                         |

如果没有跨 CTA 的复用，这些字节都要经过 L2。用 H800 上实测的 L2 带宽粗略估算（约 4472 B/clk，按 1.755 GHz 约 7.8 TB/s [M]），H100 的 L2 ridge point 约为 $989 / 7.8 \approx 127$ FLOP/B [D]。128 x 128 的 tile 只有 64 FLOP/B，**单看 L2 就已经是 bandwidth-bound**。这个估算混用了 H800 PCIe 的 L2 实测值和 H100 SXM 的算力峰值，只能作为量级参考，但结论很清楚：Hopper 上的 GEMM 需要更大的 tile，或者需要让多个 CTA 共享一次 L2 读取。这正是 cluster + TMA multicast 的用途：同一行的多个 CTA 共享 A tile，L2 只读一次，multicast 到 cluster 内的多个 SM。

**Shared memory 层。** 以 `wgmma` 为例，一条 `m64n256k16` 指令的计算量是 $2 \times 64 \times 256 \times 16 = 524{,}288$ FLOP；按 H100 每 SM 4096 FLOP/clk 计算，需要 128 个周期，正好等于 Luo et al. 实测的指令延迟 128 cycles [M][D]。这条指令要从 smem 读 A（$64 \times 16 \times 2 = 2$ KB）和 B（$256 \times 16 \times 2 = 8$ KB），合计 10 KB / 128 clk = **80 B/clk**，低于 128 B/clk 的 smem 带宽。换成 `m64n64k16`，需要读 4 KB / 32 clk = **128 B/clk**，正好用满 smem 带宽 [D]。

这解释了 Luo et al. Table X 中观察到的现象：N 越大，wgmma 吞吐越接近峰值。也解释了为什么 `wgmma` 的 N 维可以做到 256：**大的 N 摊薄了 A 矩阵的读取量**。需要说明的是，wgmma 读 smem 的硬件通路是否和普通 `LDS` 共用这 128 B/clk，官方没有公开；这里的推算只说明量级上的约束。

### Little's Law 与 Latency Hiding

GPU 的执行模型很简单：一个 warp 遇到未完成的依赖就停下，scheduler 切换到另一个就绪的 warp。只要随时有就绪的 warp，延迟就被隐藏了。需要多少个“在途”的操作，由 Little's Law 给出：

$$
\text{Concurrency} = \text{Latency} \times \text{Throughput}
$$

**例 1：隐藏 HBM 延迟。** 用 H800 实测的空载 global 延迟 478.8 cycles，按 1.755 GHz 约为 273 ns [M]。要用满 H100 SXM 的 3.35 TB/s，全卡需要在途的字节数为 [D]：

$$
3.35\ \tfrac{\text{TB}}{\text{s}} \times 273\ \text{ns} \approx 915\ \text{KB}\quad\Rightarrow\quad \frac{915\ \text{KB}}{132\ \text{SM}} \approx 6.9\ \tfrac{\text{KB}}{\text{SM}}
$$

如果每个线程发一个 16 B 的向量 load（`float4`），每个 SM 需要约 440 个线程同时有 load 在途，即约 14 个 warp。如果每个线程连续发 4 个互不依赖的 load，只需约 4 个 warp。这是两条等价的路线：**更多的 warp（TLP）或者每个 warp 更多的独立操作（ILP）**。另外，有负载时实际延迟比空载高，所以真实需要的并发度比这个估算更大。

**例 2：隐藏 Tensor Core 延迟。** 一条 `mma.sync.m16n8k16` 的计算量是 $2 \times 16 \times 8 \times 16 = 4096$ FLOP。H100 每个 SMSP 的 Tensor Core 每周期 1024 FLOP，所以这条指令占用 Tensor Core 4 个周期；但它的延迟在 H800 上约为 24 到 33 个周期 [M]。要让 Tensor Core 不空闲，每个 SMSP 需要 6 到 8 条互不依赖的 `mma` 同时在途 [D]。这就是为什么 GEMM 的 warp tile 要同时计算多个 MMA tile，而不能只算一个。

### Occupancy

Occupancy 是一个 SM 上驻留的 warp 数与上限之比：

$$
\text{Occupancy} = \frac{W_{\text{active}}}{W_{\max}},\qquad W_{\text{active}} = n_{\text{blk}} \times \frac{T_{\text{blk}}}{32}
$$

每个 SM 能驻留的 block 数 $n_{\text{blk}}$ 由最紧的那项资源决定：

$$
n_{\text{blk}} = \min\left(
\left\lfloor \frac{W_{\max}}{T_{\text{blk}}/32} \right\rfloor,\
\left\lfloor \frac{R_{\text{SM}}}{R_{\text{thr}}\,T_{\text{blk}}} \right\rfloor,\
\left\lfloor \frac{S_{\text{SM}}}{S_{\text{blk}} + 1\,\text{KB}} \right\rfloor,\
B_{\max}
\right)
$$

其中 $R_{\text{SM}} = 65536$ 个寄存器；寄存器实际按 warp 以固定粒度分配，所以 $R_{\text{thr}}$ 要向上取整到分配粒度。

**例：H100 上的一个 GEMM kernel。** 每 block 128 线程，每线程 128 个寄存器，每 block 48 KB smem [D]：

- 寄存器：$65536 / (128 \times 128) = 4$ 个 block
- Shared memory：$\lfloor 228 / (48 + 1) \rfloor = 4$ 个 block
- Warp 上限：$64 / 4 = 16$ 个 block
- Block 上限：32

结果是 4 个 block，16 个 warp，occupancy 为 25%。

**Occupancy 不是越高越好。** Volkov 在 *Better Performance at Lower Occupancy*（GTC 2010）中指出，延迟可以靠 TLP 隐藏，也可以靠 ILP 隐藏。高性能 GEMM 和 Attention kernel 通常主动选择低 occupancy：每个线程用更多寄存器保存更大的累加器 tile，以此提高数据复用，再用 ILP 和异步流水线隐藏延迟。Occupancy 真正的含义是“可供 scheduler 选择的 warp 数”。只有当 profiler 显示 warp 经常因为无 warp 可选而空闲时，提高 occupancy 才有意义。

### Instruction Throughput

即使数据都在片上，kernel 也可能受限于指令吞吐。这里有两层上限：

1. **发射上限。** 每个 SMSP 每周期最多发射 1 条 warp 指令，每 SM 共 4 条。
2. **功能单元上限。** 每类指令有自己的吞吐。CUDA Programming Guide 给出的每 SM 每周期结果数如下 [A]：

| 指令                                                          | CC 8.0（A100） | CC 8.6（A10） | CC 9.0（H100） |
| ------------------------------------------------------------- | -------------- | ------------- | -------------- |
| FP32 add / mul / FMA                                          | 64             | 128           | 128            |
| FP16 add / mul / FMA（非 Tensor Core）                        | 256            | 128           | 256            |
| FP64 add / mul / FMA                                          | 32             | 2             | 64             |
| FP32 超越函数（`rcp`、`rsqrt`、`__log2f`、`exp2f`、`__sinf`） | 16             | 16            | 16             |
| 32-bit 整数 add                                               | 64             | 64            | 64             |
| Warp shuffle                                                  | 32             | 32            | 32             |

由此可以得到 kernel 设计中常用的几个比例：

- **Softmax 中的 `exp` 很贵。** H100 上 FP32 FMA 和 SFU 的吞吐比为 128 : 16 = 8 : 1；而 Tensor Core 每 SM 每周期 4096 FLOP。Attention 中每个 score 元素做一次 `exp`，对应 $QK^\top$ 和 $PV$ 两次 GEMM 共 $4d$ 次 MMA FLOP（$d$ 为 head dim）。$d = 128$ 时，Tensor Core 算这 512 FLOP 需要 1/8 个周期，SFU 算一个 `exp` 需要 1/16 个周期，二者处在同一量级 [D]。如果 softmax 和 GEMM 串行执行，`exp` 会让 Tensor Core 空闲相当大的比例。FlashAttention-3 把 softmax 和 GEMM 交错执行（ping-pong scheduling），原因正在于此。
- **A10 的 FP64 只有 2 结果/clk/SM。** 写通用代码时一个不小心的 `double` 常量（如 `0.5` 而不是 `0.5f`）就会把计算路径降到 FP64。
- **整数地址计算会占用发射槽。** 如果 GEMM 内循环中每条 `HMMA` 旁边都有几条 `IMAD` 和 `LEA`，发射槽就会被占满。TMA 的价值之一就是把这部分工作移出 SM 的指令流。

### Pipeline

Kernel 的主循环通常由“加载下一块数据”和“计算当前这块数据”组成。设每一级流水线中加载需要 $T_{\text{load}}$，计算需要 $T_{\text{comp}}$，共 $n$ 个 tile：

$$
T_{\text{serial}} = n\,(T_{\text{load}} + T_{\text{comp}}),\qquad
T_{\text{pipelined}} \approx n \cdot \max(T_{\text{load}},\,T_{\text{comp}}) + T_{\text{fill}} + T_{\text{drain}}
$$

流水线最多能带来 2 倍的加速，这发生在 $T_{\text{load}} = T_{\text{comp}}$ 时。流水线的深度 $S$（stage 数）由加载延迟决定：

$$
S \geq \left\lceil \frac{L_{\text{load}}}{T_{\text{comp}}} \right\rceil + 1
$$

但每增加一级 stage，都要多占一份 smem：

$$
S_{\text{smem}} = S \times (B_M + B_N) \times B_K \times b
$$

例如 $B_M = B_N = 128$、$B_K = 64$、BF16 时，每个 stage 占 32 KB，H100 的 227 KB 最多放 6 个 stage（还要给 epilogue 留空间）。所以 tile 大小、stage 数和 occupancy 共用同一块 smem 预算，这是 GEMM 调参的核心 trade-off [D]。

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 22, rankSpacing: 30 } }
---
flowchart LR
    subgraph P["Producer warp (TMA)"]
        L0[Load tile k+2] --> L1[Load tile k+3]
    end
    subgraph Buf["smem ring buffer, S stages"]
        S0[stage 0]
        S1[stage 1]
        S2[stage 2]
    end
    subgraph C["Consumer warpgroups (MMA)"]
        M0[MMA tile k] --> M1[MMA tile k+1]
    end
    L0 -->|"mbarrier: full"| S2
    S0 -->|"data ready"| M0
    M0 -.->|"mbarrier: empty"| S0
```

### 从模型到 Kernel 设计

把上面的模型串起来，得到一个可以重复使用的分析流程：

```mermaid
---
config: { flowchart: { padding: 8, nodeSpacing: 26, rankSpacing: 34 } }
---
flowchart TB
    A["Count FLOPs and bytes per level"] --> B["Compute AI per level"]
    B --> C{"AI vs ridge point?"}
    C -->|"Below HBM ridge"| D["Memory-bound: cut bytes, fuse, quantize"]
    C -->|"Below L2 / smem ridge"| E["On-chip bound: bigger tiles, multicast, swizzle"]
    C -->|"Above all ridges"| F["Compute-bound: Tensor Core, lower precision"]
    D --> G["Little's Law: enough bytes in flight?"]
    E --> G
    F --> H["Enough MMAs in flight? Issue slots free?"]
    G --> I["Profile with Nsight Compute"]
    H --> I
    I -->|"Gap vs model"| J["Check stall reasons, revise model"]
    J --> A
```

最后一步“对照 profiler”不可省略。Nsight Compute 的 **Speed of Light** 部分直接给出计算和访存吞吐占峰值的百分比，对应 Roofline 的两条线；**Memory Workload Analysis** 给出各级存储的流量，对应 Hierarchical Roofline；**Warp State Statistics** 给出 warp 的停顿原因，对应延迟隐藏模型。常见的停顿原因及其含义：

| Stall reason       | 含义                                     | 对应的模型                           |
| ------------------ | ---------------------------------------- | ------------------------------------ |
| Long Scoreboard    | 等待 L1TEX（global、local、texture）返回 | 在途访存不够，或者带宽已满           |
| Short Scoreboard   | 等待 MIO（smem、SFU 等）                 | smem bank conflict 或 SFU 吞吐不足   |
| MIO Throttle       | MIO 队列已满                             | smem 指令过多                        |
| Math Pipe Throttle | 功能单元忙                               | 已经接近该单元的吞吐上限，通常是好事 |
| Barrier            | 等待 `__syncthreads`                     | 负载不均衡或同步过多                 |
| Wait               | 等待固定延迟依赖                         | ILP 不足                             |
| Not Selected       | 有就绪 warp 但没被选中                   | 就绪 warp 足够，延迟已被隐藏         |

## GPU Optimization

这一章按瓶颈组织优化手段。每项手段都说明它改变了上一章模型中的哪一项，以及它的代价。没有免费的优化：几乎每项手段都是在寄存器、smem、occupancy、精度和代码复杂度之间做交换。

### HBM Bandwidth Bound

适用条件：$I_{\text{HBM}} < I_{\text{ridge}}$，Nsight Compute 显示 DRAM 吞吐接近峰值。优化目标是**减少字节数**或者**提高有效带宽**。

| 技术                        | 原理                                        | 收益                                                                         | 适用条件                         | Trade-off                        |
| --------------------------- | ------------------------------------------- | ---------------------------------------------------------------------------- | -------------------------------- | -------------------------------- |
| Coalescing                  | 让一个 warp 的访问落在连续的 32 B sector 中 | 避免读取无用字节，有效带宽可提升数倍                                         | 任何 global 访问                 | 可能需要改数据布局（AoS 改 SoA） |
| 向量化访存                  | 用 `float4` 等 128-bit load                 | 减少指令数和在途请求数；Luo et al. 中 FP32.v4 的 cache 吞吐普遍高于标量 FP32 | 地址 16 B 对齐                   | 需要处理边界                     |
| Kernel fusion               | 中间结果留在寄存器或 smem，不写回 HBM       | 直接减少 HBM 字节数，提高 $I_{\text{HBM}}$                                   | Elementwise、norm、activation 链 | 寄存器压力增大，kernel 变得专用  |
| 降低精度 / 量化             | FP8、INT4 权重等                            | 字节数按比例减少；decode GEMV 的速度近似正比于权重字节数                     | 精度可接受                       | 需要反量化计算，可能影响模型质量 |
| L2 persistence              | 用 access policy window 把热数据钉在 L2     | 反复读取的小数据集避开 HBM                                                   | 工作集小于 L2                    | 挤占其他数据的 L2 空间           |
| 调整访问顺序 / tile swizzle | 让同时运行的 CTA 访问相邻数据               | 提高 L2 命中率，减少 HBM 流量                                                | GEMM 等 2D tiling                | 增加索引计算                     |

LLM decode 是这一类的典型：attention 读 KV cache、GEMV 读权重，都远在 ridge point 左侧。所以 decode 优化的主线是减少字节数（KV cache 量化、权重量化、GQA/MLA）以及增大 batch 来提高 $I$（Continuous Batching），而不是追求更高的 FLOPS。

### On-chip Memory Bound（L2 / Shared Memory）

适用条件：HBM 不忙，但 L2 吞吐很高，或者出现大量 Short Scoreboard / MIO Throttle。

| 技术               | 原理                                                                                                                    | 收益                                        | 适用条件                                 | Trade-off                                                   |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ---------------------------------------- | ----------------------------------------------------------- |
| 增大 tile          | $I_{\text{tile}} = 2B_M B_N / (b(B_M + B_N))$ 随 tile 增大而增大                                                        | 降低 L2 流量                                | 问题规模足够大                           | 占用更多寄存器和 smem，occupancy 下降，tail effect 加重     |
| Register blocking  | 每个线程计算一个 $r \times c$ 的输出块，从 smem 读一次，在寄存器中复用多次                                              | 降低 smem 流量                              | GEMM、卷积                               | 寄存器压力                                                  |
| 避免 bank conflict | smem 共 32 个 4 B 宽的 bank，bank 号为 $(\text{addr}/4) \bmod 32$；同一 warp 内多个线程访问同一 bank 的不同地址会串行化 | n 路冲突时吞吐恢复 n 倍                     | 转置、列访问                             | Padding 浪费 smem；XOR swizzle 增加索引计算                 |
| `ldmatrix`         | 一条指令把 8x8 矩阵块按 MMA fragment 布局从 smem 加载到寄存器                                                           | 减少指令数，布局由硬件处理                  | Ampere 及以后的 `mma.sync`               | 需要配合 swizzle                                            |
| 用更大的 MMA 形状  | 上一章推导：`wgmma` 的 N 越大，每 FLOP 需要的 smem 字节越少                                                             | smem 带宽不再成为瓶颈                       | Hopper `wgmma`，Blackwell `tcgen05`      | 累加器占用的寄存器或 TMEM 更多                              |
| TMA multicast      | 一次 L2 读取广播到 cluster 内多个 SM                                                                                    | 共享 tile 的 L2 流量按 cluster 大小成倍下降 | Hopper+，多个 CTA 共享同一个 A 或 B tile | Cluster 调度约束更严，可能降低可用 SM 数                    |
| DSMEM              | 在 cluster 内交换数据，不经过 global                                                                                    | Hopper In-Depth 称比经 global 快约 7 倍 [A] | Block 之间需要交换中间结果               | 编程复杂；Luo et al. 观察到 cluster 越大，SM-to-SM 吞吐越低 |

### Compute Bound

适用条件：$I$ 远高于所有 ridge point，SM 吞吐接近峰值。

| 技术             | 原理                                                                                                             | 收益                                                              | 适用条件           | Trade-off                    |
| ---------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- | ------------------ | ---------------------------- |
| 使用 Tensor Core | 相比 CUDA Core 高一个数量级的吞吐                                                                                | H100 上 BF16 Tensor Core 是 FP32 CUDA Core 的约 15 倍 [S]         | 计算可以写成矩阵乘 | 需要特定的数据布局和形状对齐 |
| 使用架构专用指令 | Hopper 上 `wgmma` 实测可达 FP16 峰值的约 96%（729 / 756.5 TFLOPS）；同卡 `mma.sync` 只有约 370 到 495 TFLOPS [M] | 在 Hopper 上用 `mma.sync` 会损失约三分之一的算力                  | sm_90a / sm_100a   | 代码不可移植到其他架构       |
| 降低计算精度     | FP8 吞吐是 BF16 的 2 倍，FP4（Blackwell）是 4 倍 [S]                                                             | 吞吐成倍提升                                                      | 推理、部分训练场景 | 需要 scaling，可能影响精度   |
| 减少非 MMA 指令  | 把 softmax 的 `exp` 换成 `exp2` 并预乘 $\log_2 e$，用 FMA 合并乘加                                               | 释放 SFU 和发射槽                                                 | Attention、norm 等 | 可能影响数值精度             |
| 2:4 结构化稀疏   | 每 4 个元素中保留 2 个，Tensor Core 跳过零值                                                                     | 规格上吞吐翻倍；Luo et al. 观察到 A100 上的稀疏 `mma` 达不到 2 倍 | 模型可以被剪枝     | 精度损失，实际收益依赖形状   |

### Latency Bound

适用条件：既不是带宽瓶颈也不是算力瓶颈，各单元吞吐都不高；stall reason 以 Long Scoreboard 或 Wait 为主。

| 技术                           | 原理                                                                        | 收益                                                      | 适用条件                   | Trade-off                        |
| ------------------------------ | --------------------------------------------------------------------------- | --------------------------------------------------------- | -------------------------- | -------------------------------- |
| 提高 occupancy                 | 增加可切换的 warp（TLP）                                                    | 隐藏更多延迟                                              | 资源用量有压缩空间         | 每个线程可用的寄存器和 smem 减少 |
| 提高 ILP                       | 每个线程同时发出多个互不依赖的 load 或 MMA                                  | 不增加 warp 数就能提高在途操作数                          | 可以展开循环               | 寄存器压力                       |
| 多级流水线（`cp.async` / TMA） | 提前 $S-1$ 个 stage 发出加载                                                | 加载延迟与计算重叠，最多约 2 倍                           | 主循环有规律的 tile 迭代   | 每多一级多占一份 smem            |
| Warp specialization            | Producer warp 负责搬运，consumer warp 负责计算，用 mbarrier 同步            | 两类工作真正并行，producer 可以少用寄存器（`setmaxnreg`） | Hopper+ 的 GEMM、Attention | 代码复杂度高，需要细致的同步     |
| 减少同步                       | 用 warp 级原语代替 block barrier，用 split arrive/wait 代替 `__syncthreads` | 减少 Barrier stall                                        | 规约、生产-消费            | 正确性更难保证                   |

### Parallelism and Scheduling Bound

适用条件：整体利用率低，但单个 SM 内部效率尚可；常见于小问题、矩形问题和很短的 kernel。

| 技术                   | 原理                                                                                                                                                                                | 收益                                                          | 适用条件                                           | Trade-off                                      |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | -------------------------------------------------- | ---------------------------------------------- |
| 处理 wave quantization | CTA 数为 $n$，一 wave 能容纳 $w = N_{\text{SM}} \times n_{\text{blk}}$ 个 CTA，效率为 $n / (w \lceil n/w \rceil)$；例如 132 个 SM、每 SM 1 个 CTA、133 个 tile 时效率只有 50.4% [D] | 消除最后一个 wave 的空闲                                      | Tile 数刚好超过 wave 容量                          | 需要调 tile 大小或换调度策略                   |
| Split-K / Stream-K     | 沿 K 维切分，增加 CTA 数                                                                                                                                                            | M、N 很小而 K 很大时能用满 SM                                 | Decode 的 GEMM                                     | 需要额外的规约，多一次读写                     |
| Persistent kernel      | 启动与 SM 数相同的 CTA，在 kernel 内循环领取 tile                                                                                                                                   | 消除 CTA 启动开销，可以让 epilogue 与下一个 tile 的主循环重叠 | 大量同构 tile                                      | 调度逻辑写在 kernel 内，复杂                   |
| CUDA Graph             | 一次提交一串 kernel                                                                                                                                                                 | 消除逐个 launch 的 CPU 开销                                   | 形状固定、重复执行的 kernel 序列（如 decode step） | 形状变化需要重新录制，或者按 bucket 准备多张图 |
| PDL                    | 下一个 kernel 提前开始 prologue                                                                                                                                                     | 隐藏 kernel 边界的空闲                                        | Hopper+，相邻 kernel 有依赖                        | 需要在代码中显式标注依赖点                     |

### Control Flow and Atomics

| 技术                 | 原理                                                                              | 收益                      | Trade-off                |
| -------------------- | --------------------------------------------------------------------------------- | ------------------------- | ------------------------ |
| 减少 warp divergence | 让分支条件按 warp 对齐（例如依赖 `threadIdx.x / 32`）                             | 避免多条路径串行执行      | 可能需要重排数据         |
| Predication          | 短分支被编译成带谓词的指令                                                        | 不会发散                  | 两条路径的指令都会被发射 |
| 分层规约             | Warp shuffle 规约，然后 block 内 smem 规约，最后每个 block 只做一次 global atomic | Atomic 次数减少 32 倍以上 | 多一步同步               |

### Communication Bound（多 GPU）

| 技术           | 原理                                                        | 收益                      | Trade-off                  |
| -------------- | ----------------------------------------------------------- | ------------------------- | -------------------------- |
| 计算与通信重叠 | 把 GEMM 切块，算完一块就发一块（如 all-gather + GEMM 融合） | 通信时间被计算掩盖        | 切块变小会降低 GEMM 效率   |
| 选择合适的互连 | NVLink 900 GB/s 对 PCIe Gen5 128 GB/s，相差约 7 倍 [S]      | 决定 TP / EP 能扩展到多大 | 硬件拓扑决定，软件只能适配 |
| 降低通信精度   | FP8 或更低精度传输                                          | 字节数减少                | 精度损失                   |

## GPU Performance Cheat Sheet

这一节汇总参数，供写 kernel 时查阅。所有 Tensor Core 数值都是 **dense**（不含 2:4 稀疏）。NVIDIA 产品页上带星号的 Tensor Core 数值是稀疏值，本文已除以 2。

几个需要注意的地方：

- **H20** 没有找到 NVIDIA 公开的 datasheet，相关数字来自第三方转载的规格表，标为 [T]。SM 数没有可靠来源。
- **B200** 有多种形态（HGX B200、DGX B200、GB200），功耗和时钟不同。本文使用 HGX B200 的整板规格除以 8 得到单卡值。
- **H200** 与 H100 SXM 使用相同的 GH100 配置；本文抓取的来源没有单独给出 H200 的 SM 数和 L2 容量，表中按 H100 SXM 填写并标注。
- 标注 † 的格子来自我对 GA102 / GH100 架构的了解，但**未在本文引用的来源中核实**，使用前请对照对应的架构白皮书。

### Compute Throughput

单位为 TFLOPS 或 TOPS，dense，boost clock 下的理论峰值：

| GPU               | FP64   | FP64 TC | FP32 | TF32 TC | BF16 / FP16 TC | FP8 TC | INT8 TC | FP4 TC         | 来源               |
| ----------------- | ------ | ------- | ---- | ------- | -------------- | ------ | ------- | -------------- | ------------------ |
| A10               | 未列出 | —       | 31.2 | 62.5    | 125            | —      | 250     | —（INT4：500） | [S] A10 产品页     |
| A100 SXM 80GB     | 9.7    | 19.5    | 19.5 | 156     | 312            | —      | 624     | —              | [S] A100 产品页    |
| H20               | 1      | 未公开  | 44   | 74      | 148            | 296    | 296     | —              | [T]                |
| H100 SXM          | 34     | 67      | 67   | 495     | 989            | 1979   | 1979    | —              | [S] H100 产品页    |
| H200 SXM          | 34     | 67      | 67   | 495     | 989            | 1979   | 1979    | —              | [S] H200 产品页    |
| B200（HGX，单卡） | 37     | 37      | 75   | 1125    | 2250           | 4500   | 4500    | 9000           | [S] HGX 产品页 ÷ 8 |

每 SM 每周期的 Tensor Core 吞吐（FP16 / BF16 dense）[D]：

| 架构                 | FLOP / clk / SM | 推算方式                                        |
| -------------------- | --------------- | ----------------------------------------------- |
| Ampere GA100（A100） | 2048            | $312\ \text{T} / (108 \times 1.41\ \text{GHz})$ |
| Hopper GH100（H100） | 4096            | A100 的 2 倍，Hopper In-Depth [A]               |
| Blackwell（B200）    | 未公开          | NVIDIA 没有公布对应时钟，无法反推               |

### Memory Capacity and Bandwidth

| GPU           | 显存                                       | 显存带宽  | L2                                    | smem / SM（最大） | L1 + smem / SM | 寄存器 / SM | TMEM / SM  | 来源                        |
| ------------- | ------------------------------------------ | --------- | ------------------------------------- | ----------------- | -------------- | ----------- | ---------- | --------------------------- |
| A10           | 24 GB GDDR6                                | 600 GB/s  | 6 MB†                                 | 100 KB            | 128 KB         | 256 KB      | —          | [S] [A] Ampere Tuning Guide |
| A100 SXM 80GB | 80 GB HBM2e                                | 2039 GB/s | 40 MB                                 | 164 KB            | 192 KB         | 256 KB      | —          | [S] [A]                     |
| H20           | 96 GB HBM3                                 | 4.0 TB/s  | 60 MB [T]                             | 228 KB            | 256 KB         | 256 KB      | —          | [T]；CC 9.0 参数 [A]        |
| H100 SXM      | 80 GB HBM3                                 | 3.35 TB/s | 50 MB                                 | 228 KB            | 256 KB         | 256 KB      | —          | [S] [A]                     |
| H200 SXM      | 141 GB HBM3e                               | 4.8 TB/s  | 50 MB†                                | 228 KB            | 256 KB         | 256 KB      | —          | [S] [A]                     |
| B200          | 192 GB HBM3e（DGX B200 每卡可用约 180 GB） | 8 TB/s    | 126 MB（Tuning Guide 给出的是 GB200） | 228 KB            | 256 KB         | 256 KB      | 256 KB [M] | [S] [A] [M]                 |

### Execution Resource Limits

按 Compute Capability 整理，均来自 CUDA Tuning Guide 和 Hopper In-Depth [A]：

| 参数                    | CC 8.0（A100） | CC 8.6（A10） | CC 9.0（H20 / H100 / H200）   | CC 10.0（B200）           |
| ----------------------- | -------------- | ------------- | ----------------------------- | ------------------------- |
| SM 数                   | 108            | 72†           | H100 / H200：132；H20：未公开 | 148 [M]                   |
| Warp size               | 32             | 32            | 32                            | 32                        |
| 最大 warp / SM          | 64             | 48            | 64                            | 64                        |
| 最大线程 / SM           | 2048           | 1536          | 2048                          | 2048                      |
| 最大 block / SM         | 32             | 16            | 32                            | 32                        |
| 最大线程 / block        | 1024           | 1024          | 1024                          | 1024                      |
| 32-bit 寄存器 / SM      | 65536          | 65536         | 65536                         | 65536                     |
| 最大寄存器 / 线程       | 255            | 255           | 255                           | 255                       |
| 最大 smem / SM          | 164 KB         | 100 KB        | 228 KB                        | 228 KB                    |
| 最大 smem / block       | 163 KB         | 99 KB         | 227 KB                        | 227 KB                    |
| 最大 cluster 大小       | —              | —             | 8（可移植），16（opt-in）     | 8（可移植），16（opt-in） |
| SM 寄存器数 / FP32 lane | 1024           | 512           | 512                           | —                         |

最后一行来自 Hopper In-Depth 的 Table 4：Hopper 每个 FP32 lane 分到的寄存器是 A100 的一半。这意味着要用满 Hopper 的 FP32 算力，每个线程可用于复用的寄存器更少。

### Latency

**Memory latency，实测，单位为 cycle** [M]（Luo et al. Table IV，空载 pointer chasing）：

| 层级              | A100 PCIe（1410 MHz） | H800 PCIe（1755 MHz） | RTX 4090（2520 MHz） |
| ----------------- | --------------------- | --------------------- | -------------------- |
| Shared memory     | 29.0                  | 29.0                  | 30.1                 |
| L1 hit            | 37.9                  | 40.7                  | 43.4                 |
| L2 hit            | 261.5                 | 263.0                 | 273.0                |
| Global（DRAM）    | 466.3                 | 478.8                 | 541.5                |
| DSMEM（SM-to-SM） | —                     | 约 180                | —                    |

**Tensor Core instruction latency** [M]：

| 指令                                        | GPU       | 延迟（cycle） | 实测吞吐                           | 来源                    |
| ------------------------------------------- | --------- | ------------- | ---------------------------------- | ----------------------- |
| `mma.sync`（FP16，m16n8k16）                | A100 PCIe | 约 24 到 26   | 约 300 TFLOPS（峰值 312）          | Luo et al. Table VII    |
| `mma.sync`（FP16）                          | H800 PCIe | 约 16 到 24   | 约 370 到 495 TFLOPS（峰值 756.5） | Luo et al. Table VII    |
| `wgmma`（FP16，m64n256k16，SS）             | H800 PCIe | 128           | 729.3 TFLOPS（96.4%）              | Luo et al. Table VIII   |
| `wgmma`（FP8，m64n256k32）                  | H800 PCIe | 128           | 1448 TFLOPS（95.7%）               | Luo et al. Table VIII   |
| `wgmma` m64n64k16 / m64n128k16 / m64n256k16 | Hopper    | 32 / 64 / 128 | —                                  | Jarmusch et al. Table V |
| `tcgen05.mma`（m64n64k16 到 m256n256k16）   | B200      | 11.0 到 11.4  | —                                  | Jarmusch et al. Table V |

`mma.sync` 一行的数字是从论文 Table VII 中按形状区间读出的，表格排版复杂，精确值请回到原文核对。Hopper 的 `wgmma` 延迟随 N 线性增长，而 Blackwell 的 `tcgen05.mma` 延迟几乎不随 tile 大小变化。Jarmusch et al. 由此推测 Blackwell 采用了更宽的空间阵列，而不是更深的时间流水线。这一点是论文作者的推测，并非 NVIDIA 公开的设计。

**测量值与规格的对比** [M] [S]：

| 指标                                                | GPU            | 实测                   | 规格                          | 比例    | 来源                       |
| --------------------------------------------------- | -------------- | ---------------------- | ----------------------------- | ------- | -------------------------- |
| Global memory 带宽                                  | A100 PCIe 40GB | 1407.2 GB/s            | 1555 GB/s                     | 90.5%   | Luo et al. Table V         |
| Global memory 带宽                                  | H800 PCIe      | 1861.5 GB/s            | 2039 GB/s                     | 91.3%   | Luo et al. Table V         |
| Global memory 带宽（STREAM Triad，4 到 16 GB 数组） | B200           | 4.14 TB/s              | 8 TB/s                        | 51.8%   | Jarmusch et al. Table XIII |
| Shared memory 带宽                                  | A100 / H800    | 128.0 / 127.9 B/clk/SM | 128 B/clk/SM（32 bank x 4 B） | 约 100% | Luo et al. Table V         |

B200 的 STREAM 结果只有峰值的一半，论文作者说明是受测试节点显存容量限制、只能使用较小数组所致，不应理解为 B200 只能达到这个带宽。

> [!warning] 未采用的数据
> Jarmusch et al.（arXiv:2512.02189v3）的 Table VII 给出了 B200 和 H200 的 Tensor Core 吞吐，但其中 H200 的 “FP32” 为 378.4 TFLOPS，远超 H200 规格中 67 TFLOPS 的 FP32 峰值；B200 的百分比也以约 2000 TFLOPS 作为 BF16 峰值，与 HGX B200 规格推出的 2250 TFLOPS 不一致。由于无法确定该表的列定义与测试条件，本文不采用这张表中的绝对吞吐值。

### Interconnect

均为每 GPU 的双向总带宽 [S]：

| GPU           | NVLink            | PCIe                   | 来源        |
| ------------- | ----------------- | ---------------------- | ----------- |
| A10           | 不支持            | Gen4 x16：64 GB/s      | A10 产品页  |
| A100 SXM 80GB | 第 3 代：600 GB/s | Gen4 x16：64 GB/s      | A100 产品页 |
| H20           | 900 GB/s [T]      | Gen5 x16：128 GB/s [T] | 第三方      |
| H100 SXM      | 第 4 代：900 GB/s | Gen5 x16：128 GB/s     | H100 产品页 |
| H200 SXM      | 第 4 代：900 GB/s | Gen5 x16：128 GB/s     | H200 产品页 |
| B200（HGX）   | 第 5 代：1.8 TB/s | 未在本文来源中列出     | HGX 产品页  |

### Roofline

HBM 层的 ridge point $I_{\text{ridge}} = P_{\text{peak}} / \beta_{\text{HBM}}$，单位为 FLOP/B [D]：

| GPU           | HBM 带宽   | FP32（CUDA Core） | BF16 TC | FP8 TC | FP4 TC |
| ------------- | ---------- | ----------------- | ------- | ------ | ------ |
| A10           | 0.6 TB/s   | 52                | 208     | —      | —      |
| A100 SXM 80GB | 2.039 TB/s | 9.6               | 153     | —      | —      |
| H20           | 4.0 TB/s   | 11                | 37      | 74     | —      |
| H100 SXM      | 3.35 TB/s  | 20                | 295     | 591    | —      |
| H200 SXM      | 4.8 TB/s   | 14                | 206     | 412    | —      |
| B200          | 8 TB/s     | 9.4               | 281     | 563    | 1125   |

使用这张表时，要记得实际可达到的带宽只有规格值的约 90%（见上面的对比表），实际可达到的 Tensor Core 吞吐也只有峰值的 90% 到 96%。所以实际的 ridge point 和规格值相差不大，但实际的屋顶比图 6 低约 10%。

## References

架构与官方文档：

- NVIDIA. *NVIDIA Hopper Architecture In-Depth*. 2022. <https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/>。本文图 1 到图 5 均出自此文。文中 H100 规格标注为 preliminary，本文的 H100 规格以产品页为准。
- NVIDIA. *NVIDIA Ampere GPU Architecture Tuning Guide*. <https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html>
- NVIDIA. *NVIDIA Hopper Tuning Guide*. <https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html>
- NVIDIA. *NVIDIA Blackwell Tuning Guide*. <https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html>
- NVIDIA. *CUDA C++ Programming Guide*（v12.4，Arithmetic Instructions 与 Technical Specifications per Compute Capability 两节）. <https://docs.nvidia.com/cuda/archive/12.4.0/cuda-c-programming-guide/index.html>
- NVIDIA. *Parallel Thread Execution ISA*. <https://docs.nvidia.com/cuda/parallel-thread-execution/index.html>
- NVIDIA. *Nsight Compute Profiling Guide*. <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html>

产品规格页（2026-11 访问）：

- A10：<https://www.nvidia.com/en-us/data-center/products/a10-gpu/>
- A100：<https://www.nvidia.com/en-us/data-center/a100/>
- H100：<https://www.nvidia.com/en-us/data-center/h100/>
- H200：<https://www.nvidia.com/en-us/data-center/h200/>
- HGX（B200 / B300）：<https://www.nvidia.com/en-us/data-center/hgx/>
- DGX B200：<https://www.nvidia.com/en-us/data-center/dgx-b200/>
- H20（第三方整理，非 NVIDIA 官方）：<https://www.aquanode.io/blog/nvidia-h20-guide>、<https://flopper.io/gpu/nvidia-h20-96gb>

Microbenchmark 论文：

- Weile Luo, Ruibo Fan, Zeyu Li, Dayou Du, Qiang Wang, Xiaowen Chu. *Benchmarking and Dissecting the Nvidia Hopper GPU Architecture*. arXiv:2402.13499, 2024. 测试卡为 A100 PCIe、RTX 4090、H800 PCIe。
- Aaron Jarmusch, Sunita Chandrasekaran. *Microbenchmarking NVIDIA's Blackwell Architecture: An In-depth Architectural Analysis*. arXiv:2512.02189v3, 2026.

性能模型：

- Samuel Williams, Andrew Waterman, David Patterson. *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4), 2009.
- Vasily Volkov. *Better Performance at Lower Occupancy*. GTC 2010.
- Jay Shah et al. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*. arXiv:2407.08608, 2024.
