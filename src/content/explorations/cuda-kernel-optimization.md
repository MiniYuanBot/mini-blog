---
title: "CUDA Kernel Optimization"
description: "A performance-model-driven map of CUDA kernel optimization techniques, with ten measured case studies on an RTX 4060 Laptop GPU."
published: 2026-11-25
# featured: true
# draft: true
tags: ["gpu", "cuda", "llm", "kernel"]
lang: zh-CN
---

作为 [GPU Profiles](/explorations/gpu-profiles) 的续篇，本文讨论的问题是：在 profile 后知道 kernel 的 bottleneck 之后，应该使用那种手段去优化它，相应的要付出什么样的 trade-off？

全文分为五部分：

1. [Performance Model](#performance-model)：把 kernel 的执行时间细分成若干项，每项对应一种资源，便于后续对优化进行归类。
2. [Optimization Design Space](#optimization-design-space)：用 12 个类别组织常见的优化技术，并标出每类作用于模型中的哪一项。
3. [Optimization Techniques](#optimization-techniques)：逐项介绍每种技术，采用 problem-driven 的方法。
4. [Problem-driven Case Studies](#problem-driven-case-studies)：选取了 10 个经典 kernel，逐步优化，每一步给出源码、实测数据和 Roofline 位置，并说明下一步为什么必要。
5. [Optimization Cheat Sheet](#optimization-cheat-sheet)：给出了实际操作时使用的 cheatsheet。

> [!note] 实验环境与数据标注
> 本文的实测数据都来自同一台机器，标注沿用 GPU Profiles 的约定：[S] 产品规格，[A] 架构或文档给出的结构参数，[M] 实测，[D] 由前几类数据推算。
>
> - **GPU**：NVIDIA GeForce RTX 4060 Laptop GPU（AD107，Ada，Compute Capability 8.9）。驱动报告 24 个 SM、32 MB L2、每 SM 100 KB shared memory（单 block 最多 99 KB）、128-bit GDDR6、显存时钟 8001 MHz [A]。
> - **软件**：Windows（WDDM 驱动模型），驱动 616.56，CUDA 12.6。kernel 用 NVRTC 在运行时编译为 `sm_89` cubin，通过 Driver API 启动；参考实现调用 cuBLAS 12.6。
> - **计时**：CUDA event 计时。每个配置先预热至少 300 ms 的 GPU 时间，让笔记本 GPU 离开空闲频率，再取多次运行的中位数，部分配置交错重复 3 次。测量过程中用 NVML 采样 SM 时钟，观察到的范围是 1.86 到 2.61 GHz [M]。
> - **噪声**：笔记本 GPU 的时钟随功耗和温度变化。同一配置的重复测量相差可达 5% 到 7%，本文把小于这个幅度的差异视为噪声。
> - **局限**：这台机器没有安装 Nsight Compute，所以本文不报告硬件计数器。瓶颈的判断来自模型推算和对照实验（每次只改一个因素），文中会给出对应的 Nsight Compute 指标，供读者在自己的环境中验证。

## Performance Model

[GPU Profiles](/explorations/gpu-profiles#gpu-performance) 已经推导过 Roofline、Little's Law、Occupancy 和流水线模型。这里只把它们整理成一个可以拆分的时间公式，作为后文归类优化技术的坐标系。

### kernel Time

忽略细节时，一个 kernel 的执行时间可以写成：

$$
T_{\text{kernel}} \approx \max\Big(
\underbrace{\frac{r \cdot W_{\min}}{\eta_c \, P_{\text{peak}}}}_{\text{compute}},\;
\underbrace{\frac{\alpha \cdot Q_{\min}}{\eta_m \, \beta_{\text{peak}}}}_{\text{memory}}
\Big) + T_{\text{sync}} + T_{\text{launch}}
$$

| 符号                  | 含义                                                | 由谁决定                                           |
| --------------------- | --------------------------------------------------- | -------------------------------------------------- |
| $W_{\min}$            | 算法所需的最少计算量（FLOPs 或指令数）              | 算法                                               |
| $r \ge 1$             | 冗余系数（实现比算法多做的计算）                    | 重复计算、冗余索引、不必要的类型转换               |
| $P_{\text{peak}}$     | 所用计算单元的峰值                                  | 选用 CUDA Core 还是 Tensor Core、选用哪种精度      |
| $\eta_c$              | 计算单元的利用率                                    | 指令混合、发射槽、依赖延迟、ILP                    |
| $Q_{\min}$            | 每个输入读一次、每个输出写一次所需的最少字节数（B） | 算法与数据格式                                     |
| $\alpha \ge 1$        | 访存放大系数（实际搬运的字节数与 $Q_{\min}$ 之比）  | 非合并访问、重复读取、中间结果落回显存、寄存器溢出 |
| $\beta_{\text{peak}}$ | 某一级存储的峰值带宽                                | 硬件                                               |
| $\eta_m$              | 带宽利用率                                          | 在途字节数是否足够（Little's Law）                 |
| $T_{\text{sync}}$     | 同步与串行化                                        | barrier、atomic 竞争、负载不均、最后一个 wave      |
| $T_{\text{launch}}$   | 启动与 host 侧开销                                  | kernel 数量、CPU 提交开销                          |

这个公式说明，一个 kernel 变快只有以下几种途径：

- **减少工作量**：降低 $W_{\min}$ 或 $Q_{\min}$。这需要改变算法或数据格式，例如用二分幂代替连乘、把权重量化为 INT4。
- **消除浪费**：把 $r$ 和 $\alpha$ 压向 1。例如合并访存、kernel fusion、shared memory tiling。
- **换更快的硬件单元**：提高 $P_{\text{peak}}$，例如从 CUDA Core 换到 Tensor Core。
- **提高利用率**：把 $\eta_c$ 和 $\eta_m$ 压向 1。例如增加 ILP、多级流水线、调整 occupancy。
- **减少同步与启动开销**：压缩 $T_{\text{sync}}$ 和 $T_{\text{launch}}$。例如分层规约、CUDA Graph。

### Roofline

先只考虑 $T_{\text{compute}}$ 与 $T_{\text{memory}}$，假设 $\alpha = r = \eta_c = \eta_m = 1$，用最小量定义算术强度 $I = W_{\min} / Q_{\min}$，则 Roofline 给出此时的有效计算性能上限：

$$
P_{\text{attainable}} = \min\left(P_{\text{peak}},\ I \times \beta_{\text{peak}}\right),\qquad I_{\text{ridge}} = \frac{P_{\text{peak}}}{\beta_{\text{peak}}},\ T_{\text{kernel}} \ge \frac{W_{\text{min}}}{P_{\text{attainable}}}
$$

本机的几个上限如下：

| 资源                                 | 数值            | 来源与推算                                                                                                                                                   |
| ------------------------------------ | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| DRAM 带宽                            | 256 GB/s        | [D] $8001\ \text{MHz} \times 2\ (\text{DDR}) \times 128\ \text{bit} / 8$                                                                                     |
| DRAM 带宽，实测最好                  | 242 GB/s        | [M] 本文 kernel 的最好结果，为理论值的 94%；`cuMemcpyDtoD` 为 225 GB/s                                                                                       |
| FP32 CUDA Core                       | 16.0 TFLOPS     | [D] $24\ \text{SM} \times 128\ \text{FMA/clk} \times 2 \times 2.61\ \text{GHz}$，每 SM 128 条 FP32 通路见 CUDA Programming Guide [A]                         |
| FP32，cuBLAS SGEMM 实测              | 7.37 TFLOPS     | [M] 只有上一行的 46%，原因见 [GEMM](#gemm) 一节的讨论                                                                                                        |
| FP16 Tensor Core（FP32 累加，dense） | 32.1 TFLOPS     | [D] Ada 白皮书给出 RTX 4090 为 165.2 TFLOPS [S]，即 128 SM、2.52 GHz 下每 SM 每周期 512 FLOP；按 24 SM、2.61 GHz 换算。cuBLAS 实测 28.9 TFLOPS [M]，与之吻合 |
| Ridge point（FP32 / FP16 TC）        | 62 / 125 FLOP/B | [D] 上表数值相除                                                                                                                                             |

下图把后文 10 个案例中可以计算 FLOPs 的 kernel 画在同一张 Roofline 上。空心点是案例中的第一个版本，实心点是本文最好的版本。

![图 1：RTX 4060 Laptop GPU 的 Roofline 与本文案例的实测位置。横轴用最小字节数计算算术强度，所以访存浪费（α > 1）体现为点低于 roof。竖线表示同一算法的实现改进，点的横坐标不变；GEMV fp16 → W4A16、Attention → FlashAttention 改变了数据格式或算法，横坐标随之右移](./assets/cuda-roofline-rtx4060-laptop.svg)

从图上可以读出两种不同的优化：

- **垂直移动**：算法不变，消除 $\alpha$、$r$ 和利用率上的损失。例如 VecAdd、Reduction、GEMM 的竖线。点最多只能升到 roof 。
- **水平移动**：改变算法或数据格式，使 $Q_{\min}$ 变小，roof 本身随之升高。例如 FlashAttention 不再把 score 矩阵写回显存，算术强度从 16 FLOP/B 变为 2048 FLOP/B；W4A16 把每个权重从 2 字节压缩到约 0.52 字节。

对于贴近 roof 的点，只有水平移动才能继续提速。

### Little's Law

$\eta_m < 1$ 最常见的原因是在途字节数不够：

$$
Q_{\text{inflight}} = \beta \times L_{\text{DRAM}},\ \eta_m = \frac{Q_{\text{inflight}}}{\beta_{\text{peak}} L_{\text{DRAM}}}
$$

我没有在本机上测 DRAM 延迟。如果按 500 ns 的量级估算 [D]，用满 256 GB/s 需要全卡约 128 KB 的请求在途，平均每个 SM 约 5.3 KB。CC 8.9 每个 SM 最多驻留 1536 个线程 [A]。如果每个线程一次只发出一个 1 字节的 load，每个 SM 最多只有 1.5 KB 在途，带宽上限只有峰值的三成左右。[Histogram](#histogram) 中把 `uchar` 读取改成 `uchar4` 后吞吐翻倍，[Reduction](#reduction) 中让每个线程读两个元素后吞吐翻倍，都是这个原因。

### Measurement

本文统一使用两个指标：

$$
\text{Effective bandwidth} = \frac{Q_{\min}}{T},\qquad \text{Effective FLOPS} = \frac{W_{\min}}{T}
$$

分子用最小量而不是实际搬运量。这样，访存放大 $\alpha$ 和冗余计算 $r$ 都会体现为“有效值低于硬件峰值”。如果有 Nsight Compute，可以把模型中的每一项对应到具体的 section：

| 模型项                      | Nsight Compute 中的位置                                                                       |
| --------------------------- | --------------------------------------------------------------------------------------------- |
| 哪一项主导                  | GPU Speed Of Light Throughput：Compute (SM) 与 Memory 吞吐占峰值的百分比                      |
| $\alpha$                    | Memory Workload Analysis 各级流量；Source Counters 中的 uncoalesced global accesses           |
| $\eta_m$                    | `dram__throughput.avg.pct_of_peak_sustained_elapsed`；Warp State 中的 Stall Long Scoreboard   |
| $\eta_c$                    | Compute Workload Analysis 中各 pipe 的利用率；Warp State 中的 Stall Wait / Math Pipe Throttle |
| shared memory bank conflict | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`（以及 `_op_st`）                   |
| Occupancy 与资源            | Occupancy、Launch Statistics（寄存器数、shared memory、wave 数）                              |
| $T_{\text{sync}}$           | Warp State 中的 Stall Barrier / Membar；atomic 相关 stall                                     |
| $T_{\text{launch}}$         | Nsight Systems 时间线上 kernel 之间的空隙                                                     |

## Optimization Design Space

下表按优化的项把常见技术分为 12 类。

| Category             | Optimization Techniques                                                        | 主要作用的模型项                             |
| -------------------- | ------------------------------------------------------------------------------ | -------------------------------------------- |
| Algorithm            | Complexity Reduction、Online Algorithm、Redundant Computation Elimination      | $W_{\min}$、$Q_{\min}$、$r$                  |
| Computation          | Tensor Core、Mixed Precision、Fast Math、Bit Manipulation                      | $P_{\text{peak}}$、$r$                       |
| Instruction          | Loop Unrolling、Vectorized Instructions、ILP、Instruction Fusion               | $\eta_c$、$r$                                |
| Memory Access        | Coalescing、Vectorized Access、Alignment、Padding、Swizzling                   | $\alpha$、$\eta_m$                           |
| Data Reuse           | Shared Memory Tiling、Register Tiling、Cache Reuse、Register Blocking          | $\alpha$（各级存储）                         |
| Data Movement        | Kernel Fusion、Layout Transformation、Recomputation                            | $\alpha$、$Q_{\min}$、$T_{\text{launch}}$    |
| Parallelism          | Thread Mapping、Warp-level Parallelism、Split-K、Persistent Kernel             | $\alpha$、$\eta$、$T_{\text{sync}}$（tail）  |
| Resource Utilization | Occupancy Tuning、Tile Size Tuning、Register Pressure Control                  | $\eta_c$、$\eta_m$、$\alpha$（spill）        |
| Latency Hiding       | Prefetching、Async Copy、Double Buffering、Multi-stage Pipeline                | $\eta_c$、$\eta_m$                           |
| Synchronization      | Warp Shuffle、Hierarchical Reduction、Warp Specialization、Barrier Reduction   | $T_{\text{sync}}$、$\eta_c$                  |
| Runtime              | CUDA Graph、Concurrent Kernels、Memory Pool、Buffer Reuse                      | $T_{\text{launch}}$、显存容量                |
| Numerical            | Scaling、Residual Compensation、Stable Reduction、Mixed Precision Accumulation | 精度（约束条件），间接影响 $P_{\text{peak}}$ |

这些类别不是相互独立的。它们共用同一份 resources：寄存器、shared memory 和 occupancy。增大 tile 能减少 $\alpha$，但会多占 shared memory 和寄存器，从而降低 occupancy 和 $\eta$；增加流水线级数能提高 $\eta$，代价同样是 shared memory。Numerical 一类则是约束条件：Mixed Precision 能提高 $P_{\text{peak}}$、减少 $Q_{\min}$，前提是精度损失在可接受范围内。

## Optimization Techniques

对于每种技术，采用统一的介绍范式：

```mermaid
flowchart LR
    P[Problem] --> B[Bottleneck]
    B --> M[Mechanism]
    M --> I[Implementation]
    I --> G[Benefits]
    I --> T[Trade-offs]
    G --> E[Evaluation]
    T --> E
```

- **Problem**：观察到的现象。
- **Bottleneck**：现象对应模型中的哪一项。
- **Mechanism**：这项技术为什么能改变那一项。
- **Implementation**：在 CUDA 中怎样写。
- **Benefits / Trade-offs**：收益和代价。如果在案例中实测过，会给出数据。
- **Evaluation**：怎样确认它生效了。

### Algorithm

这一类改变的是工作量本身，是唯一能让点在 Roofline 上水平移动的一类。

#### Complexity Reduction

- **Problem**：kernel 已经接近 roof ，但总时间仍然太长。
- **Bottleneck**：$W_{\min}$ 本身太大。
- **Mechanism**：换一个计算量更少的算法。典型例子包括二分幂（$O(p)$ 次乘法降为 $O(\log p)$）、FFT 卷积、Strassen 类矩阵乘、Winograd 卷积。
- **Implementation**：一般在 host 侧改变 kernel 的调用序列，而不是改 kernel 本身。
- **Benefits**：收益与 kernel 的效率无关，按计算量之比获得。[Matrix Exponentiation](#matrix-exponentiation) 中，计算 $A^{64}$ 的 63 次 SGEMM 换成 6 次平方，时间从 143.9 ms 降到 14.1 ms，加速 10.2 倍，接近 $63/6 = 10.5$ [M]。
- **Trade-offs**：数值行为会改变。同一个例子中平方法的相对误差是连乘的 2.8 倍（$1.75 \times 10^{-4}$ 对 $6.2 \times 10^{-5}$）[M]。Strassen 类算法的误差界也比标准 GEMM 差。另外，“更快”的算法往往更不规则，单位计算量的硬件效率更低。
- **Evaluation**：比较总计算量和端到端时间，并检查误差。

#### Online Algorithm

- **Problem**：一个算子需要多次遍历同一份数据，例如 softmax 先求最大值、再求和、最后归一化。
- **Bottleneck**：数据放不进片上存储时，每次遍历都要从显存重读，使 $\alpha$ 成倍增大；更重要的是，需要全局信息才能开始下一步，使算子无法分块融合。
- **Mechanism**：维护一个可以增量更新的状态。Online softmax [Milakov & Gimelshein, 2018] 维护当前最大值 $m$ 和归一化因子 $d$：

  $$
  m_{\text{new}} = \max(m, x),\qquad d_{\text{new}} = d \cdot e^{m - m_{\text{new}}} + e^{x - m_{\text{new}}}
  $$

  两个部分结果也可以用同样的规则合并，所以它天然适合并行规约和分块计算。方差的 Welford 算法也属于这一类。
- **Implementation**：见 [Softmax](#softmax) 中的 `s3`，以及 [FlashAttention](#flashattention) 中按 tile 更新的 $m$、$\ell$ 和输出累加器。
- **Benefits**：Softmax 的行长为 262144（每行 1 MB，超出 L2）时，三遍扫描为 114 GB/s，online 两遍扫描为 151 GB/s，加速 1.32 倍 [M]。它更大的价值在于让 FlashAttention 成为可能。
- **Trade-offs**：每个元素多一次 `exp` 和一次乘法，即 $r > 1$。数据能放进缓存时没有收益：行长 4096 时两者相差不到 2% [M]。
- **Evaluation**：计算显存流量与遍历次数之比；比较行长超出缓存前后的性能。

#### Redundant Computation Elimination

- **Problem**：内循环里有可以提前算好的量，或者同一个值被算了多次。
- **Bottleneck**：$r > 1$，浪费发射槽和功能单元。
- **Mechanism**：把循环不变量提到循环外，或者把常数预先合并进数据。
- **Implementation**：例如 FlashAttention kernel 在加载 $Q$ 时就乘上 $\frac{1}{\sqrt{d}} \log_2 e$，内循环中直接用 `exp2f`，省去每个 score 的一次乘法；RoPE 的 sin/cos 表预先计算；三遍扫描的 softmax 中 `exp` 被算了两次，把结果留在寄存器（`s4`）中就只算一次。
- **Benefits**：直接减少指令数。对 compute-bound 的 kernel 效果明显，对 memory-bound 的 kernel 通常看不到。
- **Trade-offs**：预先计算的结果要占寄存器或显存。
- **Evaluation**：用 `cuobjdump -sass` 检查内循环的指令数，或者看 Nsight Compute 中的 executed instructions。

### Computation

这一类决定 $P_{\text{peak}}$，也就是 roof 的高度。

#### Tensor Core

- **Problem**：GEMM 类 kernel 已经用满 CUDA Core，仍然远低于硬件标称的算力。
- **Bottleneck**：$P_{\text{peak}}$ 选错了单元。本机 FP32 CUDA Core 为 16.0 TFLOPS，FP16 Tensor Core（FP32 累加）为 32.1 TFLOPS [D]。数据中心卡的差距更大，H100 上约为 15 倍 [S]。
- **Mechanism**：Tensor Core 每条指令完成一个小矩阵乘加（如 `16x16x16`），每周期的 FLOPs 远多于逐元素 FMA。
- **Implementation**：可移植性最好的是 `nvcuda::wmma`；性能更高的是 PTX `mma.sync`（配合 `ldmatrix`），以及 Hopper 的 `wgmma` 和 Blackwell 的 `tcgen05`。实际项目中一般使用 CUTLASS 或 CuTe。
- **Benefits**：[GEMM](#gemm) 中，最好的 FP32 kernel 为 7.22 TFLOPS，WMMA 版本为 25.6 TFLOPS，加速 3.5 倍 [M]。
- **Trade-offs**：输入要转换为低精度；矩阵形状需要对齐（例如 16 的倍数）；数据需要按 fragment 布局排列，通常还需要 swizzle。Tensor Core 只有在数据供给跟得上时才有用：直接从显存加载 fragment 的 `t1` 只有 6.84 TFLOPS，比 FP32 SIMT 还慢 [M]。
- **Evaluation**：Tensor pipe 利用率（Nsight Compute 的 `sm__pipe_tensor_op_hmma_cycles_active` 一类指标）和达到的 TFLOPS。

#### Mixed Precision

- **Problem**：memory-bound 的 kernel 读写的字节太多；或者 compute-bound 的 kernel 受限于高精度单元的算力。
- **Bottleneck**：$Q_{\min}$ 太大，或者 $P_{\text{peak}}$ 太低。
- **Mechanism**：存储和乘法使用低精度（FP16、BF16、FP8、INT4），累加使用高精度。
- **Implementation**：输入为 `half` 或 `__nv_bfloat16`，累加器为 `float`；Tensor Core 指令选择 FP32 累加。注意此处加法的误差传播比乘法大，因为我们考虑的是 GEMM 的场景，此时只会涉及一次连乘，但是有多次累加。
- **Benefits**：W4A16 GEMV 把权重字节数降到 FP16 的 1/3.88，时间从 1.109 ms 降到 0.313 ms [M]。TF32 SGEMM 从 7.37 提高到 14.05 TFLOPS [M]。
- **Trade-offs**：精度下降。[Matrix Exponentiation](#matrix-exponentiation) 中，用 FP16 Tensor Core 计算 $A^{64}$ 的相对误差是 $8.6 \times 10^{-3}$，FP32 SGEMM 是 $1.75 \times 10^{-4}$ [M]；TF32 的尾数位数与 FP16 相同，误差也相同 [M]。随机高斯权重做 INT4 RTN 量化后，GEMV 输出的相对误差约为 11% [M]。
- **Evaluation**：在实际数据上测误差，而不只测速度。

#### Fast Math

- **Problem**：kernel 中有大量 `exp`、`log`、除法、开方等超越函数。
- **Bottleneck**：精确版本会展开为多条指令（$r > 1$），并且受 SFU 吞吐限制。CC 8.9 上 FP32 FMA 与超越函数的吞吐比为 128 : 16 [A]。
- **Mechanism**：使用硬件近似指令。`__expf`、`exp2f`、`__fdividef`、`rsqrtf` 各对应一条或少数几条 SFU 指令。
- **Implementation**：逐个调用 intrinsic，或者全局开启 `--use_fast_math`。后者还会把 denormal 置零（ftz），并使用近似除法和开方。
- **Benefits**：在 compute-bound 的 attention、softmax 中减少指令数。本文的 softmax 都是 memory-bound，没有单独测量这一项。
- **Trade-offs**：误差有若干 ulp，denormal 被丢弃。`--use_fast_math` 是全局开关，可能影响不该受影响的代码。
- **Evaluation**：与 FP64 参考比较最大误差；在 SASS 中确认 `MUFU.EX2` 一类指令替换了展开的代码。

#### Bit Manipulation

- **Problem**：低比特格式的打包、解包和类型转换成为瓶颈。
- **Bottleneck**：$r$，即每个有效 FLOP 附带的整数和转换指令。
- **Mechanism**：用位运算代替算术和类型转换。经典的例子是 INT4 → FP16 的 magic number：`0x6400` 是 FP16 的 1024，把 4-bit 整数 $q$ 放进它的尾数低位，得到的 FP16 值恰好是 $1024 + q$，再减去 1024（或 1032，对应对称量化的零点 8）就完成了转换。这样不需要整数到浮点的转换指令，一次移位、一条 `LOP3` 和一条 `HSUB2` 就能处理两个权重 [Kim et al., 2022]。其他常用工具包括 `__byte_perm`、`__popc`、`__funnelshift`、`lop3.b32`。
- **Implementation**：见 [Quantized GEMM](#quantized-gemm) 中的 `q4lop`。
- **Benefits**：**在本文的测试中没有收益。** 两个版本在 B = 1 到 16 时的耗时差异都在噪声范围内 [M]。反汇编显示，编译器为 `sm_89` 生成的转换指令是 `I2FP` 而不是旧的 `I2F`，转换本来就不是瓶颈；真正的开销在别处（见 Quantized GEMM 一节）。
- **Trade-offs**：代码难读；需要离线重排权重的位顺序（这里把 8 个 nibble 交错存放）。
- **Evaluation**：先在 SASS 中确认被替换的指令确实是热点，再决定是否采用。

### Instruction

这一类不改变工作量，而是提高 $\eta_c$：让同样的指令更快地发射完。

#### Loop Unrolling

- **Problem**：内循环很短，循环控制和地址计算占了相当比例的指令。
- **Bottleneck**：$r$（循环开销），以及 ILP 不足导致的 $\eta_c$ 下降。
- **Mechanism**：展开后，编译器可以消除计数器和分支，合并地址计算，并在多次迭代之间重排独立指令。更重要的是，**只有索引在编译期已知，寄存器数组才能留在寄存器里**；否则会被放进 local memory。
- **Implementation**：`#pragma unroll`、模板参数化的循环边界。本文 GEMM 的 `acc[TM*TN]`、FlashAttention 的 `q[64]` 和 `o[64]` 都依赖完全展开。
- **Benefits**：寄存器分块的前提。
- **Trade-offs**：寄存器压力和代码体积增大，可能导致指令缓存缺失。
- **Evaluation**：检查编译结果的 local memory 用量（`cuFuncGetAttribute` 的 `LOCAL_SIZE_BYTES`，或 `-Xptxas -v`）。本文所有 kernel 都为 0。

#### Vectorized Instructions

- **Problem**：低精度数据逐元素处理，每条指令只完成一个元素的计算。
- **Bottleneck**：$\eta_c$，发射槽被占满。
- **Mechanism**：使用 SIMD-within-a-register 指令。`half2` 的 `HFMA2` 一条指令完成两个 FP16 FMA；`__dp4a` 一条指令完成 4 个 INT8 乘加。
- **Implementation**：`__hfma2`、`__hmul2`、`__hsub2`、`__dp4a`。
- **Benefits**：对计算密集的低精度 kernel，每条指令的吞吐翻倍。
- **Trade-offs**：FP16 累加精度低。Quantized GEMM 的 `q4_fast` 用 `half2` 累加每 32 个乘积，输出的最大相对误差从 $2.7 \times 10^{-4}$ 增大到 $5.3 \times 10^{-4}$ [M]。
- **Evaluation**：SASS 中的 `HFMA2` / `HMUL2` 比例。

#### ILP

- **Problem**：每个线程的指令前后依赖，warp 数又不够多，scheduler 经常找不到可发射的指令。
- **Bottleneck**：$\eta_c$ 或 $\eta_m$，对应 Stall Wait 或 Stall Long Scoreboard。
- **Mechanism**：Little's Law 的另一条路线：不增加 warp，而是让每个线程同时有多条互不依赖的指令在途 [Volkov, 2010]。
- **Implementation**：多个独立累加器、一次发出多个 load、展开循环。
- **Benefits**：寄存器密集、occupancy 低的 kernel 依赖它。GEMM 的 8x8 寄存器块每个 k 有 64 条独立 FMA。
- **Trade-offs**：多占寄存器。**带宽已满时没有收益**：GEMV 的 `g4` 用两个独立累加器、每次迭代发出两个 128-bit load，与 `g3` 相比没有变化（237 对 239 GB/s）[M]，因为 `g2` 已经达到 241 GB/s。
- **Evaluation**：Stall Wait 与 Stall Long Scoreboard 的占比是否下降。

#### Instruction Fusion

- **Problem**：常见的运算组合被拆成多条指令。
- **Bottleneck**：$r$。
- **Mechanism**：硬件为常见组合提供单条指令。`FFMA` 完成 $a \times b + c$；`LOP3` 完成任意三输入的位运算；`IMAD` 和 `LEA` 把乘加和移位加合并进地址计算。
- **Implementation**：编译器默认会把 `a * b + c` 合并为 FMA（`-fmad=true`）。需要确定性时可以显式调用 `fmaf` 或 `__fmul_rn` 控制。
- **Benefits**：指令数减少，FMA 还只做一次舍入，精度更高。
- **Trade-offs**：FMA 合并会改变舍入，使 GPU 结果与 CPU 结果在比特级别上不同。
- **Evaluation**：比较 SASS 指令数。

### Memory Access

这一类针对 $\alpha$ 和 $\eta_m$：让每一次访存事务都只搬有用的字节，并让足够多的字节同时在途。

#### Coalescing

- **Problem**：带宽利用率很低，但实际流量很大。
- **Bottleneck**：$\alpha$。全局访存以 32 B 的 sector 为单位。一个 warp 的 32 个线程如果访问连续的 128 B，只需要 4 个 sector；如果每个线程各访问一个不同的 sector，需要 32 个 sector，其中只有 4 B 有用。
- **Mechanism**：让同一个 warp 的相邻线程访问相邻地址。
- **Implementation**：用 `threadIdx.x` 索引最内层（连续）维度；如果访问模式与存储顺序冲突，就改用 shared memory 中转（见 Transpose），或者改变数据布局（AoS 改 SoA）。
- **Benefits**：[Vector Addition](#vector-addition) 中，步长为 2 时有效带宽降到 91.7 GB/s（理论 sector 利用率 50%），步长不小于 8 时降到约 23 GB/s（理论利用率 12.5%，对应上限 32 GB/s）[M]。GEMM 中只交换线程与行列的映射，就从 0.12 提高到 0.85 TFLOPS [M]。
- **Trade-offs**：几乎没有代价，但可能需要修改数据布局。
- **Evaluation**：每个 request 对应的 sector 数（Nsight Compute 的 Source Counters 会直接标出 uncoalesced 访问）。

#### Vectorized Access

- **Problem**：访存已经合并，带宽仍然跑不满；或者访存指令太多。
- **Bottleneck**：$\eta_m$（在途字节数不足），或者 $\eta_c$（LSU 指令发射过多）。
- **Mechanism**：一条 128-bit 指令（`LDG.128`）搬 16 B，在途字节数和指令数比 32-bit 访问改善 4 倍。
- **Implementation**：`float4`、`uint4`、`uchar4` 类型的指针转换，或者 `__ldg` 的向量重载。地址必须按 16 B 对齐。
- **Benefits**：收益取决于是不是“在途字节数不足”。Histogram 把每线程读 1 B 改为 4 B，吞吐从 112 GB/s 提高到 239 GB/s [M]。数据在 L2 内（每数组 4 MB）时，VecAdd 从 351 提高到 384 GB/s [M]。数据量大、已经 DRAM-bound 时，VecAdd 的标量与 `float4` 版本都在 224 到 235 GB/s 之间，差异在噪声内 [M]。
- **Trade-offs**：需要处理不能被 4 整除的尾部，以及不对齐的基址；寄存器用量增加。
- **Evaluation**：SASS 中的 `LDG.E.128`；在途请求数和 Long Scoreboard stall。

#### Alignment

- **Problem**：向量化访存报错，或者访存事务数比预期多。
- **Bottleneck**：$\alpha$。地址没有按 sector 或 cache line 对齐时，一个 warp 的请求会跨越额外的 sector。
- **Mechanism**：`cudaMalloc` 返回的地址至少按 256 B 对齐。问题通常出在指针偏移或行宽（pitch）上。
- **Implementation**：行宽 pad 到 16 B 或 128 B 的倍数（`cudaMallocPitch`），结构体使用 `alignas`。
- **Benefits**：对向量化访存是**正确性要求**：不对齐的 `float4` 访问会触发 misaligned address 错误。对标量访问的影响比想象中小：VecAdd 整体偏移 4 B 后，每个 warp 的请求从 4 个 sector 变为 5 个，但测得的带宽（240 GB/s）与对齐版本没有可区分的差别 [M]。我推测是因为相邻 warp 会用到同一个 sector，L2 吸收了多出来的那部分流量 [D]。
- **Trade-offs**：Padding 浪费少量显存。
- **Evaluation**：sectors / request。

#### Padding

- **Problem**：shared memory 访问比预期慢，典型场景是按列读取。
- **Bottleneck**：shared memory 的 $\alpha$。Shared memory 有 32 个 bank，每个 bank 4 B 宽，地址 $a$ 落在 bank $(a / 4) \bmod 32$。一个 warp 中多个线程访问同一 bank 的不同地址时，访问会被拆成多次。`float tile[32][32]` 按列读，32 个线程全部落在同一个 bank，形成 32 路冲突。
- **Mechanism**：每行多加一个元素（`tile[32][33]`），第 $i$ 行的起始 bank 错开 $i$ 个位置，同一列的 32 个元素分布到 32 个 bank。
- **Implementation**：见 [Transpose](#transpose) 中的 `tr_pad`，以及 GEMM 中 `LDA = BK + 8`。
- **Benefits**：Transpose 在数据放得进 L2（2048 x 2048）时，从 321 提高到 621 GB/s [M]；WMMA GEMM 去掉 padding 后从 25.6 降到 21.5 TFLOPS [M]。
- **Trade-offs**：浪费 shared memory（32 x 33 比 32 x 32 多 3%）。Padding 还会破坏行起始地址的对齐，与 `ldmatrix` 的 16 B 对齐、TMA 的格式要求冲突，这时需要改用 swizzle。
- **Evaluation**：`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` 和 `_op_st.sum`。

#### Swizzling

- **Problem**：与 Padding 相同，但不能浪费空间，或者必须保持对齐。
- **Bottleneck**：shared memory bank conflict。
- **Mechanism**：用 XOR 重新映射列号：第 $r$ 行第 $c$ 列存放在 $c \oplus r$。同一列的不同行被映射到不同的 bank，而映射是一个双射，不浪费空间。CUTLASS / CuTe 中的 `Swizzle<B, M, S>` 和 TMA 的 128B swizzle 模式是同一思想的推广。
- **Implementation**：`tile[r][c ^ r]`，读写两侧使用同一个映射。见 Transpose 中的 `tr_swz`。
- **Benefits**：Transpose 中与 padding 效果相同（630 对 621 GB/s，差异在噪声内）[M]。
- **Trade-offs**：索引计算稍多一些；不同的访问宽度（4 B、16 B）需要不同的 swizzle 参数。
- **Evaluation**：同上。

### Data Reuse

这一类同样针对 $\alpha$，但针对的是重复读取：同一份数据被多个线程或多次迭代使用时，让它从更近的存储层级读取。

#### Shared Memory Tiling

- **Problem**：每个输出元素都要读取一整行或一整列输入，相邻线程反复从显存或 L2 读取同样的数据。
- **Bottleneck**：DRAM / L2 层级的 $\alpha$。
- **Mechanism**：一个 block 协作把一个 tile 加载到 shared memory，然后所有线程从 shared memory 读取。对于 $B \times B$ 的 tile，每个元素从全局内存读一次，在片上被使用 $B$ 次。
- **Implementation**：见 [GEMM](#gemm) 中的 `k3_smem`。
- **Benefits**：从全局内存读取的字节数降低 $B$ 倍。
- **Trade-offs**：**shared memory 本身会成为新的瓶颈。** `k3` 只比 `k2` 快 1.4 倍（1.17 对 0.85 TFLOPS）[M]。原因是它的每次 FMA 都要从 shared memory 读两个 float。按每 SM 每周期 128 B 估算，每 SM 每周期最多完成 16 次 FMA，只有 FP32 峰值（128 FMA/clk）的 12.5%，即约 2.0 TFLOPS [D]。
- **Evaluation**：比较 DRAM 流量与 shared memory 流量。

#### Register Tiling

- **Problem**：shared memory 带宽成为瓶颈，如上面的 `k3`。
- **Bottleneck**：shared memory 层级的 $\alpha$。
- **Mechanism**：在 shared memory 之下再加一级 tiling，把 tile 拆到 warp、再拆到线程。每个线程把要用的 A、B 片段从 shared memory 读入寄存器（GEMM 中的 `ra[TM]`、`rb[TN]`），在寄存器中被重复使用。CUTLASS 把这种层次称为 threadblock tile → warp tile → thread tile。
- **Implementation**：见 `k5_reg2d` 中的 `ra`、`rb`。Tensor Core 版本中对应的是 warp 持有的 `fa[4]`、`fb[2]` 两组 fragment。
- **Benefits**：每个 k 步从 shared memory 读入 $T_M + T_N$ 个值，完成 $T_M \times T_N$ 次 FMA。
- **Trade-offs**：寄存器用量。
- **Evaluation**：shared memory 指令数与 FMA 指令数之比。

#### Cache Reuse

- **Problem**：kernel 有数据复用，但没有显式管理片上存储。
- **Bottleneck**：DRAM 层级的 $\alpha$。
- **Mechanism**：让工作集落在 L1 或 L2 内，由硬件缓存提供复用。方法包括：调整 block 的执行顺序，使同时运行的 block 访问相邻的数据（GEMM 中的 threadblock rasterization / swizzle）；用 `const __restrict__` 或 `__ldg` 走只读路径；CC 8.0 起可以用 access policy window 把热数据保留在 L2 中。
- **Implementation**：主要是安排数据访问顺序。
- **Benefits**：本机 L2 有 32 MB。数据放得进 L2 时，Transpose 达到 621 GB/s，VecAdd 达到 384 GB/s，都超过了 DRAM 峰值 [M]。Softmax 的三遍扫描版本在行长 4096（每行 16 KB）时与单遍扫描一样快，因为后两遍都命中了缓存 [M]。
- **Trade-offs**：依赖硬件行为，问题规模变大时可能突然失效。Softmax 的行长增大到 1 MB 时，三遍扫描的有效带宽下降一半。
- **Evaluation**：L2 hit rate，以及 L2 与 DRAM 的流量之比。

#### Register Blocking

- **Problem**：每个线程只计算一个输出，每次 FMA 都要从 shared memory 读取操作数。
- **Bottleneck**：shared memory 层级的 $\alpha$，以及 $\eta_c$（每条 FMA 伴随多条 load）。
- **Mechanism**：每个线程计算一个 $T_M \times T_N$ 的输出块，累加器全部放在寄存器中。每个 k 步的寄存器级算术强度为：

  $$
  I_{\text{reg}} = \frac{T_M \times T_N}{T_M + T_N}\ \text{FMA per loaded value}
  $$

  $T_M = T_N = 8$ 时，每个值被用 4 次；`k5` 中用 `float4` 从 shared memory 读取，每个 k 步只需 4 条 `LDS.128`，却完成 64 次 FMA。
- **Implementation**：见 `k4_reg1d`（$8 \times 1$）和 `k5_reg2d`（$8 \times 8$）。
- **Benefits**：GEMM 从 1.17（`k3`）提高到 3.25（`k4`）再到 7.22 TFLOPS（`k5`），与 cuBLAS SGEMM 的 7.37 TFLOPS 相当 [M]。
- **Trade-offs**：`k5` 每线程使用 127 个寄存器 [M]。寄存器块再大就会溢出，或者使 occupancy 过低。
- **Evaluation**：寄存器数、local memory 用量，以及 FMA 指令在全部指令中的比例。

### Data Movement

这一类改变“数据要去哪里”。它与 Data Reuse 的区别是：Data Reuse 让同一份数据被读得更少，Data Movement 让一些数据根本不需要搬运。

#### Kernel Fusion

- **Problem**：相邻的几个算子各自读写显存，中间结果写回显存后马上又被读回。
- **Bottleneck**：$\alpha$（中间结果的往返），以及 $T_{\text{launch}}$。
- **Mechanism**：把多个算子合并成一个 kernel，中间结果留在寄存器或 shared memory 中。
- **Implementation**：见 [Softmax](#softmax)、[Quantized GEMM](#quantized-gemm)、[FlashAttention](#flashattention)。
- **Benefits**：Softmax 拆成 3 个 kernel 时每个元素要搬 20 B，融合后只需 8 B，速度提高 2.5 倍（2.943 → 1.184 ms）[M]。先反量化、再做 GEMV 需要 2.547 ms，比直接用 FP16 权重（1.109 ms）还慢；融合进 GEMV 后只需 0.313 ms [M]。
- **Trade-offs**：融合后的 kernel 是专用的，每一种算子组合都需要单独实现；寄存器压力增大。
- **Evaluation**：融合前后的 DRAM 总流量；有效带宽能否维持。

#### Layout Transformation

- **Problem**：数据在内存中的排列顺序与 kernel 的访问顺序不一致，导致非合并访问或 bank conflict。
- **Bottleneck**：$\alpha$。
- **Mechanism**：提前（离线，或者在上一个 kernel 的 epilogue 中）把数据重排成访问友好的布局。常见的做法有 AoS 改 SoA、NCHW 改 NHWC、把矩阵转置存储，以及为特定 kernel 重排量化权重（Marlin [Frantar et al., 2024] 等 kernel 都会这样做）。
- **Implementation**：见 Quantized GEMM 中的 `q4perm`：在 warp 的每一步中，lane $l$ 的第 $j$ 个 32-bit 字存放 $k = 256j + 8l + [0, 8)$ 的权重，使 32 个 lane 读取的激活是连续的 512 B。
- **Benefits**：Batch 为 4、8、16 时，相对于按自然顺序存放的版本分别加速 1.58、1.66、1.91 倍 [M]。
- **Trade-offs**：权重格式与 kernel 绑定，换 kernel 就要重新打包；预处理本身也有成本。
- **Evaluation**：sectors / request，以及 L1 吞吐。

#### Recomputation

- **Problem**：一个中间结果太大，存下来再读回的代价比重新算一遍还高。
- **Bottleneck**：$\alpha$ 或显存容量。
- **Mechanism**：只保存足以快速重算的少量状态。kernel 处在 ridge point 左侧时，多做一些 FLOPs 换取更少的字节是合算的。FlashAttention 的反向传播不保存 $N \times N$ 的注意力矩阵 $P$，而是保存每行的 logsumexp，再用 $Q$、$K$ 重新计算出 $P$ [Dao et al., 2022]；训练中的 activation checkpointing 也是同样的思路。
- **Implementation**：Softmax 的 `s3` 在写回时重新计算 `exp`，而不是在第一遍把它存下来。
- **Benefits**：显存流量和显存占用都减少。
- **Trade-offs**：$r > 1$。只有 kernel 是 memory-bound 时才合算。
- **Evaluation**：比较重算前后的总时间和峰值显存占用。

### Parallelism

这一类决定“哪个线程做哪部分工作”，并保证有足够多的并行工作填满整块 GPU。

#### Thread Mapping

- **Problem**：同样的计算换一种分工方式，性能相差几倍。
- **Bottleneck**：映射同时决定访存是否合并（$\alpha$）、数据能否复用，以及是否有足够的并行度。
- **Mechanism**：让 warp 内相邻的 lane 访问相邻的地址，让需要协作的线程处在同一个 warp 或 block 中。
- **Implementation**：一行由一个线程、一个 warp 还是一个 block 负责；`threadIdx.x` 映射到哪个维度。
- **Benefits**：本文中最便宜也最常见的一类改进 [M]：GEMM 中交换行列映射，快 7 倍；GEMV 从每线程一行改为每 warp 一行，快 3.7 倍；Softmax 从每线程一行改为每 block 一行，快 4.8 倍。
- **Trade-offs**：一行交给一个 warp 或 block 时，就需要 warp 内或 block 内的规约。
- **Evaluation**：sectors / request，以及每个 SM 的负载。

#### Warp-level Parallelism

- **Problem**：每个工作单元（例如一行）太小，用一个 block 会浪费 barrier 开销；用一个线程又无法合并访存。
- **Bottleneck**：$T_{\text{sync}}$ 与 $\alpha$ 之间的取舍。
- **Mechanism**：一个 warp 负责一个工作单元。warp 内的线程天然同步执行，规约用 shuffle 完成，不需要 `__syncthreads()` 和 shared memory。
- **Implementation**：`row = global_warp_id`、`lane = threadIdx.x & 31`，规约用 `__shfl_xor_sync`。见 GEMV 的 `g2` 和 Attention 中的 `softmax_rows`。
- **Benefits**：GEMV 的 `g2` 直接达到 241 GB/s [M]。
- **Trade-offs**：工作单元很长时，一个 warp 的在途请求不够；很短时（例如长度只有 32），大部分 lane 空闲。
- **Evaluation**：带宽是否接近峰值，以及 warp 的活跃 lane 比例。

#### Split-K

- **Problem**：GEMM 的 M、N 很小而 K 很大时（例如 decode 阶段），输出 tile 的数量不足以填满所有 SM。
- **Bottleneck**：并行度不足，表现为 $\eta$ 低。输出 tile 数为 $\lceil M/B_M \rceil \lceil N/B_N \rceil$；在本机上，128 x 128 的 tile、每 SM 驻留 2 个 block 时，至少需要 48 个 tile 才能填满一个 wave [D]。$M = N = 512$ 时只有 16 个 tile：24 个 SM 中只有 16 个有工作，而且每个只驻留 1 个 block，资源利用率只有 1/3。
- **Mechanism**：沿 K 方向切成 $s$ 段，每段由一个 block 计算部分和，block 数变为原来的 $s$ 倍，最后对部分和做一次规约。Stream-K [Osama et al., 2023] 进一步按“迭代数”均分工作，消除最后一个 wave 的空闲。
- **Implementation**：部分和写入临时缓冲区，再由第二个 kernel 规约；或者直接 `atomicAdd` 到输出。
- **Benefits**：小 M、N 时可以把 SM 利用率从 $1/3$ 提高到接近 1。本文没有实测这一项。
- **Trade-offs**：多一次部分和的写回与规约；用 atomic 时结果不确定（浮点加法不满足结合律）。
- **Evaluation**：Launch Statistics 中的 wave 数，以及 SM 的活跃比例。

#### Persistent Kernel

- **Problem**：block 数量很多、每个 block 的工作量很小，block 的启动和初始化（例如清零私有直方图）占了可观的比例；或者需要跨 tile 调度。
- **Bottleneck**：$T_{\text{sync}}$（每个 block 的序言和尾声），以及调度不灵活。
- **Mechanism**：只启动“刚好填满 GPU”的 block 数（SM 数 × occupancy），每个 block 在 kernel 内循环领取工作（grid-stride loop 或原子计数器）。
- **Implementation**：Reduction 的 `r6` 和 Histogram 都使用 grid-stride loop，grid 大小为 $24 \times$ 每 SM 驻留的 block 数。
- **Benefits**：Reduction 的 grid 取 SM 数的 1、2、4、8 倍时性能相同（235 到 241 GB/s）[M]，这说明一个 wave 已经足够。好处是每个 block 只做一次 atomic，规约可以一遍完成，不需要多次启动 kernel；Histogram 中每个 block 只需初始化和合并一次私有直方图。在 Hopper 的 GEMM 中，persistent kernel 还能让上一个 tile 的 epilogue 与下一个 tile 的主循环重叠。
- **Trade-offs**：负载均衡要自己负责。如果 block 之间需要相互等待，必须保证它们同时驻留（cooperative launch），否则可能死锁。
- **Evaluation**：时间线上各 SM 的空闲情况。

### Resource Utilization

这一类调整每个 block 占用的资源，在“每个线程能做多少事”和“同时有多少线程在做事”之间取得平衡。

#### Occupancy Tuning

- **Problem**：SM 上驻留的 warp 太少，延迟无法隐藏；或者为了提高 occupancy 牺牲了每个线程的效率。
- **Bottleneck**：$\eta_c$、$\eta_m$。
- **Mechanism**：每个 SM 能驻留的 block 数，取决于寄存器、shared memory、线程数和 block 数四项限制中最紧的那一项（公式见 [GPU Profiles](/explorations/gpu-profiles#occupancy)）。
- **Implementation**：用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor`（Driver API 中为 `cuOccupancyMaxActiveBlocksPerMultiprocessor`）计算驻留数；用 `__launch_bounds__` 约束寄存器；动态 shared memory 超过 48 KB 时需要 `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`。
- **Benefits**：WMMA GEMM 的单级（同步加载）版本，每 SM 驻留 2 个 block 时为 25.9 TFLOPS；用多余的 shared memory 强制为 1 个 block 时，降到 18.9 TFLOPS [M]。第二个 block 的计算掩盖了第一个 block 的加载。
- **Trade-offs**：Occupancy 不是越高越好。FlashAttention kernel 每线程 250 个寄存器，每 SM 只有 8 个 warp（占上限的 17%），仍然达到 5.8 TFLOPS [M]。
- **Evaluation**：Achieved occupancy（`sm__warps_active.avg.pct_of_peak_sustained_active`），以及 “No Eligible” 周期的比例。

#### Tile Size Tuning

- **Problem**：tile 太小，复用不足；tile 太大，并行度和 occupancy 不足，最后一个 wave 很空。
- **Bottleneck**：$\alpha$ 与 $\eta$、$T_{\text{sync}}$（wave quantization）之间的取舍。
- **Mechanism**：tile 层级的算术强度为 $I_{\text{tile}} = \frac{2 B_M B_N}{b (B_M + B_N)}$，随 tile 增大而增大；同时 block 数减少，每个 block 占用的资源增加。$n$ 个 block 在每 wave 容纳 $w$ 个 block 时，wave 效率为 $\frac{n}{w \lceil n/w \rceil}$。
- **Implementation**：模板参数化 tile 尺寸，按问题形状选择（cuBLAS 和 CUTLASS 都有启发式选择或 autotuning）。
- **Benefits**：本文 GEMM 的 4096³ 问题有 1024 个 tile，每 wave 容纳 48 个，wave 效率为 $1024 / (48 \times 22) = 97\%$ [D]，所以没有调整的必要。
- **Trade-offs**：最优点随问题形状和 GPU 而变。
- **Evaluation**：Launch Statistics 中的 waves per SM 和 tail effect。

#### Register Pressure Control

- **Problem**：寄存器不够用，编译器把变量溢出到 local memory；或者寄存器用量导致 occupancy 太低。
- **Bottleneck**：溢出会使 $\alpha$ 增大（local memory 实际位于显存）；寄存器过多会使 $\eta$ 下降。
- **Mechanism**：限制或减少每个线程的活跃变量。
- **Implementation**：`__launch_bounds__(maxThreads, minBlocks)`、`-maxrregcount`；避免用运行期变量索引寄存器数组；缩短变量的活跃区间。
- **Benefits**：本文所有 kernel 的 local memory 都是 0 [M]。Quantized GEMM 的 `q4perm` 在 B = 16 时每线程用了 114 个寄存器，再增大 batch 就需要考虑溢出。
- **Trade-offs**：强行压缩寄存器会引入溢出，常常比低 occupancy 更慢。
- **Evaluation**：`-Xptxas -v` 输出的 spill stores / loads，或者 `cuFuncGetAttribute` 的 `LOCAL_SIZE_BYTES`。

### Latency Hiding

这一类让数据在被使用之前就已经到达，使访存与计算重叠。

#### Prefetching

- **Problem**：每次迭代都是“加载 → 等待 → 计算”，加载期间计算单元空闲。
- **Bottleneck**：$\eta_c$ 与 $\eta_m$ 不能同时接近 1。
- **Mechanism**：在计算第 $k$ 块时，提前发出第 $k+1$ 块的加载（软件流水）。
- **Implementation**：把下一块数据先读到寄存器，计算完当前块后再写入 shared memory（Ampere 之前的标准做法）；也可以用 PTX `prefetch.global.L2` 把数据预取到 L2。
- **Benefits**：与下面的 async copy 相同，只是用寄存器作为中转。
- **Trade-offs**：预取的数据要占寄存器。
- **Evaluation**：Stall Long Scoreboard 的占比。

#### Async Copy

- **Problem**：从全局内存加载到 shared memory 时，数据要先经过寄存器，占用寄存器和指令。
- **Bottleneck**：寄存器压力与发射槽，即 $\eta_c$。
- **Mechanism**：CC 8.0 起的 `cp.async` 直接把数据从全局内存复制到 shared memory，不经过寄存器，并且是异步的：发出后线程可以继续执行，之后再用 `cp.async.wait_group` 等待。Hopper 的 TMA 更进一步，一个线程就能发起整块 tile 的复制，地址计算也由硬件完成。
- **Implementation**：本文 WMMA GEMM 中的 `cp16`、`cp_commit`、`cp_wait`，即 `cp.async.cg.shared.global`、`cp.async.commit_group`、`cp.async.wait_group`。
- **Benefits**：是 Double Buffering 和 Multi-stage Pipeline 的基础，见下两项。
- **Trade-offs**：需要显式管理 commit group 和等待；每次复制的大小只能是 4、8 或 16 B。
- **Evaluation**：SASS 中出现 `LDGSTS`。

#### Double Buffering

- **Problem**：只有一份 shared memory 缓冲区，必须等计算完成才能开始下一次加载。
- **Bottleneck**：$\eta_c$、$\eta_m$。
- **Mechanism**：两份缓冲区交替使用，一份在加载，另一份在计算。
- **Implementation**：`STAGES = 2` 的 `wmma_tiled<2, true>`。
- **Benefits**：**只有在没有其他 block 可以掩盖延迟时，才能看到收益。** 每 SM 驻留 2 个 block 时，双缓冲（25.0 TFLOPS）与同步加载（25.9 TFLOPS）差异在噪声内；强制每 SM 只驻留 1 个 block 时，双缓冲从 18.9 提高到 22.5 TFLOPS，加速 1.19 倍 [M]。这说明 block 之间的并行（TLP）和 block 内的流水（ILP）是隐藏延迟的两条可以互相替代的路线。
- **Trade-offs**：shared memory 翻倍。
- **Evaluation**：在固定 occupancy 下做对比。

#### Multi-stage Pipeline

- **Problem**：两级缓冲仍然不足以覆盖加载延迟。
- **Bottleneck**：$\eta$。
- **Mechanism**：$S$ 级环形缓冲区，提前 $S - 1$ 块发出加载。需要的级数为 $S \geq \lceil L_{\text{load}} / T_{\text{comp}} \rceil + 1$。
- **Implementation**：`wmma_tiled<3, true>`、`wmma_tiled<4, true>`；Hopper 上通常配合 TMA 和 mbarrier。
- **Benefits**：本机上没有额外收益。3 级、4 级流水需要 55.5 KB、74 KB 的 shared memory，使每 SM 只能驻留 1 个 block，性能为 22.4 和 23.0 TFLOPS，都低于 2 级流水、每 SM 驻留 2 个 block 的 25.0 TFLOPS [M]。在 Hopper 这类延迟更长、单 block 占满 SM 的设计中，多级流水是必需的。
- **Trade-offs**：每多一级就多一份 tile 的 shared memory，直接与 occupancy 和 tile 大小争夺预算。
- **Evaluation**：在 stage 数、tile 大小和 occupancy 三者的组合上扫描。

### Synchronization

这一类减少线程之间相互等待的时间。

#### Warp Shuffle

- **Problem**：warp 内交换数据要经过 shared memory，还需要 barrier。
- **Bottleneck**：$T_{\text{sync}}$ 与 shared memory 指令数。
- **Mechanism**：`__shfl_*_sync` 在同一个 warp 的寄存器之间直接交换数据，一条指令完成。
- **Implementation**：butterfly 规约：

  ```cuda
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  ```

- **Benefits**：Reduction 中 `r5` 与 `r4` 一样快（241.6 对 241.1 GB/s）[M]，因为 `r4` 已经达到带宽上限。Shuffle 的价值体现在把规约作为一个子步骤的 kernel 中，如 softmax、layernorm、GEMV：这些 kernel 只需要一个 shuffle 序列，不需要 shared memory 和多次 barrier。
- **Trade-offs**：只能在 warp 内使用；mask 写错会导致未定义行为。
- **Evaluation**：barrier 数与 shared memory 指令数。

#### Hierarchical Reduction

- **Problem**：大量线程对同一地址做 atomic，或者对同一份数据做规约。
- **Bottleneck**：$T_{\text{sync}}$。对同一地址的 atomic 会被串行化。
- **Mechanism**：线程内 → warp 内（shuffle）→ block 内（shared memory）→ 全局（每个 block 一次 atomic），每一级都把参与者减少一个数量级。直方图的 privatization 是同一思想：每个 block（或 warp）在 shared memory 中维护私有副本，最后合并一次。
- **Implementation**：见 [Reduction](#reduction) 的 `r6` 和 [Histogram](#histogram) 的 `h_smem`。
- **Benefits**：Reduction 中每个线程直接 `atomicAdd` 到一个地址只有 3.0 GB/s，分层规约后为 241 GB/s，加速 80 倍 [M]。Histogram 直接对全局内存做 atomic 时为 4.5 GB/s，使用 shared memory 私有副本后为 112 GB/s [M]。
- **Trade-offs**：私有副本占 shared memory，最后的合并也有开销。
- **Evaluation**：atomic 吞吐，以及 Stall 中与 atomic 相关的部分。

#### Warp Specialization

- **Problem**：同一个 warp 既要搬运又要计算，两类工作的资源需求不同，也难以重叠。
- **Bottleneck**：$\eta_c$ 与寄存器分配。
- **Mechanism**：一部分 warp 只负责搬运（producer），其余 warp 只负责计算（consumer），两者通过 mbarrier 同步。Hopper 上 producer 可以用 `setmaxnreg` 让出寄存器给 consumer。FlashAttention-3 还让两个 consumer warpgroup 交替执行 softmax 和 GEMM（ping-pong）。
- **Implementation**：按 `warp_id` 分支；Hopper 上配合 TMA 和 `wgmma`。CUTLASS 3.x 的 warp-specialized kernel 是常用的参考实现。
- **Benefits**：本文没有在 Ada 上实测。它的主要收益出现在 Hopper 这类 TMA 加异步 MMA 的架构上（参见 [GPU Profiles](/explorations/gpu-profiles#pipeline)）。
- **Trade-offs**：同步逻辑复杂，调试困难。
- **Evaluation**：producer / consumer 的空闲比例。

#### Barrier Reduction

- **Problem**：kernel 中 `__syncthreads()` 很多，warp 大量时间在等待。
- **Bottleneck**：$T_{\text{sync}}$，表现为 Stall Barrier。
- **Mechanism**：减少 barrier 的数量或范围。树形规约的最后 5 层只涉及一个 warp，可以完全去掉 barrier；流水线中每个 k 块只需要一次 barrier；`cuda::barrier` 或 mbarrier 把 arrive 和 wait 拆开，线程到达之后可以先做其他工作。
- **Implementation**：本文 `wmma_tiled` 的异步版本在每次迭代中只有一个 `__syncthreads()`。
- **Benefits**：减少 Stall Barrier。
- **Trade-offs**：去掉 barrier 之后，正确性完全依赖对执行模型的理解。Volta 之后 warp 内的线程不再保证同步执行，旧代码中的 “warp-synchronous” 写法必须改用 `__syncwarp()` 或 `*_sync` 原语。
- **Evaluation**：Stall Barrier 占比；用 `compute-sanitizer --tool racecheck` 检查竞争。

### Runtime

这一类处理 kernel 之外的开销：启动、调度和显存管理。

#### CUDA Graph

- **Problem**：一系列很短的 kernel，GPU 时间线上 kernel 之间有空隙。
- **Bottleneck**：$T_{\text{launch}}$。每次启动都有数微秒的 CPU 开销；在 Windows 的 WDDM 驱动模型下，提交开销更大。
- **Mechanism**：先捕获（capture）一次 kernel 序列，之后整体提交，省去逐个启动的 CPU 开销。
- **Implementation**：`cudaStreamBeginCapture` / `cudaStreamEndCapture` / `cudaGraphInstantiate` / `cudaGraphLaunch`。
- **Benefits**：本文没有实测。它适用于形状固定、重复执行的序列，例如 LLM decode 的每一步。
- **Trade-offs**：形状变化后需要重新捕获，或者为不同形状准备多张图。
- **Evaluation**：Nsight Systems 中 kernel 之间的空隙。

#### Concurrent Kernels

- **Problem**：单个 kernel 填不满 GPU，或者拷贝与计算串行执行。
- **Bottleneck**：并行度不足，GPU 部分空闲。
- **Mechanism**：多个 stream 上的 kernel 和拷贝可以并发执行，前提是 SM 资源有空余。
- **Implementation**：多个 `cudaStream_t`，配合 `cudaEvent` 表达依赖。
- **Benefits**：小 kernel 之间、拷贝与计算之间的重叠。
- **Trade-offs**：只有资源有空余时才会真正并发，否则仍然排队；调试和复现更难。
- **Evaluation**：Nsight Systems 时间线。

#### Memory Pool

- **Problem**：每次迭代都分配和释放显存。
- **Bottleneck**：$T_{\text{launch}}$（分配开销）。`cudaFree` 通常还会隐式同步设备。
- **Mechanism**：从预先分配的池中切分显存，释放时归还给池而不是驱动。
- **Implementation**：stream-ordered allocator（`cudaMallocAsync` / `cudaFreeAsync`），或者框架的 caching allocator（如 PyTorch）。
- **Benefits**：[Matrix Exponentiation](#matrix-exponentiation) 中每步重新分配输出缓冲区时为 18.9 ms，复用两块缓冲区时为 14.1 ms，开销为 34% [M]。
- **Trade-offs**：池会长期占用显存，并产生碎片。
- **Evaluation**：Nsight Systems 中的分配调用及其同步。

#### Buffer Reuse

- **Problem**：每个中间结果都单独分配一块显存，显存占用和分配次数都很高。
- **Bottleneck**：显存容量和 $T_{\text{launch}}$。
- **Mechanism**：分析缓冲区的生命周期，让生命周期不重叠的张量共用同一块显存；迭代算法中使用 ping-pong 缓冲区。
- **Implementation**：Matrix Exponentiation 中的两块缓冲区交替作为输入和输出。
- **Benefits**：显存占用从 $O(\text{步数})$ 降为 $O(1)$，同时消除分配开销。
- **Trade-offs**：缓冲区共用会引入额外的依赖，限制并发。
- **Evaluation**：峰值显存与分配次数。

### Numerical

这一类不直接提高速度，而是让低精度、改写后的算法仍然得到可接受的结果。它们决定了 Computation 一类的优化能走多远。

#### Scaling

- **Problem**：低精度格式的动态范围不够，出现溢出或下溢。
- **Bottleneck**：精度约束。
- **Mechanism**：在转换为低精度之前乘一个缩放因子，计算后再除回去。常见的形式有：softmax 减去最大值（FP32 的 `exp(x)` 在 $x > 88.7$ 时溢出）、混合精度训练的 loss scaling、FP8 的 per-tensor 或 per-block scale、INT4 量化的 group scale。
- **Implementation**：Quantized GEMM 中每 128 个权重共享一个 FP16 scale；Matrix Exponentiation 中残差乘以 $2^{11}$ 后再存为 FP16，避免落入 FP16 的 subnormal 区间。
- **Benefits**：使低精度格式可用。
- **Trade-offs**：scale 本身要存储和读取（INT4 权重每 128 个增加 2 B）；粒度越细精度越好，开销也越大。
- **Evaluation**：与高精度参考比较误差。

#### Residual Compensation

- **Problem**：低精度运算的舍入误差在多次累加后变得不可接受。
- **Bottleneck**：精度约束。
- **Mechanism**：把舍入误差显式算出来，再补偿回去。Kahan 求和用一个补偿变量记录每次加法丢失的低位。拆分精度 GEMM 把 FP32 矩阵拆成 $x = x_{\text{hi}} + x_{\text{lo}}$ 两个 FP16 矩阵，再用三次 Tensor Core GEMM 近似 $AB \approx A_{\text{hi}}B_{\text{hi}} + A_{\text{hi}}B_{\text{lo}} + A_{\text{lo}}B_{\text{hi}}$ [Markidis et al., 2018; Ootomo & Yokota, 2022]。
- **Implementation**：见 Reduction 的 `r7` 和 Matrix Exponentiation 的 `fp16_tc_split3`。
- **Benefits**：Kahan 求和把相对误差从 $1.05 \times 10^{-7}$ 降到 $1.46 \times 10^{-8}$，速度不变，因为 kernel 是 memory-bound 的 [M]。拆分精度 GEMM 把 $A^{64}$ 的误差从 $8.6 \times 10^{-3}$ 降到 $1.06 \times 10^{-3}$ [M]。
- **Trade-offs**：拆分精度 GEMM 的计算量是 3 倍，在本机上耗时 11.7 ms，几乎与 FP32 SGEMM（14.0 ms）相当，精度却比 SGEMM 差 6 倍 [M]。原因是 Tensor Core 内部的 FP32 累加不是完整的 IEEE FP32：对完全相同的 FP16 输入，单次 Tensor Core GEMM 的误差（$1.5 \times 10^{-5}$）是 SGEMM（$4.2 \times 10^{-6}$）的 3.6 倍 [M]，与 Fasi et al. (2021) 报告的截断行为一致。Ootomo & Yokota 的方案正是为了绕开这一点，把部分累加移到 Tensor Core 之外进行。
- **Evaluation**：误差对比；补偿是否在 compute-bound 场景中抵消了低精度带来的加速。

#### Stable Reduction

- **Problem**：长序列求和的误差很大；或者结果随 block 数量和执行顺序变化。
- **Bottleneck**：精度约束与可复现性。
- **Mechanism**：顺序求和的误差界是 $O(n \varepsilon)$，树形（pairwise）求和是 $O(\varepsilon \log n)$。GPU 上的分层规约天然接近树形。Softmax 减最大值、方差用 Welford 算法也属于这一类。
- **Implementation**：见 [Reduction](#reduction)。
- **Benefits**：对 $2^{26}$ 个均值为 1 的 FP32 数，顺序求和的相对误差高达 50%：累加到 $2^{25}$ 附近时，相邻 FP32 数之间的间隔已经是 4，加上一个约为 1 的数会被舍入掉。GPU 分层规约的误差为 $10^{-7}$ 量级 [M]。
- **Trade-offs**：用 atomic 合并 block 结果时，加法顺序不确定，结果不可逐位复现：`r6` 的 grid 大小不同时，绝对误差在 $3 \times 10^{-4}$ 到 $3 \times 10^{-3}$ 之间变化 [M]。需要可复现时，应当先把 block 的结果写入数组，再按固定顺序规约。
- **Evaluation**：与 FP64 参考比较；多次运行检查结果是否逐位一致。

#### Mixed Precision Accumulation

- **Problem**：输入是低精度的，累加器用什么精度？
- **Bottleneck**：精度与吞吐之间的取舍。
- **Mechanism**：乘法用低精度，累加用 FP32。长度为 $K$ 的点积，累加误差随 $K$ 增长，所以累加器精度比输入精度更重要。
- **Implementation**：本文所有 GEMV 和 GEMM 都用 FP32 累加；`q4_fast` 是一个反例，它用 `half2` 累加 32 个乘积之后才转换为 FP32。
- **Benefits / Trade-offs**：`q4_fast` 的最大相对误差（$5.3 \times 10^{-4}$）是 FP32 累加版本（$2.7 \times 10^{-4}$）的 2 倍 [M]。GeForce 卡上 FP16 累加的 Tensor Core 吞吐是 FP32 累加的 2 倍（Ada 白皮书中 RTX 4090 为 330.4 对 165.2 TFLOPS [S]），所以会有使用 FP16 累加的动机，但这只适合 K 较小、数值范围可控的场景。
- **Evaluation**：随 K 增大观察误差增长。

## Problem-driven Case Studies

在介绍完 Optimization Design Space 后，再选取经典 Kernel 进行完整分析。

| Kernel                | 重点涉及的优化技术                                            |
| --------------------- | ------------------------------------------------------------- |
| Vector Addition       | Coalescing、Vectorized Access                                 |
| Reduction             | Warp Shuffle、Hierarchical Reduction                          |
| Transpose             | Shared Memory、Padding、Swizzling                             |
| Histogram             | Atomic、Privatization                                         |
| Softmax               | Online Algorithm、Fusion、Reduction                           |
| GEMV                  | Memory Bandwidth、Warp Mapping                                |
| GEMM                  | Tiling、Register Blocking、Tensor Core、Pipeline              |
| FlashAttention        | IO-aware Algorithm、Online Softmax、Fusion                    |
| Quantized GEMM        | Mixed Precision、Layout、Dequantization Fusion                |
| Matrix Exponentiation | Algorithmic Optimization、Residual Compensation、Buffer Reuse |

每一步都提供源码、性能数据、Roofline 分析，以及为什么下一步优化是必要的。

几点说明：

- 源码只列出 kernel 本身，按版本递进；已经出现过的辅助函数不再重复。所有 kernel 都以 `extern "C" __global__` 声明（便于 NVRTC 按名字查找），下文为了简洁省略了 `extern "C"`。
- 每个版本都与 FP64 参考结果对照过正确性。
- 表中的“% of roof”以理论 DRAM 带宽 256 GB/s，或者对应单元的推算峰值为分母。

### Vector Addition

**问题。** $C = A + B$，$N = 2^{26}$ 个 FP32，每个数组 256 MB。每个元素 1 次 FLOP、12 B 访存，$I = 1/12$ FLOP/B，深处 memory-bound 区域。**唯一的目标就是让有效带宽接近 256 GB/s。**

**v1：一个线程处理一个元素。**

```cuda
__global__ void add_naive(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
```

一个 warp 访问连续的 128 B，是完全合并的访问。它的有效带宽已经达到 224 GB/s，为理论值的 88%。

**对照实验：破坏合并访问。** 让线程 $i$ 访问元素 $i \cdot s \bmod n$（加上一个偏移，使每个元素恰好被访问一次）：

| 版本                       | 时间 (ms) | 有效带宽 (GB/s) | 说明                                            |
| -------------------------- | --------- | --------------- | ----------------------------------------------- |
| naive                      | 3.589     | 224             | 合并访问                                        |
| 步长 $s = 2$               | 8.779     | 91.7            | sector 利用率 50%，上限 128 GB/s                |
| 步长 $s = 8$               | 34.98     | 23.0            | 每个 4 B 元素独占一个 32 B sector，上限 32 GB/s |
| 步长 $s = 32$              | 35.55     | 22.7            | 同上，步长再大也不会更差                        |
| 基址偏移 4 B（不对齐）     | 3.352     | 240             | 与对齐版本无法区分                              |
| `memcpy`（`cuMemcpyDtoD`） | 2.382     | 225             | 参考：2 B/元素，按读写字节计                    |

步长实验与 sector 模型吻合：有效带宽约等于 sector 利用率乘以峰值。实测值比上限还低一些，可能是因为事务数增多以后，在途请求数也成了约束。

**v2 / v3：向量化与 grid-stride。**

```cuda
__global__ void add_vec4(const float4* a, const float4* b, float4* c, int n4) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) {
    float4 x = a[i], y = b[i];
    c[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
  }
}

// launched with SMs x (resident blocks per SM) blocks
__global__ void add_vec4_gs(const float4* __restrict__ a, const float4* __restrict__ b,
                            float4* __restrict__ c, int n4) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
    float4 x = a[i], y = b[i];
    c[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
  }
}
```

| 版本                   | $N = 2^{26}$（768 MB 流量） | $N = 2^{20}$（12 MB，L2 内） |
| ---------------------- | --------------------------- | ---------------------------- |
| naive                  | 224 GB/s                    | 351 GB/s                     |
| `float4`               | 228 GB/s                    | 384 GB/s                     |
| `float4` + grid-stride | 235 GB/s                    | 372 GB/s                     |

（$N = 2^{20}$ 的数值是交错重复 3 次的中位数。）

**分析。** 数据量大时，三个版本都在 224 到 235 GB/s 之间，**差异在噪声范围内**：DRAM 已经饱和，减少指令数没有意义。block 大小从 32 到 1024 的扫描结果也都在 212 到 242 GB/s 之间。数据放进 L2 之后，带宽上限变高，这时 `float4` 减少指令数和请求数的效果才显现出来，提高约 9%。

**为什么停在这里。** 点已经贴近 DRAM  roof （图 1 中的 VecAdd），算法上也没有可以减少的字节。VecAdd 唯一剩下的优化空间在 kernel 之外：与前后的算子融合（见 [Softmax](#softmax)），根本不单独读写这三个数组。

> [!note] 小 kernel 的测量
> $N = 2^{18}$（3 MB）时三个版本都只有约 100 GB/s。这时 kernel 只运行约 30 µs，测量中包含了启动和 WDDM 提交开销。所以本文的案例都选择了足够大的问题规模。

### Reduction

**问题。** 对 $N = 2^{26}$ 个 FP32 求和。读 256 MB，$I = 1/4$ FLOP/B，仍然是 memory-bound。这个经典序列来自 Mark Harris 的 *Optimizing Parallel Reduction in CUDA*。原文在 G80 上每一步都有明显提升；在现代 GPU 上，结果不太一样。

**v0：所有线程对同一个地址做 atomic。**

```cuda
__global__ void r0(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(out, in[i]);
}
```

**v1 到 v3：block 内树形规约，多次启动直到只剩一个值。**

```cuda
#define BS 256
// v1: interleaved addressing, divergent branch
__global__ void r1(const float* in, float* out, int n) {
  __shared__ float s[BS];
  int t = threadIdx.x, i = blockIdx.x * BS + t;
  s[t] = i < n ? in[i] : 0.f;
  __syncthreads();
  for (int st = 1; st < BS; st *= 2) {
    if (t % (2 * st) == 0) s[t] += s[t + st];
    __syncthreads();
  }
  if (t == 0) out[blockIdx.x] = s[0];
}
// v2: same, but index = 2 * st * t  -> no divergence, shared-memory bank conflicts
// v3: sequential addressing          -> no divergence, no bank conflicts
//   for (int st = BS / 2; st > 0; st >>= 1) { if (t < st) s[t] += s[t + st]; __syncthreads(); }
```

**v4：加载时先做一次加法。** 每个 block 处理 $2 \times$ BS 个元素，每个线程有两个独立的 load 在途：

```cuda
__global__ void r4(const float* in, float* out, int n) {
  __shared__ float s[BS];
  int t = threadIdx.x, i = blockIdx.x * BS * 2 + t;
  float v = 0.f;
  if (i < n) v = in[i];
  if (i + BS < n) v += in[i + BS];
  s[t] = v;
  __syncthreads();
  for (int st = BS / 2; st > 0; st >>= 1) {
    if (t < st) s[t] += s[t + st];
    __syncthreads();
  }
  if (t == 0) out[blockIdx.x] = s[0];
}
```

**v5：warp shuffle + 分层规约。**

```cuda
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
__global__ void r5(const float* in, float* out, int n) {
  __shared__ float s[BS / 32];
  int t = threadIdx.x, i = blockIdx.x * BS * 2 + t;
  float v = 0.f;
  if (i < n) v = in[i];
  if (i + BS < n) v += in[i + BS];
  v = warp_sum(v);                              // 32 -> 1 inside each warp
  if ((t & 31) == 0) s[t >> 5] = v;
  __syncthreads();
  if (t < 32) {                                 // 8 warp sums -> 1
    v = t < BS / 32 ? s[t] : 0.f;
    v = warp_sum(v);
    if (t == 0) out[blockIdx.x] = v;
  }
}
```

**v6：persistent + `float4` + 每个 block 一次 atomic，一遍完成。**

```cuda
__global__ void r6(const float4* in, float* out, int n4) {
  __shared__ float s[BS / 32];
  int t = threadIdx.x;
  float v = 0.f;
  for (int i = blockIdx.x * BS + t; i < n4; i += gridDim.x * BS) {
    float4 x = in[i];
    v += (x.x + x.y) + (x.z + x.w);
  }
  v = warp_sum(v);
  if ((t & 31) == 0) s[t >> 5] = v;
  __syncthreads();
  if (t < 32) {
    v = t < BS / 32 ? s[t] : 0.f;
    v = warp_sum(v);
    if (t == 0) atomicAdd(out, v);
  }
}
```

| 版本                                    | 时间 (ms) | 有效带宽 (GB/s) | % of roof |
| --------------------------------------- | --------- | --------------- | --------- |
| v0 全局 atomic                          | 90.18     | 3.0             | 1%        |
| v1 interleaved，divergent               | 2.103     | 128             | 50%       |
| v2 interleaved，无 divergence           | 2.115     | 127             | 50%       |
| v3 sequential addressing                | 2.041     | 132             | 51%       |
| v4 加载时先加一次                       | 1.113     | 241             | 94%       |
| v5 warp shuffle                         | 1.111     | 242             | 94%       |
| v6 persistent，grid = 24 × {1, 2, 4, 8} | 1.11–1.14 | 235–241         | 92–94%    |

**分析。**

1. **v0 比最好的版本慢 80 倍，原因是 atomic 串行化。** 对同一个地址的 atomic 只能一个一个执行，与带宽无关。
2. **v1 → v3：几乎没有变化。** Harris 原文中，消除 divergence 和 bank conflict 各带来约 2 倍的提升；在这里，三个版本都停在 130 GB/s 左右。这说明它们被同一个因素限制，而 divergence 和 bank conflict 都不是这个因素。
3. **v3 → v4：翻倍。** v4 与 v3 的唯一区别是每个线程从 1 个 load 变为 2 个独立的 load，block 数减半。按 Little's Law：每个 SM 最多驻留 1536 个线程，v3 中每个线程只有 4 B 在途，每 SM 最多约 6 KB；而且 block 进入 8 层树形规约之后，就不再有 load 在途。v4 使在途字节数翻倍，带宽随之翻倍并达到上限。我在这里只能通过对照实验做推断；在 Nsight Compute 中应当能看到 v3 的 Stall Long Scoreboard 和 Barrier 都很高。
4. **v4 之后：已经在 roof 上。** v5、v6 的改进（shuffle、一遍完成）没有反映在带宽上，但它们减少了 kernel 启动次数和 shared memory 用量，在 reduction 作为大 kernel 一部分时更有价值。

**数值精度。** 用均值为 1 的数据（$1 + U(-0.5, 0.5)$）测试：

| 方法                            | 相对误差              |
| ------------------------------- | --------------------- |
| CPU 顺序累加（FP32）            | 0.50                  |
| GPU v6（分层规约）              | $1.05 \times 10^{-7}$ |
| GPU v7 = v6 + 线程内 Kahan 补偿 | $1.46 \times 10^{-8}$ |
| NumPy 的 FP32 pairwise sum      | $1.46 \times 10^{-8}$ |

v7 只是把线程内的累加改为 Kahan 求和：

```cuda
float v = 0.f, comp = 0.f;
for (int i = blockIdx.x * BS + t; i < n4; i += gridDim.x * BS) {
  float4 x = in[i];
  float y = ((x.x + x.y) + (x.z + x.w)) - comp;
  float tt = v + y;
  comp = (tt - v) - y;   // the low-order bits that were lost in v + y
  v = tt;
}
```

它的速度与 v6 相同（memory-bound 的 kernel 中多几条 FADD 不影响时间）。`--use_fast_math` 不会破坏这段代码，因为它不开启浮点重结合；但如果把同样的代码交给开启了 `-ffast-math` 的主机编译器，`(tt - v) - y` 可能被化简为 0。

### Transpose

**问题。** $B = A^\top$，FP32 方阵。读写各一次，没有 FLOPs，只看有效带宽。难点在于：按行读入，就必然按列写出，二者不可能同时合并。参考 Mark Harris 的 *An Efficient Matrix Transpose in CUDA C/C++*。所有版本都使用 32 x 8 的 block，每个线程搬运 4 个元素。

```cuda
#define T 32
#define R 8
// naive: coalesced reads, writes with stride n
__global__ void tr_naive(const float* in, float* out, int n) {
  int x = blockIdx.x * T + threadIdx.x, y = blockIdx.y * T + threadIdx.y;
  for (int j = 0; j < T; j += R) out[x * n + (y + j)] = in[(y + j) * n + x];
}

// stage a 32x32 tile in shared memory: both global reads and writes are coalesced
__global__ void tr_smem(const float* in, float* out, int n) {
  __shared__ float t[T][T];           // tr_pad: float t[T][T + 1];
  int x = blockIdx.x * T + threadIdx.x, y = blockIdx.y * T + threadIdx.y;
  for (int j = 0; j < T; j += R) t[threadIdx.y + j][threadIdx.x] = in[(y + j) * n + x];
  __syncthreads();
  x = blockIdx.y * T + threadIdx.x;
  y = blockIdx.x * T + threadIdx.y;
  for (int j = 0; j < T; j += R) out[(y + j) * n + x] = t[threadIdx.x][threadIdx.y + j];  // column read
}

// XOR swizzle: element (r, c) lives at t[r][c ^ r]
__global__ void tr_swz(const float* in, float* out, int n) {
  __shared__ float t[T][T];
  int x = blockIdx.x * T + threadIdx.x, y = blockIdx.y * T + threadIdx.y;
  for (int j = 0; j < T; j += R) { int r = threadIdx.y + j; t[r][threadIdx.x ^ r] = in[(y + j) * n + x]; }
  __syncthreads();
  x = blockIdx.y * T + threadIdx.x;
  y = blockIdx.x * T + threadIdx.y;
  for (int j = 0; j < T; j += R) { int c = threadIdx.y + j; out[(y + j) * n + x] = t[threadIdx.x][c ^ threadIdx.x]; }
}
```

在 `tr_smem` 的列读取中，warp 的 32 个线程访问 `t[0..31][c]`。行宽为 32 个 float，这 32 个地址落在同一个 bank 上，形成 32 路冲突。`tr_pad` 把行宽改为 33，`tr_swz` 改变列的映射，两种方法都把这 32 个地址分散到不同的 bank。

| 版本           | $n = 8192$（512 MB 流量） | $n = 2048$（32 MB，约等于 L2） | $n = 1024$（8 MB） |
| -------------- | ------------------------- | ------------------------------ | ------------------ |
| copy（参考）   | 224                       | 482                            | 294                |
| naive          | 121                       | 111                            | 90                 |
| smem           | 223                       | 321                            | 191                |
| smem + pad     | 227                       | **621**                        | 295                |
| smem + swizzle | 227                       | **630**                        | 293                |

单位 GB/s，每格是交错重复 5 次的中位数。

**分析。**

1. **naive 的列写达到 121 GB/s，好于 sector 模型预测的 12.5%。** 我推测原因是写操作经过 L2：相邻 block 写入同一个 sector 时，L2 可以在写回 DRAM 之前把它们合并。
2. **bank conflict 只有在 DRAM 不是瓶颈时才会显现。** $n = 8192$ 时，smem 版本已经达到 copy 的速度，padding 没有带来可测量的收益；$n = 2048$ 时，数据大部分在 L2 中，带宽上限提高，32 路 bank conflict 成为新的瓶颈，padding 和 swizzle 把带宽从 321 提高到 621 和 630 GB/s，接近翻倍。**这提醒我们：一项优化有没有收益，取决于它针对的是不是当前的瓶颈。**
3. copy 在 $n = 2048$ 时反而比 pad 版本慢（482 对 621 GB/s）。我没有进一步分析这个现象。它不影响上面的结论，但说明“copy 等于上限”这个假设在 L2 内并不总是成立。

**为什么 padding 与 swizzle 都需要。** 这里两者效果相同。到了 GEMM 中，Tensor Core 的 `ldmatrix` 要求每行起始地址按 16 B 对齐，TMA 也只支持固定的 swizzle 模式，这时 padding 往往不能用，必须使用 swizzle。

### Histogram

**问题。** 对 $2^{28}$ 个字节（256 MB）统计 256 个 bin 的直方图。每个输入只读一次，输出只有 1 KB。难点在于写冲突：多个线程会同时更新同一个 bin。测试两种分布：均匀分布，以及 90% 落在同一个 bin 的偏斜分布。

```cuda
// v1: global atomics
__global__ void h_global(const unsigned char* in, unsigned* h, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    atomicAdd(&h[in[i]], 1u);
}

// v2: privatization -- one private histogram per block in shared memory
__global__ void h_smem(const unsigned char* in, unsigned* h, int n) {
  __shared__ unsigned s[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) s[i] = 0;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    atomicAdd(&s[in[i]], 1u);
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += blockDim.x)
    if (s[i]) atomicAdd(&h[i], s[i]);           // merge once per block
}

// v3 (h_smem4): same as v2, but each thread reads a uchar4 and issues 4 shared atomics

// v4: one private histogram per warp, uchar4 loads
__global__ void h_warp(const uchar4* in, unsigned* h, int n4) {
  extern __shared__ unsigned s[];               // (blockDim.x / 32) * 256 counters
  int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  for (int i = threadIdx.x; i < 256 * nw; i += blockDim.x) s[i] = 0;
  __syncthreads();
  unsigned* my = s + w * 256;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
    uchar4 v = in[i];
    atomicAdd(&my[v.x], 1u); atomicAdd(&my[v.y], 1u);
    atomicAdd(&my[v.z], 1u); atomicAdd(&my[v.w], 1u);
  }
  __syncthreads();
  for (int b = threadIdx.x; b < 256; b += blockDim.x) {
    unsigned acc = 0;
    for (int k = 0; k < nw; ++k) acc += s[k * 256 + b];
    if (acc) atomicAdd(&h[b], acc);
  }
}
```

| 版本                         | 均匀分布          | 偏斜分布（90% 同一 bin） |
| ---------------------------- | ----------------- | ------------------------ |
| v1 全局 atomic               | 59.1 ms，4.5 GB/s | 117.0 ms，2.3 GB/s       |
| v2 block 私有副本            | 2.41 ms，112 GB/s | 2.19 ms，122 GB/s        |
| v3 block 私有副本 + `uchar4` | 1.12 ms，239 GB/s | 1.20 ms，224 GB/s        |
| v4 warp 私有副本 + `uchar4`  | 1.14 ms，237 GB/s | 1.12 ms，240 GB/s        |

**分析。**

1. **v1 → v2：瓶颈是全局 atomic 的竞争。** 偏斜分布让 v1 再慢一倍，因为更多的 atomic 落在同一地址上。私有化之后，全局 atomic 的次数从 $2^{28}$ 次降为“block 数 × 256”次。
2. **v2 → v3：瓶颈变成了在途字节数。** v2 中每个线程每次迭代只读 1 B。把它改为 `uchar4` 后吞吐翻倍，达到带宽上限。这不是 atomic 的问题，而是 Little's Law 的问题。
3. **v3 → v4：在本机上看不到差别。** Warp 私有副本的设计初衷是减少 shared memory atomic 在偏斜分布下的竞争。在本机上，即使 90% 的输入落在同一个 bin，v3 也只慢了不到 7%，处在噪声的边缘。私有副本越多，占用的 shared memory 越多、合并的开销越大，所以 v3 是更合适的选择。NVIDIA 在 Maxwell 引入原生 shared memory atomic 之后，也报告了类似的结论（见 *GPU Pro Tip: Fast Histograms Using Shared Atomics on Maxwell*）。

### Softmax

**问题。** 对 $M \times N$ 的 FP32 矩阵逐行做 softmax：$y_i = e^{x_i - m} / \sum_j e^{x_j - m}$，其中 $m = \max_j x_j$。最少需要读一次、写一次，每个元素 8 B。测试两种形状：$8192 \times 4096$（每行 16 KB，LLM 中的典型行长）和 $128 \times 262144$（每行 1 MB，超出缓存）。下面的辅助函数被后面几个版本共用：

```cuda
#define BS 256
__device__ float block_max(float v) {   // block_sum is identical with + instead of fmaxf
  __shared__ float s[32];
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
  if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
  __syncthreads();
  v = (threadIdx.x & 31) < (blockDim.x >> 5) ? s[threadIdx.x & 31] : -INFINITY;
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
  __syncthreads();
  return v;   // every warp reduced the same 8 partials, so every thread holds the result
}
```

我在写这个函数时犯过一个错误：最初的写法是 `threadIdx.x < (blockDim.x >> 5) ? s[threadIdx.x] : -INFINITY`，即只有线程 0 到 7 读取部分结果。这样只有第 0 个 warp 得到正确的最大值，其他 warp 得到 $-\infty$，输出中出现 `inf`。改为按 lane 号索引之后，每个 warp 都能独立算出结果。这类错误不会报错，只会让结果出错，这也是每个版本都要与参考结果对照的原因。

**s0：3 个 kernel，不融合。** `k_max` 求每行最大值；`k_expsum` 计算 $e^{x - m}$，写入中间数组并求和；`k_div` 归一化。每个元素的流量为 4 + 8 + 8 = 20 B。

**s1：一个线程处理一行。** 三次遍历，相邻线程访问的地址相差一整行。

**s2：一个 block 处理一行，三遍扫描（max、sum、写回）。**

```cuda
__global__ void s2(const float* x, float* y, int N) {
  const float* p = x + (size_t)blockIdx.x * N;
  float* q = y + (size_t)blockIdx.x * N;
  float mx = -INFINITY;
  for (int i = threadIdx.x; i < N; i += BS) mx = fmaxf(mx, p[i]);
  mx = block_max(mx);
  float s = 0;
  for (int i = threadIdx.x; i < N; i += BS) s += __expf(p[i] - mx);
  float inv = 1.f / block_sum(s);
  for (int i = threadIdx.x; i < N; i += BS) q[i] = __expf(p[i] - mx) * inv;
}
```

**s3：online softmax，两遍扫描。** 第一遍同时维护最大值和归一化因子，block 内合并部分结果时用同样的规则：

```cuda
__global__ void s3(const float* x, float* y, int N) {
  const float* p = x + (size_t)blockIdx.x * N;
  float* q = y + (size_t)blockIdx.x * N;
  float m = -INFINITY, d = 0;
  for (int i = threadIdx.x; i < N; i += BS) {
    float v = p[i], mn = fmaxf(m, v);
    d = d * __expf(m - mn) + __expf(v - mn);
    m = mn;
  }
  float M = block_max(m);
  d = block_sum(d * __expf(m - M));      // rescale every partial to the global max
  float inv = 1.f / d;
  for (int i = threadIdx.x; i < N; i += BS) q[i] = __expf(p[i] - M) * inv;
}
```

**s4：整行放在寄存器中，一遍读、一遍写。** 只适用于 $N = 4096$：256 个线程，每个线程持有 4 个 `float4`。

```cuda
#define VPT 4
__global__ void s4(const float4* x, float4* y, int N4) {
  const float4* p = x + (size_t)blockIdx.x * N4;
  float4* q = y + (size_t)blockIdx.x * N4;
  float4 v[VPT];
  float mx = -INFINITY;
#pragma unroll
  for (int j = 0; j < VPT; j++) {
    v[j] = p[threadIdx.x + j * BS];
    mx = fmaxf(mx, fmaxf(fmaxf(v[j].x, v[j].y), fmaxf(v[j].z, v[j].w)));
  }
  mx = block_max(mx);
  float s = 0;
#pragma unroll
  for (int j = 0; j < VPT; j++) {
    v[j].x = __expf(v[j].x - mx); v[j].y = __expf(v[j].y - mx);
    v[j].z = __expf(v[j].z - mx); v[j].w = __expf(v[j].w - mx);
    s += v[j].x + v[j].y + v[j].z + v[j].w;
  }
  float inv = 1.f / block_sum(s);
#pragma unroll
  for (int j = 0; j < VPT; j++) {
    v[j].x *= inv; v[j].y *= inv; v[j].z *= inv; v[j].w *= inv;
    q[threadIdx.x + j * BS] = v[j];
  }
}
```

有效带宽按 8 B / 元素计算：

| 版本                    | $8192 \times 4096$ | $128 \times 262144$ | 每元素实际 DRAM 流量（行超出缓存时） |
| ----------------------- | ------------------ | ------------------- | ------------------------------------ |
| s0 三个 kernel          | 2.943 ms，91 GB/s  | 3.007 ms，89 GB/s   | 20 B                                 |
| s1 一个线程一行         | 5.667 ms，47 GB/s  | —                   | —                                    |
| s2 block 一行，三遍扫描 | 1.184 ms，227 GB/s | 2.355 ms，114 GB/s  | 16 B                                 |
| s3 online，两遍扫描     | 1.203 ms，223 GB/s | 1.779 ms，151 GB/s  | 12 B                                 |
| s4 寄存器，一遍扫描     | 1.242 ms，216 GB/s | —                   | 8 B                                  |

所有版本与 FP64 参考的最大误差都在 $4 \times 10^{-7}$ 以内（s1 因为是顺序求和，为 $1.6 \times 10^{-5}$）。

**分析：这张表可以用“每元素字节数”完全解释。**

- s0 搬运 20 B / 元素。按 8 B 计算的有效带宽是 91 GB/s，换算成实际流量是 $91 \times 20 / 8 = 228$ GB/s，DRAM 已经饱和。融合带来的 2.5 倍加速完全来自字节数的减少。
- 行长为 4096 时，s2、s3、s4 的速度相同。原因是一行只有 16 KB，每 SM 同时驻留 6 个 block，全卡同时处理的数据只有约 2.3 MB，第二、三遍扫描都命中了 L1 或 L2，实际 DRAM 流量只有 8 B / 元素。
- 行长为 1 MB 时，同时处理的 128 行共 128 MB，远超 32 MB 的 L2，每一遍扫描都要从 DRAM 重读。这时按实际流量换算：s2 为 $114 \times 16 / 8 = 228$ GB/s，s3 为 $151 \times 12 / 8 = 226$ GB/s，**两者实际都跑满了带宽**，s3 快只是因为它少读一遍。

**为什么还需要下一步。** Online softmax 在单独的 softmax kernel 中最多只能省掉一遍扫描。它真正的价值在于：两个部分结果 $(m_1, d_1)$ 和 $(m_2, d_2)$ 可以合并，所以 softmax 可以和前后的 GEMM 一起分块计算，score 矩阵根本不需要写到显存。这就是 [FlashAttention](#flashattention)。

### GEMV

**问题。** $y = Wx$，$W$ 为 $16384 \times 8192$ 的 FP16 矩阵（268 MB），$x$ 为 FP16 向量，FP32 累加。每个权重参与一次乘加：2 FLOP / 2 B，$I \approx 1$ FLOP/B。这是 LLM decode 阶段 batch size 为 1 时的线性层。

```cuda
// g1: one thread per row -> lanes of a warp read addresses K * 2 bytes apart
__global__ void g1(const half* W, const half* x, half* y, int M, int K) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= M) return;
  float acc = 0;
  const half* w = W + (size_t)r * K;
  for (int k = 0; k < K; k++) acc += __half2float(w[k]) * __half2float(x[k]);
  y[r] = __float2half(acc);
}

// g2: one warp per row, lanes stride over K -> coalesced
__global__ void g2(const half* W, const half* x, half* y, int M, int K) {
  int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x & 31;
  if (r >= M) return;
  float acc = 0;
  const half* w = W + (size_t)r * K;
  for (int k = l; k < K; k += 32) acc += __half2float(w[k]) * __half2float(x[k]);
  acc = warp_sum(acc);
  if (l == 0) y[r] = __float2half(acc);
}

// g3: g2 with 128-bit loads (8 halves per lane per iteration)
__global__ void g3(const uint4* W, const uint4* x, half* y, int M, int K) {
  int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x & 31;
  if (r >= M) return;
  float acc = 0;
  const uint4* w = W + (size_t)r * (K / 8);
  for (int k = l; k < K / 8; k += 32) {
    uint4 a = w[k], b = x[k];
    const half2 *ha = (const half2*)&a, *hb = (const half2*)&b;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float2 p = __half22float2(__hmul2(ha[j], hb[j]));
      acc += p.x + p.y;
    }
  }
  acc = warp_sum(acc);
  if (l == 0) y[r] = __float2half(acc);
}
// g4: g3 + two independent 128-bit loads and two accumulators per lane (ILP = 2)
```

| 版本                        | 时间 (ms)   | 有效带宽 (GB/s) | % of roof |
| --------------------------- | ----------- | --------------- | --------- |
| g1 一个线程一行             | 4.066       | 66              | 26%       |
| g2 一个 warp 一行           | 1.112       | 241             | 94%       |
| g3 + 128-bit load           | 1.123       | 239             | 93%       |
| g4 + ILP 2                  | 1.132       | 237             | 93%       |
| g4，block 为 64 / 128 / 512 | 1.105–1.130 | 238–243         | 93–95%    |

**分析。** Thread mapping 一步就到达了 roof 。之后的向量化和 ILP 都没有收益，因为瓶颈已经是 DRAM 带宽，减少指令数和增加在途请求都不会让 DRAM 更快。对比 VecAdd：两者都是“合并访问之后就到顶”。g1 的 66 GB/s 比 sector 模型预测的更好。我推测原因是同一个 sector 中的其余元素会在同一个线程的后续迭代中用到，部分访问命中了 L1。

**为什么还需要下一步。** 这时只剩两条路：**减少字节数**（量化，见 [Quantized GEMM](#quantized-gemm)），或者**提高算术强度**（增大 batch，让每个权重被多个向量复用）。这正是 LLM decode 优化的两条主线。

### GEMM

**问题。** $C = AB$，$M = N = K = 4096$。FP32 版本的最小流量为 $3 \times 4096^2 \times 4$ B，$I = 683$ FLOP/B，远高于 FP32 的 ridge point（62），是 compute-bound 的。本节先用 FP32 CUDA Core 从 naive 版本逐步逼近 cuBLAS（参考 Simon Boehm 的 *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*），再换到 FP16 Tensor Core。所有矩阵按行存储。

**k1 / k2：naive，映射不同。**

```cuda
// k1: threadIdx.x -> row. Lanes of a warp walk down a column of A and C: uncoalesced.
__global__ void k1_naive_uncoal(const float* A, const float* B, float* C, int M, int N, int K) {
  int r = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= M || c >= N) return;
  float s = 0;
  for (int k = 0; k < K; k++) s += A[r * K + k] * B[k * N + c];
  C[r * N + c] = s;
}
// k2: identical body, but threadIdx.x -> column. Lanes read a contiguous row segment
//     of B and write a contiguous segment of C; A[r * K + k] is a warp-wide broadcast.
```

**k3：32 x 32 shared memory tiling。**

```cuda
__global__ void k3_smem(const float* A, const float* B, float* C, int M, int N, int K) {
  __shared__ float As[32][32], Bs[32][32];
  int tx = threadIdx.x, ty = threadIdx.y, r = blockIdx.y * 32 + ty, c = blockIdx.x * 32 + tx;
  float s = 0;
  for (int k0 = 0; k0 < K; k0 += 32) {
    As[ty][tx] = A[r * K + k0 + tx];
    Bs[ty][tx] = B[(k0 + ty) * N + c];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 32; k++) s += As[ty][k] * Bs[k][tx];
    __syncthreads();
  }
  C[r * N + c] = s;
}
```

**k4：1D register blocking。** 64 x 64 的 block tile，BK = 8，512 个线程，每个线程沿列方向计算 8 个输出：

```cuda
__global__ void k4_reg1d(const float* A, const float* B, float* C, int M, int N, int K) {
  const int BM = 64, BN = 64, BK = 8, TM = 8;
  __shared__ float As[BM * BK], Bs[BK * BN];
  int t = threadIdx.x, tc = t % BN, tr = t / BN;
  A += blockIdx.y * BM * K; B += blockIdx.x * BN; C += blockIdx.y * BM * N + blockIdx.x * BN;
  int ar = t / BK, ac = t % BK, br = t / BN, bc = t % BN;
  float acc[TM] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    As[ar * BK + ac] = A[ar * K + ac];
    Bs[br * BN + bc] = B[br * N + bc];
    __syncthreads();
    A += BK; B += BK * N;
#pragma unroll
    for (int k = 0; k < BK; k++) {
      float b = Bs[k * BN + tc];                 // reused TM times from a register
#pragma unroll
      for (int i = 0; i < TM; i++) acc[i] += As[(tr * TM + i) * BK + k] * b;   // broadcast
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; i++) C[(tr * TM + i) * N + tc] = acc[i];
}
```

**k5：2D register blocking。** 128 x 128 的 block tile，BK = 8，256 个线程，每个线程计算 8 x 8 个输出。A 在 shared memory 中转置存放，使内循环可以用 `float4` 读取：

```cuda
__global__ void __launch_bounds__(256) k5_reg2d(const float* A, const float* B, float* C,
                                                 int M, int N, int K) {
  const int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
  __shared__ float As[BK * BM], Bs[BK * BN];          // As is stored transposed: [k][m]
  int t = threadIdx.x, tc = t % (BN / TN), tr = t / (BN / TN);
  A += blockIdx.y * BM * K; B += blockIdx.x * BN; C += blockIdx.y * BM * N + blockIdx.x * BN;
  int ar = t / (BK / 4), ac = t % (BK / 4), br = t / (BN / 4), bc = t % (BN / 4);
  float acc[TM * TN] = {}, ra[TM], rb[TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    float4 a = *(const float4*)&A[ar * K + ac * 4];
    As[(ac * 4 + 0) * BM + ar] = a.x; As[(ac * 4 + 1) * BM + ar] = a.y;
    As[(ac * 4 + 2) * BM + ar] = a.z; As[(ac * 4 + 3) * BM + ar] = a.w;
    *(float4*)&Bs[br * BN + bc * 4] = *(const float4*)&B[br * N + bc * 4];
    __syncthreads();
    A += BK; B += BK * N;
#pragma unroll
    for (int k = 0; k < BK; k++) {
#pragma unroll
      for (int i = 0; i < TM; i += 4) *(float4*)&ra[i] = *(float4*)&As[k * BM + tr * TM + i];
#pragma unroll
      for (int j = 0; j < TN; j += 4) *(float4*)&rb[j] = *(float4*)&Bs[k * BN + tc * TN + j];
#pragma unroll
      for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i * TN + j] += ra[i] * rb[j];   // 64 independent FMAs
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; i++)
#pragma unroll
    for (int j = 0; j < TN; j += 4)
      *(float4*)&C[(tr * TM + i) * N + tc * TN + j] = *(float4*)&acc[i * TN + j];
}
```

**t1：Tensor Core，直接从全局内存加载 fragment。** 输入转为 FP16，FP32 累加，输出 FP32：

```cuda
#include <mma.h>
using namespace nvcuda;
__global__ void t1_wmma_naive(const half* A, const half* B, float* C, int M, int N, int K) {
  int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, tilesN = N / 16;
  int tr = w / tilesN, tc = w % tilesN;
  if (tr * 16 >= M) return;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.f);
  for (int k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(a, A + tr * 16 * K + k, K);
    wmma::load_matrix_sync(b, B + k * N + tc * 16, N);
    wmma::mma_sync(c, a, b, c);
  }
  wmma::store_matrix_sync(C + tr * 16 * N + tc * 16, c, N, wmma::mem_row_major);
}
```

**t2 / t3：block tile + warp tile + `cp.async` 流水线。** 128 x 128 x 32 的 block tile，8 个 warp 排成 2 x 4，每个 warp 计算 64 x 32（4 x 2 个 fragment）。`STAGES = 1` 时为同步加载（t2），`STAGES >= 2` 时为 `cp.async` 环形缓冲区（t3）：

```cuda
__device__ __forceinline__ void cp16(void* s, const void* g) {
  unsigned a = __cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(g));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N_> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N_)); }

#define BM 128
#define BN 128
#define BK 32
#define PAD 8                 // PAD = 0 reproduces the bank-conflicted variant
#define LDA (BK + PAD)
#define LDB (BN + PAD)
template <int STAGES, bool ASYNC>
__device__ void wmma_tiled(const half* A, const half* B, float* C, int M, int N, int K) {
  extern __shared__ __align__(128) unsigned char smem[];
  half* As = (half*)smem;
  half* Bs = As + STAGES * BM * LDA;
  int t = threadIdx.x, warp = t / 32, wr = warp / 4, wc = warp % 4;
  const half* Ab = A + blockIdx.y * BM * K;
  const half* Bb = B + blockIdx.x * BN;
  auto load = [&](int stage, int k0) {           // 2 x 16-byte chunks of A and of B per thread
    half* as = As + stage * BM * LDA;
    half* bs = Bs + stage * BK * LDB;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      int idx = t + i * 256, r = idx / 4, c = (idx % 4) * 8;
      if (ASYNC) cp16(as + r * LDA + c, Ab + r * K + k0 + c);
      else *(uint4*)(as + r * LDA + c) = *(const uint4*)(Ab + r * K + k0 + c);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      int idx = t + i * 256, r = idx / 16, c = (idx % 16) * 8;
      if (ASYNC) cp16(bs + r * LDB + c, Bb + (k0 + r) * N + c);
      else *(uint4*)(bs + r * LDB + c) = *(const uint4*)(Bb + (k0 + r) * N + c);
    }
  };
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
#pragma unroll
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.f);
  int KT = K / BK;
  if (ASYNC)
    for (int s = 0; s < STAGES - 1; s++) { if (s < KT) load(s, s * BK); cp_commit(); }  // prologue
  for (int kt = 0; kt < KT; kt++) {
    int st = ASYNC ? kt % STAGES : 0;
    if (ASYNC) {
      cp_wait<STAGES - 2>();                      // tile kt has landed
      __syncthreads();                            // ...and everyone is done with tile kt - 1
      int nk = kt + STAGES - 1;
      if (nk < KT) load(nk % STAGES, nk * BK);    // refill the slot tile kt - 1 used
      cp_commit();
    } else {
      load(0, kt * BK);
      __syncthreads();
    }
    const half* as = As + st * BM * LDA;
    const half* bs = Bs + st * BK * LDB;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[4];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb[2];
#pragma unroll
      for (int i = 0; i < 4; i++) wmma::load_matrix_sync(fa[i], as + (wr * 64 + i * 16) * LDA + kk, LDA);
#pragma unroll
      for (int j = 0; j < 2; j++) wmma::load_matrix_sync(fb[j], bs + kk * LDB + wc * 32 + j * 16, LDB);
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);  // 8 MMAs in flight
    }
    if (!ASYNC) __syncthreads();
  }
  float* Cb = C + (blockIdx.y * BM + wr * 64) * N + blockIdx.x * BN + wc * 32;
#pragma unroll
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 2; j++)
      wmma::store_matrix_sync(Cb + i * 16 * N + j * 16, acc[i][j], N, wmma::mem_row_major);
}
```

**结果。**

| 版本                                        | 时间 (ms) | TFLOPS | % of roof   | 寄存器 / smem / 每 SM block 数 |
| ------------------------------------------- | --------- | ------ | ----------- | ------------------------------ |
| k1 naive，非合并                            | 1143      | 0.12   | 0.8%        |                                |
| k2 naive，合并                              | 161.8     | 0.85   | 5.3%        |                                |
| k3 smem 32x32                               | 117.8     | 1.17   | 7.3%        | 38 / 8 KB                      |
| k4 1D 寄存器块（8 x 1）                     | 42.3      | 3.25   | 20%         | 56 / 4 KB                      |
| k5 2D 寄存器块（8 x 8），`float4`           | 19.03     | 7.22   | 45%         | 127 / 8 KB                     |
| cuBLAS SGEMM                                | 18.65     | 7.37   | 46%         |                                |
| cuBLAS SGEMM，TF32 Tensor Core              | 9.78      | 14.05  | 88%（TF32） |                                |
| t1 WMMA，直接读全局内存                     | 20.08     | 6.84   | 21%         | 40 / 0                         |
| t2 WMMA，128x128x32 tile，padding，同步加载 | 5.367     | 25.6   | 80%         | 126 / 18.5 KB / 2              |
| t2，去掉 padding                            | 6.384     | 21.5   | 67%         | 127 / 16 KB / 2                |
| t3 `cp.async`，2 级                         | 5.499     | 25.0   | 78%         | 123 / 37 KB / 2                |
| t3 `cp.async`，3 级                         | 6.148     | 22.4   | 70%         | 124 / 55.5 KB / 1              |
| t3 `cp.async`，4 级                         | 5.967     | 23.0   | 72%         | 123 / 74 KB / 1                |
| cuBLAS HGEMM（FP16 输入，FP32 累加）        | 4.760     | 28.9   | 90%         |                                |

% of roof 的分母：FP32 版本为 16.0 TFLOPS，FP16 版本为 32.1 TFLOPS，TF32 为 16.0 TFLOPS [D]。

固定 occupancy 的对照实验（通过申请多余的 dynamic shared memory，把每 SM 驻留的 block 数强制为 1）：

| 版本               | 每 SM 2 个 block | 每 SM 1 个 block |
| ------------------ | ---------------- | ---------------- |
| t2 同步加载        | 25.9 TFLOPS      | 18.9 TFLOPS      |
| t3 `cp.async` 2 级 | 25.0 TFLOPS      | 22.5 TFLOPS      |

**逐步分析。**

1. **k1 → k2（7 倍）：Coalescing。** 代码完全相同，只交换了 `threadIdx.x` 映射到行还是列。
2. **k2 → k3（1.4 倍）：Tiling 的收益比预期小得多。** k2 中 A 的读取是 warp 内的广播，B 的读取是合并的，L1 和 L2 已经提供了相当多的复用。k3 的新瓶颈是 shared memory：每次 FMA 读两个 float，按每 SM 每周期 128 B 计算，上限约为 2.0 TFLOPS [D]，实测 1.17 TFLOPS。
3. **k3 → k4 → k5（2.8 倍，再 2.2 倍）：Register Blocking。** k4 中，B 的值从 shared memory 读一次，在寄存器中用 8 次；A 的读取在 warp 内是广播。k5 每个 k 步只需 4 条 `LDS.128`，却完成 64 次 FMA，shared memory 不再是瓶颈。k5 达到 cuBLAS SGEMM 的 98%。
4. **k5 和 cuBLAS 都只有 FP32 峰值的 46%。** 对于这个差距，我只能给出推测，没有在本机上验证：Ampere 和 Ada 每个 SM 分区的 32 条 FP32 通路中，有一半与 INT32 共用，FP32 吞吐要达到 128 FMA/clk，需要两组通路每个周期都在执行 FMA；另外，GEMM 是功耗最高的负载，笔记本 GPU 在持续高负载下可能会降频。无论原因是哪一个，在本机上 7.4 TFLOPS 就是 FP32 GEMM 的实际上限，要更快只能换用 Tensor Core。
5. **k5 → t1：换到 Tensor Core 反而更慢。** t1 的 Tensor Core 指令在等待从全局内存加载 fragment：每个 warp 只有一个累加 tile，每次 `mma_sync` 都依赖上一次的结果，没有 ILP；而且 A 的每个 fragment 被 N/16 个 warp 各自从 L2 读取一次。**Tensor Core 提高了 $P_{\text{peak}}$，但数据供给（$\alpha$、$\eta$）跟不上时，提高 $P_{\text{peak}}$ 没有意义。**
6. **t1 → t2（3.7 倍）：把 k3 到 k5 的经验搬到 Tensor Core 上。** Block tile 在 shared memory 中复用数据；warp tile（4 x 2 个 fragment）在寄存器中复用，并使每个 warp 有 8 个独立的 MMA 在途。达到 cuBLAS HGEMM 的 89%。
7. **Padding（+19%）。** 去掉 `LDA` / `LDB` 中的 8 个 half 后，`load_matrix_sync` 从 shared memory 读取时出现 bank conflict。
8. **`cp.async` 流水线在默认配置下没有收益。** t2 的每个 SM 驻留 2 个 block，一个 block 加载时，另一个 block 在计算，延迟已经被 block 间的并行掩盖了。只有把 occupancy 强制为 1 时，2 级流水的价值才显现出来（18.9 → 22.5 TFLOPS）。3 级和 4 级流水需要更多 shared memory，默认就只能驻留 1 个 block，结果都比 2 级流水、驻留 2 个 block 的配置慢。**Stage 数、tile 大小和 occupancy 共用同一份 shared memory 预算**，这是 [GPU Profiles](/explorations/gpu-profiles#pipeline) 中推导过的 trade-off 的一个实例。

**剩下的 11%。** 与 cuBLAS HGEMM 相比，还可以尝试：用 `mma.sync` + `ldmatrix` 代替 WMMA，以便控制 fragment 布局并使用 swizzle；更大的 warp tile；把输出暂存到 shared memory 再合并写回；threadblock rasterization 以提高 L2 命中率。在 Hopper 上，还需要换用 TMA、`wgmma` 和 warp specialization，这些超出了本机硬件的范围。

### FlashAttention

**问题。** $O = \text{softmax}(QK^\top / \sqrt{d})\,V$，$d = 64$，FP32。标准实现分三步：GEMM 得到 $N \times N$ 的 score 矩阵 $S$，softmax 得到 $P$，再与 $V$ 做 GEMM。每个 score 元素需要 $4d = 256$ FLOP（两次 GEMM），却要搬运 16 B（GEMM 写 $S$，softmax 读写，第二次 GEMM 读 $P$）。所以标准实现的算术强度约为：

$$
I_{\text{naive}} \approx \frac{4 H N^2 d}{16 H N^2 + 16 H N d} = \frac{dN}{4(N + d)} \approx 16\ \text{FLOP/B}
$$

低于 FP32 的 ridge point（62），即使每一步都用最好的 kernel，整体也是 memory-bound 的。FlashAttention [Dao et al., 2022] 用 online softmax 把三步融合为一个 kernel，$S$ 和 $P$ 只存在于片上，DRAM 流量只剩下读 $Q$、$K$、$V$ 和写 $O$，算术强度变为 $N/4$。

**naive：cuBLAS strided-batched SGEMM + warp-per-row softmax + cuBLAS SGEMM。** 这是一个“每一步都用了很好的 kernel”的基线：

```cuda
// in-place row softmax of S [rows, N]; scale was already applied by the first GEMM
__global__ void softmax_rows(float* S, int N, long long rows) {
  long long r = blockIdx.x * (long long)(blockDim.x / 32) + threadIdx.x / 32;
  int l = threadIdx.x & 31;
  if (r >= rows) return;
  float* p = S + r * N;
  float m = -INFINITY;
  for (int i = l; i < N; i += 32) m = fmaxf(m, p[i]);
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  float s = 0;
  for (int i = l; i < N; i += 32) { float e = __expf(p[i] - m); p[i] = e; s += e; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float inv = 1.f / s;
  for (int i = l; i < N; i += 32) p[i] *= inv;
}
```

**flash：一个 kernel，FP32 CUDA Core。** 每个 block 处理一个 head 的 128 个 query 行，每个线程负责一行；$K$、$V$ 按 32 行一块加载到 shared memory，被 block 内的 128 个线程共用。每个 tile 只做一次输出累加器的 rescale：

```cuda
#define D 64
#define BR 128   // query rows per block (one per thread)
#define BC 32    // keys per K/V tile
__global__ void __launch_bounds__(BR) flash_fwd(const float* Q, const float* K, const float* V,
                                                float* O, int N, float scale_log2) {
  __shared__ __align__(16) float Ks[BC][D], Vs[BC][D];
  int h = blockIdx.y, row = blockIdx.x * BR + threadIdx.x;
  size_t base = (size_t)h * N * D;
  float q[D], o[D];
#pragma unroll
  for (int d = 0; d < D; d += 4) {        // fold 1/sqrt(d) * log2(e) into q once
    float4 v = *(const float4*)&Q[base + (size_t)row * D + d];
    q[d] = v.x * scale_log2; q[d + 1] = v.y * scale_log2; q[d + 2] = v.z * scale_log2; q[d + 3] = v.w * scale_log2;
  }
#pragma unroll
  for (int d = 0; d < D; d++) o[d] = 0.f;
  float m = -INFINITY, l = 0.f;
  for (int j0 = 0; j0 < N; j0 += BC) {
    __syncthreads();
    for (int i = threadIdx.x; i < BC * D / 4; i += BR) {
      ((float4*)Ks)[i] = ((const float4*)(K + base + (size_t)j0 * D))[i];
      ((float4*)Vs)[i] = ((const float4*)(V + base + (size_t)j0 * D))[i];
    }
    __syncthreads();
    float s[BC], mt = m;                  // scores of this tile stay in registers
#pragma unroll
    for (int j = 0; j < BC; j++) {
      float a = 0.f;
#pragma unroll
      for (int d = 0; d < D; d += 4) {
        float4 k = *(float4*)&Ks[j][d];   // same address for all threads: broadcast
        a = fmaf(q[d], k.x, fmaf(q[d + 1], k.y, fmaf(q[d + 2], k.z, fmaf(q[d + 3], k.w, a))));
      }
      s[j] = a;
      mt = fmaxf(mt, a);
    }
    float corr = exp2f(m - mt);           // online softmax: rescale once per tile
    l *= corr;
#pragma unroll
    for (int d = 0; d < D; d++) o[d] *= corr;
#pragma unroll
    for (int j = 0; j < BC; j++) {
      float p = exp2f(s[j] - mt);
      l += p;
#pragma unroll
      for (int d = 0; d < D; d += 4) {
        float4 v = *(float4*)&Vs[j][d];
        o[d] = fmaf(p, v.x, o[d]); o[d + 1] = fmaf(p, v.y, o[d + 1]);
        o[d + 2] = fmaf(p, v.z, o[d + 2]); o[d + 3] = fmaf(p, v.w, o[d + 3]);
      }
    }
    m = mt;
  }
  float inv = 1.f / l;
#pragma unroll
  for (int d = 0; d < D; d += 4)
    *(float4*)&O[base + (size_t)row * D + d] = make_float4(o[d] * inv, o[d + 1] * inv, o[d + 2] * inv, o[d + 3] * inv);
}
```

| 形状（heads × seq） | naive             | flash             | 加速  | naive 额外显存（$S$） |
| ------------------- | ----------------- | ----------------- | ----- | --------------------- |
| 16 × 1024           | 1.493 ms，2.88 TF | 0.877 ms，4.90 TF | 1.70× | 64 MB                 |
| 16 × 2048           | 5.736 ms，3.00 TF | 2.989 ms，5.75 TF | 1.92× | 256 MB                |
| 8 × 4096            | 11.40 ms，3.01 TF | 5.889 ms，5.83 TF | 1.94× | 512 MB                |
| 2 × 8192            | 16.82 ms，2.04 TF | 6.299 ms，5.46 TF | 2.67× | 512 MB                |

TF 为 TFLOPS，按 $4HN^2d$ 计算。两个版本与 FP64 参考的最大误差都在 $6 \times 10^{-7}$ 以内。flash kernel 每线程 250 个寄存器、16 KB shared memory、没有 local memory，每 SM 驻留 2 个 block（8 个 warp）。

**分析。**

1. **naive 被 $S$ 的流量限制。** 以 8 × 4096 为例：$S$ 相关的流量为 $8 \times 4096^2 \times 16\ \text{B} = 2.15$ GB，按 242 GB/s 需要 8.9 ms，相当于实测 11.4 ms 的 78% [D]。两次 GEMM 的计算按 cuBLAS 的 7.37 TFLOPS 估算约需 4.7 ms [D]。两项之和超过实测时间，说明 GEMM 读写 $S$、$P$ 的访存与它们的计算有一部分重叠；但 softmax 这一步的 8 B/score（约 1.07 GB，4.4 ms）[D] 无法与任何计算重叠。
2. **flash 消除了这部分流量，额外显存也从 $O(N^2)$ 降为 0。** 在 8 × 4096 上，5.83 TFLOPS 已经超过了 naive 方案中任何一步可能达到的整体水平。
3. **flash 仍然只有 FP32 峰值的 36%，下一步是 Tensor Core。** 这个 kernel 每个 score 需要 128 次 FMA，以及 32 条从 shared memory 读取 `float4` 的指令（$K$、$V$ 各 16 条），每 4 次 FMA 就伴随一次 shared memory 读取。FlashAttention-2 [Dao, 2023] 把 $QK^\top$ 和 $PV$ 都交给 Tensor Core（`mma.sync`），每个 warp 处理多行，并调整了循环顺序以减少非 matmul 的 FLOPs；FlashAttention-3 再利用 Hopper 的异步特性让 softmax 与 GEMM 重叠。按 GEMM 一节的数据，换到 FP16 Tensor Core 后，matmul 部分的上限提高到 3.5 倍左右。

### Quantized GEMM

**问题。** 承接 GEMV：$y = Wx$，$W$ 为 $16384 \times 8192$。权重量化为 INT4（对称量化，每 128 个权重共享一个 FP16 scale，$w \approx (q - 8) \cdot s$），激活保持 FP16（W4A16）。权重字节数从 268.5 MB 降到 69.3 MB（含 scale），为 1/3.88。然后把 batch 从 1 增加到 16，看瓶颈怎样移动。

**v1：先反量化到显存，再用 FP16 GEMV（不融合）。** 耗时 2.547 ms，比直接使用 FP16 权重的 1.109 ms 还慢：反量化 kernel 要读 INT4、写 FP16，GEMV 再读一遍 FP16，总流量反而更大 [M]。

**v2：反量化融合进 GEMV。** 每个 lane 每次读一个 `uint4`（32 个 INT4 权重），在寄存器中反量化：

```cuda
// natural packing: nibble t of each 32-bit word holds k = 8 * word + t
template <int B>
__device__ void q4i2f_b(const uint4* Q, const half* S, const uint4* x, half* y, int M, int K) {
  int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x & 31;
  if (r >= M) return;
  float acc[B] = {};
  const uint4* q = Q + (size_t)r * (K / 32);
  const half* s = S + (size_t)r * (K / 128);
  for (int k = l; k < K / 32; k += 32) {            // lane l owns k in [32 * k, 32 * k + 32)
    uint4 p = q[k];
    float sc = __half2float(s[k / 4]);
    const unsigned* pw = (const unsigned*)&p;
    float wf[32];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int t = 0; t < 8; t++) wf[j * 8 + t] = ((float)((pw[j] >> (4 * t)) & 15) - 8.f) * sc;
#pragma unroll
    for (int b = 0; b < B; b++)                     // weights are reused B times from registers
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint4 xv = x[(size_t)b * (K / 8) + k * 4 + j];
        const half2* hx = (const half2*)&xv;
#pragma unroll
        for (int t = 0; t < 4; t++) {
          float2 xf = __half22float2(hx[t]);
          acc[b] = fmaf(wf[j * 8 + 2 * t], xf.x, fmaf(wf[j * 8 + 2 * t + 1], xf.y, acc[b]));
        }
      }
  }
#pragma unroll
  for (int b = 0; b < B; b++) {
    float v = warp_sum(acc[b]);
    if (l == 0) y[(size_t)b * M + r] = __float2half(v);
  }
}
```

**v3：LOP3 / magic number 反量化。** 离线把每个 32-bit 字中的 nibble 交错存放（位偏移依次为 0、16、4、20、8、24、12、28），使 `(w >> 4t) & 0x000F000F` 恰好取出 $k = 2t$ 和 $2t+1$ 两个权重，分别放在两个 FP16 的低位：

```cuda
const half2 bias = __float2half2_rn(1032.f);          // 1024 (0x6400) + zero point 8
unsigned bb = ((w >> (4 * t)) & 0x000F000Fu) | 0x64006400u;
half2 wq = __hsub2(*(half2*)&bb, bias);               // two weights (q - 8), no int->float conversion
```

**v4：离线重排权重布局，使激活的读取合并。** v2 和 v3 中，lane $l$ 负责连续的 32 个 $k$，读取激活时，相邻 lane 的地址相差 64 B，一个 warp 的一条 load 指令会跨越 32 个 sector。v4 把权重重排为：在 warp 的第 $st$ 步中，lane $l$ 的第 $j$ 个 32-bit 字存放 $k = 1024\,st + 256j + 8l + [0, 8)$。这样对于固定的 $j$，32 个 lane 读取的是连续的 32 个 `uint4`（512 B）激活：

```cuda
template <int B>
__device__ void q4perm_b(const uint4* Q, const half* S, const uint4* x, half* y, int M, int K) {
  int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x & 31;
  if (r >= M) return;
  float acc[B] = {};
  const uint4* q = Q + (size_t)r * (K / 32);
  const half* s = S + (size_t)r * (K / 128);
  const half2 bias = __float2half2_rn(1032.f);
  for (int st = 0; st < K / 1024; st++) {
    uint4 p = q[st * 32 + l];                        // weights: coalesced, 512 B per warp
    const unsigned* pw = (const unsigned*)&p;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      half2 sc = __half2half2(s[st * 8 + j * 2 + (l >> 4)]);   // group of k = 1024 st + 256 j + 8 l
      half2 wh[4];
#pragma unroll
      for (int t = 0; t < 4; t++) {
        unsigned bb = ((pw[j] >> (4 * t)) & 0x000F000Fu) | 0x64006400u;
        wh[t] = __hmul2(__hsub2(*(half2*)&bb, bias), sc);
      }
#pragma unroll
      for (int b = 0; b < B; b++) {
        uint4 xv = x[(size_t)b * (K / 8) + st * 128 + j * 32 + l];   // activations: coalesced
        const half2* hx = (const half2*)&xv;
#pragma unroll
        for (int t = 0; t < 4; t++) {
          float2 wf = __half22float2(wh[t]), xf = __half22float2(hx[t]);
          acc[b] = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc[b]));
        }
      }
    }
  }
#pragma unroll
  for (int b = 0; b < B; b++) {
    float v = warp_sum(acc[b]);
    if (l == 0) y[(size_t)b * M + r] = __float2half(v);
  }
}
```

对应的离线打包（NumPy）：

```python
# q: (M, K) uint4 codes in [0, 15]
SH = [0, 16, 4, 20, 8, 24, 12, 28]                      # interleaved nibble order for LOP3
def pack(qt):                                           # (..., 8) -> uint32
    out = np.zeros(qt.shape[:-1], np.uint32)
    for t in range(8): out |= qt[..., t].astype(np.uint32) << SH[t]
    return out
perm = pack(q.reshape(M, K // 1024, 4, 32, 8).transpose(0, 1, 3, 2, 4))  # (M, step, lane, word)
```

**结果（ms，每格为交错重复 3 次的中位数）。**

| Batch $B$ | FP16 GEMV | INT4，I2F（v2） | INT4，LOP3（v3） | INT4，重排（v4） | v4 相对 FP16 |
| --------- | --------- | --------------- | ---------------- | ---------------- | ------------ |
| 1         | 1.109     | 0.313           | 0.317            | 0.319            | 3.48×        |
| 2         | 1.113     | 0.369           | 0.360            | —                | —            |
| 4         | 1.115     | 0.643           | 0.628            | 0.397            | 2.81×        |
| 8         | 1.122     | 1.194           | 1.204            | 0.725            | 1.55×        |
| 16        | 1.378     | 2.342           | 2.315            | 1.210            | 1.14×        |

INT4 的输出与“反量化后的 FP16 权重 × FP64 激活”参考相比，最大相对误差在 $5 \times 10^{-4}$ 以内；与原始 FP16 权重的结果相比，量化本身带来约 11% 的误差（随机高斯权重、RTN 量化）。

**瓶颈随 batch 移动。**

1. **$B = 1$：memory-bound，收益约等于字节数之比。** 三个 INT4 版本都在 217 到 221 GB/s，加速 3.5 倍，接近字节数之比 3.88。这时反量化的计算量完全被访存掩盖。
2. **$B = 4$ 到 $8$：自然布局的 INT4 版本反而比 FP16 慢。** FP16 GEMV 在 $B \le 8$ 时时间几乎不变，因为它仍然是 memory-bound 的，增大 batch 只是提高了算术强度。v2、v3 的时间却随 $B$ 线性增长，说明瓶颈不在 DRAM，而在每个 batch 都要重复的部分：激活的读取。如上所述，它们的激活读取是非合并的，L1 的流量是合并访问时的数倍。
3. **LOP3（v3）在任何 batch 下都没有收益。** 用 `cuobjdump -sass` 检查两个 kernel 发现，编译器为 `sm_89` 生成的转换指令是 `I2FP` 而不是旧的 `I2F`，v2 的每 32 个权重只需 32 条 `I2FP`；而 $B = 4$ 时，两者的循环体中各有 128 条 FFMA，以及 129 和 176 条 `HADD2`（编译器用 `HADD2.F32` 实现 `half` 到 `float` 的转换，主要是激活的转换）。**反量化不是瓶颈，激活的读取和转换才是。** 这说明在照搬一项技巧之前，需要先确认它针对的就是热点。
4. **重排布局（v4）解决了激活读取的问题**，$B = 4$、8、16 时比 v3 快 1.58、1.66、1.91 倍。
5. **$B = 16$：变成 CUDA Core 的 compute-bound。** v4 为 3.55 TFLOPS，FP16 GEMV 为 3.12 TFLOPS，都已经受限于 FP32 FMA 和类型转换的指令吞吐，INT4 的优势只剩 14%。继续增大 batch，就需要像 Marlin [Frantar et al., 2024] 那样，在寄存器中反量化之后直接送入 Tensor Core（`mma.sync`），并用多级流水线隐藏权重的加载。这是 W4A16 GEMM 从 decode 走向 prefill 时的标准做法。

### Matrix Exponentiation

**问题。** 计算 $A^{64}$，$A$ 为 $2048 \times 2048$ 的 FP32 矩阵（$A = Q\,\text{diag}(\lambda)\,Q^\top$，$Q$ 正交，$\lambda \in [0.97, 1]$，保证 $A^{64}$ 的数值范围有界）。参考结果用 FP64 计算。每次 GEMM 都调用 cuBLAS，本节关注的是 kernel 之外的三个问题：算法、显存管理和数值精度。

**算法：连乘 63 次与平方 6 次。**

```python
# both use two preallocated ping-pong buffers
def linear():                       # A^64 = A * A * ... * A
    copy(buf[0], A); cur = 0
    for _ in range(63): sgemm(buf[cur], A, buf[1 - cur]); cur = 1 - cur
def squaring():                     # A^64 = ((A^2)^2 ...)^2
    copy(buf[0], A); cur = 0
    for _ in range(6): sgemm(buf[cur], buf[cur], buf[1 - cur]); cur = 1 - cur
```

**显存：复用缓冲区与每步重新分配。** `squaring_alloc` 与 `squaring` 相同，但每一步都 `cuMemAlloc` 一个新的输出缓冲区，并 `cuMemFree` 上一个。

**精度：四种 GEMM 路径，都使用平方法。** FP32 SGEMM（CUDA Core）、TF32 Tensor Core、FP16 Tensor Core（FP32 累加，每步把输入转为 FP16），以及拆分精度的 FP16 Tensor Core：

```cuda
// x = hi + lo * 2^-S: hi = fp16(x), lo = fp16((x - hi) * 2^S). The 2^S scaling keeps the
// residual out of fp16's subnormal range.
__global__ void split_half(const float* x, half* hi, half* lo, long long n, float s) {
  long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i < n) {
    half h = __float2half_rn(x[i]);
    hi[i] = h;
    lo[i] = __float2half_rn((x[i] - __half2float(h)) * s);
  }
}
```

```python
# one squaring step with 3 FP16 Tensor Core GEMMs (FP32 accumulate into the same output)
split_half(X, hi, lo, S=2**11)
gemm_ex(lo, hi, out, alpha=2**-11, beta=0)   # small terms first
gemm_ex(hi, lo, out, alpha=2**-11, beta=1)
gemm_ex(hi, hi, out, alpha=1,      beta=1)   # lo * lo is dropped
```

| 版本                                    | 时间 (ms) | 相对误差（Frobenius） |
| --------------------------------------- | --------- | --------------------- |
| 连乘 63 次 SGEMM                        | 143.85    | $6.2 \times 10^{-5}$  |
| 平方 6 次 SGEMM                         | 14.08     | $1.75 \times 10^{-4}$ |
| 平方 6 次 SGEMM，每步重新分配显存       | 18.93     | $1.75 \times 10^{-4}$ |
| 平方，TF32 Tensor Core                  | 7.22      | $8.6 \times 10^{-3}$  |
| 平方，FP16 Tensor Core                  | 4.07      | $8.6 \times 10^{-3}$  |
| 平方，拆分精度 FP16 Tensor Core（3 次） | 11.72     | $1.06 \times 10^{-3}$ |

**分析。**

1. **算法（10.2 倍）。** 加速接近 GEMM 次数之比 $63/6 = 10.5$。这是本文中最大的一项单步加速，它不需要修改任何 kernel。
2. **显存管理（34%）。** 每步多出约 0.8 ms。我推测主要原因不是分配本身，而是 `cuMemFree` 的隐式同步：它要等设备上已提交的工作完成，打断了 GEMM 之间的连续提交。Memory pool 或预先分配可以消除这部分开销。
3. **误差可以用一个简单的模型解释。** 设每次平方引入的相对误差为 $\delta$，平方会让已有的误差翻倍，所以 $\varepsilon_k \approx 2\varepsilon_{k-1} + \delta$，6 次平方后 $\varepsilon_6 \approx 63\,\delta$ [D]。代入实测的单步误差：
   - FP16 的输入舍入误差为 $\delta = 1.4 \times 10^{-4}$，预测 $8.9 \times 10^{-3}$，实测 $8.6 \times 10^{-3}$。TF32 的尾数位数与 FP16 相同，所以误差相同。
   - 用完全相同的 FP16 输入做一次 GEMM：SGEMM 的误差为 $4.2 \times 10^{-6}$，FP16 Tensor Core 为 $1.5 \times 10^{-5}$。代入模型分别预测 $2.6 \times 10^{-4}$ 和 $9.5 \times 10^{-4}$，与 SGEMM 的 $1.75 \times 10^{-4}$ 和拆分精度版本的 $1.06 \times 10^{-3}$ 同一量级。
4. **拆分精度只恢复了一部分精度。** 拆分之后，输入的表示精度（约 22 位尾数）已经接近 FP32，剩下的误差来自 Tensor Core 内部的累加：它不是完整的 IEEE FP32 累加 [Fasi et al., 2021]。结果是 3 倍的计算量换来 8 倍的精度提升，但仍比 SGEMM 差 6 倍，时间却几乎一样。在本机上，需要 FP32 精度时直接用 SGEMM 是更好的选择。Ootomo & Yokota (2022) 的方案通过把部分累加移到 Tensor Core 之外，在 A100 上同时超过了 FP32 的精度和 FP32 的峰值性能。

## Optimization Cheat Sheet

最后提供一张从性能现象反查优化手段的速查表。“如何确认”一列给出 Nsight Compute 中对应的位置，或者一个可以在没有 profiler 时做的对照实验。

| Performance Symptom             | 如何确认                                                  | Potential Optimization                                          | 本文案例                                                      |
| ------------------------------- | --------------------------------------------------------- | --------------------------------------------------------------- | ------------------------------------------------------------- |
| DRAM Bandwidth Saturated        | DRAM 吞吐接近峰值；有效带宽 ≈ 峰值                        | Fusion、Tiling、Data Reuse、量化、Online Algorithm              | Softmax、FlashAttention、Quantized GEMM                       |
| Low Bandwidth Utilization       | 有效带宽低，sectors / request 高                          | Coalescing、Vectorization、Thread Mapping                       | Vector Addition、GEMV、GEMM k1 → k2                           |
| Bandwidth Low, Access Coalesced | Long Scoreboard 高；每线程在途字节少                      | Vectorized Access、ILP、每线程处理更多元素                      | Reduction v3 → v4、Histogram v2 → v3                          |
| Shared Memory Bank Conflict     | bank conflict 计数器；L2 内的问题规模下更明显             | Padding、Swizzling                                              | Transpose、GEMM padding                                       |
| Shared Memory Bandwidth Bound   | smem 指令数 ≈ FMA 指令数；MIO Throttle                    | Register Tiling、Register Blocking                              | GEMM k3 → k5                                                  |
| Low Compute Throughput          | 远低于 CUDA Core 峰值；Stall Wait 高                      | Register Blocking、ILP、Unrolling                               | GEMM k4 → k5                                                  |
| CUDA Core Saturated             | FMA pipe 接近饱和，仍远低于硬件算力                       | Tensor Core、Mixed Precision                                    | GEMM k5 → t2、Quantized GEMM B = 16                           |
| Tensor Core Starved             | Tensor pipe 利用率低，Long Scoreboard 高                  | Shared Memory Tiling、Warp Tile、Async Copy、Pipeline           | GEMM t1 → t2                                                  |
| Low Occupancy                   | Achieved occupancy 低，且 “No Eligible” 周期多            | Register / SMEM Tuning、减少 stage、Double Buffering            | GEMM 固定 occupancy 实验                                      |
| Insufficient Parallelism        | block 数 < SM 数 × 驻留数；wave 数小                      | Split-K、Stream-K、Tile Size Tuning                             | —                                                             |
| Long Memory Dependency Stalls   | Stall Long Scoreboard 主导                                | Prefetch、Async Copy、Pipeline                                  | GEMM t3                                                       |
| High Synchronization Overhead   | Stall Barrier 高；barrier 很多而工作量少                  | Warp Shuffle、Warp Specialization、Barrier Reduction            | Reduction v5                                                  |
| Atomic Contention               | atomic 吞吐低；性能随数据偏斜度变差                       | Hierarchical Reduction、Privatization                           | Reduction v0、Histogram v1 → v2                               |
| High Kernel Launch Overhead     | Nsight Systems 中 kernel 间有空隙；小规模问题有效带宽很低 | Kernel Fusion、CUDA Graph、Persistent Kernel                    | Vector Addition 小规模、Softmax s0                            |
| Allocation in the Loop          | 时间线上出现 `cudaMalloc` / `cudaFree`                    | Memory Pool、Buffer Reuse                                       | Matrix Exponentiation                                         |
| Register Spilling               | `-Xptxas -v` 报告 spill；local memory 流量                | Register Pressure Reduction、`__launch_bounds__`、缩小线程 tile | —                                                             |
| Precision Loss                  | 与 FP64 参考比较误差                                      | Scaling、Stable Reduction、Residual Compensation、FP32 累加     | Reduction（Kahan）、Matrix Exponentiation、Quantized GEMM     |
| Optimization Shows No Gain      | 对照实验中性能不变                                        | 先确认瓶颈。被优化的那一项可能根本不是热点                      | VecAdd `float4`、GEMV ILP、Quantized GEMM LOP3、GEMM 多级流水 |

最后一行是本文实验中最常出现的情况。许多经典优化来自更老的 GPU 或者不同的问题规模，它们有没有收益，取决于当前的瓶颈是不是它们所针对的那一项。

## References

性能模型与架构文档：

- Samuel Williams, Andrew Waterman, David Patterson. *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4), 2009.
- Vasily Volkov. *Better Performance at Lower Occupancy*. GTC 2010.
- NVIDIA. *NVIDIA Ada GPU Architecture*（白皮书）. <https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf>
- NVIDIA. *CUDA C++ Programming Guide*（Arithmetic Instructions、Compute Capabilities 两节）. <https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
- NVIDIA. *CUDA C++ Best Practices Guide*. <https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>
- NVIDIA. *Nsight Compute Profiling Guide*. <https://docs.nvidia.com/nsight-compute/ProfilingGuide/>

经典 kernel 教程：

- Mark Harris. *Optimizing Parallel Reduction in CUDA*. NVIDIA, 2007. <https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf>
- Mark Harris. *An Efficient Matrix Transpose in CUDA C/C++*. NVIDIA Technical Blog. <https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/>
- Nikolay Sakharnykh. *GPU Pro Tip: Fast Histograms Using Shared Atomics on Maxwell*. NVIDIA Technical Blog. <https://developer.nvidia.com/blog/gpu-pro-tip-fast-histograms-using-shared-atomics-maxwell/>
- Simon Boehm. *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog*. 2022. <https://siboehm.com/articles/22/CUDA-MMM>
- NVIDIA. *CUTLASS*. <https://github.com/NVIDIA/cutlass>

算法与 LLM kernel：

- Maxim Milakov, Natalia Gimelshein. *Online Normalizer Calculation for Softmax*. arXiv:1805.02867, 2018.
- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. arXiv:2205.14135, 2022.
- Tri Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. arXiv:2307.08691, 2023.
- Young Jin Kim et al. *Who Says Elephants Can't Run: Bringing Large Scale MoE Models into Cloud Scale Production*. arXiv:2211.10017, 2022.（INT4 → FP16 的位运算反量化）
- Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler, Dan Alistarh. *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*. arXiv:2408.11743, 2024.
- Muhammad Osama, Duane Merrill, Cris Cecka, Michael Garland, John D. Owens. *Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU*. arXiv:2301.03598, 2023.

数值精度：

- William Kahan. *Further Remarks on Reducing Truncation Errors*. Communications of the ACM, 8(1), 1965.
- Stefano Markidis, Steven Wei Der Chien, Erwin Laure, Ivy Bo Peng, Jeffrey S. Vetter. *NVIDIA Tensor Core Programmability, Performance & Precision*. arXiv:1803.04014, 2018.
- Massimiliano Fasi, Nicholas J. Higham, Mantas Mikaitis, Srikara Pranesh. *Numerical Behavior of NVIDIA Tensor Cores*. PeerJ Computer Science, 7:e330, 2021.
- Hiroyuki Ootomo, Rio Yokota. *Recovering Single Precision Accuracy from Tensor Cores While Surpassing the FP32 Theoretical Peak Performance*. The International Journal of High Performance Computing Applications, 2022. arXiv:2203.03341.
