# P800 上 paraphrase-mpnet-base-v2 的 FP32 精度排查

原批次用 `sentence-transformers/paraphrase-mpnet-base-v2` 的 10 条文本生成 `[10, 768]` 嵌入。checkpoint revision 为 `6cc9279c672dc57f94445ef259b28a1b736fec8f`。参考前向使用独立权重，浮点调度记录中 1,728 次均为 FP32。验收采用 `atol=rtol=0.0003`。[原批次回执](../../review-local/f06-all-models-20261119/results/2a7df7f027308144b9e7-float32-1796002448658087572/status.json)

## 本次正式源码修复

偏移分析和布局合法化共同调用 `applyDensePredicateLayout`。该函数只匹配 `GM2LMOp` 的布尔 `len`，将搬运和直接读取其结果的所有本地 load 设为步幅 1。其他搬运继续使用原来的布局推导。偏移分析关闭时，布局合法化仍会应用同一规则。[共用规则](../../third_party/xpu/lib/Dialect/TritonXPU/Transforms/PredicateDMALayout.h#L12) · [偏移分析入口](../../third_party/xpu/lib/Dialect/TritonXPU/Transforms/OffsetAnalysis.cpp#L1481) · [布局合法化入口](../../third_party/xpu/lib/Dialect/TritonXPU/Transforms/Legalize.cpp#L1777)

原模型同一份 TTIR 中，旧 M128 的本地步幅依次为 `1 → 12 → 1`，新候选为 `1 → 1 → 1`。关闭偏移分析后再编译，布局合法化输出仍为 1。两种编译路径均生成修复版 softmax 镜像 `c3b930f3…`。新增的偏移分析单元测试同时检查布尔谓词和普通跨距搬运，旧 M128 通过 1 项、失败 1 项，新候选 2 项通过。[原模型逐阶段记录](../../work/2026-11-30/paraphrase-mpnet/stride-coverage/offset-fix-passes.json) · [关闭偏移分析的记录](../../work/2026-11-30/paraphrase-mpnet/stride-coverage/offset-fix-no-offset-passes.json) · [回归用例](../../third_party/xpu/python/test/unit/backends/test_predicate_dma_layout.py) · [候选编译器构建清单](../../work/2026-11-30/paraphrase-mpnet/offset-fix/build.json)

在 43.179.154.78 的物理卡 5（PCI `0000:9c:00.0`）上安装候选原生编译器 wheel，保留原批次 F06 包、权重、10 条输入和内核选型。12 次 softmax 均执行候选编译器生成的设备内核。以独立 FP32 为基准，最终嵌入超差 **0/7,680**，最大绝对误差 **4.47034836 × 10⁻⁷**，整模退出码 0。热态 10 次平均 F06 **1,166.40 ms**、eager **16.42 ms**，加速比 **0.01407×**。同一张卡随后复测 10 种头数及非连续布局，**26/26** 通过，**7,992,410** 个概率值超差 **0**，最大绝对误差 **1.78813934 × 10⁻⁷**，输出哨兵全部完好。[整模验收](../../work/2026-11-30/paraphrase-mpnet/offset-fix-run/verification.json) · [12 次调用与实际机器码](../../work/2026-11-30/paraphrase-mpnet/offset-fix-run/softmax-ir.json) · [本次布局回归](../../work/2026-11-30/paraphrase-mpnet/offset-fix/layout-results.json)

## 12 月 1 日的整模性能定位

同一张 P800 物理卡 5 重放原批次 10 条文本、同一 checkpoint、4 组 GEMM 和 3 组点算子选型。正式计时均包含完整适配器和同步，预热 3 次、测量 10 次取算术平均。上次 eager/F06 为 **16.416 / 1,166.398 ms（0.01407×）**，本次为 **17.083 / 1,166.548 ms（0.01464×）**。两轮 F06 与独立 FP32 对比均为 **0/7,680 超差**，最大绝对差 **4.47035 × 10⁻⁷**。冷编译单独计时。[上次回执](../../work/2026-11-30/paraphrase-mpnet/offset-fix-run/verification.json) · [本轮回执](../../work/2026-11-30/paraphrase-mpnet/perf-1201/status.json) · [配置重放](../../work/2026-11-30/paraphrase-mpnet/perf-1201/root-cause.jsonl)

在热图的生成包装器中，对每个进入计时的调用在提交前后同步，记录调用位置、镜像和耗时，一轮覆盖 189 次调用。下表为 5 轮中每轮同类调用耗时之和的中位数。计时包含提交与等待，在算子边界同步引入额外开销。整模插桩中位数 **1,179.88 ms**，其中 **1,141.04 ms（96.71%）** 在注意力输出投影。60 次投影单次在 **95.073–95.141 ms** 之间，12 次主机提交合计中位数仅 **0.405 ms**。[每次调用、行号与原始计时](../../work/2026-12-01/mpnet-profile/perf-1201/operator-profile.jsonl) · [全部算子统计](../../work/2026-12-01/mpnet-profile/summary.json)

| 热图算子 | 每次前向调用 | 累计 ms |
|---|---:|---:|
| 注意力输出投影 Wo，含合并多头输入 | 12 | 1,141.04 |
| Q、V 加偏置及重排 | 24 | 7.90 |
| 缩放、相对位置偏置、掩码和 softmax | 12 | 7.53 |
| K 加偏置及重排 | 12 | 3.82 |
| GELU | 12 | 3.08 |
| QK 与概率乘 V 的批量矩阵乘 | 24 | 2.13 |
| Q、K、V 三组线性投影 | 36 | 1.46 |
| 嵌入及残差 LayerNorm | 25 | 1.44 |
| 前馈网络的两次投影 | 12 + 12 | 1.04、1.09 |

```mermaid
flowchart LR
    A["概率乘 V 输出<br/>B,H,S,D = 10,12,57,64"] --> B["Wo 需要每个 token 的 768 个通道"]
    B --> C["原融合路径<br/>逐元素换算头、位置和通道"]
    C --> D["64×64 循环<br/>每个 FP32 读取后执行栅栏"]
    D --> E["每层 Wo 95.09 ms"]
    B --> F["先按 B,S,H,D 排好<br/>以步幅 768,1 读入"]
    F --> G["相同分块的 Wo<br/>SDNN 生成块 DMA"]
```

**布局及编译阶段。** 上游批量矩阵乘写出连续的 `[120,57,64]`，即 `[B,H,S,D]`。Wo 把头和通道合并成 `[570,768]` 的 A 操作数。原核把转置融合入加载，每个元素计算原地址 `43776*b + 3648*h + 64*s + d`。在 `convert_triton_to_tritonsdnn` 的输出中，A 已经变成由 `linalg.generic` 按索引做 `tensor.extract`。后续 `wrap_fallback` 将它放入 `sdnn.core_specialize`，`bufferize` 将其展开成两层标量循环。每个 `64×64` 的 A 块读 4,096 个 FP32，单层有 54 个输出块、12 个 K 块，按循环界限合计 **2,654,208 次标量取数**。相同 TTIR 单独把 A 指针改为行主序后，第一个转换就认出步幅 `[768,1]` 并生成 `sdnn.dma`。[原包装器的读取表达式](../../work/2026-12-01/mpnet-profile/perf-1201/ceo4hyscdoy46rxjarzjhsbcbimbj5ez522ut6uhl52y6rjkgzwo.py#L695) · [原路径首次转换](../../work/2026-12-01/mpnet-profile/passes/original/0-add_convert_triton_to_tritonsdnn_pass.mlir#L241) · [标量循环](../../work/2026-12-01/mpnet-profile/passes/original/5-add_tritonsdnn_bufferize_pass.mlir#L106) · [连续输入的块 DMA](../../work/2026-12-01/mpnet-profile/passes/packed/0-add_convert_triton_to_tritonsdnn_pass.mlir#L70)

**实际提交的机器码。** 本轮设备捕获了 12 次 Wo，均为 12 簇 × 8 核，镜像 SHA-256 为 `808b690467f8d4303f48d51a410c3fce0c31d4eb7b756e9c2b92ba329ff2bd41`。它与 0.01407× 那轮的 Wo 逐字节相同。对汇编重新编码，698 条指令与 ELF 的 2,792 B 代码段全部一致。在提交镜像的字节偏移 `0x738` 起，内循环执行 `div.s / mod.s` 换算源坐标，`0x784` 的 `l_gm2lm` 读一个 FP32，`0x794` 的 `mfence { lm, gm }` 等搬运完成，再将该值写入分块缓冲；`0x7ac` 跳回内层。矩阵引擎的 `mm_acc` 仍位于 `0x998`。设备上测得的是整次投影的耗时，以上各指令没有各自的周期计数。[实际提交记录](../../work/2026-12-01/mpnet-profile/perf-1201/dispatch/launches.json) · [逐字节核对的机器码](../../work/2026-12-01/mpnet-profile/offset-fix-run/triton_tem__7/7PU57ZEW4PAB37FNL3NHG6ROKICMOKGGVKZPJDUOE2PCFCQ3CWBA/machine.txt#L419)

**只改 Wo 的同卡对照。** 使用第一层的真实上下文、权重和偏置，保留 `M/N/K = 570/768/768`、`BLOCK_M/N/K = 64/128/64`、54 个程序块、4 warps 和 3 stages，只将 TTIR 的 A 地址由多头索引换成线性索引。10 次测量的中位数如下。原核与连续输入版在这一层的 **437,760 个 FP32 逐位一致**。[对照实现](../../work/2026-12-01/mpnet-profile/tile.py) · [原始计时](../../work/2026-12-01/mpnet-profile/perf-tile-1201/operator-profile.jsonl)

| 单层计时边界 | 中位数 ms |
|---|---:|
| 原融合 Wo | 95.1599 |
| 只重排输入 | 0.0256 |
| 已排好的输入，相同分块 Wo | 0.0459 |
| 重排输入及相同分块 Wo 一起计时 | 0.0677 |

只替换 12 个 Wo，整模 10 次算术平均为 **25.765 ms**，同轮只替换为厂商 Wo 为 **25.775 ms**。两种整模对照均对独立 FP32 **0/7,680 超差**，最大绝对差分别为 **4.47035 × 10⁻⁷、4.76837 × 10⁻⁷**。恢复原 Wo 后，三次中位数回到 **1,167.25 ms**。这些数字对应诊断替换，原配置的正式成绩单独记录。[原始精度与正式协议](../../work/2026-11-30/paraphrase-mpnet/perf-tile-1201/status.json) · [机器码与逐层计时汇总](../../work/2026-12-01/mpnet-profile/summary.json)

后续通用 softmax 候选保留了 12 次显式 FP32 softmax，整模正常选路实测 **8.764 ms、1.9395×**，独立 FP32 超差 **0/7,680**。投影和排布也有改变，单因素 Wo 对照见上段。[通用修复、设备调用和验证边界](P800-Softmax通用修复与覆盖-20261201.md)

## 原批次故障

整张嵌入的 **7,680/7,680** 项未通过，PyTorch 报告首个 NaN 差值在 `[0,0]`。回执中的最大有限绝对差和有限项超差数都是 0，原因是记录器先筛掉任一侧为非有限值的坐标。清单按整张输出的验收断言计数。[原输出断言](../../review-local/f06-all-models-20261119/results/2a7df7f027308144b9e7-float32-1796002448658087572/run.log) · [记录器的有限项筛选](../../python/triton/experimental/graph_fusion/_model_precision.py#L127)

```mermaid
flowchart LR
  A["12 个头的相对位置偏置"] --> B["本地缓冲区按 4 B 间隔写入"]
  B --> C["旧 softmax 每隔 48 B 读取"]
  C --> D["注意力概率偏离 FP32"]
  B --> E["M128 按 4 B 间隔读取"]
```

原包装器 12 次调用 `triton_unk__6`，融合了 QK 缩放、相对位置偏置、掩码和 softmax。头数为 12，同一头在全局偏置张量中的相邻键相隔 12 个 float，即 48 B。转入本地缓冲区后，同一头的数据已紧凑排列。原 LLVM 的写入地址从 0、4、8 B 依次递增，读取两个相邻值却用 0、48 B，一对读完再推进 96 B。原模型实际选中的配置为 `XBLOCK=8, num_warps=4, num_stages=1`，其 5,200 B 可执行指令与 PatentSBERTa 已归因的 M128 故障逐字节一致。[原包装器](../../work/2026-11-30/paraphrase-mpnet/original/cbqei6faxt2sgchqh4btxmq2wdlesnfrglnh7jpjptnudoqtnvci.py#L571) · [本模型 LLVM 的写地址](../../work/2026-11-30/paraphrase-mpnet/original/softmax.llir#L85) · [读地址](../../work/2026-11-30/paraphrase-mpnet/original/softmax.llir#L522) · [可执行指令与镜像核对](../../work/2026-11-30/paraphrase-mpnet/original/softmax-ir.json) · [旧问题及机器码对照](F06-P800新增6个失败用例定位-20261130-0205.md)

### ELF 中的偏置读取指令

将反汇编逐条与本模型实际选中内核的 ELF 可执行段比对，旧版 5,200 B、完整 M128 版 5,172 B 全部吻合。下列 PC 均为可执行段内的字节偏移，对应融合 softmax 中一次处理两个 key 的循环。[旧版 ELF](../../work/2026-11-30/paraphrase-mpnet/original/softmax.elf) · [M128 ELF](../../work/2026-11-30/paraphrase-mpnet/m128-archived/softmax.elf)

| 路径 | 相邻两个偏置的本地读地址 | 下一对偏置 |
|---|---|---|
| 原批次 | `0x0e00` 从 `0(r9)` 读一个 FP32，`0x0e04` 的机器字节 `63 89 64 00` 解码为 `loadli.w r18, 48(r9)` | `0x0e08` 执行 `addli r9, r9, 96` |
| 完整 M128 | `0x0ddc` 设置 `r9 = r2 + 4`，`0x0e10/0x0e14` 给两基址加相同偏移，`0x0e24/0x0e28` 分别从这两个地址读一个 FP32 | `0x0e18` 将下一对的偏移增加 8 B |

按本地槽位换算，旧循环第一次读槽 0、12，而同一对偏置写在槽 0、1。读出的值随后经 `add.f.rn` 加入缩放后的 QK，错误已发生在 softmax 取指数之前。完整 M128 的两条读指令与写入槽位对齐。[旧版机器码](../../work/2026-11-30/f06-failures-0205/f6fabe/m128-same-ttir/machine-before.txt#L893) · [M128 机器码](../../work/2026-11-30/f06-failures-0205/f6fabe/m128-same-ttir/machine-after.txt#L884) · [本模型原汇编](../../work/2026-11-30/paraphrase-mpnet/original/softmax.asm#L1349) · [本模型修复后汇编](../../work/2026-11-30/paraphrase-mpnet/m128-archived/softmax.asm#L1351)

## 换卡与配置

原主机 `152.136.33.169` 的物理卡 4 后续原生自检在分配阶段超时，退出码为 124。复测选用 `43.179.154.78` 物理卡 5。重放固定原批次的四种矩阵乘选型及三项逐点或归约配置，独立 FP32 判定和公开输出保持原协议。另一次用 M128 重新自动选型的尝试生成了 104 个 GEMM 候选镜像，之后超过八分钟没有产生新镜像，尚未运行到 softmax 即人工结束。该次没有精度或性能结果。[原卡自检](../../review-local/f06-all-models-20261119/health-history/receipts/152.136.33.169/health-card4-1796006977072741332.json) · [原批次选型](../../work/2026-11-30/paraphrase-mpnet/original/original-choices.json) · [重新选型观察](../../work/2026-11-30/paraphrase-mpnet/m128/retune-observations.jsonl) · [结束记录](../../work/2026-11-30/paraphrase-mpnet/m128/stopped-retune-final.json)

## M128 整模复测

在 5 号卡上用 M128 编译原批次的内核配置，12 次 softmax 对应的机器码均来自同一个内核。它的 5,172 B 可执行指令与已验证的修复版逐字节一致。独立 FP32 对照下，**0/7,680 项超差**，最大绝对误差为 **4.47034836 × 10⁻⁷**。选型重放日志覆盖原批次的全部四种 GEMM 配置。[整模回执](../../work/2026-11-30/paraphrase-mpnet/m128-archived/status.json) · [验证摘要](../../work/2026-11-30/paraphrase-mpnet/verification.json) · [M128 编译结果](../../work/2026-11-30/paraphrase-mpnet/m128-archived/softmax-ir.json)

| 原配置重放，预热 3 次后计时 10 次 | 平均端到端耗时 |
|---|---:|
| eager | 16.43 ms |
| F06 加 M128 | 1,167.07 ms |

按 eager 耗时除以 F06 耗时，加速比为 **0.01408×**。10 次 F06 计时在 1,166.55 至 1,169.43 ms 之间。这个数字仅对应上述原配置重放。耗时集中的算子还需要单独测量。[逐次热测记录](../../work/2026-11-30/paraphrase-mpnet/m128-archived/status.json)

## 旧编译器的单算子对照

在同一张 5 号卡、同一份已编译的图上，先运行旧 softmax，再只替换它的 12 次输出。逐次保留实际 QK、相对位置偏置、掩码和输出缓冲区步幅，在 CPU 上用 FP32 重算缩放、加偏置和掩码后的 softmax。最终嵌入沿用原批次的独立 FP32 整模型验收。[探针实现](../../work/2026-11-30/paraphrase-mpnet/softmax_probe.py) · [逐次输入、镜像和输出记录](../../work/2026-11-30/paraphrase-mpnet/softmax-pinned/root-cause.jsonl)

| P800 路径 | 对照位置 | 超差数 / 总数 | 最大有限绝对误差 |
|---|---|---:|---:|
| 旧编译器，原 softmax | 第一层概率，对同输入 CPU FP32 | 144,380 / 389,880 | 0.999997 |
| 旧编译器，原 softmax | 最终嵌入，对独立 FP32 | 7,650 / 7,680 | 0.442057 |
| 旧编译器，仅替换 12 次 softmax 输出 | 最终嵌入，对独立 FP32 | 0 / 7,680 | 4.35859 × 10⁻⁷ |
| M128，执行编译生成的 softmax | 最终嵌入，对独立 FP32 | 0 / 7,680 | 4.47035 × 10⁻⁷ |

第一层 QK 和偏置都为有限值，掩码值只有 0 和 1，旧概率在首个坐标 `[0,0,0,0]` 即超差。5 号卡复现为有限值偏差，原卡报告 NaN 差值。两张卡的故障 softmax 使用相同机器码。这与错误步幅读到未按该布局写入的位置一致；每次运行读到的具体内容没有取证。诊断进程在替换对照通过后恢复旧路径，最终退出 1。修复通过的回执来自另一个独立进程，退出 0。[同卡对照与指令指纹](../../work/2026-11-30/paraphrase-mpnet/verification.json) · [旧路径回执](../../work/2026-11-30/paraphrase-mpnet/softmax-pinned/status.json) · [M128 退出记录](../../work/2026-11-30/paraphrase-mpnet/m128-archived/exit.json)

## 编译器源码与步幅传播

在原模型选中的同一份 TTIR 上，逐个运行 `CreateGM2LM`、`OffsetAnalysis`、`Legalize`，记录偏置对应的搬运和本地读取。表中单位是 FP32 元素，`未推导` 对应属性的初值 `INT32_MIN`，两列数字依次表示 `gm2lm.fixedStride` 和 `load.stride`。

| 偏置所在的阶段 | 原批次编译器 | 仅有行切片修复的版本 | 完整 M128 |
|---|---|---|---|
| 创建 GM→LM 搬运及其本地读取 | 未推导 / 1 | 未推导 / 1 | 未推导 / 1 |
| 分析全局地址偏移后 | 12 / 12 | 12 / 12 | 12 / 12 |
| 布局合法化后 | 12 / 12 | 12 / 12 | 1 / 1 |

三个版本的输入 TTIR 完全相同。原版与仅有行切片修复的版本生成同一故障镜像 `4b8c00cb…`。完整 M128 生成 `c3b930f3…`，与该模型在整模验收时实际选中的修复镜像逐字节相同。[原版逐阶段 IR](../../work/2026-11-30/paraphrase-mpnet/stride-coverage/old-passes.json) · [仅行切片修复](../../work/2026-11-30/paraphrase-mpnet/stride-coverage/row_only-passes.json) · [完整 M128](../../work/2026-11-30/paraphrase-mpnet/stride-coverage/m128-passes.json) · [M128 构建清单](../../work/2026-11-29/f06-masked-pool-l2/packed-load-fix/build.json)

1. **首次误传发生在 `OffsetAnalysis::runOnOperation`。** 处理 `GM2LMOp` 时，`getOffsetState(gm2lmOp)` 从源指针推导出固定步幅。随后代码取紧随搬运的 `LoadOp`，使它的指针指向搬运结果，再执行 `loadOp->setAttr("stride", builder.getSI32IntegerAttr(opFixedStride))`。这一步将同一个 12 赋给了本地读。[推导源地址步幅](../../work/2026-11-20/issue-root-cause-audit/current-snapshot/source/third_party/xpu/lib/Dialect/TritonXPU/Transforms/OffsetAnalysis.cpp#L1450) · [本地读指针及步幅赋值](../../work/2026-11-20/issue-root-cause-audit/current-snapshot/source/third_party/xpu/lib/Dialect/TritonXPU/Transforms/OffsetAnalysis.cpp#L1488)
2. **写端与读端随后采用了不同的布局。** 布局缓冲区为第 `i` 个逻辑元素生成本地地址 `lmBuf+i`。精确布尔掩码 DMA 按 `gmPtrs[i]` 取值，写到相应的 `lmPtrs[i]`。旧读端取出 `op.getStride()`，为标量生成 `elemIdx * stride` 的本地 GEP。在这条路径上，第二个 FP32 值写到 +4 B、读自 +48 B。[本地槽位分配](../../third_party/xpu/lib/Conversion/TritonXPUToLLVM/LoadStoreOpToLLVM.cpp#L3366) · [原批次布尔掩码搬运](../../review-local/f06-all-models-20261119/layernorm-vector-fix-20261124/compiler/LoadStoreOpToLLVM.cpp#L3001) · [原批次标量读取](../../review-local/f06-all-models-20261119/layernorm-vector-fix-20261124/compiler/LoadStoreOpToLLVM.cpp#L2551)
3. **完整 M128 在 `Legalize` 阶段纠正本地布局。** 对 `len` 元素类型为 `i1` 的 `GM2LMOp`，它将搬运属性置为 `fixedStride=1, offsetState=Unknown, SVOpt=false`。对直接以搬运结果为指针的 `LoadOp`，置为 `stride=1, isDiscrete=false, SVOpt=false`。原始全局指针表达式仍含 `12 × key`，因此搬运仍能从正确的全局位置取数。此处理在向量化、分配和循环展开前完成，条件与头数无关。[当前共用的布局规则](../../third_party/xpu/lib/Dialect/TritonXPU/Transforms/PredicateDMALayout.h#L12) · [实际链接的 Legalize 源码](../../work/2026-11-20/issue-root-cause-audit/exact-mask-dense-layout-control/Legalize.cpp#L1516)

```mermaid
flowchart LR
    A["全局源地址<br/>同一头相邻 key 跨 12 个元素"] --> B["OffsetAnalysis<br/>gm2lm = 12，load = 12"]
    B --> C["原版 Legalize 保留 12<br/>标量 LM 读跨 48 B"]
    B --> D["M128 识别 i1 掩码搬运<br/>直接 LM 读改为 1"]
    D --> E["GM 源仍跨 48 B<br/>本地写与读均跨 4 B"]
```

## 其他头数和非连续布局的设备回归

使用 43.179.154.78 的 P800 物理卡 5，SDK 5.41.0.0。用原 softmax 的 TTIR 和编译选项分别编译旧版与 M128，构造有区分度的合成 QK、偏置和掩码。两版每例输入相同，各例都在 CPU 上按逻辑布局独立计算 PyTorch FP32 softmax，逐项采用 `atol=rtol=0.0003`。覆盖输入步幅、基址偏移和 key 重排，并检查输出行尾填充与缓冲区尾部的哨兵。12 头原布局的 TTIR 和新旧设备镜像分别与此前整模捕获逐字节一致。[测试构造](../../work/2026-11-30/paraphrase-mpnet/stride-coverage/layouts.py) · [独立参考与设备执行](../../work/2026-11-30/paraphrase-mpnet/stride-coverage/check.py) · [逐例结果与原始回执索引](../../work/2026-11-30/paraphrase-mpnet/stride-coverage/verified.json)

| 布局 | 用例数 | 原版通过 | M128 通过 |
|---|---:|---:|---:|
| 交错头 | 10 | 3 | 10 |
| 行填充、头间留空、非零基址 | 4 | 3 | 4 |
| 头主序、转置、逆序、头广播、带掩码空洞的 key 广播、key 置换 | 6 | 4 | 6 |
| 运行时传入 key 步幅 1、13、35 | 3 | 3 | 3 |
| 偏置读取无掩码的对照，含填充与 key 置换 | 3 | 3 | 3 |

10 种头数为 1、2、3、4、7、8、12、16、24、32。旧版共 10 个用例失败，完整 M128 **26/26 通过，7,992,410 个概率值全部合格，最大绝对差 1.78814 × 10⁻⁷**，输出哨兵完好。23 个用例的偏置搬运带逐元素布尔谓词，M128 最终 IR 中的直接本地读步幅均为 1。运行时步幅 1、13、35 三例复用了同一份已发射指令。这里的计数按算子用例和概率值统计，原模型的最终嵌入仍是 7,680 项。[逐例 IR 属性、镜像及误差](../../work/2026-11-30/paraphrase-mpnet/stride-coverage/verified.json)

旧编译器在交错的 24、32 头上也通过。虽然这两例的中间 IR 仍保留步幅 24、32，标量 lowering 的容量检查会将实际使用的步幅回退到 1，本地相邻读取在 LLVM 中相隔 4 B。交错 12、16 头的同一处指令分别跨 48、64 B，均实测失败。仅选大头数做回归会漏掉本次错误。[原编译器的容量判断](../../review-local/f06-all-models-20261119/layernorm-vector-fix-20261124/compiler/LoadStoreOpToLLVM.cpp#L2298) · [四种头数的实际 LLVM 地址](../../work/2026-11-30/paraphrase-mpnet/stride-coverage/old-llvm-addresses.json)

**覆盖边界。** 修复依赖“带精确布尔谓词的 GM→LM 搬运产生紧凑本地值”这一条件。3 个无掩码对照走其他搬运逻辑，均通过；其中常规交错和填充布局在 IR 中各自保留步幅 8、19。另将原 12 头 TTIR 打开 `is_use_mask_zero` 做离线编译，生成的 `GM2LMMaskOp` 在 `Legalize` 后仍为 12 / 12。该卡对应设备节点报告 `mask dma len zero 0`，此可选分支只核对了源码和 IR，尚无设备数值结论。不同搬运方式的本地布局需要按各自的写入端验证。[可选分支的逐阶段 IR](../../work/2026-11-30/paraphrase-mpnet/stride-coverage/m128-mask-zero-passes.json) · [设备节点配置回执](../../work/2026-11-30/paraphrase-mpnet/stride-coverage/mask-zero-prerequisite.json)
