# Granite、Naver 和 Jina-ColBERT 的 P800 失败归因

以下记录基于 2026-11-29 的 routes1 FP32 批次。三个模型分别停在设备计算、AOT 图捕获和发布者参考前向。[五模型复测清单](../../work/2026-11-29/f06-749-routes1/failure-retests/five-model-retest.json)

整模型数值误差按候选输出与独立 FP32 模型的冻结输出 `reference_public_output` 逐元素计算。本批次的界限为 `|候选值 − FP32 参考值| ≤ 0.0003 + 0.0003 × |FP32 参考值|`。运行器另用 `native_public_output` 核对公开输出结构。[FP32 参考的生成](../../review-local/f06-all-models-20261119/results/7f5be735d0dba35803cf-float32-1795950221223810645/model_probe.py) · [数值校验器](../../review-local/f06-all-models-20261119/results/7f5be735d0dba35803cf-float32-1795950221223810645/reranker_boundary.py)

```mermaid
flowchart LR
    G["Granite · 已执行设备内核"] --> A["LayerNorm 最后的 γ×u+β"] --> R["后 32 列的舍入顺序不同"]
    N["Naver · 正在捕获注意力图"] --> F["FunctionalTensor 未命中厂商类型检查"] --> P["查询投影读取 data_ptr() 失败"]
    J["Jina-ColBERT · 正在计算 FP32 参考值"] --> C["发布者选择 FlashSelfAttention"] --> D["QKV 的 FP32 dtype 触发断言"]
```

## Granite 的差异落在仿射变换

[原 Issue](F06-P800当前批次失败模型定位-20261129.md) 记录了 COO 校验修复后的首个精度问题。公开输出 `[27,10278]` 在编译路径为 0.2383562922，FP32 参考值为 0.2390221655。两条路径都选中短批次第 10 行的有效 token 12。在编译隐藏状态上用 FP64 重做词表投影、在 CPU 重做池化，都会保留这次偏差。诊断取的是这条短图的行号 942（从 0 起算）。[投影与池化对照](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-trace/root-cause.jsonl)

短图将 `32 × 93` 个 token 展成 2,976 行，隐藏维 384，`eps=1e-12`。6 个编码层各调用两次同一 `triton_tem__3`，每次读取两个 FP32 残差输入，启用仿射，只返回归一化结果。运行时读出的 xpubin SHA-256 为 `494cb0b7daeb5f967a7ed9e312917be03840a1945f12b1101fb5712a8bab24d3`，与原失败短图一致。将编译器输出的汇编重新组装后，172 字节入口和 19,728 字节 `kl3_model_layernorm` 的代码段均与原 ELF 逐字节相符。[生成的调用包装器](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/csed2erdezcfbx2r6rva6xxpgumbfcmk3jxjguv6ou4kra73adui.py) · [指令偏移与原始字节](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/granite-linked-instructions.json)

令 `u=(a+b−mean)×rstd`，列号自 0 起算。下表给出宽度 384 的实测路径。偏移分别相对于融合函数代码段和厂商发射的机器码，单位为字节。

| 实现 | 每 64 列中的第 0–31 列 | 每 64 列中的第 32–63 列 |
|---|---|---|
| routes1 融合实现 | `vmac.f.mz.rn`，对 `u×γ+β` 舍入一次 | 同一对 16 路 `vmac` 随 32 列循环重复。指令可见于 `0x4c58`、`0x4c5c`。 |
| P800 厂商 FP32 实现 | `vmac`，如 `0x10d0`、`0x10dc` | `vmul`（`0x10d8`、`0x10e4`）先舍入乘积，`vadd`（`0x10e8`、`0x10f0`）再加 β 并舍入。 |

厂商核为 `layer_norm_fwd<float,float>`。从同模型原生对照的实际发射目录取出的 11,920 字节代码与反汇编归档的 SHA-256 完全相同。[原生发射与代码字节](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/granite-native-affine-instructions.json)

每次调用分别取目标行和该次误差最大的行，共 24 行、9,216 个 FP32 值。两条路径的残差和一致，重放融合统计所得的 24 个均值、24 个逆标准差分别与原生算子导出的统计量逐位相等。全列使用单次舍入重现融合输出 9,216/9,216。按上表交替使用两种舍入重现原生输出 9,216/9,216。两组结果有 557 个值位型不同。12 次调用各自与同输入原生算子的最大绝对差均不超过 4.77×10⁻⁷，每次单独比较都在原容差内。[逐位重放及原生统计](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/granite-row-replay.json) · [重放程序](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/replay_rows.py)

逐层定位另外以同输入的原始子图前向为对照。仅将第 1 次融合调用换为同输入的原生残差加 LayerNorm，原失败坐标的有符号误差从 −6.65873×10⁻⁴ 变为 +6.82771×10⁻⁵，整个子图仍有 1 项超差。逐个替换其余 11 次调用也都未使整个子图通过。12 次一起替换，子图超差归零，最大绝对差 1.19×10⁻⁷。微小的仿射舍入差异沿编码层与词表投影传播，最终跨过了公开输出门槛。[逐调用实机对照](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-isa-layers/root-cause.jsonl)

保留融合内核，独立诊断 wheel 仅修改 FP32、宽度 384、带仿射且单输出的残差 LayerNorm。它令每 64 列中的后 32 列分别执行乘、加。新短图的机器码中，宽度分支命中 384 后，偏移 `0x5180` 的 `vmul` 结果由 `0x5184` 的 `vadd` 使用。两次运行的权重清单、64 条输入摘要、FP32 和编译设置一致。完整模型 3,216,960 项全部通过，相对独立 FP32 参考的最大绝对误差从 6.65873×10⁻⁴ 降至 1.19209×10⁻⁷，超差 1 → 0。该结果对应独立诊断包 `7110c9c5…`。[整模型结果](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-isa-affine-control/status.json) · [包内差异与配置核验](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/affine-control/comparison.json) · [修正后的指令字节](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/affine-control/short-graph/linked-instructions.json)

## Naver 的厂商 Linear 漏判 AOT 的外层张量

修复两种索引写入和视觉末层归一化的输出步幅后，原批次的 16 张图和 16 条文本进入 ModernVBERT 的 SigLIP 视觉池化头。FX 节点是 `multi_head_attention_forward(query,key,key,768,12,...)`，使用学习到的单个查询，K/V 共用同一张量。FX 图把查询沿批维复制 224 次。AOT 分析前向元数据及输入突变时，`_in_projection_packed` 首先调用查询投影 `linear(q,w_q,b_q)`，经 `torch_xmlir.nn.linear` 进入 Hydrax 的 `_should_fallback`。[原始 FX 图、失败栈与配置](../../work/2026-11-29/f06-749-routes1/failure-retests/naver-norm-canonical/status.json)

厂商代码先检查 `isinstance(t, FakeTensor)`，后面使用 `t.is_cuda and t.data_ptr() != 0` 选择执行路径。在原运行的 Torch 2.9.0+cu129 及 Hydrax 环境做了只改变外层类型的对照。普通 FakeTensor 命中前置检查。AOT 的 FunctionalTensor 包住完全相同的 FakeTensor 后，三项 `isinstance` 均为假，查询投影在厂商 `_linear.py:45` 复现与整模型相同的异常。相同的 FunctionalTensor 经过历史 M01 的显式 Linear 边界，能产生形状 `[1,224,768]`、dtype FP32 的查询输出元数据。该对照使用同版本厂商环境的元数据执行。[厂商检查源码与两种张量的对照](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/naver-fake-projection.json) · [最小复现](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/naver_functional_probe.py)

M01 已有面向 768 维、12 头视觉池化交叉注意力的投影改写，原批次的运行器按模型/修订决定安装范围，Naver 没有进入该分支。该次运行缓存中有 6 份设备 ELF。已生成的包装器可见早先的两种索引写入。失败栈位于 AOT 解释查询投影的阶段，该节点尚未生成可发射的设备代码。[M01 历史记录](../FlagTree问题修复索引.md#m01) · [原版安装条件](../../review-local/f06-all-models-20261119/results/7f5be735d0dba35803cf-float32-1795950221223810645/model_probe.py) · [当次编译缓存](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/naver-norm-canonical-cache.json)

随后在 P800 上使用同权重、同输入、同 FP32 配置，只增补 M01 视觉池化投影。运行记录显示恰好改写 1 处注意力，候选前向完成并进入公开稀疏输出比较，证实指针异常已经消失。新的失败是 COO 结构检查，其共用异常同时覆盖布局、dtype、形状、合并状态和索引，本次记录未区分具体字段。[M01 整模型对照与新失败栈](../../work/2026-11-29/f06-749-routes1/failure-retests/naver-vision-secondary/status.json)

原探针用 `native_public_output` 核对 COO 结构。两边均为 FP32、`torch.sparse_coo`、形状 `[16,50368]`，且 `is_coalesced=False`。候选有 16,261 个非零项，结构模板有 16,259 个。该次探针还把结构模板用于数值对照，正式精度数据以下方重测为准。[原探针记录](../../work/2026-11-29/f06-749-routes1/failure-retests/naver-coo-fields/root-cause.jsonl)

11 月 30 日，修正探针后在另一张 P800（152.136.33.169，物理卡 6）重放原权重、16 张图、16 条文本、FP32 及原编译配置。数值比较直接读取冻结的 `reference_public_output`，在原 COO 结构断言前完成。原批次 805,888 个数值对独立 FP32 参考逐项比较，2,705 项超差，最大绝对误差 0.0074740052。相对 FP32 参考，非零坐标缺 6 个、多 7 个。最大误差出现在 `[2,10692]`，候选值 0.09417915344，FP32 参考值 0.08670514822。本轮独立 FP32 参考和结构模板的稠密输出 SHA-256 相同。前次候选有 16,261 个非零项，本次有 16,260 个。两轮的候选输出也发生了变化。[独立 FP32 逐项复测](../../work/2026-11-29/f06-749-routes1/failure-retests/naver-coo-fp32-reference-152-6/root-cause.jsonl) · [实机探针接线与源码哈希](../../work/2026-11-29/f06-749-routes1/failure-retests/naver-coo-fp32-reference-152-6/reference-flow.json)

本次实际生成的池化核对 `[16,1165,50368]` 的 FP32 logits 应用掩码、ReLU 和 log1p，再沿 token 维取最大值。发布者编码器随后将稠密分数转为 COO。上述结果将当前失败定位到最终词表分数及其非零坐标，随后在同一张 P800 的原批次回放中，第 0 层视觉 Q 投影成为首个出现数值差异的算子。点积的 6 个 K=128 部分和按 FP32 相加，可以重建该 patch 全部 768 个候选通道。用独立 FP32 视觉连接器输出继续执行原文本路径，2,705 项超差降至零。[同卡逐算子、机器码及干预实验](F06-Naver-坐标10692与视觉投影精度-20261130.md) [池化核包装器](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/ccvt2vxxyclpgyqneqrn7iehqkw6kpmysrdax3ztrj5ymsf4jccb.py) · [实机编码器与稀疏转换](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/naver-pooling-source.json)

## Jina-ColBERT 的注意力选择漏掉了运行 dtype

[M46 的加载修复](../FlagTree问题修复索引.md#m46)覆盖发布者权重校验。原修订配置声明 `torch_dtype=bfloat16`、`use_flash_attn=true`。M46 的显式提升已将 295 个权重张量核验为 FP32。当次状态虽记录 Hugging Face 的 `attention_implementation=eager`，发布者在构造 mixer 时另行调用 `get_use_flash_attn`。它只查私有配置、`torch.cuda.is_available()` 和 `flash_attn` 包是否可发现。在 P800 的 CUDA 兼容接口上，实际选择了 `FlashSelfAttention`。[原配置](../../review-local/f06-all-models-20261119/models/jinaai__jina-colbert-v2/config.json) · [发布者分支选择](../../review-local/f06-all-models-20261119/dependency-models/code-92b051f3adfc01caf083/modeling_xlm_roberta.py) · [实际加载状态](../../work/2026-11-29/f06-749-routes1/failure-retests/jina-colbert/status.json)

QKV 由 FP32 投影产生，传入 `FlashSelfAttention.forward` 即在 `mha.py:102` 命中 dtype 断言，该处仅接受 FP16/BF16。该断言在定长、变长两个 FlashAttention 函数调用之前。本地引用的 `modeling_xlm_roberta.py`、`block.py`、`mha.py` 已逐份与实机缓存修订 `bd55a5ec…` 核对哈希。失败运行处于 `fp32_reference`，F06 审计 0 条，独立缓存 0 份 ELF、0 份 xpubin。[发布者的 QKV 断言](../../review-local/f06-all-models-20261119/dependency-models/code-92b051f3adfc01caf083/mha.py) · [实机调用栈](../../work/2026-11-29/f06-749-routes1/failure-retests/jina-colbert/run.log) · [源码哈希与独立缓存](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/jina-colbert-cache.json)

仅关闭私有开关，确认全部 24 层切换到发布者的 `SelfAttention`。对照运行缓存有 134 份 ELF。生成的包装器包含 48 处批量矩阵乘调用及 softmax 的源节点映射，运行日志也记录了厂商 batched GEMM 发射。同修订、同 64 条文本，完整 FP32 输出 `[64,196,128]` 共 1,605,632 项全部通过，相对独立 FP32 参考的最大绝对误差为 2.92435×10⁻⁵。由此可以将 FP32 路径的兼容问题定位在发布者构造 mixer 的决策处，调整该处的 dtype 选择即可保留已经验证的普通注意力路径。[普通注意力的生成代码记录](../../work/2026-11-29/f06-749-routes1/failure-retests/granite-naver-colbert-isa/colbert-native-attention-cache.json) · [完整 P800 对照](../../work/2026-11-29/f06-749-routes1/failure-retests/colbert-native-attention/status.json)

### Jina-ColBERT 正式加载器的遗漏

原运行先在 CPU 核验 `linear.weight` 时停止。M46 将发布者返回的模型提升到 FP32，并逐个核对 295 个检查点张量后，失败移到独立 FP32 参考前向。运行器调用 ColBERT 加载器时原先只传适配器、目录、模型标识和检查点清单，显式请求的 `a.dtype` 在这个接口丢失。发布者 `HF_ColBERT.from_pretrained` 又自行加载配置，随后在构造 `XLMRobertaEncoder` 和 24 个 mixer 时读取 `use_flash_attn`。编码器据此决定是否移除 padding，mixer 同时据此绑定注意力类。模型构造完才执行的 `.float()` 能改权重 dtype，已选定的注意力类和 padding 路径仍会继续使用。[旧运行器入口](../../review-local/f06-all-models-20261119/results/f7b793fb83c074b9f687-float32-1795951257587522807/model_probe.py#L884) · [发布者工厂](../../review-local/f06-all-models-20261119/answerai_publisher.py#L138) · [构造时选路](../../review-local/f06-all-models-20261119/dependency-models/code-92b051f3adfc01caf083/modeling_xlm_roberta.py#L182)

```mermaid
flowchart LR
    A["原配置声明 BF16、use_flash_attn=true"] --> B["发布者构造编码器和 24 个 mixer"]
    B --> C["权重提升到 FP32，已绑定 FlashSelfAttention"]
    C --> D["首层 FP32 QKV 在 dtype 断言停止"]
    E["正式入口显式传入 float32"] --> F["构造前关闭发布者私有 Flash 开关"]
    F --> G["编码器保留 padding，24 层使用 SelfAttention"]
```

M11 针对其他发布者入口设置 `attn_implementation` 或 SentenceTransformer 的 `config_kwargs`。Jina-ColBERT 经 ColBERT 私有类工厂加载，实机已记录 Hugging Face 配置为 `eager`；发布者的谓词只检查私有开关、CUDA 兼容接口及 FlashAttention 包。另行核对本加载器 6 个固定修订的配置指纹，仅此模型使用该自定义实现并开启私有开关。正式入口在这个模型的显式 FP32 模式下把选路放到构造前，保持发布者的权重加载、tokenizer、掩码、投影和逐 token 输出。回归覆盖发布者原谓词、模型构造生效时机、其他模型和其他 dtype 的选路。[正式加载器](../../review-local/f06-all-models-20261119/colbert_adapter.py#L79) · [6 个固定修订的配置](../../work/2026-11-30/jina-colbert-fp32-formal/loader-profiles.json) · [选路回归](../../work/2026-11-30/jina-colbert-fp32-formal/test_selection.py)

**2026-11-30 正式入口复测通过。** 在原故障卡 `43.179.154.78` 物理 5 号（PCI `0000:9c:00.0`）使用原 wheel `0.3.82+v51e.inductor64.epilogue3.routes1`、原 SDK、编译器、模型修订和超时预算。归档源包只有 `model_probe.py` 的加载调用与校验、`colbert_adapter.py` 两个文件变化。64 条文本的输入哈希和工作负载清单与 M46 后的失败运行、显式注意力对照均一致。最初的原批次在 CPU 加载阶段退出，当时尚未生成输入清单。

正式入口核验 295 个 FP32 权重，24 层均选择 `SelfAttention`。独立 FP32 前向的调度观测只出现 FP32 浮点张量。最终 `[64,196,128]` 共 **1,605,632 项，0 项超差**，最大绝对差 **2.9243528843 × 10⁻⁵**，与显式注意力对照的最大绝对误差相同。原协议状态 `passed`，退出码 0。生成包装器有 48 次 BMM，F06 与独立 FP32 的设备跟踪均记录同一厂商 batched GEMM 镜像 `816019b7`（4,520 B）各 48 次。选型过程中 4 个试编译变体因 uni_sram 或 L1D 用量超限被拒绝，最终选路完成全输出验证。[同卡复测与生成代码核对](../../work/2026-11-30/jina-colbert-fp32-formal/verification.json) · [原协议回执](../../work/2026-11-30/jina-colbert-fp32-formal/original/status.json)
