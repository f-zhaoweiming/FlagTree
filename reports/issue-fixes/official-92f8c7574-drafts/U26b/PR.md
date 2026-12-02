# [XPU docs] Avoid masked LM loads for zero-contribution reduction tails

**绕行文档**。在归约指南的 masked load 条目中改正失败原因。已有的末块清零说明适用于无效项贡献零、读取地址均位于已分配 LM tile 内的求和。

## 问题与修复

```mermaid
flowchart LR
    A["对 LM 指针执行 masked load"] --> B["短尾 DMA 写入前清零整个 LM tile"] --> C["在已分配区域无 mask 读取并求和"]
```

[查看独立矢量图](pr.svg)

pass 为局部指针和 load 结果设置 cluster 布局，mask 与 other 沿用原布局。检查布局成功后还需要验证 mask 真正参与了计算。 [对应 Issue](ISSUE.md) · [补丁](fix.patch)

## 改动位置

- `third_party/xpu/docs/xpu3/how_to_write_kernel_skills/how_to_write_reduce/references/reduce_envelope.md`

## P800 前后对照

| 同一输入和脚本 | 观测结果 |
|---|---|
| 原写法 | 两种精度的 masked load 在短块和整块共四次布局校验失败 |
| 指南中的写法 | 相同脚本中清零后无 mask 读取，BF16/FP16 在 1063 和 2048 列上各 64 行都正确 |

两种写法在同一官方运行时、同一输入、同一份脚本中对照。文档补丁记录可复用的写法。 [复现脚本](repro.py) · [两种写法的实测](evidence/before.json) · [终端输出](evidence/before.stdout.txt)

仅补齐 mask 和 other 布局的候选可以编译。使用不发生正负抵消的输入后，短尾 BF16 与 FP16 各错 64/64 行，首行实得 6140、期望 3185。完整块正确，说明还需验证掩码在后续降层中是否生效。[候选补丁](candidate.patch) · [候选逐项结果](evidence/candidate.json)

## 最小修改核对

文档 +1/−1。官方归约指南已说明 masked load 失败并给出清零绕行。只修正表格中对失败原因的归因，指出 mask 和 other 保留旧布局。校验器诊断与 pass 的操作数类型可以直接核对。 [失败操作数](evidence/masked-load-pass.mlir) · [设备对照](evidence/before.json)

## 验证范围

清零绕行依赖完整安全的 LM 分配，不能用于一般掩码及非零 other。对仅补布局的候选另有实卡负对照。 2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

在官方基线的独立工作树根目录，用 `git apply --check /path/to/fix.patch` 可检查补丁。
