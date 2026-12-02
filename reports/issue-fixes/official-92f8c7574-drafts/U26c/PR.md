# [XPU docs] Initialize a reused LM tile before short zero-padded DMA

**绕行文档**。官方指南已有短块清零做法。这处勘误将它的保证限定为“短拷贝未写入的通道取零”，避免由此推断任意形状的归约都正确。

## 问题与修复

```mermaid
flowchart LR
    A["复用 LM 后拷贝 39 元素短尾"] --> B["仅在末块 DMA 前初始化 LM"] --> C["短尾的未覆盖字节贡献零"]
```

[查看独立矢量图](pr.svg)

末块 39 个有效元素只复制 78 字节，后续读取完整的 2048 字节；余下 1970 字节仍是前一块的值。历史 600×40999 在该官方版本的测试中报设备 719，未得到逐行计数。 [对应 Issue](ISSUE.md) · [补丁](fix.patch)

## 改动位置

- `third_party/xpu/docs/xpu3/how_to_write_kernel_skills/how_to_write_reduce/references/reduce_envelope.md`

## P800 前后对照

| 同一输入和脚本 | 观测结果 |
|---|---|
| 原写法 | BF16 和 FP16 的短尾各错 64/64 行，首行均为 6140 |
| 指南中的写法 | 同一脚本启用末块清零，两种精度均为 0/64 行错误，首行均为 3185；完整块前后均正确 |

两种写法在同一官方运行时、同一输入、同一份脚本中对照。文档补丁记录可复用的写法。 [复现脚本](repro.py) · [两种写法的实测](evidence/before.json) · [终端输出](evidence/before.stdout.txt)

历史形状 600×40999 在该提交的独立重放中先报设备 719，本次可比较的逐行结果来自 64×1063 和 64×2048。[历史形状实测](evidence/historical-shape.json)

## 最小修改核对

文档 +1/−1。将现有清零说明的保证限定在短拷贝未写入的通道。64×1063 的 BF16 与 FP16 均验证过这个效果。已有指南提及的 600×40999 在本次重放报 719，因此草稿不把它列作本次成功范围。 [逐行对照](evidence/before.json) · [历史形状重放](evidence/historical-shape.json)

## 验证范围

这份 PR 限定官方已有绕行说明的适用范围。历史 600×40999 在此版本的独立重放先报 719；本次能够比较数值的形状为 64×1063。 2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

在官方基线的独立工作树根目录，用 `git apply --check /path/to/fix.patch` 可检查补丁。
