# [Tutorial] Center LayerNorm rows before the FP32 mean reduction

**源码修复**。取每行首元素为中心，只累加有效列相对于中心的差值；在同一相对坐标下计算方差和归一化，在写出均值时加回中心。

## 问题与修复

```mermaid
flowchart LR
    A["高公共偏置与小幅波动"] --> B["先减去行首共同偏置"] --> C["用小残差求均值、方差和输出"]
```

[查看独立矢量图](pr.svg)

TTIR 的均值路径直接对带约 1000 公共偏置的 FP32 值求和，再从每个元素减去该均值。残差与偏置量级悬殊。 [对应 Issue](ISSUE.md) · [补丁](fix.patch)

## 改动位置

- `python/tutorials/05-layer-norm.py`

## P800 前后对照

| 同一输入和脚本 | 观测结果 |
|---|---|
| 官方基线 | 无仿射超差 191 个，最大均值误差 3.55482e-4 |
| 应用补丁 | 超差 0 个，最大均值误差 3.07560e-5。带仿射前后均通过 |

基线与修改后分别启动进程并使用新缓存，输入、断言及 repro.py 字节保持一致。

对基线和打过补丁的官方教程分别提取前向内核，然后使用同一份脚本。

```bash
python extract_forward.py "$FLAGTREE_SRC/python/tutorials/05-layer-norm.py"
export TRITON_CACHE_DIR="$(mktemp -d)"
python repro.py
``` [复现脚本](repro.py) · [基线](evidence/before.json) · [修改后](evidence/after.json) · [修改后终端输出](evidence/after.stdout.txt)


## 最小修改核对

实现 +6/−6。同一组 64×1024 输入、相同 FP64 参考与容差下，偏置 65536 时，仅还原方差计算就有 3,603/65,536 个元素超差，仅还原输出计算则有 65,536 个超差。完整补丁三组偏置均为 0 个超差。修改仅涉及教程的前向函数。 [边界脚本](evidence/minimality/edge.py) · [还原方差](evidence/minimality/edge-omit-variance.json) · [还原输出](evidence/minimality/edge-omit-output.json) · [最终版](evidence/minimality/edge-full.json)

## 验证范围

相同输入种子、输出容差和 CPU FP64 参考。验证针对教程前向，不包含反向与其他归一化实现。 2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

在官方基线的独立工作树根目录，用 `git apply --check /path/to/fix.patch` 可检查补丁。
