# [XPU docs] Use the built-in natural exponential for FP32 SiLU on KL3

**绕行文档**。给出 FP32 SiLU 的自然指数写法，解释公开标量 exp2 产生的额外指令。实卡计时保存在这份 PR 的验证记录。

## 问题与修复

```mermaid
flowchart LR
    A["FP32 SiLU 写为公开 exp2"] --> B["直接表达 SiLU 所需的自然指数"] --> C["选取内建 tl.exp 路径"]
```

[查看独立矢量图](pr.svg)

公开 exp2 的 LLVM 显示 float 延伸到 double、32 项 i64 查表和再截回 float。结果定位到该库路径，计时包含整个 SiLU 内核。 [对应 Issue](ISSUE.md) · [补丁](fix.patch)

## 改动位置

- `third_party/xpu/docs/xpu3/silu-exp.md`

## P800 前后对照

| 同一输入和脚本 | 观测结果 |
|---|---|
| 原写法 | 公开 exp2 的两轮设备时间 15.577、15.576 ms |
| 指南中的写法 | 同一脚本、同一输入改用 tl.exp，设备时间 0.150、0.147 ms，最大绝对误差由 4.77e-7 变为 0 |

两种写法在同一官方运行时、同一输入、同一份脚本中对照。文档补丁记录可复用的写法。 [复现脚本](repro.py) · [两种写法的实测](evidence/before.json) · [终端输出](evidence/before.stdout.txt)


## 最小修改核对

文档 +5/−0。保留 SiLU 自然指数表达式、触发昂贵路径的 exp2 写法及对应代码生成差异。实卡时间和误差留在 PR 的验证记录，避免把一次测量作为通用性能保证。 [公开 exp2 的 LLVM](evidence/libdevice-exp2.ll) · [P800 计时](evidence/before.json)

## 验证范围

该改动指导 SiLU 调用者选择表达式。公开 exp2 本身的精度契约和其他调用点保持待评估。 2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

在官方基线的独立工作树根目录，用 `git apply --check /path/to/fix.patch` 可检查补丁。
