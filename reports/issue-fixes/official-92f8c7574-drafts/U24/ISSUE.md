# [KL3 performance] Public FP32 libdevice.exp2 selects an expensive SiLU path

同一份 4,194,304 元素的 FP32 SiLU 输入与同一分块，按 ABBA 顺序交替测试 libdevice.exp2(-x·log₂e) 和 tl.exp(-x)。

## 预期结果

两种写法应满足 SiLU 精度要求，并能识别适合此输入与硬件的高效路径。

## P800 实际结果

公开 exp2 路径两轮为 15.577 和 15.576 ms，内建表达式为 0.150 和 0.147 ms。两路相对 Torch 的最大绝对差分别是 4.77e-7 和 0。

## 问题如何发生

```mermaid
flowchart LR
    A["FP32 SiLU 写为公开 exp2"] --> B["进入 double 中间值和 32 项查表"] --> C["约 15.58 ms 对 0.15 ms"]
```

[查看独立矢量图](issue.svg)

公开 exp2 的 LLVM 显示 float 延伸到 double、32 项 i64 查表和再截回 float。结果定位到该库路径，计时包含整个 SiLU 内核。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/third_party/xpu/device/trigonometric.xpu#L1509)

## 最小复现

在 XPU 运行环境中，从本条附件目录执行。设备号按可用 P800 调整。

```bash
export CUDA_VISIBLE_DEVICES=0 XPU_VISIBLE_DEVICES=0 TRITON_XPU_DEVICE=0
export TRITON_CACHE_DIR="$(mktemp -d)"
python repro.py
```

 [独立复现脚本](repro.py)

## 关键中间产物

```text
libdevice-exp2.ll:6  @__const._ZN3xpu5exp2fEf.T = private unnamed_addr addrspace(1) constant [32 x i64] […]
libdevice-exp2.ll:46  %conv1.i = fpext float %30 to double
libdevice-exp2.ll:88  %conv30.i = fptrunc double %mul29.i to float
```

可读 IR 来自同一官方提交的诊断构建。Release 复测记录另附。 [libdevice-exp2.ll](evidence/libdevice-exp2.ll) · [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)
