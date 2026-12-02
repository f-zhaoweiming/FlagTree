# [KL3 performance] FP32 vector sigmoid is slower than Torch eager on 4M elements

2048×2048 个 FP32 元素、每块 8192 个，禁用 SDNN。预热后交错执行 16 组同输入的 Triton sigmoid 和 torch.sigmoid，以设备事件计时。

## 预期结果

两条路径应给出相同数值。性能目标是缩小独立 sigmoid 相对同设备 eager 的差距，绝对时延取决于设备负载。

## P800 实际结果

本轮设备中位数为 107.80 µs 和 69.62 µs，最大绝对差为 0。

## 问题如何发生

```mermaid
flowchart LR
    A["显式 FP32 sigmoid 表达式"] --> B["TTXIR 选择 vsigmoidf，LLVM 出现逐 lane 运算"] --> C["设备中位数 107.80 对 69.62 µs"]
```

[查看独立矢量图](issue.svg)

TTXIR 已识别为 triton_xpu.vsigmoidf。LLVM 中可见拆分为多次 exp2f 和浮点除法。两条实现的总时延已经测出，各条指令的独立耗时仍待测量。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/third_party/xpu/device/trigonometric.xpu#L1267)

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
sigmoid.ttxir:40  %22 = triton_xpu.vsigmoidf %21, : tensor<512xvector<16xf32>, #cluster2>
sigmoid.ll:324  %52 = call float @llvm.xpu.exp2f(float %48)
sigmoid.ll:325  %53 = call float @llvm.xpu.exp2f(float %49)
sigmoid.ll:326  %54 = call float @llvm.xpu.exp2f(float %50)
```

可读 IR 来自同一官方提交的诊断构建。Release 复测记录另附。 [sigmoid.ttxir](evidence/sigmoid.ttxir) · [sigmoid.ll](evidence/sigmoid.ll) · [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

## 补充对照

整条路径的性能差距已重现。现有证据尚不足以把时差分配到某条指令，也缺少同输入验证过的提速实现。
