# [KL3 reduction] Non-last-axis reduction returns local slot sums on an 8×128 tile

将递增的 0…1023 排成 8×128 的 FP32 tile，经 DMA 搬到 LM。分别沿轴 1 和轴 0 求和，并对每个输出独立比较。

## 预期结果

轴 0 应按列跨 8 行相加，首列为 3584。轴 1 应按每行 128 个元素相加，首行为 8128。

## P800 实际结果

轴 0 的 128 列全部错误，首列为 56。全部输出逐一等于每组 16 个连续局部元素的奇、偶槽求和。轴 1 的 8 行也全部错误。

## 问题如何发生

```mermaid
flowchart LR
    A["同一局部 tile 对比两个归约轴"] --> B["轴 0 丢失跨行映射；局部向量对齐不足"] --> C["轴 0 错 128 列；轴 1 错 8 行"]
```

[查看独立矢量图](issue.svg)

轴 0 在 TTXIR 变为转置加末轴归约，最终 LLVM 按局部槽位累加。另一个可独立检验的问题是局部缓冲仅按 4 字节对齐，却以 64 字节对齐执行向量访问。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/third_party/xpu/lib/Dialect/TritonXPU/Transforms/TLECoreTiling.cpp#L412)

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
axis0.ttxir:44  %12 = tt.trans %9 {order = array<i32: 1, 0>} : tensor<8x128xf32, #cluster4> -> tensor<128x8xf32, #cluster5>
axis0.ttxir:45  %13 = "triton_xpu.reduce"(%12, %c0_i32) <{axis = 1 : i32, loopNum = 1 : i32}> ({
axis0.ll:78  %73 = fadd float %56, %58
axis0.ll:79  %74 = fadd float %57, %59
axis0.ll:92  store float %85, ptr addrspace(1) %36, align 4
axis1.ll:61  %47 = alloca [16 x float], align 4
axis1.ll:64  %48 = load <16 x float>, ptr %47, align 64
```

可读 IR 来自同一官方提交的诊断构建。Release 复测记录另附。 [axis0.ttxir](evidence/axis0.ttxir) · [axis0.ll](evidence/axis0.ll) · [axis1.ll](evidence/axis1.ll) · [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

## 补充对照

只改局部缓冲对齐，末轴恢复而轴 0 仍错 128/128 列，输出仍逐列等于错误的局部槽位和。首列 56 = 0+2+…+14，正确值 3584 = 0+128+…+896。[设备结果](evidence/after.json) · [对齐前 LLVM](evidence/axis1-baseline-llvm19.ll) · [对齐后 LLVM](evidence/axis1-compiled-llvm19.ll)
