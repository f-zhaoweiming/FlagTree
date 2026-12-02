# [XPU DMA] Zero-padded descriptor leaves stale local elements after a short copy

64 行、1063 逻辑列、物理行距 1088，重复使用宽 1024 的 LM 缓冲。分别测试 BF16/FP16，另设逻辑宽 2048 的完整块对照。

## 预期结果

padding="zero" 的短尾对整块 sum 应等价于有效元素求和。首行期望 3185。

## P800 实际结果

短尾两种精度均错 64/64 行，首行为 6140；完整块均正确。只在末块 DMA 前清零即恢复为 3185，两种精度均错 0 行。

## 问题如何发生

```mermaid
flowchart LR
    A["复用 LM 后拷贝 39 元素短尾"] --> B["DMA 仅覆盖 78 字节"] --> C["整块归约读入 1970 字节旧值"]
```

[查看独立矢量图](issue.svg)

末块 39 个有效元素只复制 78 字节，后续读取完整的 2048 字节；余下 1970 字节仍是前一块的值。历史 600×40999 在该官方版本的测试中报设备 719，未得到逐行计数。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/third_party/xpu/lib/Conversion/TritonXPUToLLVM/LoadStoreOpToLLVM.cpp#L4278)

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
short-tail.ll:82  %70 = call i32 @llvm.smax.i32(i32 %69, i32 0)
short-tail.ll:83  %71 = call i32 @llvm.umin.i32(i32 %70, i32 1024)
short-tail.ll:88  call void @llvm.xpu.gm2lm_v3(ptr nonnull %27, ptr addrspace(1) %73, i32 0, i32 %75)
short-tail.ll:90  %76 = load <32 x half>, ptr %27, align 64
short-tail.ll:91  %77 = load <32 x half>, ptr %32, align 64
```

可读 IR 来自同一官方提交的诊断构建。Release 复测记录另附。 [short-tail.ll](evidence/short-tail.ll) · [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

## 补充对照

历史形状 600×40999 在该提交的独立重放中先报设备 719，本次可比较的逐行结果来自 64×1063 和 64×2048。[历史形状实测](evidence/historical-shape.json)
