# [KL3 pipeline] Three stages produce the wrong pointer address space for a 32-byte tile per core

FP32 64×256 归约，将每核 tile 宽度设为 32/64 字节，各测试一、二、三阶段，保持输入和参考值相同。

## 预期结果

六种配置都应成功编译，并让 64 行结果逐项等于 CPU 参考。

## P800 实际结果

仅 32 字节、三阶段失败，packLLElements 报 expected !llvm.ptr<2> but got !llvm.ptr。另五组均正确。

## 问题如何发生

```mermaid
flowchart LR
    A["32 字节每核、三阶段流水"] --> B["共享槽基址为 ptr2，GEP 产生 ptr0"] --> C["XPU→LLVM 打包时拒绝指针类型"]
```

[查看独立矢量图](issue.svg)

轮转流水槽的实际基址位于共享地址空间 2，后备 GEP 用硬编码的地址空间 0 构造结果类型。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/third_party/xpu/lib/Conversion/TritonXPUToLLVM/LoadStoreOpToLLVM.cpp#L4859)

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
pre-LLVM.mlir:49  %row_6 = ttg.local_alloc {allocation.offset = 16384 : i32, xpu.tile_layout = #cluster1} : () -> !ttg.memdesc<64x8xf32, #shared, #smem, mutable>
pre-LLVM.mlir:50  %row_7 = ttg.local_alloc {xpu.tile_layout = #cluster1} : () -> !ttg.memdesc<64x8xf32, #shared, #triton_xpu.smem, mutable>
pre-LLVM.mlir:51  %row_8 = ttg.local_alloc {allocation.offset = 16640 : i32, xpu.tile_layout = #cluster1} : () -> !ttg.memdesc<64x8xf32, #shared, #smem, mutable>
pack-error.txt:12  invalid element type in packLLElements. Expected '!llvm.ptr<2>' but got '!llvm.ptr'
```

可读 IR 来自同一官方提交的诊断构建。Release 复测记录另附。 [pre-LLVM.mlir](evidence/pre-LLVM.mlir) · [pack-error.txt](evidence/pack-error.txt) · [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)
