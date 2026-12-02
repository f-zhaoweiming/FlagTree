# [XPU lowering] In-kernel tensor descriptors cannot lower for a pitched BF16 DMA copy

在内核中构造源/目标描述符，行距 144/160，以非零列偏移复制 15×128 个 BF16 元素。目标外围预填 −17。

## 预期结果

复制区逐位等于对应源切片，未覆盖的行和列仍为 −17。

## P800 实际结果

ConvertTritonXPUToLLVM 报 failed to legalize operation tt.make_tensor_descriptor，内核未发射。

## 问题如何发生

```mermaid
flowchart LR
    A["核内生成两个带行距的描述符"] --> B["DMA 降层保留 tt.make_tensor_descriptor"] --> C["LLVM 合法化失败"]
```

[查看独立矢量图](issue.svg)

最后一个 pass 输入中，DMA 已经另外携带基址以外的行距、范围和偏移，但核内构造描述符的操作仍缺少匹配的 LLVM 降层。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/third_party/xpu/lib/Conversion/TritonXPUToLLVM/TritonXPUToLLVM.cpp#L192)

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
descriptor-pass.mlir:33  %src = tt.make_tensor_descriptor %source, [%c16_i32, %c144_i32], [%c144_i64, %c1_i64] : <bf16>, <tensor<1x128xbf16>>
descriptor-pass.mlir:34  %dst = tt.make_tensor_descriptor %destination, [%c16_i32, %c160_i32], [%c160_i64, %c1_i64] : <bf16>, <tensor<1x128xbf16>>
descriptor-pass.mlir:37  "triton_xpu.tle_copy_g2l"(%src, %12, %c8_i32, %row, %c144_i64, %c1_i64, %c16_i32, %c144_i32) <{is_sync = true, operandSegmentSizes = array<i32: 1, 2, 1, 2, 2>}> : (!tt.tensordesc<tensor<1x128xbf16>>, i32, i32, !ttg.memdesc<1x128xbf16, #shared, #smem, mutable>, i64, i64, i32, i32) -> () loc(#loc)
```

可读 IR 来自同一官方提交的诊断构建。Release 复测记录另附。 [descriptor-pass.mlir](evidence/descriptor-pass.mlir) · [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)
