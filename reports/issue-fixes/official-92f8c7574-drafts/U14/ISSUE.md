# [XPU TLE] BF16 global store loses its element type during dtype promotion

64×1024 BF16 偏置加法和 GELU 共用局部缓冲，将同一结果分别用普通 BF16 指针和输出描述符写回。两个变体使用独立进程。

## 预期结果

两种写回均应编译，满足 rtol=0.003、atol=0.03，并保留前后两行哨兵。

## P800 实际结果

普通写回在 TritonXPUTLEDtypeConvert 报 tt.store value type matches ptr type。DMA 对照超差 0 个，最大绝对差 0.03125，前后哨兵完好。

## 问题如何发生

```mermaid
flowchart LR
    A["共享 BF16 计算结果写回全局内存"] --> B["dtype pass 提升值后遗漏 GM 写回边界"] --> C["tt.store 校验失败"]
```

[查看独立矢量图](issue.svg)

进入 pass 时有合法的 FP32→BF16 截断；失败后的 store 目标为 BF16 指针，写入值却为 FP32。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/third_party/xpu/lib/Dialect/TritonXPU/Transforms/TLEDtypeConvert.cpp#L113)

## 最小复现

在 XPU 运行环境中，从本条附件目录执行。设备号按可用 P800 调整。

```bash
export CUDA_VISIBLE_DEVICES=0 XPU_VISIBLE_DEVICES=0 TRITON_XPU_DEVICE=0
export TRITON_CACHE_DIR="$(mktemp -d)"
python repro.py
```

也可以分别执行 `python repro.py store` 和 `python repro.py dma`。默认运行方式将两个变体放在独立进程，避免设备错误污染对照。 [独立复现脚本](repro.py)

## 关键中间产物

```text
dtype-pass.mlir:55  %2 = arith.truncf %x_35 : tensor<4x1024xf32, #cluster1> to tensor<4x1024xbf16, #cluster1>
dtype-pass.mlir:80  %12 = arith.truncf %y_48 : tensor<4x1024xf32, #cluster1> to tensor<4x1024xbf16, #cluster1>
dtype-pass.mlir:234  "tt.store"(%17, %y_45) <{boundaryCheck = array<i32>, cache = 1 : i32, evict = 1 : i32}> : (tensor<4x1024x!tt.ptr<bf16>, #cluster1>, tensor<4x1024xf32, #cluster1>) -> ()
```

可读 IR 来自同一官方提交的诊断构建。Release 复测记录另附。 [dtype-pass.mlir](evidence/dtype-pass.mlir) · [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

## 补充对照

补齐 dtype 边界的候选已生成 xpubin，但在独立进程中执行普通写回时仍报设备 719。DMA 对照正常结束，哨兵完好。[候选补丁](candidate.patch) · [候选结果](evidence/candidate.json) · [设备错误日志](evidence/candidate.stderr.txt)
