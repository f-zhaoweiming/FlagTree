# [XPU CoreTiling] Masked local loads lose operand-layout consistency in a reduction

在已分配的 64×1024 LM tile 上执行 tl.load(p, mask=k+c<N, other=0)。对比 BF16/FP16、短尾 1063 列及完整 2048 列。

## 预期结果

合法的带 mask 读取应能编译，无效 lane 贡献 0，各行结果等于 FP32 参考。

## P800 实际结果

两种精度和两种宽度的 masked 版本均在 CoreTiling 校验失败。同一脚本的显式清零、无 mask 读取在四种组合中均逐行正确。

## 问题如何发生

```mermaid
flowchart LR
    A["对 LM 指针执行 masked load"] --> B["CoreTiling 仅改指针与结果的布局"] --> C["四种组合均报 mask 与指针类型不匹配"]
```

[查看独立矢量图](issue.svg)

pass 为局部指针和 load 结果设置 cluster 布局，mask 与 other 沿用原布局。检查布局成功后还需要验证 mask 真正参与了计算。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/third_party/xpu/lib/Dialect/TritonXPU/Transforms/TLECoreTiling.cpp#L942)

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
masked-load-pass.mlir:52  %v_27 = tt.load %1, %v_26, %0 : tensor<64x1024x!tt.ptr<bf16, 0>>
masked-load-pass.mlir:169  %v_28 = "tt.load"(%5, %v_27, %1) : (tensor<64x1024x!tt.ptr<bf16, 0>, #cluster1>, tensor<64x1024xi1>, tensor<64x1024xbf16>) -> tensor<64x1024xbf16, #cluster1>
```

可读 IR 来自同一官方提交的诊断构建。Release 复测记录另附。 [masked-load-pass.mlir](evidence/masked-load-pass.mlir) · [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

## 补充对照

仅补齐 mask 和 other 布局的候选可以编译。使用不发生正负抵消的输入后，短尾 BF16 与 FP16 各错 64/64 行，首行实得 6140、期望 3185。完整块正确，说明还需验证掩码在后续降层中是否生效。[候选补丁](candidate.patch) · [候选逐项结果](evidence/candidate.json)
