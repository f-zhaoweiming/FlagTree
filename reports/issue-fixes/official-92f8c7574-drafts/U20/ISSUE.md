# [Tutorial] FP32 LayerNorm forward loses accuracy for high-offset inputs

运行官方教程的前向内核。输入为 512×1024 的高偏置 FP32 张量，eps=0.001，分别采用单位和随机仿射参数，与 CPU float64 LayerNorm 对照。

## 预期结果

输出应满足 rtol=atol=3e-4，存储的行均值应接近 FP64 行均值。

## P800 实际结果

无仿射配置有 191 个输出超差，行均值最大误差为 3.55482e-4。带仿射对照在相同输出容差下通过。

## 问题如何发生

```mermaid
flowchart LR
    A["高公共偏置与小幅波动"] --> B["先合计大数，再相减求残差"] --> C["前向无仿射配置有 191 个输出超差"]
```

[查看独立矢量图](issue.svg)

TTIR 的均值路径直接对带约 1000 公共偏置的 FP32 值求和，再从每个元素减去该均值。残差与偏置量级悬殊。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/python/tutorials/05-layer-norm.py#L73)

## 最小复现

在 XPU 运行环境中，从本条附件目录执行。设备号按可用 P800 调整。

```bash
export CUDA_VISIBLE_DEVICES=0 XPU_VISIBLE_DEVICES=0 TRITON_XPU_DEVICE=0
export TRITON_CACHE_DIR="$(mktemp -d)"
python repro.py
```

将同目录的 tutorial.py 与脚本放在一起。[官方前向函数](tutorial.py) · [从源码提取前向函数](extract_forward.py) [独立复现脚本](repro.py)

## 关键中间产物

```text
original.ttir:40  %mean = "tt.reduce"(%_mean) <{axis = 0 : i32}> ({
original.ttir:57  %x_22 = arith.subf %x_21, %x_8 : tensor<1024xf32>
original.ttir:63  %var = "tt.reduce"(%_var) <{axis = 0 : i32}> ({
centered.ttir:39  %_mean_25 = arith.subf %a_24, %_mean : tensor<1024xf32>
centered.ttir:44  %relative_mean = "tt.reduce"(%_mean_4) <{axis = 0 : i32}> ({
centered.ttir:62  %x_25 = arith.subf %x_24, %x_9 : tensor<1024xf32>
```

可读 IR 来自同一官方提交的诊断构建。Release 复测记录另附。 [original.ttir](evidence/original.ttir) · [centered.ttir](evidence/centered.ttir) · [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)
