# [KL3 libdevice] FP32 scalar tanh returns NaN for saturating inputs

以同一组 ±100、±∞、±16、带符号零、极小值、NaN 及普通值，测试普通/TLE 内核及默认/强制标量路径。

## 预期结果

与 CPU float64 tanh 转 FP32 一致。饱和输入返回对应的 ±1，NaN 传播。普通有限值按脚本容差与参考比较。带符号零和极小值的逐位检查另存于扩展对照。

## P800 实际结果

四路中三路失败。普通默认与普通标量各错 32/128，TLE 标量错 256/1024。默认 TLE 通过。

## 问题如何发生

```mermaid
flowchart LR
    A["FP32 饱和或无穷输入"] --> B["标量 tanhf 形成无穷相除"] --> C["应为 ±1 的元素得到 NaN"]
```

[查看独立矢量图](issue.svg)

标量 tanhf 计算 (eˣ − 1/eˣ)/(eˣ + 1/eˣ)。LLVM 中可见 exp2f、倒数和最终除法，极端输入会形成无穷相除。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/third_party/xpu/device/trigonometric.xpu#L1211)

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
scalar-tanh.ll:32  %22 = call noundef float @llvm.xpu.exp2f(float %19)
scalar-tanh.ll:33  %div.i = fdiv float 1.000000e+00, %22
scalar-tanh.ll:34  %sub.i = fsub float %22, %div.i
scalar-tanh.ll:35  %add.i = fadd float %22, %div.i
scalar-tanh.ll:36  %div2.i = fdiv float %sub.i, %add.i
```

可读 IR 来自同一官方提交的诊断构建。Release 复测记录另附。 [scalar-tanh.ll](evidence/scalar-tanh.ll) · [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

## 补充对照

用与修复版相同的 SDK 及命令重编原始设备库，再运行同一脚本，仍有 3 项失败、1 项通过。[同配方基线](evidence/rebuilt-before.json) · [测试输出](evidence/rebuilt-before.stdout.txt) · [设备库指纹](evidence/bitcode.txt)
