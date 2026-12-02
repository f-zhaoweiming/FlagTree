# [XPU JIT] Equivalent callable grids create new specializations on every warmup

对同一 FP32 加一内核先用固定元组 (4,) 预热四次，再传四个分别创建、均返回 (4,) 的 lambda。测试保留回调引用，避免 Python 回收后复用地址。

## 预期结果

绑定参数和求值后的 grid 相同，应复用已有的编译缓存项。

## P800 实际结果

八次缓存大小依次为 1、1、1、1、2、3、4、5。键中可见四个不同函数对象地址，五个缓存产物的 xpubin 内容相同。

## 问题如何发生

```mermaid
flowchart LR
    A["四个回调均返回 grid=(4,)"] --> B["回调地址进入 JIT 缓存键"] --> C["5 个缓存项对应同一二进制"]
```

[查看独立矢量图](issue.svg)

JITFunction.run 在求值 grid 前计算 specialization key。每个新闭包的身份都进入了编译选项。此用例使用 warmup，测量的是缓存行为。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/third_party/xpu/python/triton/runtime/jit.py#L744)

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
tuple cache sizes     [1, 1, 1, 1]
callable cache sizes  [2, 3, 4, 5]
xpubin SHA-256        03d733c40f4b47cd561683291e9227dc8737838398076f93c755879e1d99fcd1
```

记录来自实际运行的 Release 脚本。 [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

## 补充对照

同一份 6 项回归另外检查实际发射、元组/列表回调、网格变化、静态/动态缓存共享、autotune 及闭包释放。基线 6 项全部失败，补丁后 6 项全部通过。[回归脚本](test_xpu_callable_grid_cache.py) · [基线](evidence/regression-before.txt) · [补丁后](evidence/regression-after.txt)
