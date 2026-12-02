# [XPU JIT] Key callable grids by their resolved launch dimensions

**源码修复**。在 binder 绑定 constexpr 和默认参数后求值 callable，将同一元组写入编译选项、缓存键和发射参数。动态回调走非持有的 launcher 路径，避免缓存延长闭包寿命。

## 问题与修复

```mermaid
flowchart LR
    A["四个回调均返回 grid=(4,)"] --> B["先绑定参数再求 grid"] --> C["按网格值缓存并复用它进行发射"]
```

[查看独立矢量图](pr.svg)

JITFunction.run 在求值 grid 前计算 specialization key。每个新闭包的身份都进入了编译选项。此用例使用 warmup，测量的是缓存行为。 [对应 Issue](ISSUE.md) · [补丁](fix.patch)

## 改动位置

- `third_party/xpu/python/triton/runtime/jit.py`
- `third_party/xpu/python/test/unit/runtime/test_jit.py`

## P800 前后对照

| 同一输入和脚本 | 观测结果 |
|---|---|
| 官方基线 | 缓存大小 1、1、1、1、2、3、4、5 |
| 应用补丁 | 八次均为 1，二进制保持一致 |

基线与修改后分别启动进程并使用新缓存，输入、断言及 repro.py 字节保持一致。 [复现脚本](repro.py) · [基线](evidence/before.json) · [修改后](evidence/after.json) · [修改后终端输出](evidence/after.stdout.txt)

同一份 6 项回归另外检查实际发射、元组/列表回调、网格变化、静态/动态缓存共享、autotune 及闭包释放。基线 6 项全部失败，补丁后 6 项全部通过。[回归脚本](test_xpu_callable_grid_cache.py) · [基线](evidence/regression-before.txt) · [补丁后](evidence/regression-after.txt)

## 最小修改核对

实现 +9/−5，测试 +21/−0。将 109 行独立测试压成现有 XPU JIT 测试中的 21 行。相同网格必须复用编译产物，网格变化须触发重编，编译元数据须记录实际网格，回调应可回收。分别去掉缓存键赋值、编译选项赋值、回调的回收处理，同一测试各失败一次。六项扩展用例继续作为附件。 [最终测试结果](evidence/minimality/grid-full.json) · [去掉键赋值](evidence/minimality/grid-no-key.json) · [去掉编译选项](evidence/minimality/grid-no-kwargs.json) · [留存回调](evidence/minimality/grid-retain.json)

## 验证范围

静态 grid 和动态回调都需要保留实际网格维度。脚本中的 warmup 只用于观察缓存。 2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

在官方基线的独立工作树根目录，用 `git apply --check /path/to/fix.patch` 可检查补丁。
