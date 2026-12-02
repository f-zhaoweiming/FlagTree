# [XPU] Align TLE local-memory allocations for KL3 vector accesses

**局部源码修复**。为该 TLE 局部缓冲的 LLVM alloca 显式请求 64 字节对齐，使分配契约与下游向量访问一致。使用相同的 8×128 脚本在仅含该项修改的 Release 后端上实测两个归约轴。

## 问题与修复

```mermaid
flowchart LR
    A["同一局部 tile 对比两个归约轴"] --> B["分配对齐提升至 64 字节"] --> C["末轴恢复；轴 0 跨行映射仍待修复"]
```

[查看独立矢量图](pr.svg)

轴 0 在 TTXIR 变为转置加末轴归约，最终 LLVM 按局部槽位累加。另一个可独立检验的问题是局部缓冲仅按 4 字节对齐，却以 64 字节对齐执行向量访问。 [对应 Issue](ISSUE.md) · [补丁](fix.patch)

## 改动位置

- `third_party/xpu/lib/Conversion/TritonXPUToLLVM/LoadStoreOpToLLVM.cpp`

## P800 前后对照

| 同一输入和脚本 | 观测结果 |
|---|---|
| 官方基线 | 末轴错 8/8 行，轴 0 错 128/128 列 |
| 应用补丁 | 末轴 8/8 行正确，轴 0 仍错 128/128 列且仍逐列吻合错误局部槽位映射 |

基线与修改后分别启动进程并使用新缓存，输入、断言及 repro.py 字节保持一致。 [复现脚本](repro.py) · [基线](evidence/before.json) · [修改后](evidence/after.json) · [修改后终端输出](evidence/after.stdout.txt)

只改局部缓冲对齐，末轴恢复而轴 0 仍错 128/128 列，输出仍逐列等于错误的局部槽位和。首列 56 = 0+2+…+14，正确值 3584 = 0+128+…+896。[设备结果](evidence/after.json) · [对齐前 LLVM](evidence/axis1-baseline-llvm19.ll) · [对齐后 LLVM](evidence/axis1-compiled-llvm19.ll)

## 最小修改核对

实现 +1/−1。只在局部缓冲 alloca 填入 64 字节对齐参数，下游对齐要求可在 LLVM 中核对。8×128 的末轴由 8 行全错变为全部正确。轴 0 仍错 128/128 列，PR 只能作为对齐子问题的修复。 [原始 LLVM](evidence/axis1-baseline-llvm19.ll) · [修复后 LLVM](evidence/axis1-compiled-llvm19.ll) · [两轴输出](evidence/after.json)

## 验证范围

该 PR 覆盖局部缓冲对齐。轴 0 的跨行映射需要独立修复与验收，此 PR 不能关闭整个 Issue。 2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

在官方基线的独立工作树根目录，用 `git apply --check /path/to/fix.patch` 可检查补丁。应用补丁后，按项目的 XPU 构建流程重新构建对应原生扩展或设备库。
