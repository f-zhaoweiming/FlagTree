# [KL3 libdevice] Return signed one for saturated scalar FP32 tanh

**源码修复**。修改设备库的标量 tanhf。对绝对值至少为 16 的输入直接返回带符号的 1，避免正负无穷相除。使用同版 SDK 重编该设备库。

## 问题与修复

```mermaid
flowchart LR
    A["FP32 饱和或无穷输入"] --> B["在指数计算前处理边界值"] --> C["饱和区和无穷输入得到 ±1"]
```

[查看独立矢量图](pr.svg)

标量 tanhf 计算 (eˣ − 1/eˣ)/(eˣ + 1/eˣ)。LLVM 中可见 exp2f、倒数和最终除法，极端输入会形成无穷相除。 [对应 Issue](ISSUE.md) · [补丁](fix.patch)

## 改动位置

- `third_party/xpu/device/trigonometric.xpu`
- `third_party/xpu/python/test/unit/language/test_kl3_tanh_saturation.py`

## P800 前后对照

| 同一输入和脚本 | 观测结果 |
|---|---|
| 官方基线 | 普通默认、普通标量及 TLE 标量失败，仅 TLE 默认通过 |
| 应用补丁 | 4/4 通过，饱和区和 ±∞ 返回对应的 ±1，NaN 传播 |

基线与修改后分别启动进程并使用新缓存，输入、断言及 repro.py 字节保持一致。 [复现脚本](repro.py) · [基线](evidence/before.json) · [修改后](evidence/after.json) · [修改后终端输出](evidence/after.stdout.txt)

用与修复版相同的 SDK 及命令重编原始设备库，再运行同一脚本，仍有 3 项失败、1 项通过。[同配方基线](evidence/rebuilt-before.json) · [测试输出](evidence/rebuilt-before.stdout.txt) · [设备库指纹](evidence/bitcode.txt)

## 最小修改核对

实现 +3/−0，测试 +21/−0。原 Markdown 的 U05 指向饱和区和无穷输入。设备库只加一个饱和判断，上游测试只覆盖标量入口。相同的四路复现脚本在官方库、同 SDK 重建的原库、最终库分别通过 1/4、1/4、4/4。旧草稿中处理极小值的另一分支已移出。另行运行含逐位检查的扩展脚本，负零及极小值仍在两条强制标量路径失败，这项结果单列留存。 [上游测试的原库结果](evidence/minimality/test-stock.json) · [最终结果](evidence/minimality/single-guard-test.json) · [扩展脚本](evidence/minimality/extended_repro.py) · [扩展结果](evidence/minimality/single-guard-extended.json)

早先带有极小值分支的版本，在同一扩展脚本上通过 4/4。附件保留将该分支加回最终代码的独立差异与原测量，方便单独审阅。[相对于本 PR 的差异](evidence/minimality/tiny-followup.patch) · [扩展对照](evidence/minimality/extended-with-tiny-guard.json)

## 验证范围

验证范围为该组 KL3 FP32 输入和两种内核路径，未做全域 ULP 扫描。 2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

在官方基线的独立工作树根目录，用 `git apply --check /path/to/fix.patch` 可检查补丁。应用补丁后，按项目的 XPU 构建流程重新构建对应原生扩展或设备库。
