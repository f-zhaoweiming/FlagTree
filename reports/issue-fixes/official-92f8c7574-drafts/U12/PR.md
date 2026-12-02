# [XPU] Resolve the SM86 compatibility target through the active KL3 driver

**源码修复**。仅当传入目标恰为 CUDA SM86/warp32，Torch 有可见设备、活动驱动是 XPUDriver 并返回 KL3/warp1 时，将该后端的 target 替换为设备真实值。

## 问题与修复

```mermaid
flowchart LR
    A["P800 上显式请求 SM86"] --> B["检查设备可见性、活动驱动和架构"] --> C["两条入口都使用 xpu3"]
```

[查看独立矢量图](pr.svg)

XPUBackend 直接接收调用方传入的 GPUTarget，make_elf 用 arch 拼接 triple 并传给 llc。 [对应 Issue](ISSUE.md) · [补丁](fix.patch)

## 改动位置

- `third_party/xpu/backend/compiler.py`

## P800 前后对照

| 同一输入和脚本 | 观测结果 |
|---|---|
| 官方基线 | 显式 SM86 的 llc 失败，直接指定 KL3 得 561 |
| 应用补丁 | 相同脚本两路均解析为 KL3，两次输出都是 561 |

基线与修改后分别启动进程并使用新缓存，输入、断言及 repro.py 字节保持一致。 [复现脚本](repro.py) · [基线](evidence/before.json) · [修改后](evidence/after.json) · [修改后终端输出](evidence/after.stdout.txt)


## 最小修改核对

实现 +9/−0。显式 SM86 只有在 Torch 有可见设备时才查询活动驱动。屏蔽设备时，旧草稿在构造 SM86 时触发设备查询错误。最终版与官方基线均可构造显式 3、86、90 三个目标。P800 可见时，仅 86 重定向到 3，显式 90 仍为 90。 [检测脚本](evidence/minimality/targets.py) · [无可见卡的旧草稿](evidence/minimality/hidden-prior.json) · [无可见卡的最终版](evidence/minimality/hidden-final.json) · [单卡可见](evidence/minimality/visible-final.json)

## 验证范围

目标替换限定于活动 P800 的该兼容别名。此轮实测使用单张 P800。 2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

在官方基线的独立工作树根目录，用 `git apply --check /path/to/fix.patch` 可检查补丁。
