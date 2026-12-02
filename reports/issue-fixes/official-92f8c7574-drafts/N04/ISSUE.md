# [Packaging][XPU] Missing LLVM 19 llvm-link prevents tle.raw payloads from linking

同一份 cluster-C 向量加法 payload，通过 tle.raw 调用。四种长度各以 Torch 和纯 Triton 核对一次，共八项。

## 预期结果

安装了该 SDK 的 XPU 工具包后，八个用例均可链接，设备输出逐元素等于参考。

## P800 实际结果

官方打包布局的 llvm19/bin 不含 llvm-link，八项均在合并 payload 时失败。该版 SDK 自带可执行的 LLVM 19 链接器。

## 问题如何发生

```mermaid
flowchart LR
    A["tle.raw 插入外部 payload"] --> B["wheel 工具目录缺少 SDK 的 llvm-link"] --> C["八个向量加法测试均在链接时失败"]
```

[查看独立矢量图](issue.svg)

故障在 merge_raw_payloads 调用外部链接器时发生。SDK 二进制存在，但 staging 规则和 wheel 的 package_data 均未把它带到后端目录。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/python/setup_tools/utils/xpu.py#L1041)

## 最小复现

在 XPU 运行环境中，从本条附件目录执行。设备号按可用 P800 调整。

```bash
export CUDA_VISIBLE_DEVICES=0 XPU_VISIBLE_DEVICES=0 TRITON_XPU_DEVICE=0
export TRITON_CACHE_DIR="$(mktemp -d)"
python repro.py
```

将原生 payload 放在脚本旁，由 TLE 编译并链接。[vec_add.xpu](vec_add.xpu) [独立复现脚本](repro.py)

## 关键中间产物

```text
SDK bin/llvm-link                        present
triton/backends/xpu/llvm19/bin/llvm-link   absent in baseline
merge_raw_payloads → RuntimeError: LLVM 19 llvm-link missing
```

记录来自实际运行的 Release 脚本。 [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

## 补充对照

验证 wheel 成员为 triton/backends/xpu/llvm19/bin/llvm-link，SHA-256 与 SDK 原件完全相同。[打包日志与哈希](evidence/wheel.log)
