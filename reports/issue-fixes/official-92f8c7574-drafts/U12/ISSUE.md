# [XPU] An explicit SM86 CUDA facade target selects an unsupported xpu86 LLVM triple

在活动设备为 P800 的同一进程，对前 33 个正整数求和。一次显式传 CUDA SM86、warp 32，另一次取实际驱动目标 KL3、warp 1。

## 预期结果

XPU 后端在活动 P800 上应把已知的兼容层目标解析到真实设备。两次求和都应为 561。

## P800 实际结果

显式目标被保留为 arch=86，LLVM 19 报找不到 xpu86-baidu-none-gnu。实际目标 arch=3 的对照结果为 561。

## 问题如何发生

```mermaid
flowchart LR
    A["P800 上显式请求 SM86"] --> B["目标解析保留 arch=86"] --> C["LLVM 19 无法选择 xpu86"]
```

[查看独立矢量图](issue.svg)

XPUBackend 直接接收调用方传入的 GPUTarget，make_elf 用 arch 拼接 triple 并传给 llc。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/third_party/xpu/backend/compiler.py#L813)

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
llc.txt:5  subprocess.CalledProcessError: Command '['<run>/rt-ir/triton/backends/xpu/llvm19/bin/llc', '/tmp/tmpn34ttgfa/kernel.ll', '--mtriple=xpu86-baidu-none-gnu', '--mcpu=xpu86', '-O2', '--xpu-ensure-ieee754-semantic', '-filetype=asm', '-o', '/tmp/tmpn34ttgfa/kernel.s']' returned non-zero exit status 1.
llc.txt:24  unable to get target for 'xpu86-baidu-none-gnu', see --version and --triple.
```

可读 IR 来自同一官方提交的诊断构建。Release 复测记录另附。 [llc.txt](evidence/llc.txt) · [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)
