# [XPU] Lower the GM base of in-kernel tensor descriptors used by TLE DMA

**源码修复**。在 XPU→LLVM 的转换模式中处理 MakeTensorDescOp。验证转换后的描述符与基址类型相符后，传递 GM 基指针。该 TLE DMA 路径已用独立操作数携带 extent、pitch 和偏移。

## 问题与修复

```mermaid
flowchart LR
    A["核内生成两个带行距的描述符"] --> B["将描述符转换为已有 DMA 所需的基址"] --> C["保留 DMA 操作数中的行距和偏移"]
```

[查看独立矢量图](pr.svg)

最后一个 pass 输入中，DMA 已经另外携带基址以外的行距、范围和偏移，但核内构造描述符的操作仍缺少匹配的 LLVM 降层。 [对应 Issue](ISSUE.md) · [补丁](fix.patch)

## 改动位置

- `third_party/xpu/lib/Conversion/TritonXPUToLLVM/LoadStoreOpToLLVM.cpp`
- `third_party/xpu/python/test/unit/language/test_tle_in_kernel_descriptor.py`

## P800 前后对照

| 同一输入和脚本 | 观测结果 |
|---|---|
| 官方基线 | 描述符合法化失败，设备计算未开始 |
| 应用补丁 | 同一脚本 1/1 通过，复制区和未覆盖的哨兵区均逐位符合参考 |

基线与修改后分别启动进程并使用新缓存，输入、断言及 repro.py 字节保持一致。 [复现脚本](repro.py) · [基线](evidence/before.json) · [修改后](evidence/after.json) · [修改后终端输出](evidence/after.stdout.txt)


## 最小修改核对

实现 +16/−0，测试 +28/−0。XPU 类型转换器已将描述符表示为 GM 指针。降层规则在基址类型与目标类型一致时替换该 op，并注册到现有转换流程。复制的范围和行距仍由现有 DMA 路径处理。单个回归验证不同行距、非零偏移以及未覆盖的哨兵。实卡覆盖限于该 BF16 DMA 消费者。 [失败阶段](evidence/descriptor-pass.mlir) · [设备结果](evidence/after.json)

## 验证范围

验证的是 KL3 TLE DMA 上的非零偏移和不同行距 BF16 复制。其他描述符消费者仍需独立验证。 2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

在官方基线的独立工作树根目录，用 `git apply --check /path/to/fix.patch` 可检查补丁。应用补丁后，按项目的 XPU 构建流程重新构建对应原生扩展或设备库。
