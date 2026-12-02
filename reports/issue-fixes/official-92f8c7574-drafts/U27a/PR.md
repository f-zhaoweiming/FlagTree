# [XPU] Preserve the pipeline-buffer address space in GEP lowering

**源码修复**。在生成局部指针的 GEP 处复用已经按缓冲描述符计算的 LLVM 指针类型。这样，轮转到共享槽时会生成地址空间 2 的指针。

## 问题与修复

```mermaid
flowchart LR
    A["32 字节每核、三阶段流水"] --> B["复用按缓冲描述符计算的指针类型"] --> C["共享槽生成 ptr2，六组配置均可执行"]
```

[查看独立矢量图](pr.svg)

轮转流水槽的实际基址位于共享地址空间 2，后备 GEP 用硬编码的地址空间 0 构造结果类型。 [对应 Issue](ISSUE.md) · [补丁](fix.patch)

## 改动位置

- `third_party/xpu/lib/Conversion/TritonXPUToLLVM/LoadStoreOpToLLVM.cpp`

## P800 前后对照

| 同一输入和脚本 | 观测结果 |
|---|---|
| 官方基线 | 六种配置中 32 字节、三阶段在 LLVM 打包失败，另五组正确 |
| 应用补丁 | 六种配置均成功编译，每组 64 个输出逐行全部正确 |

基线与修改后分别启动进程并使用新缓存，输入、断言及 repro.py 字节保持一致。 [复现脚本](repro.py) · [基线](evidence/before.json) · [修改后](evidence/after.json) · [修改后终端输出](evidence/after.stdout.txt)


## 最小修改核对

实现 +1/−2。只替换构造局部指针时的一个 GEP 类型操作数，并删除失去用途的硬编码变量。独立重建后，32/64 字节 × 1/2/3 阶段六组各 64 行都正确，六个 xpubin 的 SHA-256 多重集合与原先两处改动的版本完全一致。向量读取分支留待有独立失败用例时再考虑。 [两版二进制哈希](evidence/minimality/binaries.json) · [六组结果](evidence/after.json)

## 验证范围

覆盖该 FP32 分块和一至三阶段的编译与结果，尚未测量模型级吞吐。 2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

在官方基线的独立工作树根目录，用 `git apply --check /path/to/fix.patch` 可检查补丁。应用补丁后，按项目的 XPU 构建流程重新构建对应原生扩展或设备库。
