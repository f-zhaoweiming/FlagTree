# [XPU DSA] The local_ptr interface is missing from the exported DSA namespace

从 triton.experimental.tle.language 导入 dsa，记录模块来源、__all__ 及 hasattr(dsa, "local_ptr")。

## 预期结果

如果 DSA 支持局部指针访问，应公开对应接口及地址空间、形状、索引语义。如果该能力暂不支持，调用者需要明确的能力边界。

## P800 实际结果

DSA 导出 alloc、copy、fill、subview、to_buffer、to_tensor 等名称，local_ptr 不在导出列表，属性查找为 false。

## 问题如何发生

```mermaid
flowchart LR
    A["调用者持有 DSA 缓冲"] --> B["模块导出中没有 local_ptr"] --> C["在构造 IR 之前即缺少访问入口"]
```

[查看独立矢量图](issue.svg)

首个分歧出现在 Python 接口层。gpu.local_ptr 面向另一接口，现有证据未建立它与 DSA 分配对象的语义等价性。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/third_party/xpu/python/triton/experimental/tle/language/dsa/__init__.py#L9)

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
dsa.__all__ = ['UNI_SRAM', 'L1D', 'L1W', 'TM', 'alloc', 'copy', 'fill', 'subview', 'to_buffer', 'to_tensor', 'address_space', 'buffer', 'buffer_type']
hasattr(dsa, "local_ptr") = False
```

记录来自实际运行的 Release 脚本。 [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

## 补充对照

DSA 语义需要后端明确。验收等价实现应在真实 DSA 缓冲上执行读取和写回，并检查地址空间、形状与索引。
