# [XPU] Long kernel entry names overflow ELF conversion and assembly-cache basenames

将同一 FP32 加一内核分别命名为 12、228、287 个 ASCII 字符。对编译成功的版本发射内核，与 CPU 对比 128 个结果。

## 预期结果

合法的长 Python 内核名应能编译、发射。不同原始名称仍须区分，短名应保持原样。

## P800 实际结果

12 字符名可发射，128 个结果全对。228 字符名通过汇编缓存写入，在 ELF 转换时由 llvm-objcopy 报 File name too long。287 字符名更早在写 .asm 缓存时触发 errno 36。

## 问题如何发生

```mermaid
flowchart LR
    A["仅改变内核入口名"] --> B["入口名作为文件名及工具临时名前缀"] --> C["228 字符在 ELF 失败，287 字符在缓存失败"]
```

[查看独立矢量图](issue.svg)

后端将原始符号一直保留到 ELF 工具与汇编缓存，两处都会用它构造文件名。只截断缓存文件名仍会留下 ELF 转换失败。 [官方源码](https://github.com/flagos-ai/FlagTree/blob/92f8c7574fafe47bc8ff49294183d5168e01de11/third_party/xpu/backend/compiler.py#L843)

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
12 ASCII   xpubin → P800 launch → 128/128 correct
228 ASCII  llvm-objcopy: File name too long
287 ASCII  make_elf → cache.put(<entry>.asm) → OSError [Errno 36]
```

记录来自实际运行的 Release 脚本。 [before.json](evidence/before.json) · [before.stdout.txt](evidence/before.stdout.txt)

## 测试环境

2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)
