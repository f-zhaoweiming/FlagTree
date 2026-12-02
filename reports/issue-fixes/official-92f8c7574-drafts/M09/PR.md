# [XPU] Shorten long entry symbols before ELF conversion

**源码修复**。对超过 128 字节的入口名使用可读 ASCII 前缀和完整 SHA-256，在 LLVM Module 上给真实函数实体改名并保留 original_name。现有编译缓存键包含后端 Python 源码与原生库的哈希。

## 问题与修复

```mermaid
flowchart LR
    A["仅改变内核入口名"] --> B["在 LLVM 实体上生成稳定短名"] --> C["缓存与 ELF 转换共用短名"]
```

[查看独立矢量图](pr.svg)

后端将原始符号一直保留到 ELF 工具与汇编缓存，两处都会用它构造文件名。只截断缓存文件名仍会留下 ELF 转换失败。 [对应 Issue](ISSUE.md) · [补丁](fix.patch)

## 改动位置

- `third_party/xpu/backend/compiler.py`
- `third_party/xpu/triton_xpu.cc`

## P800 前后对照

| 同一输入和脚本 | 观测结果 |
|---|---|
| 官方基线 | 12 字符可运行，228 字符在 ELF、287 字符在缓存写入失败 |
| 应用补丁 | 三项均可运行，三组各 128 个输出均正确。两个长入口均为 128 字节，名称彼此不同 |

基线与修改后分别启动进程并使用新缓存，输入、断言及 repro.py 字节保持一致。 [复现脚本](repro.py) · [基线](evidence/before.json) · [修改后](evidence/after.json) · [修改后终端输出](evidence/after.stdout.txt)


## 最小修改核对

实现 +27/−0。只在 make_elf 得到真实入口后缩名。现有 LLVM Python 绑定只读函数名，原生绑定用 LLVM Value 改名并检查符号冲突。将短名计算移回唯一调用点，删去独立函数、常量和手动版本后缀。P800 上 triton_key() 的 SHA-256 从 e64c5751… 变为 beaf1d89…，三个入口的设备输出均正确。 [原缓存键](evidence/minimality/cache-stock.json) · [新缓存键](evidence/minimality/cache-candidate.json)

## 验证范围

测量涵盖公开 Python AST 编译、ELF 工具、缓存写入和 P800 执行。 2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

在官方基线的独立工作树根目录，用 `git apply --check /path/to/fix.patch` 可检查补丁。应用补丁后，按项目的 XPU 构建流程重新构建对应原生扩展或设备库。
