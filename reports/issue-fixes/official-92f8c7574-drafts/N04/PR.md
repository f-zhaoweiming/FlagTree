# [Packaging][XPU] Stage the SDK llvm-link and include it in wheel package data

**源码修复**。复用 SDK 自带的 LLVM 19 llvm-link，存在时随同版工具链 staging，并将该文件添加到 XPU 后端的 package_data。通过实际 staging 代码和打包清单构建只含该组件的验证 wheel，从 wheel 中取回可执行文件运行原测试。

## 问题与修复

```mermaid
flowchart LR
    A["tle.raw 插入外部 payload"] --> B["把同版 SDK 链接器加入 staging 和 wheel 清单"] --> C["从 wheel 得到链接器并完成 payload 合并"]
```

[查看独立矢量图](pr.svg)

故障在 merge_raw_payloads 调用外部链接器时发生。SDK 二进制存在，但 staging 规则和 wheel 的 package_data 均未把它带到后端目录。 [对应 Issue](ISSUE.md) · [补丁](fix.patch)

## 改动位置

- `python/setup_tools/utils/xpu.py`

## P800 前后对照

| 同一输入和脚本 | 观测结果 |
|---|---|
| 官方基线 | 包布局中找不到链接器，8/8 在 payload 合并时失败 |
| 应用补丁 | wheel 成员与同版 SDK 的 SHA-256 相同，安装该成员后相同的 8 个用例全部通过 |

基线与修改后分别启动进程并使用新缓存，输入、断言及 repro.py 字节保持一致。 [复现脚本](repro.py) · [基线](evidence/before.json) · [修改后](evidence/after.json) · [修改后终端输出](evidence/after.stdout.txt)

验证 wheel 成员为 triton/backends/xpu/llvm19/bin/llvm-link，SHA-256 与 SDK 原件完全相同。[打包日志与哈希](evidence/wheel.log)

## 最小修改核对

实现 +6/−3。一处在有 LLVM 19 链接器时将它复制到后端，另一处将该成员加入 wheel。用临时 SDK 分别去掉复制、去掉成员登记，两次都没有可发布成员。SDK 不带链接器时可跳过。此前还在 P800 环境用真实 SDK 构建组件 wheel，检查成员哈希并用它通过 8 项运行测试。 [打包组合检查](evidence/minimality/package-data.json) · [组件 wheel](evidence/wheel.log) · [8 项运行结果](evidence/after.json)

## 验证范围

验证覆盖实际文件拷贝、wheel 成员及 P800 链接执行。测试使用组件级 wheel，完整发行 wheel 的打包与发布未在本轮执行。 2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

在官方基线的独立工作树根目录，用 `git apply --check /path/to/fix.patch` 可检查补丁。
