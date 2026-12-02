# [XPU docs] Show descriptor writeback for shared BF16 local computation

**绕行文档**。在归一化内核指南中给出可执行的写回顺序。在局部边界存为 BF16，再使用与实际输出匹配的描述符将结果搬回 GM。

## 问题与修复

```mermaid
flowchart LR
    A["共享 BF16 计算结果写回全局内存"] --> B["将结果先在 LM 边界转为 BF16"] --> C["通过输出描述符执行 LM→GM DMA"]
```

[查看独立矢量图](pr.svg)

进入 pass 时有合法的 FP32→BF16 截断；失败后的 store 目标为 BF16 指针，写入值却为 FP32。 [对应 Issue](ISSUE.md) · [补丁](fix.patch)

## 改动位置

- `third_party/xpu/docs/xpu3/how_to_write_kernel_skills/how_to_write_norm/README.md`

## P800 前后对照

| 同一输入和脚本 | 观测结果 |
|---|---|
| 原写法 | 同输入普通写回触发 tt.store 类型校验 |
| 指南中的写法 | 同一脚本切到 DMA 输出，0 个元素超差，前后哨兵均完好 |

两种写法在同一官方运行时、同一输入、同一份脚本中对照。文档补丁记录可复用的写法。 [复现脚本](repro.py) · [两种写法的实测](evidence/before.json) · [终端输出](evidence/before.stdout.txt)

补齐 dtype 边界的候选已生成 xpubin，但在独立进程中执行普通写回时仍报设备 719。DMA 对照正常结束，哨兵完好。[候选补丁](candidate.patch) · [候选结果](evidence/candidate.json) · [设备错误日志](evidence/candidate.stderr.txt)

## 最小修改核对

文档 +3/−0。在现有 BF16 说明旁写明局部转换与 LM→GM 描述符搬运。实际行距和 tile 偏移决定写回位置。正文保留设备结果和失败候选，拟合入补丁只增加 3 行。 [两种写回](evidence/before.json) · [候选结果](evidence/candidate.json)

## 验证范围

现有 dtype 候选补丁能通过编译，但普通写回在 P800 同步时报 719。文档方案适用于可以表达为输出描述符的 tile，普通 store 的后端修复仍待完成。 2026-11-29（北京时间），KL3 / P800 单卡，驱动目标 arch=3、warp_size=1。Python 3.10、XPU 版 Torch 2.9.0+cu129、公共 LLVM 22.1.8、设备端 XPU LLVM 19（SDK 20261012）。 [官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

在官方基线的独立工作树根目录，用 `git apply --check /path/to/fix.patch` 可检查补丁。
