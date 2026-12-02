# 官方 FlagTree 的 15 项 Issue 与 PR 草稿

以 2026-11-29 核实的官方 main 为基线。15 个独立 Issue 草稿各附在 P800 环境实际运行的脚本、预期和实际结果、定位图及关键中间产物。13 个 PR 草稿中，8 个为源码或打包修复，1 个为局部修复，4 个为调用方绕行文档。[官方基线 92f8c7574](https://github.com/flagos-ai/FlagTree/commit/92f8c7574fafe47bc8ff49294183d5168e01de11)

```mermaid
flowchart LR
    A["15 个 Issue"] --> B["8 个源码或打包修复"]
    A --> C["U26e 对齐局部修复"]
    A --> D["U14、U24、U26b、U26c 绕行文档"]
    A --> E["U16、U19 仅 Issue"]
```

| Issue 草稿 | 标题 | PR 草稿 | P800 对照或待验证事项 |
|---|---|---|---|
| [D03](D03/ISSUE.md) · [附件](attachments/D03.zip) | Equivalent callable grids create new specializations on every warmup | [源码修复](D03/PR.md) | 八次均为 1，二进制保持一致 |
| [M09](M09/ISSUE.md) · [附件](attachments/M09.zip) | Long kernel entry names overflow ELF conversion and assembly-cache basenames | [源码修复](M09/PR.md) | 三项均可运行，三组各 128 个输出均正确。两个长入口均为 128 字节，名称彼此不同 |
| [U05](U05/ISSUE.md) · [附件](attachments/U05.zip) | FP32 scalar tanh returns NaN for saturating inputs | [源码修复](U05/PR.md) | 4/4 通过，饱和区和 ±∞ 返回 ±1。另附负零和极小值的独立对照 |
| [U12](U12/ISSUE.md) · [附件](attachments/U12.zip) | An explicit SM86 CUDA facade target selects an unsupported xpu86 LLVM triple | [源码修复](U12/PR.md) | 相同脚本两路均解析为 KL3，两次输出都是 561 |
| [U13](U13/ISSUE.md) · [附件](attachments/U13.zip) | In-kernel tensor descriptors cannot lower for a pitched BF16 DMA copy | [源码修复](U13/PR.md) | 同一脚本 1/1 通过，复制区和未覆盖的哨兵区均逐位符合参考 |
| [U14](U14/ISSUE.md) · [附件](attachments/U14.zip) | BF16 global store loses its element type during dtype promotion | [绕行文档](U14/PR.md) | 同一脚本切到 DMA 输出，0 个元素超差，前后哨兵均完好 |
| [U16](U16/ISSUE.md) · [附件](attachments/U16.zip) | The local_ptr interface is missing from the exported DSA namespace | 仅 Issue | DSA 等价实现待验证 |
| [U19](U19/ISSUE.md) · [附件](attachments/U19.zip) | FP32 vector sigmoid is slower than Torch eager on 4M elements | 仅 Issue | 同功能的后端提速方案待验证 |
| [U20](U20/ISSUE.md) · [附件](attachments/U20.zip) | FP32 LayerNorm forward loses accuracy for high-offset inputs | [源码修复](U20/PR.md) | 超差 0 个，最大均值误差 3.07560e-5。带仿射前后均通过 |
| [U24](U24/ISSUE.md) · [附件](attachments/U24.zip) | Public FP32 libdevice.exp2 selects an expensive SiLU path | [绕行文档](U24/PR.md) | 同一脚本、同一输入改用 tl.exp，设备时间 0.150、0.147 ms，最大绝对误差由 4.77e-7 变为 0 |
| [U26b](U26b/ISSUE.md) · [附件](attachments/U26b.zip) | Masked local loads lose operand-layout consistency in a reduction | [绕行文档](U26b/PR.md) | 相同脚本中清零后无 mask 读取，BF16/FP16 在 1063 和 2048 列上各 64 行都正确 |
| [U26c](U26c/ISSUE.md) · [附件](attachments/U26c.zip) | Zero-padded descriptor leaves stale local elements after a short copy | [绕行文档](U26c/PR.md) | 同一脚本启用末块清零，两种精度均为 0/64 行错误，首行均为 3185；完整块前后均正确 |
| [U26e](U26e/ISSUE.md) · [附件](attachments/U26e.zip) | Non-last-axis reduction returns local slot sums on an 8×128 tile | [局部源码修复](U26e/PR.md) | 末轴 8/8 行正确，轴 0 仍错 128/128 列且仍逐列吻合错误局部槽位映射 |
| [U27a](U27a/ISSUE.md) · [附件](attachments/U27a.zip) | Three stages produce the wrong pointer address space for a 32-byte tile per core | [源码修复](U27a/PR.md) | 六种配置均成功编译，每组 64 个输出逐行全部正确 |
| [N04](N04/ISSUE.md) · [附件](attachments/N04.zip) | Missing LLVM 19 llvm-link prevents tle.raw payloads from linking | [源码修复](N04/PR.md) | wheel 成员与同版 SDK 的 SHA-256 相同，安装该成员后相同的 8 个用例全部通过 |

13 份补丁已逐项审查改动范围。8 份缩小，U12 增加离线兼容判断，4 份保留原补丁。[最小修改审查与逐项数据](MINIMALITY.md)

## 草稿与附件

每个编号目录均可独立使用。ISSUE.md 和 PR.md 使用 GitHub Mermaid 图解，每图另附可直接打开的 SVG。关键中间产物也节选在正文中。U20 附官方教程前向函数，N04 附原生 payload。发布草稿时，可上传对应编号的附件并将正文中的相对链接指向附件。所有草稿均保存在本地。

源码 PR 的 fix.patch 均已对官方基线独立执行 git apply --check。前后对照使用相同的 repro.py、输入和单张 P800，并分开建立编译缓存。绕行的两种写法由同一脚本直接对比。U16 测量 Python 接口，D03 的最小样例测量 JIT 预热缓存，另有实际发射的 6 项回归。性能计时限定在各自的测试负载。

## 三个影响结论的对照

- U14 的 dtype 候选能生成机器码，普通写回在设备同步时报 719。DMA 写回的数值与哨兵检查通过。[候选实测](U14/evidence/candidate.json)
- U26b 的布局候选可通过编译，使用正值输入后短尾仍各错 64/64 行。显式清零后无 mask 读通过。[两种精度对照](U26b/evidence/candidate.json)
- U26e 的对齐修复使末轴由 8/8 错变为 0/8，轴 0 仍错 128/128。PR 保留后者为开放问题。[两轴实测](U26e/evidence/after.json)

结果文件记录实际运行的脚本和关键模块 SHA-256。基线可读 IR 来自同一提交的诊断构建，数值、错误和时延来自 Release 运行。N04 用组件级 wheel 验证打包成员，U05 另有相同编译配方的原设备库负对照。归档中的日志及源码位置已脱敏。[运行清单](verification.json)
