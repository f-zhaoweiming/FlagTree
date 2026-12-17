# P800 KL3 回归记录 · M124 与 D03

两组修复均待实卡验证。原环境为 FlagTree [`310295e32`](https://github.com/flagos-ai/FlagTree/commit/310295e328731443f3d56b6ee30ee1def30ec34b)、XPU Release、Python 3.10、P800 KL3。两份复现包仅供离线核对，包内历史说明保留原版本信息。

| 组 | 历史对照 | 仍需验证 |
| --- | --- | --- |
| [M124](repro/M124-repro.zip) | [截图](screenshots/M124.png) 对应原补丁树 `3b17ba0fce9e`。原 FP32 套件 8/8，BF16 扩展 8/8，FP16 标量 4/4，FP16 向量 4 项编译失败。 | 新候选 `7ab1ae201624` 的行距用例离线编译通过 24/24，实卡 24 项待验。与 [PR #1993](https://github.com/flagos-ai/FlagTree/pull/1993) 的完整组合另有 24 项待验。 |
| [D03](repro/D03-repro.zip) | [截图](screenshots/D03.png) 对应缓存补丁树 `57c110dc539c`。回调网格测试 7/7，短块扩展 0/3。基线和缓存补丁的宽 32 用例均出现尾部多写。 | 与 [PR #1998](https://github.com/flagos-ai/FlagTree/pull/1998) 组合的 12 个配置已通过主机回放，静态和回调网格共 24 项待实卡验证。 |

[分项结果](results.csv) 保留原基线和原补丁的测试范围。M124 原补丁的实卡数据不能用来判定新候选已通过。基线追加对照曾出现 NoC 超时，目前无法确认其与写回缺陷的因果关系。

[文件校验值](SHA256SUMS) 可用于核对复现包、截图和结果表。
