# P800 KL3 复现包与验证结果

这些回归测试使用 FlagTree [`310295e32`](https://github.com/flagos-ai/FlagTree/commit/310295e328731443f3d56b6ee30ee1def30ec34b)、XPU Release 和 Python 3.10。各组补丁独立应用于同一基线。29 组交付补丁在下表所列范围内完成了 49 个实卡作业，合计 1,072 次执行。跨源码树去重后，1,009 个用例全部通过。下表按组列出执行次数，不能据此推断整模精度、组合补丁效果或所有数据类型的覆盖情况。

- 在 [分项结果](results.csv) 中按组和阶段筛选。官方基线、依赖对照和回归对照均单列，包含预期失败的对照项。最后一列是对应原始回执的 SHA-256，原始回执不在此分支发布。
- [复现包](repro) 内含用例和使用说明。[验证截图](screenshots) 可按组查询。下载后可使用 [SHA256SUMS](SHA256SUMS) 校验文件。
- loops 对应 8 个问题，共用一组结果。M188 的 84 项整数回归来自含另一处修改的组合测试。M197 只验证独立短行路径。各项限制详见相应 Issue 和 PR。

| 组 | 验证范围 | 交付补丁实卡通过数 | 复现包 |
| --- | --- | ---: | --- |
| [U26h](screenshots/U26h.png) | FP16、BF16、FP32 | 94/94 | [U26h-repro.zip](repro/U26h-repro.zip)、[U26h-precision.zip](repro/U26h-precision.zip) |
| [M174](screenshots/M174.png) | FP16、BF16、FP32 | 11/11 | [kl3-raw-tanh-repro.zip](repro/kl3-raw-tanh-repro.zip) |
| [M188](screenshots/M188.png) | 构建与 ABI | 3/3 | [sdnn-repro.zip](repro/sdnn-repro.zip)、[M188-precision.zip](repro/M188-precision.zip) |
| [U38](screenshots/U38.png) | FP16、BF16、FP32 | 40/40 | [U38-repro.zip](repro/U38-repro.zip) |
| [D05](screenshots/D05.png) | FP16、BF16、FP32 | 89/89 | [D05-repro.zip](repro/D05-repro.zip)、[M128-repro.zip](repro/M128-repro.zip) |
| [F17](screenshots/F17.png) | FP32 | 7/7 | [F17-repro.zip](repro/F17-repro.zip)、[F17-precision.zip](repro/F17-precision.zip) |
| [F21](screenshots/F21.png) | FP16、BF16、FP32 | 102/102 | [F21-repro.zip](repro/F21-repro.zip) |
| [F22](screenshots/F22.png) | 编译器类型检查 | 6/6 | [F22-repro.zip](repro/F22-repro.zip)、[F22-precision.zip](repro/F22-precision.zip) |
| [M09](screenshots/M09.png) | 入口名和文件名 | 5/5 | [M09-repro.zip](repro/M09-repro.zip)、[M09-precision.zip](repro/M09-precision.zip) |
| [M128](screenshots/M128.png) | FP16、BF16、FP32、INT8、INT32、布尔 | 245/245 | [kl3-masked-loads-repro.zip](repro/kl3-masked-loads-repro.zip) |
| [M139](screenshots/M139.png) | FP32 | 3/3 | [M139-repro.zip](repro/M139-repro.zip)、[M139-precision.zip](repro/M139-precision.zip) |
| [M168](screenshots/M168.png) | 编译重试 | 3/3 | [M168-repro.zip](repro/M168-repro.zip)、[M168-precision.zip](repro/M168-precision.zip) |
| [M175](screenshots/M175.png) | FP16、BF16、FP32 | 60/60 | [M175-repro.zip](repro/M175-repro.zip)、[empty-cores-repro.zip](repro/empty-cores-repro.zip) |
| [M189](screenshots/M189.png) | 生成依赖和构建 | 3/3 | [M189-repro.zip](repro/M189-repro.zip)、[M189-precision.zip](repro/M189-precision.zip) |
| [M197](screenshots/M197.png) | FP16、BF16、FP32 | 31/31 | [M197-repro.zip](repro/M197-repro.zip) |
| [M68](screenshots/M68.png) | FP16、BF16、FP32 | 25/25 | [M68-repro.zip](repro/M68-repro.zip) |
| [N01](screenshots/N01.png) | FP32 | 3/3 | [N01-repro.zip](repro/N01-repro.zip) |
| [U05](screenshots/U05.png) | FP32 | 5/5 | [U05-repro.zip](repro/U05-repro.zip)、[U05-precision.zip](repro/U05-precision.zip) |
| [U07](screenshots/U07.png) | FP32 | 36/36 | [U07-repro.zip](repro/U07-repro.zip) |
| [U08a](screenshots/U08a.png) | FP16、BF16、FP32 | 3/3 | [U08a-repro.zip](repro/U08a-repro.zip)、[U08a-precision.zip](repro/U08a-precision.zip) |
| [U12](screenshots/U12.png) | 目标解析 | 5/5 | [U12-repro.zip](repro/U12-repro.zip)、[U12-precision.zip](repro/U12-precision.zip) |
| [U13](screenshots/U13.png) | FP16、BF16、FP32 | 11/11 | [U13-U14-repro.zip](repro/U13-U14-repro.zip)、[U13-precision.zip](repro/U13-precision.zip) |
| [U19](screenshots/U19.png) | FP32 | 44/44 | [U19-repro.zip](repro/U19-repro.zip) |
| [U20](screenshots/U20.png) | FP32 | 1/1 | [U20-repro.zip](repro/U20-repro.zip) |
| [U24](screenshots/U24.png) | FP32 | 3/3 | [U24-repro.zip](repro/U24-repro.zip)、[U24-precision.zip](repro/U24-precision.zip) |
| [U26c](screenshots/U26c.png) | FP16、BF16、FP32、INT32 | 30/30 | [U26c-repro.zip](repro/U26c-repro.zip) |
| [U26e](screenshots/U26e.png) | FP16、BF16、FP32 | 138/138 | [U26e-repro.zip](repro/U26e-repro.zip) |
| [U27a](screenshots/U27a.png) | FP16、BF16、FP32 | 13/13 | [U27a-repro.zip](repro/U27a-repro.zip)、[U27a-precision.zip](repro/U27a-precision.zip) |
| [loops](screenshots/loops.png) | FP16、BF16、FP32 | 53/53 | [loops-repro.zip](repro/loops-repro.zip) |
