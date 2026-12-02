from pathlib import Path
import json
r=Path("output/chip-interfaces")
bench=r/"实测"
rd=lambda n:json.loads((bench/n).read_text())
bu=rd("壁仞-SUPA.json");pu=rd("P800-PyTorch-常用算子.json");xu=rd("P800-XRE.json")
src=[
"# 四款芯片的架构、优化复用与接口实测",
"",
"![相邻词项的最大值与首个索引如何映射到四种架构](图/跨芯片归约复用.png)",
"",
"| 架构图与计算接口 | 手册复核 | 本轮新实测 |",
"|---|---|---|",
"| [寒武纪 MLU590-M9](寒武纪-MLU590-M9.md) | SDK 2.9.0 的 145 份 PDF 全部列入清单 | 此前两台各 8 卡已核实。本轮隔离 VPN 尚未登录，两台 SSH 均超时 |",
"| [壁仞 166M](壁仞-166M.md) | 7 个子包、83 份 PDF，按内容去重 67 份 | SUPA 1.12，0 号卡。8 组通过，3 组指定低精度配置返回不支持 |",
"| [昆仑芯 P800](昆仑芯-P800.md) | XTDK 807 个编号与原 PDF 页逐一相符，另有 XRE 23 项、XDNN 25 项 | 4 号卡上 10 种框架运算 × 3 种精度通过；0 号卡 XRE 复制 9 组逐字节一致；跨步最大值未取得耗时 |",
"| [昇腾 NPU 2201](昇腾-NPU-2201.md) | CANN v9.2.0 API 树 3,243 页，含分类与数据结构 | 依要求跳过 |",
"",
"PDF 清单按文件核对，函数清单按编号或书签核对。重载、张量布局、形状、dtype 和产品版本的组合仍有未运行项。各芯片页可展开到参数限制和手册页码。[复核记录](实测/手册核对.json)",
"",
"## 优化方案的复用范围",
"",
"| 可以共用的部分 | 移植时须重做的部分 | 当前证据 |",
"|---|---|---|",
"| 相邻词项连续读取，沿 token 保存最大值和第一个索引 | 每核 tile、尾块掩码、浮点特殊值与跨核同步 | P800 既有 PIXIE-Splade 池化记录为 171.15 → 9.69 ms，整模 463.08 → 299.34 ms。其余平台保留为候选。[模型基准与对照条件](../../reports/issue-fixes/P800-跨步最大值归约通用优化-20261202.md) |",
"| 搬运与计算可以拆开计时，双缓冲作为候选 | 以每个平台可用的局部容量、搬运指令和事件决定块大小及流水级数 | 本轮只实测单次同步复制。重叠收益还需相同工作量的单缓冲对照 |",
"| 先用厂商矩阵乘作基线，再比较后处理融合 | 矩阵布局、累加精度、输出类型以及回写/跨核交接 | P800 的 eager 矩阵乘与壁仞 FP32 suBLAS 均完成；融合收益须实际对照单次融合与拆分发射 |",
"",
"## 速度与精度",
"",
"每个成功计时的配置预热 5 次，采样 30 次。P50 和 P95 单位均为 µs，含主机调用与等待设备完成。数值基准使用已量化的输入在 CPU 上做 FP64 计算。两个平台使用各自的输入、内存布局和调用层，表中数值用于复现各自的基线。",
"",
"| 芯片 / 入口 | 输入精度 | 形状 | P50 | P95 | 最大绝对误差 |",
"|---|---|---|---:|---:|---:|"]
for row in pu['rows']:
 if row['op'] in ('mm','softmax'):
  shape="256 × 256 × 256" if row['op']=='mm' else "40 × 4097，末维"
  src.append(f"| P800 / torch.{row['op']} | {row['dtype']} | {shape} | {row['p50_us']:.2f} | {row['p95_us']:.2f} | {row['accuracy'][0]['max_abs']:.3g} |")
for row in bu['rows']:
 if row['op'] in ("sublasSgemm","sublasSdot"):
  src.append(f"| 166M / {row['op']} | FP32 | {'256 × 256 × 256' if row['op']=='sublasSgemm' else '65,536 元素'} | {row['p50_us']:.2f} | {row['p95_us']:.2f} | {row['max_abs']:.3g} |")
src+=["","| 复制方向 | P800 XRE · 1 MiB P50 | 166M SUPA · 256 KiB P50 | 校验 |","|---|---:|---:|---|"]
for d in ("H2D","D2H","D2D"):
 x=next(v for v in xu['rows'] if v['bytes']==1048576 and v['op']==d)
 b=next(v for v in bu['rows'] if v['op']=='suMemcpy_'+d)
 src.append(f"| {d} | {x['p50_us']:.2f} | {b['p50_us']:.2f} | P800 逐字节一致；166M 每个有限 FP32 值一致 |")
src+=["","**P800 边界。** 在 7 号卡上，40 × 4097 的 FP32 张量沿第 0 维取最大值和索引。整轮 580 秒超时时，进度停在这项，前五项已完成。在 0 号卡改用框架逐行比较与选择，整轮 70 秒超时，未产生该项耗时或精度。两个时限均为整轮上限；小形状的特殊值测试也没有完成。这些记录保留为待定位项。[原生框架路径进度](实测/P800-PyTorch-跨步归约前.json) · [逐行方案进度](实测/P800-PyTorch-值索引扫描.json)",
"","**壁仞边界。** 256³、列主序、FP32 累加，FP16/BF16 同类型输出的两组 `sublasGemmEx`，以及 BF16 的 `sublasLtMatmul` 配置均返回 15（`SUBLAS_STATUS_NOT_SUPPORTED`）。该结论只覆盖本次布局、算法和描述符。低精度成功路径以及 suDNN、张量原语、通信接口尚无本轮性能数据。",
"","**原始样本。** [P800 框架算子](实测/P800-PyTorch-常用算子.json) · [P800 XRE](实测/P800-XRE.json) · [壁仞 SUPA / suBLAS](实测/壁仞-SUPA.json)。[框架测试程序](实测/torch_ops.py) · [XRE 程序](实测/p800_xre.py) · [SUPA 程序](实测/biren_supa.py)",
"","## 寒武纪连接记录",
"","本机已保留双机的板卡记录和原始 SDK。独立 Ubuntu 虚拟机运行 aTrust 2.5.16.50，通过用户态 NAT 出网；本机 SSH 通过回环端口进入来宾。启动来宾后，宿主默认路由仍经原网卡，ChatGPT 的 HTTPS 探测返回 200。当前网关返回的证书有效期截至 2026-05-21 23:59:59 UTC。尚未取得来宾 VPN 已登录、两台 SSH 同时可用且 Codex 持续在线的联合验证。[双机硬件记录](../pdf/寒武纪两台MLU590-M9核对记录.txt) · [已下载 SDK](sources/Cambricon-SDK-doc_2.9.0.zip)",
"","本机保留[虚拟机启动脚本](../../tmp/chip-vpn-vm/start-guest)、[来宾 aTrust 窗口启动脚本](../../tmp/chip-vpn-vm/open-client)和[两台服务器的 SSH 连接配置](../../tmp/chip-vpn-vm/cambricon-ssh.conf)。别名为 `cambricon-21-vm` 和 `cambricon-22-vm`。",""]
(r/"架构与实测.md").write_text("\n".join(src))
links={"昇腾-NPU-2201":"本轮按要求跳过实机测试。","寒武纪-MLU590-M9":"已保存[双机逐卡记录](../pdf/寒武纪两台MLU590-M9核对记录.txt)和[完整 SDK](sources/Cambricon-SDK-doc_2.9.0.zip)。本轮新测速待隔离 VPN 登录。","壁仞-166M":"0 号卡实测 8 组通过，3 组指定低精度配置返回不支持。[逐项速度与精度](实测/壁仞-SUPA.json)","昆仑芯-P800":"常用框架算子 30 组通过，XRE 传输 9 组逐字节一致；跨步最大值待定位。[逐项框架结果](实测/P800-PyTorch-常用算子.json) · [XRE 结果](实测/P800-XRE.json)"}
for n,intro in links.items():
 p=r/(n+".md");s=p.read_text()
 if "[四芯片优化与实测对照]" not in s:s=s.replace("\n<details>","\n"+intro+" [四芯片优化与实测对照](架构与实测.md)\n\n<details>",1)
 p.write_text(s)
