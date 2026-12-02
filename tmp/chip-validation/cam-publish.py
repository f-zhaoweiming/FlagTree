from pathlib import Path
import ast, json, shutil, statistics
root=Path("output/chip-interfaces")
out=root/"实测"
raw=Path("tmp/chip-validation/cam-native-results.json")
data=json.loads(raw.read_text())
rows=data["rows"]
assert len(rows)==24 and len({(r["op"],r["dtype"]) for r in rows})==24
assert data["chip"]=="MLU590-M9" and data["host"]=="tza-0a06-ai02-em9"
passed=[r for r in rows if r["status"]=="pass"]
assert passed
for row in passed:
    assert len(row["samples_us"])==30 and statistics.median(row["samples_us"])==row["p50_us"]
    assert row["outside"]==0 and (row["p50_us"]<=row["p95_us"])
ops=sorted(set(r['op'] for r in rows))
source=Path("tmp/chip-validation/cambricon_ops.py")
ast.parse(source.read_text())
shutil.copyfile(source,out/"cambricon_ops.py")
summary=raw.read_text()
(out/"寒武纪-MLU590-M9-CNRT-CNNL.json").write_text(summary)
count=f"{len(passed)}/{len(rows)}"
node=f"22 节点 {data['physical_card']} 号卡"
p=root/"寒武纪-MLU590-M9.md";s=p.read_text()
marker=" [四芯片优化与实测对照]"
index=s.index(marker)
line=f" {node}已实测 {len(ops)} 个操作 × 3 种精度，{count} 组通过。[逐项速度与精度](实测/寒武纪-MLU590-M9-CNRT-CNNL.json)"
if line not in s:s=s[:index]+line+s[index:]
p.write_text(s)
p=root/"架构与实测.md";s=p.read_text()
s=s.replace("已用已保存的 SSH 登录重登两台；21 节点在采样时 8 卡均有负载，选择 22 节点实测",f"{node}，CNRT {data['cnrt_version']} / CNNL {data['cnnl_version']}。{count} 组通过")
anchor="| P800 / torch."
if "| MLU590-M9 / " not in s:
    lines=[]
    for r in rows:
        if r['op'] in ('cnnlSoftmaxForward_v2','cnnlSquare') and r['status'] in ('pass','mismatch'):
            lines.append(f"| MLU590-M9 / {r['op']} | {r['dtype']} | 40 × 1 × 4097 | {r['p50_us']:.2f} | {r['p95_us']:.2f} | {r['max_abs']:.3g} |")
    pos=s.index(anchor);s=s[:pos]+"\n".join(lines)+"\n"+s[pos:]
note=(f"**寒武纪覆盖。** {node}（PCI {data['pci_address']}），驱动 {data['driver']}。3 个搬运方向逐字节回读；"
      "绝对值、取负、倒数、平方及末维 Softmax 按 FP32、FP16、BF16 分别与 CPU FP64 对照。"
      f"成功组数 {count}。本轮未测 CNNL 矩阵乘、通信及自定义 BANG C 核。"
      "[原始样本及误差](实测/寒武纪-MLU590-M9-CNRT-CNNL.json) · [测试程序](实测/cambricon_ops.py)")
if "**寒武纪覆盖。**" not in s:s=s.replace("**P800 边界。**",note+"\n\n**P800 边界。**")
p.write_text(s)
print(node,count)
print([(r['op'],r['dtype'],r['status'],r.get('p50_us'),r.get('max_abs'),r.get('error')) for r in rows if r['status']!='pass' or r['op']=='cnnlSoftmaxForward_v2'])
