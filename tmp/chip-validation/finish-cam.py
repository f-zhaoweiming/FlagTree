from pathlib import Path
import json, statistics, shutil, re
out=Path('output/chip-interfaces')
bench=out/'实测'
new=json.loads(Path('tmp/chip-validation/cam-all-results.json').read_text())
old=json.loads((bench/'寒武纪-MLU590-M9-CNRT-CNNL.json').read_text())
rows=new["rows"]; good=[r for r in rows if r["status"]=="pass"]
assert len(rows)==len(set((r["dtype"],r["op"]) for r in rows))==27 and len(good)>=24
for row in good:
 assert len(row['samples_us'])==30
 assert statistics.median(row['samples_us'])==row['p50_us'] and row['outside']==0
assert new['pretest_card']['util']==0 and new['pretest_card']['memory_MiB']==0
assert new["host"]==old["host"]
# Save the first independent run as well as the latest sample set.
(bench/"寒武纪-CNRT-CNNL-首轮.json").write_text(json.dumps(old,indent=2,ensure_ascii=False)+"\n")
(bench/"寒武纪-MLU590-M9-CNRT-CNNL.json").write_text(json.dumps(new,indent=2,ensure_ascii=False)+"\n")
shutil.copyfile("tmp/chip-validation/cambricon_ops.py",bench/"cambricon_ops.py")
count=f"{len(good)}/27"
p=out/"寒武纪-MLU590-M9.md";s=p.read_text()
s=re.sub(r'22 节点 \d+ 号卡已实测 \d+ 个操作 × 3 种精度，\d+/\d+ 组通过',f"22 节点 {new['physical_card']} 号卡已实测 9 个操作 × 3 种精度，{count} 组通过",s)
p.write_text(s)
p=out/"架构与实测.md";s=p.read_text()
s=s.replace("24/24 组通过",f"{count} 组通过")
s=s.replace(f"22 节点 {old['physical_card']} 号卡",f"22 节点 {new['physical_card']} 号卡")
s=s.replace(old['pci_address'],new['pci_address'])
s="\n".join(line for line in s.split("\n") if not line.startswith("| MLU590-M9 / "))
lines=[]
for row in rows:
 if row['op'] in ('cnnlSoftmaxForward_v2','cnnlMatMul_v2') and row['status'] in ('pass','mismatch'):
  shape="256 × 256 × 256" if row['op']=='cnnlMatMul_v2' else "40 × 1 × 4097"
  lines.append(f"| MLU590-M9 / {row['op']} | {row['dtype']} | {shape} | {row['p50_us']:.2f} | {row['p95_us']:.2f} | {row['max_abs']:.3g} |")
s=s.replace("| P800 / torch.","\n".join(lines)+"\n| P800 / torch.",1)
s=s.replace("绝对值、取负、倒数、平方及末维 Softmax","绝对值、取负、倒数、平方、末维 Softmax 和 256³ 矩阵乘")
s=s.replace("本轮未测 CNNL 矩阵乘、通信及自定义 BANG C 核。","矩阵乘选择 FP32 累加，关闭 TF32。通信、自定义 BANG C 核及其他未列接口仍待测。")
s=s.replace("成功组数 24/24。",f"成功组数 {count}。")
s=s.replace("[原始样本及误差](实测/寒武纪-MLU590-M9-CNRT-CNNL.json)","[原始样本及误差](实测/寒武纪-MLU590-M9-CNRT-CNNL.json) · [首轮独立采样](实测/寒武纪-CNRT-CNNL-首轮.json)")
s=s.replace("两个平台使用各自的输入","各平台使用各自的输入")
notes=[f"{r['op']}/{r['dtype']}（{r.get('error',r['status'])}）" for r in rows if r['status']!='pass']
if notes:s=s.replace(f"成功组数 {count}。",f"成功组数 {count}。其他配置："+"、".join(notes)+"。")
p.write_text(s)
print(count,new['physical_card'],new['pci_address'],[(r['dtype'],r['status'],r.get('p50_us'),r.get('max_abs'),r.get('error')) for r in rows if r['op']=='cnnlMatMul_v2'])
