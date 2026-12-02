from pathlib import Path
import hashlib, json, math, shutil, statistics
base=Path('output/chip-interfaces')
folder=base/'实测'
basic=json.loads((folder/'寒武纪-MLU590-M9-CNRT-CNNL.json').read_text())
source=Path('tmp/chip-validation/cam-gemm-result.json')
gemm=json.loads(source.read_text())
rows=gemm['rows']
assert basic['host']==gemm['host'] and basic['pci_address']==gemm['pci_address']
assert len(rows)==3 and {r['dtype'] for r in rows}=={'float32','float16','bfloat16'}
for r in rows:
 assert r['op']=='cnnlMatMul_v2' and r['status']=='pass' and r['outside']==0 and r['elements']==65536
 assert len(r['samples_us'])==30 and r['p50_us']==statistics.median(r['samples_us'])
 assert r['p95_us']==sorted(r['samples_us'])[math.ceil(30*.95)-1]
assert gemm['shared'] and gemm['pretest_samples'][0]['util']==gemm['pretest_samples'][1]['util']==100
assert basic['pretest_card']['memory_MiB']==basic['pretest_card']['util']==0
shutil.copyfile(source,folder/'寒武纪-MLU590-M9-GEMM.json')
shutil.copyfile('tmp/chip-validation/cambricon_ops.py',folder/'cambricon_ops.py')
p=base/'寒武纪-MLU590-M9.md';s=p.read_text().replace('8 个操作 × 3 种精度，24/24 组通过。','8 个操作 × 3 种精度，24/24 组通过。另在共享负载下补测矩阵乘，3/3 组通过。[矩阵乘原始样本](实测/寒武纪-MLU590-M9-GEMM.json)')
p.write_text(s)
p=base/'架构与实测.md';s=p.read_text().replace('24/24 组通过 |','空闲卡 24/24 组通过，共享负载矩阵乘 3/3 组通过 |').replace('两个平台使用各自的输入','各平台使用各自的输入').replace('本轮未测 CNNL 矩阵乘、通信及自定义 BANG C 核。','另测 CNNL 矩阵乘，见下表。通信、自定义 BANG C 核及未列出的其他接口待测。')
anchor='**P800 边界。**'
text=['**寒武纪矩阵乘（共享负载）。** 22 节点物理 1 号卡，256 × 256 × 256，FP32 累加、关闭 TF32。测试前两次及测试后利用率均为 100%，已有显存占用 17,740 MiB。使用 CNRT 返回的最低队列优先级 7，3 组均通过 CPU FP64 对照。这组耗时包含排队，单列用于复现共享环境。[逐次样本与负载记录](实测/寒武纪-MLU590-M9-GEMM.json)','','| 输入与输出精度 | P50（µs） | P95（µs） | 最大绝对误差 | 超差 / 元素 |','|---|---:|---:|---:|---:|']
for r in rows:text.append(f"| {r['dtype']} | {r['p50_us']:.2f} | {r['p95_us']:.2f} | {r['max_abs']:.3g} | 0 / 65,536 |")
s=s.replace(anchor,'\n'.join(text)+'\n\n'+anchor,1)
p.write_text(s)
