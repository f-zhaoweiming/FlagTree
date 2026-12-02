from pathlib import Path
import json, sys
sys.path.insert(0,"work/2026-11-20/issue-root-cause-audit")
from second_host import remote
src=Path("output/chip-interfaces/实测/torch_ops.py").read_text()
argv=["docker","exec","-e","CUDA_VISIBLE_DEVICES=4","-e","XPU_VISIBLE_DEVICES=4","-e","OMP_NUM_THREADS=1","-e","OPENBLAS_NUM_THREADS=1","-e","PYTHONDONTWRITEBYTECODE=1","zhaoweiming-f06-v51e-baseline","timeout","-k","5","580","/data2/zhaoweiming/f06-inductor-model-20261119/venv/bin/python","-B","-c",src,"--device","cuda:0","--chip","P800 OAM","--card","4","--ops","add","mul","maximum","relu","row_sum","softmax","mm","mm_then_relu","transpose_contiguous","cast_float16","cast_float32","--checkpoint","/tmp/chip-interface-20261202-2131.json"]
output=remote(argv,sudo=True,timeout=610)
data=json.loads(output.splitlines()[-1])
assert data['rows'] and data['reported_name']
Path("output/chip-interfaces/实测/P800-PyTorch-常用算子.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
print(data['reported_name'],[(r['dtype'],r['op'],r['status']) for r in data['rows']])
