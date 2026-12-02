import json
import torch
from triton.backends.compiler import GPUTarget
from triton.backends.xpu.compiler import XPUBackend
from triton.runtime import driver
matrix=[]
for alias in (3,86,90):
 target=GPUTarget('cuda',alias,1 if alias==3 else 32)
 try:out=str(XPUBackend(target).target)
 except Exception as e:out=type(e).__name__+': '+str(e)
 matrix.append([alias,out])
print(json.dumps({'devices':torch.cuda.device_count(),'results':matrix}))
