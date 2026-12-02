import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="flagtree-repro-"))

"""Compile and launch the same reduction on a CUDA facade target and on the active driver target."""
import triton
import torch
import triton.language as tl

@triton.jit
def gm_mask(a, o, N: tl.constexpr, B: tl.constexpr, CLAMP: tl.constexpr):
    i = tl.arange(0, B)
    if CLAMP:
        addr = tl.where(i < N, i, 0)
    else:
        addr = i
    v = tl.load(a + addr, mask=i < N, other=0.0)
    tl.store(o, tl.sum(v, 0))

def probe():
    from triton.backends.compiler import GPUTarget
    from triton.backends.xpu.compiler import XPUBackend
    from triton.compiler.compiler import ASTSource
    from triton.runtime import driver
    rows = []
    for target in (GPUTarget('cuda', 86, 32), driver.active.get_current_target()):
        row = {'requested': str(target), 'resolved': str(XPUBackend(target).target)}
        try:
            src = ASTSource(gm_mask, {'a': '*fp32', 'o': '*fp32', 'N': 'constexpr', 'B': 'constexpr', 'CLAMP': 'constexpr'}, {'N': 33, 'B': 64, 'CLAMP': False})
            kernel = triton.compile(src, target=target, options={'num_warps': 4, 'num_stages': 1})
            x = torch.arange(1, 65, dtype=torch.float32, device='cuda')
            y = torch.zeros(1, device='cuda')
            kernel[1, 1, 1](x, y)
            row['sum'] = float(y.item())
        except Exception as e:
            row['error'] = str(e)
        rows.append(row)
    return rows


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(61)
    print(json.dumps(probe(), indent=2, default=str))
