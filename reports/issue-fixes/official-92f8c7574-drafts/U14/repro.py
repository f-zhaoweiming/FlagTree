import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="flagtree-repro-"))

"""KL3 paired outputs on identical inputs"""
import triton
import torch
import triton.language as tl
import torch.nn.functional as F
import triton.experimental.tle.language as tle
from triton.tools.tensor_descriptor import TensorDescriptor

@triton.jit
def bf_output(ad, bd, od, out, N: tl.constexpr, R: tl.constexpr, DMA: tl.constexpr):
    row = tl.program_id(0) * R
    data = tle.gpu.alloc([R, N], dtype=tl.bfloat16, scope=tle.gpu.lmem)
    bias = tle.gpu.alloc([N], dtype=tl.bfloat16, scope=tle.gpu.lmem)
    rows = tl.broadcast_to(tl.arange(0, R)[:, None], (R, N))
    cols = tl.broadcast_to(tl.arange(0, N)[None, :], (R, N))
    p = tle.gpu.local_ptr(data, (rows, cols))
    bp = tle.gpu.local_ptr(bias, (tl.arange(0, N),))
    tle.gpu.copy(ad, data, [R, N], [row, 0])
    tle.gpu.copy(bd, bias, [N], [0])
    x = tl.load(p).to(tl.float32) + tl.load(bp)[None, :].to(tl.float32)
    tl.store(p, x.to(tl.bfloat16))
    z = tl.load(p).to(tl.float32)
    u = 0.7978845608028654 * (z + 0.044715 * z * z * z)
    y = z * tl.sigmoid(2.0 * u)
    if DMA:
        tl.store(p, y.to(tl.bfloat16))
        tle.gpu.copy(data, od, [R, N], [row, 0])
    else:
        tl.store(out + (row + rows) * N + cols, y.to(tl.bfloat16))

def bfstore(dma):
    m, n, r = (64, 1024, 4)
    gen = torch.Generator().manual_seed(61)
    x = torch.randn(m, n, generator=gen).bfloat16()
    b = torch.randn(n, generator=gen).bfloat16()
    want = F.gelu((x + b).float(), approximate='tanh').bfloat16()
    ad = TensorDescriptor.from_tensor(x.cuda(), block_shape=[r, n])
    bd = TensorDescriptor.from_tensor(b.cuda(), block_shape=[n])
    rows = []
    for dma in [dma]:
        out = torch.full((m + 2, n), -777.0, dtype=torch.bfloat16, device='cuda')
        y = out[1:-1]
        od = TensorDescriptor.from_tensor(y, block_shape=[r, n])
        try:
            bf_output[m // r,](ad, bd, od, y, n, r, dma, num_warps=4, num_stages=1)
            torch.cuda.synchronize()
            got = y.cpu().float()
            err = abs(got - want.float())
            rows.append(dict(dma=dma, bad=int((~torch.isclose(got, want.float(), rtol=0.003, atol=0.03)).sum()), max_abs=float(err.max()), guard=bool((out[0].cpu() == -777).all() and (out[-1].cpu() == -777).all())))
        except Exception as e:
            rows.append(dict(dma=dma, error=str(e)[-1800:]))
    return rows
if __name__ == "__main__":
    import subprocess
    import sys

    torch.set_num_threads(1)
    torch.manual_seed(61)
    if len(sys.argv) == 2:
        if sys.argv[1] not in ("store", "dma"):
            raise SystemExit("Expected store or dma")
        row = bfstore(sys.argv[1] == "dma")[0]
        print("RESULT " + json.dumps(row), flush=True)
    else:
        rows = []
        for variant in ("store", "dma"):
            # A device launch fault can invalidate the CUDA-compatible context.
            # Keep the second writeback control independent of the first.
            child = subprocess.run([sys.executable, __file__, variant], text=True, capture_output=True)
            print(child.stderr, file=sys.stderr)
            result = next((line[7:] for line in child.stdout.splitlines() if line.startswith("RESULT ")), None)
            if result is None:
                raise RuntimeError(f"{variant} produced no result (exit {child.returncode}): {child.stdout[-600:]}")
            rows.append(json.loads(result))
        print(json.dumps(rows, indent=2))
