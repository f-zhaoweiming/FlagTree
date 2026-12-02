import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="flagtree-repro-"))

"""Replay a masked LM load and an explicitly zeroed unmasked load on streamed descriptor tails."""
import triton
import torch
import triton.language as tl
import torch.nn.functional as F
import triton.experimental.tle.language as tle
from triton.tools.tensor_descriptor import TensorDescriptor

@triton.jit
def row_sum(ad, od, N, ROWS: tl.constexpr, COLS: tl.constexpr, DTYPE: tl.constexpr, MODE: tl.constexpr):
    row = tl.program_id(0) * ROWS
    buf = tle.gpu.alloc([ROWS, COLS], dtype=DTYPE, scope=tle.gpu.lmem)
    dst = tle.gpu.alloc([ROWS], dtype=tl.float32, scope=tle.gpu.lmem)
    r = tl.broadcast_to(tl.arange(0, ROWS)[:, None], (ROWS, COLS))
    c = tl.broadcast_to(tl.arange(0, COLS)[None, :], (ROWS, COLS))
    p = tle.gpu.local_ptr(buf, (r, c))
    op = tle.gpu.local_ptr(dst, (tl.arange(0, ROWS),))
    acc = tl.zeros([ROWS], tl.float32)
    for k in tl.range(0, N, COLS):
        if MODE == 1:
            if k + COLS > N:
                tl.store(p, tl.zeros([ROWS, COLS], DTYPE))
        tle.gpu.copy(ad, buf, [ROWS, COLS], [row, k])
        if MODE == 2:
            v = tl.load(p, mask=k + c < N, other=0.0)
        else:
            v = tl.load(p)
        acc += tl.sum(v.to(tl.float32), 1)
    tl.store(op, acc)
    tle.gpu.copy(dst, od, [ROWS], [row])

def run():
    rows = []
    for n, pitch in [(1063, 1088), (2048, 2048)]:
        for dtype in (torch.bfloat16, torch.float16):
            host = torch.zeros((64, pitch), dtype=dtype)
            host[:, :n] = (torch.arange(n) % 5 + 1).to(dtype)
            host[:, 0] = (torch.arange(64) % 11).to(dtype)
            want = host[:, :n].float().sum(1)
            storage = host.pin_memory().cuda(non_blocking=True)
            desc = TensorDescriptor.from_tensor(storage[:, :n], [64, 1024], padding='zero')
            for mode in (2, 1):
                y = torch.full((64,), -999.0).pin_memory().cuda(non_blocking=True)
                out = TensorDescriptor.from_tensor(y, [64])
                row = dict(n=n, pitch=pitch, mode=mode, dtype=str(dtype))
                try:
                    torch.cuda.synchronize()
                    row_sum[1,](desc, out, n, 64, 1024, getattr(tl, str(dtype).split('.')[-1]), mode, num_warps=4, num_stages=1)
                    torch.cuda.synchronize()
                    got = y.cpu()
                    row.update(bad=int((got != want).sum()), first=float(got[0]), expected=float(want[0]))
                except Exception as exc:
                    row['error'] = str(exc)
                rows.append(row)
    return rows
probe = run


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(61)
    print(json.dumps(probe(), indent=2, default=str))
