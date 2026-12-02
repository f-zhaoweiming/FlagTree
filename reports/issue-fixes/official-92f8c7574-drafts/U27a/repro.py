import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="flagtree-repro-"))

"""Exercise the streamed K loop, descriptor clamping and tail padding on KL3."""
from pathlib import Path
import json, torch, triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.tools.tensor_descriptor import TensorDescriptor
import os

@triton.jit
def row_sum(ad, od, N, ROWS: tl.constexpr, COLS: tl.constexpr, DTYPE: tl.constexpr, MODE: tl.constexpr, STAGES: tl.constexpr):
    row = tl.program_id(0) * ROWS
    buf = tle.gpu.alloc([ROWS, COLS], dtype=DTYPE, scope=tle.gpu.lmem)
    dst = tle.gpu.alloc([ROWS], dtype=tl.float32, scope=tle.gpu.lmem)
    r = tl.broadcast_to(tl.arange(0, ROWS)[:, None], (ROWS, COLS))
    c = tl.broadcast_to(tl.arange(0, COLS)[None, :], (ROWS, COLS))
    p = tle.gpu.local_ptr(buf, (r, c))
    op = tle.gpu.local_ptr(dst, (tl.arange(0, ROWS),))
    acc = tl.zeros([ROWS], tl.float32)
    for k in tl.range(0, N, COLS, num_stages=STAGES):
        tle.gpu.copy(ad, buf, [ROWS, COLS], [row, k])
        v = tl.load(p)
        acc += tl.sum(v.to(tl.float32), 1)
    tl.store(op, acc)
    tle.gpu.copy(dst, od, [ROWS], [row])

def run():
    os.environ['TRITONXPU_TLE_PIPELINE'] = '1'
    rows = []
    for m, n, rt, ct, spec in [(64, 256, 64, 8, 'thin'), (64, 256, 64, 16, 'normal')]:
        for dt in [torch.float32]:
            x = (torch.arange(n) % 5 + 1).repeat(m, 1)
            x[:, 0] = torch.arange(m) % 11
            want = x.sum(1).float()
            xd = x.to(dt).cuda()
            ad = TensorDescriptor.from_tensor(xd, block_shape=[rt, ct])
            for mode, stages in [(0, 1), (0, 2), (0, 3)]:
                y = torch.full((m,), -999.0, device='cuda')
                od = TensorDescriptor.from_tensor(y, block_shape=[rt])
                row = dict(m=m, n=n, cols=ct, dtype=str(dt), mode=mode, stages=stages)
                try:
                    row_sum[triton.cdiv(m, rt),](ad, od, n, rt, ct, {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}[dt], mode, stages, num_warps=4, num_stages=stages)
                    got = y.cpu()
                    row.update(bad=int((got != want).sum()), first=float(got[0]), expected=float(want[0]))
                except Exception as e:
                    row.update(error=str(e)[-1800:])
                rows.append(row)
    return rows
probe = run


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(61)
    print(json.dumps(probe(), indent=2, default=str))
