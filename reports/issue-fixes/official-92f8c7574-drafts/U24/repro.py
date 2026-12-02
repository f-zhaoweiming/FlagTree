import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="flagtree-repro-"))

"""Compare the public scalar exp2 path and the built-in natural exponential in FP32 SiLU."""
import triton
import torch
import triton.language as tl
import math, statistics, time
from triton.language.extra.xpu import libdevice

def measured(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    wall = []
    device = []
    for _ in range(11):
        s, e = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        a = time.perf_counter_ns()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        host = (time.perf_counter_ns() - a) / 1000
        t = s.elapsed_time(e) * 1000
        if math.isfinite(t) and 0 < t < host + 10:
            device.append(t)
        wall.append(host)
    return dict(device_us=statistics.median(device) if device else None, wall_us=statistics.median(wall))

@triton.jit
def silu(x, out, B: tl.constexpr, SLOW: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(x + i)
    if SLOW:
        e = libdevice.exp2(-v * 1.4426950408889634)
    else:
        e = tl.exp(-v)
    tl.store(out + i, v / (1.0 + e))

def ex():
    x = torch.randn((2048 * 2048,), generator=torch.Generator().manual_seed(61)).cuda()
    ref = torch.nn.functional.silu(x)
    y = torch.empty_like(x)
    rows = []
    for mode in (True, False, False, True):

        def fire():
            return silu[512,](x, y, 8192, mode, num_warps=8, num_stages=1)
        kernel = fire()
        torch.cuda.synchronize()
        rows.append(dict(public_exp2=mode, max_abs=float((y.cpu() - ref.cpu()).abs().max()), time=measured(fire)))
    return rows
probe = ex


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(61)
    print(json.dumps(probe(), indent=2, default=str))
