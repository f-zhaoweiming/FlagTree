import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="flagtree-repro-"))

"""Interleave KL3 sigmoid and vendor eager timings on the same FP32 input."""
import statistics
import torch
import triton
import triton.language as tl


@triton.jit
def sigmoid(x, y, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y + i, 1.0 / (1.0 + tl.exp(-tl.load(x + i))))


def probe():
    x = torch.linspace(-3, 3, 2048 * 2048).cuda()
    y = torch.empty_like(x)
    def compiled():
        return sigmoid[(512,)](x, y, 8192, num_warps=8, num_stages=1, is_sdnn=False)
    def eager():
        return torch.sigmoid(x)
    for _ in range(5):
        compiled()
        eager()
    torch.cuda.synchronize()
    samples = {"kernel": [], "eager": []}
    for trial in range(16):
        order = [("kernel", compiled), ("eager", eager)]
        for name, fn in (order if trial % 2 == 0 else reversed(order)):
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            samples[name].append(a.elapsed_time(b) * 1000)
    return dict(max_abs=(y.cpu()-eager().cpu()).abs().max().item(), samples_us=samples,
                median_us={name: statistics.median(v) for name, v in samples.items()})



if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(61)
    print(json.dumps(probe(), indent=2, default=str))
