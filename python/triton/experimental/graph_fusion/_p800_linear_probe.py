"""Isolated numerical and physical-dispatch check for the installed SDK."""
import ctypes
import json
import math
from pathlib import Path
import sys


def main():
    import torch
    from torch.nn import functional as F
    from _p800_linear_sdk import _BIAS, _GELU_BIAS, _Plan, _library, _Unsupported

    device = torch.device(sys.argv[1])
    observer = ctypes.CDLL(None)
    observer.f06_probe_begin.restype = None
    observer.f06_probe_end.restype = ctypes.c_int
    torch.set_num_threads(1)

    def check(m, k, n, gelu):
        # Bound scratch in the probing worker, including the CPU reference.
        largest = 4 * (m*k + n*k + n + m*n)
        if largest > 128 * 1024**2 or largest > torch.cuda.mem_get_info(device)[0] // 4:
            return False
        rng = torch.Generator(device='cpu').manual_seed(117)
        cpu = dict(device='cpu', dtype=torch.float32)
        a = torch.randn(m, k, generator=rng, **cpu)
        w = torch.randn(n, k, generator=rng, **cpu) / math.sqrt(k)
        b = torch.linspace(-.75, .75, n, **cpu)
        reference = F.linear(a, w, b)
        if gelu:
            reference = F.gelu(reference, approximate='none')
        x, weight, bias = a.to(device), w.to(device), b.to(device)
        out = torch.empty((m, n), dtype=torch.float32, device=device)
        plan = _Plan(m, k, n, _GELU_BIAS if gelu else _BIAS)
        stream = torch._C._cuda_getCurrentRawStream(torch.cuda.current_device())
        torch.cuda.synchronize(device)
        observer.f06_probe_begin()
        try:
            plan.run(x, weight, bias, out, stream)
            torch.cuda.synchronize(device)
        finally:
            single_fc = observer.f06_probe_end()
        actual = out.cpu()
        return single_fc and torch.isfinite(actual).all().item() and torch.allclose(
            actual, reference, atol=.0003, rtol=.0003)

    passed = []
    if _library() is not None:
        with torch.inference_mode(), torch.cuda.device(device):
            for key in json.load(sys.stdin):
                try:
                    if check(*key):
                        passed.append(key)
                except (_Unsupported, torch.OutOfMemoryError):
                    continue
    Path(sys.argv[2]).write_text(json.dumps(passed))


if __name__ == '__main__':
    main()
