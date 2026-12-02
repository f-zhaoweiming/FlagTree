import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="flagtree-repro-"))

"""Inspect the actual specialization cache using JIT warmup, which compiles without dispatch."""
import hashlib
import torch
import triton
import triton.language as tl


@triton.jit
def add_one(x, out, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(out + i, tl.load(x + i) + 1)


def probe():
    x = torch.empty(128, dtype=torch.float32)
    y = torch.empty_like(x)
    # Retain callbacks through the measurement so CPython cannot reuse their addresses.
    grids = [(4,)] * 4 + [lambda meta: (4,) for _ in range(4)]
    entries = []
    for grid in grids:
        compiled = add_one.warmup(x, y, 32, grid=grid, num_warps=4, num_stages=1)
        store = add_one.device_caches[torch.cuda.current_device()][0]
        entries.append({"grid": "callback" if callable(grid) else "tuple",
                        "cache_size": len(store), "keys": list(map(str, store)),
                        "binary_sha256": hashlib.sha256(compiled.asm["xpubin"]).hexdigest()})
    return entries



if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(61)
    print(json.dumps(probe(), indent=2, default=str))
