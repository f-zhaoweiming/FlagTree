import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="flagtree-repro-"))

"""Compare two reduction axes on one aligned 8x128 tile, checking all returned elements."""
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def reduce_tile(desc, out, AXIS: tl.constexpr):
    buf = tle.gpu.alloc([8, 128], dtype=tl.float32, scope=tle.gpu.lmem)
    r = tl.broadcast_to(tl.arange(0, 8)[:, None], (8, 128))
    c = tl.broadcast_to(tl.arange(0, 128)[None, :], (8, 128))
    ptr = tle.gpu.local_ptr(buf, (r, c))
    tle.gpu.copy(desc, buf, [8, 128], [0, 0])
    values = tl.load(ptr)
    if AXIS == 1:
        tl.store(out + tl.arange(0, 8), tl.sum(values, 1))
    else:
        tl.store(out + tl.arange(0, 128), tl.sum(values, 0))


def probe():
    host = torch.arange(1024, dtype=torch.float32).reshape(8, 128)
    tensor = host.cuda()
    desc = TensorDescriptor.from_tensor(tensor, block_shape=[8, 128])
    rows = []
    for axis in (1, 0):
        want = host.sum(axis)
        y = torch.full_like(want, -1, device="cuda")
        try:
            reduce_tile[(1,)](desc, y, axis, num_warps=4, num_stages=1)
            torch.cuda.synchronize()
            got = y.cpu()
            row = dict(axis=axis, mismatches=int((got != want).sum()),
                       got=got.tolist(), expected=want.tolist())
            if axis == 0:
                # The LLVM variant reads 16 contiguous floats per core and sums even/odd slots.
                packed = host.reshape(64, 8, 2).sum(1).reshape(128)
                row["matching_local_slot_sums"] = int((got == packed).sum())
            rows.append(row)
        except Exception as exc:
            rows.append(dict(axis=axis, error=str(exc)))
    return rows



if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(61)
    print(json.dumps(probe(), indent=2, default=str))
