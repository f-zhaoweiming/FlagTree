import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="flagtree-repro-"))

"""Compile identical kernels with two symbol lengths. Preserve the stage and exception."""
import importlib.util
import os
import traceback
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def probe():
    rows = []
    for index, name in enumerate(("short_kernel", "kernel_" + "x" * 221, "kernel_" + "x" * 280)):
        path = Path(os.environ["TRITON_CACHE_DIR"]) / f"input_{index}.py"
        path.write_text(f"""import triton
import triton.language as tl

@triton.jit
def {name}(x, y):
    i = tl.arange(0, 128)
    tl.store(y + i, tl.load(x + i) + 1)
""")
        spec = importlib.util.spec_from_file_location(f"name_probe_{index}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        item = {"length": len(name), "name_max": os.pathconf(os.environ["TRITON_CACHE_DIR"], "PC_NAME_MAX")}
        try:
            kernel = triton.compile(ASTSource(getattr(module, name), {"x": "*fp32", "y": "*fp32"}),
                                    target=GPUTarget("cuda", 3, 1), options={"num_warps": 4})
            item["binary_bytes"] = len(kernel.asm["xpubin"])
            item["entry"] = kernel.metadata.name
            item["original_name"] = getattr(kernel.metadata, "original_name", None)
            x = torch.arange(128, dtype=torch.float32, device="cuda")
            y = torch.full_like(x, -1)
            kernel[(1, 1, 1)](x, y)
            item["mismatches"] = int((y.cpu() != torch.arange(128) + 1).sum())
        except Exception as exc:
            item.update(errno=getattr(exc, "errno", None), error=str(exc), trace=traceback.format_exc())
        rows.append(item)
    return rows



if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(61)
    print(json.dumps(probe(), indent=2, default=str))
