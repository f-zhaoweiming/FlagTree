import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="flagtree-repro-"))

"""Record the actual XPU DSA namespace and the lookup result."""
from triton.experimental.tle.language import dsa


def probe():
    return dict(module=dsa.__file__, exports=dsa.__all__, local_ptr=hasattr(dsa, "local_ptr"))



if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(61)
    print(json.dumps(probe(), indent=2, default=str))
