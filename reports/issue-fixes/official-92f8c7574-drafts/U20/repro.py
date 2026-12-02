import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="flagtree-repro-"))

"""Compare the original and centered official tutorial with independent CPU float64 statistics."""
import triton
import torch
import triton.language as tl
import torch.nn.functional as F

def tutorial():
    from tutorial import _layer_norm_fwd_fused
    m, n = (512, 1024)
    rows = []
    for affine in (False, True):
        torch.manual_seed(61)
        w = (torch.randn(n) * 0.1 if affine else torch.ones(n)).cuda()
        b = (torch.randn(n) * 0.1 if affine else torch.zeros(n)).cuda()
        gen = torch.Generator().manual_seed(61)
        a = torch.randn((m, n), generator=gen).cuda()
        bias = torch.randn((n,), generator=gen).cuda()
        x = 1000 + 0.1 * a + bias
        out = torch.empty_like(x)
        mu = torch.empty(m, device='cuda')
        rs = torch.empty_like(mu)
        _layer_norm_fwd_fused[m,](x, out, w, b, mu, rs, n, n, 0.001, BLOCK_SIZE=n, num_warps=4, num_stages=1)
        want = F.layer_norm(x.cpu().double(), (n,), w.cpu().double(), b.cpu().double(), 0.001)
        mean_err = (mu.cpu().double() - x.cpu().double().mean(1)).abs().max().item()
        got = out.cpu().double()
        rows.append(dict(affine=affine, max_mean_error=mean_err, bad=int((~torch.isclose(got, want, atol=0.0003, rtol=0.0003)).sum()), max_abs=float((got - want).abs().max())))
    return rows
probe = tutorial


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(61)
    print(json.dumps(probe(), indent=2, default=str))
