"""Check the KL3 LayerNorm forward kernel against a CPU float64 reference."""

import json

import torch

from tutorial import _layer_norm_fwd_fused


torch.set_num_threads(1)
torch.manual_seed(61)
rows, columns = 64, 1024
epsilon = 0.001
results = []

for bias, noise in [(1000., 1.), (4096., 0.02), (65536., 0.03)]:
    x = (bias + torch.randn(rows, columns) * noise).cuda()
    output = torch.empty_like(x)
    weight = torch.ones(columns, device="cuda")
    shift = torch.zeros_like(weight)
    mean = torch.empty(rows, device="cuda")
    reciprocal_std = torch.empty_like(mean)
    _layer_norm_fwd_fused[(rows,)](
        x, output, weight, shift, mean, reciprocal_std, columns, columns, epsilon,
        BLOCK_SIZE=columns, num_warps=4, num_stages=1,
    )

    reference = torch.nn.functional.layer_norm(x.cpu().double(), (columns,), None, None, epsilon)
    actual = output.cpu().double()
    matches = torch.isclose(actual, reference, rtol=0.0003, atol=0.0003)
    results.append({
        "bias": bias,
        "bad": int((~matches).sum()),
        "max_abs": float((actual - reference).abs().max()),
    })

print(json.dumps(results))
