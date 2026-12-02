"""P800 indexed local loads in a masked reduction with multiple rows per core."""

import pytest
import torch
import triton
import triton.language as tl
from triton.runtime import driver


@triton.jit
def _masked_sum(x, mask, out, XBLOCK: tl.constexpr):
    feature_row = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:, None]
    token = tl.arange(0, 32)[None, :]
    batch = feature_row // 32
    feature = feature_row % 32
    valid = (feature_row < 96) & (token < 17)
    value = tl.load(x + (feature + 32 * token + 544 * batch), valid, other=0.)
    weight = tl.load(mask + batch * 17 + token, valid, other=False)
    total = tl.sum(tl.where(valid, value * weight.to(tl.float32), 0.), axis=1)[:, None]
    tl.store(out + feature_row, total, feature_row < 96)


@pytest.mark.parametrize("xblock", [64, 128])
def test_masked_sum_indexed_row_slice(xblock):
    if (not torch.cuda.is_available() or type(driver.active).__module__ != "triton.backends.xpu.driver"
            or driver.active.get_current_target().arch != 3):
        pytest.skip("requires P800")

    # Unique row, token and feature values, with exactly representable FP32 sums.
    x = torch.arange(3 * 17 * 32, dtype=torch.float32).reshape(3, 17, 32)
    token = torch.arange(17)
    mask = torch.stack((token < 17, (token % 3) == 0, token < 0))
    out = torch.empty((3, 32), dtype=x.dtype, device="cuda")
    _masked_sum[(triton.cdiv(96, xblock),)](x.cuda(), mask.cuda(), out, xblock,
                                             resource_kind="cluster", buffer_size_limit=512)
    torch.testing.assert_close(out.cpu(), (x * mask.unsqueeze(-1)).sum(1), rtol=0., atol=0.)
