import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.language.extra.xpu import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _regular(src, dst, N: tl.constexpr):
    i = tl.arange(0, N)
    tl.store(dst + i, libdevice.tanh(tl.load(src + i)))


@triton.jit
def _local(src, dst, M: tl.constexpr, N: tl.constexpr):
    buf = tle.gpu.alloc([M, N], dtype=tl.float32, scope=tle.gpu.lmem)
    rows = tl.broadcast_to(tl.arange(0, M)[:, None], (M, N))
    cols = tl.broadcast_to(tl.arange(0, N)[None, :], (M, N))
    ptr = tle.gpu.local_ptr(buf, (rows, cols))
    tle.gpu.copy(src, buf, [M, N], [0, 0])
    tl.store(ptr, libdevice.tanh(tl.load(ptr)))
    tle.gpu.copy(buf, dst, [M, N], [0, 0])


@pytest.mark.parametrize("local", [False, True], ids=["regular", "tle"])
@pytest.mark.parametrize("scalar", [False, True], ids=["default", "scalar"])
def test_kl3_tanh_saturation(local, scalar):
    if not torch.cuda.is_available():
        pytest.skip("requires P800")
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != 3 or target.warp_size != 1:
        pytest.skip("requires KL3")
    values = [-float("inf"), -100., -16., -1., -0., 0., 1., 16., 100., float("inf"),
              float("nan"), -(2. ** -26), 2. ** -26, -(2. ** -12), 2. ** -12, 0.125]
    n = 1024 if local else 128
    x = torch.tensor(values, dtype=torch.float32).repeat(n // len(values))
    xpu = x.cuda()
    out = torch.full_like(xpu, -7.)
    if local:
        src, dst = [TensorDescriptor.from_tensor(t.reshape(8, 128), [8, 128]) for t in (xpu, out)]
        _local[(1,)](src, dst, 8, 128, isCloseVectorization=scalar, num_warps=8, num_stages=1)
    else:
        _regular[(1,)](xpu, out, n, isCloseVectorization=scalar, num_warps=4)
    got = out.cpu()
    expected = x.double().tanh().float()
    torch.testing.assert_close(got, expected, rtol=2e-6, atol=1e-7, equal_nan=True)
    if scalar:
        # Absolute tolerance hides wrong zero signs and tiny values erased to zero.
        small = x.abs() <= 2. ** -12
        assert torch.equal(got[small].view(torch.int32), x[small].view(torch.int32))


if __name__ == "__main__":
    import sys
    torch.manual_seed(61)
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", "--tb=short", *sys.argv[1:]]))
