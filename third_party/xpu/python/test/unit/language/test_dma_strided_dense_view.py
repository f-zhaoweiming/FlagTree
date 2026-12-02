"""A masked gather produces a dense LM value, including stride-zero other lanes."""
import pytest
import torch
import triton
import triton.language as tl

@triton.jit
def strided_read(a, out, N, STEP: tl.constexpr, B: tl.constexpr, MODE: tl.constexpr):
    r = tl.arange(0, B)
    offset = r * STEP + B * 3
    valid = r < N
    if MODE == 1:
        valid = valid & (r % 3 != 0)
    if MODE == 2:
        valid = valid & (r >= N)
    other = (r % 3 == 0) if a.dtype.element_ty == tl.int1 else (r % 17 - 8)
    value = tl.load(a + offset, valid, other=other)
    tl.store(out + r, value)

@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16, torch.int8, torch.int16, torch.int64, torch.bool])
@pytest.mark.parametrize('step', [-3, -1, 0, 1, 2, 3])
@pytest.mark.parametrize('mode', [0, 1, 2])
@pytest.mark.parametrize('block', [512, 2048])
def test_strided_masked_read(dtype, step, mode, block):
    r = torch.arange(block, dtype=torch.int64)
    data = ((torch.arange(7 * block + 64) % 59 + 3).to(dtype) if dtype != torch.bool
            else torch.arange(7 * block + 64) % 5 == 0)
    valid = r < 129
    if mode == 1:
        valid &= r % 3 != 0
    if mode == 2:
        valid &= r >= 129
    other = (r % 3 == 0) if dtype == torch.bool else (r % 17 - 8).to(dtype)
    expected = torch.where(valid, data[r * step + block * 3], other)
    sentinel = False if dtype == torch.bool else -33
    out = torch.full((block + 64,), sentinel, dtype=dtype, device='cuda')
    strided_read[(1,)](data.cuda(), out, 129, step, block, mode, num_warps=4, num_stages=1, is_sdnn=False)
    actual = out.cpu()
    assert torch.equal(actual[:block], expected)
    assert bool((actual[block:] == sentinel).all())
    if dtype == torch.bool:
        assert bool((actual.view(torch.uint8) <= 1).all())


@triton.jit
def _masked_strided_reduction(src, mask, sums, maxima, width, rows,
                              STEP: tl.constexpr, XBLOCK: tl.constexpr, RBLOCK: tl.constexpr):
    row = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:, None]
    col = tl.arange(0, RBLOCK)[None, :]
    valid = (row < rows) & (col < width)
    selected = tl.load(mask + (row * width + col), valid, other=0) != 0
    # Distinct fallback values expose reads of unwritten or broadcast slots.
    values = tl.load(src + ((row * width + col) * STEP), valid & selected, other=-1. - col)
    tl.store(sums + row, tl.sum(values, axis=1)[:, None], row < rows)
    tl.store(maxima + row, tl.max(values, axis=1)[:, None], row < rows)


@pytest.mark.parametrize('width,step', [(17, 32), (57, 12)])
@pytest.mark.parametrize('pattern', ['full', 'holes', 'empty'])
def test_masked_strided_reduction(width, step, pattern):
    rows = 13
    block = triton.next_power_of_2(width)
    row = torch.arange(rows)[:, None]
    col = torch.arange(block)[None, :]
    active = (col < width).expand(rows, block).clone()
    if pattern == 'holes':
        active &= (row + 2 * col) % 5 != 0
    elif pattern == 'empty':
        active.zero_()
    src = (torch.arange(rows * width * step) % 113 - 56).float()
    slots = ((row * width + col) * step).clamp_max(src.numel() - 1)
    expected = torch.where(active, src[slots], -1. - col)
    sums = torch.empty(rows, dtype=torch.float32, device='cuda')
    maxima = torch.empty_like(sums)
    _masked_strided_reduction[(triton.cdiv(rows, 8),)](
        src.cuda(), active[:, :width].byte().contiguous().cuda(), sums, maxima, width, rows,
        STEP=step, XBLOCK=8, RBLOCK=block, num_warps=4, num_stages=1, is_sdnn=False)
    assert torch.equal(sums.cpu(), expected.sum(1))
    assert torch.equal(maxima.cpu(), expected.amax(1))


@triton.jit
def _projected_load(src, out, REPEAT: tl.constexpr, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if REPEAT:
        offset = ((x // 16) % 3) * 64 + (x // 48) % 64 + 192 * (x // 6144)
    else:
        offset = x % 48 + 64 * (x // 6144)
    tl.store(out + x, tl.load(src + offset))


@pytest.mark.parametrize('repeat', [False, True])
def test_unmasked_projected_row_addresses(repeat):
    block = 32768
    x = torch.arange(block, dtype=torch.int64)
    if repeat:
        index = ((x // 16) % 3) * 64 + (x // 48) % 64 + 192 * (x // 6144)
    else:
        index = x % 48 + 64 * (x // 6144)
    # A wrong bulk read lands in distinguishable padding on the final tile.
    source = torch.arange(int(index.max()) + 65, dtype=torch.float32)
    out = torch.empty(block, dtype=torch.float32, device='cuda')
    _projected_load[(1,)](source.cuda(), out, repeat, block, num_warps=4, num_stages=1, is_sdnn=False)
    torch.testing.assert_close(out.cpu(), source[index], rtol=0, atol=0)
