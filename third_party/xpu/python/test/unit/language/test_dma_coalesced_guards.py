"""Coalescing proofs must preserve tails, holes, gathers and index wrap."""
import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def guarded_copy(src, dst, n, B: tl.constexpr, MODE: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < n
    index = i
    if MODE == 1:
        valid = valid & (i % 7 != 3)
    elif MODE == 2:
        index = i % 17
    elif MODE == 3:
        index = 2 * B - 1 - i
    elif MODE == 4:
        # Exercise a narrow integer's wrap without any invalid allocation.
        index = (i + 120).to(tl.int8).to(tl.int32) + 128
    elif MODE == 5:
        valid = tl.cast(i, tl.uint32) < tl.cast(n, tl.uint32)
    elif MODE == 6:
        valid = i >= n
    value = tl.load(src + index, valid, other=0)
    tl.store(dst + i, value, valid)


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32, torch.bfloat16])
@pytest.mark.parametrize('mode', list(range(7)))
def test_coalesced_dma_guard(dtype, mode):
    block = 256
    cpu = (torch.arange(2 * block + 128) % 59 - 20).to(dtype)
    data = cpu.cuda()
    index = torch.arange(2 * block)
    gather = (index % 17 if mode == 2 else 2 * block - 1 - index if mode == 3
              else (index + 120).to(torch.int8).int() + 128 if mode == 4 else index)
    for n in (0, 1, 255, 256, 257, 511, 512):
        output = torch.full((2 * block + 128,), -73, dtype=dtype, device='cuda')
        guarded_copy[(2,)](data, output[64:], n, block, mode, num_warps=8,
                           num_stages=1, is_sdnn=False)
        valid = index < n
        if mode == 1:
            valid &= index % 7 != 3
        elif mode == 6:
            valid = index >= n
        expected = torch.full_like(cpu, -73)
        expected[64:64 + 2 * block][valid] = cpu[gather[valid]]
        assert torch.equal(output.cpu(), expected)


@triton.jit
def segmented_copy(src, weights, dst, n, limit, ROWS: tl.constexpr, MODE: tl.constexpr, CONTIGUOUS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)[:, None]
    lane = tl.arange(0, 32)[None, :]
    if CONTIGUOUS:
        col = lane
    else:
        col = tl.max_contiguous((lane // 16) * 32 + lane % 16, (1, 16))
    valid = row < n
    if MODE == 1:
        valid = valid & (col < limit)
    elif MODE == 2:
        valid = valid & (col % 7 != 3)
    elif MODE == 3:
        valid = valid & (col >= limit)
    value = tl.load(src + row * 64 + col, valid, other=0).to(tl.float32)
    value += tl.load(weights + col).to(tl.float32)
    tl.store(dst + row * 64 + col, value, valid)


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32, torch.bfloat16])
@pytest.mark.parametrize('mode', range(4))
@pytest.mark.parametrize('contiguous', [False, True])
def test_segmented_dma_preserves_gaps_and_predicates(dtype, mode, contiguous):
    rows = 65
    cpu = (torch.arange(rows * 64) % 59 - 20).to(dtype).reshape(rows, 64)
    data = cpu.cuda()
    weights_cpu = (torch.arange(64) % 13 - 6).to(dtype)
    weights = weights_cpu.cuda()
    columns = torch.arange(64)
    for limit in (0, 1, 15, 16, 33, 47, 48):
        output = torch.full((rows * 64 + 128,), -73, dtype=dtype, device='cuda')
        segmented_copy[(2,)](data, weights, output[64:], rows, limit, 64, mode, contiguous,
                            num_warps=8, num_stages=1, is_sdnn=False)
        valid = columns < 32 if contiguous else (columns % 32) < 16
        if mode == 1:
            valid &= columns < limit
        elif mode == 2:
            valid &= columns % 7 != 3
        elif mode == 3:
            valid &= columns >= limit
        expected = torch.full_like(output.cpu(), -73)
        expected[64:-64].reshape(rows,64)[:,valid] = cpu[:,valid] + weights_cpu[valid]
        assert torch.equal(output.cpu(), expected)


@triton.jit
def _transpose_rows_masked(src, dst, n, TOKENS: tl.constexpr, HEADS: tl.constexpr,
                           WIDTH: tl.constexpr, HOLES: tl.constexpr, BLOCK: tl.constexpr,
                           UNMASKED: tl.constexpr = False):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = i // WIDTH % TOKENS
    head = i // (TOKENS * WIDTH) % HEADS
    batch = i // (TOKENS * HEADS * WIDTH)
    offset = ((batch * TOKENS + token) * HEADS + head) * WIDTH + i % WIDTH
    if UNMASKED:
        tl.store(dst + i, tl.load(src + offset))
    else:
        active = i < n
        read = active
        write = active
        if HOLES:
            read = active & (i % 7 != 3)
            write = active & (i % 11 != 5)
        value = tl.load(src + offset, read, other=-123.)
        tl.store(dst + i, value, write)


@pytest.mark.parametrize('tokens,heads,width', [(41, 12, 64), (19, 5, 32)])
@pytest.mark.parametrize('holes', [False, True])
@pytest.mark.parametrize('buffer_bytes', [512, 1024])
def test_masked_transpose_coalesces_subrows(tokens, heads, width, holes, buffer_bytes):
    import re
    from pathlib import Path
    from triton.runtime.cache import get_cache_manager

    block = 32768
    batches = triton.cdiv(block + 2 * width, tokens * heads * width)
    src = torch.arange(batches * tokens * heads * width, dtype=torch.float32).reshape(batches, tokens, heads, width)
    reference = src.transpose(1, 2).contiguous().flatten()
    data = src.cuda()
    sentinel = -77.
    indices = torch.arange(reference.numel())
    for n in (0, 1, width - 1, width, width + 1, block - 1, block + 1, reference.numel()):
        dst = torch.full((reference.numel() + 128,), sentinel, device='cuda', dtype=torch.float32)
        kernel = _transpose_rows_masked[(triton.cdiv(reference.numel(), block),)](
            data, dst[64:], n, tokens, heads, width, holes, block,
            num_warps=4, num_stages=1, is_sdnn=False, buffer_size_limit=buffer_bytes)
        expect = torch.full_like(dst, sentinel, device='cpu')
        write = indices < n
        value = reference
        if holes:
            write &= indices % 11 != 5
            value = reference.masked_fill(indices % 7 == 3, -123.)
        expect[64:-64][write] = value[write]
        assert torch.equal(dst.cpu(), expect)
    # Check every bulk read site as well as the exact masked behavior above.
    path = get_cache_manager(kernel.hash).get_file(kernel.name + '.dma.llir')
    llvm = Path(path).read_text() if path else kernel.asm['llir']
    sizes = re.findall(r'call void @llvm\.xpu\.gm2lm_v3\([^\n]*, i32 (\d+)\)', llvm)
    # The compiler can retile a large two-mask gather to fit the LM stack.
    # Count read sites in the emitted packet. The cross-row test below also
    # checks that the requested packet size reaches the device for both masks.
    packet_bytes = kernel.metadata.buffer_size_limit
    if not holes:
        assert packet_bytes == buffer_bytes
    assert [int(size) for size in sizes if int(size) > 4] == [width * 4] * (packet_bytes // (4 * width))


@pytest.mark.parametrize('tokens,heads,width', [(40, 12, 64), (24, 5, 32)])
@pytest.mark.parametrize('buffer_bytes', [1024, 2048])
def test_unmasked_transpose_preserves_row_hint(tokens, heads, width, buffer_bytes):
    import math
    import re

    block = 32768
    elements = math.lcm(block, tokens * heads * width)
    source = torch.arange(elements, dtype=torch.float32).reshape(-1, tokens, heads, width)
    out = torch.full((elements + 128,), -77., dtype=torch.float32, device='cuda')
    kernel = _transpose_rows_masked[(elements // block,)](
        source.cuda(), out[64:], elements, tokens, heads, width, False, block,
        UNMASKED=True, is_sdnn=False, buffer_size_limit=buffer_bytes)
    expected = torch.full((elements + 128,), -77., dtype=torch.float32)
    expected[64:-64] = source.transpose(1, 2).flatten()
    assert torch.equal(out.cpu(), expected)
    assert width * source.element_size() <= kernel.metadata.buffer_size_limit <= buffer_bytes
    loads = re.findall(r'call void @llvm\.xpu\.gm2lm_v3\([^\n]*?, i32 (\d+)\)', kernel.asm['llir'])
    row_bytes = width * source.element_size()
    assert loads.count(str(row_bytes)) == kernel.metadata.buffer_size_limit // row_bytes
    assert loads.count(str(source.element_size())) <= 1


@triton.jit
def _shifted_unmasked_rows(src, dst, delta, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK) + tl.load(delta)
    offset = (i // WIDTH % 4) * (2 * WIDTH) + i % WIDTH
    tl.store(dst + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK), tl.load(src + offset))


def test_unmasked_rows_signed_and_wrapping_indices():
    width, block, center = 32, 32768, 256
    host = torch.arange(2 * center, dtype=torch.float32)
    src = host.cuda()
    base = torch.arange(block, dtype=torch.int32)
    for shift in (0, 1, -1, -width, 2**31 - width):
        delta = torch.tensor(shift, device='cuda', dtype=torch.int32)
        dst = torch.full((block + 2,), -1., device='cuda')
        _shifted_unmasked_rows[(1,)](src[center:], dst[1:], delta, width, block,
                                     num_warps=4, num_stages=1, is_sdnn=False,
                                     buffer_size_limit=1024)
        i = base + shift
        rows = torch.fmod(torch.div(i, width, rounding_mode='trunc'), 4)
        expected = host[center + rows * (2 * width) + torch.fmod(i, width)]
        got = dst.cpu()
        assert torch.equal(got[1:-1], expected)
        assert got[0] == got[-1] == -1


@triton.jit
def _repeated_rows(src, dst, shift, limit, count, WIDTH: tl.constexpr,
                   HOLES: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    at = i + shift
    # The first and third rows alias. The second row uses a different source.
    row = (at // WIDTH % 3) % 2
    offset = row * WIDTH + at % WIDTH
    valid = at < limit
    if HOLES:
        valid &= i % 7 != 2
    value = tl.load(src + offset, valid, other=-123.)
    tl.store(dst + i, value, i < count)


@pytest.mark.parametrize('width', [32, 64])
@pytest.mark.parametrize('holes', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('buffer_bytes', [512, 1024])
def test_repeated_rows_preserve_masked_lanes(width, holes, dtype, buffer_bytes):
    import re
    from pathlib import Path
    from triton.runtime.cache import get_cache_manager

    block, count, pad = 32768, 1027, 128
    src = (torch.arange(4 * pad) % 251).to(dtype)
    device_src = src.cuda()
    i = torch.arange(count, dtype=torch.int32)
    for shift, limit in [(0, 0), (0, width - 1), (0, width + 1), (0, count),
                         (-17, 99), (3, 129), (0, count - 1),
                         (2**31 - 64, -1), (-64, -1)]:
        at = i + shift
        row = torch.div(at, width, rounding_mode='trunc').fmod(3).fmod(2)
        valid = at < limit
        if holes:
            valid &= i % 7 != 2
        output = torch.full((count + 2 * pad,), -77., dtype=dtype, device='cuda')
        kernel = _repeated_rows[(1,)](device_src[pad:], output[pad:], shift, limit, count,
                             width, holes, block, num_warps=4, num_stages=1,
                             is_sdnn=False, buffer_size_limit=buffer_bytes)
        expected = torch.full((count + 2 * pad,), -77., dtype=dtype)
        expected[pad:-pad] = torch.where(valid, src[pad + row * width + at.fmod(width)], -123.)
        assert torch.equal(output.cpu(), expected)
    assert torch.equal(device_src.cpu(), src)

    if not holes and dtype == torch.float32:
        path = get_cache_manager(kernel.hash).get_file(kernel.name + '.dma.llir')
        ir = Path(path).read_text() if path else kernel.asm['llir']
        reads = re.findall(r'call void @llvm\.xpu\.gm2lm_v3\([^\n]*, i32 (\d+)\)', ir)
        # One bulk site per row and a single guarded scalar loop for tails.
        assert sorted(map(int, reads)) == [4] + [4 * width] * (buffer_bytes // (4 * width))


@triton.jit
def _add_repeated_rows(x, bias, out, n, WIDTH: tl.constexpr, HOLES: tl.constexpr,
                       BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // (5 * WIDTH) % 4
    mask = i < n
    read = mask
    if HOLES:
        read = mask & (i % 8 != 3)
    value = tl.load(x + i, mask, other=0.)
    value += tl.load(bias + row * WIDTH + i % WIDTH, read, other=-123.)
    tl.store(out + i, value, mask)


@pytest.mark.parametrize('buffer_bytes', [512, 1024])
@pytest.mark.parametrize('holes', [False, True])
def test_tiled_load_after_repeated_rows(buffer_bytes, holes):
    # Runs of five give all four placements of a row change in a four-row
    # packet. The addition keeps a tiled LM consumer after the masked gather.
    width, block, pad = 64, 32768, 128
    i = torch.arange(2 * block)
    x = (i % 31).float()
    bias = torch.arange(4 * width, dtype=torch.float32)
    value = bias[(i // (5 * width) % 4) * width + i % width]
    if holes:
        value = value.masked_fill(i % 8 == 3, -123.)
    x_dev, bias_dev = x.cuda(), bias.cuda()
    for n in (0, 1, 5 * width - 1, 5 * width + 1, block + 17):
        out = torch.full((2 * block + 2 * pad,), -999., device='cuda')
        kernel = _add_repeated_rows[(2,)](x_dev, bias_dev, out[pad:], n, width, holes,
                                          block, num_warps=4, num_stages=1,
                                          is_sdnn=False, buffer_size_limit=buffer_bytes)
        assert kernel.metadata.buffer_size_limit == buffer_bytes
        expected = torch.full((out.numel(),), -999.)
        expected[pad:pad + n] = (x[:n] + value[:n])
        assert torch.equal(out.cpu(), expected)


@triton.jit
def _periodic_bias(src, dst, shift, limit, count, REPEAT: tl.constexpr,
                   PERIOD: tl.constexpr, HOLES: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    at = i + shift
    offset = (at // REPEAT) % PERIOD
    valid = at < limit
    if HOLES:
        valid &= (i % 9 != 3) & (i // 23 % 5 != 1)
    value = tl.load(src + offset, valid, other=-123.)
    tl.store(dst + i, value, i < count)


@pytest.mark.parametrize('buffer_bytes', [512, 1024])
@pytest.mark.parametrize('holes', [False, True])
@pytest.mark.parametrize('repeat,period', [(1, 1280), (23, 5), (37, 97)])
def test_periodic_bias_keeps_exact_mask(buffer_bytes, holes, repeat, period):
    from pathlib import Path
    import re
    from triton.runtime.cache import get_cache_manager

    block, count, pad = 32768, 1391, 128
    src = torch.arange(2 * period + 1, dtype=torch.float32)
    data = src.cuda()
    i = torch.arange(count, dtype=torch.int32)
    wrap = (period - 1) * repeat
    for shift, limit in [(0, 0), (0, 1), (0, buffer_bytes // 4 - 1),
                         (0, count), (wrap, wrap + 133), (-19, 337),
                         (2**31 - 64, -1)]:
        at = i + shift
        valid = at < limit
        if holes:
            valid &= (i % 9 != 3) & (i // 23 % 5 != 1)
        offset = torch.div(at, repeat, rounding_mode='trunc').fmod(period)
        out = torch.full((count + 2 * pad,), -777., dtype=torch.float32, device='cuda')
        kernel = _periodic_bias[(1,)](data[period:], out[pad:], shift, limit, count,
                                      repeat, period, holes, block, num_warps=4,
                                      num_stages=1, is_sdnn=False, buffer_size_limit=buffer_bytes)
        expected = torch.full_like(out, -777., device='cpu')
        expected[pad:-pad] = torch.where(valid, src[period + offset], -123.)
        assert torch.equal(out.cpu(), expected)
        assert kernel.metadata.buffer_size_limit == buffer_bytes

    if not holes:
        path = get_cache_manager(kernel.hash).get_file(kernel.name + '.dma.llir')
        llvm = Path(path).read_text() if path else kernel.asm['llir']
        sizes = re.findall(r'call void @llvm\.xpu\.gm2lm_v3\([^\n]*, i32 ([^() ,]+)\)', llvm)
        if repeat == 1:
            assert str(buffer_bytes) in sizes
        else:
            # At most two compact spans and one exact lane loop for index wrap.
            assert 1 <= len(sizes) <= 3 and any(size.startswith('%') for size in sizes)


@triton.jit
def _runtime_stride_copy(src, dst, stride_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    stride = tl.load(stride_ptr)
    value = tl.load(src + i * stride, i < n, other=0.)
    tl.store(dst + i, value, i < n)


@pytest.mark.parametrize('buffer_bytes', [512, 1024])
def test_gather_continuity_probe(buffer_bytes):
    block, pad = 32768, 128
    i = torch.arange(1031)
    center = 3 * len(i)
    src = torch.arange(2 * center + 1, dtype=torch.float32)
    data = src.cuda()
    # The same compiled kernel reaches both the bulk and first-gap paths.
    for stride in (1, 3, -2):
        step = torch.tensor(stride, dtype=torch.int32, device='cuda')
        for n in (1, buffer_bytes // 4 - 1, len(i)):
            out = torch.full((len(i) + 2 * pad,), -777., device='cuda', dtype=torch.float32)
            kernel = _runtime_stride_copy[(1,)](data[center:], out[pad:], step, n, block,
                                                num_warps=4, num_stages=1, is_sdnn=False,
                                                buffer_size_limit=buffer_bytes)
            assert kernel.metadata.buffer_size_limit == buffer_bytes
            expected = torch.full_like(out, -777., device='cpu')
            expected[pad:pad + n] = src[center + i[:n] * stride]
            assert torch.equal(out.cpu(), expected)


@triton.jit
def pitched_product(a, packed, dst, limit, WIDTH: tl.constexpr, PITCH: tl.constexpr,
                    BLOCK: tl.constexpr, HOLES: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < limit
    if HOLES:
        valid &= (i % 13 != 0)
    row = i // WIDTH
    col = i % WIDTH
    x = tl.load(a + i, valid, other=0.)
    y = tl.load(packed + PITCH * row + (PITCH-WIDTH) + col, valid, other=0.)
    tl.store(dst + i, x*y, valid)


@pytest.mark.parametrize('width,pitch', [(320, 640), (448, 576)])
@pytest.mark.parametrize('holes', [False, True])
def test_prefix_and_segmented_pitched_product(width, pitch, holes):
    rows, block, guard = 9, 256, 41
    limit = rows * width - 37
    x = (torch.arange(rows * width).float() % 29 - 13) / 8
    packed = (torch.arange(rows * pitch).float() % 41 - 20) / 16
    i = torch.arange(limit)
    valid = (i % 13 != 0) if holes else torch.ones_like(i, dtype=torch.bool)
    expected = torch.full((rows*width + 2*guard,), -921.)
    logical = i[valid]
    expected[guard + logical] = x[logical] * packed[pitch*(logical//width) + pitch-width + logical%width]
    dst = torch.full_like(expected, -921., device='cuda')
    pitched_product[(triton.cdiv(limit,block),)](x.cuda(),packed.cuda(),dst[guard:],limit,width,pitch,block,holes,
                                                num_warps=8,num_stages=1,is_sdnn=False)
    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
