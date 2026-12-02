"""Tile the surviving contiguous dimension and keep independent maxima in SIMD lanes."""
import math

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl


@tle.raw.dialect('xpu3', file='_p800_strided_max.xpu')
def kl3_strided_max(src, values, indices, pid, programs, outer, rows, cols, mode):
    ...


@triton.jit
def _max_kernel(X, VALUES, INDICES, PROGRAMS: tl.constexpr, OUTER: tl.constexpr,
                ROWS: tl.constexpr, COLS: tl.constexpr, MODE: tl.constexpr):
    tle.raw.call(kl3_strided_max, (X, VALUES, INDICES, tl.program_id(0),
                 tl.full((), PROGRAMS, tl.int32), tl.full((), OUTER, tl.int32),
                 tl.full((), ROWS, tl.int32), tl.full((), COLS, tl.int32), tl.full((), MODE, tl.int32)))


def reduce(x, dim, keepdim, mode):
    dim %= x.ndim
    # Inductor can change input strides after matching the fake tensor. The
    # compact copy also handles that case, storage offsets and padded views.
    axes = [i for i in range(x.ndim) if i != dim]
    column = min(axes, key=lambda i: (x.stride(i) != 1, -x.size(i)))
    outer_axes = [i for i in axes if i != column]
    source = x.permute(*outer_axes, dim, column).contiguous()
    outer_shape = tuple(x.size(i) for i in outer_axes)
    outer, rows, cols = math.prod(outer_shape), x.size(dim), x.size(column)
    shape = (*outer_shape, cols)
    values = x.new_empty(shape if mode != 2 else (0,))
    indices = x.new_empty(shape if mode != 1 else (0,), dtype=torch.int32)
    programs = min(12, triton.cdiv(outer * triton.cdiv(cols, 256), 64))
    _max_kernel[(programs,)](source, values, indices, programs, outer, rows, cols, mode,
                             num_warps=4, num_stages=1)

    def restore(result):
        order = outer_axes + [column]
        result = result.permute(*(order.index(i) for i in axes)).contiguous()
        return result.unsqueeze(dim) if keepdim else result

    if mode == 1:
        return restore(values)
    indices = restore(indices).to(torch.int64)
    return indices if mode == 2 else (restore(values), indices)
