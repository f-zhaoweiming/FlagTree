"""Cluster-resident row broadcasts for dense FP32 inference epilogues."""
import hashlib
import math
import operator
from pathlib import Path

import torch
import torch.nn.functional as F
import triton.experimental.tle as tle
from torch._inductor import ir
from torch._inductor.lowering import register_lowering
from torch._inductor.select_algorithm import TritonTemplate, TritonTemplateKernel
from torch._inductor.virtualized import V

from ._model_inductor import _value
from ._p800_layernorm import toolchain_available


@tle.raw.dialect('xpu3', file='_p800_broadcast_tiles.xpu')
def kl3_broadcast_tile(x, bias, residual, out, pid, workers, group_size, cols, period, tile, factor, mode):
    ...


@torch.library.custom_op('flagtree_p800::broadcast_tile', mutates_args=())
def _broadcast(x: torch.Tensor, bias: torch.Tensor, residual: torch.Tensor | None,
               factor: float, mode: int, revision: str) -> torch.Tensor:
    if mode == 0:
        return x * factor + bias
    biased = x + bias
    if mode == 1:
        return biased * factor
    return residual + biased if mode == 2 else biased + residual


@_broadcast.register_fake
def _fake(x, bias, residual, factor, mode, revision):
    return x.new_empty(x.shape)


class _Kernel(TritonTemplateKernel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._register_extra_template_env_fns(self.issue)

    def issue(self, has_residual):
        with self.create_subgraph_body('<STORE_OUTPUT>'):
            output = self.args.output(self.output_node.get_name())
        other = 'R' if has_residual else 'X'
        integers = ', '.join(f'tl.full((), {k}, tl.int32)' for k in
                             ('WORKERS', 'GROUP_SIZE', 'COLS', 'PERIOD', 'TILE'))
        call = (f'tle.raw.call(kl3_broadcast_tile, (X, B, {other}, {output}, tl.program_id(0), '
                f'{integers}, tl.full((), FACTOR, tl.float32), tl.full((), MODE, tl.int32)))')
        return self._register_hook('<STORE_OUTPUT>', lambda: call)


class _Template(TritonTemplate):
    kernel_type = _Kernel


def _grid(*args):
    return (args[-1]['PROGRAMS'], 1, 1)


_template = _Template('flagtree_broadcast_tile', _grid, """
import triton.experimental.tle as tle
from triton.experimental.graph_fusion._p800_broadcast_tiles import kl3_broadcast_tile
{% if MODE >= 2 %}
{{def_kernel("X", "B", "R")}}
{% else %}
{{def_kernel("X", "B")}}
{% endif %}
    {{issue(MODE >= 2)}}
""")
_source = Path(__file__)
_revision = hashlib.sha256(_source.read_bytes() + _source.with_suffix('.xpu').read_bytes()).hexdigest()


def _geometry(shape, bias):
    if not bias or len(bias) > len(shape) or not all(type(v) is int and v > 0 for v in (*shape, *bias)):
        return None
    padded = (1,) * (len(shape) - len(bias)) + tuple(bias)
    if any(b not in (1, a) for a, b in zip(shape, padded)):
        return None
    repeated = [i for i, (a, b) in enumerate(zip(shape, padded)) if b == 1 and a > 1]
    if not repeated:
        return None
    first, last = repeated[0], repeated[-1]
    if any(v != 1 for v in padded[first:last+1]):
        return None
    groups, rows, cols = math.prod(shape[:first]), math.prod(shape[first:last+1]), math.prod(shape[last+1:])
    period = math.lcm(cols, 16)
    if cols < 2 or rows < 2 or period > 2048 or math.prod(shape) > 2**31 - 1:
        return None
    return groups, rows * cols, cols, period


@register_lowering(torch.ops.flagtree_p800.broadcast_tile.default, type_promotion_kind=None)
def _lower(x, bias, residual, factor, mode, revision):
    size = list(map(int, x.get_size()))
    groups, group_size, cols, period = _geometry(size, tuple(map(int, bias.get_size())))
    # Materialize a computed row on its original TensorBox. Creating a fresh
    # layout copy for every consumer duplicates a shared conversion or scale.
    bias.realize()
    inputs = [x, bias] if residual is None else [x, bias, residual]
    inputs = [ir.ExternKernel.require_contiguous(t) for t in inputs]
    workers = max(1, 12 // groups)
    layout = ir.FixedLayout(x.get_device(), x.get_dtype(), size, ir.FlexibleLayout.contiguous_strides(size))
    choice = _template.generate(inputs, layout, num_stages=1, num_warps=4, WORKERS=workers,
                                PROGRAMS=groups * workers, GROUP_SIZE=group_size, COLS=cols,
                                PERIOD=period, TILE=256, FACTOR=factor, MODE=mode)
    result = choice.output_node()
    V.graph.no_fuse_buffer_names.add(result.get_name())
    return result


def _dense(node):
    value = _value(node)
    if (isinstance(value, torch.Tensor) and value.device.type == 'cuda' and value.dtype == torch.float32
            and value.layout == torch.strided and value.is_contiguous()
            and all(type(n) is int and n > 0 for n in value.shape)):
        return value
    return None


def _linear(node):
    if (not isinstance(node, torch.fx.Node) or node.op != 'call_function'
            or node.target not in (F.linear, torch.ops.aten.linear.default)
            or node.kwargs or len(node.args) != 3 or len(node.users) != 1):
        return False
    bias = _dense(node.args[2])
    return bias is not None and all(
        isinstance(v, torch.Tensor) and v.dtype == bias.dtype and v.device == bias.device
        for v in map(_value, node.args[:2]))


def _through_eval_dropout(node):
    if (not isinstance(node, torch.fx.Node) or node.op != 'call_function'
            or node.target is not F.dropout or len(node.users) != 1):
        return node
    args = dict(zip(('input', 'p', 'training', 'inplace'), node.args), **node.kwargs)
    p = args.get('p', .5)
    if (args.get('training', True) is False and type(p) in (int, float) and 0 <= p <= 1
            and type(args.get('inplace', False)) is bool and isinstance(args.get('input'), torch.fx.Node)):
        return args['input']
    return node


def _factor(node):
    if not isinstance(node, torch.fx.Node) or node.op != 'call_function' or node.kwargs or len(node.args) != 2:
        return None
    x, factor = node.args
    if type(factor) not in (float, int) or not math.isfinite(factor):
        return None
    if node.target in (operator.truediv, torch.div) and factor > 0 and math.frexp(factor)[0] == .5:
        factor = 1. / factor
    elif node.target not in (operator.mul, torch.mul, torch.ops.aten.mul.Tensor):
        return None
    if not 2.**-126 <= abs(factor) <= 2.**126:
        return None
    return x, float(factor)


def _transpose_rhs(gm, node):
    if node.target not in (torch.matmul, operator.matmul, torch.ops.aten.matmul.default):
        return False
    rhs = node.args[1]
    value = _value(rhs)
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or value.device.type != 'cuda'
            or value.layout != torch.strided or value.ndim < 4 or value.stride(-2) != 1
            or value.stride(-1) <= 1 or not all(type(n) is int and n > 0 for n in value.shape)):
        return False
    # A batch that can be collapsed to one stride can feed bmm directly.
    batch = [(n, s) for n, s in zip(value.shape[:-2], value.stride()[:-2]) if n > 1]
    if all(s == next_n * next_s for (_, s), (next_n, next_s) in zip(batch, batch[1:])):
        return False
    # Only dense permutations are eligible for the vendor block transpose.
    extent = 1
    for stride, size in sorted((s, n) for s, n in zip(value.stride(), value.shape) if n > 1):
        if stride != extent:
            return False
        extent *= size
    with gm.graph.inserting_before(node):
        packed = gm.graph.call_function(torch.ops.flagtree_p800.model_contiguous.default, (rhs,))
    packed.meta['example_value'] = value.new_empty(value.shape)
    node.args = (node.args[0], packed)
    return True


def rewrite(gm):
    from ._p800_model_gemm import _projection_motion_is_safe
    records = []
    raw_available = None
    for node in list(gm.graph.nodes):
        if node.op != 'call_function' or node.kwargs or len(node.args) != 2 or _dense(node) is None:
            continue
        if _transpose_rhs(gm, node):
            records.append(dict(kind='dense_rhs_transpose', node=node.name, state='vendor_copy_in_inductor_graph'))
            continue
        if raw_available is None:
            raw_available = toolchain_available()
        if not raw_available:
            continue
        scaled = _factor(node)
        residual = None
        if scaled and _linear(scaled[0]):
            x, factor = scaled
            bias, mode = x.args[2], 1
        elif node.target in (operator.add, torch.add, torch.ops.aten.add.Tensor):
            # Inference dropout aliases its input. Look through it while
            # retaining the single-use proof before removing a linear's bias.
            left, right = map(_through_eval_dropout, node.args)
            if _linear(left) or _linear(right):
                x, residual, mode = (left, right, 3) if _linear(left) else (right, left, 2)
                bias, factor = x.args[2], 1.
            elif (scaled := _factor(left)) and len(left.users) == 1 and isinstance(right, torch.fx.Node):
                x, factor = scaled
                bias, mode = right, 0
            else:
                continue
        else:
            continue
        xv, bv = _dense(x), _dense(bias)
        if (xv is None or bv is None or bv.device != xv.device
                or tuple(xv.shape) != tuple(_value(node).shape) or not _geometry(xv.shape, bv.shape)):
            continue
        if residual is not None:
            rv = _dense(residual)
            if residual is x or rv is None or rv.device != xv.device or tuple(rv.shape) != tuple(xv.shape):
                continue
        # The epilogue reads the linear's bias (or the scaled input in mode 0)
        # later than the original expression. Respect writes through aliases.
        between = (x if mode else left).next
        while between is not node:
            if _through_eval_dropout(between) is between and not _projection_motion_is_safe(between):
                break
            between = between.next
        if between is not node:
            continue
        if mode:
            # Preserve the FP32 matrix product as an independently rounded GEMM.
            x.args = (*x.args[:2], None)
        node.target = torch.ops.flagtree_p800.broadcast_tile.default
        node.args = (x, bias, residual, factor, mode, _revision)
        records.append(dict(kind='cluster_shared_broadcast', node=node.name, mode=mode,
                            state='candidate_in_inductor_graph'))
    if records:
        gm.graph.eliminate_dead_code()
        gm.graph.lint()
        gm.recompile()
    return records
