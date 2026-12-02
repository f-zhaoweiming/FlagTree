"""Route wide, strided FP32 maxima to the P800 contiguous SIMD tiles."""
import torch
from torch._inductor.lowering import fallback_handler, register_lowering

aten = torch.ops.aten
_lib = torch.library.Library('flagtree_p800', 'FRAGMENT')


def _native(op, schema, mode=None):
    # Preserve the original schema and fake layout through AOT decomposition.
    name = _lib.define(schema)
    _lib.impl(name, op, 'CompositeExplicitAutograd')
    torch.library.register_fake('flagtree_p800::' + name)(lambda *args, **kwargs: op(*args, **kwargs))
    target = getattr(torch.ops.flagtree_p800, name).default
    if mode is not None:
        def device(self, dim, keepdim=False):
            from ._p800_strided_max_kernel import reduce
            return reduce(self, dim[0] if isinstance(dim, (list, tuple)) else dim, keepdim, mode)
        _lib.impl(name, device, 'CUDA')
    emitted = op if mode is None else target
    register_lowering(target, type_promotion_kind=None)(fallback_handler(emitted, add_to_fallback_set=False))
    return target


_reductions = {
    aten.max.dim: _native(aten.max.dim, 'strided_max_dim(Tensor self, int dim, bool keepdim=False) -> (Tensor, Tensor)', 0),
    aten.amax.default: _native(aten.amax.default, 'strided_amax(Tensor self, int[] dim, bool keepdim=False) -> Tensor', 1),
    aten.argmax.default: _native(aten.argmax.default, 'strided_argmax(Tensor self, int? dim=None, bool keepdim=False) -> Tensor', 2),
}
_pointwise = {
    aten.mul.Tensor: _native(aten.mul.Tensor, 'strided_max_mul(Tensor self, Tensor other) -> Tensor'),
    aten.relu.default: _native(aten.relu.default, 'strided_max_relu(Tensor self) -> Tensor'),
    aten.log1p.default: _native(aten.log1p.default, 'strided_max_log1p(Tensor self) -> Tensor'),
}


def _wide_strided_axis(value, dim):
    if not (isinstance(value, torch.Tensor) and value.device.type == 'cuda'
            and value.layout == torch.strided and value.dtype == torch.float32):
        return False
    if isinstance(dim, (tuple, list)) and len(dim) == 1:
        dim = dim[0]
    if type(dim) is not int or not -value.ndim <= dim < value.ndim:
        return False
    dim %= value.ndim
    if any(type(n) is not int for n in (*value.shape, *value.stride())) or value.numel() == 0:
        return False
    if value.numel() // value.shape[dim] > 2**31 - 1 or max(value.shape) > 2**31 - 1:
        return False
    # One GM transfer can serve at least a full 16-lane FP32 vector on a
    # surviving axis, whereas walking the reduction axis skips that vector.
    return (value.shape[dim] > 1 and value.stride(dim) >= 16
            and any(size >= 16 and stride == 1 for size, stride in zip(value.shape, value.stride())))


def route_strided_maxima(gm):
    graph = gm.graph
    changed = 0
    for node in graph.nodes:
        if node.op != 'call_function' or node.target not in _reductions:
            continue
        source = node.args[0]
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get('dim')
        value = source.meta.get('val')
        if not _wide_strided_axis(value, dim):
            continue
        node.target = _reductions[node.target]
        changed += 1

        # Work on the functional AOT graph. Keep producer order, strides, shared
        # inputs and mutation fixups intact. Only privatized full-size pointwise
        # results belong to this reduction's staging path.
        pending = [source]
        while pending:
            producer = pending.pop()
            if (producer.op != 'call_function' or producer.target not in _pointwise
                    or len(producer.users) != 1):
                continue
            output = producer.meta.get('val')
            if not _wide_strided_axis(output, dim) or output.shape != value.shape:
                continue
            producer.target = _pointwise[producer.target]
            pending.extend(producer.all_input_nodes)
    if changed:
        graph.lint()
        gm.recompile()
    return changed


def with_strided_maxima(compile_inner):
    def inner(gm, example_inputs, **kwargs):
        if kwargs.get('is_inference') and not kwargs.get('is_backward'):
            route_strided_maxima(gm)
        return compile_inner(gm, example_inputs, **kwargs)
    return inner
