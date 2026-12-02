"""Keep a compact FP32 trigonometric table outside a much larger broadcast loop."""
from functools import lru_cache

import torch
from torch._inductor.lowering import fallback_handler, register_lowering

aten = torch.ops.aten
_lib = torch.library.Library('flagtree_p800', 'FRAGMENT')


@lru_cache(maxsize=128)
def _storage_order(stride):
    # Evaluate in physical axis order when the requested result is a permutation.
    order = tuple(sorted(range(len(stride)), key=stride.__getitem__, reverse=True))
    if order == tuple(range(len(order))):
        return None
    return order, tuple(order.index(axis) for axis in range(len(order)))


def _boundary(op, schema):
    name = _lib.define(schema)
    def apply(*args, stride, **kwargs):
        axes = _storage_order(tuple(stride))
        if axes is not None and all(arg.ndim == len(stride) for arg in args):
            order, inverse = axes
            result = op(*(arg.permute(order) for arg in args), **kwargs).permute(inverse)
        else:
            result = op(*args, **kwargs)
        if tuple(result.stride()) == tuple(stride):
            return result
        # P800 may return contiguous storage for a non-contiguous TensorIterator
        # result. Later views in the AOT graph still refer to its original layout.
        return torch.empty_strided(result.shape, stride, dtype=result.dtype, device=result.device).copy_(result)

    def fake(*args, stride, **kwargs):
        result = op(*args, **kwargs)
        return torch.empty_strided(result.shape, stride, dtype=result.dtype, device=result.device)

    _lib.impl(name, apply, 'CompositeExplicitAutograd')
    torch.library.register_fake('flagtree_p800::' + name)(fake)
    target = getattr(torch.ops.flagtree_p800, name).default
    register_lowering(target, type_promotion_kind=None)(fallback_handler(target, add_to_fallback_set=False))
    return target


_trig = {
    aten.sin.default: _boundary(aten.sin.default, 'table_sin(Tensor self, *, int[] stride) -> Tensor'),
    aten.cos.default: _boundary(aten.cos.default, 'table_cos(Tensor self, *, int[] stride) -> Tensor'),
}
_mul = _boundary(aten.mul.Tensor, 'table_mul(Tensor self, Tensor other, *, int[] stride) -> Tensor')
_add = _boundary(aten.add.Tensor, 'table_add(Tensor self, Tensor other, *, int[] stride, Scalar alpha=1) -> Tensor')
_neg = _boundary(aten.neg.default, 'table_neg(Tensor self, *, int[] stride) -> Tensor')
_views = {aten.unsqueeze.default, aten.squeeze.dim, aten.view.default, aten._unsafe_view.default,
          aten.expand.default, aten.permute.default, aten.transpose.int, aten.slice.Tensor, aten.clone.default}


def _size(node):
    value = node.meta.get('val') if isinstance(node, torch.fx.Node) else None
    if (isinstance(value, torch.Tensor) and value.layout == torch.strided and value.device.type == 'cuda'
            and value.dtype == torch.float32 and all(type(extent) is int for extent in (*value.shape, *value.stride()))):
        return value.numel()
    return 0


def _trig_source(node):
    while isinstance(node, torch.fx.Node) and node.op == 'call_function':
        if node.target in _trig:
            return node
        if node.target in _views or (node.target in (aten.mul.Tensor, aten.mul.Scalar)
                                     and type(node.args[1]) in (float, int)):
            node = node.args[0]
        else:
            break
    return None


def _matrix_input_pack(result):
    """Find a private dense-copy boundary feeding a matrix operand."""
    current = result
    orientation = None
    while len(current.users) == 1:
        user, = current.users
        if user.op != 'call_function' or user.args[0] is not current:
            return None
        if user.target in (aten.permute.default, aten.transpose.int) and orientation is None:
            orientation = user
        elif str(user.target) == 'flagtree_p800.model_contiguous.default' or (
                user.target == aten.clone.default and user.kwargs.get('memory_format') == torch.contiguous_format):
            pack = user
            break
        else:
            return None
        current = user
    else:
        return None
    current = pack
    while len(current.users) == 1:
        user, = current.users
        if user.op != 'call_function':
            return None
        if user.target in (aten.bmm.default, aten.mm.default, aten.matmul.default):
            return pack, orientation
        if user.target not in (aten.view.default, aten._unsafe_view.default, aten.expand.default,
                               aten.reshape.default) or user.args[0] is not current:
            return None
        current = user
    return None


def _common_product_layout(result, replacements):
    """Share dense rotary-product storage up to a private matrix read.

    Use logical matrix order so the compact trigonometric table stays a trailing
    broadcast. A transposed operand can still pack once in its final orientation.
    """
    matrix_input = _matrix_input_pack(result)
    if matrix_input is None:
        return
    products = result.args[:2]
    value = result.meta['val']
    if any(len(product.users) != 1 or product.meta['val'].shape != value.shape for product in products):
        return
    pack, orientation = matrix_input
    # A contiguous product here means at least one existing branch already
    # delivers matrix order. Preserve other dense permutations when it does not.
    if not any(product.meta['val'].is_contiguous() for product in products):
        return
    from torch.fx.passes.shape_prop import _extract_tensor_metadata
    def set_layout(node, tensor):
        node.meta['val'] = tensor
        if 'tensor_meta' in node.meta:
            node.meta['tensor_meta'] = _extract_tensor_metadata(tensor)

    for node in (*products, result):
        prior = node.meta['val']
        set_layout(node, prior.new_empty(prior.shape))
    # A private negation feeding a dense concatenation can write in the same
    # order as the concatenation. Its source may be a strided slice of QKV.
    for product in products:
        for operand in product.all_input_nodes:
            if (operand.target != aten.cat.default or len(operand.users) != 1
                    or not operand.meta['val'].is_contiguous()):
                continue
            for part in operand.args[0]:
                if replacements.get(part) == _neg and len(part.users) == 1:
                    prior = part.meta['val']
                    set_layout(part, prior.new_empty(prior.shape))
    source = result
    if orientation is not None:
        set_layout(orientation, orientation.target(result.meta['val'], *orientation.args[1:], **orientation.kwargs))
        source = orientation
    # A fresh add has no observable alias on this exclusive chain to a matrix
    # read. Elide only a copy whose exact downstream stride is already met.
    if source.meta['val'].stride() == pack.meta['val'].stride():
        pack.replace_all_uses_with(source)
        pack.graph.erase_node(pack)


def route_broadcast_trig(gm):
    """Select by broadcast reuse. Leave scalar parameters, aliases and arithmetic order intact."""
    replacements = {}
    products = set()
    for node in gm.graph.nodes:
        if node.op != 'call_function' or node.target != aten.mul.Tensor or len(node.args) != 2 or not _size(node):
            continue
        for table, data in (node.args[:2], node.args[:2][::-1]):
            producer = _trig_source(table)
            count = _size(producer)
            if not count or _size(node) < 16 * count or not _size(data):
                continue
            replacements[producer] = _trig[producer.target]
            products.add(node)
            # A strided device multiply can consume the compact broadcast table
            # directly, even when its other input is a slice of packed QKV.
            replacements[node] = _mul
            if data.op == 'call_function' and data.target == aten.cat.default:
                for part in data.args[0]:
                    if (isinstance(part, torch.fx.Node) and part.op == 'call_function' and part.target == aten.neg.default
                            and len(part.users) == 1 and _size(part)):
                        replacements[part] = _neg
            break
    for product in products:
        for user in product.users:
            if (user.op == 'call_function' and user.target == aten.add.Tensor
                    and all(arg in products for arg in user.args[:2]) and _size(user)):
                replacements[user] = _add
    for node, target in replacements.items():
        if target == _add:
            _common_product_layout(node, replacements)
    for node, target in replacements.items():
        node.target = target
        node.kwargs = dict(node.kwargs, stride=list(node.meta['val'].stride()))
    if replacements:
        gm.graph.lint()
        gm.recompile()
    return len(products)


def with_broadcast_trig(inner):
    def compile_graph(gm, example_inputs, **kwargs):
        if kwargs.get('is_inference') and not kwargs.get('is_backward'):
            route_broadcast_trig(gm)
        return inner(gm, example_inputs, **kwargs)
    return compile_graph
