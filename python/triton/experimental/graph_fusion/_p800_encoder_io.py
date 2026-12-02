"""Inference boundaries for host inputs, shared attention padding and column affine output."""
import operator

import torch
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files
from torch._inductor.pattern_matcher import is_mutation_op

aten = torch.ops.aten


def compile_prepared_inference(model, prepare, backend, *, dynamic=False):
    """Run the adapter's declared preparation, including device copies, on every call."""
    compiled = torch.compile(model, backend=backend, fullgraph=False, dynamic=dynamic)

    def forward(batch):
        args, kwargs = prepare(batch)
        with torch.no_grad():
            return compiled(*args, **kwargs)
    return forward


@torch.library.custom_op("flagtree_p800::attention_pad", mutates_args=())
def _attention_pad(mask: torch.Tensor, pad: int) -> torch.Tensor:
    return aten.constant_pad_nd.default(mask, [0, pad], 0.0)


@_attention_pad.register_fake
def _fake_attention_pad(mask, pad):
    return aten.constant_pad_nd.default(mask, [0, pad], 0.0)


def _only_attention_bias_users(node):
    """Only share fresh storage when no alias escapes the attention readers."""
    todo = [node]
    visited = set()
    while todo:
        value = todo.pop()
        if value in visited:
            continue
        visited.add(value)
        if not value.users:
            return False
        for user in value.users:
            if user.op != 'call_function':
                return False
            if user.target in (aten.slice.Tensor, aten.expand.default) and user.args[0] is value:
                todo.append(user)
            elif not (user.target == aten._scaled_dot_product_efficient_attention.default
                      and len(user.args) >= 4 and user.args[3] is value and value not in user.args[:3]):
                return False
    return True


class SharedAttentionPadding(CustomGraphPass):
    def uuid(self):
        return get_hash_for_files((__file__,))

    def __call__(self, graph):
        groups = {}
        for node in list(graph.nodes):
            if is_mutation_op(node):
                groups.clear()
                continue
            if node.op != 'call_function' or node.target != aten.constant_pad_nd.default or node.kwargs:
                continue
            mask, padding, *fill = node.args
            if (len(padding) != 2 or padding[0] != 0 or type(padding[1]) is not int
                    or padding[1] <= 0 or (fill and fill != [0.0])):
                continue
            value = node.meta.get('val')
            if value is None or value.device.type != 'cuda' or value.ndim != 4:
                continue
            if not _only_attention_bias_users(node):
                continue
            key = (mask, padding[1])
            first = groups.setdefault(key, node)
            if first is node:
                continue
            # Keep this materialization opaque to Inductor's pointwise inliner.
            first.target = torch.ops.flagtree_p800.attention_pad.default
            first.args = key
            node.replace_all_uses_with(first)
            graph.erase_node(node)


@torch.library.custom_op("flagtree_p800::column_affine", mutates_args=())
def _column_affine(x: torch.Tensor, bias: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out = torch.add(x, bias)
    return out.mul_(scale)


@_column_affine.register_fake
def _fake_column_affine(x, bias, scale):
    return torch.add(x, bias)


def route_column_affines(gm):
    """Use vendor broadcast add/mul for dense FP32 linear outputs with per-column scaling."""
    from ._model_inductor import _value
    records = []
    for node in list(gm.graph.nodes):
        if (node.op != 'call_function' or node.target not in (operator.mul, torch.mul, aten.mul.Tensor)
                or len(node.args) != 2 or node.kwargs):
            continue
        for linear, scale in (node.args, node.args[::-1]):
            if (not isinstance(linear, torch.fx.Node) or linear.op != 'call_function'
                    or linear.target != aten.linear.default or linear.kwargs or len(linear.args) != 3
                    or len(linear.users) != 1):
                continue
            activation, weight, bias = linear.args
            values = [_value(n) for n in (activation, weight, bias, scale, linear)]
            if any(not isinstance(v, torch.Tensor) or v.dtype != torch.float32 or v.device.type != 'cuda'
                   or v.layout != torch.strided for v in values):
                continue
            _, _, b, s, out = values
            if (out.ndim < 2 or not all(type(i) is int for v in (b, s, out) for i in v.shape)
                    or b.ndim != 1 or s.shape != b.shape or b.numel() != out.shape[-1]
                    or not all(v.is_contiguous() for v in (s, b, out))):
                continue
            linear.args = (activation, weight, None)
            node.target = torch.ops.flagtree_p800.column_affine.default
            node.args = (linear, bias, scale)
            records.append(dict(kind='native_column_affine', node=node.name, width=b.numel()))
            break
    if records:
        gm.graph.lint()
        gm.recompile()
    return records
