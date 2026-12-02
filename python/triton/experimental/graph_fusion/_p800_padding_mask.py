"""Fold integer padding masks whose FP32 difference is used only to select a fill."""
import operator

import torch

from ._model_inductor import _is_call, _value


def _casts_to(node, dtype):
    return (isinstance(node, torch.fx.Node) and node.op == 'call_method' and node.target == 'to'
            and ((len(node.args) == 2 and node.args[1] is dtype and not node.kwargs)
                 or (len(node.args) == 1 and node.kwargs == {'dtype': dtype})))


def _one(value):
    if type(value) in (int, float):
        return value == 1
    return (_is_call(value, (torch.tensor,)) and len(value.args) == 1 and type(value.args[0]) in (int, float)
            and value.args[0] == 1 and value.kwargs == {'dtype': torch.float32})


def fold_integer_padding(gm):
    records = []
    for node in list(gm.graph.nodes):
        masked = (node.op == 'call_method' and node.target == 'masked_fill' or
                  _is_call(node, (torch.masked_fill, torch.ops.aten.masked_fill.Scalar)))
        if not masked or len(node.args) != 3 or node.kwargs:
            continue
        diff, condition, fill = node.args
        if (type(fill) not in (int, float) or not _casts_to(condition, torch.bool) or condition.args[0] is not diff
                or not _is_call(diff, (operator.sub, torch.sub, torch.ops.aten.sub.Tensor)) or len(diff.args) != 2
                or diff.kwargs or not _one(diff.args[0]) or not _casts_to(diff.args[1], torch.float32)):
            continue
        cast = diff.args[1]
        source = cast.args[0]
        sample = _value(source)
        if (not isinstance(sample, torch.Tensor) or sample.layout != torch.strided or
                sample.dtype not in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
            continue
        # For any integer x, float32(x) == 1 iff x == 1. In that case 1 - 1
        # yields positive zero. For every other integer masked_fill returns fill.
        with gm.graph.inserting_before(node):
            invalid = gm.graph.call_function(torch.ne, (source, 1))
            zero = gm.graph.call_function(torch.zeros_like, (source,), {'dtype': torch.float32})
        node.op, node.target = 'call_function', torch.masked_fill
        node.args = (zero, invalid, fill)
        one = diff.args[0]
        for unused in (condition, diff, cast, one):
            if isinstance(unused, torch.fx.Node) and not unused.users:
                gm.graph.erase_node(unused)
        records.append(dict(kind='integer_padding_mask', node=node.name))
    return records
