"""Preserve native FP32 score arithmetic and dense head transposes on the P800."""
import math
import operator
from typing import Optional

import torch
import torch.nn.functional as F
from torch._inductor.lowering import fallback_handler, register_lowering

from ._model_inductor import _is_call, _value
from ._p800_softmax_schema import softmax_args


@torch.library.custom_op('flagtree_p800::model_attention_probs', mutates_args=())
def _probs(scores: torch.Tensor, divisor: float, mask: torch.Tensor,
           bias: Optional[torch.Tensor], revision: str = '', multiply: bool = False) -> torch.Tensor:
    scaled = scores * divisor if multiply else scores / divisor
    if bias is not None:
        scaled = scaled + bias
    return torch.softmax(scaled + mask, dim=-1)


@_probs.register_fake
def _fake_probs(scores, divisor, mask, bias, revision='', multiply=False):
    return torch.empty_like(scores, memory_format=torch.contiguous_format)


@register_lowering(torch.ops.flagtree_p800.model_attention_probs.default, type_promotion_kind=None)
def _lower_probs(scores, divisor, mask, bias=None, revision='', multiply=False):
    def native(op, *args):
        return fallback_handler(op, add_to_fallback_set=False)(*args)
    scaled = native(torch.ops.aten.mul.Scalar if multiply else torch.ops.aten.div.Scalar, scores, divisor)
    if bias is not None:
        scaled = native(torch.ops.aten.add.Tensor, scaled, bias)
    masked = native(torch.ops.aten.add.Tensor, scaled, mask)
    from ._p800_short_softmax import lower
    return lower(masked, -1)


def _fp32(node):
    v = _value(node)
    if (not isinstance(v, torch.Tensor) or v.device.type != 'cuda' or v.dtype != torch.float32
            or v.layout != torch.strided or any(type(s) is not int for s in (*v.shape, *v.stride()))
            or any(s <= 0 for s in v.shape) or any(s < 0 for s in v.stride())
            or v.numel() > 2**31 - 1):
        return None
    return v


def _dense_permutation(node):
    from torch._prims_common import is_non_overlapping_and_dense
    v = _fp32(node)
    if (v is None or v.ndim != 4 or min(v.shape) <= 1 or v.is_contiguous()
            or not is_non_overlapping_and_dense(v)):
        return None
    return tuple(sorted(range(4), key=v.stride().__getitem__, reverse=True))


def _matmul(n):
    return _is_call(n, (torch.matmul, torch.ops.aten.matmul.default, operator.matmul)) and len(n.args)==2 and not n.kwargs


def probability_users(soft):
    """Follow a dtype-preserving FP32 .to and dropout to the probability product."""
    probs = soft
    users = list(probs.users)
    if len(users) == 1:
        cast = users[0]
        if (cast.op == 'call_method' and cast.target == 'to' and
                ((cast.args == (probs, torch.float32) and not cast.kwargs) or
                 (cast.args == (probs,) and cast.kwargs == {'dtype': torch.float32}))):
            probs = cast
            users = list(probs.users)
    if len(users) == 1 and _is_call(users[0], (F.dropout, torch.dropout, torch.ops.aten.dropout.default)):
        probs = users[0]
        users = list(probs.users)
    return probs, users


def _scores(node):
    args = softmax_args(node)
    if args is None or args[1] not in (-1, 3):
        return None
    expr = args[0]
    terms, chain = [], []
    while _is_call(expr, (operator.add, operator.iadd, torch.add, torch.ops.aten.add.Tensor)):
        if len(expr.args)!=2 or expr.kwargs or len(expr.users)!=1 or len(terms)==2:
            return None
        chain.append(expr)
        terms.append(expr.args[1])
        expr = expr.args[0]
    multiply = _is_call(expr, (operator.mul, torch.mul, torch.ops.aten.mul.Scalar))
    if (not terms or not (multiply or _is_call(expr, (operator.truediv, torch.div, torch.ops.aten.div.Scalar)))
            or len(expr.args) != 2 or expr.kwargs or len(expr.users) != 1):
        return None
    source, scale = expr.args
    if multiply and type(source) in (float, int):
        source, scale = scale, source
    if not _matmul(source) or type(scale) not in (float, int) or not math.isfinite(scale) or (not multiply and scale == 0):
        return None
    v = _fp32(source)
    if v is None or v.ndim!=4 or not v.is_contiguous() or v.size(-1)<2:
        return None
    for term in terms:
        a = _fp32(term)
        if (a is None or a.ndim > 4 or a.device != v.device
                or any(i not in (1,j) for i,j in zip(reversed(a.shape),reversed(v.shape)))):
            return None
    return source, float(scale), multiply, terms, [*chain, expr]


def rewrite(gm, preserve=()):
    from ._p800_model_schedule import preserve_block_transpose, short_softmax_revision
    from ._p800_padding_mask import fold_integer_padding
    records = fold_integer_padding(gm)
    destinations = {}
    for soft in list(gm.graph.nodes):
        if soft.name in preserve:
            continue
        match = _scores(soft)
        if match is None:
            continue
        qk, scale, multiply, terms, dead = match
        soft.op, soft.target = 'call_function', torch.ops.flagtree_p800.model_attention_probs.default
        soft.args = (qk, scale, terms[0], terms[1] if len(terms)==2 else None, short_softmax_revision(), multiply)
        soft.kwargs = {}
        for n in dead:
            gm.graph.erase_node(n)
        records.append(dict(kind='native_attention_scores', node=soft.name, shape=list(_value(qk).shape),
                            **({'multiplier': scale} if multiply else {'divisor': scale}), additive_terms=len(terms)))

        # A rank-four matmul internally flattens batch and heads for BMM. A
        # dense head permutation with these strides must copy when flattened.
        probs, users = probability_users(soft)
        pv = [user for user in users if _matmul(user) and user.args[0] is probs]
        for branch in users:
            if _is_call(branch, (F.dropout, torch.dropout, torch.ops.aten.dropout.default)):
                pv.extend(user for user in branch.users if _matmul(user) and user.args[0] is branch)
        for op, index, role in [(qk, 0, 'q'), (qk, 1, 'k'), *((n, 1, 'v') for n in pv)]:
            arg = op.args[index]
            order = _dense_permutation(arg)
            v, peer = _fp32(arg), _fp32(op.args[1-index])
            if (order not in ((0,2,1,3), (0,3,1,2)) or peer is None or peer.ndim!=4
                    or v.shape[:2]!=peer.shape[:2] or v.stride(0)==v.size(1)*v.stride(1)):
                continue
            with gm.graph.inserting_before(op):
                packed = gm.graph.call_function(torch.ops.flagtree_p800.model_contiguous.default,(arg,))
            packed.meta['example_value'] = v.new_empty(v.shape)
            op.update_arg(index, packed)
            records.append(dict(kind='native_attention_layout', node=packed.name, operand=role,
                                shape=list(v.shape), stride=list(v.stride())))
        for product in pv:
            for perm in product.users:
                if _dense_permutation(perm) is not None:
                    destinations.update(dict.fromkeys(perm.users))
    for row in preserve_block_transpose(gm, destinations):
        records.append(dict(row, kind='native_attention_layout', operand='context'))
    if records:
        gm.graph.lint()
        gm.recompile()
    return records
