"""Preserve the P800 vendor reduction order for reviewed encoder projections."""
import functools
import types

import torch
import torch.nn.functional as F

from ._operator_precision import _linear, _lower_reviewed, _value
from ._source_precision import from_transformer_module


_SIGLIP_LAYERS = ('transformers.models.siglip.modeling_siglip.SiglipEncoderLayer',
                 'transformers.models.siglip2.modeling_siglip2.Siglip2EncoderLayer')
_MODERN_ATTN = 'transformers.models.modernbert.modeling_modernbert.ModernBertAttention'


@functools.lru_cache(maxsize=1)
def _pooled_attention():
    # M01: reuse Torch's attention implementation and its packed/split projection
    # helpers. Give only these functions a private Linear with an AOT fake ABI.
    namespace = dict(F.multi_head_attention_forward.__globals__, linear=_linear)
    for fn in (F._in_projection, F._in_projection_packed, F.multi_head_attention_forward):
        clone = types.FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
        clone.__kwdefaults__ = fn.__kwdefaults__
        namespace[fn.__name__] = clone
    return namespace[F.multi_head_attention_forward.__name__]


def _pool_forward(*args, **kwargs):
    return _pooled_attention()(*args, **kwargs)


def _siglip_pool(node):
    if node.target is not F.multi_head_attention_forward or len(node.args) < 5:
        return False
    q, k, v, width, heads = node.args[:5]
    return (k is v and q is not k and (width, heads) == (768, 12)
            and from_transformer_module(node, 'transformers.models.siglip.modeling_siglip.SiglipMultiheadAttentionPoolingHead')
            and isinstance(_value(q), torch.Tensor) and _value(q).dtype == torch.float32
            and node.kwargs.get('training') is False and node.kwargs.get('need_weights') is True
            and node.kwargs.get('attn_mask') is None and node.kwargs.get('key_padding_mask') is None)


def _encoder_projection(node):
    # A Linear in F.linear / aten form can also result from an earlier FX pass.
    if node.target not in (F.linear, torch.ops.aten.linear.default, _linear._opoverload) and str(node.target) not in (
            '_dynamo_workaround.linear', '_dynamo_workaround.linear.default'):
        return None
    if len(node.args) > 3 or set(node.kwargs) - {'input', 'weight', 'bias'}:
        return None
    args = dict(zip(('input','weight','bias'), node.args), **node.kwargs)
    x, w, b = (args.get(k) for k in ('input','weight','bias'))
    a, weight = _value(x), _value(w)
    if not all(isinstance(t, torch.Tensor) and t.device.type == 'cuda' and t.dtype == torch.float32
               for t in (a, weight)) or a.ndim != 3 or weight.ndim != 2:
        return None
    if b is not None and (not isinstance(_value(b), torch.Tensor) or _value(b).dtype != torch.float32):
        return None
    if any(type(s) is not int for s in weight.shape):
        return None
    n, k = weight.shape
    # Vendor Linear preserves the source accumulation order independently of the
    # encoder width. Verify the actual contraction and bias axes for this node.
    if (b is not None and n > 0 and k > 0 and type(a.shape[-1]) is int and a.shape[-1] == k
            and _value(b).shape == (n,) and a.device == weight.device == _value(b).device
            and from_transformer_module(node, *_SIGLIP_LAYERS)):
        return 'siglip_encoder', (x, w, b)
    if b is None and (n, k) == (768, 768) and from_transformer_module(node, _MODERN_ATTN):
        return 'modernbert_attention_output', (x, w, b)
    return None


def preserve_projection_order(gm):
    """Keep native Linear opaque through AOT, including before residual additions."""
    records = []
    for node in gm.graph.nodes:
        if node.op != 'call_function':
            continue
        if _siglip_pool(node):
            _lower_reviewed(_linear._opoverload, _linear)
            node.target = _pool_forward
            records.append(dict(kind='siglip_pool_projection', node=node.name))
            continue
        projection = _encoder_projection(node)
        if projection is not None:
            role, args = projection
            node.target, node.args, node.kwargs = _linear._opoverload, args, {}
            node.meta['f06_vendor_projection'] = True
            records.append(dict(kind='vendor_fp32_projection', role=role, node=node.name,
                                weight_shape=list(_value(args[1]).shape)))
    if records:
        gm.recompile()
    return records
