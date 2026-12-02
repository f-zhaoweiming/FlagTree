"""P800 FP32 linear writeback using the SDK bias and exact GELU epilogues."""
from functools import lru_cache
from math import prod
from threading import local

import torch
from torch._inductor import ir
from torch._inductor.lowering import register_lowering
from torch._inductor.select_algorithm import ExternKernelChoice
from torch.nn import functional as F


from ._p800_linear_capability import supported_epilogues
from ._p800_linear_sdk import _BIAS, _GELU_BIAS, _Plan, _Unsupported, _library

_THREAD = local()


def _writeback(x, weight, bias, *, gelu, out):
    m, k, n = x.numel() // x.shape[-1], x.shape[-1], weight.shape[0]
    device = x.device.index
    if not hasattr(_THREAD, 'plans'):
        # A descriptor may be changed by its owner after a host launch returns.
        # Separate devices and streams also have independent SDK state.
        @lru_cache(32)
        def plan(device, stream, m, k, n, gelu):
            return _Plan(m, k, n, _GELU_BIAS if gelu else _BIAS)
        _THREAD.plans = plan
    with torch.cuda.device_of(x):
        stream = torch._C._cuda_getCurrentRawStream(device)
        try:
            _THREAD.plans(device, stream, m, k, n, gelu).run(x, weight, bias, out, stream)
        except _Unsupported:
            torch.addmm(bias, x.view(m, k), weight.t(), out=out.view(m, n))
            if gelu:
                torch.ops.aten.gelu.out(out, approximate='none', out=out)
    return out


@torch.library.custom_op('flagtree_p800::linear_epilogue', mutates_args=())
def _linear_epilogue(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, gelu: bool) -> torch.Tensor:
    value = F.linear(x, weight, bias)
    return F.gelu(value, approximate='none') if gelu else value


@_linear_epilogue.register_fake
def _fake(x, weight, bias, gelu):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


_choice = ExternKernelChoice(_writeback, name='p800_fp32_linear_epilogue')


@register_lowering(torch.ops.flagtree_p800.linear_epilogue.default, type_promotion_kind=None)
def _lower(x, weight, bias, gelu):
    shape = [*x.get_size()[:-1], weight.get_size()[0]]
    layout = ir.FixedLayout(x.get_device(), x.get_dtype(), shape, ir.FlexibleLayout.contiguous_strides(shape))
    inputs = [ir.ExternKernel.require_contiguous(value) for value in (x, weight, bias)]
    return _choice.bind(inputs, layout, gelu=gelu).output_node()


def rewrite(gm):
    from ._model_inductor import _value
    from ._p800_attention_route import allow_gelu_epilogue, allow_linear_epilogue

    if not allow_linear_epilogue.get():
        return []

    candidates = []
    requests = {}
    for node in list(gm.graph.nodes):
        if node.op != 'call_function' or len(node.args) != 3:
            continue
        addmm = node.target == torch.ops.aten.addmm.default
        if addmm:
            if any(key not in ('alpha', 'beta') or type(v) not in (float, int) or v != 1
                   for key, v in node.kwargs.items()):
                continue
            bias, x, weight = node.args
        elif node.target in (F.linear, torch.ops.aten.linear.default) and not node.kwargs:
            x, weight, bias = node.args
        else:
            continue
        a, w, b = (_value(arg) for arg in (x, weight, bias))
        if not all(isinstance(t, torch.Tensor) and t.layout == torch.strided and t.dtype == torch.float32
                   and t.device.type == 'cuda' and not t.is_neg() and not t.is_conj()
                   and type(t.storage_offset()) is int and t.storage_offset() == 0
                   and all(type(s) is int for s in (*t.shape, *t.stride()))
                   for t in (a, w, b)):
            continue
        if a.device != w.device or w.device != b.device or (torch.is_grad_enabled() and
                any(t.requires_grad for t in (a, w, b))):
            continue
        if a.ndim < 2 or w.ndim != 2 or b.ndim != 1 or not (a.is_contiguous() and b.is_contiguous()):
            continue
        if addmm and (a.ndim != 2 or not w.t().is_contiguous()):
            continue
        if not addmm and not w.is_contiguous():
            continue
        n, k = reversed(w.shape) if addmm else w.shape
        shape = (prod(a.shape[:-1]), k, n)
        if min(shape) <= 0 or a.shape[-1] != k or b.shape[0] != n or _library() is None:
            continue
        user = next(iter(node.users)) if len(node.users) == 1 else None
        # SDNN can change the last bits across a stack of projections. Admit the
        # joint writeback only inside a build checked against all public outputs.
        gelu = (allow_gelu_epilogue.get() and user is not None and user.op == 'call_function'
                and user.target == torch.ops.flagtree_p800.vendor_gelu.default
                and user.args == (node, 'none') and not user.kwargs)
        keys = requests.setdefault(a.device, set())
        keys.add((*shape, False))
        if gelu:
            keys.add((*shape, True))
        candidates.append((node, addmm, shape, a.device, user if gelu else None))

    supported = {device: supported_epilogues(device, keys) for device, keys in requests.items()}
    records = []
    for node, addmm, shape, device, user in candidates:
        gelu = user is not None and (*shape, True) in supported[device]
        if not gelu and (*shape, False) not in supported[device]:
            continue
        # An earlier GELU fusion may already have replaced an input of this node.
        if addmm:
            bias, x, weight = node.args
            w = _value(weight)
            with gm.graph.inserting_before(node):
                weight = gm.graph.call_function(torch.ops.aten.t.default, (weight,))
                weight.meta['val'] = w.t()
        else:
            x, weight, bias = node.args
        node.target = torch.ops.flagtree_p800.linear_epilogue.default
        node.args, node.kwargs = (x, weight, bias, gelu), {}
        if gelu:
            user.replace_all_uses_with(node)
            gm.graph.erase_node(user)
        records.append(dict(kind='sdnn_linear_epilogue', node=node.name, shape=shape,
                            epilogue='gelu_bias' if gelu else 'bias', workspace_bytes=0))
    if records:
        gm.graph.lint()
        gm.recompile()
    return records
