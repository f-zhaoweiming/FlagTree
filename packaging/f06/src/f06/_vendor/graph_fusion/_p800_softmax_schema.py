"""Softmax call contracts shared by P800 graph matchers."""
import torch
import torch.nn.functional as F

from ._model_inductor import _value


def softmax_args(node):
    """Return the tensor and explicit dimension of an out-of-place, dtype-preserving softmax."""
    if node.op == 'call_method' and node.target == 'softmax':
        names = ('self', 'dim', 'dtype')
    elif node.op == 'call_function' and node.target in (torch.softmax, torch.ops.aten.softmax.int):
        names = ('input' if node.target is torch.softmax else 'self', 'dim', 'dtype')
    elif node.op == 'call_function' and node.target is F.softmax:
        names = ('input', 'dim', '_stacklevel', 'dtype')
    elif node.op == 'call_function' and node.target is torch.ops.aten._softmax.default:
        names = ('self', 'dim', 'half_to_float')
    else:
        return None
    if len(node.args) > len(names) or not node.kwargs.keys() <= set(names[len(node.args):]):
        return None
    args = dict(zip(names, node.args), **node.kwargs)
    value, dim = args.get(names[0]), args.get('dim')
    if (not isinstance(value, torch.fx.Node) or type(dim) is not int
            or ('half_to_float' in names and args.get('half_to_float') is not False)):
        return None
    dtype = args.get('dtype')
    if dtype is not None:
        sample = _value(value)
        if dtype is not torch.float32 or not isinstance(sample, torch.Tensor) or sample.dtype != dtype:
            return None
    return value, dim
