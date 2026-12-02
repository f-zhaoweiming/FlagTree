"""Small FP32 scoring regions in captured inference graphs."""
import math
import operator

import torch
import torch.nn.functional as F
from torch import fx

from ._patterns import FusionTemplate, Match, _bind, _mul_pair, _mul_sum


def _call(node, function=None, method=None):
    return isinstance(node, fx.Node) and (
        (node.op == 'call_function' and node.target is function)
        or (node.op == 'call_method' and node.target == method))


def _positive(value):
    return type(value) in (float, int) and 0 < value <= torch.finfo(torch.float32).max and math.isfinite(value)


def _token_sum(reduction):
    if not _call(reduction, torch.sum, 'sum'):
        return None
    args = _bind(reduction, ('input', 'dim', 'keepdim', 'dtype'), dict(keepdim=False, dtype=None))
    if args and args['dim'] == 1 and args['keepdim'] is False and args['dtype'] is None:
        return args['input']
    return None


def _masked_pool(node):
    if not _call(node, F.normalize):
        return None
    norm = _bind(node, ('input', 'p', 'dim', 'eps', 'out'), dict(p=2, dim=1, eps=1e-12, out=None))
    if (not norm or norm['p'] != 2 or norm['dim'] not in (1, -1)
            or not _positive(norm['eps']) or norm['out'] is not None):
        return None
    value = norm['input']
    suffix = (node,)
    if _call(value, torch.cat):
        cat = _bind(value, ('tensors', 'dim', 'out'), dict(dim=0, out=None))
        if (not cat or cat['out'] is not None or cat['dim'] not in (1, -1)
                or not isinstance(cat['tensors'], (list, tuple)) or len(cat['tensors']) != 1):
            return None
        suffix = (value, node)
        value, = cat['tensors']
    if not _call(value, operator.truediv) or len(value.args) != 2 or value.kwargs:
        return None
    numerator, clamp = value.args
    if _call(clamp, torch.clamp, 'clamp'):
        bound = _bind(clamp, ('input', 'min', 'max'), dict(max=None))
    elif _call(clamp, torch.clamp_min, 'clamp_min'):
        bound = _bind(clamp, ('input', 'min'))
    else:
        return None
    if not bound or not _positive(bound['min']) or bound.get('max') is not None:
        return None
    count = bound['input']
    if _token_sum(numerator) is None:
        return None
    product = _mul_sum(numerator)
    cast = _token_sum(count)
    if not product or not _call(cast, method='to') or cast not in product.inputs:
        return None
    if len(cast.args) != 2 or cast.kwargs or cast.args[1] is not torch.float32:
        return None
    x = product.inputs[1] if product.inputs[0] is cast else product.inputs[0]
    weight = cast.args[0]
    prefix = (cast,)
    if _call(weight, method='expand_as') and len(weight.args) == 2 and weight.args[1] is x and not weight.kwargs:
        prefix = (weight, cast)
        weight = weight.args[0]
    if not _call(weight, torch.unsqueeze, 'unsqueeze'):
        return None
    expand = _bind(weight, ('input', 'dim'))
    if not expand or expand['dim'] not in (-1, 2) or not isinstance(expand['input'], fx.Node):
        return None
    return Match('masked_pool_l2', (weight, *prefix, *product.nodes, count, clamp, value, *suffix),
                 (x, expand['input']), (('floor', bound['min']), ('eps', norm['eps'])))


def _standardized_linear(node):
    if not _call(node, torch.sigmoid, 'sigmoid') or len(node.args) != 1 or node.kwargs:
        return None
    linear = node.args[0]
    if not isinstance(linear, fx.Node) or linear.op != 'call_function' or not (
            linear.target in (F.linear, torch.ops.aten.linear.default)
            or str(linear.target) in ('_dynamo_workaround.linear', '_dynamo_workaround.linear.default')):
        return None
    args = _bind(linear, ('input', 'weight', 'bias'))
    if not args or not all(isinstance(arg, fx.Node) for arg in args.values()):
        return None
    features = args['input']
    pair = _mul_pair(features)
    if pair:
        for center, scale in (pair, pair[::-1]):
            if (_call(center, operator.sub) and len(center.args) == 2 and not center.kwargs
                    and all(isinstance(n, fx.Node) for n in center.args)):
                return Match('standardized_linear_sigmoid', (center, features, linear, node),
                             (*center.args, scale, args['weight'], args['bias']))
    return None


LABELS = 'standardized_linear_sigmoid_labels'


def _probability_and_label(node):
    if not (_call(node, operator.ge) or _call(node, torch.ge, 'ge')
            or _call(node, torch.ops.aten.ge.Scalar)):
        return None
    comparison = _bind(node, ('input', 'other'))
    if not comparison or type(comparison['other']) is not float or comparison['other'] != 0.5:
        return None
    score = _standardized_linear(comparison['input'])
    if score:
        return Match(LABELS, (*score.nodes, node), score.inputs)
    return None


LABEL_TEMPLATE = FusionTemplate(LABELS, 1, 121, _probability_and_label)
TEMPLATES = (FusionTemplate('masked_pool_l2', 1, 120, _masked_pool),
             FusionTemplate('standardized_linear_sigmoid', 1, 120, _standardized_linear))
NAMES = frozenset(t.template_id for t in (*TEMPLATES, LABEL_TEMPLATE))


def eligible(kind, args):
    if len({v.device for v in args}) != 1 or any(v.numel() > 2**31 - 1 for v in args):
        return False
    if kind == 'masked_pool_l2':
        x, mask = args
        return (x.dtype == torch.float32 and x.ndim == 3 and mask.shape == x.shape[:2]
                and mask.dtype in (torch.bool, torch.int32, torch.int64, torch.float32)
                and 0 < x.shape[1] <= 64 and 0 < x.shape[2] <= 1024)
    x, mean, scale, w, b = args
    return (all(v.dtype == torch.float32 for v in args) and x.ndim == w.ndim == 2 and
            0 < x.shape[1] <= 256 and 0 < w.shape[0] <= 32 and x.shape[1] == w.shape[1]
            and mean.shape == scale.shape == (x.shape[1],) and b.shape == (w.shape[0],))


def bind(kind, operands, args, options, record, *, resource='cluster', result_order=None):
    import triton
    from ._p800_scoring_kernels import masked_pool_l2, standardized_linear_sigmoid
    from ._resource_codegen import _record_binary

    if kind == LABELS:
        from ._p800_scoring_kernels import standardized_mma_probability_labels
        x, _, _, w, _ = (args[i] for i in operands)
        batch, width = x.shape
        classes = w.shape[0]
        shape = (batch, classes)
        constants = (batch, width, classes, max(16, triton.next_power_of_2(width)),
                     max(16, triton.next_power_of_2(classes)))
        launch = standardized_mma_probability_labels[(triton.cdiv(batch, 16),)]
    elif kind == 'masked_pool_l2':
        x, _ = (args[i] for i in operands)
        batch, tokens, hidden = x.shape
        launch = masked_pool_l2[(batch,)]
        constants = (tokens, hidden, triton.next_power_of_2(hidden),
                     options['floor'], options['eps'])
        shape = (batch, hidden)
    else:
        x, _, _, w, _ = (args[i] for i in operands)
        batch, width = x.shape
        classes = w.shape[0]
        launch = standardized_linear_sigmoid[(batch,)]
        constants = (width, classes, triton.next_power_of_2(width), triton.next_power_of_2(classes))
        shape = (batch, classes)

    launch_options = dict(num_warps=4, num_stages=1, enable_fp_fusion=False)
    if resource == 'sdnn':
        if kind not in ('standardized_linear_sigmoid', LABELS):
            raise ValueError('SDNN scoring requires a standardized linear region')
        launch_options['resource_kind'] = 'sdnn'
        if kind != LABELS:
            launch_options['SDNN'] = True
    record.update(kernel_count=1, template=kind, constants=constants,
                  call_boundary='guarded_triton_mma_kernel' if kind == LABELS else 'guarded_triton_row_kernel')

    def call(*values):
        inputs = tuple(values[i] for i in operands)
        with torch.cuda.device(inputs[0].device):
            output = inputs[0].new_empty(shape)
            if kind == LABELS:
                labels = inputs[0].new_empty(shape, dtype=torch.uint8)
                binary = launch(*inputs, output, labels, *constants, **launch_options)
                results = (output, labels.view(torch.bool))
                outputs = tuple(results[i] for i in result_order)
            else:
                binary = launch(*inputs, output, *constants, **launch_options)
                outputs = (output,)
        if 'binary_evidence' not in record:
            record['binary_evidence'] = [_record_binary(binary, resource)]
            record['state'] = 'compiled'
        return outputs
    return call
