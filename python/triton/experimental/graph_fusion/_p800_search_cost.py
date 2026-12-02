"""Static estimates for shortlisting default FP32 P800 schedules before codegen."""
import ast
import math


def bias_traffic_estimate(gm):
    """Estimate the removable bias traffic relative to the dense projections.

    The 32 FLOP/byte balance point is a ranking parameter, not a hardware bound.
    Preserve the search domain when the FX metadata cannot describe a projection.
    """
    import torch
    from ._model_inductor import _value
    count = flops = traffic = bias_traffic = 0
    for node in gm.graph.nodes:
        if node.op != 'call_function' or node.target not in (torch.nn.functional.linear, torch.ops.aten.linear.default):
            continue
        input_node = node.args[0] if node.args else node.kwargs.get('input')
        weight_node = node.args[1] if len(node.args) > 1 else node.kwargs.get('weight')
        activation, weight = _value(input_node), _value(weight_node)
        if not all(isinstance(t, torch.Tensor) and t.dtype == torch.float32
                   and all(type(i) is int and i > 0 for i in t.shape) for t in (activation, weight)):
            return None
        if activation.ndim < 2 or weight.ndim != 2 or activation.shape[-1] != weight.shape[1]:
            return None
        rows, inner, width = math.prod(activation.shape[:-1]), weight.shape[1], weight.shape[0]
        flops += 2 * rows * inner * width
        traffic += 4 * (rows * inner + inner * width + rows * width)
        if node.kwargs.get('bias', node.args[2] if len(node.args) > 2 else None) is not None:
            bias_traffic += 8 * rows * width
        count += 1
    if count < 2:
        return None
    return dict(projections=count, flops=flops, operand_bytes=traffic, bias_copy_bytes=bias_traffic,
                estimated_bias_share=bias_traffic / max(traffic, flops / 32))


def packet_start(source, signature, requested, usable_stack):
    """Estimate double-buffered traffic on pointwise kernels with multiple index streams.

    Estimate only the initial packet. The compiler checks the actual ELF stack at
    each attempt. A simple copy, unknown AST or mixed dtype retains its old policy.
    """
    if requested != 2048:
        return None
    pointers = {v for v in signature.values() if isinstance(v, str) and v.startswith('*')}
    if pointers != {'*fp32'}:
        return None
    try:
        functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
    except SyntaxError:
        return None
    if len(functions) != 1:
        return None
    body = ast.Module(body=functions[0].body, type_ignores=[])
    streams, index_shapes = 0, set()
    for n in ast.walk(body):
        if isinstance(n, (ast.For, ast.While, ast.If)):
            return None
        if not isinstance(n, ast.Call) or ast.unparse(n.func) not in ('tl.load', 'tl.store'):
            continue
        addr = n.args[0] if n.args else None
        if not isinstance(addr, ast.BinOp) or not isinstance(addr.op, ast.Add) or not isinstance(addr.left, ast.Name):
            return None
        streams += 1
        index_shapes.add(ast.dump(addr.right))
    if len(index_shapes) < 2:
        return None
    # Two packets per stream for overlapped input/output staging. Leave room
    # for scalar state. 512 is the smallest policy packet; ELF retuning can go lower.
    size = next((b for b in (2048, 1024) if 2 * streams * b + 256 <= usable_stack), 512)
    return dict(requested=requested, initial=size, estimated_stack=2 * streams * requested + 256,
                stack_budget=usable_stack, memory_streams=streams, index_streams=len(index_shapes))
