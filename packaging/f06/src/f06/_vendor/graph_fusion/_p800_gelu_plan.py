"""Choose between numerically verified exact GELU routes on the enclosing static inference graph."""
from contextvars import ContextVar
from functools import wraps
from statistics import median
from threading import Lock

import torch


# Each compiled graph owns its plan. Other graphs, threads and reentrant calls
# retain their own scopes, including when validation or a device call raises.
active_plan = ContextVar('p800_exact_gelu_plan', default=None)


def scoped(call, policy):
    @wraps(call)
    def run(*args):
        token = active_plan.set(policy)
        try:
            return call(*args)
        finally:
            active_plan.reset(token)
    return run


def relevant_layout(shape, strides):
    from math import prod
    from ._p800_fp32_gelu import _row_pitch
    # Dense 8–12 MiB inputs straddle the crossover measured on complete
    # encoder forwards. Pitched rows can also save a separate packing copy.
    return (8 * 1024**2 <= 4 * prod(shape) <= 12 * 1024**2
            or _row_pitch(shape, strides) is not None)


def _balanced_disabled_autocast(graph):
    """Recognize complete, statically disabled autocast scopes in execution order."""
    enter = torch.amp.autocast_mode._enter_autocast
    leave = torch.amp.autocast_mode._exit_autocast
    stack = []
    matched = set()
    for node in graph.nodes:
        if node.op != 'call_function':
            continue
        if node.target is enter:
            # A context handle must stay private to its matching exit. Require
            # the static disabled CUDA spelling, which performs no dtype conversion.
            if node.args != ('cuda', None, False, None) or node.kwargs or len(node.users) != 1:
                return set()
            stack.append(node)
        elif node.target is leave:
            if not stack or node.args != (stack[-1],) or node.kwargs or node.users:
                return set()
            matched.update((stack.pop(), node))
    return set() if stack else matched


def eligible_graph(gm):
    from ._model_inductor import _calibration_writes, _value
    from ._p800_fp32_gelu import _is_kl3_device
    targets = (torch.nn.functional.gelu, torch.ops.aten.gelu.default)
    found = None
    devices = set()
    autocast_markers = _balanced_disabled_autocast(gm.graph)
    for n in gm.graph.nodes:
        value = _value(n)
        if isinstance(value, torch.Tensor) and value.device.type == 'cuda':
            devices.add(value.device)
        if n in autocast_markers or n.op not in ('call_function', 'call_method', 'call_module'):
            continue
        target = n.target
        if n.op == 'call_module' or n.is_impure() or torch.Tag.nondeterministic_seeded in getattr(target, 'tags', ()):
            return False
        name = getattr(target, '__name__', str(target))
        if name == 'embedding' and n.kwargs.get('max_norm',n.args[3] if len(n.args)>3 else None) is not None:
            return False
        if name == 'scaled_dot_product_attention' and n.kwargs.get('dropout_p',n.args[4] if len(n.args)>4 else 0.) != 0.:
            return False
        if 'dropout' in name:
            if n.kwargs.get('training', n.args[2] if len(n.args)>2 else True) is not False:
                return False
        elif any(s in name for s in ('rand', 'bernoulli', 'multinomial', 'normal_', 'manual_seed')):
            return False
        if n.op == 'call_function':
            module = getattr(target, '__module__', '') or ''
            if module == 'builtins' and name not in ('getattr','len','min','max','abs','round'):
                return False
            if not (module in ('_operator','operator','builtins','math') or module.startswith('torch')):
                return False
        if n.op != 'call_function' or target not in targets or not n.args:
            continue
        if n.kwargs.get('approximate', n.args[1] if len(n.args)>1 else 'none') != 'none':
            continue
        x = _value(n.args[0])
        if (isinstance(x,torch.Tensor) and x.device.type == 'cuda' and _is_kl3_device(x.device)
                and all(type(n) is int for n in (*x.shape,*x.stride())) and relevant_layout(x.shape,x.stride())):
            found = x.device
    if found is not None and len(devices) == 1 and not any(_calibration_writes(gm.graph, recognize_fresh_add=True)):
        return found
    return None


def select_on_graph(call, gm, record):
    device = eligible_graph(gm)
    if not device:
        return call
    from torch.utils._pytree import tree_map_only
    from ._p800_fp32_gelu import run_into, vendor_into
    from ._resource_benchmark import paired_end_to_end
    lock = Lock()
    selected = None

    # Dynamo unwraps backend functions that expose _torchdynamo_orig_callable.
    # Keep this wrapper as the graph entry so its measured choice survives installation.
    def execute(*args):
        nonlocal selected
        if selected is not None:
            return selected(*args)
        if torch.is_grad_enabled():
            return call(*args)
        with torch.cuda.device(device), lock:
            if torch.cuda.is_current_stream_capturing():
                return call(*args)
            if selected is not None:
                return selected(*args)
            sites = {}
            expected = scoped(call, (sites, None))(*args)
            if not sites:
                selected = call
                return expected
            # Preparation of a nested selector can visit rejected candidates.
            # Observe one warmed invocation to capture the selected graph only.
            sites.clear()
            expected = scoped(call, (sites, None))(*args)
            if not sites:
                selected = call
                return expected
            # A compiled graph can recycle output storage. Snapshot the reference
            # before running an alternative, preserving the actual graph dtype.
            reference = tree_map_only(torch.Tensor, lambda x: x.detach().clone(), expected)
            options = {'normal':call}
            report = dict(sites=[dict(shape=list(shape), stride=list(stride), normal=fn.__name__)
                                 for (shape,stride),fn in sites.items()], rejected={})
            record['exact_gelu_graph_selection'] = report
            for label, implementation in (('vendor', vendor_into), ('vector', run_into)):
                if all(old is implementation for old in sites.values()):
                    continue
                trial = scoped(call,(sites,implementation))
                try:
                    torch.testing.assert_close(trial(*args), reference, rtol=0., atol=0.,
                                               equal_nan=True, check_stride=True)
                except (AssertionError,ValueError,RuntimeError) as error:
                    report['rejected'][label] = str(error)[:512]
                else:
                    options[label] = trial
            if len(options)>1:
                samples = paired_end_to_end(options,args,count=8,warmup=1,seed=719)
                # Both forward/reverse orders must improve on the ordinary
                # route. Preserve it for noise or ties.
                faster = [label for label in options if label!='normal' and all(
                    median(samples[label][i::2]) < median(samples['normal'][i::2]) for i in (0,1))]
                route = min(faster,key=lambda label:median(samples[label])) if faster else 'normal'
                report['timings_us'] = samples
            else:
                route = 'normal'
            report['selected'] = route
            selected = options[route]
            return selected(*args)
    return execute
