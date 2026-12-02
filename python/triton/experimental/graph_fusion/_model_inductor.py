"""Inference whole-graph scheduling, with P800 pattern exposure and host timing.

Rewrites happen before AOTAutograd; Inductor owns allocation, scheduling and
kernel generation. No Python region module remains on the warm execution path.
"""
import copy
from contextlib import nullcontext
import math
import operator
import statistics
import threading

import torch
from torch import fx
import torch.nn.functional as F


def _value(node):
    return node.meta.get('example_value', node.meta.get('val')) if isinstance(node, fx.Node) else None


def _is_call(node, targets):
    return isinstance(node, fx.Node) and node.op == 'call_function' and node.target in targets


def expose_linear(gm):
    records = []
    for node in gm.graph.nodes:
        if node.op == 'call_function' and str(node.target) in (
                '_dynamo_workaround.linear', '_dynamo_workaround.linear.default'):
            node.target = torch.ops.aten.linear.default
            records.append(dict(kind='linear', node=node.name, state='exposed_to_inductor'))
    gm.graph.lint()
    gm.recompile()
    return records


def expose_fp32_patterns(gm):
    """Keep live residual outputs; eliminate only internal low precision casts.

    New nodes occupy the old operation's position. No topological reordering
    across masks or other mutations is performed. Inductor may choose multiple
    kernels when a supported reduction schedule is more profitable.
    """
    graph = gm.graph
    records = []
    for node in list(graph.nodes):
        if _is_call(node, (F.layer_norm, torch.ops.aten.layer_norm.default)):
            names = ('input', 'normalized_shape', 'weight', 'bias', 'eps', 'cudnn_enable')
            bound = dict(zip(names, node.args), **node.kwargs)
            add = bound.get('input')
            if not _is_call(add, (operator.add, torch.add, torch.ops.aten.add.Tensor)):
                continue
            if len(add.args) != 2 or add.kwargs.get('alpha', 1) != 1 or set(add.kwargs) - {'alpha'}:
                continue
            # Adjacent pure operations only: no recomputation after intervening mutations.
            if add.next is not node:
                continue
            vals = [_value(x) for x in add.args]
            if not all(isinstance(v, torch.Tensor) for v in vals):
                continue
            dtype = vals[0].dtype
            if dtype not in (torch.float32, torch.float16, torch.bfloat16) or vals[1].dtype != dtype:
                continue
            external = [u for u in add.users if u is not node]
            record = dict(kind='residual_layernorm', node=node.name, outputs=2 if external else 1,
                          broadcast=tuple(vals[0].shape) != tuple(vals[1].shape), state='exposed_to_inductor')
            records.append(record)
            if dtype == torch.float32:
                continue
            with graph.inserting_before(add):
                a32 = graph.call_method('to', (add.args[0], torch.float32))
                b32 = graph.call_method('to', (add.args[1], torch.float32))
                sum32 = graph.call_function(operator.add, (a32, b32))
                if external:
                    residual = graph.call_method('to', (sum32, dtype))
                    residual.meta = dict(add.meta)
                    for user in external:
                        user.replace_input_with(add, residual)
            with graph.inserting_before(node):
                w, b = bound.get('weight'), bound.get('bias')
                w32 = graph.call_method('to', (w, torch.float32)) if w is not None else None
                b32 = graph.call_method('to', (b, torch.float32)) if b is not None else None
                norm32 = graph.call_function(F.layer_norm, (sum32, bound['normalized_shape'],
                    w32, b32, bound.get('eps', 1e-5)))
                result = graph.call_method('to', (norm32, dtype))
                result.meta = dict(node.meta)
            node.replace_all_uses_with(result)
            graph.erase_node(node)
            graph.erase_node(add)
        elif _is_call(node, (operator.mul, torch.mul, torch.ops.aten.mul.Tensor)):
            if len(node.args) != 2 or node.kwargs:
                continue
            x, sig = node.args
            if not _is_call(sig, (torch.sigmoid, torch.ops.aten.sigmoid.default)):
                x, sig = sig, x
            if (not _is_call(sig, (torch.sigmoid, torch.ops.aten.sigmoid.default))
                    or len(sig.args) != 1 or sig.kwargs):
                continue
            scale = sig.args[0]
            # Inner operations must also be pure. Replacing an out= call
            # would discard its write even when the return has one user.
            if (not _is_call(scale, (operator.mul, torch.mul, torch.ops.aten.mul.Tensor))
                    or len(scale.args) != 2 or scale.kwargs):
                continue
            if not ((scale.args[0] is x and scale.args[1] == 1.702) or
                    (scale.args[1] is x and scale.args[0] == 1.702)):
                continue
            if len(scale.users) != 1 or len(sig.users) != 1 or scale.next is not sig or sig.next is not node:
                continue
            value = _value(x)
            if not isinstance(value, torch.Tensor) or value.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                continue
            records.append(dict(kind='quick_gelu', node=node.name, state='exposed_to_inductor'))
            if value.dtype == torch.float32:
                continue
            with graph.inserting_before(scale):
                x32 = graph.call_method('to', (x, torch.float32))
                mul = graph.call_function(operator.mul, (x32, 1.702))
                sigmoid = graph.call_function(torch.sigmoid, (mul,))
                product = graph.call_function(operator.mul, (x32, sigmoid))
                result = graph.call_method('to', (product, value.dtype))
                result.meta = dict(node.meta)
            node.replace_all_uses_with(result)
            for dead in (node, sig, scale):
                graph.erase_node(dead)
    graph.lint()
    gm.recompile()
    return records


def _fp32_reference(gm):
    reference = copy.deepcopy(gm).float()
    def promote(value):
        if isinstance(value, torch.dtype) and value in (torch.float16, torch.bfloat16):
            return torch.float32
        return value
    from torch.utils._pytree import tree_map
    for node in reference.graph.nodes:
        node.args = tree_map(promote, node.args)
        node.kwargs = tree_map(promote, node.kwargs)
    reference.recompile()
    def call(*args):
        return reference(*(x.float() if isinstance(x, torch.Tensor) and x.is_floating_point() else x for x in args))
    return call


def refresh_graph_metadata(gm, example_inputs=None):
    """Infer rewritten graph values without retaining pre-rewrite dtype facts."""
    from torch._guards import detect_fake_mode
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp
    from torch.fx.passes.shape_prop import _extract_tensor_metadata
    from torch.utils._pytree import tree_map

    if example_inputs is None:
        placeholders = [n for n in gm.graph.nodes if n.op == 'placeholder']
        if any('example_value' not in n.meta and 'val' not in n.meta for n in placeholders):
            raise RuntimeError('Rewritten graph metadata requires example inputs')
        example_inputs = [_value(n) for n in placeholders]
    mode = detect_fake_mode(example_inputs)
    if mode is None:
        mode = FakeTensorMode(allow_non_fake_inputs=True)

    class Values(FakeTensorProp):
        def fetch_attr(self, target):
            value = super().fetch_attr(target)
            return mode.from_tensor(value) if isinstance(value, torch.Tensor) else value

        def run_node(self, node):
            value = super().run_node(node)
            # FakeTensorProp stores val, but the region passes prefer
            # example_value. Update both, including nested/non-tensor results.
            node.meta['example_value'] = node.meta.get('val', value)
            if 'tensor_meta' in node.meta:
                node.meta['tensor_meta'] = tree_map(
                    lambda x: _extract_tensor_metadata(x) if isinstance(x, torch.Tensor) else x,
                    node.meta['example_value'])
            return value

    Values(gm, mode=mode).propagate(*example_inputs)
    return gm


def promote_whole_graph(gm, example_inputs=None):
    """Optional strict FP32 arithmetic candidate; cast model outputs once."""
    from torch.utils._pytree import tree_map
    from ._p800_model_layernorm import _final_cast
    graph=gm.graph
    output=next(n for n in graph.nodes if n.op=='output')
    dtypes={n: _value(n).dtype for n in graph.nodes if isinstance(_value(n),torch.Tensor)}
    def dtype32(v):
        return torch.float32 if isinstance(v,torch.dtype) and v in (torch.float16,torch.bfloat16) else v
    for node in list(graph.nodes):
        node.args=tree_map(dtype32,node.args);node.kwargs=tree_map(dtype32,node.kwargs)
        if node.op == 'call_method' and node.target in ('half', 'bfloat16'):
            node.target = 'float'
    first=next(n for n in graph.nodes if n.op not in ('placeholder','get_attr'))
    for node in list(graph.nodes):
        if node.op in ('placeholder','get_attr') and dtypes.get(node) in (torch.float16,torch.bfloat16):
            users=list(node.users)
            insertion = graph.inserting_after(node) if node.op == 'get_attr' else graph.inserting_before(first)
            with insertion:
                cast=graph.call_method('to',(node,torch.float32))
            for user in users:user.replace_input_with(node,cast)
    def final_cast(n):
        if isinstance(n,fx.Node) and dtypes.get(n) in (torch.float16,torch.bfloat16):
            with graph.inserting_before(output):
                return graph.call_function(torch.ops.flagtree_p800.final_cast.default,(n,dtypes[n]))
        return n
    output.args=tree_map(final_cast,output.args)
    graph.lint();gm.recompile()
    return refresh_graph_metadata(gm, example_inputs)


def split_output_allocations(graph_module, examples, lower, audit):
    """Materialize fresh output buffers outside candidate comparisons for layout-only graphs."""
    import copy
    import torch

    nodes = list(graph_module.graph.nodes)
    output = nodes[-1]
    if output.op != 'output' or type(output.args[0]) not in (tuple, list):
        return None
    outputs = output.args[0]
    positions = {}
    factories = {}
    for node in nodes[:-1]:
        if node.op == 'placeholder':
            continue
        if node.op == 'call_method' and node.target == 'contiguous' and len(node.args) == 1 and not node.kwargs:
            continue
        if not (node.op == 'call_function' and node.target is torch.empty and set(node.users) == {output}
                and not node.all_input_nodes and 'out' not in node.kwargs):
            return None
        # Explicit constant dtype/device keep allocations independent of ambient defaults.
        if not isinstance(node.kwargs.get('dtype'), torch.dtype) or node.kwargs.get('device') is None:
            return None
        if len(node.args) != 1 or not isinstance(node.args[0], (tuple, list)):
            return None
        if any(type(size) is not int or size < 0 for size in node.args[0]):
            return None
        factories[node] = (node.args, dict(node.kwargs))
    if not factories or not all(isinstance(node, torch.fx.Node) for node in outputs):
        return None
    initialized = []
    for index, node in enumerate(outputs):
        if node in factories:
            positions.setdefault(node, []).append(index)
        else:
            initialized.append(index)
    if not initialized or set(positions) != set(factories):
        return None

    data_graph = copy.deepcopy(graph_module)
    data_output = next(node for node in data_graph.graph.nodes if node.op == 'output')
    data_output.args = (tuple(data_output.args[0][i] for i in initialized),)
    data_graph.graph.eliminate_dead_code()
    data_graph.graph.lint()
    data_graph.recompile()
    audit_start = len(audit)
    compiled = lower(data_graph, examples)
    original_type = type(outputs)
    arity = len(outputs)
    layout = [(factories[node], slots) for node, slots in positions.items()]
    if len(audit) > audit_start:
        audit[-1]['output_allocations'] = dict(output_slots=[slots for _, slots in layout],
                                               validated_slots=initialized)

    def materialize(*args):
        values = compiled(*args)
        if not isinstance(values, (tuple, list)) or len(values) != len(initialized):
            raise RuntimeError('Compiled layout graph returned unexpected output arity')
        result = [None] * arity
        for index, value in zip(initialized, values):
            result[index] = value
        for (argspec, kwargs), slots in layout:
            buffer = torch.empty(*argspec, **kwargs)
            for index in slots:
                result[index] = buffer
        return original_type(result)

    return materialize


def _compare(got, expected, tolerance):
    from ._model_precision import compare_model_outputs
    compare_model_outputs(got, expected, tolerance, allow_boxed_sequence=True)


class _ParameterPack:
    """Cache only immutable-version parameter conversions, never activations."""
    def __init__(self, fn, indices, transform=None):
        self.fn, self.indices = fn, tuple(indices)
        self.transform = transform
        self.entries = {}
        self.lock = threading.RLock()
        self.ready = None
        self.streams = set()

    @staticmethod
    def key(x):
        # Inference tensors have no version counter. A stable substitute would
        # hide legal updates made inside inference_mode, so never reuse them.
        if torch.is_inference(x):
            return None
        return (id(x), x.data_ptr(), x._version, x.dtype, x.device, tuple(x.shape), tuple(x.stride()))

    def __call__(self, *args):
        with self.lock:
            values=list(args);changed=False;device=None
            stream = None
            first_use = False
            # A partial refresh on a new stream must also wait for the cached,
            # unchanged weights. The new ready event must cover both batches.
            if self.ready is not None and self.entries:
                previous=next(iter(self.entries.values()))[2]
                stream=torch.cuda.current_stream(previous.device)
                if stream.cuda_stream not in self.streams:
                    stream.wait_event(self.ready)
                    first_use = True
            for i in self.indices:
                x=args[i]
                if not isinstance(x,torch.nn.Parameter) or x.requires_grad:
                    raise RuntimeError('Cached inference weights must remain frozen Parameters')
                key=self.key(x);entry=self.entries.get(i)
                if key is None or entry is None or entry[0]!=key:
                    entry=(key,x,x.float() if self.transform is None else self.transform(x))
                    self.entries[i]=entry;changed=True
                values[i]=entry[2]
                if x.device.type=='cuda':device=x.device
            if device is not None:
                if changed or stream is None or stream.device != device:
                    stream=torch.cuda.current_stream(device)
                if changed:
                    self.ready=torch.cuda.Event()
                    self.ready.record(stream)
                    self.streams.clear()
                elif not first_use and stream.cuda_stream not in self.streams:
                    stream.wait_event(self.ready)
                # The allocator tracks a storage/stream pair until the storage
                # is freed. Register once per stream for this cache generation.
                if stream.cuda_stream not in self.streams:
                    for i in self.indices:values[i].record_stream(stream)
                    self.streams.add(stream.cuda_stream)
            return self.fn(*values)


def _calibration_writes(graph, *, recognize_fresh_add=False):
    """Find candidate writes that can reach a lifted input or module state."""
    from torch.utils._pytree import tree_leaves
    from ._inference import _mutation_reason

    placeholders = {n: i for i, n in enumerate(n for n in graph.nodes if n.op == 'placeholder')}
    destinations = set()
    for node in graph.nodes:
        schema = getattr(node.target, '_schema', None)
        if schema is not None and schema.is_mutable:
            for i, arg in enumerate(schema.arguments):
                if arg.alias_info is not None and arg.alias_info.is_write:
                    value = node.args[i] if i < len(node.args) else node.kwargs.get(arg.name)
                    destinations.update(x for x in tree_leaves(value) if isinstance(x, fx.Node))
        elif _mutation_reason(node):
            target = node.kwargs.get('out')
            if target is None:
                target = node.args[0] if node.args else node.kwargs.get('input', node.kwargs.get('self'))
            destinations.update(x for x in tree_leaves(target) if isinstance(x, fx.Node))

    indices, state = set(), set()
    seen = set()
    while destinations:
        node = destinations.pop()
        if node in seen:
            continue
        seen.add(node)
        if node in placeholders:
            indices.add(placeholders[node])
        elif node.op == 'get_attr':
            state.add(str(node.target))
        elif (recognize_fresh_add and node.op == 'call_function' and node.target is operator.add
              and isinstance(_value(node), torch.Tensor)):
            # Tensor + tensor allocates a new output. An in-place add on
            # this fresh buffer cannot write its operands' storages.
            continue
        elif not (node.op == 'call_method' and node.target == 'clone' or
                  node.op == 'call_function' and node.target == torch.clone):
            schema = getattr(node.target, '_schema', None)
            if schema is None or any(r.alias_info is not None for r in schema.returns):
                destinations.update(node.all_input_nodes)
    return sorted(indices), sorted(state)


def _isolated_calibration_inputs(args, indices):
    """Copy writable input storages together, retaining aliased, strided views."""
    from torch.utils._pytree import tree_leaves

    tensors = {id(x): x for x in tree_leaves(args) if isinstance(x, torch.Tensor)}
    writable = [x for i in indices for x in tree_leaves(args[i]) if isinstance(x, torch.Tensor)]
    shared = {key: x for key, x in tensors.items() if any(torch._C._is_alias_of(x, y) for y in writable)}
    # Tensor deepcopy preserves shared storage. Parameter's own deepcopy clones
    # it separately, so take all the tensor views in one operation first.
    copies = copy.deepcopy([x.detach() for x in shared.values()])
    memo = dict(tensors)
    for (key, original), cloned in zip(shared.items(), copies):
        if isinstance(original, torch.nn.Parameter):
            cloned = torch.nn.Parameter(cloned, requires_grad=original.requires_grad)
        elif original.requires_grad:
            cloned.requires_grad_(True)
        memo[key] = cloned
    return copy.deepcopy(args, memo)


class _SelectGraph:
    def __init__(self, candidates, reference, tolerance, record, deferred=None, cache_path=None, retry=None):
        self.cache_path, self.retry = cache_path, retry
        self.deferred = deferred
        self.candidates, self.reference = candidates, reference
        self.tolerance, self.record = tolerance, record
        self.selected = None
        self.lock = threading.RLock()

    def __call__(self, *args):
        if self.selected is None:
            with self.lock:
                if self.selected is None:
                    self.prepare(args)
        return self.selected(*args)

    def prepare(self, args):
        from ._resource_benchmark import paired_end_to_end
        if torch.is_grad_enabled():
            raise RuntimeError('F06 whole-graph selection is inference-only')
        writes = self.record.get('calibration_writable_inputs', ())
        def private_args():
            return _isolated_calibration_inputs(args, writes) if writes else args
        expected = self.reference(*private_args())
        valid = {}
        def validate(functions):
            for name, fn in functions.items():
                self.record['preparing'] = 'validate:' + name
                try:
                    _compare(fn(*private_args()), expected, self.tolerance)
                except Exception as exc:
                    self.record['rejected'].append(dict(route=name, reason='FP32 validation', error=str(exc)))
                else:
                    valid[name] = fn
        validate(self.candidates)
        if self.retry is not None:
            retry, self.retry = self.retry, None
            if valid:
                name, self.selected = next(iter(valid.items()))
                self.record.update(state='selected', route=name, calibration_us={}, median_us={},
                                   validated_against='FP32 eager, no intermediate narrowing',
                                   regions=self.record['candidate_regions'].get(name, []))
                self.record['route_cache']['state'] = 'hit'
                self.record.pop('preparing', None)
                self.candidates = self.reference = None
                return
            failed = list(self.record['rejected'])
            full = retry()
            full.record['route_cache'].update(state='reselected', replay_rejections=failed)
            full.prepare(args)
            self.selected = full.selected
            self.candidates = self.reference = None
            return
        if self.deferred and not any(name != 'original' for name in valid):
            self.record['resource_cost_search']['fallback'] = True
            for name, build in self.deferred.items():
                self.record['preparing'] = 'compile:' + name
                try:
                    fn = build()
                except Exception as exc:
                    self.record['rejected'].append(dict(route=name, reason='compile', error=str(exc)))
                else:
                    validate({name: fn})
        self.deferred = None
        if not valid:
            raise RuntimeError('No whole-graph candidate passed FP32 validation: ' + str(self.record['rejected']))
        canonical = {}
        for name, fn in valid.items():
            canonical.setdefault(id(fn), name)
        distinct = {name: valid[name] for name in canonical.values()}
        if writes:
            samples = list(args)
            def reset(_):
                samples[:] = private_args()
            measured = paired_end_to_end(distinct, samples, count=32, warmup=5, seed=719, before_call=reset)
        else:
            measured = paired_end_to_end(distinct, args, count=32, warmup=5, seed=719)
        timing = {name: measured[canonical[id(fn)]] for name, fn in valid.items()}
        self.record['timing_aliases'] = {name: canonical[id(fn)] for name, fn in valid.items()
                                         if name != canonical[id(fn)]}
        medians = {name: statistics.median(samples) for name, samples in timing.items()}
        if any(not math.isfinite(t) or t <= 0 for t in medians.values()):
            raise RuntimeError('Invalid whole-graph host timing; selection was not cached')
        route = min(medians, key=medians.get)
        self.selected = valid[route]
        self.record.update(state='selected', route=route, calibration_us=timing,
                           median_us=medians, validated_against='FP32 eager, no intermediate narrowing')
        if self.cache_path is not None:
            from ._p800_route_cache import write_route
            self.record['route_cache']['written'] = write_route(self.cache_path, route)
        self.record['regions'] = self.record['candidate_regions'].get(route, [])
        self.record.pop('preparing', None)
        self.candidates = None
        self.reference = None


def inductor_backend(*, tolerance, environment_key, audit, precision_policy='fp32_reference',
                     precision_options=None, resource_policy='auto', graph_choice=None, candidate_names=None,
                     _cost_graph_observer=None, _capture_cost_graph=False, _execution_plans=None):
    """Compile whole-graph candidates, optionally restricted to an outer selector's routes."""
    if precision_policy not in ('fp32_reference', 'preserve_operator', 'fuse_fp32_internals', 'source_fp32_mixed'):
        raise ValueError('Unknown operator precision policy: ' + str(precision_policy))
    if precision_options and precision_policy not in ('source_fp32_mixed', 'preserve_operator', 'fuse_fp32_internals'):
        raise ValueError('Precision module scopes require the original FP32 mixed policy')
    if _capture_cost_graph and (_cost_graph_observer is None or precision_policy not in (
            'source_fp32_mixed', 'preserve_operator', 'fuse_fp32_internals')):
        raise ValueError('Cost capture requires an observer and an explicit precision policy')
    if resource_policy not in ('auto','cluster','sdnn'):
        raise ValueError('Unknown whole-graph pointwise resource policy')
    if graph_choice is not None and (precision_policy != 'fp32_reference' or resource_policy == 'auto'):
        raise ValueError('An explicit resource candidate is required for a fixed graph choice')
    requested = None if candidate_names is None else frozenset(candidate_names)
    if requested is not None and (not requested or isinstance(candidate_names, str)
            or not all(isinstance(name, str) for name in requested)
            or precision_policy != 'fp32_reference' or graph_choice is not None):
        raise ValueError('Expected a nonempty set of candidates for FP32 reference selection')

    def backend(gm, example_inputs, *, retry_record=None):
        from torch._inductor.compile_fx import compile_fx
        from torch._inductor.lowering import make_fallback
        # XPU's embedding bounds assertion currently has no __assert_fail device
        # symbol. Keep this op in the vendor runtime, including its bounds checks.
        # Registration is local to this explicitly activated inference process.
        from ._p800_inductor_gelu import _on_p800
        on_p800 = any(isinstance(x, torch.Tensor) and x.device.type == 'cuda' and _on_p800(x.device)
                       for x in example_inputs)
        if on_p800:
            from functools import partial
            from ._resource_runtime import compile_inference_inner
            from ._p800_broadcast_trig import with_broadcast_trig
            from ._p800_projection_residual import with_projection_residual
            from ._p800_strided_max import with_strided_maxima
            compile_fx = partial(compile_fx, inner_compile=with_projection_residual(with_broadcast_trig(with_strided_maxima(compile_inference_inner))))
            make_fallback(torch.ops.aten.embedding.default, warn=False)
            make_fallback(torch.ops.aten.index.Tensor, warn=False)
            # Indexed writes also emit bounds checks that require __assert_fail.
            make_fallback(torch.ops.aten.index_put.default, warn=False, override_decomp=True)
            make_fallback(torch.ops.aten.index_put_.default, warn=False, override_decomp=True)
            # Noncontiguous transpose + cat is miscompiled by this XPU backend.
            make_fallback(torch.ops.aten.cat.default, warn=False, override_decomp=True)
        if resource_policy == 'sdnn' and not on_p800:
            raise ValueError('SDNN whole-graph candidates require a P800 device')
        original = copy.deepcopy(gm)
        from ._graph_cleanup import prune_graph
        if precision_policy == 'source_fp32_mixed':
            from ._source_precision import source_mixed_candidate, SourceParameterPack
            from ._operator_precision import preserve_native_compute, _linear
            from ._p800_model_layernorm import rewrite, preserve_unmatched_norms, preserve_vendor_gelu, preserve_vendor_tanh
            options = dict(precision_options or {})
            schedule = options.pop('fp32_schedule', 'native')
            pointwise_policy = options.pop('pointwise_policy', 'generated')
            if schedule not in ('native', 'inductor', 'grouped'):
                raise ValueError('Unknown source FP32 schedule: ' + str(schedule))
            mixed, examples, indices, scopes = source_mixed_candidate(
                copy.deepcopy(gm), example_inputs, **options)
            from ._p800_projection_precision import preserve_projection_order
            regions = preserve_projection_order(mixed) if on_p800 else []
            regions += rewrite(mixed, fp32_only=True)
            refresh_graph_metadata(mixed, examples)
            preserve_unmatched_norms(mixed)
            preserve_vendor_gelu(mixed)
            preserve_vendor_tanh(mixed)
            contracts = preserve_native_compute(mixed)
            packs, groups = [], []
            if schedule != 'native':
                # Expose only FP32 contractions to the already validated
                # Inductor layouts. Half contractions retain native matrix mode.
                for node in mixed.graph.nodes:
                    if node.op == 'call_function' and node.target is _linear._opoverload and (
                            not node.meta.get('f06_vendor_projection') and _value(node.args[0]).dtype == torch.float32):
                        node.target = torch.ops.aten.linear.default
                mixed.recompile()
                from ._p800_model_schedule import preserve_block_transpose, preserve_short_softmax
                regions += preserve_block_transpose(mixed) + preserve_short_softmax(mixed)
                if schedule == 'grouped':
                    from ._p800_model_gemm import packed_weight_candidate, grouped_projection_candidate
                    packed = packed_weight_candidate(mixed, examples)
                    if packed is not None:
                        mixed, examples, packs, additions = packed
                        regions += additions
                    grouped = grouped_projection_candidate(mixed, examples)
                    if grouped is not None:
                        mixed, examples, groups, additions = grouped
                        regions += additions
            from ._pointwise_candidates import preserve_pointwise
            if _cost_graph_observer is not None:
                _cost_graph_observer(mixed, examples)
            pointwise = preserve_pointwise(mixed, pointwise_policy)
            cleanup = prune_graph(mixed)
            record = dict(backend='inductor_whole_graph', environment_key=environment_key, p800_inputs=on_p800,
                precision_policy=precision_policy, precision_options=precision_options,
                precision_contracts=contracts, source_precision_scopes=scopes,
                fp32_compute_regions=regions, cached_half_parameter_indices=list(indices),
                original_fp32_sources_retained=True, graph_code=mixed.code, regions=regions,
                rejected=[], state='awaiting_complete_model_validation',
                route='inductor_source_fp32_mixed_'+schedule, requires_original_fp32_model_validation=True)
            record.update(pointwise_implementation=pointwise_policy, native_pointwise_regions=pointwise)
            record.update(pointwise_resource_policy=resource_policy, pointwise_resource_candidates=[])
            record['graph_cleanup'] = cleanup
            audit.append(record)
            unresolved = [r['node'] for r in contracts if r['action']=='native_candidate_required']
            if unresolved:raise ValueError('Unreviewed mixed boundary: '+', '.join(unresolved))
            from ._p800_model_schedule import p800_lm_schedule
            patches = {'triton.cudagraphs': False, 'graph_partition': False, 'compile_threads': 1,
                       'max_autotune': False, 'max_autotune_gemm': False,
                       'triton.autotune_pointwise': False, 'shape_padding': False}

            def build_mixed():
                with p800_lm_schedule(buffer_bytes=2048, split_addmm=True, resource_kind=resource_policy,
                                      resource_audit=record['pointwise_resource_candidates']):
                    body = mixed.forward if _capture_cost_graph else compile_fx(mixed, examples, config_patches=patches)
                if groups:
                    from ._p800_model_gemm import GroupedProjectionPack
                    body = GroupedProjectionPack(body, groups)
                if packs:
                    from ._p800_model_gemm import pack_column_major
                    body = _ParameterPack(body, packs, transform=pack_column_major)
                return SourceParameterPack(body, len(example_inputs), indices) if indices else body

            if _capture_cost_graph or _execution_plans is None:
                return build_mixed()
            schedule_key = ('source_fp32_mixed', resource_policy, 2048, True, packs, groups, indices,
                            len(example_inputs), patches)
            return _execution_plans.compile(mixed, examples, schedule_key, build_mixed, record)
        if precision_policy in ('preserve_operator', 'fuse_fp32_internals'):
            # This is a separate original-dtype candidate, never a renamed
            # FP32-source graph. Protected operator semantics are tested
            # separately; original-FP32 accuracy and timing are evaluated at the
            # complete model entry, before selecting or caching this candidate.
            from ._operator_precision import preserve_native_compute
            from ._p800_model_layernorm import preserve_unmatched_norms, preserve_vendor_gelu, preserve_vendor_tanh
            options = dict(precision_options or {})
            pointwise_policy = options.pop('pointwise_policy', 'generated')
            require_compiled = options.pop('require_compiled', False)
            fp32_arithmetic_only = options.pop('fp32_arithmetic_only', False)
            arithmetic_boundaries = options.pop('arithmetic_boundaries', None)
            if type(fp32_arithmetic_only) is not bool:
                raise ValueError('fp32_arithmetic_only must be a bool')
            linear_schedule = options.pop('linear_schedule', 'native')
            matmul_policy = options.pop('matmul_policy', 'native')
            if matmul_policy not in ('native', 'tuned', 'full_k'):
                raise ValueError('Unknown captured matrix policy')
            if matmul_policy in ('tuned', 'full_k') and (not on_p800 or linear_schedule not in ('inductor', 'grouped')):
                raise ValueError('Tuned matrix candidates require the P800 Inductor schedule')
            pointwise_buffer_bytes = options.pop('pointwise_buffer_bytes', 2048)
            if pointwise_buffer_bytes not in (512, 1024, 2048):
                raise ValueError('Unsupported captured pointwise buffer size')
            if linear_schedule not in ('native', 'inductor', 'grouped'):
                raise ValueError('Unknown captured Linear schedule: '+str(linear_schedule))
            if options:
                raise ValueError('Unknown captured-precision options: ' + str(sorted(options)))
            protected = copy.deepcopy(gm)
            arithmetic_boundary_audit = None
            if arithmetic_boundaries is not None:
                from ._arithmetic_boundaries import check_arithmetic_boundaries
                arithmetic_boundaries = dict(arithmetic_boundaries)
                if on_p800 and arithmetic_boundaries['reviewed_sdk']:
                    from ._p800_arithmetic_runtime import reviewed_runtime
                    arithmetic_boundaries['reviewed_sdk'] = reviewed_runtime()['matched']
                arithmetic_boundary_audit = check_arithmetic_boundaries(
                    protected, **arithmetic_boundaries)
            if fp32_arithmetic_only:
                if any(isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != torch.float32
                       for x in example_inputs):
                    raise ValueError('FP32-only graph requires original FP32 inputs and state')
                # Dynamo can produce a new graph for a new shape/branch. The
                # initial preflight does not authorize unknown future compute.
                from ._arithmetic_search import graph_arithmetic
                rows = graph_arithmetic(protected, reviewed_sdk=True)
                unresolved = [r['node'] for r in rows if r['arithmetic'] not in ('none', 'conversion', 'fp32')
                              and r['operator'] != 'flagtree_p800.final_cast.default']
                if unresolved:
                    raise ValueError('FP32-only graph gained unreviewed arithmetic: ' + ', '.join(unresolved))
                promote_whole_graph(protected, example_inputs)
            fp32_regions = []
            if on_p800:
                from ._p800_model_schedule import preserve_short_softmax
                from ._p800_attention_route import choose
                from ._p800_projection_precision import preserve_projection_order
                fp32_regions += preserve_projection_order(protected)
                attention_routes = choose(protected, example_inputs) if (precision_policy == 'fuse_fp32_internals'
                    and linear_schedule == 'inductor' and not _capture_cost_graph) else {}
                fp32_regions.extend(attention_routes.values())
                fp32_regions += preserve_short_softmax(protected, encoder_attention_only=True,
                                                       attention_routes=attention_routes)
            if precision_policy == 'fuse_fp32_internals':
                from ._fp32_compute_regions import fuse_fp32_compute_regions
                fp32_regions += fuse_fp32_compute_regions(protected, example_inputs)
                from ._p800_model_layernorm import rewrite as rewrite_layernorm
                fp32_regions += rewrite_layernorm(protected, fp32_only=True)
                refresh_graph_metadata(protected, example_inputs)
                from ._fp32_compute_regions import fold_layernorm_boundary_casts
                fp32_regions += fold_layernorm_boundary_casts(protected, example_inputs)
            preserve_unmatched_norms(protected)
            preserve_vendor_gelu(protected)
            preserve_vendor_tanh(protected)
            if on_p800 and linear_schedule == 'inductor' and precision_policy == 'fuse_fp32_internals':
                from ._p800_model_schedule import expose_embedding_mask_floor
                fp32_regions += expose_embedding_mask_floor(protected)
            precision = preserve_native_compute(protected)
            exposed = []
            if linear_schedule in ('inductor', 'grouped'):
                from ._operator_precision import _linear
                for node in protected.graph.nodes:
                    if node.op == 'call_function' and node.target is _linear._opoverload:
                        if node.meta.get('f06_vendor_projection'):
                            continue
                        if matmul_policy in ('tuned', 'full_k') and _value(node.args[0]).dtype != torch.float32:
                            continue
                        # Packing is an implementation choice for an existing
                        # FP32 contraction. Never widen a captured low-precision
                        # contraction to make it eligible for this schedule.
                        if linear_schedule == 'grouped' and _value(node.args[0]).dtype != torch.float32:
                            continue
                        # Keep the captured input/weight/output dtypes. The
                        # candidate changes lowering, not the precision graph.
                        exposed.append(dict(node=node.name, input_dtype=str(_value(node.args[0]).dtype),
                                            output_dtype=str(_value(node).dtype)))
                        node.target = torch.ops.aten.linear.default
                protected.recompile()
            packs, groups, layout_regions = [], [], []
            if on_p800 and linear_schedule == 'inductor' and precision_policy == 'fuse_fp32_internals':
                from ._p800_linear_epilogue import rewrite as fuse_linear_epilogues
                from ._p800_encoder_io import route_column_affines
                # Preserve the trailing channel scale before a bias-only epilogue consumes the linear.
                layout_regions += route_column_affines(protected)
                layout_regions += fuse_linear_epilogues(protected)
            if linear_schedule == 'grouped':
                from ._p800_model_gemm import packed_weight_candidate, grouped_projection_candidate
                packed = packed_weight_candidate(protected, example_inputs)
                if packed is not None:
                    protected, example_inputs, packs, additions = packed
                    layout_regions += additions
                grouped = grouped_projection_candidate(protected, example_inputs)
                if grouped is not None:
                    protected, example_inputs, groups, additions = grouped
                    layout_regions += additions
            from ._pointwise_candidates import preserve_pointwise
            if _cost_graph_observer is not None:
                _cost_graph_observer(protected, example_inputs)
            pointwise_domain = preserve_pointwise(protected, 'native', dry_run=True)
            pointwise = preserve_pointwise(protected, pointwise_policy)
            cleanup = prune_graph(protected)
            candidate_name = ('inductor_fp32_compute_regions' if precision_policy == 'fuse_fp32_internals'
                              else 'inductor_preserve_precision')
            record = dict(backend='inductor_whole_graph', environment_key=environment_key, p800_inputs=on_p800,
                          precision_policy=precision_policy, precision_contracts=precision,
                          fp32_compute_regions=fp32_regions,
                          compute_nodes=sum(n.op.startswith('call_') for n in gm.graph.nodes),
                          regions=[], rejected=[], candidate_regions={'original': [],
                          candidate_name: precision + fp32_regions}, graph_code=protected.code,
                          requires_original_fp32_model_validation=True)
            record.update(pointwise_implementation=pointwise_policy,
                          native_pointwise_regions=pointwise,
                          pointwise_choice_domains=pointwise_domain,
                          execution_precision='captured_per_operator',
                          forced_fp32_inputs=False, capture_source='original_dtype',
                          captured_input_dtypes=[str(x.dtype) for x in example_inputs if isinstance(x, torch.Tensor)],
                          original_graph_code=original.code,
                          linear_schedule=linear_schedule, exposed_linears=exposed,
                          matmul_policy=matmul_policy, matrix_candidates=[],
                          layout_regions=layout_regions)
            if arithmetic_boundary_audit is not None:
                record['arithmetic_boundaries'] = arithmetic_boundary_audit
            if fp32_arithmetic_only:
                record.update(execution_precision='fp32_arithmetic_only',
                    capture_source='verified_fp32_arithmetic', forced_fp32_inputs=True)
            record['graph_cleanup'] = cleanup
            audit.append(record)
            prepared = original.forward
            record.update(state='awaiting_complete_model_validation', route='original')
            try:
                unresolved = [r['node'] for r in precision if r['action'] == 'native_candidate_required']
                if unresolved:
                    raise ValueError('Native precision boundary has no reviewed lowering: ' + ', '.join(unresolved))
                from ._p800_model_schedule import p800_lm_schedule
                # These graphs retain native contraction precision, but their
                # generated pointwise kernels need the same P800 tiling as the
                # FP32 candidates. Do not split addmm across precision boundaries.
                record.update(pointwise_resource_policy=resource_policy, pointwise_resource_candidates=[])
                record.update(pointwise_buffer_bytes=pointwise_buffer_bytes, fp16_buffer_kernels=[])
                patches = {'triton.cudagraphs': False, 'graph_partition': False, 'compile_threads': 1,
                           'max_autotune': False, 'max_autotune_gemm': False,
                           'triton.autotune_pointwise': False, 'shape_padding': False}

                if on_p800 and linear_schedule == 'inductor' and precision_policy == 'fuse_fp32_internals':
                    from ._p800_encoder_io import SharedAttentionPadding
                    from torch._inductor import config as inductor_config
                    if inductor_config.post_grad_custom_pre_pass is None:
                        patches['post_grad_custom_pre_pass'] = SharedAttentionPadding()

                from ._p800_gemm_candidates import public_matrix_choice
                matrix_validation = public_matrix_choice.get()
                if matrix_validation and matmul_policy in ('tuned', 'full_k'):
                    # This alternate has a separate reduction order even when
                    # the FX and its input layouts match the previous attempt.
                    patches['fx_graph_cache'] = False

                def wrap(body):
                    if groups:
                        from ._p800_model_gemm import GroupedProjectionPack
                        body = GroupedProjectionPack(body, groups)
                    if packs:
                        from ._p800_model_gemm import pack_column_major
                        body = _ParameterPack(body, packs, transform=pack_column_major)
                    return body

                def build():
                    schedule = (p800_lm_schedule(buffer_bytes=pointwise_buffer_bytes, fp16_buffer_bytes=pointwise_buffer_bytes, split_addmm=linear_schedule == 'grouped',
                                resource_kind=resource_policy, resource_audit=record['pointwise_resource_candidates'],
                                buffer_audit=record['fp16_buffer_kernels'])
                                if on_p800 else nullcontext())
                    matrix_scope = nullcontext()
                    if matmul_policy in ('tuned', 'full_k'):
                        from ._p800_gemm_candidates import p800_gemm_candidates
                        device = next(x.device for x in example_inputs
                                      if isinstance(x, torch.Tensor) and x.device.type == 'cuda')
                        matrix_scope = p800_gemm_candidates(device, record['matrix_candidates'],
                            full_k=matmul_policy == 'full_k', native_bias=linear_schedule == 'grouped')
                    with schedule, matrix_scope:
                        body = compile_fx(protected, example_inputs, config_patches=patches)
                    return wrap(body)

                if _capture_cost_graph:
                    prepared = wrap(protected.forward)
                elif _execution_plans is None:
                    prepared = build()
                else:
                    # The same FX operations can emit different kernels under a resource,
                    # matrix or buffer schedule. Packing also changes the external ABI.
                    schedule_key = (on_p800, resource_policy, pointwise_buffer_bytes,
                                    linear_schedule == 'grouped' and on_p800, matmul_policy,
                                    packs, groups, patches)
                    if matrix_validation:
                        schedule_key += (matrix_validation,)
                    prepared = _execution_plans.compile(protected, example_inputs, schedule_key, build, record)
                record['pointwise_schedule'] = 'p800_lm' if on_p800 else 'default'
                record['route'] = candidate_name
            except Exception as exc:
                record['rejected'].append(dict(route=candidate_name, reason='compile', error=str(exc)))
                if resource_policy != 'auto' or require_compiled:
                    raise
            # The original native route is already an independent whole-model
            # candidate. Do not choose between them using an inner FP16 gate or
            # subgraph timing: that could hide a faster FP32-accurate candidate.
            if on_p800 and attention_routes:
                from ._p800_attention_route import checked_segment
                return checked_segment(prepared, original.forward, lambda: backend(gm, example_inputs),
                                       attention_routes.values(), tolerance)
            return prepared
        if on_p800 and _cost_graph_observer is None:
            separated = split_output_allocations(gm, example_inputs, backend, audit)
            if separated is not None:
                return separated
        writes, bound_state = _calibration_writes(gm.graph) if graph_choice is None else ([], [])
        if bound_state:
            # Replaying a mutation on a captured module buffer would update user
            # state during tuning. A fixed graph choice already executes once.
            if requested is not None and 'original' not in requested:
                raise ValueError('Cannot replay a graph that mutates captured module state: '+str(bound_state))
            audit.append(dict(backend='inductor_whole_graph', environment_key=environment_key, p800_inputs=on_p800,
                              state='selected', route='original', regions=[], rejected=[], graph_code=gm.code,
                              calibration_mutable_attributes=bound_state))
            return gm.forward
        reference = _fp32_reference(original)
        native = copy.deepcopy(gm)
        linear = expose_linear(native)
        if on_p800:
            from ._p800_model_schedule import preserve_short_softmax
            linear += preserve_short_softmax(native, encoder_attention_only=True)
        optimized = copy.deepcopy(native)
        from ._p800_model_layernorm import rewrite as rewrite_layernorm, preserve_unmatched_norms, preserve_vendor_gelu, preserve_vendor_tanh
        preserve_vendor_tanh(native)
        preserve_vendor_tanh(optimized)
        patterns = rewrite_layernorm(optimized)
        patterns += expose_fp32_patterns(optimized)
        vendor_norms = preserve_unmatched_norms(optimized)
        record = dict(backend='inductor_whole_graph', environment_key=environment_key, p800_inputs=on_p800,
                      compute_nodes=sum(n.op.startswith('call_') for n in gm.graph.nodes),
                      regions=[], rejected=[], candidate_regions={
                          'original': [], 'inductor': linear, 'inductor_f06': linear + patterns},
                      graph_code=optimized.code, vendor_norm_fallbacks=vendor_norms)
        if writes:
            record['calibration_writable_inputs'] = writes
        record['graph_cleanup'] = {}
        if retry_record is None:
            audit.append(record)
        else:
            retry_record.clear()
            retry_record.update(record)
            record = retry_record
        record.update(pointwise_resource_policy=resource_policy, pointwise_resource_candidates=[])
        candidates = {'original': original.forward}
        patches = {'triton.cudagraphs': False, 'graph_partition': False, 'compile_threads': 1,
                   'max_autotune': False, 'max_autotune_gemm': False,
                   # The XPU event/cache-flush pointwise calibration can stall
                   # at synchronization even with valid-timestamp guards (F41).
                   # Compile one native tile per candidate; whole-graph host
                   # timing still compares the ordinary and LM schedules.
                   'triton.autotune_pointwise': False,
                   # pad_mm performs a separate GPU-graph benchmark even when
                   # GEMM autotuning is off; that SDK capture can stall on P800.
                   'shape_padding': False}
        # Identical FP32 graphs share generated code but still carry the pattern
        # audit. Avoid treating measurement noise as a choice between aliases.
        graphs = [('inductor_f06', optimized)]
        if native.code != optimized.code:
            graphs.insert(0, ('inductor', native))
        sdk_norm = copy.deepcopy(native)
        preserve_unmatched_norms(sdk_norm)
        preserve_vendor_gelu(sdk_norm)
        graphs.append(('inductor_sdk_norm', sdk_norm))
        record['candidate_regions']['inductor_sdk_norm'] = linear
        sdk_math = copy.deepcopy(optimized)
        if preserve_vendor_gelu(sdk_math):
            graphs.append(('inductor_f06_sdk_math', sdk_math))
            record['candidate_regions']['inductor_f06_sdk_math'] = linear + patterns
        fp32_inputs = [x for x in example_inputs if isinstance(x, torch.Tensor) and x.is_floating_point()]
        if on_p800 and fp32_inputs and all(x.dtype == torch.float32 for x in fp32_inputs):
            from ._p800_model_schedule import schedule_variants
            for name, scheduled, regions in schedule_variants([
                    ('inductor_p800_lm', sdk_math, linear + patterns),
                    ('inductor_p800_lm_sdk_norm', sdk_norm, linear)]):
                if '_native_bias_mm' not in name:
                    from ._p800_linear_epilogue import rewrite as fuse_linear_epilogues
                    regions = regions + fuse_linear_epilogues(scheduled)
                graphs.append((name, scheduled))
                record['candidate_regions'][name] = regions
        if any(isinstance(x, torch.Tensor) and x.dtype in (torch.float16, torch.bfloat16) for x in example_inputs):
            promoted_name = 'inductor_f06_fp32'
            try:
                promoted = promote_whole_graph(copy.deepcopy(sdk_math), example_inputs)
                graphs.append((promoted_name, promoted))
                record['candidate_regions'][promoted_name] = linear + patterns
                if on_p800:
                    # Metadata at the native entry still describes half-precision scores.
                    # Reuse the existing FP32 matcher after promotion and retain the
                    # unmodified graph in the same accuracy and latency comparison.
                    promoted_name = 'inductor_f06_fp32_attention'
                    attention = copy.deepcopy(promoted)
                    regions = preserve_short_softmax(attention, encoder_attention_only=True)
                    if regions:
                        graphs.append((promoted_name, attention))
                        record['candidate_regions'][promoted_name] = linear + patterns + regions
            except Exception as exc:
                record['rejected'].append(dict(route=promoted_name, reason='metadata inference', error=str(exc)))
        from ._execution_plan import ExecutionPlans
        plans = ExecutionPlans()
        plan_sources = {}
        record['execution_plan_aliases'] = {}

        cost_pruning = on_p800 and resource_policy == 'auto' and graph_choice is None and bool(fp32_inputs) and all(
            x.dtype == torch.float32 for x in fp32_inputs)
        cache_path = replay = None
        if requested is None and on_p800 and resource_policy == 'auto' and graph_choice is None and all(
                x.dtype == torch.float32 for x in fp32_inputs):
            from ._p800_route_cache import route_file, read_route
            device = next(x.device for x in example_inputs if isinstance(x, torch.Tensor) and x.device.type == 'cuda')
            cache_path = route_file(gm, example_inputs, device, tolerance, environment_key)
            if retry_record is None:
                replay = read_route(cache_path)
            record['route_cache'] = dict(state='miss' if cache_path else 'ineligible',
                                         key=cache_path.stem if cache_path else None)
        chosen = graph_choice if replay is None else replay
        deferred = {}
        defer_bias = False
        if cost_pruning:
            from ._p800_search_cost import bias_traffic_estimate
            estimate = bias_traffic_estimate(native)
            # The SDK-normalization split-bias route remains available. Spend
            # the second split-bias compilation only on graphs with high bias traffic.
            defer_bias = (estimate is not None and estimate['estimated_bias_share'] < 0.35
                          and any(n == 'inductor_p800_lm_sdk_norm_native_bias_mm2048' for n, _ in graphs))
            record['resource_cost_search'] = dict(projection_cost=estimate, deferred=[], fallback=False)

        def compile_base(name, graph):
            record['graph_cleanup'][name] = prune_graph(graph)
            lm = name.startswith('inductor_p800_lm')
            buffer_bytes = (2048 if name.endswith('2048') else None) if lm else 2048
            split_addmm = lm and '_native_bias_mm' in name
            scheduled = lm or (resource_policy != 'auto' and on_p800)
            physical = (resource_policy, buffer_bytes, split_addmm) if scheduled else ()
            facts = {'pointwise_resource_candidates': []}

            def build():
                scope = nullcontext()
                if scheduled:
                    from ._p800_model_schedule import p800_lm_schedule
                    scope = p800_lm_schedule(buffer_bytes=buffer_bytes, split_addmm=split_addmm,
                                             resource_kind=resource_policy,
                                             resource_audit=facts['pointwise_resource_candidates'], cost_pruning=cost_pruning)
                with scope:
                    return compile_fx(graph, example_inputs, config_patches=patches)

            body = plans.compile(graph, example_inputs, (physical, patches), build, facts)
            token = facts.get('execution_plan_id')
            if token is not None and token in plan_sources:
                record['execution_plan_aliases'][name] = plan_sources[token]
            else:
                if token is not None:
                    plan_sources[token] = name
                record['pointwise_resource_candidates'].extend(facts['pointwise_resource_candidates'])
            return body

        if requested is not None:
            record['requested_candidates'] = sorted(requested)
            if 'original' not in requested:
                candidates.pop('original', None)
        wanted = requested if chosen is None else {chosen}
        if on_p800 and (wanted is None or 'native_fp32_gelu' in wanted):
            from ._p800_fp32_gelu import native_graph_candidate
            native_gelu = native_graph_candidate(original)
            if native_gelu is not None:
                candidates['native_fp32_gelu'], record['candidate_regions']['native_fp32_gelu'] = native_gelu
        for name, graph in graphs:
            if wanted is not None:
                related = {name}
                if name.startswith('inductor_p800_lm') and name.endswith('2048'):
                    related.add(name[:-4]+'_packed_gemm2048')
                    if '_native_bias_mm' in name:
                        related.add(name[:-4]+'_grouped_proj2048')
                if name in ('inductor_f06_fp32', 'inductor_f06_fp32_attention'):
                    related.add(name + '_packed')
                if wanted.isdisjoint(related):
                    continue
            # Keep the 2 KiB graphs available as inputs for packed GEMM variants.
            # Their standalone schedules participate only when explicitly requested.
            prune_base = name in ('inductor_p800_lm2048', 'inductor_p800_lm_sdk_norm2048') and chosen != name
            if requested is not None:
                prune_base = name not in requested
            defer_base = requested is None and replay is None and defer_bias and name == 'inductor_p800_lm_native_bias_mm2048'
            if defer_base:
                deferred[name] = lambda name=name, graph=graph: compile_base(name, graph)
                record['resource_cost_search']['deferred'].append(name)
                prune_graph(graph)
            elif prune_base:
                parent_regions = record['candidate_regions'][name]
                if requested is None:
                    del record['candidate_regions'][name]
                prune_graph(graph)
            elif replay is not None and name != replay:
                prune_graph(graph)
            else:
                record['preparing'] = 'compile:' + name
                try:
                    candidates[name] = compile_base(name, graph)
                except Exception as exc:
                    record['rejected'].append(dict(route=name, reason='compile', error=str(exc)))
            if name.startswith('inductor_p800_lm') and name.endswith('2048') and name != replay:
                if not prune_base:
                    parent_regions = record['candidate_regions'][name]
                packed_name = name[:-4] + '_packed_gemm2048'
                try:
                    from ._p800_model_gemm import packed_weight_candidate, pack_column_major
                    wants_packed = requested is None or packed_name in requested
                    packed = None
                    if wants_packed and replay in (None, packed_name):
                        packed = packed_weight_candidate(graph, example_inputs)
                    if packed is not None:
                        packed_graph, examples, indices, regions = packed
                        record['preparing'] = 'compile:' + packed_name
                        from ._p800_model_schedule import p800_lm_schedule
                        with p800_lm_schedule(buffer_bytes=2048, split_addmm='_native_bias_mm' in name,
                                resource_kind=resource_policy, resource_audit=record['pointwise_resource_candidates'], cost_pruning=cost_pruning):
                            body = compile_fx(packed_graph, examples, config_patches=patches)
                        candidates[packed_name] = _ParameterPack(body, indices, transform=pack_column_major)
                        record['candidate_regions'][packed_name] = parent_regions + regions
                except Exception as exc:
                    record['rejected'].append(dict(route=packed_name, reason='compile', error=str(exc)))
                grouped_name = name[:-4] + '_grouped_proj2048'
                if '_native_bias_mm' in name and replay != packed_name and (requested is None or grouped_name in requested):
                    from ._p800_model_schedule import p800_lm_schedule
                    try:
                        from ._p800_model_gemm import grouped_projection_candidate, GroupedProjectionPack
                        # Reuse the validated contraction layout where eligible.
                        base_graph, base_examples, packed_indices = graph, example_inputs, []
                        base_regions = record['candidate_regions'][name]
                        packed_base = packed_weight_candidate(graph, example_inputs)
                        if packed_base is not None:
                            base_graph, base_examples, packed_indices, pack_regions = packed_base
                            base_regions = base_regions + pack_regions
                        grouped = grouped_projection_candidate(base_graph, base_examples)
                        if grouped is not None:
                            grouped_graph, examples, groups, regions = grouped
                            record['preparing'] = 'compile:' + grouped_name
                            with p800_lm_schedule(buffer_bytes=2048, split_addmm=True,
                                    resource_kind=resource_policy, resource_audit=record['pointwise_resource_candidates']):
                                body = compile_fx(grouped_graph, examples, config_patches=patches)
                            body = GroupedProjectionPack(body, groups)
                            if packed_indices:
                                body = _ParameterPack(body, packed_indices, transform=pack_column_major)
                            candidates[grouped_name] = body
                            record['candidate_regions'][grouped_name] = base_regions + regions
                    except Exception as exc:
                        record['rejected'].append(dict(route=grouped_name, reason='compile', error=str(exc)))
            if name in ('inductor_f06_fp32','inductor_f06_fp32_attention') and (requested is None or name+'_packed' in requested):
                # Hoist only parameter casts. Dynamo still guards the original
                # model dtypes; this private callable receives guarded FP32 packs.
                indices=[i for i,x in enumerate(example_inputs) if isinstance(x,torch.nn.Parameter)
                         and not x.requires_grad and x.dtype in (torch.float16,torch.bfloat16)]
                if indices:
                    try:
                        packed_name=name+'_packed'
                        record['preparing'] = 'compile:'+packed_name
                        from torch._guards import detect_fake_mode
                        mode=detect_fake_mode()
                        if mode is None:continue
                        with mode:
                            examples=[torch.empty_strided(x.shape,x.stride(),dtype=torch.float32,device=x.device)
                                      if i in indices else x for i,x in enumerate(example_inputs)]
                        packed_graph=copy.deepcopy(graph)
                        # AOTAutograd re-executes the graph with these examples.
                        # Replace the input metadata, leaving intermediate
                        # inference to AOT rather than reusing half input facts.
                        inputs=[n for n in packed_graph.graph.nodes if n.op=='placeholder']
                        for node,value in zip(inputs,examples):
                            node.meta['example_value']=value
                            node.meta.pop('val',None)
                        refresh_graph_metadata(packed_graph, examples)
                        body=compile_fx(packed_graph,examples,config_patches=patches)
                        candidates[packed_name]=_ParameterPack(body,indices)
                        record['candidate_regions'][packed_name]=record['candidate_regions'][name]
                        record['packed_parameters']=len(indices)
                    except Exception as exc:
                        record['rejected'].append(dict(route=packed_name,reason='compile',error=str(exc)))
        if requested is not None:
            record['candidate_regions'] = {name: regions for name, regions in record['candidate_regions'].items()
                                           if name in requested}
            record['compiled_candidates'] = sorted(candidates)
        if graph_choice is not None:
            if graph_choice not in candidates:
                raise RuntimeError('Requested whole-graph resource candidate did not compile: '+str(record['rejected']))
            record.update(route=graph_choice, state='awaiting_complete_model_validation',
                          requires_original_fp32_model_validation=True)
            record.pop('preparing', None)
            return candidates[graph_choice]
        if replay is not None:
            replay_candidates = {replay: candidates[replay]} if replay in candidates else {}
            return _SelectGraph(replay_candidates, reference, tolerance, record, cache_path=cache_path,
                                retry=lambda: backend(gm, example_inputs, retry_record=record))
        return _SelectGraph(candidates, reference, tolerance, record, deferred, cache_path=cache_path)
    def select_activation(graph, examples):
        prepared = backend(graph, examples)
        if not any(isinstance(x,torch.Tensor) and x.device.type=='cuda' for x in examples):
            return prepared
        from ._p800_gelu_plan import select_on_graph
        return select_on_graph(prepared, graph, audit[-1] if audit else {})
    return select_activation
