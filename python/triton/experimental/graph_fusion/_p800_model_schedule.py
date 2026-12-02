"""P800 alternatives for Inductor's complete FP32 tensor graph.

Inductor generates pointwise bodies using LM-sized packets. Short softmax
uses a vector row kernel and explicit non-contiguous copies use a native clone.
"""
from contextlib import contextmanager
from functools import lru_cache
import ast
import copy
import hashlib
from pathlib import Path
from threading import RLock, get_ident

import torch
import torch.nn.functional as F
from torch._inductor.lowering import fallback_handler, register_lowering

_BACKEND_OPTION_LOCK = RLock()


@torch.library.custom_op('flagtree_p800::model_contiguous', mutates_args=())
def _contiguous(x: torch.Tensor) -> torch.Tensor:
    return x.clone(memory_format=torch.contiguous_format)


@_contiguous.register_fake
def _fake_contiguous(x):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@register_lowering(torch.ops.flagtree_p800.model_contiguous.default, type_promotion_kind=None)
def _lower_contiguous(x):
    # Keep the native block transpose opaque through decomposition, then emit
    # its ATen call directly in the wrapper.
    return fallback_handler(torch.ops.aten.clone.default, add_to_fallback_set=False)(
        x, memory_format=torch.contiguous_format)


@torch.library.custom_op('flagtree_p800::model_short_softmax', mutates_args=())
def _short_softmax(x: torch.Tensor, dim: int, revision: str = '') -> torch.Tensor:
    return torch.softmax(x, dim=dim)


@_short_softmax.register_fake
def _fake_short_softmax(x, dim, revision=''):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@register_lowering(torch.ops.flagtree_p800.model_short_softmax.default, type_promotion_kind=None)
def _lower_short_softmax(x, dim, revision=''):
    from ._p800_short_softmax import lower
    return lower(x, dim)


@lru_cache(None)
def short_softmax_revision():
    root = Path(__file__).parent
    return hashlib.sha256((root / '_p800_short_softmax.py').read_bytes() +
                          (root / '_p800_vector_rows.xpu').read_bytes()).hexdigest()


def schedule_variants(bases):
    """Cross validated arithmetic alternatives with schedules, deduplicating aliases.

    A faster tile does not make a different normalization formula acceptable.
    Keep the vendor-norm graph eligible for the same schedules as fused math.
    """
    variants, seen = [], set()
    for name, graph, regions in bases:
        if graph.code in seen:
            continue
        seen.add(graph.code)
        scheduled = copy.deepcopy(graph)
        from ._p800_broadcast_tiles import rewrite as schedule_broadcasts
        copies = preserve_block_transpose(scheduled) + preserve_short_softmax(scheduled)
        copies += schedule_broadcasts(scheduled)
        for suffix in ('', '2048'):
            variants.append((name + suffix, copy.deepcopy(scheduled), regions + copies))
        if any(n.op == 'call_function' and n.target in
               (F.linear, torch.ops.aten.linear.default, torch.ops.aten.addmm.default)
               for n in scheduled.graph.nodes):
            variants.append((name + '_native_bias_mm2048', copy.deepcopy(scheduled),
                regions + copies + [dict(kind='fp32_mm_native_bias', state='inductor_lowering_candidate')]))
    return variants


def _add_bias_to_product(product, bias):
    from torch._inductor import ir
    from torch._inductor.virtualized import V

    if V.graph.cpp_wrapper:
        return fallback_handler(torch.ops.aten.add.Tensor, add_to_fallback_set=False)(product, bias)

    # addmm owns this fresh GEMM buffer. Keep a single storage identity through
    # reuse planning, including when other GEMMs have the same shape.
    inputs = [ir.ExternKernel.realize_input(t) for t in (product, bias)]
    write = ir.MutatingFirstArgExternKernel(
        None, ir.NoneLayout(device=product.get_device()), ir.ExternKernel.unwrap_storage(inputs),
        constant_args=(), python_kernel_name='torch.ops.aten.add_.Tensor',
    )
    V.graph.mark_buffer_mutated(product.get_name())
    write.name = V.graph.register_buffer(write)
    V.graph.register_operation(write)
    return product


@contextmanager
def _split_fp32_addmm(enabled):
    """Avoid the SDK's materialized bias broadcast in unit-scale FP32 addmm."""
    if not enabled:
        yield
        return
    from torch._inductor.lowering import lowerings
    from torch._inductor.kernel import mm as _mm_registration  # noqa: F401
    op = torch.ops.aten.addmm.default
    original = lowerings[op]
    def split(bias, lhs, rhs, *, beta=1, alpha=1):
        if (type(alpha) in (int, float) and type(beta) in (int, float)
                and alpha == 1 and beta == 1
                and all(x.get_dtype() == torch.float32 for x in (bias, lhs, rhs))):
            product = lowerings[torch.ops.aten.mm.default](lhs, rhs)
            return _add_bias_to_product(product, bias)
        # Preserve scaling, NaN/zero-beta semantics and other dtypes verbatim.
        return original(bias, lhs, rhs, beta=beta, alpha=alpha)
    try:
        lowerings[op] = split
        yield
    finally:
        lowerings[op] = original


@contextmanager
def _compile_buffer_option(fn, buffer_bytes, resource_kind=None, *, sdnn_tensor_bytes=None,
                           reduction_reuse=False, reduction_tree=False, row_shared=False,
                           reduction_half_cache=False, fp_fusion=None, unroll_control=None,
                           ordered_row_reuse=False, dma_pipeline=None):
    """Torch 2.9's whitelist drops XPU metadata; bind it to this JIT only."""
    import triton
    if buffer_bytes not in (512, 1024, 2048):
        raise ValueError('Unsupported model schedule buffer size')
    if dma_pipeline is not None and (type(dma_pipeline) is not int or dma_pipeline not in (0, 1, 2)):
        raise ValueError('Unsupported DMA schedule')
    # Template precompilation runs in threads while the graph's parent holds
    # Dynamo's compile_lock and waits for them. Reacquiring that lock here
    # deadlocks. Serialize only this temporary hook, and match the worker too.
    with _BACKEND_OPTION_LOCK:
        original = triton.compile
        owner = get_ident()
        forwarded = []
        def compile_with_option(source, *args, **kwargs):
            matching = get_ident() == owner and getattr(source, 'fn', None) is fn
            if matching:
                kwargs['options'] = dict(kwargs.get('options') or {}, buffer_size_limit=buffer_bytes)
                if reduction_reuse or reduction_tree or row_shared:
                    kwargs['options'].update(xpu_reduction_reuse=bool(reduction_reuse),
                                             xpu_reduction_half_cache=bool(reduction_half_cache),
                                             xpu_reduction_tree=bool(reduction_tree),
                                             xpu_row_shared=bool(row_shared))
                if unroll_control is not None:
                    kwargs['options']['isCloseUnrollControl'] = not bool(unroll_control)
                if ordered_row_reuse:
                    kwargs['options']['xpu_ordered_row_reuse'] = True
                if dma_pipeline is not None:
                    kwargs['options']['xpu_dma_pipeline'] = dma_pipeline
                if fp_fusion is not None:
                    kwargs['options']['enable_fp_fusion'] = bool(fp_fusion)
                if resource_kind is not None:
                    kwargs['options']['resource_kind'] = resource_kind
                if sdnn_tensor_bytes is not None:
                    kwargs['options']['xpu_sdnn_tensor_bytes'] = sdnn_tensor_bytes
            result = original(source, *args, **kwargs)
            if matching:
                forwarded.append(result)
            return result
        try:
            triton.compile = compile_with_option
            yield forwarded
        finally:
            triton.compile = original


def _validate_buffer_option(binary, requested, forwarded):
    """Distinguish lost options from the backend's safe stack-budget retuning."""
    applied = (any(value is binary for value in forwarded)
               or getattr(binary, '_p800_requested_buffer_size', None) == requested)
    actual = getattr(getattr(binary, 'metadata', None), 'buffer_size_limit', None)
    # The XPU compiler halves this limit until the emitted ELF fits. Requiring
    # equality rejected those legal kernels. A lower value alone is not proof
    # that Torch forwarded the option, so retain the per-compilation evidence.
    if (not applied or type(actual) is not int or not 16 <= actual <= requested
            or actual & (actual - 1)):
        raise RuntimeError('XPU model schedule buffer option was not applied or retuned legally')
    binary._p800_requested_buffer_size = requested
    return dict(requested=requested, actual=actual, retuned=actual != requested)


def p800_fixed_config(*args, _f06_packet_budget=None, **kwargs):
    """Preserve backend options through deferred compilation; no launch wrapper."""
    from torch._inductor.runtime.triton_heuristics import fixed_config
    meta = kwargs['triton_meta']
    requested = meta['buffer_size_limit']
    decorate = fixed_config(*args, **kwargs)
    def apply(fn):
        estimate = None
        if _f06_packet_budget is not None:
            from ._p800_search_cost import packet_start
            estimate = packet_start(fn.src, meta['signature'], requested, _f06_packet_budget)
        buffer_bytes = estimate['initial'] if estimate is not None else requested
        tuner = decorate(fn)
        original = tuner._precompile_config
        def compile_config(*a, **kw):
            with _compile_buffer_option(fn, buffer_bytes) as forwarded:
                result = original(*a, **kw)
            binary = getattr(result, 'kernel', result)
            tuner.p800_buffer_choice = _validate_buffer_option(binary, buffer_bytes, forwarded)
            if estimate is not None:
                tuner.p800_buffer_choice['packet_estimate'] = estimate
            return result
        tuner._precompile_config = compile_config
        return tuner
    return apply


def _row_reduction_configs(size_hints, configs, reduction_hint, signature, metadata):
    """Extend inner reductions within a bounded per-program footprint on P800.

    These are additional schedules of the generated expression, not alternative
    normalization formulas. Keep the original candidates and all generated masks.
    """
    from torch._inductor.runtime.hints import ReductionHint
    import triton
    pointers = [v for v in signature.values() if isinstance(v, str) and v.startswith('*')]
    if (set(size_hints) != {'x', 'r0_'} or reduction_hint != ReductionHint.INNER
            or metadata.get('no_x_dim') or metadata.get('mutated_arg_names')
            or not pointers or any(v not in ('*fp16', '*bf16', '*fp32') for v in pointers)):
        return configs
    rows, width = size_hints['x'], size_hints['r0_']
    if (type(rows) is not int or type(width) is not int or rows < 4
            or not 256 <= width <= 2048 or width & (width - 1)):
        return configs
    result = list(configs)
    existing = {c.kwargs.get('XBLOCK') for c in configs}
    for block in (4, 16, 64):
        if block <= rows and block * width <= 65536 and block not in existing:
            result.append(triton.Config({'XBLOCK': block}, num_warps=8, num_stages=1))
    return result


def _row_host_bench(tuner, launcher, *args, with_profiler=False, **kwargs):
    """Use synchronized wall time; invalid device events must not select a tile.

    Preserve Inductor's mutation/reset handling. This runs only during tuning;
    the cached launcher retains the normal direct hot path.
    """
    import math
    import statistics
    import time
    device = tuner.get_device_interface()
    stream = device.get_raw_stream(device.current_device())
    copies = tuner.copy_args_to_cpu_if_needed(*args, **kwargs)
    def call():
        cloned, cloned_kw = tuner.maybe_clone_args(copies, *args, **kwargs)
        tuner.reset_to_zero_args(*args, **kwargs)
        try:
            launcher(*cloned, **cloned_kw, stream=stream)
        finally:
            tuner.restore_args_from_cpu(copies)
    for _ in range(3):
        call()
    device.synchronize()
    samples = []
    for _ in range(7):
        start = time.perf_counter_ns()
        call()
        device.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError('Invalid P800 row reduction calibration time')
        samples.append(elapsed)
    measured = statistics.median(samples)
    tuner.p800_row_timings.append(dict(config=dict(launcher.config.kwargs),
                                      samples_ms=samples, median_ms=measured))
    return measured


def expose_embedding_mask_floor(gm):
    """Keep the verified FP32 masked-mean denominator inside the row reduction."""
    import operator
    from ._model_inductor import _value
    from ._operator_precision import _minmax_call

    records = []
    for node in gm.graph.nodes:
        call = _minmax_call(node)
        if call is None or call[0] != torch.ops.aten.clamp.default:
            continue
        summed, lower, upper = call[1]
        if type(lower) is not float or lower != 1e-9 or upper is not None or len(node.users) != 1:
            continue
        divide, = node.users
        if (divide.op != 'call_function' or divide.target != operator.truediv or len(divide.args) != 2
                or divide.args[1] is not node or summed.op != 'call_method' or summed.target != 'sum'
                or summed.args[1:] != (1,) or summed.kwargs):
            continue
        cast = summed.args[0]
        if (not isinstance(cast, torch.fx.Node) or cast.op != 'call_method' or cast.target != 'to'
                or cast.args[1:] != (torch.float32,)
                or cast.kwargs):
            continue
        mask = _value(cast.args[0])
        if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.int64 or mask.device.type != 'cuda'
                or any(type(n) is not int for n in mask.shape) or tuple(mask.shape) != (10, 54, 384)):
            continue
        # A sum of 54 int64 values converted to FP32 has magnitude < 54*2**63.
        # Even nonbinary masks are finite. The one-sided scalar floor is exactly
        # clamp_min here, including an empty mask; the native clamp stays
        # available for other bounds, dtypes and potentially nonfinite inputs.
        node.op, node.target = 'call_function', torch.ops.aten.clamp_min.default
        node.args, node.kwargs = (summed, lower), {}
        records.append(dict(kind='fp32_integer_mask_sum_floor', node=node.name, floor=lower))
    if records:
        gm.recompile()
    return records


def _embedding_reduction_xblock(source):
    """Recognize the two measured static masked FP32 reductions in generated Triton."""
    # The arithmetic body and its masks stay exactly as Inductor emitted them.
    # Power-of-two size hints alone cannot distinguish these workloads.
    lines = {line.strip() for line in source.splitlines()}
    if 'xnumel = 550' in lines and 'r0_numel = 96' in lines:
        if source.count('tl.sum(') == 1 and 'libdevice.sqrt(' in source and '1e-12' in source and '*i1' in source:
            return 16
    if 'xnumel = 3840' in lines and 'r0_numel = 54' in lines:
        if source.count('tl.sum(') == 2 and '1e-09' in source and '*i64' in source and '*fp32' in source:
            return 32
    return None


def p800_persistent_reduction(size_hints, reduction_hint=False, triton_meta=None,
                              filename=None, inductor_meta=None):
    """Persist the row search in generated code, including independent workers."""
    from torch._inductor.runtime import triton_heuristics as h
    meta = dict(inductor_meta or {}, reduction_hint=reduction_hint)
    hints = dict(size_hints)
    if meta.get('no_x_dim'):
        hints['x'] = 1
    original = h._persistent_reduction_configs(hints, reduction_hint, meta)
    configs = _row_reduction_configs(hints, original, reduction_hint,
                                    (triton_meta or {}).get('signature', {}), meta)
    embedding_block = (triton_meta or {}).get('f06_embedding_xblock')
    if embedding_block is not None:
        from triton import Config
        configs = [Config({'XBLOCK': embedding_block}, num_warps=2, num_stages=1)]
    meta['persistent_reduction'] = True
    configs = h._maybe_filter_configs_for_tma_restrictions(meta, configs)
    meta.pop('persistent_reduction')
    decorate = h.cached_autotune(hints, configs, triton_meta=triton_meta,
        inductor_meta=meta, filename=filename, heuristic_type=h.HeuristicType.PERSISTENT_REDUCTION)
    def apply(fn):
        tuner = decorate(fn)
        tuner.p800_row_candidates = [dict(c.kwargs) for c in configs]
        tuner.p800_row_timings = []
        # These fields must survive Torch's backend-option whitelist in the
        # asynchronous compiler worker, just like the fixed-config path.
        requested = 512 if embedding_block is not None else (triton_meta or {}).get('buffer_size_limit', 512)
        reuse = bool((triton_meta or {}).get('xpu_reduction_reuse', False))
        half_cache = bool((triton_meta or {}).get('xpu_reduction_half_cache', False))
        tree = bool((triton_meta or {}).get('xpu_reduction_tree', False))
        shared = bool((triton_meta or {}).get('xpu_row_shared', False))
        original = tuner._precompile_config
        def compile_config(*a, **kw):
            with _compile_buffer_option(fn, requested, 'cluster' if embedding_block is not None else None,
                                        reduction_reuse=reuse,
                                         reduction_tree=tree, row_shared=shared,
                                         reduction_half_cache=half_cache) as forwarded:
                result = original(*a, **kw)
            binary = getattr(result, 'kernel', result)
            choice = _validate_buffer_option(binary, requested, forwarded)
            cfg = a[0] if a else kw['cfg']
            tuner.p800_row_interfaces.append(dict(choice, reuse=reuse, tree=tree, shared=shared,
                half_cache=half_cache,
                interface='generated_cached_launcher',
                configuration=dict(cfg.kwargs)))
            return result
        tuner.p800_row_interfaces = []
        tuner._precompile_config = compile_config
        if len(configs) > 1:
            from functools import partial
            tuner.bench = partial(_row_host_bench, tuner)
        return tuner
    return apply


def _p800_resource_config(kind, *args, **kwargs):
    """Persist an EW/DMA candidate through Inductor's deferred compilation.

    No calibration or routing is performed here. The complete pipeline is an
    independent candidate in select_whole_model, including preprocessing.
    """
    from torch._inductor.runtime.triton_heuristics import fixed_config
    buffer_bytes = 512 if kind == 'sdnn' else kwargs['triton_meta'].get('buffer_size_limit',512)
    if kind == 'sdnn':
        kwargs['config'] = dict(kwargs['config'], XBLOCK=131072)
    kwargs['triton_meta'] = dict(kwargs['triton_meta'], buffer_size_limit=buffer_bytes)
    decorate = fixed_config(*args, **kwargs)
    def apply(fn):
        tuner = decorate(fn)
        original = tuner._precompile_config
        def compile_config(*a, **kw):
            with _compile_buffer_option(fn, buffer_bytes, kind) as forwarded:
                result = original(*a, **kw)
            binary = getattr(result, 'kernel', result)
            tuner.p800_buffer_choice = _validate_buffer_option(binary, buffer_bytes, forwarded)
            if (getattr(binary.metadata, 'is_sdnn', None) != (kind == 'sdnn')
                    or getattr(binary.metadata, 'effective_resource_kind', None) != kind):
                raise RuntimeError('P800 candidate compiled for a different resource')
            return result
        tuner._precompile_config = compile_config
        return tuner
    return apply


def p800_sdnn_config(*args, **kwargs):
    return _p800_resource_config('sdnn', *args, **kwargs)


def p800_cluster_config(*args, **kwargs):
    return _p800_resource_config('cluster', *args, **kwargs)


def sdnn_pointwise_eligibility(source, signature):
    """Prove direct elementwise memory access; leave gathers/reductions native.

    A dtype alone does not imply a layout supported by the SDNN pipeline.
    This check never rewrites expressions, masks, output aliases or casts.
    """
    pointers = {k:v for k,v in signature.items() if isinstance(v,str) and v.startswith('*')}
    if not pointers or any(v not in ('*fp16','*fp32') for v in pointers.values()):
        return False, 'non_fp16_fp32_pointer'
    # Inductor calls codegen_kernel before replacing its non-Python kernel-name
    # placeholders. Normalize only the analysis copy; return source unchanged.
    from torch._inductor.utils import Placeholder
    analysis = source.replace(str(Placeholder.KERNEL_NAME), '_f06_analysis_kernel')
    analysis = analysis.replace(str(Placeholder.DESCRIPTIVE_NAME), '_f06_analysis_kernel')
    tree = ast.parse(analysis)
    functions = [n for n in tree.body if isinstance(n,ast.FunctionDef)]
    if len(functions) != 1:
        return False, 'non_single_kernel_source'
    fn = functions[0]
    aliases = {'xindex'}
    for statement in fn.body:
        if (isinstance(statement,ast.Assign) and isinstance(statement.value,ast.Name)
                and statement.value.id in aliases):
            aliases.update(t.id for t in statement.targets if isinstance(t,ast.Name))
    memories = []
    for node in ast.walk(ast.Module(body=fn.body, type_ignores=[])):
        if isinstance(node,(ast.For,ast.While,ast.If)):
            return False, 'control_flow'
        if not isinstance(node,ast.Call):
            continue
        name = ast.unparse(node.func)
        if name in ('tl.load','tl.store'):
            memories.append(node)
            address = node.args[0]
            if not (isinstance(address,ast.BinOp) and isinstance(address.op,ast.Add)
                    and isinstance(address.left,ast.Name) and address.left.id in pointers
                    and isinstance(address.right,ast.Name) and address.right.id in aliases):
                return False, 'non_contiguous_or_broadcast_address'
            mask_index = 1 if name == 'tl.load' else 2
            mask = (node.args[mask_index] if len(node.args) > mask_index else
                    next((kw.value for kw in node.keywords if kw.arg == 'mask'), None))
            # A larger tile must not reuse an implicit divisibility assumption
            # from the Cluster tile and access beyond the logical tensor tail.
            if not isinstance(mask,ast.Name) or mask.id != 'xmask':
                return False, 'missing_or_non_extent_mask'
        elif name.endswith('.to'):
            continue
        elif name not in ('tl.program_id','tl.arange','tl.full','tl.sigmoid','tl.exp',
                           'tl.sqrt','tl.rsqrt','tl.minimum','tl.maximum','tl.where'):
            return False, 'unsupported_call:' + name
    if not memories:
        return False, 'no_memory_ops'
    return True, 'contiguous_elementwise_ew_dma'


def preserve_short_softmax(gm, *, encoder_attention_only=False, attention_routes=None):
    from ._model_inductor import _value
    from ._p800_attention_layout import rewrite as native_attention
    from ._p800_softmax_schema import softmax_args
    from ._p800_attention_route import _sites
    explicit = {s.name for s, _ in _sites(gm.graph)} if encoder_attention_only else set()
    preserve = {name for name, row in (attention_routes or {}).items() if row['decision'] == 'original_fused'}
    records = native_attention(gm, preserve) if encoder_attention_only else []
    for node in gm.graph.nodes:
        args = softmax_args(node)
        if args is None:
            continue
        tensor, dim = args
        value = _value(tensor)
        if encoder_attention_only and (node.name not in explicit or node.name in preserve):
            continue
        # The native softmax boundary keeps explicit FP32 QK and probability–V
        # products from being contracted to the P800 efficient-attention kernel.
        # softmax_args verifies that the requested dtype preserves the score tensor.
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                or value.layout != torch.strided or value.ndim < 2
                or type(dim) is not int or dim not in (-1, value.ndim - 1)
                or (not encoder_attention_only and (type(value.shape[-1]) is not int or value.shape[-1] < 2))):
            continue
        node.op, node.target = 'call_function', torch.ops.flagtree_p800.model_short_softmax.default
        node.args = (tensor, dim, short_softmax_revision())
        node.kwargs = {}
        kind = 'explicit_fp32_attention' if encoder_attention_only else 'short_softmax'
        records.append(dict(kind=kind, node=node.name, state='explicit_reduction_in_inductor_graph'))
    gm.graph.lint()
    gm.recompile()
    return records


def preserve_block_transpose(gm, nodes=None):
    from torch._prims_common import is_non_overlapping_and_dense
    from ._model_inductor import _value
    records = []
    for node in list(gm.graph.nodes if nodes is None else nodes):
        contiguous = ((node.op == 'call_method' and node.target == 'contiguous') or
                      (node.op == 'call_function' and node.target == torch.ops.aten.contiguous.default))
        explicit = (contiguous and len(node.args) == 1 and
                    (not node.kwargs or node.kwargs == {'memory_format': torch.contiguous_format}))
        reshape = ((node.op == 'call_method' and node.target == 'reshape') or
                   (node.op == 'call_function' and node.target in (torch.reshape, torch.ops.aten.reshape.default)))
        if not explicit and not (reshape and node.args):
            continue
        value = _value(node.args[0])
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                or value.layout != torch.strided or value.ndim < 2 or value.is_contiguous()
                or not all(type(n) is int for n in value.shape)):
            continue
        if explicit:
            node.op, node.target = 'call_function', torch.ops.flagtree_p800.model_contiguous.default
            node.kwargs = {}
        else:
            result = _value(node)
            if (not isinstance(result, torch.Tensor) or not result.is_contiguous()
                    or not all(type(n) is int for n in (*value.stride(), *result.shape))
                    or not is_non_overlapping_and_dense(value)):
                continue
            # Probe PyTorch's actual view-or-copy decision on storage-free
            # metadata. In particular, splitting a strided dimension can alias.
            layout = torch.empty_strided(value.shape, value.stride(), device='meta')
            if torch._C._is_alias_of(layout, layout.reshape(result.shape)):
                continue
            source = node.args[0]
            with gm.graph.inserting_before(node):
                packed = gm.graph.call_function(torch.ops.flagtree_p800.model_contiguous.default, (source,))
            packed.meta['example_value'] = value.new_empty(value.shape)
            node.replace_input_with(source, packed)
        records.append(dict(kind='block_transpose', node=node.name, state='vendor_copy_in_inductor_graph'))
    if records:
        gm.graph.lint()
        gm.recompile()
    return records


@contextmanager
def p800_lm_schedule(buffer_bytes=None, split_addmm=False, resource_kind='auto', resource_audit=None,
                     buffer_audit=None, fp16_buffer_bytes=None,
                     reduction_reuse=False, reduction_tree=False, row_shared=False,
                     reduction_half_cache=False, cost_pruning=False):
    if resource_kind not in ('auto','cluster','sdnn'):
        raise ValueError('Unknown P800 pointwise resource')
    from torch._dynamo.convert_frame import compile_lock
    from torch._inductor import config
    from torch._inductor.codegen.triton import FixedTritonConfig, TritonKernel, TritonScheduling
    from torch._inductor.virtualized import V
    original = V.choices
    original_body = TritonKernel.codegen_body
    original_kernel = TritonKernel.codegen_kernel
    original_benchmark_codegen = TritonScheduling.generate_kernel_code_from_nodes
    half_buffer_bytes = buffer_bytes if fp16_buffer_bytes is None else fp16_buffer_bytes

    def benchmark_codegen(scheduler, nodes, benchmark_kernel=False, hint_override=None):
        # Torch's standalone fusion benchmark constructs TritonKernel directly
        # and skips triton_kernel_kwargs. Benchmark the schedule that will
        # actually execute, before generating its ranges and masks.
        if any(n.is_template() for n in nodes):
            return original_benchmark_codegen(scheduler, nodes, benchmark_kernel, hint_override)
        _, (numel, rnumel) = max(nodes, key=lambda n: int(n.is_reduction())).group
        if V.graph.sizevars.size_hint(rnumel, fallback=0) != 1:
            return original_benchmark_codegen(scheduler, nodes, benchmark_kernel, hint_override)
        from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
        from torch._inductor.utils import Placeholder
        node_schedule = scheduler.generate_node_schedule(nodes, numel, rnumel)
        features = SIMDKernelFeatures(node_schedule, numel, rnumel)
        kwargs = V.choices.triton_kernel_kwargs(scheduler.kernel_type, features, [numel, rnumel], {})
        if kwargs.get('fixed_config') is None:
            return original_benchmark_codegen(scheduler, nodes, benchmark_kernel, hint_override)
        tiling = scheduler.select_tiling(node_schedule, numel, rnumel)
        kernel = scheduler.kernel_type(tiling, features=features, **kwargs)
        scheduler.codegen_node_schedule_with_kernel(node_schedule, kernel)
        with config.patch('benchmark_kernel', benchmark_kernel), V.set_kernel_handler(kernel):
            source = kernel.codegen_kernel()
        return source.replace(str(Placeholder.KERNEL_NAME), 'triton_')

    def codegen_kernel(kernel, *args, **kwargs):
        # Torch's flag name is broader than it sounds: persistent reductions
        # also consume autotune_pointwise. Disabling it globally picked a much
        # slower short masked-mean tile. Limit the calibration workaround to
        # pointwise kernels; keep native reduction choices and validation.
        if kernel.inside_reduction:
            with config.patch({'triton.autotune_pointwise': True}):
                source = original_kernel(kernel, *args, **kwargs)
        else:
            source = original_kernel(kernel, *args, **kwargs)
        row_marker = '@triton_heuristics.persistent_reduction('
        if kernel.inside_reduction and source.count(row_marker) == 1:
            block = _embedding_reduction_xblock(source)
            if block is not None:
                source = source.replace('triton_meta={', f"triton_meta={{'f06_embedding_xblock': {block}, ", 1)
            identity = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
            source = ('from triton.experimental.graph_fusion._p800_model_schedule import p800_persistent_reduction\n'
                      '# P800 row schedule policy: ' + identity + '\n' +
                      source.replace(row_marker, '@p800_persistent_reduction('))
        marker = '@triton_heuristics.fixed_config('
        use_sdnn = False
        explicit_resource = resource_kind != 'auto' and not kernel.inside_reduction and kernel.fixed_config
        if resource_kind == 'sdnn' and not kernel.inside_reduction and kernel.fixed_config:
            use_sdnn, reason = sdnn_pointwise_eligibility(source, kernel.triton_meta['signature'])
            if resource_audit is not None:
                resource_audit.append(dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                    requested='sdnn', effective='sdnn' if use_sdnn else 'cluster', reason=reason))
        if explicit_resource or (not kernel.inside_reduction and kernel.triton_meta
                                and kernel.triton_meta.get('buffer_size_limit') in (512, 1024, 2048)):
            if source.count(marker) != 1:
                raise RuntimeError('Unrecognized fixed-config code generation')
            identity = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
            decorator = ('p800_sdnn_config' if use_sdnn else 'p800_cluster_config') if explicit_resource else 'p800_fixed_config'
            prefix = 'from triton.experimental.graph_fusion._p800_model_schedule import ' + decorator + '\n'
            if cost_pruning and not explicit_resource and not kernel.inside_reduction:
                import os
                from . import _p800_search_cost
                budget = int(os.environ.get('TRITON_TUNE_BUFFER_LM_SIZE') or 8000)
                policy = hashlib.sha256(Path(_p800_search_cost.__file__).read_bytes()).hexdigest()[:16]
                # Inductor replaces placeholders when it renders the wrapper. Inspect
                # the resulting JITFunction source inside the decorator, not its template.
                prefix += ('from functools import partial\n# Packet cost model ' + policy + '\n'
                           + 'p800_packet_config = partial(p800_fixed_config, _f06_packet_budget=' + str(budget) + ')\n')
                decorator = 'p800_packet_config'
            source = prefix + '# P800 model schedule policy: ' + identity + '\n' + source.replace(marker, '@'+decorator+'(')
        return source

    def codegen_body(kernel):
        meta = kernel.triton_meta
        if getattr(kernel, 'inside_reduction', False) and meta is not None:
            pointers = [v for v in meta['signature'].values() if isinstance(v, str) and v.startswith('*')]
            if pointers and all(v in ('*fp16', '*bf16', '*fp32') for v in pointers):
                if buffer_bytes is not None:
                    meta['buffer_size_limit'] = half_buffer_bytes if set(pointers) == {'*fp16'} else buffer_bytes
                meta['xpu_reduction_reuse'] = bool(reduction_reuse)
                meta['xpu_reduction_half_cache'] = bool(reduction_half_cache)
                meta['xpu_reduction_tree'] = bool(reduction_tree)
                meta['xpu_row_shared'] = bool(row_shared)
        if buffer_bytes is not None and kernel.fixed_config and meta is not None:
            pointers = [v for v in meta['signature'].values() if isinstance(v, str) and v.startswith('*')]
            if pointers and (set(pointers) == {'*fp32'} or set(pointers) == {'*fp16'}):
                # Persist the option in generated code and its cache key. Apply
                # it only to homogeneous FP16/FP32 pointwise kernels, not integer
                # masks, conversions or reduction kernels.
                requested = half_buffer_bytes if set(pointers) == {'*fp16'} else buffer_bytes
                meta['buffer_size_limit'] = requested
                if buffer_audit is not None:
                    buffer_audit.append(dict(storage='float16' if set(pointers) == {'*fp16'} else 'float32', requested=requested))
        return original_body(kernel)

    class Choices:
        def __getattr__(self, name):
            return getattr(original, name)

        def triton_kernel_kwargs(self, kernel_cls, features, groups, kwargs):
            kwargs = original.triton_kernel_kwargs(kernel_cls, features, groups, kwargs)
            if kwargs.get('fixed_config') is not None:
                return kwargs
            numel = V.graph.sizevars.size_hint(features.numel, fallback=0)
            reduction = V.graph.sizevars.size_hint(features.reduction_numel, fallback=0)
            if reduction == 1 and numel >= 65536:
                # Decide before range/mask generation. At 32768 elements a
                # 64-core FP16 tile is capped at 1024 bytes/core, regardless
                # of a requested 2048-byte LM limit.
                block = 32768
                import torch
                names = features.buf_accesses()
                if buffer_bytes is not None and names and all(V.graph.get_dtype(n) == torch.float32 for n in names):
                    # Match one packet per core. A smaller LM limit alone
                    # creates an inner tile loop and prevents lookahead across
                    # the outer grid iteration. Decide before emitting masks.
                    block = buffer_bytes * 16
                if half_buffer_bytes == 2048 and resource_kind != 'sdnn':
                    import torch
                    names = features.buf_accesses()
                    if names and all(V.graph.get_dtype(n) == torch.float16 for n in names):
                        block = 65536
                tile = FixedTritonConfig({'XBLOCK': block, 'num_warps': 4, 'num_stages': 1})
                return dict(kwargs, fixed_config=tile)
            return kwargs

    # Flatten pointwise iteration so the fixed tile covers one contiguous packet.
    # Do not force a different reduction tile: compound masks must retain their
    # compiler-generated semantics, especially int64 attention masks at a tail.
    with compile_lock, _split_fp32_addmm(split_addmm), V.set_choices_handler(Choices()), config.patch({
        'triton.max_tiles': 1, 'triton.coalesce_tiling_analysis': False,
        'coordinate_descent_tuning': False,
        # The temporary codegen choice is not part of Torch's FX graph hash.
        # Triton and generated-source caches still key the explicit metadata.
        'fx_graph_cache': False,
    }):
        try:
            TritonKernel.codegen_body = codegen_body
            TritonKernel.codegen_kernel = codegen_kernel
            TritonScheduling.generate_kernel_code_from_nodes = benchmark_codegen
            yield
        finally:
            TritonKernel.codegen_body = original_body
            TritonKernel.codegen_kernel = original_kernel
            TritonScheduling.generate_kernel_code_from_nodes = original_benchmark_codegen
