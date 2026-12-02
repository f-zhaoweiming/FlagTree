"""FP32 exact GELU for KL3 inference."""
from copy import deepcopy
from functools import lru_cache, partial
from math import prod
from statistics import median
from threading import Lock
from time import perf_counter_ns

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl
from torch._inductor.select_algorithm import ExternKernelChoice

from ._p800_matmul import is_p800_device
from ._p800_gelu_plan import active_plan, relevant_layout


@tle.raw.dialect('xpu3', file='_p800_fp32_gelu.xpu')
def kl3_fp32_exact_gelu(x, y, pid, programs, size): ...


@triton.jit
def _fp32_exact_gelu_kernel(X, Y, size, PROGRAMS: tl.constexpr):
    length = tl.cast(size, tl.int32)
    tle.raw.call(kl3_fp32_exact_gelu, (X, Y, tl.program_id(0), tl.full((), PROGRAMS, tl.int32), length))


@tle.raw.dialect('xpu3', file='_p800_fp32_gelu.xpu')
def kl3_fp32_exact_gelu_rows(x, y, pid, programs, rows, width, pitch): ...


@triton.jit
def _fp32_exact_gelu_rows_kernel(X, Y, rows, WIDTH: tl.constexpr, PITCH: tl.constexpr, PROGRAMS: tl.constexpr):
    tle.raw.call(kl3_fp32_exact_gelu_rows, (X, Y, tl.program_id(0), tl.full((), PROGRAMS, tl.int32),
                                           tl.cast(rows, tl.int32), tl.full((), WIDTH, tl.int32),
                                           tl.full((), PITCH, tl.int32)))


def _row_pitch(shape, strides):
    """Recognize uniformly spaced dense rows with a bounded physical input span."""
    if len(shape) < 2 or strides[-1] != 1 or not shape[-1]:
        return None
    pitch = None
    rows = 1
    for length, stride in zip(reversed(shape[:-1]), reversed(strides[:-1])):
        if length == 1:
            continue
        if pitch is None:
            pitch = stride
        if stride != pitch * rows:
            return None
        rows *= length
    width = shape[-1]
    if pitch is None or pitch <= width or pitch % 16 or (rows - 1) * pitch + width > 0x7fffffff:
        return None
    return pitch


_is_kl3_device = lru_cache(maxsize=None)(is_p800_device)


def can_run(x):
    return (x.device.type == 'cuda' and x.dtype == torch.float32 and x.layout == torch.strided
            and (x.is_contiguous() or _row_pitch(x.shape, x.stride()) is not None)
            and not x.is_neg() and not x.is_conj() and x.storage_offset() % 16 == 0
            and x.numel() <= 0x7fffffff and not (torch.is_grad_enabled() and x.requires_grad)
            and _is_kl3_device(x.device))


def run_into(x, *, out):
    """Run the exact KL3 implementation in the caller's output buffer."""
    if (not can_run(x) or out.device != x.device or out.shape != x.shape or out.dtype != x.dtype
            or not out.is_contiguous() or out.storage_offset() % 16 or out.is_neg() or out.is_conj()
            or torch._C._overlaps(x, out)):
        return torch.ops.aten.gelu.out(x, approximate='none', out=out)
    size = x.numel()
    if size:
        programs = min(12, triton.cdiv(size, 256))
        with torch.cuda.device(x.device):
            if x.is_contiguous():
                _fp32_exact_gelu_kernel[(programs,)](x, out, size, PROGRAMS=programs)
            else:
                width = x.shape[-1]
                pitch = _row_pitch(x.shape, x.stride())
                _fp32_exact_gelu_rows_kernel[(programs,)](x, out, size // width, width, pitch, programs)
    return out


def vendor_into(x, *, out):
    return torch.ops.aten.gelu.out(x, approximate='none', out=out)


def run(x):
    return run_into(x, out=torch.empty_like(x))


# Minimum dense input measured to benefit from a separate vector launch.
_MIN_DENSE_ELEMENTS = 10 * 1024 * 1024 // 4


def selected_native(x):
    """Keep the ordinary tensor operator on inputs outside the native-graph candidate."""
    if (not x.is_contiguous() or x.numel() < _MIN_DENSE_ELEMENTS or not can_run(x)
            or torch.is_autocast_enabled('cuda')):
        return torch.nn.functional.gelu(x)
    return selected_into(x, out=torch.empty_like(x))


def _frozen_exact_gelu(input, *, approximate='none'):
    # Keep captured operators visible to the normal Inductor passes. This
    # Python branch also serves frames that Dynamo resumed outside capture.
    if torch.compiler.is_compiling() or approximate != 'none' or type(input) is not torch.Tensor:
        return torch.nn.functional.gelu(input, approximate=approximate)
    return selected_native(input)


def _exact_gelu_binding(value):
    if value is torch.nn.functional.gelu:
        return True
    # A bound input or custom partial may carry mutable state. Only replace
    # the ordinary spelling of the same single-input exact activation.
    return (type(value) is partial and value.func is torch.nn.functional.gelu
            and not value.args and not vars(value) and
            (not value.keywords or (set(value.keywords) == {'approximate'}
                                    and type(value.keywords['approximate']) is str
                                    and value.keywords['approximate'] == 'none')))


def frozen_gelu_candidate(owner, model):
    """Build a private Python candidate for frozen inference with callable GELU attributes.

    Parameters stay shared with the owner. Mutable module buffers and Python
    attributes belong to the candidate. The caller owns full-output validation.
    """
    if not isinstance(model, torch.nn.Module):
        return None
    sites = [(module, name, value) for module in model.modules() for name, value in vars(module).items()
             if _exact_gelu_binding(value)]
    if not sites or any(module.training for module in model.modules()):
        return None
    weights = list(model.parameters())
    if not any(p.dtype == torch.float32 and p.device.type == 'cuda' and _is_kl3_device(p.device) for p in weights):
        return None
    # Deepcopying a buffer that views a shared weight would sever the view.
    if any(torch._C._is_alias_of(buffer, p) for buffer in model.buffers() for p in weights):
        return None
    memo = {id(p): p for p in weights}
    for _, _, value in sites:
        if type(value) is partial and id(value) not in memo:
            # Retain shared bindings within the private copy, including any
            # other owner of this same partial. Its keywords are private.
            memo[id(value)] = partial(_frozen_exact_gelu, **value.keywords)
    try:
        private = deepcopy(owner, memo)
    except (TypeError, ValueError, RuntimeError):
        return None
    for module, name, value in sites:
        target = memo.get(id(module))
        expected = memo[id(value)] if type(value) is partial else value
        if target is None or target is module or vars(target).get(name) is not expected:
            return None
        if value is torch.nn.functional.gelu:
            vars(target)[name] = _frozen_exact_gelu
    return private, len(sites)


def native_graph_candidate(source):
    """Keep a native FX segment intact and replace just its eligible exact GELUs."""
    from ._model_inductor import _is_call, _value

    sites = set()
    for node in source.graph.nodes:
        if not _is_call(node, (torch.nn.functional.gelu, torch.ops.aten.gelu.default)):
            continue
        x = node.args[0] if node.args else node.kwargs.get('input', node.kwargs.get('self'))
        approximate = node.kwargs.get('approximate', node.args[1] if len(node.args) > 1 else 'none')
        value = _value(x)
        if (approximate == 'none' and isinstance(value, torch.Tensor) and value.device.type == 'cuda'
                and value.dtype == torch.float32 and all(type(n) is int for n in value.shape)
                and value.numel() >= _MIN_DENSE_ELEMENTS and value.is_contiguous()):
            sites.add(node.name)
    if not sites:
        return None

    graph = deepcopy(source.graph)
    regions = []
    for node in graph.nodes:
        if node.name in sites:
            x = node.args[0] if node.args else node.kwargs.get('input', node.kwargs.get('self'))
            node.target = selected_native
            node.args = (x,)
            node.kwargs = {}
            regions.append(dict(kind='native_graph_fp32_exact_gelu', node=node.name))
    return torch.fx.GraphModule(source, graph).forward, regions


class _TimingChoice:
    def __init__(self, elements, row_pitch):
        self.lock = Lock()
        # Below 10 MiB of input the saved device time did not pay for the
        # additional launch cost in interleaved encoder forward measurements.
        # Keep the native call there without first-use tuning or synchronization.
        self.selected = vendor_into if row_pitch is None and elements < _MIN_DENSE_ELEMENTS else None

    def calibrate(self, x, out, stream):
        # Include submission latency. Several consecutive calls amortize the
        # synchronization and reproduce the issue pattern of repeated layers.
        samples = {vendor_into: [], run_into: []}
        for implementation in samples:
            implementation(x, out=out)
        stream.synchronize()
        for order in ((vendor_into, run_into), (run_into, vendor_into)) * 2:
            for implementation in order:
                start = perf_counter_ns()
                for _ in range(4):
                    implementation(x, out=out)
                stream.synchronize()
                samples[implementation].append(perf_counter_ns() - start)
        self.selected = run_into if median(samples[run_into]) < median(samples[vendor_into]) else vendor_into


@lru_cache(maxsize=256)
def _choice_for(device, shape, row_pitch=None):
    # A cache entry holds only a lock and a function, never user tensors or streams.
    return _TimingChoice(prod(shape), row_pitch)


def selected_into(x, *, out):
    pitch = None if x.is_contiguous() else _row_pitch(x.shape, x.stride())
    policy = active_plan.get()
    if policy is not None:
        sites, forced = policy
        key = tuple(x.shape), tuple(x.stride())
        if forced is not None and key in sites:
            return forced(x, out=out)
    choice = _choice_for(x.device, tuple(x.shape), pitch)
    if choice.selected is None:
        if not can_run(x) or torch._C._overlaps(x, out):
            return vendor_into(x, out=out)
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                return vendor_into(x, out=out)
            with choice.lock:
                if choice.selected is None:
                    choice.calibrate(x, out, torch.cuda.current_stream(x.device))
    if policy is not None and forced is None and can_run(x) and relevant_layout(*key):
        sites[key] = choice.selected
    return choice.selected(x, out=out)


_CHOICE = ExternKernelChoice(selected_into, name='p800_selected_fp32_exact_gelu')


def select_lowering(x, approximate):
    import math
    import sympy
    from torch._inductor import ir

    if (approximate != 'none' or x.get_dtype() != torch.float32 or x.get_device().type != 'cuda'
            or not _is_kl3_device(x.get_device())):
        return None
    shape = x.get_size()
    if not all(isinstance(n, (int, sympy.Integer)) for n in shape):
        return None
    if not 0 < math.prod(shape) <= 0x7fffffff:
        return None
    # ExternKernelChoice can consume an existing view without realizing a packed copy.
    x.realize()
    layout = x.get_layout()
    if not isinstance(layout, (ir.FixedLayout, ir.FlexibleLayout)) or layout.offset % 16 != 0:
        return None
    if layout.is_contiguous():
        x = ir.ExternKernel.require_contiguous(x)
    elif (not all(isinstance(v, (int, sympy.Integer)) for v in layout.stride)
          or _row_pitch(shape, layout.stride) is None):
        return None
    output_layout = ir.FixedLayout(x.get_device(), torch.float32, shape, ir.FlexibleLayout.contiguous_strides(shape))
    return _CHOICE.bind([x], output_layout).output_node()
