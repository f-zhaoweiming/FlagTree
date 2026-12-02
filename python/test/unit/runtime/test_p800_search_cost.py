from unittest.mock import patch

import torch
from torch import fx
from triton.experimental.graph_fusion._model_inductor import _SelectGraph
from triton.experimental.graph_fusion._p800_search_cost import bias_traffic_estimate, packet_start


def test_packet_cost_respects_dtype_addressing_and_budget():
    body = """def kernel(a, b, c):
    u = tl.load(a + i)
    v = tl.load(b + j)
    w = tl.load(c + i)
    tl.store(c + i, u + v + w)
"""
    signature = {0: '*fp32', 1: '*fp32', 2: '*fp32'}
    assert packet_start(body, signature, 2048, 8000)['initial'] == 512
    assert packet_start(body, signature, 2048, 16384)['initial'] == 1024
    assert packet_start(body, signature, 2048, 20000)['initial'] == 2048
    assert packet_start(body.replace('b + j', 'b + i'), signature, 2048, 8000) is None
    assert packet_start(body, dict(signature, other='*fp16'), 2048, 8000) is None


def test_dense_traffic_accounts_for_keyword_and_unknown_shapes():
    graph = fx.Graph()
    x, w, b = [graph.placeholder(arg) for arg in ('x', 'weight', 'bias')]
    x.meta['val'] = torch.empty(32, 96)
    w.meta['val'] = torch.empty(128, 96)
    for _ in range(2):
        graph.call_function(torch.nn.functional.linear, kwargs=dict(input=x, weight=w, bias=b))
    graph.output(x)
    gm = fx.GraphModule({}, graph)
    estimate = bias_traffic_estimate(gm)
    assert estimate['flops'] == 2 * 2 * 32 * 128 * 96
    assert estimate['bias_copy_bytes'] == 2 * 8 * 32 * 128
    w.meta.clear()
    assert bias_traffic_estimate(gm) is None


def test_reopens_deferred_route_on_precision_failure():
    from triton.experimental.graph_fusion import _resource_benchmark
    tolerance = dict(atol=0.0003, rtol=0.0003)
    rows = dict(resource_cost_search={'fallback': False}, rejected=[], candidate_regions={})
    compiled = []
    def build():
        compiled.append(True)
        return lambda x: x + 0
    def measure(routes, *args, **kwargs):
        return {name: [1. if name == 'deferred' else 5.] * 32 for name in routes}
    pick = _SelectGraph({'original': lambda x: x, 'wrong': lambda x: x + 1},
                        lambda x: x, tolerance, rows, {'deferred': build})
    with torch.no_grad(), patch.object(_resource_benchmark, 'paired_end_to_end', measure):
        x = torch.ones(1)
        torch.testing.assert_close(pick(x), x)
        torch.testing.assert_close(pick(x), x)
    assert compiled == [True] and rows['resource_cost_search']['fallback'] and rows['route'] == 'deferred'


def test_fixed_config_forwards_packet_from_rendered_jit():
    from contextlib import contextmanager
    from types import SimpleNamespace
    from torch._inductor.runtime import triton_heuristics
    from triton.experimental.graph_fusion import _p800_model_schedule as schedule

    fn = SimpleNamespace(src="""def kernel(a, b, c):
    x = tl.load(a + i)
    y = tl.load(b + j)
    z = tl.load(c + i)
    tl.store(c + i, x+y+z)
""")
    meta = dict(signature={'a': '*fp32', 'b': '*fp32', 'c': '*fp32'}, buffer_size_limit=2048)
    binary = SimpleNamespace(metadata=SimpleNamespace(buffer_size_limit=512))
    tuner = SimpleNamespace(_precompile_config=lambda: binary)
    forwarded = []
    @contextmanager
    def compile_option(compiled_fn, initial):
        assert compiled_fn is fn
        forwarded.append(initial)
        yield [binary]

    with patch.object(triton_heuristics, 'fixed_config', return_value=lambda f: tuner), \
         patch.object(schedule, '_compile_buffer_option', compile_option):
        configured = schedule.p800_fixed_config(triton_meta=meta, _f06_packet_budget=8000)(fn)
        assert configured._precompile_config() is binary
    assert forwarded == [512]
    assert configured.p800_buffer_choice['packet_estimate']['requested'] == 2048
