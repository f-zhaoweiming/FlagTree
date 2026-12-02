import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx import Graph, GraphModule

from triton.experimental.graph_fusion import _p800_strided_max as routing


aten = torch.ops.aten


@pytest.mark.parametrize('shape,strides,dim,eligible', [
    ((5, 17), (17, 1), 0, True),
    ((2, 7, 3, 19), (420, 60, 20, 1), -3, True),
    ((33, 7, 2), (1, 33, 231), 1, True),
    ((2, 9, 31), (279, 31, 1), 2, False),
    ((2, 1, 31), (31, 31, 1), 1, False),
    ((3, 9), (9, 1), 0, False),
    ((3, 0, 31), (31, 31, 1), 1, False),
    ((2, 9, 31), (279, 31, 1), [0, 1], False),
    ((2, 9, 31), (279, 31, 1), None, False),
])
def test_layout_decision(shape, strides, dim, eligible):
    with FakeTensorMode():
        value = torch.empty_strided(shape, strides, device='cuda', dtype=torch.float32)
        assert routing._wide_strided_axis(value, dim) == eligible
        assert not routing._wide_strided_axis(value.to(dtype=torch.float16), dim)
        assert not routing._wide_strided_axis(value.cpu(), dim)


@pytest.mark.parametrize('op', [aten.max.dim, aten.amax.default, aten.argmax.default])
@pytest.mark.parametrize('keepdim', [True, False])
@pytest.mark.parametrize('shared', [True, False])
def test_routed_graph_preserves_values_indices_and_other_users(op, keepdim, shared):
    graph = Graph()
    x, scale = graph.placeholder('x'), graph.placeholder('scale')
    product = graph.call_function(aten.mul.Tensor, (x, scale))
    rectified = graph.call_function(aten.relu.default, (product,))
    log = graph.call_function(aten.log1p.default, (rectified,))
    dim = [-2] if op is aten.amax.default else -2
    reduced = graph.call_function(op, (log,), {'dim': dim, 'keepdim': keepdim})
    graph.output((reduced, product) if shared else (reduced,))
    gm = GraphModule({}, graph)
    with FakeTensorMode():
        for n in (product, rectified, log):
            n.meta['val'] = torch.empty((2, 5, 33), device='cuda')
    data = torch.arange(2 * 5 * 33, dtype=torch.float32).view(2, 33, 5).transpose(1, 2)
    data[:, 1] = data[:, 0]
    data[:, :, :4] = torch.tensor([float('nan'), -0., 0., float('inf')])
    weights = torch.tensor([1., 1., -0.5, 0., 1.25]).view(1, -1, 1)
    before = gm(data, weights)
    assert routing.route_strided_maxima(gm) == 1
    assert routing.route_strided_maxima(gm) == 0
    assert (product.target is aten.mul.Tensor) == shared
    assert log.target == routing._pointwise[aten.log1p.default]
    after = gm(data, weights)
    for actual, expected in zip(torch.utils._pytree.tree_leaves(after), torch.utils._pytree.tree_leaves(before)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        if actual.is_floating_point():
            assert torch.equal(actual.signbit(), expected.signbit())


def test_only_inference_enters_the_pass(monkeypatch):
    calls = []
    monkeypatch.setattr(routing, 'route_strided_maxima', lambda gm: calls.append(gm))
    entry = routing.with_strided_maxima(lambda gm, inputs, **kwargs: inputs)
    for options in ({}, {'is_inference': False}, {'is_inference': True, 'is_backward': True}):
        assert entry('train', 7, **options) == 7
    assert entry('predict', 5, is_inference=True) == 5
    assert calls == ['predict']


def device_case(variant):
    from torch._inductor.compile_fx import compile_fx, compile_fx_inner

    def backend(gm, inputs):
        return compile_fx(gm, inputs, inner_compile=routing.with_strided_maxima(compile_fx_inner),
                          config_patches={'triton.cudagraphs': False, 'compile_threads': 1})

    torch._dynamo.reset()
    shape = (3, 9, 37) if variant != 'rank_four' else (2, 5, 3, 41)
    if variant == 'feature_first':
        shape = (9, 5, 517)
    cpu = torch.randn(shape, generator=torch.Generator().manual_seed(79))

    def view(x):
        cut = x[..., 1:-2]
        if variant == 'permuted':
            return cut.transpose(0, 1)
        if variant == 'feature_first':
            return cut.permute(2, 1, 0)
        return cut

    x = view(cpu)
    x.select(1, 1).copy_(x.select(1, 0))
    x[..., 0] = 2.
    x[..., 1] = -0.
    x[..., 2] = float('inf')
    x[..., 3] = -float('inf')
    x[:, 2, ..., 4] = float('nan')
    x[..., 5] = -0.
    x[:, 1, ..., 5] = 0.
    x[..., 6] = torch.finfo(torch.float32).tiny / 2
    if variant == 'weighted':
        x.copy_(torch.randn(x.shape, generator=torch.Generator().manual_seed(92)))
    gpu = view(cpu.cuda())

    def run(v):
        vals, indices = v.max(dim=1, keepdim=True)
        return vals, indices, torch.amax(v, dim=1), torch.argmax(v, dim=1)

    with torch.inference_mode():
        reference = run(x)
        candidate = torch.compile(run, backend=backend, fullgraph=True, dynamic=False)
        result = candidate(gpu)
        if variant == 'weighted':
            # A real broadcast scale may contain holes and non-binary weights.
            def pool(values, weights):
                return (values * weights).relu().log1p().max(dim=1)
            scale = x.new_tensor([0., 1., -2., 0., 1.5, 0., -0.5, 0., 3.]).view(1, -1, 1)
            pooled = torch.compile(pool, backend=backend, fullgraph=True, dynamic=False)(gpu, scale.cuda())
            gold = pool(x, scale)
            torch.testing.assert_close(pooled.values.cpu(), gold.values, rtol=3e-6, atol=3e-7)
            assert torch.equal(pooled.indices.cpu(), gold.indices)

    row = dict(variant=variant, shape=list(x.shape), stride=list(x.stride()), offset=x.storage_offset())
    for key, actual, expected in zip(('max', 'max_index', 'amax', 'argmax'), result, reference):
        actual = actual.cpu()
        match = actual == expected
        if expected.is_floating_point():
            match |= torch.isnan(actual) & torch.isnan(expected)
            zero_sign_differs = (actual == 0) & (expected == 0) & (actual.signbit() != expected.signbit())
            row[key + '_zero_sign_outside'] = int(zero_sign_differs.sum())
        row[key + '_outside'] = int((~match).sum())
    return row


@pytest.mark.parametrize('variant', ['offset_tail', 'permuted', 'rank_four', 'feature_first', 'weighted'])
def test_p800_nonfinite_maxima_and_indices(variant):
    from triton.experimental.graph_fusion._p800_inductor_gelu import _on_p800
    if not torch.cuda.is_available() or not _on_p800(torch.device('cuda')):
        pytest.skip("P800 device required")
    row = device_case(variant)
    assert all(value == 0 for key, value in row.items() if key.endswith('_outside')), row
