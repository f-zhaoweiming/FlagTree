import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx import Graph, GraphModule

from triton.experimental.graph_fusion import _p800_broadcast_trig as routing

aten = torch.ops.aten


@pytest.mark.parametrize('copies,dtype,device,hit', [
    (1, torch.float32, 'cuda', False),
    (15, torch.float32, 'cuda', False),
    (16, torch.float32, 'cuda', True),
    (31, torch.float32, 'cuda', True),
    (32, torch.float64, 'cuda', False),
    (32, torch.float16, 'cuda', False),
    (32, torch.float32, 'cpu', False),
])
def test_broadcast_uses_and_shared_table(copies, dtype, device, hit):
    g = Graph()
    angle = g.placeholder('angle')
    x = g.placeholder('x')
    y = g.placeholder('y')
    with FakeTensorMode():
        angle.meta['val'] = torch.empty(35, dtype=dtype, device=device)
        x.meta['val'] = y.meta['val'] = torch.empty(copies, 35, dtype=dtype, device=device)

        def call(fn, *args, **kwargs):
            result = g.call_function(fn, args, kwargs)
            result.meta['val'] = fn(*(a.meta['val'] if isinstance(a, torch.fx.Node) else a for a in args), **kwargs)
            return result

        trig = call(aten.sin.default, angle)
        scaled = call(aten.mul.Tensor, trig, -1.25)
        table = call(aten.unsqueeze.default, scaled, 0)
        a = call(aten.mul.Tensor, x, table)
        b = call(aten.mul.Tensor, table, y)
        out = call(aten.add.Tensor, a, b, alpha=-2.)
    g.output((out, trig))
    model = GraphModule({}, g)
    angles = torch.linspace(-3., 3., 71, dtype=dtype)[1::2]
    data = torch.arange(35 * copies, dtype=dtype).reshape(35, copies).T
    before = model(angles, data, -data)
    assert routing.route_broadcast_trig(model) == (2 if hit else 0)
    assert routing.route_broadcast_trig(model) == 0
    assert (out.target == routing._add) == hit
    assert (a.target == routing._mul) == hit
    assert (trig.target == routing._trig[aten.sin.default]) == hit
    torch.testing.assert_close(model(angles, data, -data), before, equal_nan=True, rtol=0, atol=0)


def test_native_boundary_restores_stride_for_a_downstream_view():
    lhs = torch.arange(35, dtype=torch.float32).reshape(5, 7)
    table = torch.tensor([-.5, 0., 1., 2., 4., 8., 16.])
    result = routing._mul(lhs, table, stride=[1, 5])
    assert result.stride() == (1, 5)
    torch.testing.assert_close(result, lhs * table, rtol=0, atol=0)
    torch.testing.assert_close(result.T.view(-1), (lhs * table).T.contiguous().view(-1))


def test_training_graph_is_preserved(monkeypatch):
    visits = []
    monkeypatch.setattr(routing, 'route_broadcast_trig', visits.append)
    entry = routing.with_broadcast_trig(lambda gm, inputs, **kwargs: inputs)
    for opts in ({}, {'is_inference': False}, {'is_inference': True, 'is_backward': True}):
        assert entry('training', 3, **opts) == 3
    assert entry('forward', 4, is_inference=True) == 4
    assert visits == ['forward']


def device_case(repeats, length, width):
    from torch._inductor.compile_fx import compile_fx, compile_fx_inner

    def backend(gm, inputs):
        return compile_fx(gm, inputs, inner_compile=routing.with_broadcast_trig(compile_fx_inner),
                          config_patches={'triton.cudagraphs': False, 'compile_threads': 1})

    def apply(x, y, angles):
        table = torch.cat((angles, angles), -1)
        c = (table.cos() * 0.75).unsqueeze(1)
        s = (table.sin() * 0.75).unsqueeze(1)
        def mix(v):
            d = v.shape[-1] // 2
            return (v * c) + (torch.cat((-v[..., d:], v[..., :d]), -1) * s)
        return mix(x), mix(y)

    gen = torch.Generator().manual_seed(321)
    packed = torch.randn(2, length, 2, repeats, width, generator=gen)
    angles = torch.randn(1, length, width+1, generator=gen)[..., 1::2]
    def inputs(p, t):
        return p[:, :, 0].transpose(1, 2), p[:, :, 1].transpose(1, 2), t
    with torch.inference_mode():
        ref = apply(*inputs(packed, angles))
        compiled = torch.compile(apply, backend=backend, dynamic=False, fullgraph=True)
        actual = compiled(*inputs(packed.cuda(), angles.cuda()))
        errors = []
        for value, expected in zip(actual, ref):
            value = value.cpu()
            torch.testing.assert_close(value, expected, atol=1e-6, rtol=3e-6)
            errors.append(float((value-expected).abs().max()))
    return dict(heads=repeats, tokens=length, width=width, max_abs=max(errors))


@pytest.mark.parametrize('args', [(9, 17, 34), (16, 31, 48)])
def test_p800_offset_view_and_broadcast_rotation(args):
    from triton.experimental.graph_fusion._p800_inductor_gelu import _on_p800
    if not torch.cuda.is_available() or not _on_p800(torch.device('cuda')):
        pytest.skip('P800 device required')
    device_case(*args)


@pytest.mark.parametrize('heads,tokens', [(3, 5), (1, 5), (3, 1)])
def test_broadcast_arithmetic_preserves_requested_physical_order(heads, tokens):
    packed = torch.arange(2 * tokens * 2 * heads * 4, dtype=torch.float32).view(2, tokens, 2, heads, 4)
    x = packed[:, :, 1].transpose(1, 2)
    table = torch.arange(tokens * 4, dtype=torch.float32).view(1, 1, tokens, 4)
    stride = torch.empty(2, tokens, heads, 4).transpose(1, 2).stride()
    out = routing._add(x, table, alpha=-2.0, stride=list(stride))
    assert out.stride() == stride
    torch.testing.assert_close(out, torch.add(x, table, alpha=-2.0), atol=0, rtol=0)


@pytest.mark.parametrize('transposed', [False, True])
@pytest.mark.parametrize('with_cat,side_use', [
    (False, 'none'), (False, 'result'), (False, 'product'), (False, 'packed'),
    (True, 'none'), (True, 'negative'), (True, 'concatenated'), (True, 'product'), (True, 'result'),
])
def test_rotary_layout_at_private_matrix_operand(transposed, with_cat, side_use):
    graph = Graph()
    packed, rotated, angles, rhs = (graph.placeholder(n) for n in ('packed', 'rotated', 'angles', 'rhs'))
    batch, heads, tokens, width = 2, 9, 7, 10
    operand_shape = (width, tokens) if transposed else (tokens, width)
    args = (
        torch.randn(batch, tokens, heads, width).transpose(1, 2),
        torch.randn(batch, heads, tokens, width),
        torch.randn(1, 1, tokens, width),
        torch.randn(batch * heads, operand_shape[1], 5),
    )

    def call(op, *inputs, **kw):
        n = graph.call_function(op, inputs, kw)
        n.meta['val'] = op(*torch.fx.map_arg(inputs, lambda v: v.meta['val']), **kw)
        return n

    extra = {}
    with FakeTensorMode():
        for n, example in zip((packed, rotated, angles, rhs), args):
            n.meta['val'] = torch.empty_strided(example.shape, example.stride(), device='cuda')
        cosine = call(aten.mul.Tensor, packed, call(aten.cos.default, angles))
        data = rotated
        if with_cat:
            upper = call(aten.slice.Tensor, packed, -1, width // 2, width)
            lower = call(aten.slice.Tensor, packed, -1, 0, width // 2)
            negative = call(aten.neg.default, upper)
            data = call(aten.cat.default, [negative, lower], -1)
            extra.update(negative=negative, concatenated=data)
            assert not negative.meta['val'].is_contiguous()
        sine = call(aten.mul.Tensor, data, call(aten.sin.default, angles))
        summed = call(aten.add.Tensor, cosine, sine, alpha=-0.5)
        source = call(aten.transpose.int, summed, -1, -2) if transposed else summed
        dense = call(aten.clone.default, source, memory_format=torch.contiguous_format)
        flat = call(aten.view.default, dense, [batch * heads, *operand_shape])
        out = call(aten.bmm.default, flat, rhs)
    extra.update(result=summed, product=cosine, packed=dense)
    graph.output((out, extra[side_use]) if side_use in extra else (out,))
    model = GraphModule({}, graph)
    prior = model(*args)
    old_stride = cosine.meta['val'].stride()
    assert old_stride != sine.meta['val'].stride()
    assert routing.route_broadcast_trig(model) == 2
    agreed = side_use not in ('result', 'product', 'packed')
    assert cosine.meta['val'].is_contiguous() == agreed
    assert (dense in set(graph.nodes)) == (transposed or not agreed)
    if with_cat:
        assert negative.meta['val'].is_contiguous() == (side_use == 'none')
    for actual, expected in zip(model(*args), prior):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual.stride() == expected.stride()
    assert routing.route_broadcast_trig(model) == 0
