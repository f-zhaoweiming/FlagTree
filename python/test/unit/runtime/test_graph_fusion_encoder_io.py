import operator
from unittest import mock

import torch
from torch.fx import Graph, GraphModule
from torch._subclasses.fake_tensor import FakeTensorMode

from triton.experimental.graph_fusion import _p800_encoder_io as io


def test_prepare_runs_for_every_batch_before_tensor_forward():
    events = []

    def prepare(batch):
        events.append(('prepare', batch))
        return (torch.tensor(batch),), {}

    def model(x):
        events.append(('forward', x.item()))
        return x + 1

    with mock.patch.object(torch, 'compile', side_effect=lambda model, **kwargs: model):
        f = io.compile_prepared_inference(model, prepare, backend=lambda g, x: g)
        assert [f(i).item() for i in (2, 7)] == [3, 8]
    assert events == [('prepare', 2), ('forward', 2), ('prepare', 7), ('forward', 7)]


def test_padding_shares_only_read_only_values_in_the_same_mutation_region():
    aten = torch.ops.aten
    def graph_for(mode):
        g = Graph()
        x = g.placeholder('mask')
        y = g.placeholder('other')
        q = g.placeholder('query')
        out = []
        for i in range(2):
            if i and mode == 'mutate':
                g.call_function(aten.zero_.default, (x,))
            inp = y if i and mode == 'different' else x
            padded = g.call_function(aten.constant_pad_nd.default, (inp, [0, 3], 0.0))
            with FakeTensorMode():
                padded.meta['val'] = torch.empty((2, 1, 5, 8), device='cuda')
            cut = g.call_function(aten.slice.Tensor, (padded, -1, 0, 5))
            expanded = g.call_function(aten.expand.default, (cut, [2, 3, 5, 5]))
            out.append(g.call_function(aten._scaled_dot_product_efficient_attention.default,
                                       (q, q, q, expanded, False)))
            if mode == 'escape' and not i:
                out.append(cut)
        g.output(tuple(out))
        io.SharedAttentionPadding()(g)
        g.lint()
        return [n for n in g.nodes if n.target == torch.ops.flagtree_p800.attention_pad.default]
    assert len(graph_for('shared')) == 1
    for mode in ('mutate', 'escape', 'different'):
        assert not graph_for(mode)


def test_padding_preserves_tail_holes_and_shape():
    raw = torch.tensor([[0., -100., 0., -100., 0.]])
    mask = raw.unsqueeze(1).unsqueeze(2).expand(1, 1, 5, 5)
    y = io._attention_pad(mask, 3)
    torch.testing.assert_close(y[..., :5], mask, rtol=0, atol=0)
    assert y.stride(-2) == 8 and torch.count_nonzero(y[..., 5:]).item() == 0


def test_column_route_matches_dense_float_projection_and_preserves_inputs():
    def make(dtype, shared, scale_width):
        graph = Graph()
        with FakeTensorMode():
            def input(name, shape):
                node = graph.placeholder(name)
                node.meta['val'] = torch.empty(shape, device='cuda', dtype=dtype)
                return node
            x = input('x', (3, 7))
            w = input('w', (5, 7))
            b = input('b', (5,))
            g = input('scale', (scale_width,))
            y = graph.call_function(torch.ops.aten.linear.default, (x, w, b))
            y.meta['val'] = torch.empty((3, 5), device='cuda', dtype=dtype)
            z = graph.call_function(operator.mul, (y,g))
            graph.output((y,z) if shared else z)
        return GraphModule(torch.nn.Module(),graph)
    gm = make(torch.float32, False, 5)
    args = [torch.randn(3,7),torch.randn(5,7),torch.randn(5),torch.randn(5)]
    saved = [x.clone() for x in args]
    expected = gm(*args)
    assert len(io.route_column_affines(gm)) == 1
    torch.testing.assert_close(gm(*args), expected)
    for a, b in zip(args,saved):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    for dtype, shared, width in [(torch.float16,False,5),(torch.float32,True,5),(torch.float32,False,1)]:
        assert not io.route_column_affines(make(dtype,shared,width))
