import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx import Graph, GraphModule

from triton.experimental.graph_fusion._p800_projection_residual import route_projection_residual

aten = torch.ops.aten


@pytest.mark.parametrize('case', ['dense', 'matrix', 'shared', 'intervening', 'bias', 'scaled', 'narrow', 'expansion'])
def test_full_residual_contract(case):
    g = Graph()
    m, k, n = 512, 544, 512 if case != 'expansion' else 560
    dtype = torch.float16 if case == 'narrow' else torch.float32
    with FakeTensorMode():
        def tensor(name, t):
            node = g.placeholder(name)
            node.meta['val'] = t
            return node
        def apply(fn, *args, **kwargs):
            node = g.call_function(fn, args, kwargs)
            node.meta['val'] = fn(*(v.meta['val'] if isinstance(v,torch.fx.Node) else v for v in args),**kwargs)
            return node
        a = tensor('a', torch.empty(m,k,dtype=dtype,device='cuda'))
        w = tensor('w', torch.empty(n,k,dtype=dtype,device='cuda').T)
        shape = (m,n) if case == 'matrix' else (2,m//2,n)
        r = tensor('r', torch.empty((n,) if case=='bias' else shape,dtype=dtype,device='cuda'))
        mm = apply(aten.mm.default,a,w)
        view = mm if case=='matrix' else apply(aten.view.default,mm,list(shape))
        if case=='intervening':
            apply(aten.zero_.default,a)
        result = apply(aten.add.Tensor,r,view,alpha=2 if case=='scaled' else 1)
    g.output((result,mm) if case=='shared' else result)
    model = GraphModule({},g)
    hit = case in ('dense','matrix')
    assert route_projection_residual(model) == int(hit)
    if hit:
        data = torch.randn(m,k)
        weights = torch.randn(n,k).T
        residual = torch.randn(shape)
        want = residual + (data @ weights).view(shape)
        got = model(data,weights,residual)
        torch.testing.assert_close(got,want,atol=0,rtol=0)
        assert got.stride() == want.stride()
    assert route_projection_residual(model) == 0
