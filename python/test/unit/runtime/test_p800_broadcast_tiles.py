"""P800 row-broadcast scheduling, including the layout and fallback boundaries."""
import pytest
import torch
from torch.fx import Interpreter, symbolic_trace


@pytest.fixture
def tiles():
    from triton.runtime import driver
    if (not torch.cuda.is_available() or type(driver.active).__module__ != 'triton.backends.xpu.driver'
            or driver.active.get_current_target().arch != 3):
        pytest.skip('requires P800')
    from triton.experimental.graph_fusion import _p800_broadcast_tiles, _p800_model_schedule  # noqa: F401
    return _p800_broadcast_tiles


def trace_with_values(fn, args):
    gm = symbolic_trace(fn)

    class Record(Interpreter):
        def run_node(self, node):
            value = super().run_node(node)
            node.meta['example_value'] = value
            return value

    Record(gm).run(*args)
    return gm


@pytest.mark.parametrize('mode', range(4))
@torch.no_grad()
def test_compiled_broadcast_matches_ordered_epilogue(tiles, mode):
    # A non-vector-sized period, several wraps per tile, a short last tile,
    # distinct rows per group, and masked columns in the interior of each row.
    x = torch.randn((3, 137, 19), device='cuda')
    bias = torch.randn((3, 1, 19), device='cuda')
    bias[:, :, 1::3] = torch.finfo(torch.float32).min if mode == 0 else 0.
    residual = torch.randn_like(x)
    if mode == 0:
        fn = lambda a, b, r: a * .125 + b
    elif mode == 1:
        fn = lambda a, b, r: (a + b) * .125
    elif mode == 2:
        fn = lambda a, b, r: r + (a + b)
    else:
        fn = lambda a, b, r: (a + b) + r

    def run(a, b, r):
        return torch.ops.flagtree_p800.broadcast_tile.default(
            a, b, r if mode >= 2 else None, .125, mode, tiles._revision)

    compiled = torch.compile(run, fullgraph=True, dynamic=False)
    torch.testing.assert_close(compiled(x, bias, residual), fn(x, bias, residual), rtol=0, atol=0)
    bias.add_(1.)
    torch.testing.assert_close(compiled(x, bias, residual), fn(x, bias, residual), rtol=0, atol=0)


@torch.no_grad()
def test_shared_linear_bias_and_aliases(tiles):
    x = torch.randn((2, 13, 16), device='cuda')
    w = torch.randn((16, 16), device='cuda')
    b = torch.randn(16, device='cuda')

    def shared(a, weight, bias):
        v = torch.ops.aten.linear.default(a, weight, bias)
        return v + v

    def two_consumers(a, weight, bias):
        v = torch.ops.aten.linear.default(a, weight, bias)
        return v * .125, v + a

    def epilogue(a, weight, bias):
        return torch.ops.aten.linear.default(a, weight, bias) * .125

    for fn in (shared, two_consumers, epilogue):
        gm = trace_with_values(fn, (x, w, b))
        rows = tiles.rewrite(gm)
        assert len(rows) == int(fn is epilogue)
        linear = next(n for n in gm.graph.nodes if n.target is torch.ops.aten.linear.default)
        assert (linear.args[2] is None) == (fn is epilogue)


@pytest.mark.parametrize('transpose', [False, True])
@torch.no_grad()
def test_pack_matmul_rhs_only_for_noncollapsible_batch(tiles, transpose):
    lhs = torch.randn((2, 3, 5, 7), device='cuda')
    perm = (0, 2, 3, 1) if transpose else (0, 1, 3, 2)
    rhs = torch.randn((2, 11, 3, 7) if transpose else (2, 3, 11, 7), device='cuda').permute(perm)
    gm = trace_with_values(lambda a, b: a @ b, (lhs, rhs))
    assert [e['kind'] for e in tiles.rewrite(gm)] == (['dense_rhs_transpose'] if transpose else [])
    torch.testing.assert_close(gm(lhs, rhs), lhs @ rhs, atol=.0003, rtol=.0003)


@torch.no_grad()
def test_broadcast_consumers_share_one_prepared_row(tiles):
    import ast
    from torch._inductor.utils import run_and_get_code

    def run(x, y, z, keep):
        row = (1. - keep.float()) * torch.finfo(torch.float32).min
        op = torch.ops.flagtree_p800.broadcast_tile.default
        return tuple(op(a, row, None, .125, 0, tiles._revision) for a in (x, y, z))

    inputs = [torch.randn(3, 137, 19, device='cuda') for _ in range(3)]
    keep = torch.randint(2, (3, 1, 19), device='cuda')
    result, sources = run_and_get_code(torch.compile(run, fullgraph=True, dynamic=False), *inputs, keep)
    torch.testing.assert_close(result, run(*inputs, keep), atol=0, rtol=0)
    arguments = []
    for source in sources:
        tree = ast.parse(source)
        symbols = {node.targets[0].id for node in tree.body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                   and isinstance(node.value, ast.Call) and any(isinstance(arg, ast.Constant)
                   and isinstance(arg.value, str) and 'tle.raw.call(kl3_broadcast_tile' in arg.value
                   for arg in node.value.args)}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'run'
                    and isinstance(node.func.value, ast.Name) and node.func.value.id in symbols):
                arguments.append(ast.dump(node.args[1]))
    assert len(arguments) == 3 and len(set(arguments)) == 1


@torch.no_grad()
def test_native_projection_epilogues_own_only_their_mm_results(tiles):
    from torch._inductor.compile_fx import compile_fx
    from torch._inductor.utils import run_and_get_code
    from triton.experimental.graph_fusion import _p800_model_layernorm, _p800_model_schedule

    def backend(graph, examples):
        with _p800_model_schedule.p800_lm_schedule(split_addmm=True):
            return compile_fx(graph, examples)

    def run(x, w, b, c):
        product = torch.mm(x, w)
        first = torch.addmm(b, x, w)
        second = torch.addmm(c, x, w)
        copied = torch.ops.flagtree_p800.model_contiguous.default(first.t())
        norm = torch.ops.flagtree_p800.vendor_layernorm.default(second, [w.shape[1]], None, None, 1.e-5)
        return product, first, second, copied, norm

    x = torch.randn(35, 48, device='cuda')
    w = torch.randn(64, 48, device='cuda').t()
    b = torch.randn(64, device='cuda')
    c = torch.randn(35, 1, device='cuda')
    inputs = (x, w, b, c)
    original = [t.cpu().clone() for t in inputs]
    compiled = torch.compile(run, backend=backend, fullgraph=True, dynamic=False)
    results, code = run_and_get_code(compiled, *inputs)
    import ast
    writes = [node for module in code for node in ast.walk(ast.parse(module))
              if isinstance(node, (ast.Assign, ast.Expr)) and isinstance(node.value, ast.Call)
              and ast.unparse(node.value.func) == 'torch.ops.aten.add_.Tensor']
    # Binding the returned alias as a fresh result lets the memory planner
    # recycle both names for two different live values of the same shape.
    assert len(writes) == 2 and all(isinstance(node, ast.Expr) for node in writes)
    source = '\n'.join(code)
    assert 'aten.add_.Tensor(' in source and 'aten.clone.default(' in source and 'aten.layer_norm.default(' in source
    for i in range(2):
        expected = run(*inputs)
        got = results if i == 0 else compiled(*inputs)
        torch.testing.assert_close(got, expected, atol=.0003, rtol=.0003)
        assert got[3].is_contiguous() and got[3].data_ptr() != got[1].data_ptr()
        assert len({t.data_ptr() for t in got[:3]}) == 3
        for t, snapshot in zip(inputs, original):
            assert torch.equal(t.cpu(), snapshot)
        inputs = (x, w, c.expand_as(got[1]), b)
        original = [t.cpu().clone() for t in inputs]


@torch.no_grad()
def test_linear_residual_through_eval_dropout(tiles):
    import torch.nn.functional as F

    x = torch.randn(3, 37, 16, device='cuda')
    w = torch.randn(19, 16, device='cuda')
    b = torch.randn(19, device='cuda')
    r = torch.randn(3, 37, 19, device='cuda')
    args = (x, w, b, r)

    def single(a, weight, bias, residual):
        return F.dropout(torch.ops.aten.linear.default(a, weight, bias), .125, training=False) + residual

    def shared(a, weight, bias, residual):
        y = F.dropout(torch.ops.aten.linear.default(a, weight, bias), .125, training=False)
        return y + residual, y

    def doubled(a, weight, bias, residual):
        y = F.dropout(torch.ops.aten.linear.default(a, weight, bias), .125, training=False)
        return y + y

    def training(a, weight, bias, residual):
        return F.dropout(torch.ops.aten.linear.default(a, weight, bias), .125, training=True) + residual

    def updated_bias(a, weight, bias, residual):
        y = torch.ops.aten.linear.default(a, weight, bias)
        bias.add_(1.)
        return F.dropout(y, .125, training=False) + residual

    for fn in (single, shared, doubled, training, updated_bias):
        gm = trace_with_values(fn, args)
        records = tiles.rewrite(gm)
        assert len(records) == int(fn is single)
        if fn is single:
            assert records[0]['mode'] == 3
            torch.testing.assert_close(torch.compile(gm, fullgraph=True)(*args), fn(*args))
        elif fn in (shared, doubled):
            torch.testing.assert_close(gm(*args), fn(*args))

    def updated_scale_source(a, bias):
        scaled = F.dropout(a * .125, .125, training=False)
        a.add_(1.)
        return scaled + bias

    gm = trace_with_values(updated_scale_source, (r.clone(), b))
    assert not tiles.rewrite(gm)


@torch.no_grad()
def test_copying_reshape_and_view_alias(tiles):
    from triton.experimental.graph_fusion._p800_model_schedule import preserve_block_transpose

    x = torch.randn(3, 17, 5, 16, device='cuda').transpose(1, 2)

    def copy(a):
        return a.reshape(3, 5, 272)

    def view(a):
        return torch.reshape(a, (3, 5, 17, 4, 4))

    for fn in (copy, view):
        gm = trace_with_values(fn, (x,))
        assert len(preserve_block_transpose(gm)) == int(fn is copy)
        result = torch.compile(gm, fullgraph=True)(x)
        torch.testing.assert_close(result, fn(x), atol=0, rtol=0)
        assert result.stride() == fn(x).stride()
        assert torch._C._is_alias_of(x, result) == (fn is view)


@torch.no_grad()
def test_scheduled_short_softmax_preserves_masked_rows(tiles):
    from torch._inductor.utils import run_and_get_code
    from triton.experimental.graph_fusion._p800_model_schedule import preserve_short_softmax

    x = torch.randn(4, 37, device='cuda')
    x[0] = -torch.inf
    x[1, 2::3] = -torch.inf
    gm = trace_with_values(lambda a: torch.softmax(a, dim=-1), (x,))
    assert len(preserve_short_softmax(gm)) == 1
    result, code = run_and_get_code(torch.compile(gm, fullgraph=True), x)
    torch.testing.assert_close(result, torch.softmax(x, dim=-1), rtol=0, atol=0, equal_nan=True)
    assert any('torch.ops.aten.softmax.int(' in src for src in code)
