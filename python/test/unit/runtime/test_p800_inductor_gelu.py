"""Static matcher and end-to-end tests for the P800 Inductor template."""
import pytest
import torch


@pytest.fixture
def p800():
    from triton.runtime import driver
    if not torch.cuda.is_available() or type(driver.active).__module__ != 'triton.backends.xpu.driver':
        pytest.skip("requires the P800 Torch SDK")
    if driver.active.get_current_target().arch != 3:
        pytest.skip("requires P800")
    from triton.experimental.graph_fusion import _p800_inductor_gelu
    return _p800_inductor_gelu


def graph(a, b, *, alpha=1, share=False):
    fx = torch.fx.Graph()
    left, right = fx.placeholder("a"), fx.placeholder("b")
    left.meta["example_value"], right.meta["example_value"] = a, b
    add = fx.call_function(torch.add, (left, right), {"alpha": alpha})
    result = fx.call_function(torch.nn.functional.gelu, (add,), {"approximate": "tanh"})
    fx.output((result, add) if share else (result,))
    return fx


def test_rewrite_domain(p800):
    a = torch.empty((64, 1024), device="cuda", dtype=torch.bfloat16)
    b = torch.empty_like(a[0])
    fx = graph(b, a)
    p800.rewrite(fx)
    node = next(n for n in fx.nodes if n.op == "call_function")
    assert node.target == torch.ops.flagtree_p800.bias_gelu.default
    assert node.args[0].meta["example_value"] is a
    assert node.args[1].meta["example_value"] is b
    fx.lint()
    for fx in (graph(a, b, alpha=2), graph(a, b, share=True), graph(a[:32], b),
               graph(a.t().contiguous().t(), b), graph(a.float(), b.float()), graph(a.detach().requires_grad_(), b)):
        before = str(fx)
        p800.rewrite(fx, small_only=True)
        assert str(fx) == before


@pytest.mark.parametrize("m,mode", [(64, "tanh"), (64, "none"), (512, "tanh"), (512, "none"), (2048, "none")])
def test_native_bias_gelu(p800, m, mode):
    from torch._inductor.utils import run_and_get_code

    class BiasGelu(torch.nn.Module):
        def forward(self, a, b):
            return torch.nn.functional.gelu(a + b, approximate=mode)

    model = BiasGelu().eval()
    fn = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)
    a = torch.randn((m, 2048 if m == 2048 else 1024), device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a[0])
    with torch.no_grad():
        y, sources = run_and_get_code(fn, a, b)
        wrapper, = sources
        assert "float32" in wrapper and y.dtype == torch.bfloat16
        torch.testing.assert_close(y.cpu(), model(a.float(), b.float()).bfloat16().cpu(), rtol=.003,
                                   atol=.03, equal_nan=True)
        b[0] = float("inf")
        b[1] = float("-inf")
        b[2] = float("nan")
        z = fn(a, b)
        assert y.data_ptr() != z.data_ptr()
        torch.testing.assert_close(z.cpu(), model(a.float(), b.float()).bfloat16().cpu(), rtol=.003, atol=.03, equal_nan=True)


def test_intermediate_preserves_all_consumers(p800):
    from torch._inductor.utils import run_and_get_code

    # Use a matrix and a computed bias as inputs to the Add.
    def addition_block(a, b):
        activated = torch.nn.functional.gelu(a.relu() + (-b), approximate="tanh")
        return activated, -activated

    a = torch.randn((64, 1024), device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a[0])
    with torch.no_grad():
        compiled = torch.compile(addition_block, fullgraph=True, dynamic=False)
        result, sources = run_and_get_code(compiled, a, b)
        assert any("round_output" in src for src in sources)
        expected = tuple(x.bfloat16() for x in addition_block(a.float(), b.float()))
        for actual, reference in zip(result, expected):
            torch.testing.assert_close(actual.cpu(), reference.cpu(), rtol=.003, atol=.03, equal_nan=True)


def test_do_not_move_add_across_mutation(p800):
    a = torch.empty((64, 1024), device="cuda", dtype=torch.bfloat16)
    fx = graph(a, a[0])
    matrix, _, add, gelu, _ = fx.nodes
    with fx.inserting_after(add):
        fx.call_method("zero_", (matrix,))
    assert p800._match(gelu, {(64, 1024)}) is None


def test_live_parameter_inference_and_training(p800):
    from torch._inductor.utils import run_and_get_code

    class LiveBias(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.randn(1024, dtype=torch.bfloat16, device="cuda"))

        def forward(self, matrix):
            return torch.nn.functional.gelu(matrix + self.bias, approximate="tanh")

    model = LiveBias().eval()
    a = torch.randn((64, 1024), dtype=torch.bfloat16, device="cuda")
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    with torch.no_grad():
        y, inference = run_and_get_code(compiled, a)
        assert any("float32" in src for src in inference) and y.dtype == torch.bfloat16
        torch.testing.assert_close(y.cpu(), torch.nn.functional.gelu(a.float() + model.bias.float(), approximate="tanh").bfloat16().cpu(), rtol=.003, atol=.03, equal_nan=True)
        model.bias.copy_(-model.bias)
        torch.testing.assert_close(compiled(a).cpu(), torch.nn.functional.gelu(a.float() + model.bias.float(), approximate="tanh").bfloat16().cpu(), rtol=.003, atol=.03, equal_nan=True)
    with torch.enable_grad():
        y, training = run_and_get_code(compiled, a)
        assert not any("round_output" in src for src in training)
        y.float().sum().backward()
        assert model.bias.grad is not None


def test_vector_gelu_bf16_encodings(p800):
    from triton.experimental.graph_fusion import _p800_flat

    n = 1024
    words = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    matrix = words.view(torch.bfloat16).reshape(64, n).cuda()
    bias = torch.zeros_like(matrix[0])
    spec = dict(kind='gelu_exact', m=64, n=n, total=65536, dtype='bfloat16')
    run, proof = _p800_flat.compile(spec, [matrix, bias])
    with torch.no_grad():
        for offset in (0., -0., .5):
            bias.fill_(offset)
            actual, = run((matrix, bias))
            reference = torch.nn.functional.gelu(matrix + bias).cpu()
            output = actual.cpu()
            assert torch.equal(output.isnan(), reference.isnan())
            valid = ~reference.isnan()
            assert torch.equal(output.view(torch.int16)[valid], reference.view(torch.int16)[valid])
    assert proof['resource_verified'] and proof['emitted'] == 'bf16_vector_gelu'


@pytest.mark.parametrize("width,pitch,offset", [(17, 48, 16), (383, 416, 16), (1152, 2304, 1152)])
def test_fp32_exact_gelu_padded_rows(p800, width, pitch, offset):
    from triton.experimental.graph_fusion import _p800_fp32_gelu as gelu

    backing = torch.linspace(-6, 6, 6 * pitch, dtype=torch.float32).reshape(2, 3, pitch).cuda()
    x = backing[:, :, offset:offset + width]
    backing_before = backing.cpu()
    storage = torch.full((x.numel() + 32,), float("inf"), dtype=x.dtype, device=x.device)
    out = storage[16:-16].view(x.shape)
    with torch.inference_mode():
        assert gelu.can_run(x)
        gelu.run_into(x, out=out)
        ref = torch.nn.functional.gelu(x, approximate="none")
    assert torch.equal(out.cpu().view(torch.int32), ref.cpu().view(torch.int32))
    assert torch.equal(backing_before, backing.cpu())
    assert torch.isinf(storage[:16]).all() and torch.isinf(storage[-16:]).all()


def test_fp32_exact_gelu_nonuniform_outer_stride(p800):
    from triton.experimental.graph_fusion import _p800_fp32_gelu as gelu

    matrix = torch.empty((2, 5, 64), device="cuda", dtype=torch.float32)
    # Within a batch rows start 64 elements apart. Each batch also skips two rows.
    assert not gelu.can_run(matrix[:, :3, :17])


def test_native_graph_gelu_keeps_other_sites_and_bindings(p800):
    from triton.experimental.graph_fusion import _p800_fp32_gelu as exact
    from torch._subclasses.fake_tensor import FakeTensorMode

    graph = torch.fx.Graph()
    x = graph.placeholder('x')
    small = graph.placeholder('small')
    half = graph.placeholder('half')
    with FakeTensorMode():
        x.meta['example_value'] = torch.empty((1024, 3072), device='cuda')
        small.meta['example_value'] = torch.empty((10, 64), device='cuda')
        half.meta['example_value'] = torch.empty((1024, 3072), device='cuda', dtype=torch.float16)
    eligible = graph.call_function(torch.nn.functional.gelu, (x,))
    graph.output((eligible, graph.call_function(torch.nn.functional.gelu, (x,), {'approximate':'tanh'}),
                  graph.call_function(torch.nn.functional.gelu, (small,)), graph.call_function(torch.nn.functional.gelu, (half,))))
    native = torch.fx.GraphModule(torch.nn.Module(), graph)
    fn, sites = exact.native_graph_candidate(native)
    assert [s['node'] for s in sites] == [eligible.name]
    assert all(n.target is not exact.selected_native for n in native.graph.nodes)
    assert [n.target for n in fn.__self__.graph.nodes if n.op == 'call_function'].count(exact.selected_native) == 1
    real = torch.randn((1024, 3072), device='cuda')
    args = (real, real[:1, :64].contiguous(), real.half())
    with torch.inference_mode():
        for actual, expected in zip(fn(*args), native(*args)):
            assert actual.shape == expected.shape and actual.stride() == expected.stride()
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_frozen_callable_gelu_candidate(p800):
    from triton.experimental.graph_fusion import _p800_fp32_gelu as exact

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(1, device='cuda'), requires_grad=False)
            self.register_buffer('calls', torch.zeros(1, device='cuda'))
            self.activation = torch.nn.functional.gelu

        def forward(self, x):
            self.calls.add_(1)
            return self.activation(x * self.weight)

    model = Layer().eval()
    private, count = exact.frozen_gelu_candidate(model, model)
    assert count == 1 and model.activation is torch.nn.functional.gelu and private.activation is exact._frozen_exact_gelu
    assert private.weight is model.weight and not torch._C._is_alias_of(private.calls, model.calls)
    with torch.inference_mode():
        x = torch.randn((1024, 3072), device='cuda')
        actual = private(x)
        assert int(model.calls.item()) == 0 and int(private.calls.item()) == 1
        assert torch.equal(actual.view(torch.uint8), model(x).view(torch.uint8))
        assert torch.equal(private.activation(x, approximate='tanh'), model.activation(x, approximate='tanh'))
    assert exact.frozen_gelu_candidate(model.train(), model) is None


def test_frozen_partial_gelu_binding(p800):
    from functools import partial
    from triton.experimental.graph_fusion import _p800_fp32_gelu as exact

    model = torch.nn.Linear(1, 1, device='cuda').eval()
    model.first = model.second = partial(torch.nn.functional.gelu, approximate='none')
    model.approximate = partial(torch.nn.functional.gelu, approximate='tanh')
    model.decorated = partial(torch.nn.functional.gelu)
    model.decorated.description = 'metadata'
    private, sites = exact.frozen_gelu_candidate(model, model)
    assert sites == 2 and model.first is model.second and private.first is private.second
    assert private.first is not model.first and private.first.func is exact._frozen_exact_gelu
    assert model.first.func is private.approximate.func is private.decorated.func is torch.nn.functional.gelu
    with torch.inference_mode():
        x = torch.randn((1024, 3072), device='cuda')
        for options in ({}, {'approximate':'tanh'}):
            assert torch.equal(private.first(x, **options).view(torch.uint8), model.first(x, **options).view(torch.uint8))
