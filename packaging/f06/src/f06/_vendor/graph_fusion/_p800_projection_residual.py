"""Cost a contracting FP32 projection and its full-sized residual together."""
import torch
from torch._inductor.lowering import register_lowering
from torch._inductor.select_algorithm import ExternKernelChoice
from torch._inductor.virtualized import V

aten = torch.ops.aten


def _native(residual, lhs, rhs, *, out):
    torch.mm(lhs, rhs, out=out)
    torch.add(residual, out, out=out)
    return out


_native_choice = ExternKernelChoice(_native, name='p800_mm_dense_residual')


@torch.library.custom_op('flagtree_p800::projection_residual', mutates_args=())
def _product(residual: torch.Tensor, lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    return residual + torch.mm(lhs, rhs)


@_product.register_fake
def _fake(residual, lhs, rhs):
    return residual.new_empty(residual.shape)


@register_lowering(torch.ops.flagtree_p800.projection_residual.default, type_promotion_kind=None)
def _lower(residual, lhs, rhs):
    from torch._inductor.kernel import mm

    # Evaluate a complete mm + native add alongside the existing addmm
    # choices. The native candidate reuses only its own fresh result buffer.
    prior = V.choices
    class Choices:
        def __getattr__(self, name):
            return getattr(prior, name)

        def get_mm_configs(self, inputs, layout, templates, name, *args, **kwargs):
            choices = prior.get_mm_configs(inputs, layout, templates, name, *args, **kwargs)
            if templates == [mm.aten_addmm]:
                return [*choices, _native_choice.bind(inputs.nodes(), layout)]
            return choices

    with V.set_choices_handler(Choices()):
        return mm.tuned_addmm(residual, lhs, rhs)


def _static_fp32(node):
    t = node.meta.get('val') if isinstance(node, torch.fx.Node) else None
    return (isinstance(t, torch.Tensor) and t.layout == torch.strided and t.device.type == 'cuda'
            and t.dtype == torch.float32 and all(type(d) is int and d > 0 for d in t.shape))


def route_projection_residual(gm):
    count = 0
    views = (aten.reshape.default, aten.view.default, aten._unsafe_view.default)
    for result in list(gm.graph.nodes):
        if (result.op != 'call_function' or result.target != aten.add.Tensor or len(result.args) != 2
                or result.kwargs.get('alpha', 1) != 1 or not _static_fp32(result)):
            continue
        residual, view = result.args
        if not _static_fp32(residual) or not _static_fp32(view) or len(view.users) != 1:
            continue
        product = view.args[0] if view.op == 'call_function' and view.target in views else view
        if (not isinstance(product, torch.fx.Node) or product.op != 'call_function' or product.target != aten.mm.default
                or len(product.users) != 1 or not all(_static_fp32(n) for n in product.args)):
            continue
        # Moving a contraction across an intervening write could change the
        # observed operands. The decomposed projection, view and residual form
        # an adjacent chain in a functional graph.
        if product.next is not (result if view is product else view) or view.next is not result:
            continue
        lhs, rhs = product.args
        a, w, r, v, out = (n.meta['val'] for n in (lhs, rhs, residual, view, result))
        m, k = a.shape
        n = w.size(1)
        if (min(m, n, k) < 512 or k <= n or r.shape != v.shape or r.size(-1) != n
                or r.numel() != m*n or len({x.device for x in (a,w,r)}) != 1
                or not all(x.is_contiguous() for x in (a, w.T, r, v, out))):
            continue
        with gm.graph.inserting_before(result):
            flat = gm.graph.call_function(aten.view.default, (residual, [m, n]))
            flat.meta['val'] = r.view(m, n)
            value = gm.graph.call_function(torch.ops.flagtree_p800.projection_residual.default, (flat, lhs, rhs))
            value.meta['val'] = flat.meta['val'].new_empty((m, n))
        result.target = aten.view.default
        result.args = (value, list(out.shape))
        result.kwargs = {}
        if view is not product:
            gm.graph.erase_node(view)
        gm.graph.erase_node(product)
        count += 1
    if count:
        gm.graph.lint()
        gm.recompile()
    return count


def with_projection_residual(inner):
    def compile_graph(gm, examples, **kwargs):
        if kwargs.get('is_inference') and not kwargs.get('is_backward'):
            route_projection_residual(gm)
        return inner(gm, examples, **kwargs)
    return compile_graph
