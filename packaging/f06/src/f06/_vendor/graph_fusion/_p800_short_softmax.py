"""P800 FP32 softmax over complete rows in core-private local memory."""
import math

import sympy
import torch
import triton.experimental.tle as tle
from torch._inductor import ir
from torch._inductor.lowering import fallback_handler
from torch._inductor.select_algorithm import TritonTemplate, TritonTemplateKernel
from torch._inductor.virtualized import V

from ._p800_inductor_gelu import _on_p800
from ._p800_layernorm import toolchain_available


@tle.raw.dialect('xpu3', file='_p800_vector_rows.xpu')
def kl3_row_softmax_f32(src, out, pid, programs, rows, cols):
    ...


class _RowKernel(TritonTemplateKernel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._register_extra_template_env_fns(self.write_probabilities)

    def write_probabilities(self):
        with self.create_subgraph_body("<STORE_OUTPUT>"):
            output = self.args.output(self.output_node.get_name())
        call = (f"tle.raw.call(kl3_row_softmax_f32, (A, {output}, tl.program_id(0), "
                "tl.full((), PROGS, tl.int32), tl.full((), ROWS, tl.int32), tl.full((), COLS, tl.int32)))")
        return self._register_hook("<STORE_OUTPUT>", lambda: call)


class _RowTemplate(TritonTemplate):
    kernel_type = _RowKernel


def _grid(*args):
    return (args[-1]['PROGS'], 1, 1)


_template = _RowTemplate('flagtree_short_row_softmax', _grid, """
import triton.experimental.tle as tle
from triton.experimental.graph_fusion._p800_short_softmax import kl3_row_softmax_f32
{{def_kernel("A")}}
    {{write_probabilities()}}
""")


def lower(x, dim):
    size = x.get_size()
    if (x.get_device().type == 'cuda' and x.get_dtype() == torch.float32 and size
            and dim in (-1, len(size) - 1) and all(isinstance(n, (int, sympy.Integer)) and n > 0 for n in size)
            and size[-1] >= 2 and math.prod(size) <= 2**31 - 1
            and _on_p800(x.get_device()) and toolchain_available()):
        rows, cols = int(math.prod(size[:-1])), int(size[-1])
        layout = ir.FixedLayout(x.get_device(), x.get_dtype(), size, ir.FlexibleLayout.contiguous_strides(size))
        storage = ir.ExternKernel.realize_input(x)
        source_layout = storage.get_layout()
        # Preserve fixed strided views through a native copy. Requiring exact
        # strides directly would autotune a generated scalar gather for them.
        if not isinstance(source_layout, ir.FlexibleLayout) and not source_layout.is_contiguous():
            from ._p800_model_schedule import _lower_contiguous
            x = _lower_contiguous(x)
        inputs = [ir.ExternKernel.require_exact_strides(x, list(layout.stride))]
        choice = _template.generate(inputs, layout, num_stages=1, num_warps=4,
                                    ROWS=rows, COLS=cols, PROGS=min(rows, 12))
        output = choice.output_node()
        V.graph.no_fuse_buffer_names.add(output.get_name())
        return output
    return fallback_handler(torch.ops.aten.softmax.int, add_to_fallback_set=False)(x, dim)
