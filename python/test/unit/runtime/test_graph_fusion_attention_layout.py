"""Exercise the FP32 score and head-layout matching rules without a P800 allocation."""
import operator
import unittest

import torch
from torch import fx
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from triton.experimental.graph_fusion._p800_model_schedule import preserve_short_softmax


class AttentionLayoutTest(unittest.TestCase):
    def make_graph(self, *, dtype=torch.float32, layout=True, mask=True, relative=False, shared=False):
        graph = fx.Graph()
        mode = FakeTensorMode()
        batch, heads, q_len, k_len, depth = 3, 5, 7, 11, 16
        def describe(node, shape, stride=None):
            tensor = torch.empty(shape, device='meta', dtype=dtype) if stride is None else torch.empty_strided(
                shape, stride, device='meta', dtype=dtype)
            node.meta['example_value'] = FakeTensor(mode, tensor, torch.device('cuda:0'))
            return node
        def placeholder(name, shape, stride=None):
            return describe(graph.placeholder(name),shape,stride if layout else None)
        q = placeholder('q',(batch,heads,q_len,depth),(q_len*heads*depth,depth,heads*depth,1))
        k = placeholder('k',(batch,heads,depth,k_len),(k_len*heads*depth,depth,1,heads*depth))
        v = placeholder('v',(batch,heads,k_len,depth),(k_len*heads*depth,depth,heads*depth,1))
        m = placeholder('mask',(batch,1,1,k_len))
        bias = placeholder('bias',(1,heads,q_len,k_len)) if relative else None
        shape = (batch,heads,q_len,k_len)
        score = describe(graph.call_function(torch.matmul,(q,k)),shape)
        scaled = describe(graph.call_function(operator.truediv,(score,4.0)),shape)
        last = describe(graph.call_function(operator.iadd,(scaled,bias)),shape) if relative else scaled
        if mask:
            last = describe(graph.call_function(operator.add,(last,m)),shape)
        probs = describe(graph.call_function(torch.softmax,(last,-1)),shape)
        ctx = describe(graph.call_function(torch.matmul,(probs,v)),(batch,heads,q_len,depth))
        perm = describe(graph.call_method('permute',(ctx,0,2,1,3)),(batch,q_len,heads,depth),
                        (heads*q_len*depth,depth,q_len*depth,1))
        pack = graph.call_method('contiguous',(perm,))
        graph.output((pack,scaled) if shared else pack)
        return fx.GraphModule({},graph)

    def test_rectangular_attention_and_relative_bias(self):
        for relative in (True,False):
            gm = self.make_graph(relative=relative)
            rows = preserve_short_softmax(gm, encoder_attention_only=True)
            self.assertEqual([r['additive_terms'] for r in rows if r['kind']=='native_attention_scores'],
                             [2 if relative else 1])
            self.assertCountEqual([r['operand'] for r in rows if r['kind']=='native_attention_layout'],
                                  ['q','k','v','context'])
            with torch.no_grad():
                args=[torch.randn(3,5,7,16),torch.randn(3,5,16,11),torch.randn(3,5,11,16),torch.randn(3,1,1,11)]
                if relative: args.append(torch.randn(1,5,7,11))
                torch.testing.assert_close(gm(*args),self.make_graph(relative=relative)(*args),atol=0,rtol=0)

    def test_dense_operands_and_ineligible_scores(self):
        gm = self.make_graph(layout=False)
        records = preserve_short_softmax(gm, encoder_attention_only=True)
        self.assertEqual([r['operand'] for r in records if 'operand' in r],['context'])
        for options in [dict(dtype=torch.float16),dict(mask=False),dict(relative=True,shared=True)]:
            gm = self.make_graph(**options)
            original = gm.code
            self.assertFalse(preserve_short_softmax(gm,encoder_attention_only=True))
            self.assertEqual(original,gm.code)

    def test_context_copy_preserves_view_aliases(self):
        for op, target, shape, expect_copy in [
            ('call_method', 'reshape', (3, 7, 80), True),
            ('call_function', torch.reshape, (3, 7, 80), True),
            ('call_function', torch.ops.aten.reshape.default, (3, 7, 80), True),
            ('call_function', torch.ops.aten.contiguous.default, None, True),
            ('call_method', 'reshape', (3, 7, 5, 16), False),
        ]:
            with self.subTest(target=target, shape=shape):
                gm = self.make_graph()
                pack = next(n for n in gm.graph.nodes if n.target == 'contiguous')
                perm, = pack.args
                pack.op, pack.target = op, target
                if shape is None:
                    pack.kwargs = {'memory_format': torch.contiguous_format}
                else:
                    pack.args = (perm, shape)
                    pack.meta['example_value'] = perm.meta['example_value'].reshape(shape)
                gm.graph.output_node().args = ((pack, perm),)
                gm.recompile()
                args = [torch.randn(s) for s in [(3,5,7,16), (3,5,16,11), (3,5,11,16), (3,1,1,11)]]
                original = gm(*args)
                rows = preserve_short_softmax(gm, encoder_attention_only=True)
                self.assertEqual(any(r.get('operand') == 'context' for r in rows), expect_copy)
                actual = gm(*args)
                torch.testing.assert_close(actual, original, atol=0, rtol=0)
                self.assertEqual(torch._C._is_alias_of(*actual), not expect_copy)

    def test_compiled_p800_short_rows(self):
        if not torch.cuda.is_available() or torch.version.hip:
            self.skipTest('requires a KL3 P800')
        try:
            from triton.backends.xpu.driver import XPUDriver
        except ImportError:
            self.skipTest('requires the XPU backend')
        from triton.runtime import driver
        if not isinstance(driver.active, XPUDriver):
            self.skipTest('requires the XPU backend')
        from triton.experimental.graph_fusion._p800_inductor_gelu import _on_p800
        from triton.experimental.graph_fusion._p800_layernorm import toolchain_available
        from triton.experimental.graph_fusion._p800_model_schedule import _short_softmax
        if not _on_p800(torch.device('cuda')) or not toolchain_available():
            self.skipTest('requires KL3 and the raw-kernel toolchain')
        from torch._inductor.utils import run_and_get_code
        for width in (2, 15, 16, 57, 67, 78, 90, 128, 230, 256, 257, 513):
            with self.subTest(width=width):
                base = torch.randn(6, 2 * width + 1, generator=torch.Generator().manual_seed(width))
                view = base[:, 1::2]
                view[0] = -torch.inf
                view[1, 0] = torch.inf
                view[2, 0] = torch.nan
                view[3, ::2] = -torch.inf
                view[4] = -90
                view[4, 0] = 0
                view[5] = 1
                ref = view.softmax(-1)
                @torch.compile(fullgraph=True, dynamic=False)
                def compiled(x):
                    return _short_softmax(x, -1)
                value, sources = run_and_get_code(compiled, base.cuda()[:, 1::2])
                self.assertTrue(any('torch.ops.aten.clone.default(' in src and
                                    'tle.raw.call(kl3_row_softmax_f32' in src for src in sources))
                result = value.cpu()
                torch.testing.assert_close(result, ref, atol=4e-7, rtol=4e-6, equal_nan=True)
                bits = result[4, 1:].view(torch.int32)
                self.assertTrue((bits > 0).all())
                self.assertLessEqual((bits - ref[4, 1:].view(torch.int32)).abs().max().item(), 4)

    def test_softmax_call_forms_preserve_scores_and_layout(self):
        from triton.experimental.graph_fusion._p800_attention_route import _sites

        for op, target, keywords in [
            ('call_method', 'softmax', {'dim': -1}),
            ('call_function', torch.ops.aten.softmax.int, {'dim': 3, 'dtype': None}),
            ('call_function', torch.ops.aten._softmax.default, {'dim': -1, 'half_to_float': False}),
            ('call_function', torch.nn.functional.softmax, {'dim': -1, '_stacklevel': 3}),
            ('call_function', torch.softmax, {'dim': -1}),
        ]:
            with self.subTest(target=target):
                gm = self.make_graph(relative=True)
                soft, product = _sites(gm.graph)[0]
                self.assertIsNotNone(product)
                soft.op, soft.target, soft.args, soft.kwargs = op, target, (soft.args[0],), keywords
                gm.recompile()
                args = [torch.randn(s) for s in [(3,5,7,16), (3,5,16,11), (3,5,11,16),
                                                (3,1,1,11), (1,5,7,11)]]
                expected = gm(*args)
                self.assertEqual(_sites(gm.graph), [(soft, product)])
                rows = preserve_short_softmax(gm, encoder_attention_only=True)
                self.assertEqual(sum(r['kind']=='native_attention_scores' for r in rows), 1)
                torch.testing.assert_close(gm(*args),expected,atol=0,rtol=0)

    def test_integer_padding_eliminates_float_math(self):
        from triton.experimental.graph_fusion._p800_padding_mask import fold_integer_padding
        for dtype, shared in [(torch.int64, False), (torch.int64, True), (torch.float32, False)]:
            graph = fx.Graph()
            x = graph.placeholder('x')
            x.meta['example_value'] = torch.empty(2, 8, device='meta', dtype=dtype)
            value = graph.call_method('to', (x, torch.float32))
            one = graph.call_function(torch.tensor, (1.,), {'dtype': torch.float32})
            diff = graph.call_function(operator.sub, (one, value))
            pred = graph.call_method('to', (diff, torch.bool))
            mask = graph.call_method('masked_fill', (diff, pred, -torch.inf))
            graph.output((mask, diff) if shared else mask)
            gm = fx.GraphModule({}, graph)
            values = torch.tensor([0, 1, -1, 2, 2**24+1, -(2**60), 2**60, 17], dtype=dtype).expand(2,-1)
            before = gm(values)
            records = fold_integer_padding(gm)
            gm.graph.lint()
            gm.recompile()
            self.assertEqual(bool(records), dtype == torch.int64)
            torch.testing.assert_close(gm(values), before, rtol=0, atol=0)
            if dtype == torch.int64 and not shared:
                self.assertNotIn('torch.tensor(', gm.code)
                self.assertNotIn('.to(', gm.code)
                self.assertEqual(gm(values)[0,1].view(torch.int32).item(), 0)

    def test_explicit_fp32_multiply_matches_without_changing_rounding(self):
        for constant_first in (False, True):
            gm = self.make_graph(relative=True)
            mul = next(n for n in gm.graph.nodes if n.target is operator.truediv)
            score = mul.args[0]
            mul.target = operator.mul
            mul.args = (0.3, score) if constant_first else (score, 0.3)
            soft = next(n for n in gm.graph.nodes if n.target is torch.softmax)
            soft.target = torch.nn.functional.softmax
            soft.kwargs = {'dtype': torch.float32}
            gm.recompile()
            inputs = [torch.randn(s) for s in [(3,5,7,16), (3,5,16,11), (3,5,11,16),
                                               (3,1,1,11), (1,5,7,11)]]
            expected = gm(*inputs)
            rows = preserve_short_softmax(gm, encoder_attention_only=True)
            self.assertEqual([r['multiplier'] for r in rows if r['kind'] == 'native_attention_scores'], [0.3])
            torch.testing.assert_close(gm(*inputs), expected, atol=0, rtol=0)

    def test_short_softmax_aten_and_method_contracts(self):
        from triton.experimental.graph_fusion._p800_attention_route import _sites

        for op,target,kw,eligible in [
            ('call_method', 'softmax', {'dim':-1}, True),
            ('call_function', torch.ops.aten.softmax.int, {'dim':3}, True),
            ('call_function', torch.ops.aten._softmax.default, {'dim':3,'half_to_float':False}, True),
            ('call_function', torch.ops.aten._softmax.default, {'dim':3,'half_to_float':True}, False),
            ('call_function', torch.ops.aten.softmax.int, {'dim':3,'dtype':torch.float64}, False),
            ('call_function', torch.ops.aten.softmax.int, {'dim':2}, False),
            ('call_function', torch.ops.aten._softmax.out, {'dim':3,'half_to_float':False}, False),
        ]:
            with self.subTest(target=target, kw=kw):
                gm = self.make_graph()
                soft, _ = _sites(gm.graph)[0]
                x = soft.args[0]
                soft.op, soft.target, soft.args = op,target,(x,)
                soft.kwargs = dict(kw,out=x) if target is torch.ops.aten._softmax.out else kw
                gm.recompile()
                before = gm.code
                rows = preserve_short_softmax(gm)
                self.assertEqual(bool(rows), eligible)
                if eligible:
                    self.assertIs(soft.target,torch.ops.flagtree_p800.model_short_softmax.default)
                else:
                    self.assertEqual(gm.code,before)

    def test_add_softmax_region_preserves_output_writes(self):
        from triton.experimental.graph_fusion._p800_reduce import match
        for write in ('add', 'softmax', None):
            with self.subTest(write=write):
                g = fx.Graph()
                x, bias, out = [g.placeholder(name) for name in ('x','bias','out')]
                added = g.call_function(torch.add,(x,bias),{'out':out} if write=='add' else {})
                prob = g.call_function(torch.softmax,(added,-1),{'out':out} if write=='softmax' else {})
                g.output(prob)
                gm = fx.GraphModule({},g)
                a, b, buf = torch.randn(3,7), torch.randn(7), torch.empty(3,7)
                spec = match(gm,(a,b,buf))
                if write is None:
                    self.assertEqual(spec['kind'],'add_softmax')
                else:
                    self.assertIsNone(spec)
                    value = gm(a,b,buf)
                    torch.testing.assert_close(buf, value if write=='softmax' else a+b, atol=0,rtol=0)
                    self.assertEqual(value is buf, write=='softmax')


    def test_graph_probe_preserves_only_actual_fusions(self):
        from triton.experimental.graph_fusion._p800_attention_route import _fused_producer, _sites
        gm = self.make_graph()
        site, product = _sites(gm.graph)[0]
        self.assertIsNotNone(product)
        before = gm.code
        self.assertFalse(preserve_short_softmax(gm, encoder_attention_only=True,
                         attention_routes={site.name: {'decision':'original_fused'}}))
        self.assertEqual(before, gm.code)
        self.assertIsNone(_fused_producer(product))
        g = fx.Graph()
        inputs = g.placeholder('inputs')
        attn = g.call_function(torch.ops.aten._scaled_dot_product_efficient_attention.default, (inputs,))
        output = g.call_function(operator.getitem,(attn,0))
        self.assertIn('efficient_attention', _fused_producer(output))
        self.assertIsNone(_fused_producer(g.call_function(operator.getitem,(attn,1))))

    def test_public_fp32_rejection_rebuilds_explicit_route(self):
        from triton.experimental.graph_fusion._p800_attention_route import calibrate, _validation
        audit, history, trials = [], [], []
        def build():
            mode = _validation.get()
            trials.append(mode)
            audit.append({'fp32_compute_regions':[{'kind':'attention_route',
                         'decision':'original_fused' if mode=='public' else 'explicit'}]})
            return lambda x: x + (mode=='public')
        def validate(x):
            self.assertEqual(x, 1)
        result = calibrate(build, 1, validate, lambda:None, audit, history)
        self.assertEqual(result(2), 2)
        self.assertEqual(trials, ['public','explicit'])
        self.assertEqual(history[0]['reason'], 'public_fp32')
        self.assertEqual(_validation.get(), 'segment')


if __name__=='__main__':
    unittest.main()
