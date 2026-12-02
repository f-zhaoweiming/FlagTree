"""Regression coverage of the boxed Torch 2.9 inference boundary used on P800."""
import contextlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from triton.experimental.graph_fusion import _resource_runtime as runtime


@unittest.skipUnless(torch.__version__.startswith("2.9."), "Torch 2.9 Inductor ABI")
class ModelEntryTests(unittest.TestCase):

    def setUp(self):
        from torch._inductor.output_code import CompiledFxGraph
        self.graph = object.__new__(CompiledFxGraph)
        self.graph.compiled_fn_runner = None
        self.graph._fx_graph_cache_key = "entry-test"
        self.graph._fx_graph_cache_debug_lines = ["input guard"]
        self.graph.guards_expr = "shape"
        self.graph.current_callable = lambda inputs: (inputs[0].add_(1), inputs[0][:1])

    def entry(self, **options):
        with patch('torch._inductor.compile_fx.compile_fx_inner', return_value=self.graph):
            return runtime.compile_inference_inner(None, [], **options)

    def test_live_args_alias_mutation_and_cache_protocol(self):
        fn = self.entry(is_inference=True)
        self.assertTrue(fn._boxed_call)
        self.assertIs(fn.__wrapped__, self.graph)
        for name in ('_fx_graph_cache_key', '_fx_graph_cache_debug_lines', 'guards_expr'):
            self.assertEqual(getattr(fn, name), getattr(self.graph, name))
        with torch.no_grad(), patch('torch._inductor.output_code.record_function', side_effect=AssertionError):
            for x in (torch.arange(4.), torch.arange(6.)[::2]):
                ref = x.clone() + 1
                out, alias = fn([x])
                self.assertIs(out, x)
                self.assertEqual(out.data_ptr(), alias.data_ptr())
                torch.testing.assert_close(x, ref)
            self.graph.current_callable = lambda xs: list(reversed(xs))
            self.assertEqual(fn([1, 2]), [2, 1])

    def test_instrumentation_and_training_dispatch(self):
        self.assertIs(self.entry(is_inference=False), self.graph)
        self.assertIs(self.entry(is_inference=True, is_backward=True), self.graph)
        fn = self.entry(is_inference=True)
        with patch('torch._inductor.output_code.record_function', return_value=contextlib.nullcontext()) as rec:
            with torch.enable_grad():
                fn([torch.zeros(2)])
            with torch.no_grad(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]):
                fn([torch.zeros(2)])
            self.assertGreaterEqual(rec.call_count, 2)

    def test_missing_native_observer_query_keeps_inductor_entry(self):
        with patch('ctypes.PyDLL', side_effect=OSError('unsupported runtime ABI')):
            self.assertIs(self.entry(is_inference=True), self.graph)

    def test_cleanup_on_error(self):
        fn = self.entry(is_inference=True)
        from torch._dynamo.utils import get_runtime_metrics_context
        from torch._inductor.runtime.autotune_cache import AutotuneCacheBundler

        def fail(_):
            raise ValueError('graph failure')
        self.graph.current_callable = fail
        metrics = get_runtime_metrics_context()
        with torch.no_grad(), patch.object(metrics, '_metrics', {'sample': 1}), patch.object(metrics, 'finish') as finish, \
                patch.object(AutotuneCacheBundler, '_bundler', object()), patch.object(AutotuneCacheBundler, 'end_compile') as end:
            with self.assertRaisesRegex(ValueError, 'graph failure'):
                fn([])
            finish.assert_called_once()
            end.assert_called_once()

    def test_standalone_trace_observer_sees_graph_scope(self):
        fn = self.entry(is_inference=True)
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'trace.json'
            observer = torch.profiler.ExecutionTraceObserver().register_callback(str(dest))
            try:
                observer.start()
                with torch.no_grad():
                    fn([torch.zeros(2)])
            finally:
                observer.stop()
                observer.unregister_callback()
            self.assertIn('## Call CompiledFxGraph entry-test ##',
                          [node['name'] for node in json.loads(dest.read_bytes())['nodes']])

    def test_aot_reconstructs_mutations_and_public_outputs_after_layout_miss(self):
        from torch._inductor import config
        from torch._inductor.compile_fx import compile_fx
        from torch._inductor.output_code import CompiledFxGraph

        class Model(torch.nn.Module):
            def forward(self, x, *, increment):
                x.add_(increment)
                return {'changed': x, 'views': (x[:, 0], x.square())}

        compiled_strides = []

        def emit(gm, example_inputs, **kwargs):
            self.assertTrue(kwargs['is_inference'])
            binary = object.__new__(CompiledFxGraph)
            binary.compiled_fn_runner = None
            binary._fx_graph_cache_key = None
            binary.current_callable = lambda args: gm(*args)
            compiled_strides.append(tuple(tuple(x.stride()) for x in example_inputs))
            return binary

        def backend(gm, args):
            return compile_fx(gm, args, inner_compile=runtime.compile_inference_inner)

        model = Model().eval()
        compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
        with torch.no_grad(), config.patch(force_disable_caches=True), \
                patch('torch._inductor.compile_fx.compile_fx_inner', side_effect=emit):
            for x in (torch.ones(3, 3), torch.ones(3, 3).T, torch.full((3, 3), 7.)):
                expected = x.clone() + 2
                result = compiled(x, increment=torch.tensor(2.))
                self.assertIs(result['changed'], x)
                torch.testing.assert_close(x, expected)
                view, squares = result['views']
                self.assertEqual(view.data_ptr(), x.data_ptr())
                torch.testing.assert_close(view, expected[:, 0])
                torch.testing.assert_close(squares, expected.square())
        self.assertEqual(len(compiled_strides), 2)
