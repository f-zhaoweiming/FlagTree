from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import fx
from triton.experimental.graph_fusion import _p800_route_cache as cache
from triton.experimental.graph_fusion import _resource_benchmark
from triton.experimental.graph_fusion._model_inductor import _SelectGraph


def test_persistent_route_identity_and_invalid_entries():
    gm = fx.symbolic_trace(lambda x, y: x + y)
    tol = {'atol': 0.0003, 'rtol': 0.0003}
    with TemporaryDirectory() as folder, patch.dict('os.environ', F06_ROUTE_CACHE_DIR=folder), \
         patch.object(cache, '_device_key', return_value='pci-7') as device, \
         patch.object(cache, '_compiler_identity', return_value='compiler-1') as compiler:
        # Meta tensors make the placement-independent alignment reproducible.
        x = torch.empty(4, 4, device='meta')
        y = torch.empty_like(x)
        def key(inputs, tolerance=tol, environment='env'):
            return cache.route_file(gm, inputs, x.device, tolerance, environment)
        path = key([x, y])
        assert path is not None and path == key([x, y])
        assert path != key([x, x]) and path != key([x.T, y])
        assert path != key([x[:2], y]) and path != key([x.half(), y])
        assert path != key([x, y], {'atol': 0., 'rtol': 0.}) and path != key([x, y], environment='other')
        device.return_value = 'pci-3'
        assert path != key([x, y])
        device.return_value = 'pci-7'
        compiler.return_value = 'compiler-2'
        assert path != key([x, y])
        assert cache.read_route(path) is None
        assert cache.write_route(path, 'original') and cache.read_route(path) == 'original'
        path.write_text('{"key":"different","route":"original"}')
        assert cache.read_route(path) is None
        path.write_text('{"rou')
        assert cache.read_route(path) is None
        assert not cache.write_route(path/'bad', 'original')


def test_hit_validates_once_without_timing():
    row = dict(candidate_regions={'winner': []}, rejected=[], route_cache={})
    refs = []
    def reference(x):
        refs.append(1)
        return x + 1
    def fail(*args, **kwargs):
        raise AssertionError('cache hit unexpectedly searched')
    pick = _SelectGraph({'winner': lambda x: x + 1}, reference, dict(atol=0., rtol=0.),
                        row, retry=fail)
    with patch.object(_resource_benchmark, 'paired_end_to_end', fail), torch.no_grad():
        for x in (torch.ones(1), torch.zeros(1)):
            assert torch.equal(pick(x), x + 1)
    assert refs == [1] and row['route_cache']['state'] == 'hit' and row['median_us'] == {}


def test_failed_or_unavailable_winner_researches_and_replaces_entry():
    def measure(routes, *args, **kwargs):
        return {name: [1.] for name in routes}
    tol = dict(atol=0., rtol=0.)
    with TemporaryDirectory() as folder, patch.object(_resource_benchmark, 'paired_end_to_end', measure), torch.no_grad():
        for replay in ({'wrong': lambda x: x + 2}, {}):
            row = dict(candidate_regions={}, route_cache={}, rejected=[])
            path = Path(folder)/'test.json'
            assert cache.write_route(path, 'wrong')
            retry = lambda: _SelectGraph({'right': lambda x: x}, lambda x: x, tol, row, cache_path=path)
            pick = _SelectGraph(replay, lambda x: x, tol, row, cache_path=path, retry=retry)
            assert torch.equal(pick(torch.ones(1)), torch.ones(1))
            assert row['route_cache']['state'] == 'reselected' and row['route_cache']['written']
            assert bool(row['route_cache']['replay_rejections']) == bool(replay)
            assert cache.read_route(path) == 'right'
