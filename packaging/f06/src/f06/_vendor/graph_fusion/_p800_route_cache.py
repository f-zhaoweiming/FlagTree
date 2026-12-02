"""Persistent winning route for an exact P800 FP32 graph. Entries contain no executable code."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile

import torch


@lru_cache(maxsize=1)
def _compiler_identity():
    import triton
    from triton._C import libtriton
    source = hashlib.sha256()
    for path in sorted(Path(__file__).parent.iterdir()):
        if path.suffix in ('.py', '.xpu', '.c'):
            source.update(path.name.encode())
            source.update(path.read_bytes())
    libs = {Path(libtriton.__file__).resolve(), Path(torch._C.__file__).resolve()}
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith('/'):
            path = Path(fields[5])
            if path.name.startswith(('libxpurt.', 'libxpuapi.', 'libcuda.', 'libtorch_cuda.', 'libcudart.')):
                libs.add(path)
    builds = []
    for path in sorted(libs):
        stat = path.stat()
        builds.append((str(path), stat.st_size, stat.st_mtime_ns))
    return (source.hexdigest(), torch.__version__, triton.__version__, builds, os.uname().release)


def _bindings(inputs):
    from torch._subclasses.fake_tensor import FakeTensor
    specs, storages = [], {}
    for value in inputs:
        if isinstance(value, torch.Tensor):
            if value.layout != torch.strided or any(type(n) is not int for n in (*value.shape, *value.stride())):
                raise ValueError('dynamic or non-strided tensor')
            alias = storages.setdefault(value.untyped_storage()._cdata, len(storages))
            alignment = None if isinstance(value, FakeTensor) or value.is_meta else value.data_ptr() % 256
            specs.append((type(value).__qualname__, str(value.device), str(value.dtype), tuple(value.shape),
                          value.stride(), value.storage_offset(), value.requires_grad, alias, alignment))
        elif type(value) in (bool, int, float, str, type(None)):
            specs.append((type(value).__name__, value))
        else:
            raise ValueError('unsupported input')
    return specs


def _device_key(device):
    props = torch.cuda.get_device_properties(device)
    return (socket.gethostname(), os.getenv('BENCH_PCI'), os.getenv('CUDA_VISIBLE_DEVICES'),
            os.getenv('XPU_VISIBLE_DEVICES'), str(device), props.name, str(getattr(props, 'uuid', '')),
            getattr(props, 'total_memory', None), getattr(props, 'multi_processor_count', None))


def route_file(gm, inputs, device, tolerance, environment_key):
    from torch._inductor import config
    from torch._inductor.codecache import cache_dir
    try:
        if config.freezing or any(n.op in ('get_attr', 'call_module') for n in gm.graph.nodes):
            return None
        compiler_env = {k: v for k, v in os.environ.items() if
                        k.startswith(('TRITON_', 'XPU_', 'TORCHINDUCTOR_', 'XBLAS_', 'XDNN_')) and
                        'CACHE' not in k and 'DUMP' not in k}
        signature = (gm.code, _bindings(inputs), _device_key(device), _compiler_identity(),
                     config.save_config_portable(), environment_key, tolerance, compiler_env,
                     os.getenv('F06_EXPECTED_NATIVE_SHA256'), torch.get_float32_matmul_precision(),
                     torch.backends.cuda.matmul.allow_tf32, torch.are_deterministic_algorithms_enabled(),
                     torch.is_inference_mode_enabled(), torch.is_grad_enabled(),
                     torch.is_autocast_enabled('cuda'), str(torch.get_autocast_dtype('cuda')))
        key = hashlib.sha256(json.dumps(signature, sort_keys=True, allow_nan=False).encode()).hexdigest()
        root = os.getenv('F06_ROUTE_CACHE_DIR') or os.path.join(cache_dir(), 'f06-routes')
        return Path(root) / (key + '.json')
    except (OSError, RuntimeError, ValueError, AttributeError, TypeError):
        return None


def read_route(path):
    if path is None:
        return None
    try:
        entry = json.loads(path.read_bytes())
        if isinstance(entry, dict) and entry.get('key') == path.stem and isinstance(entry.get('route'), str):
            return entry['route']
    except (OSError, ValueError):
        pass
    return None


def write_route(path, name):
    if path is None:
        return False
    temporary = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(dict(key=path.stem, route=name), handle)
        temporary.replace(path)
        return True
    except OSError:
        return False
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
