"""Check a graph's distinct FP32 epilogue requests once per device and process."""
from collections import OrderedDict
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock

_DIR = Path(__file__).resolve().parent
_cache = OrderedDict()
_lock = Lock()


def _probe(device, keys):
    # The worker loads its own launch observer before the device runtime starts.
    # Model tensors, streams, dispatch modes and timing stay in the caller.
    with TemporaryDirectory(prefix='f06-sdnn-') as tmp:
        observer = Path(tmp) / 'observer.so'
        result = Path(tmp) / 'result.json'
        subprocess.run(['cc', '-std=c11', '-shared', '-fPIC', '-O2', str(_DIR / '_p800_linear_trace.c'),
                        '-o', str(observer), '-lpthread', '-ldl'], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
        env = os.environ.copy()
        env['LD_PRELOAD'] = ' '.join(filter(None, (str(observer), env.get('LD_PRELOAD'))))
        subprocess.run([sys.executable, str(_DIR / '_p800_linear_probe.py'), str(device), str(result)],
                       input=json.dumps(sorted(keys)), text=True, env=env, check=True, timeout=120,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        passed = {tuple(key) for key in json.loads(result.read_text())}
        return keys.intersection(passed)


def supported_epilogues(device, keys):
    with _lock:
        missing = {key for key in keys if (device, key) not in _cache}
        if missing:
            try:
                passed = _probe(device, missing)
            except (OSError, subprocess.SubprocessError, ValueError, TypeError):
                passed = set()
            for key in missing:
                _cache[device, key] = key in passed
        result = set()
        for key in keys:
            if _cache[device, key]:
                result.add(key)
            _cache.move_to_end((device, key))
        while len(_cache) > 1024:
            _cache.popitem(last=False)
        return result
