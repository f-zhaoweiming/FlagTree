"""Zero-workspace P800 xblasLt FP32 projection descriptors."""
import ctypes as ct
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from weakref import finalize

_BIAS = 4
_GELU_BIAS = 36
_COMPUTE_32F = 68
_POINTER = ct.c_void_p
_INT = ct.c_int
_SIZE = ct.c_size_t


class _Unsupported(Exception):
    pass


def _check(status, name):
    # xblasLt uses the cuBLAS status ABI. Only a rejected algorithm may retry
    # on the ordinary implementation. Execution/driver failures must propagate.
    if status in (8, 15):  # ARCH_MISMATCH, NOT_SUPPORTED
        raise _Unsupported(name)
    if status:
        raise RuntimeError(f'{name} returned xblasLt status {status}')


@lru_cache(1)
def _library():
    try:
        import torch_xmlir
        lib = ct.CDLL(str(Path(torch_xmlir.__file__).parent / 'libxpu_blas.so'))
        signatures = {
            'Create': [ct.POINTER(_POINTER)], 'Destroy': [_POINTER],
            'MatmulDescCreate': [ct.POINTER(_POINTER), _INT, _INT],
            'MatmulDescDestroy': [_POINTER],
            'MatmulDescSetAttribute': [_POINTER, _INT, _POINTER, _SIZE],
            'MatrixLayoutCreate': [ct.POINTER(_POINTER), _INT, ct.c_uint64, ct.c_uint64, ct.c_int64],
            'MatrixLayoutDestroy': [_POINTER],
            'Matmul': [_POINTER] * 14 + [_SIZE, _POINTER],
        }
        for suffix, args in signatures.items():
            fn = getattr(lib, 'xblasLt' + suffix)
            fn.argtypes, fn.restype = args, _INT
        return lib
    except (ImportError, AttributeError, OSError):
        return None


class _Plan:
    """Thread-private, bounded cache entries own the SDK objects they create."""
    def __init__(self, m, k, n, epilogue):
        lib = _library()
        with ExitStack() as cleanup:
            def create(name, *args):
                value = _POINTER()
                ctor = getattr(lib, 'xblasLt' + name + 'Create')
                _check(ctor(ct.byref(value), *args), ctor.__name__)
                cleanup.callback(getattr(lib, 'xblasLt' + name + 'Destroy'), value)
                return value

            self.handle = create('')
            self.op = create('MatmulDesc', _COMPUTE_32F, 0)  # FP32 scale
            for attribute, value in ((3, 1), (7, epilogue)):  # TRANSA, EPILOGUE
                _check(lib.xblasLtMatmulDescSetAttribute(self.op, attribute, ct.byref(_INT(value)), 4),
                       'xblasLtMatmulDescSetAttribute')
            self.w = create('MatrixLayout', 0, k, n, k)
            self.a = create('MatrixLayout', 0, k, m, k)
            self.y = create('MatrixLayout', 0, n, m, n)
            self.one, self.zero = ct.c_float(1), ct.c_float(0)
            self.bias_address = None
            finalize(self, cleanup.pop_all().close)

    def run(self, x, weight, bias, out, stream):
        lib = _library()
        address = bias.data_ptr()
        if address != self.bias_address:
            pointer = _POINTER(address)
            _check(lib.xblasLtMatmulDescSetAttribute(self.op, 8, ct.byref(pointer), ct.sizeof(pointer)),
                   'xblasLtMatmulDescSetAttribute(BIAS_POINTER)')
            self.bias_address = address
        output = out.data_ptr()
        _check(lib.xblasLtMatmul(self.handle, self.op, ct.byref(self.one), weight.data_ptr(), self.w,
                                 x.data_ptr(), self.a, ct.byref(self.zero), output, self.y, output, self.y,
                                 None, None, 0, stream), 'xblasLtMatmul')
