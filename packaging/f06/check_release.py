"""Check an F06 wheel's compiled FP32 residual LayerNorm on a P800."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import zipfile


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_rounding_fixture(unit, gamma, beta, expected):
    """Require distinguishing input values in both halves of the 64-column group."""
    f32 = struct.Struct('f')
    fma = ctypes.CDLL('libm.so.6').fmaf
    fma.argtypes = [ctypes.c_float] * 3
    fma.restype = ctypes.c_float
    sensitive = [0, 0]
    for row, truth in zip(unit.tolist(), expected.tolist()):
        for col, (x, y) in enumerate(zip(row, truth)):
            group = col % 64 // 32
            fused = f32.pack(fma(x, gamma[col], beta[col]))
            product = f32.unpack(f32.pack(x * gamma[col]))[0]
            separate = f32.pack(product + beta[col])
            if f32.pack(y) != (separate if group else fused):
                raise RuntimeError(f'P800 affine rounding contract changed at channel {col}')
            sensitive[group] += fused != separate
    if not all(sensitive):
        raise RuntimeError(f'Input does not exercise both rounding orders: {sensitive}')
    return sensitive


def run_cases(norm):
    import torch
    from torch._inductor.compile_fx import compile_fx
    from torch._inductor.utils import run_and_get_code
    from torch.nn.functional import layer_norm

    supported = list(norm.MODEL_WIDTHS)
    if not set(range(64, 769, 64)).issubset(supported):
        raise RuntimeError(f'Previously supported widths missing from {supported}')
    generator = torch.Generator().manual_seed(417)
    cases = []

    def check_bits(actual, expected, case):
        left = actual.detach().cpu().contiguous().view(torch.int32)
        right = expected.detach().cpu().contiguous().view(torch.int32)
        if actual.dtype != torch.float32 or left.shape != right.shape:
            raise AssertionError(f'{case}: FP32 dtype or output shape changed')
        different = left != right
        if different.any():
            first = tuple(different.nonzero()[0].tolist())
            raise AssertionError(f'{case}: FP32 bit mismatch in {int(different.sum())}/{left.numel()} elements; '
                                 f'first {first} got {left[first].item() & 0xffffffff:#010x}, '
                                 f'expected {right[first].item() & 0xffffffff:#010x}')

    for width in supported:
        rows = 65  # two launch groups, with a one-row tail
        x = torch.randn(rows, width, generator=generator).cuda()
        gamma, beta = [torch.randn(width, generator=generator).cuda() for _ in range(2)]
        for broadcast in (False, True):
            b = torch.randn(1 if broadcast else rows, width, generator=generator).cuda()
            total = x + b
            expected = layer_norm(total, (width,), gamma, beta, 1.e-6)
            unit = layer_norm(total, (width,), torch.ones_like(gamma), torch.zeros_like(beta), 1.e-6)
            sensitive = check_rounding_fixture(unit[:4].cpu(), gamma.cpu().tolist(),
                                                beta.cpu().tolist(), expected[:4].cpu())
            for dual in (False, True):
                torch._dynamo.reset()

                def operation(x, b, gamma, beta):
                    residual = x + b
                    y = layer_norm(residual, (width,), gamma, beta, 1.e-6)
                    return (y, residual) if dual else y

                def backend(graph, inputs):
                    records = norm.rewrite(graph)
                    if len(records) != 1 or records[0]['outputs'] != 1 + dual or records[0]['broadcast'] != broadcast:
                        raise RuntimeError(f'Unexpected residual LayerNorm rewrite: {records}')
                    return compile_fx(graph, inputs)

                compiled = torch.compile(operation, backend=backend, fullgraph=True, dynamic=False)
                actual, sources = run_and_get_code(compiled, x, b, gamma, beta)
                if not any('tle.raw.call(kl3_model_layernorm' in src for src in sources):
                    raise RuntimeError('Missing compiled KL3 residual LayerNorm')
                case = f'width={width} broadcast={broadcast} dual={dual}'
                check_bits(actual[0] if dual else actual, expected, case + ' normalized')
                if dual:
                    check_bits(actual[1], total, case + ' residual')
                cases.append(dict(width=width, rows=rows, broadcast=broadcast, dual=dual,
                                  normalized_elements=expected.numel(), residual_elements=total.numel() if dual else 0,
                                  sensitive=sensitive))
    return cases


def check_wheel(wheel):
    # Select only the candidate artifact before importing any F06 or Torch code.
    with tempfile.TemporaryDirectory(prefix='f06-release-') as tmp:
        root = Path(tmp)
        site = root/'site'
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(site)
        sys.path.insert(0, str(site))
        os.environ.update(TORCHINDUCTOR_CACHE_DIR=str(root/'inductor'), TRITON_CACHE_DIR=str(root/'triton'))
        os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '1'
        import f06
        if site not in Path(f06.__file__).resolve().parents:
            raise RuntimeError('Loaded F06 from outside candidate wheel')
        count = f06.verify()
        f06.activate()
        import torch
        from triton.experimental.graph_fusion import _p800_model_layernorm as norm
        if site not in Path(norm.__file__).resolve().parents or not norm._on_p800(torch.device('cuda:0')):
            raise RuntimeError('Release check requires the packaged matcher and a P800')
        with torch.inference_mode():
            cases = run_cases(norm)
        kernel = Path(norm.__file__).with_name('_p800_layernorm.xpu')
        return dict(wheel_sha256=sha256(wheel), version=f06.__version__, kernel_source_sha256=sha256(kernel),
                    verified_files=count, widths=list(norm.MODEL_WIDTHS), cases=cases, passed=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheel', type=Path)
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    receipt = check_wheel(args.wheel.resolve())
    if args.receipt:
        args.receipt.write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt))
