"""Eager, synchronized accelerator benchmarks. CPU reference uses the rounded inputs."""
import argparse
import datetime
import importlib
import json
import math
import statistics
import time

import torch


def compare(result, reference, atol, rtol, exact=False):
    a, b = result.detach().to("cpu").double(), reference.double()
    if a.shape != b.shape:
        raise ValueError(f"output shapes differ: {a.shape} and {b.shape}")
    finite = torch.isfinite(a) & torch.isfinite(b)
    errors = (a[finite] - b[finite]).abs()
    zeros = (a == 0) & (b == 0)
    return {
        "max_abs": errors.max().item() if errors.numel() else None,
        "rmse": errors.square().mean().sqrt().item() if errors.numel() else None,
        "nonfinite_mismatch": int((~finite & ~(a.eq(b) | (a.isnan() & b.isnan()))).sum()),
        "zero_sign_differences": int((zeros & (a.signbit() != b.signbit())).sum()),
        "outside": int((~torch.isclose(a, b, atol=0 if exact else atol,
                         rtol=0 if exact else rtol, equal_nan=True)).sum()),
        "elements": a.numel(),
    }


def paired_scan(matrix):
    best = matrix[0]
    first = torch.zeros_like(best, dtype=torch.int64)
    for index, row in enumerate(matrix.unbind(0)[1:], start=1):
        take = (row > best) | (torch.isnan(row) & ~torch.isnan(best))
        best = torch.where(take, row, best)
        first = torch.where(take, index, first)
    return best, first


def run(device, module, label, card, dtypes, selected, checkpoint):
    if module:
        importlib.import_module(module)
    dev = torch.device(device)
    if dev.type in ("cpu", "meta"):
        raise ValueError("A hardware accelerator is required")
    backend = getattr(torch, dev.type)
    backend.set_device(dev)
    torch.set_num_threads(1)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator(device="cpu").manual_seed(20261202)
    base = torch.randn(40, 4097, generator=generator)
    other = torch.randn(base.shape, generator=generator)
    left = torch.randn(256, 256, generator=generator) / 8
    right = torch.randn(256, 256, generator=generator) / 8
    report = dict(chip=label, physical_card=card, logical_device=str(dev),
                  reported_name=backend.get_device_name(dev), torch_version=str(torch.__version__),
                  utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), warmups=5,
                  samples_per_case=30, timing="host wall time including synchronization and output allocation",
                  reference="CPU float64 on inputs rounded to the case dtype", rows=[])
    def save():
        if checkpoint:
            from pathlib import Path
            path = Path(checkpoint)
            temp = path.with_suffix(".part")
            temp.write_text(json.dumps(report, ensure_ascii=False))
            temp.replace(path)

    save()
    for dtype, atol, rtol in [(torch.float32, 3e-5, 1e-4), (torch.float16, 2e-3, 5e-3),
                               (torch.bfloat16, 2e-2, 3e-2)]:
        dtype_name = str(dtype).split(".")[-1]
        if dtype_name not in dtypes:
            continue
        try:
            host = tuple(t.to(dtype) for t in (base, other, left, right))
            ref = tuple(t.double() for t in host)
            inputs = tuple(t.to(dev) for t in host)
            backend.synchronize()
        except Exception as exc:
            report["rows"].append(dict(dtype=dtype_name, op="input_setup", status="error", error=str(exc)[:400]))
            continue
        quant_dtype = torch.float16 if dtype != torch.float16 else torch.float32
        ops = [
            ("add", [0, 1], torch.add, False), ("mul", [0, 1], torch.mul, False),
            ("maximum", [0, 1], torch.maximum, True), ("relu", [0], torch.relu, True),
            ("row_sum", [0], lambda x: x.sum(dim=1), False),
            ("strided_max_index", [0], lambda x: torch.max(x, dim=0), True),
            ("softmax", [0], lambda x: torch.softmax(x, dim=1), False),
            ("mm", [2, 3], torch.mm, False),
            ("mm_then_relu", [2, 3], lambda x, y: torch.relu(torch.mm(x, y)), False),
            ("transpose_contiguous", [0], lambda x: x.t().contiguous(), True),
            ("cast_" + str(quant_dtype).split(".")[-1], [0], lambda x: x.to(quant_dtype), True),
        ]
        if selected and "paired_scan_max_index" in selected:
            ops.append(("paired_scan_max_index", [0], paired_scan, True))
        for name, slots, fn, exact in ops:
            if selected and name not in selected:
                continue
            report["active_case"] = [dtype_name, name]
            save()
            row = dict(dtype=dtype_name, op=name, shape=[list(host[i].shape) for i in slots],
                       atol=0 if exact else atol, rtol=0 if exact else rtol)
            try:
                args = tuple(inputs[i] for i in slots)
                target = torch.max(ref[0], dim=0) if name == "paired_scan_max_index" else fn(*(ref[i] for i in slots))
                for _ in range(5):
                    value = fn(*args)
                backend.synchronize()
                samples = []
                for _ in range(30):
                    start = time.perf_counter_ns()
                    value = fn(*args)
                    backend.synchronize()
                    samples.append((time.perf_counter_ns() - start) / 1000)
                outputs = value if isinstance(value, tuple) else (value,)
                targets = target if isinstance(target, tuple) else (target,)
                if len(outputs) != len(targets) or any(o.device != dev for o in outputs):
                    raise RuntimeError("Unexpected output count or device")
                expected = [quant_dtype if name.startswith("cast_") else dtype]
                if name in ("strided_max_index", "paired_scan_max_index"):
                    expected.append(torch.int64)
                if [o.dtype for o in outputs] != expected:
                    raise RuntimeError(f"Unexpected output dtype: {[o.dtype for o in outputs]}")
                accuracy = [compare(o, r, atol, rtol, exact) for o, r in zip(outputs, targets)]
                row.update(status="pass" if all(m["outside"] == 0 for m in accuracy) else "mismatch",
                           out_dtypes=[str(o.dtype) for o in outputs], accuracy=accuracy,
                           samples_us=samples, p50_us=statistics.median(samples),
                           p95_us=sorted(samples)[math.ceil(.95*len(samples))-1])
            except Exception as exc:
                row.update(status="error", error=str(exc)[:400])
            report["rows"].append(row)
        if selected and not {"max_index_edges", "paired_scan_edges"}.intersection(selected):
            continue
        report["active_case"] = [dtype_name, "max_index_edges"]
        save()
        edge = torch.tensor([[1., -float("inf"), -0., 4., float("nan")],
                             [1., -float("inf"), +0., float("nan"), 5.],
                             [0., -float("inf"), -0., float("nan"), float("nan")]], dtype=dtype)
        use_scan = selected and "paired_scan_edges" in selected
        row = dict(op="paired_scan_edges" if use_scan else "max_index_edges", dtype=dtype_name, shape=[list(edge.shape)])
        try:
            result = paired_scan(edge.to(dev)) if use_scan else torch.max(edge.to(dev), dim=0)
            if any(value.device != dev for value in result):
                raise RuntimeError("Unexpected output device")
            reference = torch.max(edge.double(), dim=0)
            checks = [compare(a, b, 0, 0, True) for a, b in zip(result, reference)]
            row.update(status="pass" if all(c["outside"] == c["zero_sign_differences"] == 0 for c in checks) else "mismatch",
                       accuracy=checks, reference_indices=reference.indices.tolist(),
                       actual_indices=result[1].cpu().tolist())
        except Exception as exc:
            row.update(status="error", error=str(exc)[:400])
        report["rows"].append(row)
    report.pop("active_case", None)
    save()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", required=True, help="Explicit accelerator and logical index, e.g. mlu:0")
    p.add_argument("--module", help="Framework device registration package if needed")
    p.add_argument("--chip", required=True)
    p.add_argument("--card", type=int, required=True, help="Physical index from the vendor inventory")
    p.add_argument("--dtypes", nargs="+", default=["float32", "float16", "bfloat16"])
    p.add_argument("--ops", nargs="+", help="Subset of operation names")
    p.add_argument("--checkpoint", help="Optional private per-run JSON path")
    args = p.parse_args()
    with torch.inference_mode():
        print(json.dumps(run(args.device, args.module, args.chip, args.card, args.dtypes, args.ops, args.checkpoint), ensure_ascii=False))
