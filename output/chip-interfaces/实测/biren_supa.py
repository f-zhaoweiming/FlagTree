"""SUPA 1.12 runtime + suBLAS FP32. Run with the SDK libraries on LD_LIBRARY_PATH."""
import argparse
import ctypes as C
import datetime
import json
import math
import random
import statistics
import struct
import time
from contextlib import ExitStack


def run(card):
    rt = C.CDLL("libsupa-runtime.so")
    blas = C.CDLL("libsublas.so")
    p, i, z = C.c_void_p, C.c_int, C.c_size_t
    signatures = {
        "suSetDevice": [i], "suGetDevice": [C.POINTER(i)], "suDeviceSynchronize": [], "suMallocDevice": [C.POINTER(p), z],
        "suFree": [p], "suMemcpy": [p, p, z, i], "sublasCreate": [C.POINTER(p)], "sublasDestroy": [p],
        "sublasSaxpy": [p, i, p, p, i, p, i], "sublasSscal": [p, i, p, p, i],
        "sublasSdot": [p, i, p, i, p, i, p],
        "sublasSgemv": [p, i, i, i, p, p, i, p, i, p, p, i],
        "sublasLtMatmulDescCreate": [C.POINTER(p), i, i], "sublasLtMatmulDescDestroy": [p],
        "sublasLtMatrixLayoutCreate": [C.POINTER(p), i, C.c_uint64, C.c_uint64, C.c_int64],
        "sublasLtMatrixLayoutDestroy": [p], "sublasLtMatmulPreferenceCreate": [C.POINTER(p)],
        "sublasLtMatmulPreferenceDestroy": [p], "sublasLtMatmulAlgoGetHeuristic": [p,p,p,p,p,p,p,i,p,C.POINTER(i)],
        "sublasLtMatmul": [p,p,p,p,p,p,p,p,p,p,p,p,p,p,z,p],
        "sublasGemmEx": [p, i, i, i, i, i, p, p, i, i, p, i, i, p, p, i, i, i, i],
        "sublasSgemm": [p, i, i, i, i, i, p, p, i, p, i, p, p, i],
    }
    functions = {}
    for name, sig in signatures.items():
        f = getattr(blas if name.startswith("sublas") else rt, name)
        f.argtypes, f.restype = sig, i
        functions[name] = f

    def call(name, *args):
        rc = functions[name](*args)
        if rc:
            raise RuntimeError(f"{name} status {rc}")

    call("suSetDevice", card)
    selected = i(-1)
    call("suGetDevice", C.byref(selected))
    assert selected.value == card
    rng = random.Random(20261202)
    def values(n):
        return (C.c_float * n)(*(rng.uniform(-0.125, 0.125) for _ in range(n)))

    rows = []
    with ExitStack() as scope:
        def alloc(n):
            buf = p()
            call("suMallocDevice", C.byref(buf), n)
            scope.callback(call, "suFree", buf)
            return buf

        handle = p()
        call("sublasCreate", C.byref(handle))
        scope.callback(call, "sublasDestroy", handle)
        m = n = k = 256
        count = m * n
        a, b, vec = values(count), values(count), values(n)
        host_out = (C.c_float * count)()
        da, db, dc, dv = (alloc(C.sizeof(t)) for t in (a, b, a, vec))
        for dst, src in [(da, a), (db, b), (dv, vec)]:
            call("suMemcpy", dst, src, C.sizeof(src), 1)
        one, zero = C.pointer(C.c_float(1.0)), C.pointer(C.c_float(0.0))
        coef = C.pointer(C.c_float(0.375))
        scalar = C.c_float()
        def read(buf, length):
            call("suMemcpy", host_out, buf, length*4, 2)
            call("suDeviceSynchronize")
            return list(host_out[:length])

        def measure(name, shape, action, result, reference, reset=None, exact=False, dtype="float32", tolerances=(3e-5, 1e-4)):
            row = dict(op=name, shape=shape, dtype=dtype)
            try:
                samples = []
                for j in range(35):
                    if reset:
                        reset()
                    call("suDeviceSynchronize")
                    t = time.perf_counter_ns()
                    action()
                    call("suDeviceSynchronize")
                    if j >= 5:
                        samples.append((time.perf_counter_ns()-t)/1000)
                observed = result()
                assert len(observed) == len(reference)
                diff = [abs(actual-target) for actual,target in zip(observed,reference)]
                atol, rtol = (0, 0) if exact else tolerances
                outside = sum(not math.isclose(actual, target, abs_tol=atol, rel_tol=rtol)
                              for actual, target in zip(observed, reference))
                row.update(status="pass" if not outside else "mismatch", atol=atol, rtol=rtol,
                           outside=outside, elements=len(diff), max_abs=max(diff),
                           rmse=math.sqrt(math.fsum(e*e for e in diff)/len(diff)),
                           samples_us=samples, p50_us=statistics.median(samples),
                           p95_us=sorted(samples)[math.ceil(.95*len(samples))-1])
            except Exception as exc:
                row.update(status="error", error=str(exc))
            rows.append(row)

        for label, dst, src, kind, ref, undo in [
            ("H2D", dc, a, 1, a, lambda: call("suMemcpy", dc, db, C.sizeof(b), 3)),
            ("D2H", host_out, db, 2, b, lambda: C.memmove(host_out, a, C.sizeof(a))),
            ("D2D", dc, db, 3, b, lambda: call("suMemcpy", dc, da, C.sizeof(a), 3)),
        ]:
            measure("suMemcpy_" + label, [count], lambda: call("suMemcpy",dst,src,C.sizeof(a),kind),
                    (lambda: list(host_out)) if kind==2 else lambda: read(dc,count), ref, undo, exact=True)
        reset_b = lambda: call("suMemcpy", dc, db, C.sizeof(b), 3)
        measure("sublasSaxpy", [count], lambda: call("sublasSaxpy",handle,count,coef,da,1,dc,1),
                lambda: read(dc,count), [0.375*x+y for x,y in zip(a,b)], reset_b)
        measure("sublasSscal", [count], lambda: call("sublasSscal",handle,count,coef,dc,1),
                lambda: read(dc,count), [0.375*y for y in b], reset_b)
        measure("sublasSdot", [count], lambda: call("sublasSdot",handle,count,da,1,db,1,C.byref(scalar)),
                lambda: [scalar.value], [math.fsum(x*y for x,y in zip(a,b))])
        measure("sublasSgemv", [m,n], lambda: call("sublasSgemv",handle,0,m,n,one,da,m,dv,1,zero,dc,1),
                lambda: read(dc,m), [math.fsum(a[j*m+row]*vec[j] for j in range(n)) for row in range(m)])
        columns = [list(b[col*k:(col+1)*k]) for col in range(n)]
        matrix_rows = [a[row::m] for row in range(m)]
        reference = [math.fsum(x*y for x,y in zip(ar,bc)) for bc in columns for ar in matrix_rows]
        measure("sublasSgemm", [m,n,k], lambda: call("sublasSgemm",handle,0,0,m,n,k,one,da,m,db,k,zero,dc,m),
                lambda: read(dc,count), reference)
        def encode(value, dtype):
            if dtype == "float16":
                return int.from_bytes(struct.pack("<e", value), "little")
            word = int.from_bytes(struct.pack("<f", value), "little")
            return (word + 0x7fff + ((word >> 16) & 1)) >> 16

        def decode(bits, dtype):
            if dtype == "float16":
                return struct.unpack("<e", bits.to_bytes(2, "little"))[0]
            return struct.unpack("<f", (bits << 16).to_bytes(4, "little"))[0]

        for dtype, datatype, tolerances in [("float16", 2, (2e-3, 5e-3)), ("bfloat16", 14, (2e-2, 3e-2))]:
            aw, bw = [(C.c_uint16*count)(*(encode(x, dtype) for x in matrix)) for matrix in (a, b)]
            qa, qb = [[decode(x, dtype) for x in words] for words in (aw, bw)]
            call("suMemcpy", da, aw, C.sizeof(aw), 1)
            call("suMemcpy", db, bw, C.sizeof(bw), 1)
            half_out = (C.c_uint16*count)()
            def read_half():
                call("suMemcpy", half_out, dc, C.sizeof(half_out), 2)
                call("suDeviceSynchronize")
                return [decode(bits, dtype) for bits in half_out]
            columns = [qb[col*k:(col+1)*k] for col in range(n)]
            matrix_rows = [qa[row::m] for row in range(m)]
            reference = [math.fsum(x*y for x,y in zip(ar,bc)) for bc in columns for ar in matrix_rows]
            measure("sublasGemmEx", [m,n,k],
                    lambda: call("sublasGemmEx",handle,0,0,m,n,k,one,da,datatype,m,db,datatype,k,zero,dc,datatype,m,68,-1),
                    read_half, reference, dtype=dtype, tolerances=tolerances)
            if dtype == "bfloat16":
                class Heuristic(C.Structure):
                    _fields_ = [("algo", C.c_int64 * 15), ("workspace", C.c_size_t), ("mem_arch", i),
                                ("status", i), ("waves", C.c_float), ("reserved", i * 4)]
                try:
                    def descriptor(kind, *args):
                        obj = p()
                        call(kind+"Create", C.byref(obj), *args)
                        scope.callback(call, kind+"Destroy", obj)
                        return obj
                    desc = descriptor("sublasLtMatmulDesc", 68, 0)
                    layout = descriptor("sublasLtMatrixLayout", datatype, m, n, m)
                    pref = descriptor("sublasLtMatmulPreference")
                    choice, found = Heuristic(), i()
                    call("sublasLtMatmulAlgoGetHeuristic", handle, desc, layout, layout, layout, layout,
                         pref, 1, C.byref(choice), C.byref(found))
                    if found.value != 1 or choice.status:
                        raise RuntimeError(f"heuristic count={found.value}, status={choice.status}")
                    if choice.workspace > 0:
                        raise RuntimeError(f"heuristic requires {choice.workspace} bytes, memory arch={choice.mem_arch}")
                    measure("sublasLtMatmul", [m,n,k], lambda: call("sublasLtMatmul",handle,desc,one,da,layout,db,layout,
                            zero,dc,layout,dc,layout,C.byref(choice),None,0,None),
                            read_half, reference, dtype=dtype, tolerances=tolerances)
                except RuntimeError as exc:
                    rows.append(dict(op="sublasLtMatmul", shape=[m,n,k], dtype=dtype, status="error", error=str(exc)))
    return dict(chip="Biren166M", driver="1.12.0", runtime="SUPA 1.12",
                physical_card=card, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                warmups=5, samples_per_case=30, reference="float64 on stored FP32 inputs; column-major",
                timing="host wall time including ctypes dispatch and suDeviceSynchronize; resets excluded",
                rows=rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("card",type=int)
    print(json.dumps(run(parser.parse_args().card), indent=2))
