"""Run with the installed P800 libxpurt directory on LD_LIBRARY_PATH."""
import argparse
import ctypes as C
import hashlib
import json
import math
import statistics
import time


def run(card):
    lib = C.CDLL("libxpurt.so")
    ptr, size = C.c_void_p, C.c_uint64
    signatures = {
        "xpu_set_device": [C.c_int], "xpu_malloc": [C.POINTER(ptr), size, C.c_int],
        "xpu_free": [ptr], "xpu_memcpy": [ptr, ptr, size, C.c_int], "xpu_wait": [ptr],
    }
    for name, signature in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = signature, C.c_int

    def call(fn, *args):
        status = fn(*args)
        if status:
            raise RuntimeError(f"{fn.__name__} returned {status}")

    call(lib.xpu_set_device, card)
    report = {"layer": "XRE", "physical_card": card, "warmups": 5, "repetitions": 30,
              "timing": "host wall time per copy plus xpu_wait(NULL), pageable host memory",
              "rows": []}
    for n in [4096, 1048576, 8388608]:
        payload = hashlib.shake_256(f"kunlun-{n}".encode()).digest(n)
        host = C.create_string_buffer(payload, n)
        output = C.create_string_buffer(n)
        opposite = C.create_string_buffer(bytes(x ^ 255 for x in payload), n)
        allocated = []
        try:
            for _ in range(2):
                dev = ptr()
                call(lib.xpu_malloc, C.byref(dev), n, 0)
                allocated.append(dev)
            a, b = allocated
            call(lib.xpu_memcpy, a, host, n, 1)
            for label, dst, src, direction in [
                ("H2D", a, host, 1), ("D2H", output, a, 0), ("D2D", b, a, 2)
            ]:
                if direction == 0:
                    C.memmove(output, opposite, n)
                else:
                    call(lib.xpu_memcpy, dst, opposite, n, 1)
                call(lib.xpu_wait, None)
                samples = []
                for k in range(35):
                    t0 = time.perf_counter_ns()
                    call(lib.xpu_memcpy, dst, src, n, direction)
                    call(lib.xpu_wait, None)
                    if k >= 5:
                        samples.append((time.perf_counter_ns() - t0) / 1000)
                if direction != 0:
                    call(lib.xpu_memcpy, output, dst, n, 0)
                    call(lib.xpu_wait, None)
                ok = output.raw == payload
                median = statistics.median(samples)
                report["rows"].append(dict(op=label, bytes=n, bytes_equal=ok,
                    input_sha256=hashlib.sha256(payload).hexdigest(),
                    output_sha256=hashlib.sha256(output.raw).hexdigest(), p50_us=median,
                    p95_us=sorted(samples)[math.ceil(.95*len(samples))-1],
                    payload_GB_s=n/(median*1000), samples_us=samples))
                if not ok:
                    raise ValueError(f"{label}: byte verification failed")
        finally:
            for dev in reversed(allocated):
                call(lib.xpu_free, dev)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("card", type=int)
    print(json.dumps(run(p.parse_args().card), indent=2))
