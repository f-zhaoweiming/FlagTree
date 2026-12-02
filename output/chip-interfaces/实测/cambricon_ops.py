"""CNRT and CNNL microbenchmarks. Supply the PCI address reported by cnmon."""
import array
import argparse
import ctypes as C
import datetime
import json
import math
import os
import random
import socket
import statistics
import struct
import time
from contextlib import ExitStack


def pack(values, dtype):
    if dtype == "float32":
        return array.array("f", values).tobytes()
    if dtype == "float16":
        return b"".join(struct.pack("<e", x) for x in values)
    words = (struct.unpack("<I", struct.pack("<f", x))[0] for x in values)
    return array.array("H", ((w + 0x7fff + ((w >> 16) & 1)) >> 16 for w in words)).tobytes()


def unpack(buf, dtype):
    if dtype == "float32":
        return list(array.array("f", buf))
    if dtype == "float16":
        return [t[0] for t in struct.iter_unpack("<e", buf)]
    return [struct.unpack("<f", struct.pack("<I", w << 16))[0] for w in array.array("H", buf)]


def run(pci, physical_card, gemm_only=False, basic_only=False):
    ptr, integer, size = C.c_void_p, C.c_int, C.c_size_t
    pp = C.POINTER(ptr)
    rt = C.CDLL("libcnrt.so", mode=C.RTLD_GLOBAL)
    nn = C.CDLL("libcnnl.so")
    prototypes = {
        "cnrtGetDeviceCount": [C.POINTER(C.c_uint)],
        "cnrtDeviceGetByPCIBusId": [C.POINTER(integer), C.c_char_p],
        "cnrtDeviceGetPCIBusId": [C.c_char_p, integer, integer],
        "cnrtSetDevice": [integer], "cnrtMalloc": [pp, size], "cnrtFree": [ptr],
        "cnrtMemcpy": [ptr, ptr, size, integer], "cnrtQueueCreate": [pp],
        "cnrtDeviceGetQueuePriorityRange": [C.POINTER(integer), C.POINTER(integer)],
        "cnrtQueueCreateWithPriority": [pp, C.c_uint, integer], "cnrtQueueDestroy": [ptr], "cnrtQueueSync": [ptr], "cnnlCreate": [pp],
        "cnnlDestroy": [ptr], "cnnlSetQueue": [ptr, ptr],
        "cnnlCreateTensorDescriptor": [pp], "cnnlDestroyTensorDescriptor": [ptr],
        "cnnlSetTensorDescriptor": [ptr, integer, integer, integer, C.POINTER(integer)],
        "cnnlGetSoftmaxForwardWorkspaceSize": [ptr, ptr, ptr, integer, integer, C.POINTER(size)],
        "cnnlCreateMatMulDescriptor": [pp], "cnnlDestroyMatMulDescriptor": [ptr],
        "cnnlCreateMatMulAlgo": [pp], "cnnlDestroyMatMulAlgo": [ptr],
        "cnnlCreateMatMulHeuristicResult": [pp], "cnnlDestroyMatMulHeuristicResult": [ptr],
        "cnnlSetMatMulDescAttr": [ptr, integer, ptr, size],
        "cnnlGetMatMulAlgoHeuristic": [ptr,ptr,ptr,ptr,ptr,ptr,ptr,integer,pp,C.POINTER(integer)],
        "cnnlGetMatMulHeuristicResult": [ptr,ptr,C.POINTER(size)],
        "cnnlMatMul_v2": [ptr]*12+[size,ptr,ptr],
        "cnnlSoftmaxForward_v2": [ptr, integer, integer, ptr, ptr, ptr, ptr, ptr, size, ptr, ptr],
    }
    for name in ("cnnlAbs","cnnlNegTensor","cnnlReciprocal","cnnlSquare"):
        prototypes[name] = [ptr]*5
    functions = {}
    for name, sig in prototypes.items():
        fn = getattr(nn if name.startswith("cnnl") else rt, name)
        fn.argtypes, fn.restype = sig, integer
        functions[name] = fn

    def call(name, *args):
        rc = functions[name](*args)
        if rc:
            raise RuntimeError(f"{name} returned {rc}")

    def version(lib, fname, has_status):
        fields = [integer() for _ in range(3)]
        fn = getattr(lib, fname)
        fn.argtypes, fn.restype = [C.POINTER(integer)]*3, integer if has_status else None
        status = fn(*(C.byref(v) for v in fields))
        if has_status and status:
            raise RuntimeError(f"{fname} returned {status}")
        return ".".join(str(v.value) for v in fields)

    reported = C.create_string_buffer(32)
    ordinal = integer(-1)
    def canonical(s):
        domain,bus,rest=s.lower().split(":")
        return (int(domain,16),int(bus,16),rest)
    try:
        call("cnrtDeviceGetByPCIBusId", C.byref(ordinal), pci.encode())
    except RuntimeError:
        num=C.c_uint()
        call("cnrtGetDeviceCount", C.byref(num))
        seen=[]
        for device in range(num.value):
            call("cnrtDeviceGetPCIBusId", reported, len(reported), device)
            seen.append(reported.value.decode())
            if canonical(seen[-1])==canonical(pci):
                ordinal.value=device
                break
        else:
            raise RuntimeError(f"Target PCI {pci} unavailable; visible PCI addresses: {seen}")
    call("cnrtSetDevice", ordinal)
    call("cnrtDeviceGetPCIBusId", reported, len(reported), ordinal)
    if canonical(reported.value.decode()) != canonical(pci):
        raise RuntimeError("Requested PCI address does not match the active card")

    shape = [40, 1, 4097]
    count = math.prod(shape)
    seed = random.Random(20261202)
    values = [(-1 if j % 3 else 1)*seed.uniform(.25, 2) for j in range(count)]
    rows = []
    with ExitStack() as scope:
        def construct(create, destroy, *args):
            obj = ptr()
            call(create, C.byref(obj), *args)
            scope.callback(call, destroy, obj)
            return obj
        least, greatest = integer(), integer()
        if gemm_only:
            call("cnrtDeviceGetQueuePriorityRange",C.byref(least),C.byref(greatest))
            queue = construct("cnrtQueueCreateWithPriority","cnrtQueueDestroy",0,least)
        else:
            queue = construct("cnrtQueueCreate", "cnrtQueueDestroy")
        handle = construct("cnnlCreate", "cnnlDestroy")
        call("cnnlSetQueue", handle, queue)
        def measure(name, dtype, nbytes, work, validate, reset=None, case_shape=None):
            row = dict(op=name, dtype=dtype, shape=case_shape or shape, payload_bytes=nbytes)
            try:
                samples = []
                for j in range(35):
                    if reset:
                        reset()
                    call("cnrtQueueSync", queue)
                    start = time.perf_counter_ns()
                    work()
                    call("cnrtQueueSync", queue)
                    if j >= 5:
                        samples.append((time.perf_counter_ns()-start)/1000)
                metrics = validate()
                row.update(metrics)
                row.update(status="pass" if metrics["outside"] == 0 else "mismatch",
                           p50_us=statistics.median(samples),p95_us=sorted(samples)[28],samples_us=samples)
            except Exception as exc:
                row.update(status="error",error=str(exc))
            rows.append(row)

        for dtype, enum, atol, rtol in [("float32",2,3e-5,1e-4),("float16",1,.002,.005),("bfloat16",17,.02,.03)]:
            raw = pack(values, dtype)
            source = unpack(raw, dtype)
            buf = C.create_string_buffer(raw, len(raw))
            dest = C.create_string_buffer(len(raw))
            poison = C.create_string_buffer(bytes(x ^ 255 for x in raw), len(raw))
            desc = construct("cnnlCreateTensorDescriptor","cnnlDestroyTensorDescriptor")
            call("cnnlSetTensorDescriptor",desc,4,enum,len(shape),(integer*3)(*shape))
            x = construct("cnrtMalloc","cnrtFree",len(raw))
            y = construct("cnrtMalloc","cnrtFree",len(raw))
            call("cnrtMemcpy",x,buf,len(raw),0)

            def read_device():
                call("cnrtMemcpy",dest,y,len(raw),2)
                return dest.raw
            def bytes_check(data):
                equal = data == raw
                return dict(bytes_equal=equal,outside=0 if equal else sum(a!=b for a,b in zip(raw,data)),unit="bytes")
            if not gemm_only:
                for direction, dst, src, kind in [("H2D",y,buf,0),("D2H",dest,x,2),("D2D",y,x,1)]:
                    def reset():
                        if kind == 2:
                            C.memmove(dest,poison,len(raw))
                        else:
                            call("cnrtMemcpy",y,poison,len(raw),0)
                    measure("cnrtMemcpy_"+direction,dtype,len(raw),lambda:call("cnrtMemcpy",dst,src,len(raw),kind),
                            lambda:bytes_check(dest.raw if kind==2 else read_device()),reset)
                for name, op in [("cnnlAbs",abs),("cnnlNegTensor",lambda z:-z),("cnnlReciprocal",lambda z:1.0/z),
                                 ("cnnlSquare",lambda z:z*z),("cnnlSoftmaxForward_v2",None)]:
                    if op is None:
                        ref=[]
                        for off in range(0,count,shape[-1]):
                            line=source[off:off+shape[-1]]
                            mx=max(line); exps=[math.exp(v-mx) for v in line]; denom=math.fsum(exps)
                            ref.extend(v/denom for v in exps)
                        workspace=size()
                        try:
                            call("cnnlGetSoftmaxForwardWorkspaceSize",handle,desc,desc,1,2,C.byref(workspace))
                            ws=construct("cnrtMalloc","cnrtFree",workspace.value) if workspace.value else None
                        except RuntimeError as exc:
                            rows.append(dict(op=name,dtype=dtype,status="error",error=str(exc),shape=shape))
                            continue
                        work=lambda:call(name,handle,1,2,None,desc,x,None,desc,workspace.value,ws,y)
                    else:
                        ref=[op(z) for z in source]
                        work=lambda:call(name,handle,desc,x,desc,y)
                    abs_tol,rel_tol=(0,0) if name in ("cnnlAbs","cnnlNegTensor") else (atol,rtol)
                    def validate():
                        observed=unpack(read_device(),dtype)
                        errors=[abs(a-b) for a,b in zip(observed,ref)]
                        return dict(elements=len(observed), max_abs=max(errors),
                                    rmse=math.sqrt(math.fsum(e*e for e in errors)/len(errors)),
                                    outside=sum(not abs(a-b)<=abs_tol+rel_tol*abs(b) for a,b in zip(observed,ref)),
                                    atol=abs_tol,rtol=rel_tol)
                    measure(name,dtype,len(raw),work,validate)
            if basic_only:
                continue
            side=256
            matrix_shape=[side,side,side]
            try:
                layout=construct("cnnlCreateTensorDescriptor","cnnlDestroyTensorDescriptor")
                call("cnnlSetTensorDescriptor",layout,4,enum,2,(integer*2)(side,side))
                mat=construct("cnnlCreateMatMulDescriptor","cnnlDestroyMatMulDescriptor")
                fp32=integer(2); no_tf32=integer(0)
                call("cnnlSetMatMulDescAttr",mat,0,C.byref(fp32),C.sizeof(fp32))
                call("cnnlSetMatMulDescAttr",mat,10,C.byref(no_tf32),C.sizeof(no_tf32))
                algo=construct("cnnlCreateMatMulAlgo","cnnlDestroyMatMulAlgo")
                candidate=construct("cnnlCreateMatMulHeuristicResult","cnnlDestroyMatMulHeuristicResult")
                found=integer()
                call("cnnlGetMatMulAlgoHeuristic",handle,mat,layout,layout,layout,layout,None,1,
                     (ptr*1)(candidate),C.byref(found))
                if found.value!=1:raise RuntimeError(f"Found {found.value} candidate algorithms")
                scratch=size()
                call("cnnlGetMatMulHeuristicResult",candidate,algo,C.byref(scratch))
                if scratch.value>16*1024**2:raise RuntimeError("Workspace exceeds 16 MiB microbenchmark limit")
                temp=construct("cnrtMalloc","cnrtFree",scratch.value) if scratch.value else None
                g=random.Random(12022026)
                a,b=[pack([g.uniform(-.125,.125) for _ in range(side*side)],dtype) for _ in range(2)]
                av,bv=unpack(a,dtype),unpack(b,dtype)
                cols=[bv[j::side] for j in range(side)]
                reference=[math.fsum(v*w for v,w in zip(av[i:i+side],col))
                           for i in range(0,len(av),side) for col in cols]
                abuf,bbuf=C.create_string_buffer(a,len(a)),C.create_string_buffer(b,len(b))
                output=C.create_string_buffer(len(b)); zeroes=C.create_string_buffer(len(b))
                result=construct("cnrtMalloc","cnrtFree",len(b))
                call("cnrtMemcpy",x,abuf,len(a),0);call("cnrtMemcpy",y,bbuf,len(b),0)
                call("cnrtMemcpy",result,zeroes,len(b),0)
                alpha=C.c_float(1);beta=C.c_float(0)
                def gemm():
                    call("cnnlMatMul_v2",handle,mat,algo,C.byref(alpha),layout,x,layout,y,C.byref(beta),
                         layout,result,temp,scratch.value,layout,result)
                def verify_mm():
                    call("cnrtMemcpy",output,result,len(b),2)
                    actual=unpack(output.raw,dtype)
                    err=[abs(v-w) for v,w in zip(actual,reference)]
                    return dict(max_abs=max(err),rmse=math.sqrt(math.fsum(e*e for e in err)/len(err)),
                                outside=sum(not e<=atol+rtol*abs(v) for e,v in zip(err,reference)),
                                elements=len(err),atol=atol,rtol=rtol,accumulation="float32",allow_tf32=False,
                                workspace_bytes=scratch.value)
                measure("cnnlMatMul_v2",dtype,len(a),gemm,verify_mm,case_shape=matrix_shape)
            except RuntimeError as exc:
                rows.append(dict(op="cnnlMatMul_v2",dtype=dtype,shape=matrix_shape,status="error",error=str(exc)))
    return dict(chip="MLU590-M9",host=socket.gethostname(),physical_card=physical_card,
                pci_address=reported.value.decode(),logical_device=ordinal.value,
                queue_priority=least.value if gemm_only else "default",
                cnrt_version=version(rt,"cnrtGetLibVersion",True),cnnl_version=version(nn,"cnnlGetLibVersion",False),
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),warmups=5,samples_per_case=30,
                timing="host wall time including ctypes API and queue synchronization; host memory pageable",
                reference="float64 using quantized input values; H2D/D2H/D2D checked byte-for-byte",rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("pci")
    p.add_argument("physical_card",type=int)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--gemm-only",action="store_true",help="Only 256^3 matrix multiplication, lowest queue priority")
    mode.add_argument("--basic-only",action="store_true",help="Only the 24 copy and elementwise/softmax cases")
    a=p.parse_args()
    print(json.dumps(run(a.pci,a.physical_card,a.gemm_only,a.basic_only),indent=2,allow_nan=False))
