"""FP32 row kernels for the guarded local scoring templates."""
import triton
import triton.language as tl


@triton.jit
def masked_pool_l2(X, Mask, Out, T: tl.constexpr, H: tl.constexpr, BH: tl.constexpr,
                   FLOOR: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    h = tl.arange(0, BH)
    total = tl.full((BH,), 0, tl.float32)
    count = tl.full((), 0, tl.float32)
    # KL3 supports a vector reduction along its innermost axis. Accumulate
    # contiguous embedding rows and reduce the hidden dimension only for L2.
    for t in range(T):
        w = tl.load(Mask + row*T + t).to(tl.float32)
        x = tl.load(X + (row*T + t)*H + h, mask=h < H, other=0)
        total += x * w
        count += w
    mean = tl.div_rn(total, tl.where(count < FLOOR, FLOOR, count))
    norm = tl.sqrt(tl.sum(tl.where(h < H, mean * mean, 0.), 0))
    tl.store(Out + row*H + h, tl.div_rn(mean, tl.where(norm < EPS, EPS, norm)), mask=h < H)


@triton.jit
def _sdnn_tile_reciprocal(d):
    # d is a positive normal FP32 denominator. Divide integer significands and
    # round the quotient to nearest/even before restoring its binary exponent.
    bits = d.to(tl.uint32, bitcast=True)
    mantissa = (bits & 0x7fffff) | 0x800000
    numerator = tl.full(d.shape, 1 << 47, tl.uint64)
    # An exact half tie would require 2**48 = (2*q+1)*mantissa with
    # 2*q+1 > 1 odd. Thus adding half the divisor implements nearest/even.
    q = (numerator + (mantissa >> 1).to(tl.uint64)) // mantissa.to(tl.uint64)
    rounded = ((252 - (bits >> 23)) << 23) + q.to(tl.uint32)
    return rounded.to(tl.float32, bitcast=True)


@triton.jit
def _sdnn_sigmoid_fp32(x, TILE: tl.constexpr = False):
    # The SDNN sigmoid LUT clamps normal tails and crosses the 0.5 threshold.
    # Form the reference denominator in FP32. Below -18, 1 + exp(x) rounds
    # to 1, so evaluating exp(x) directly avoids overflow in the denominator.
    tail = x < -18.
    z = tl.maximum(tl.where(tail, x, -x), -87.337)
    n = tl.floor(z * 1.4426950408889634 + 0.5)
    # Cody-Waite reduction with ln(2) split into an exact high part and a low part.
    r = (z - n * 0.693145751953125) - n * 1.428606765330187e-6
    p = 1. / 120. + r / 720.
    p = 1. / 24. + r * p
    p = 1. / 6. + r * p
    p = 1. + r * (1. + r * (0.5 + r * p))
    # Restore the FP32 exponent without flushing the smallest normal values.
    e = (p.to(tl.int32, bitcast=True) + (n.to(tl.int32) << 23)).to(tl.float32, bitcast=True)
    if TILE:
        inverse = _sdnn_tile_reciprocal(1. + e)
    else:
        inverse = tl.div_rn(1., 1. + e)
    result = tl.where(tail, e, inverse)
    # KL3 cluster flushes subnormal sigmoid outputs; this is the first FP32
    # logit below log(the smallest normal FP32).
    result = tl.where(x <= -87.3365478515625, 0., result)
    # KL3's exp instruction has a different FP32 rounding plateau around
    # sigmoid(0) than host libm. These inclusive endpoints were located by
    # bisecting adjacent float32 inputs against both P800 eager and cluster.
    # Keep the actual probability so every downstream consumer sees the tie.
    result = tl.where(x < -1.652591521406066e-7, tl.minimum(result, 0.4999999403953552),
                      tl.where(x <= 1.0328697186423597e-7, 0.5, result))
    return tl.where(x != x, x, result)


@triton.jit
def standardized_linear_sigmoid(X, Mean, Scale, Weight, Bias, Out, K: tl.constexpr, N: tl.constexpr,
                                BK: tl.constexpr, BN: tl.constexpr, SDNN: tl.constexpr = False):
    row = tl.program_id(0)
    k = tl.arange(0, BK)
    n = tl.arange(0, BN)
    x = tl.load(X + row*K + k, mask=k < K, other=0)
    center = tl.load(Mean + k, mask=k < K, other=0)
    scale = tl.load(Scale + k, mask=k < K, other=0)
    features = (x - center) * scale
    w = tl.load(Weight + n[:, None]*K + k[None, :], mask=(n[:, None] < N) & (k[None, :] < K), other=0)
    bias = tl.load(Bias + n, mask=n < N, other=0)
    logits = tl.sum(w * features[None, :], 1) + bias
    if SDNN:
        # The KL3 SDNN reducer produces an RC-encoded vector. Keeping a row
        # dimension lets the FP32 epilogue consume that layout in the same image.
        probability = tl.reshape(_sdnn_sigmoid_fp32(tl.reshape(logits, (1, BN))), (BN,))
    else:
        probability = tl.sigmoid(logits)
    tl.store(Out + row*N + n, probability, mask=n < N)


@triton.jit
def standardized_mma_probability_labels(X, Mean, Scale, Weight, Bias, Probability, Label,
                                        B: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                                        BK: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    k = tl.arange(0, BK)
    n = tl.arange(0, BN)
    x = tl.load(X + row[:, None] * K + k[None, :], (row[:, None] < B) & (k[None, :] < K), other=0.)
    center = tl.load(Mean + k, k < K, other=0.)
    scale = tl.load(Scale + k, k < K, other=0.)
    features = (x - center[None, :]) * scale[None, :]
    weight = tl.load(Weight + k[:, None] + n[None, :] * K, (k[:, None] < K) & (n[None, :] < N), other=0.)
    bias = tl.load(Bias + n, n < N, other=0.)
    logits = tl.dot(features, weight, input_precision='ieee', out_dtype=tl.float32) + bias[None, :]
    prob = _sdnn_sigmoid_fp32(logits, TILE=True)
    offsets = row[:, None] * N + n[None, :]
    live = (row[:, None] < B) & (n[None, :] < N)
    tl.store(Probability + offsets, prob, live)
    tl.store(Label + offsets, (prob >= 0.5).to(tl.uint8), live)
