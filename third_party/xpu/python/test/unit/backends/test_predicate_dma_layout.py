"""OffsetAnalysis must distinguish a predicate DMA from a strided bulk copy."""
import pytest

lib = pytest.importorskip("triton._C.libtriton")
pytestmark = pytest.mark.skipif(not hasattr(lib, "xpu"), reason="XPU build required")


@pytest.mark.parametrize("predicated, expected_stride", [(True, 1), (False, 12)])
def test_local_stride_after_offset_analysis(tmp_path, predicated, expected_stride):
    # Pin the source stride so the test isolates propagation to the LM users.
    gm = "tensor<16x!tt.ptr<f32>, #cluster>"
    lm = "tensor<16x!tt.ptr<f32, 0>, #cluster>"
    fp32 = "tensor<16xf32, #cluster>"
    mask = "tensor<16xi1, #cluster>"
    operands = "%src, %mask" if predicated else "%src"
    types = f"{gm}, {mask}" if predicated else gm
    source = f"""
#cluster = #triton_xpu.cluster<{{sizePerCore = [16], coresPerGroup = [1], groupsPerCluster = [1], order = [0]}}>
module {{
  tt.func @copy(%base: !tt.ptr<f32>, %mask: {mask}) {{
    %src = tt.splat %base : !tt.ptr<f32> -> {gm}
    %ptr = "triton_xpu.gm2lm"({operands}) <{{
      SVOpt = false, atomicSim = false, cache = false, fixedStride = 12 : si32,
      handwrittenOffsetState = true, lrie = -1 : si32, offsetState = -1 : si32,
      operandSegmentSizes = array<i32: 1, {int(predicated)}, 0, 0>,
      rowLen = -1 : si64, rowStride = -1 : si64, syncMode = 1 : i32, tensorColSize = -1 : si32
    }}> : ({types}) -> {lm}
    %v = "triton_xpu.load"(%ptr) <{{
      SVOpt = false, bf16Tofp32Unordered = false, isDiscrete = false,
      operandSegmentSizes = array<i32: 1, 0, 0, 0>, stride = 1 : si32,
      syncMode = 1 : i32, tensorColSize = -1 : si32
    }}> : ({lm}) -> {fp32}
    tt.return
  }}
}}
"""
    path = tmp_path / "dma.mlir"
    path.write_text(source)
    ctx = lib.ir.context()
    lib.ir.load_dialects(ctx)
    lib.xpu.load_dialects(ctx)
    mod = lib.ir.parse_mlir_module(str(path), ctx)
    pm = lib.ir.pass_manager(ctx)
    lib.xpu.passes.ttxpuir.add_tritonxpu_offset_state_pass(pm, False, 512, False)
    pm.run(mod, "test")
    ir = str(mod).splitlines()
    transfer, = (line for line in ir if '"triton_xpu.gm2lm"' in line)
    load, = (line for line in ir if '"triton_xpu.load"' in line)
    assert f"fixedStride = {expected_stride} : si32" in transfer
    assert f"stride = {expected_stride} : si32" in load


@pytest.mark.parametrize("mask_zero", [False, True])
@pytest.mark.parametrize("has_mask", [False, True])
def test_kl3_tensor_predicate_survives_transfer_creation(tmp_path, mask_zero, has_mask):
    encoding = "#triton_xpu.cluster<{sizePerCore = [16], coresPerGroup = [1], groupsPerCluster = [1], order = [0]}>"
    ptr = "tensor<16x!tt.ptr<f32>, #cluster>"
    pred = "tensor<16xi1, #cluster>"
    val = "tensor<16xf32, #cluster>"
    args = "%src, %pred, %fill" if has_mask else "%src"
    types = f"{ptr}, {pred}, {val}" if has_mask else ptr
    source = f"""
#cluster = {encoding}
module {{
  tt.func @gather(%src: {ptr}, %pred: {pred}, %fill: {val}) -> {val} {{
    %result = "triton_xpu.load"({args}) <{{
        SVOpt = false, bf16Tofp32Unordered = false, isDiscrete = false,
        operandSegmentSizes = array<i32: 1, {int(has_mask)}, {int(has_mask)}, 0>,
        stride = 1 : si32, syncMode = 1 : i32, tensorColSize = -1 : si32
    }}> : ({types}) -> {val}
    tt.return %result : {val}
  }}
}}
"""
    path = tmp_path / "input.mlir"
    path.write_text(source)
    ctx = lib.ir.context()
    lib.ir.load_dialects(ctx)
    lib.xpu.load_dialects(ctx)
    mod = lib.ir.parse_mlir_module(str(path), ctx)
    pm = lib.ir.pass_manager(ctx)
    lib.xpu.passes.ttxpuir.add_tritonxpu_gm2lm_pass(pm, 3, False, False, mask_zero)
    pm.run(mod, "test")
    transfer, = (l for l in str(mod).splitlines() if '"triton_xpu.gm2lm' in l)
    load, = (l for l in str(mod).splitlines() if '"triton_xpu.load"' in l)
    expected = "gm2lm_mask" if mask_zero and not has_mask else "gm2lm"
    assert f'"triton_xpu.{expected}"' in transfer
    if has_mask:
        assert "array<i32: 1, 1, 1, 0>" in transfer and "array<i32: 1, 1, 1, 0>" in load
