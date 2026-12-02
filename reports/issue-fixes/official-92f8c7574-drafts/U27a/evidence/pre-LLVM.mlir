// -----// IR Dump Before ConvertTritonXPUToLLVM (convert-triton-xpu-to-llvm) ('builtin.module' operation) //----- //
#cluster = #triton_xpu.cluster<{sizePerCore = [1], coresPerGroup = [1], groupsPerCluster = [64], order = [0]}>
#cluster1 = #triton_xpu.cluster<{sizePerCore = [1, 8], coresPerGroup = [1, 1], groupsPerCluster = [64, 1], order = [0, 1]}>
#cluster2 = #triton_xpu.cluster<{sizePerCore = [1, 1], coresPerGroup = [1, 1], groupsPerCluster = [64, 1], order = [0, 1]}>
#cluster3 = #triton_xpu.cluster<{sizePerCore = [8], coresPerGroup = [1], groupsPerCluster = [1], order = [0]}>
#loc = loc("<run>/cases/U27a/case.py":9:0)
#loc1 = loc(unknown)
#loc2 = loc("<run>/cases/U27a/case.py":10:25)
#loc9 = loc("<run>/cases/U27a/case.py":17:31)
#loc10 = loc("<run>/rt-ir/triton/language/standard.py":129:31)
#loc11 = loc("<run>/cases/U27a/case.py":16:24)
#loc14 = loc("<run>/cases/U27a/case.py":24:37)
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 1], [1, 1], [1, 0]]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1], [1], [0]]}>
#smem = #ttg.shared_memory
#loc19 = loc("ad"(#loc))
#loc20 = loc("od"(#loc))
#loc21 = loc("N"(#loc))
#loc22 = loc("row"(#loc2))
#loc29 = loc("acc"(#loc9))
#loc30 = loc("acc"(#loc11))
#loc32 = loc("acc"(#loc14))
#loc34 = loc(callsite(#loc10 at #loc30))
#loc36 = loc(callsite(#loc1 at #loc32))
module attributes {triton_xpu.target = "xpu:3", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 64 : i32, ttg.shared = 16960 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @row_sum(%ad: !tt.tensordesc<tensor<64x8xf32>> loc("ad"(#loc)), %ad_0: i32 loc("ad"(#loc)), %ad_1: i32 loc("ad"(#loc)), %ad_2: i64 loc("ad"(#loc)), %ad_3: i64 loc("ad"(#loc)), %od: !tt.tensordesc<tensor<64xf32>> loc("od"(#loc)), %od_4: i32 loc("od"(#loc)), %od_5: i64 loc("od"(#loc)), %N: i32 {tt.divisibility = 16 : i32} loc("N"(#loc)), %arg9: i32 loc("<run>/cases/U27a/case.py":9:0), %arg10: i32 loc("<run>/cases/U27a/case.py":9:0), %arg11: i32 loc("<run>/cases/U27a/case.py":9:0)) attributes {noinline = false} {
    %c64_i32 = arith.constant 64 : i32 loc(#loc1)
    %c0_i32 = arith.constant 0 : i32 loc(#loc1)
    %c8_i32 = arith.constant 8 : i32 loc(#loc1)
    %cst = arith.constant dense<0.000000e+00> : tensor<64xf32, #cluster> loc(#loc1)
    %c16_i32 = arith.constant 16 : i32 loc(#loc1)
    %c24_i32 = arith.constant 24 : i32 loc(#loc1)
    %0 = triton_xpu.get_cluster_id : i32 loc(#loc1)
    %1 = triton_xpu.get_num_cluster : i32 loc(#loc1)
    %2 = arith.muli %arg9, %arg10 : i32 loc(#loc1)
    %3 = arith.muli %2, %arg11 : i32 loc(#loc1)
    %4 = arith.index_cast %0 : i32 to index loc(#loc1)
    %5 = arith.index_cast %3 : i32 to index loc(#loc1)
    %6 = arith.index_cast %1 : i32 to index loc(#loc1)
    cf.br ^bb1(%4 : index) loc(#loc1)
  ^bb1(%7: index loc(unknown)):  // 2 preds: ^bb0, ^bb17
    %8 = arith.cmpi slt, %7, %5 : index loc(#loc1)
    cf.cond_br %8, ^bb2, ^bb18 loc(#loc1)
  ^bb2:  // pred: ^bb1
    %9 = arith.index_cast %7 : index to i32 loc(#loc1)
    %10 = arith.divsi %9, %arg11 : i32 loc(#loc1)
    %11 = arith.divsi %10, %arg10 : i32 loc(#loc1)
    %row = arith.muli %11, %c64_i32 : i32 loc(#loc22)
    %row_6 = ttg.local_alloc {allocation.offset = 16384 : i32, xpu.tile_layout = #cluster1} : () -> !ttg.memdesc<64x8xf32, #shared, #smem, mutable> loc(#loc22)
    %row_7 = ttg.local_alloc {xpu.tile_layout = #cluster1} : () -> !ttg.memdesc<64x8xf32, #shared, #triton_xpu.smem, mutable> loc(#loc22)
    %row_8 = ttg.local_alloc {allocation.offset = 16640 : i32, xpu.tile_layout = #cluster1} : () -> !ttg.memdesc<64x8xf32, #shared, #smem, mutable> loc(#loc22)
    %row_9 = ttg.local_alloc {xpu.tile_layout = #cluster1} : () -> !ttg.memdesc<64x8xf32, #shared, #triton_xpu.smem, mutable> loc(#loc22)
    %row_10 = ttg.local_alloc {allocation.offset = 16896 : i32, xpu.tile_layout = #cluster} : () -> !ttg.memdesc<64xf32, #shared1, #smem, mutable> loc(#loc22)
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #cluster> loc(#loc23)
    %r_11 = triton_xpu.convert_layout %r : tensor<64xi32, #cluster> -> tensor<64xi32> loc(#loc23)
    %r_12 = triton_xpu.convert_layout %r : tensor<64xi32, #cluster> -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #cluster2}>> loc(#loc24)
    %r_13 = tt.expand_dims %r_12 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #cluster2}>> -> tensor<64x1xi32, #cluster2> loc(#loc24)
    %r_14 = triton_xpu.broadcast %r_13 : tensor<64x1xi32, #cluster2> -> tensor<64x8xi32, #cluster1> loc(#loc25)
    %r_15 = triton_xpu.convert_layout %r_14 : tensor<64x8xi32, #cluster1> -> tensor<64x8xi32> loc(#loc25)
    %c = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32, #cluster3> loc(#loc26)
    %c_16 = triton_xpu.convert_layout %c : tensor<8xi32, #cluster3> -> tensor<8xi32, #ttg.slice<{dim = 0, parent = #cluster1}>> loc(#loc27)
    %c_17 = tt.expand_dims %c_16 {axis = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 0, parent = #cluster1}>> -> tensor<1x8xi32, #cluster1> loc(#loc27)
    %c_18 = triton_xpu.broadcast %c_17 : tensor<1x8xi32, #cluster1> -> tensor<64x8xi32, #cluster1> loc(#loc28)
    %c_19 = triton_xpu.convert_layout %c_18 : tensor<64x8xi32, #cluster1> -> tensor<64x8xi32> loc(#loc28)
    %12 = "triton_xpu.tle_local_ptr"(%row_10, %r_11) <{operandSegmentSizes = array<i32: 1, 1, 0>}> : (!ttg.memdesc<64xf32, #shared1, #smem, mutable>, tensor<64xi32>) -> tensor<64x!tt.ptr<f32, 0>> loc(#loc)
    %acc = arith.cmpi sgt, %N, %c0_i32 : i32 loc(#loc29)
    cf.cond_br %acc, ^bb3, ^bb4 loc(#loc29)
  ^bb3:  // pred: ^bb2
    "triton_xpu.tle_copy_g2l"(%ad, %row, %c0_i32, %row_6, %ad_2, %ad_3, %ad_0, %ad_1) <{is_sync = false, operandSegmentSizes = array<i32: 1, 2, 1, 2, 2>}> {xpu.tile_layout = #cluster1} : (!tt.tensordesc<tensor<64x8xf32>>, i32, i32, !ttg.memdesc<64x8xf32, #shared, #smem, mutable>, i64, i64, i32, i32) -> () loc(#loc9)
    cf.br ^bb4 loc(#loc29)
  ^bb4:  // 2 preds: ^bb2, ^bb3
    %acc_20 = arith.cmpi sgt, %N, %c8_i32 : i32 loc(#loc29)
    cf.cond_br %acc_20, ^bb5, ^bb6 loc(#loc29)
  ^bb5:  // pred: ^bb4
    "triton_xpu.tle_copy_g2l"(%ad, %row, %c8_i32, %row_7, %ad_2, %ad_3, %ad_0, %ad_1) <{is_sync = false, operandSegmentSizes = array<i32: 1, 2, 1, 2, 2>}> {xpu.tile_layout = #cluster1} : (!tt.tensordesc<tensor<64x8xf32>>, i32, i32, !ttg.memdesc<64x8xf32, #shared, #triton_xpu.smem, mutable>, i64, i64, i32, i32) -> () loc(#loc9)
    cf.br ^bb6 loc(#loc29)
  ^bb6:  // 2 preds: ^bb4, ^bb5
    cf.br ^bb7(%c0_i32, %cst, %row_6, %row_7, %row_8, %row_9 : i32, tensor<64xf32, #cluster>, !ttg.memdesc<64x8xf32, #shared, #smem, mutable>, !ttg.memdesc<64x8xf32, #shared, #triton_xpu.smem, mutable>, !ttg.memdesc<64x8xf32, #shared, #smem, mutable>, !ttg.memdesc<64x8xf32, #shared, #triton_xpu.smem, mutable>) loc(#loc29)
  ^bb7(%acc_21: i32 loc("acc"(#loc9)), %acc_22: tensor<64xf32, #cluster> loc(callsite(#loc10 at #loc30)), %row_23: !ttg.memdesc<64x8xf32, #shared, #smem, mutable> loc("row"(#loc2)), %row_24: !ttg.memdesc<64x8xf32, #shared, #triton_xpu.smem, mutable> loc("row"(#loc2)), %row_25: !ttg.memdesc<64x8xf32, #shared, #smem, mutable> loc("row"(#loc2)), %row_26: !ttg.memdesc<64x8xf32, #shared, #triton_xpu.smem, mutable> loc("row"(#loc2))):  // 2 preds: ^bb6, ^bb16
    %acc_27 = arith.cmpi slt, %acc_21, %N : i32 loc(#loc29)
    cf.cond_br %acc_27, ^bb8, ^bb17 loc(#loc29)
  ^bb8:  // pred: ^bb7
    triton_xpu.tle_wait loc(#loc29)
    %acc_28 = arith.addi %acc_21, %c16_i32 : i32 loc(#loc29)
    %acc_29 = arith.cmpi slt, %acc_28, %N : i32 loc(#loc29)
    cf.cond_br %acc_29, ^bb9, ^bb10 loc(#loc29)
  ^bb9:  // pred: ^bb8
    "triton_xpu.tle_copy_g2l"(%ad, %row, %acc_28, %row_25, %ad_2, %ad_3, %ad_0, %ad_1) <{is_sync = false, operandSegmentSizes = array<i32: 1, 2, 1, 2, 2>}> {xpu.tile_layout = #cluster1} : (!tt.tensordesc<tensor<64x8xf32>>, i32, i32, !ttg.memdesc<64x8xf32, #shared, #smem, mutable>, i64, i64, i32, i32) -> () loc(#loc9)
    cf.br ^bb10 loc(#loc29)
  ^bb10:  // 2 preds: ^bb8, ^bb9
    %13 = "triton_xpu.tle_local_ptr"(%row_23, %r_15, %c_19) <{operandSegmentSizes = array<i32: 1, 2, 0>}> : (!ttg.memdesc<64x8xf32, #shared, #smem, mutable>, tensor<64x8xi32>, tensor<64x8xi32>) -> tensor<64x8x!tt.ptr<f32, 0>, #cluster1> loc(#loc)
    %v = tt.load %13 : tensor<64x8x!tt.ptr<f32, 0>, #cluster1> loc(#loc31)
    %acc_30 = "triton_xpu.reduce"(%v, %c0_i32) <{axis = 1 : i32, loopNum = 1 : i32}> ({
    ^bb0(%acc_44: f32 loc(callsite(#loc1 at #loc32)), %acc_45: f32 loc(callsite(#loc1 at #loc32))):
      %acc_46 = arith.addf %acc_44, %acc_45 : f32 loc(#loc37)
      triton_xpu.reduce.return %acc_46 : f32 loc(#loc35)
    }) {allocation.offset = 0 : i32} : (tensor<64x8xf32, #cluster1>, i32) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #cluster1}>> loc(#loc35)
    %acc_31 = triton_xpu.convert_layout %acc_30 : tensor<64xf32, #ttg.slice<{dim = 1, parent = #cluster1}>> -> tensor<64xf32, #cluster> loc(#loc33)
    %acc_32 = arith.addf %acc_22, %acc_31 : tensor<64xf32, #cluster> loc(#loc33)
    %acc_33 = arith.addi %acc_21, %c8_i32 : i32 loc(#loc29)
    %acc_34 = arith.cmpi slt, %acc_33, %N : i32 loc(#loc29)
    cf.cond_br %acc_34, ^bb11, ^bb14 loc(#loc29)
  ^bb11:  // pred: ^bb10
    triton_xpu.tle_wait {mask = 2 : i32} loc(#loc29)
    %acc_35 = arith.addi %acc_21, %c24_i32 : i32 loc(#loc29)
    %acc_36 = arith.cmpi slt, %acc_35, %N : i32 loc(#loc29)
    cf.cond_br %acc_36, ^bb12, ^bb13 loc(#loc29)
  ^bb12:  // pred: ^bb11
    "triton_xpu.tle_copy_g2l"(%ad, %row, %acc_35, %row_26, %ad_2, %ad_3, %ad_0, %ad_1) <{is_sync = false, operandSegmentSizes = array<i32: 1, 2, 1, 2, 2>}> {xpu.tile_layout = #cluster1} : (!tt.tensordesc<tensor<64x8xf32>>, i32, i32, !ttg.memdesc<64x8xf32, #shared, #triton_xpu.smem, mutable>, i64, i64, i32, i32) -> () loc(#loc9)
    cf.br ^bb13 loc(#loc29)
  ^bb13:  // 2 preds: ^bb11, ^bb12
    %14 = "triton_xpu.tle_local_ptr"(%row_24, %r_15, %c_19) <{operandSegmentSizes = array<i32: 1, 2, 0>}> : (!ttg.memdesc<64x8xf32, #shared, #triton_xpu.smem, mutable>, tensor<64x8xi32>, tensor<64x8xi32>) -> tensor<64x8x!tt.ptr<f32, 2>, #cluster1> loc(#loc)
    %v_37 = tt.load %14 : tensor<64x8x!tt.ptr<f32, 2>, #cluster1> loc(#loc31)
    %acc_38 = "triton_xpu.reduce"(%v_37, %c0_i32) <{axis = 1 : i32, loopNum = 1 : i32}> ({
    ^bb0(%acc_44: f32 loc(callsite(#loc1 at #loc32)), %acc_45: f32 loc(callsite(#loc1 at #loc32))):
      %acc_46 = arith.addf %acc_44, %acc_45 : f32 loc(#loc37)
      triton_xpu.reduce.return %acc_46 : f32 loc(#loc35)
    }) {allocation.offset = 0 : i32} : (tensor<64x8xf32, #cluster1>, i32) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #cluster1}>> loc(#loc35)
    %acc_39 = triton_xpu.convert_layout %acc_38 : tensor<64xf32, #ttg.slice<{dim = 1, parent = #cluster1}>> -> tensor<64xf32, #cluster> loc(#loc33)
    %acc_40 = arith.addf %acc_32, %acc_39 : tensor<64xf32, #cluster> loc(#loc33)
    cf.br ^bb15(%acc_40 : tensor<64xf32, #cluster>) loc(#loc29)
  ^bb14:  // pred: ^bb10
    cf.br ^bb15(%acc_32 : tensor<64xf32, #cluster>) loc(#loc29)
  ^bb15(%acc_41: tensor<64xf32, #cluster> loc("acc"(#loc9))):  // 2 preds: ^bb13, ^bb14
    cf.br ^bb16 loc(#loc29)
  ^bb16:  // pred: ^bb15
    %acc_42 = arith.addi %acc_21, %c16_i32 : i32 loc(#loc29)
    cf.br ^bb7(%acc_42, %acc_41, %row_25, %row_26, %row_23, %row_24 : i32, tensor<64xf32, #cluster>, !ttg.memdesc<64x8xf32, #shared, #smem, mutable>, !ttg.memdesc<64x8xf32, #shared, #triton_xpu.smem, mutable>, !ttg.memdesc<64x8xf32, #shared, #smem, mutable>, !ttg.memdesc<64x8xf32, #shared, #triton_xpu.smem, mutable>) loc(#loc29)
  ^bb17:  // pred: ^bb7
    %acc_43 = triton_xpu.convert_layout %acc_22 : tensor<64xf32, #cluster> -> tensor<64xf32> loc(#loc29)
    tt.store %12, %acc_43 : tensor<64x!tt.ptr<f32, 0>> loc(#loc17)
    "triton_xpu.tle_copy_l2g"(%od, %row, %row_10, %od_5, %od_4) <{is_sync = true, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>}> {xpu.tile_layout = #cluster} : (!tt.tensordesc<tensor<64xf32>>, i32, !ttg.memdesc<64xf32, #shared1, #smem, mutable>, i64, i32) -> () loc(#loc)
    %15 = arith.addi %7, %6 : index loc(#loc1)
    cf.br ^bb1(%15 : index) loc(#loc1)
  ^bb18:  // pred: ^bb1
    tt.return loc(#loc18)
  } loc(#loc)
} loc(#loc)
#loc3 = loc("<run>/cases/U27a/case.py":13:34)
#loc4 = loc("<run>/cases/U27a/case.py":13:40)
#loc5 = loc("<run>/cases/U27a/case.py":13:48)
#loc6 = loc("<run>/cases/U27a/case.py":14:34)
#loc7 = loc("<run>/cases/U27a/case.py":14:40)
#loc8 = loc("<run>/cases/U27a/case.py":14:48)
#loc12 = loc("<run>/cases/U27a/case.py":22:23)
#loc13 = loc("<run>/rt-ir/triton/language/standard.py":296:36)
#loc15 = loc("<run>/rt-ir/triton/language/standard.py":263:15)
#loc16 = loc("<run>/cases/U27a/case.py":24:13)
#loc17 = loc("<run>/cases/U27a/case.py":25:16)
#loc18 = loc("<run>/cases/U27a/case.py":26:4)
#loc23 = loc("r"(#loc3))
#loc24 = loc("r"(#loc4))
#loc25 = loc("r"(#loc5))
#loc26 = loc("c"(#loc6))
#loc27 = loc("c"(#loc7))
#loc28 = loc("c"(#loc8))
#loc31 = loc("v"(#loc12))
#loc33 = loc("acc"(#loc16))
#loc35 = loc(callsite(#loc13 at #loc32))
#loc37 = loc(callsite(#loc15 at #loc35))


