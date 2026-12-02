; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p:32:32-p1:64:64-p2:32:32-p4:32:32-p135:64:64-p134:64:64-p133:32:32-p131:64:64-i1:8:32-i8:8:32-i16:16:32-i64:64:64-f64:64:64-v512:512-a:0:32-n32-S32"
target triple = "xpu3-baidu-none-gnu"

@_ZN3xpu14XTransSpinLockE = weak hidden addrspace(1) global i32 0, align 4
@llvm.compiler.used = appending global [2 x ptr] [ptr @_ZN3xpu10xtransLockEv, ptr @_ZN3xpu12xtransUnlockEv], section "llvm.metadata"

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare !dbg !8 <16 x float> @llvm.xpu.svsllp_f(i32, <16 x float>) #0

; Function Attrs: nounwind
define dso_local amdgpu_gfx_whole_wave void @row_sum(ptr addrspace(1) %0, i32 %1, i32 %2, i64 %3, i64 %4, ptr addrspace(1) %5, i32 %6, i64 %7, i32 %8, i32 %9, i32 %10, i32 %11) local_unnamed_addr #1 !dbg !12 {
  %13 = tail call i32 @llvm.xpu.load_param(i32 0)
  %14 = tail call i32 @llvm.xpu.load_param(i32 1)
  %15 = mul i32 %10, %9
  %16 = mul i32 %15, %11
  %17 = icmp slt i32 %13, %16
  br i1 %17, label %.lr.ph5, label %._crit_edge6

.lr.ph5:                                          ; preds = %12
  %18 = icmp sgt i32 %8, 0
  %19 = shl i64 %7, 2
  %20 = tail call i32 @llvm.xpu.core_id()
  %21 = and i32 %20, 63
  %22 = zext nneg i32 %21 to i64
  br i1 %18, label %.lr.ph.us, label %.lr.ph5.split

.lr.ph.us:                                        ; preds = %.lr.ph5, %._crit_edge.us
  %23 = phi i32 [ %317, %._crit_edge.us ], [ %13, %.lr.ph5 ]
  %24 = sdiv i32 %23, %11
  %25 = sdiv i32 %24, %10
  %26 = shl i32 %25, 6, !dbg !13
  %27 = alloca [1024 x bfloat], align 2, !dbg !13
  %28 = alloca [16 x float], align 4, !dbg !13
  %29 = sext i32 %26 to i64
  %reass.add.us = or disjoint i64 %22, %29
  %reass.mul.us = mul i64 %reass.add.us, %3
  %30 = or disjoint i32 %21, %26
  %31 = icmp slt i32 %30, %1
  %32 = getelementptr inbounds nuw i8, ptr %27, i32 64
  %33 = getelementptr inbounds nuw i8, ptr %27, i32 128
  %34 = getelementptr inbounds nuw i8, ptr %27, i32 192
  %35 = getelementptr inbounds nuw i8, ptr %27, i32 256
  %36 = getelementptr inbounds nuw i8, ptr %27, i32 320
  %37 = getelementptr inbounds nuw i8, ptr %27, i32 384
  %38 = getelementptr inbounds nuw i8, ptr %27, i32 448
  %39 = getelementptr inbounds nuw i8, ptr %27, i32 512
  %40 = getelementptr inbounds nuw i8, ptr %27, i32 576
  %41 = getelementptr inbounds nuw i8, ptr %27, i32 640
  %42 = getelementptr inbounds nuw i8, ptr %27, i32 704
  %43 = getelementptr inbounds nuw i8, ptr %27, i32 768
  %44 = getelementptr inbounds nuw i8, ptr %27, i32 832
  %45 = getelementptr inbounds nuw i8, ptr %27, i32 896
  %46 = getelementptr inbounds nuw i8, ptr %27, i32 960
  %47 = getelementptr inbounds nuw i8, ptr %27, i32 1024
  %48 = getelementptr inbounds nuw i8, ptr %27, i32 1088
  %49 = getelementptr inbounds nuw i8, ptr %27, i32 1152
  %50 = getelementptr inbounds nuw i8, ptr %27, i32 1216
  %51 = getelementptr inbounds nuw i8, ptr %27, i32 1280
  %52 = getelementptr inbounds nuw i8, ptr %27, i32 1344
  %53 = getelementptr inbounds nuw i8, ptr %27, i32 1408
  %54 = getelementptr inbounds nuw i8, ptr %27, i32 1472
  %55 = getelementptr inbounds nuw i8, ptr %27, i32 1536
  %56 = getelementptr inbounds nuw i8, ptr %27, i32 1600
  %57 = getelementptr inbounds nuw i8, ptr %27, i32 1664
  %58 = getelementptr inbounds nuw i8, ptr %27, i32 1728
  %59 = getelementptr inbounds nuw i8, ptr %27, i32 1792
  %60 = getelementptr inbounds nuw i8, ptr %27, i32 1856
  %61 = getelementptr inbounds nuw i8, ptr %27, i32 1920
  %62 = getelementptr inbounds nuw i8, ptr %27, i32 1984
  br label %63, !dbg !14

63:                                               ; preds = %.lr.ph.us, %63
  %64 = phi float [ 0.000000e+00, %.lr.ph.us ], [ %309, %63 ]
  %65 = phi i32 [ 0, %.lr.ph.us ], [ %310, %63 ]
  %66 = sext i32 %65 to i64, !dbg !14
  %67 = mul i64 %4, %66, !dbg !14
  %68 = add i64 %reass.mul.us, %67, !dbg !14
  %69 = sub i32 %2, %65, !dbg !14
  %70 = call i32 @llvm.smax.i32(i32 %69, i32 0), !dbg !14
  %71 = call i32 @llvm.umin.i32(i32 %70, i32 1024), !dbg !14
  %72 = shl i64 %68, 1, !dbg !14
  %73 = getelementptr i8, ptr addrspace(1) %0, i64 %72, !dbg !14
  %74 = shl nuw nsw i32 %71, 1, !dbg !14
  %75 = select i1 %31, i32 %74, i32 0, !dbg !14
  call void @llvm.xpu.gm2lm_v3(ptr nonnull %27, ptr addrspace(1) %73, i32 0, i32 %75), !dbg !14
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !14
  %76 = load <32 x half>, ptr %27, align 64, !dbg !15
  %77 = load <32 x half>, ptr %32, align 64, !dbg !15
  %78 = load <32 x half>, ptr %33, align 64, !dbg !15
  %79 = load <32 x half>, ptr %34, align 64, !dbg !15
  %80 = load <32 x half>, ptr %35, align 64, !dbg !15
  %81 = load <32 x half>, ptr %36, align 64, !dbg !15
  %82 = load <32 x half>, ptr %37, align 64, !dbg !15
  %83 = load <32 x half>, ptr %38, align 64, !dbg !15
  %84 = load <32 x half>, ptr %39, align 64, !dbg !15
  %85 = load <32 x half>, ptr %40, align 64, !dbg !15
  %86 = load <32 x half>, ptr %41, align 64, !dbg !15
  %87 = load <32 x half>, ptr %42, align 64, !dbg !15
  %88 = load <32 x half>, ptr %43, align 64, !dbg !15
  %89 = load <32 x half>, ptr %44, align 64, !dbg !15
  %90 = load <32 x half>, ptr %45, align 64, !dbg !15
  %91 = load <32 x half>, ptr %46, align 64, !dbg !15
  %92 = load <32 x half>, ptr %47, align 64, !dbg !15
  %93 = load <32 x half>, ptr %48, align 64, !dbg !15
  %94 = load <32 x half>, ptr %49, align 64, !dbg !15
  %95 = load <32 x half>, ptr %50, align 64, !dbg !15
  %96 = load <32 x half>, ptr %51, align 64, !dbg !15
  %97 = load <32 x half>, ptr %52, align 64, !dbg !15
  %98 = load <32 x half>, ptr %53, align 64, !dbg !15
  %99 = load <32 x half>, ptr %54, align 64, !dbg !15
  %100 = load <32 x half>, ptr %55, align 64, !dbg !15
  %101 = load <32 x half>, ptr %56, align 64, !dbg !15
  %102 = load <32 x half>, ptr %57, align 64, !dbg !15
  %103 = load <32 x half>, ptr %58, align 64, !dbg !15
  %104 = load <32 x half>, ptr %59, align 64, !dbg !15
  %105 = load <32 x half>, ptr %60, align 64, !dbg !15
  %106 = load <32 x half>, ptr %61, align 64, !dbg !15
  %107 = load <32 x half>, ptr %62, align 64, !dbg !15
  %108 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %76), !dbg !16
  %109 = bitcast <32 x half> %108 to <16 x float>, !dbg !16
  %110 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %76), !dbg !16
  %111 = bitcast <32 x half> %110 to <16 x float>, !dbg !16
  %112 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %77), !dbg !16
  %113 = bitcast <32 x half> %112 to <16 x float>, !dbg !16
  %114 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %77), !dbg !16
  %115 = bitcast <32 x half> %114 to <16 x float>, !dbg !16
  %116 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %78), !dbg !16
  %117 = bitcast <32 x half> %116 to <16 x float>, !dbg !16
  %118 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %78), !dbg !16
  %119 = bitcast <32 x half> %118 to <16 x float>, !dbg !16
  %120 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %79), !dbg !16
  %121 = bitcast <32 x half> %120 to <16 x float>, !dbg !16
  %122 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %79), !dbg !16
  %123 = bitcast <32 x half> %122 to <16 x float>, !dbg !16
  %124 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %80), !dbg !16
  %125 = bitcast <32 x half> %124 to <16 x float>, !dbg !16
  %126 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %80), !dbg !16
  %127 = bitcast <32 x half> %126 to <16 x float>, !dbg !16
  %128 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %81), !dbg !16
  %129 = bitcast <32 x half> %128 to <16 x float>, !dbg !16
  %130 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %81), !dbg !16
  %131 = bitcast <32 x half> %130 to <16 x float>, !dbg !16
  %132 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %82), !dbg !16
  %133 = bitcast <32 x half> %132 to <16 x float>, !dbg !16
  %134 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %82), !dbg !16
  %135 = bitcast <32 x half> %134 to <16 x float>, !dbg !16
  %136 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %83), !dbg !16
  %137 = bitcast <32 x half> %136 to <16 x float>, !dbg !16
  %138 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %83), !dbg !16
  %139 = bitcast <32 x half> %138 to <16 x float>, !dbg !16
  %140 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %84), !dbg !16
  %141 = bitcast <32 x half> %140 to <16 x float>, !dbg !16
  %142 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %84), !dbg !16
  %143 = bitcast <32 x half> %142 to <16 x float>, !dbg !16
  %144 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %85), !dbg !16
  %145 = bitcast <32 x half> %144 to <16 x float>, !dbg !16
  %146 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %85), !dbg !16
  %147 = bitcast <32 x half> %146 to <16 x float>, !dbg !16
  %148 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %86), !dbg !16
  %149 = bitcast <32 x half> %148 to <16 x float>, !dbg !16
  %150 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %86), !dbg !16
  %151 = bitcast <32 x half> %150 to <16 x float>, !dbg !16
  %152 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %87), !dbg !16
  %153 = bitcast <32 x half> %152 to <16 x float>, !dbg !16
  %154 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %87), !dbg !16
  %155 = bitcast <32 x half> %154 to <16 x float>, !dbg !16
  %156 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %88), !dbg !16
  %157 = bitcast <32 x half> %156 to <16 x float>, !dbg !16
  %158 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %88), !dbg !16
  %159 = bitcast <32 x half> %158 to <16 x float>, !dbg !16
  %160 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %89), !dbg !16
  %161 = bitcast <32 x half> %160 to <16 x float>, !dbg !16
  %162 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %89), !dbg !16
  %163 = bitcast <32 x half> %162 to <16 x float>, !dbg !16
  %164 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %90), !dbg !16
  %165 = bitcast <32 x half> %164 to <16 x float>, !dbg !16
  %166 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %90), !dbg !16
  %167 = bitcast <32 x half> %166 to <16 x float>, !dbg !16
  %168 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %91), !dbg !16
  %169 = bitcast <32 x half> %168 to <16 x float>, !dbg !16
  %170 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %91), !dbg !16
  %171 = bitcast <32 x half> %170 to <16 x float>, !dbg !16
  %172 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %92), !dbg !16
  %173 = bitcast <32 x half> %172 to <16 x float>, !dbg !16
  %174 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %92), !dbg !16
  %175 = bitcast <32 x half> %174 to <16 x float>, !dbg !16
  %176 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %93), !dbg !16
  %177 = bitcast <32 x half> %176 to <16 x float>, !dbg !16
  %178 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %93), !dbg !16
  %179 = bitcast <32 x half> %178 to <16 x float>, !dbg !16
  %180 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %94), !dbg !16
  %181 = bitcast <32 x half> %180 to <16 x float>, !dbg !16
  %182 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %94), !dbg !16
  %183 = bitcast <32 x half> %182 to <16 x float>, !dbg !16
  %184 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %95), !dbg !16
  %185 = bitcast <32 x half> %184 to <16 x float>, !dbg !16
  %186 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %95), !dbg !16
  %187 = bitcast <32 x half> %186 to <16 x float>, !dbg !16
  %188 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %96), !dbg !16
  %189 = bitcast <32 x half> %188 to <16 x float>, !dbg !16
  %190 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %96), !dbg !16
  %191 = bitcast <32 x half> %190 to <16 x float>, !dbg !16
  %192 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %97), !dbg !16
  %193 = bitcast <32 x half> %192 to <16 x float>, !dbg !16
  %194 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %97), !dbg !16
  %195 = bitcast <32 x half> %194 to <16 x float>, !dbg !16
  %196 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %98), !dbg !16
  %197 = bitcast <32 x half> %196 to <16 x float>, !dbg !16
  %198 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %98), !dbg !16
  %199 = bitcast <32 x half> %198 to <16 x float>, !dbg !16
  %200 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %99), !dbg !16
  %201 = bitcast <32 x half> %200 to <16 x float>, !dbg !16
  %202 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %99), !dbg !16
  %203 = bitcast <32 x half> %202 to <16 x float>, !dbg !16
  %204 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %100), !dbg !16
  %205 = bitcast <32 x half> %204 to <16 x float>, !dbg !16
  %206 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %100), !dbg !16
  %207 = bitcast <32 x half> %206 to <16 x float>, !dbg !16
  %208 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %101), !dbg !16
  %209 = bitcast <32 x half> %208 to <16 x float>, !dbg !16
  %210 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %101), !dbg !16
  %211 = bitcast <32 x half> %210 to <16 x float>, !dbg !16
  %212 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %102), !dbg !16
  %213 = bitcast <32 x half> %212 to <16 x float>, !dbg !16
  %214 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %102), !dbg !16
  %215 = bitcast <32 x half> %214 to <16 x float>, !dbg !16
  %216 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %103), !dbg !16
  %217 = bitcast <32 x half> %216 to <16 x float>, !dbg !16
  %218 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %103), !dbg !16
  %219 = bitcast <32 x half> %218 to <16 x float>, !dbg !16
  %220 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %104), !dbg !16
  %221 = bitcast <32 x half> %220 to <16 x float>, !dbg !16
  %222 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %104), !dbg !16
  %223 = bitcast <32 x half> %222 to <16 x float>, !dbg !16
  %224 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %105), !dbg !16
  %225 = bitcast <32 x half> %224 to <16 x float>, !dbg !16
  %226 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %105), !dbg !16
  %227 = bitcast <32 x half> %226 to <16 x float>, !dbg !16
  %228 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %106), !dbg !16
  %229 = bitcast <32 x half> %228 to <16 x float>, !dbg !16
  %230 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %106), !dbg !16
  %231 = bitcast <32 x half> %230 to <16 x float>, !dbg !16
  %232 = call <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half> zeroinitializer, <32 x half> %107), !dbg !16
  %233 = bitcast <32 x half> %232 to <16 x float>, !dbg !16
  %234 = call <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half> zeroinitializer, <32 x half> %107), !dbg !16
  %235 = bitcast <32 x half> %234 to <16 x float>, !dbg !16
  %236 = call i32 @llvm.xpu.load_param(i32 2), !dbg !17
  %237 = fadd <16 x float> %109, %111, !dbg !17
  %238 = fadd <16 x float> %237, %113, !dbg !17
  %239 = fadd <16 x float> %238, %115, !dbg !17
  %240 = fadd <16 x float> %239, %117, !dbg !17
  %241 = fadd <16 x float> %240, %119, !dbg !17
  %242 = fadd <16 x float> %241, %121, !dbg !17
  %243 = fadd <16 x float> %242, %123, !dbg !17
  %244 = fadd <16 x float> %243, %125, !dbg !17
  %245 = fadd <16 x float> %244, %127, !dbg !17
  %246 = fadd <16 x float> %245, %129, !dbg !17
  %247 = fadd <16 x float> %246, %131, !dbg !17
  %248 = fadd <16 x float> %247, %133, !dbg !17
  %249 = fadd <16 x float> %248, %135, !dbg !17
  %250 = fadd <16 x float> %249, %137, !dbg !17
  %251 = fadd <16 x float> %250, %139, !dbg !17
  %252 = fadd <16 x float> %251, %141, !dbg !17
  %253 = fadd <16 x float> %252, %143, !dbg !17
  %254 = fadd <16 x float> %253, %145, !dbg !17
  %255 = fadd <16 x float> %254, %147, !dbg !17
  %256 = fadd <16 x float> %255, %149, !dbg !17
  %257 = fadd <16 x float> %256, %151, !dbg !17
  %258 = fadd <16 x float> %257, %153, !dbg !17
  %259 = fadd <16 x float> %258, %155, !dbg !17
  %260 = fadd <16 x float> %259, %157, !dbg !17
  %261 = fadd <16 x float> %260, %159, !dbg !17
  %262 = fadd <16 x float> %261, %161, !dbg !17
  %263 = fadd <16 x float> %262, %163, !dbg !17
  %264 = fadd <16 x float> %263, %165, !dbg !17
  %265 = fadd <16 x float> %264, %167, !dbg !17
  %266 = fadd <16 x float> %265, %169, !dbg !17
  %267 = fadd <16 x float> %266, %171, !dbg !17
  %268 = fadd <16 x float> %267, %173, !dbg !17
  %269 = fadd <16 x float> %268, %175, !dbg !17
  %270 = fadd <16 x float> %269, %177, !dbg !17
  %271 = fadd <16 x float> %270, %179, !dbg !17
  %272 = fadd <16 x float> %271, %181, !dbg !17
  %273 = fadd <16 x float> %272, %183, !dbg !17
  %274 = fadd <16 x float> %273, %185, !dbg !17
  %275 = fadd <16 x float> %274, %187, !dbg !17
  %276 = fadd <16 x float> %275, %189, !dbg !17
  %277 = fadd <16 x float> %276, %191, !dbg !17
  %278 = fadd <16 x float> %277, %193, !dbg !17
  %279 = fadd <16 x float> %278, %195, !dbg !17
  %280 = fadd <16 x float> %279, %197, !dbg !17
  %281 = fadd <16 x float> %280, %199, !dbg !17
  %282 = fadd <16 x float> %281, %201, !dbg !17
  %283 = fadd <16 x float> %282, %203, !dbg !17
  %284 = fadd <16 x float> %283, %205, !dbg !17
  %285 = fadd <16 x float> %284, %207, !dbg !17
  %286 = fadd <16 x float> %285, %209, !dbg !17
  %287 = fadd <16 x float> %286, %211, !dbg !17
  %288 = fadd <16 x float> %287, %213, !dbg !17
  %289 = fadd <16 x float> %288, %215, !dbg !17
  %290 = fadd <16 x float> %289, %217, !dbg !17
  %291 = fadd <16 x float> %290, %219, !dbg !17
  %292 = fadd <16 x float> %291, %221, !dbg !17
  %293 = fadd <16 x float> %292, %223, !dbg !17
  %294 = fadd <16 x float> %293, %225, !dbg !17
  %295 = fadd <16 x float> %294, %227, !dbg !17
  %296 = fadd <16 x float> %295, %229, !dbg !17
  %297 = fadd <16 x float> %296, %231, !dbg !17
  %298 = fadd <16 x float> %297, %233, !dbg !17
  %299 = fadd <16 x float> %298, %235, !dbg !17
  %300 = call <16 x float> @llvm.xpu.svsllp_f(i32 32, <16 x float> %299), !dbg !17
  %301 = fadd <16 x float> %300, %299, !dbg !17
  %302 = call <16 x float> @llvm.xpu.svsllp_f(i32 64, <16 x float> %301), !dbg !17
  %303 = fadd <16 x float> %302, %301, !dbg !17
  %304 = call <16 x float> @llvm.xpu.svsllp_f(i32 128, <16 x float> %303), !dbg !17
  %305 = fadd <16 x float> %304, %303, !dbg !17
  %306 = call <16 x float> @llvm.xpu.svsllp_f(i32 256, <16 x float> %305), !dbg !17
  %307 = fadd <16 x float> %306, %305, !dbg !17
  %308 = extractelement <16 x float> %307, i64 15, !dbg !17
  %309 = fadd float %64, %308, !dbg !21
  %310 = add i32 %65, 1024, !dbg !14
  %311 = icmp slt i32 %310, %8, !dbg !14
  br i1 %311, label %63, label %._crit_edge.us, !dbg !14

._crit_edge.us:                                   ; preds = %63
  store float %309, ptr %28, align 4, !dbg !22
  %312 = sub i32 %6, %30, !dbg !23
  %313 = icmp sgt i32 %312, 0, !dbg !23
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !23
  %314 = mul i64 %19, %reass.add.us, !dbg !23
  %315 = getelementptr i8, ptr addrspace(1) %5, i64 %314, !dbg !23
  %316 = select i1 %313, i32 4, i32 0, !dbg !23
  call void @llvm.xpu.lm2gm_v3(ptr addrspace(1) %315, ptr nonnull %28, i32 0, i32 %316), !dbg !23
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !23
  %317 = add i32 %23, %14
  %318 = icmp slt i32 %317, %16
  br i1 %318, label %.lr.ph.us, label %._crit_edge6

.lr.ph5.split:                                    ; preds = %.lr.ph5, %.lr.ph5.split
  %319 = phi i32 [ %331, %.lr.ph5.split ], [ %13, %.lr.ph5 ]
  %320 = sdiv i32 %319, %11
  %321 = sdiv i32 %320, %10
  %322 = shl i32 %321, 6, !dbg !13
  %323 = alloca [16 x float], align 4, !dbg !13
  store float 0.000000e+00, ptr %323, align 4, !dbg !22
  %324 = sext i32 %322 to i64, !dbg !23
  %325 = or disjoint i64 %22, %324, !dbg !23
  %326 = or disjoint i32 %21, %322
  %.reass = sub i32 %6, %326
  %327 = icmp sgt i32 %.reass, 0, !dbg !23
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !23
  %328 = mul i64 %19, %325, !dbg !23
  %329 = getelementptr i8, ptr addrspace(1) %5, i64 %328, !dbg !23
  %330 = select i1 %327, i32 4, i32 0, !dbg !23
  call void @llvm.xpu.lm2gm_v3(ptr addrspace(1) %329, ptr nonnull %323, i32 0, i32 %330), !dbg !23
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !23
  %331 = add i32 %319, %14
  %332 = icmp slt i32 %331, %16
  br i1 %332, label %.lr.ph5.split, label %._crit_edge6

._crit_edge6:                                     ; preds = %.lr.ph5.split, %._crit_edge.us, %12
  ret void, !dbg !24
}

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare i32 @llvm.xpu.load_param(i32) #0

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare i32 @llvm.xpu.core_id() #0

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.smax.i32(i32, i32) #2

; Function Attrs: nounwind
; Unknown intrinsic
declare void @llvm.xpu.mfence.v2(i32) #3

; Function Attrs: nounwind memory(argmem: readwrite)
; Unknown intrinsic
declare void @llvm.xpu.lm2gm_v3(ptr addrspace(1), ptr, i32, i32) #4

; Function Attrs: nounwind memory(argmem: readwrite)
; Unknown intrinsic
declare void @llvm.xpu.gm2lm_v3(ptr, ptr addrspace(1), i32, i32) #4

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare <32 x half> @llvm.xpu.vmerge_l_hf(<32 x half>, <32 x half>) #0

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare <32 x half> @llvm.xpu.vmerge_h_hf(<32 x half>, <32 x half>) #0

; Function Attrs: convergent mustprogress nounwind
define internal void @_ZN3xpu10xtransLockEv() #5 {
entry:
  %0 = tail call i32 @llvm.xpu.amoadd(i32 1, ptr addrspace(1) @_ZN3xpu14XTransSpinLockE)
  %cmp.not5 = icmp eq i32 %0, 0
  br i1 %cmp.not5, label %while.end, label %for.cond.preheader

for.cond.preheader:                               ; preds = %entry, %for.cond.cleanup
  %nop_time.06 = phi i32 [ %add, %for.cond.cleanup ], [ 5, %entry ]
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body
  %add = add nuw nsw i32 %nop_time.06, 5
  %1 = tail call i32 @llvm.xpu.amoadd(i32 1, ptr addrspace(1) @_ZN3xpu14XTransSpinLockE)
  %cmp.not = icmp eq i32 %1, 0
  br i1 %cmp.not, label %while.end, label %for.cond.preheader, !llvm.loop !25

for.body:                                         ; preds = %for.cond.preheader, %for.body
  %i.04 = phi i32 [ 0, %for.cond.preheader ], [ %inc, %for.body ]
  tail call void asm sideeffect "nop", ""() #8, !srcloc !27
  %inc = add nuw nsw i32 %i.04, 1
  %exitcond.not = icmp eq i32 %inc, %nop_time.06
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !28

while.end:                                        ; preds = %for.cond.cleanup, %entry
  ret void
}

; Function Attrs: alwaysinline mustprogress nounwind memory(readwrite, argmem: none, inaccessiblemem: none, target_mem0: none, target_mem1: none)
define internal void @_ZN3xpu12xtransUnlockEv() #6 {
entry:
  %0 = tail call i32 @llvm.xpu.amoswap(i32 0, ptr addrspace(1) @_ZN3xpu14XTransSpinLockE)
  ret void
}

; Function Attrs: nounwind memory(argmem: readwrite)
; Unknown intrinsic
declare i32 @llvm.xpu.amoswap(i32, ptr addrspace(1)) #4

; Function Attrs: nounwind memory(argmem: readwrite)
; Unknown intrinsic
declare i32 @llvm.xpu.amoadd(i32, ptr addrspace(1)) #4

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.umin.i32(i32, i32) #7

attributes #0 = { nofree nosync nounwind memory(none) }
attributes #1 = { nounwind "correctly-rounded-divide-sqrt-fp-math"="false" "disable-tail-calls"="false" "frame-pointer"="all" "less-precise-fpmad"="false" "min-legal-vector-width"="0" "no-infs-fp-math"="false" "no-jump-tables"="false" "no-nans-fp-math"="false" "no-signed-zeros-fp-math"="false" "no-trapping-math"="false" "stack-protector-buffer-size"="8" "target-cpu"="xpu3" "unsafe-fp-math"="false" "use-soft-float"="false" }
attributes #2 = { mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { nounwind }
attributes #4 = { nounwind memory(argmem: readwrite) }
attributes #5 = { convergent mustprogress nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #6 = { alwaysinline mustprogress nounwind memory(readwrite, argmem: none, inaccessiblemem: none, target_mem0: none, target_mem1: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #7 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #8 = { convergent nounwind }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4}
!xpu.host.triple = !{!5}
!llvm.ident = !{!6}
!xpu.annotations = !{!7}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "case.py", directory: "<run>/cases/U26c")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 1, !"wchar_size", i32 4}
!4 = !{i32 7, !"frame-pointer", i32 2}
!5 = !{!"x86_64-baidu-linux-gnu"}
!6 = !{!"KUNLUNXIN XPU C/C++ Compiler Version 4.0.0, based on clang version 19.1.7 (bdb544dfaf36eaf72cf23af662770754ad34f181)"}
!7 = !{ptr @row_sum, !"kernel", i32 1}
!8 = !DISubprogram(name: "llvm.xpu.svsllp_f", linkageName: "llvm.xpu.svsllp_f", scope: !9, file: !9, line: 296, type: !10, scopeLine: 296, spFlags: DISPFlagOptimized)
!9 = !DIFile(filename: "standard.py", directory: "<run>/rt-ir/triton/language")
!10 = !DISubroutineType(cc: DW_CC_normal, types: !11)
!11 = !{}
!12 = distinct !DISubprogram(name: "row_sum", linkageName: "row_sum", scope: !1, file: !1, line: 13, type: !10, scopeLine: 13, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!13 = !DILocation(line: 14, column: 25, scope: !12)
!14 = !DILocation(line: 21, column: 26, scope: !12)
!15 = !DILocation(line: 26, column: 23, scope: !12)
!16 = !DILocation(line: 28, column: 25, scope: !12)
!17 = !DILocation(line: 296, column: 36, scope: !18, inlinedAt: !19)
!18 = distinct !DILexicalBlockFile(scope: !12, file: !9, discriminator: 0)
!19 = !DILocation(line: 28, column: 37, scope: !20)
!20 = distinct !DILexicalBlockFile(scope: !12, file: !1, discriminator: 0)
!21 = !DILocation(line: 28, column: 13, scope: !12)
!22 = !DILocation(line: 29, column: 16, scope: !12)
!23 = !DILocation(line: 13, scope: !12)
!24 = !DILocation(line: 30, column: 4, scope: !12)
!25 = distinct !{!25, !26}
!26 = !{!"llvm.loop.mustprogress"}
!27 = !{i64 72950}
!28 = distinct !{!28, !26}
