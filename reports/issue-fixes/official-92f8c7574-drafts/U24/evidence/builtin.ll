; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p:32:32-p1:64:64-p2:32:32-p4:32:32-p135:64:64-p134:64:64-p133:32:32-p131:64:64-i1:8:32-i8:8:32-i16:16:32-i64:64:64-f64:64:64-v512:512-a:0:32-n32-S32"
target triple = "xpu3-baidu-none-gnu"

; Function Attrs: nounwind
define dso_local amdgpu_gfx_whole_wave void @silu(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4) local_unnamed_addr #0 !dbg !4 {
  %6 = tail call i32 @llvm.xpu.load_param(i32 0)
  %7 = tail call i32 @llvm.xpu.load_param(i32 1)
  %8 = mul i32 %3, %2
  %9 = mul i32 %8, %4
  %10 = tail call i32 @llvm.xpu.load_param(i32 2)
  %11 = tail call i32 @llvm.xpu.core_id()
  %12 = shl i32 %11, 7
  %13 = icmp slt i32 %6, %9
  br i1 %13, label %.lr.ph, label %._crit_edge

.lr.ph:                                           ; preds = %5, %.lr.ph
  %14 = phi i32 [ %70, %.lr.ph ], [ %6, %5 ]
  %15 = sdiv i32 %14, %4
  %16 = sdiv i32 %15, %3
  %17 = alloca [128 x float], align 4, !dbg !7
  %18 = shl i32 %16, 13, !dbg !8
  %19 = add i32 %18, %12, !dbg !9
  %20 = sext i32 %19 to i64, !dbg !10
  %21 = getelementptr float, ptr addrspace(1) %0, i64 %20, !dbg !10
  call void @llvm.xpu.gm2lm_v3(ptr nonnull %17, ptr addrspace(1) %21, i32 0, i32 512), !dbg !7
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !7
  %22 = load <16 x float>, ptr %17, align 64, !dbg !7
  %23 = getelementptr inbounds nuw i8, ptr %17, i32 64, !dbg !7
  %24 = load <16 x float>, ptr %23, align 64, !dbg !7
  %25 = getelementptr inbounds nuw i8, ptr %17, i32 128, !dbg !7
  %26 = load <16 x float>, ptr %25, align 64, !dbg !7
  %27 = getelementptr inbounds nuw i8, ptr %17, i32 192, !dbg !7
  %28 = load <16 x float>, ptr %27, align 64, !dbg !7
  %29 = getelementptr inbounds nuw i8, ptr %17, i32 256, !dbg !7
  %30 = load <16 x float>, ptr %29, align 64, !dbg !7
  %31 = getelementptr inbounds nuw i8, ptr %17, i32 320, !dbg !7
  %32 = load <16 x float>, ptr %31, align 64, !dbg !7
  %33 = getelementptr inbounds nuw i8, ptr %17, i32 384, !dbg !7
  %34 = load <16 x float>, ptr %33, align 64, !dbg !7
  %35 = getelementptr inbounds nuw i8, ptr %17, i32 448, !dbg !7
  %36 = load <16 x float>, ptr %35, align 64, !dbg !7
  %37 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %22) #3, !dbg !11
  %38 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %24) #3, !dbg !11
  %39 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %26) #3, !dbg !11
  %40 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %28) #3, !dbg !11
  %41 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %30) #3, !dbg !11
  %42 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %32) #3, !dbg !11
  %43 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %34) #3, !dbg !11
  %44 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %36) #3, !dbg !11
  %45 = call <16 x float> @llvm.exp2.v16f32(<16 x float> %37), !dbg !12
  %46 = call <16 x float> @llvm.exp2.v16f32(<16 x float> %38), !dbg !12
  %47 = call <16 x float> @llvm.exp2.v16f32(<16 x float> %39), !dbg !12
  %48 = call <16 x float> @llvm.exp2.v16f32(<16 x float> %40), !dbg !12
  %49 = call <16 x float> @llvm.exp2.v16f32(<16 x float> %41), !dbg !12
  %50 = call <16 x float> @llvm.exp2.v16f32(<16 x float> %42), !dbg !12
  %51 = call <16 x float> @llvm.exp2.v16f32(<16 x float> %43), !dbg !12
  %52 = call <16 x float> @llvm.exp2.v16f32(<16 x float> %44), !dbg !12
  %53 = getelementptr float, ptr addrspace(1) %1, i64 %20, !dbg !13
  %54 = call <16 x float> asm "vadd.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 1.000000e+00, <16 x float> %45) #3, !dbg !14
  %55 = call <16 x float> asm "vadd.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 1.000000e+00, <16 x float> %46) #3, !dbg !14
  %56 = call <16 x float> asm "vadd.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 1.000000e+00, <16 x float> %47) #3, !dbg !14
  %57 = call <16 x float> asm "vadd.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 1.000000e+00, <16 x float> %48) #3, !dbg !14
  %58 = call <16 x float> asm "vadd.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 1.000000e+00, <16 x float> %49) #3, !dbg !14
  %59 = call <16 x float> asm "vadd.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 1.000000e+00, <16 x float> %50) #3, !dbg !14
  %60 = call <16 x float> asm "vadd.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 1.000000e+00, <16 x float> %51) #3, !dbg !14
  %61 = call <16 x float> asm "vadd.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 1.000000e+00, <16 x float> %52) #3, !dbg !14
  %62 = fdiv <16 x float> %22, %54, !dbg !15
  %63 = fdiv <16 x float> %24, %55, !dbg !15
  %64 = fdiv <16 x float> %26, %56, !dbg !15
  %65 = fdiv <16 x float> %28, %57, !dbg !15
  %66 = fdiv <16 x float> %30, %58, !dbg !15
  %67 = fdiv <16 x float> %32, %59, !dbg !15
  %68 = fdiv <16 x float> %34, %60, !dbg !15
  %69 = fdiv <16 x float> %36, %61, !dbg !15
  store <16 x float> %62, ptr %17, align 64, !dbg !16
  store <16 x float> %63, ptr %23, align 64, !dbg !16
  store <16 x float> %64, ptr %25, align 64, !dbg !16
  store <16 x float> %65, ptr %27, align 64, !dbg !16
  store <16 x float> %66, ptr %29, align 64, !dbg !16
  store <16 x float> %67, ptr %31, align 64, !dbg !16
  store <16 x float> %68, ptr %33, align 64, !dbg !16
  store <16 x float> %69, ptr %35, align 64, !dbg !16
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !16
  call void @llvm.xpu.lm2gm_v3(ptr addrspace(1) %53, ptr nonnull %17, i32 0, i32 512), !dbg !16
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !16
  %70 = add i32 %14, %7
  %71 = icmp slt i32 %70, %9
  br i1 %71, label %.lr.ph, label %._crit_edge

._crit_edge:                                      ; preds = %.lr.ph, %5
  ret void, !dbg !17
}

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare i32 @llvm.xpu.load_param(i32) #1

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare i32 @llvm.xpu.core_id() #1

; Function Attrs: nounwind memory(argmem: readwrite)
; Unknown intrinsic
declare void @llvm.xpu.gm2lm_v3(ptr, ptr addrspace(1), i32, i32) #2

; Function Attrs: nounwind
; Unknown intrinsic
declare void @llvm.xpu.mfence.v2(i32) #3

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare <16 x float> @llvm.exp2.v16f32(<16 x float>) #4

; Function Attrs: nounwind memory(argmem: readwrite)
; Unknown intrinsic
declare void @llvm.xpu.lm2gm_v3(ptr addrspace(1), ptr, i32, i32) #2

attributes #0 = { nounwind "correctly-rounded-divide-sqrt-fp-math"="false" "disable-tail-calls"="false" "frame-pointer"="all" "less-precise-fpmad"="false" "min-legal-vector-width"="0" "no-infs-fp-math"="false" "no-jump-tables"="false" "no-nans-fp-math"="false" "no-signed-zeros-fp-math"="false" "no-trapping-math"="false" "stack-protector-buffer-size"="8" "target-cpu"="xpu3" "unsafe-fp-math"="false" "use-soft-float"="false" }
attributes #1 = { nofree nosync nounwind memory(none) }
attributes #2 = { nounwind memory(argmem: readwrite) }
attributes #3 = { nounwind }
attributes #4 = { mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}
!xpu.annotations = !{!3}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "case.py", directory: "<run>/cases/U24")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{ptr @silu, !"kernel", i32 1}
!4 = distinct !DISubprogram(name: "silu", linkageName: "silu", scope: !1, file: !1, line: 24, type: !5, scopeLine: 24, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!5 = !DISubroutineType(cc: DW_CC_normal, types: !6)
!6 = !{}
!7 = !DILocation(line: 26, column: 14, scope: !4)
!8 = !DILocation(line: 25, column: 23, scope: !4)
!9 = !DILocation(line: 25, column: 25, scope: !4)
!10 = !DILocation(line: 26, column: 16, scope: !4)
!11 = !DILocation(line: 28, column: 19, scope: !4)
!12 = !DILocation(line: 28, column: 18, scope: !4)
!13 = !DILocation(line: 29, column: 17, scope: !4)
!14 = !DILocation(line: 29, column: 25, scope: !4)
!15 = !DILocation(line: 29, column: 22, scope: !4)
!16 = !DILocation(line: 29, column: 19, scope: !4)
!17 = !DILocation(line: 29, column: 4, scope: !4)
