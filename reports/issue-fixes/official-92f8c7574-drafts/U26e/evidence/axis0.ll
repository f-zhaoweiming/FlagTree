; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p:32:32-p1:64:64-p2:32:32-p4:32:32-p135:64:64-p134:64:64-p133:32:32-p131:64:64-i1:8:32-i8:8:32-i16:16:32-i64:64:64-f64:64:64-v512:512-a:0:32-n32-S32"
target triple = "xpu3-baidu-none-gnu"

; Function Attrs: nounwind
define dso_local amdgpu_gfx_whole_wave void @reduce_tile(ptr addrspace(1) %0, i32 %1, i32 %2, i64 %3, i64 %4, ptr addrspace(1) writeonly captures(none) %5, i32 %6, i32 %7, i32 %8) local_unnamed_addr #0 !dbg !4 {
  %10 = tail call i32 @llvm.xpu.load_param(i32 0)
  %11 = tail call i32 @llvm.xpu.load_param(i32 1)
  %12 = mul i32 %7, %6
  %13 = mul i32 %12, %8
  %14 = icmp slt i32 %10, %13
  br i1 %14, label %.lr.ph, label %._crit_edge

.lr.ph:                                           ; preds = %9
  %15 = tail call i32 @llvm.xpu.core_id()
  %16 = shl i32 %15, 1
  %17 = and i32 %16, 126
  %18 = srem i32 %15, 64
  %19 = shl nsw i32 %18, 4
  %20 = lshr i32 %19, 7
  %21 = and i32 %19, 112
  %22 = zext nneg i32 %20 to i64
  %23 = mul i64 %3, %22
  %24 = zext nneg i32 %21 to i64
  %25 = mul i64 %4, %24
  %26 = add i64 %23, %25
  %27 = sub i32 %2, %21
  %28 = tail call i32 @llvm.smax.i32(i32 %27, i32 0)
  %29 = tail call i32 @llvm.umin.i32(i32 %28, i32 16)
  %30 = icmp slt i32 %20, %1
  %31 = shl i64 %26, 2
  %32 = getelementptr i8, ptr addrspace(1) %0, i64 %31
  %33 = shl nuw nsw i32 %29, 2
  %34 = select i1 %30, i32 %33, i32 0
  %35 = zext nneg i32 %17 to i64
  %36 = getelementptr float, ptr addrspace(1) %5, i64 %35
  %37 = getelementptr i8, ptr addrspace(1) %36, i64 4
  br label %38

38:                                               ; preds = %.lr.ph, %38
  %39 = phi i32 [ %10, %.lr.ph ], [ %87, %38 ]
  %40 = alloca [16 x float], align 4, !dbg !7
  %41 = getelementptr inbounds nuw i8, ptr %40, i32 4, !dbg !7
  %42 = getelementptr inbounds nuw i8, ptr %40, i32 8, !dbg !7
  %43 = getelementptr inbounds nuw i8, ptr %40, i32 12, !dbg !7
  %44 = getelementptr inbounds nuw i8, ptr %40, i32 16, !dbg !7
  %45 = getelementptr inbounds nuw i8, ptr %40, i32 20, !dbg !7
  %46 = getelementptr inbounds nuw i8, ptr %40, i32 24, !dbg !7
  %47 = getelementptr inbounds nuw i8, ptr %40, i32 28, !dbg !7
  %48 = getelementptr inbounds nuw i8, ptr %40, i32 32, !dbg !7
  %49 = getelementptr inbounds nuw i8, ptr %40, i32 36, !dbg !7
  %50 = getelementptr inbounds nuw i8, ptr %40, i32 40, !dbg !7
  %51 = getelementptr inbounds nuw i8, ptr %40, i32 44, !dbg !7
  %52 = getelementptr inbounds nuw i8, ptr %40, i32 48, !dbg !7
  %53 = getelementptr inbounds nuw i8, ptr %40, i32 52, !dbg !7
  %54 = getelementptr inbounds nuw i8, ptr %40, i32 56, !dbg !7
  %55 = getelementptr inbounds nuw i8, ptr %40, i32 60, !dbg !7
  call void @llvm.xpu.gm2lm_v3(ptr nonnull %40, ptr addrspace(1) %32, i32 0, i32 %34), !dbg !7
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !7
  %56 = load float, ptr %40, align 4, !dbg !8
  %57 = load float, ptr %41, align 4, !dbg !8
  %58 = load float, ptr %42, align 4, !dbg !8
  %59 = load float, ptr %43, align 4, !dbg !8
  %60 = load float, ptr %44, align 4, !dbg !8
  %61 = load float, ptr %45, align 4, !dbg !8
  %62 = load float, ptr %46, align 4, !dbg !8
  %63 = load float, ptr %47, align 4, !dbg !8
  %64 = load float, ptr %48, align 4, !dbg !8
  %65 = load float, ptr %49, align 4, !dbg !8
  %66 = load float, ptr %50, align 4, !dbg !8
  %67 = load float, ptr %51, align 4, !dbg !8
  %68 = load float, ptr %52, align 4, !dbg !8
  %69 = load float, ptr %53, align 4, !dbg !8
  %70 = load float, ptr %54, align 4, !dbg !8
  %71 = load float, ptr %55, align 4, !dbg !8
  %72 = call i32 @llvm.xpu.load_param(i32 2), !dbg !9
  %73 = fadd float %56, %58, !dbg !14
  %74 = fadd float %57, %59, !dbg !14
  %75 = fadd float %73, %60, !dbg !14
  %76 = fadd float %74, %61, !dbg !14
  %77 = fadd float %75, %62, !dbg !14
  %78 = fadd float %76, %63, !dbg !14
  %79 = fadd float %77, %64, !dbg !14
  %80 = fadd float %78, %65, !dbg !14
  %81 = fadd float %79, %66, !dbg !14
  %82 = fadd float %80, %67, !dbg !14
  %83 = fadd float %81, %68, !dbg !14
  %84 = fadd float %82, %69, !dbg !14
  %85 = fadd float %83, %70, !dbg !14
  %86 = fadd float %84, %71, !dbg !14
  store float %85, ptr addrspace(1) %36, align 4, !dbg !15
  store float %86, ptr addrspace(1) %37, align 4, !dbg !15
  %87 = add i32 %39, %11
  %88 = icmp slt i32 %87, %13
  br i1 %88, label %38, label %._crit_edge

._crit_edge:                                      ; preds = %38, %9
  ret void, !dbg !16
}

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare i32 @llvm.xpu.load_param(i32) #1

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare i32 @llvm.xpu.core_id() #1

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.smax.i32(i32, i32) #2

; Function Attrs: nounwind memory(argmem: readwrite)
; Unknown intrinsic
declare void @llvm.xpu.gm2lm_v3(ptr, ptr addrspace(1), i32, i32) #3

; Function Attrs: nounwind
; Unknown intrinsic
declare void @llvm.xpu.mfence.v2(i32) #4

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.umin.i32(i32, i32) #5

attributes #0 = { nounwind "correctly-rounded-divide-sqrt-fp-math"="false" "disable-tail-calls"="false" "frame-pointer"="all" "less-precise-fpmad"="false" "min-legal-vector-width"="0" "no-infs-fp-math"="false" "no-jump-tables"="false" "no-nans-fp-math"="false" "no-signed-zeros-fp-math"="false" "no-trapping-math"="false" "stack-protector-buffer-size"="8" "target-cpu"="xpu3" "unsafe-fp-math"="false" "use-soft-float"="false" }
attributes #1 = { nofree nosync nounwind memory(none) }
attributes #2 = { mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { nounwind memory(argmem: readwrite) }
attributes #4 = { nounwind }
attributes #5 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}
!xpu.annotations = !{!3}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "case.py", directory: "<run>/cases/U26e")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{ptr @reduce_tile, !"kernel", i32 1}
!4 = distinct !DISubprogram(name: "reduce_tile", linkageName: "reduce_tile", scope: !1, file: !1, line: 10, type: !5, scopeLine: 10, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!5 = !DISubroutineType(cc: DW_CC_normal, types: !6)
!6 = !{}
!7 = !DILocation(line: 10, scope: !4)
!8 = !DILocation(line: 16, column: 21, scope: !4)
!9 = !DILocation(line: 296, column: 36, scope: !10, inlinedAt: !12)
!10 = distinct !DILexicalBlockFile(scope: !4, file: !11, discriminator: 0)
!11 = !DIFile(filename: "standard.py", directory: "<run>/rt-ir/triton/language")
!12 = !DILocation(line: 20, column: 57, scope: !13)
!13 = distinct !DILexicalBlockFile(scope: !4, file: !1, discriminator: 0)
!14 = !DILocation(line: 263, column: 15, scope: !10, inlinedAt: !9)
!15 = !DILocation(line: 20, column: 42, scope: !4)
!16 = !DILocation(line: 17, column: 4, scope: !4)
