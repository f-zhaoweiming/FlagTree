; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p:32:32-p1:64:64-p2:32:32-p4:32:32-p135:64:64-p134:64:64-p133:32:32-p131:64:64-i1:8:32-i8:8:32-i16:16:32-i64:64:64-f64:64:64-v512:512-a:0:32-n32-S32"
target triple = "xpu3-baidu-none-gnu"

@global_smem = internal unnamed_addr addrspace(2) global [0 x i8] undef, align 8
@_ZN3xpu14XTransSpinLockE = weak hidden addrspace(1) global i32 0, align 4
@llvm.compiler.used = appending global [2 x ptr] [ptr @_ZN3xpu10xtransLockEv, ptr @_ZN3xpu12xtransUnlockEv], section "llvm.metadata"

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare !dbg !8 <16 x float> @llvm.xpu.svsllp_f(i32, <16 x float>) #0

; Function Attrs: nounwind
define dso_local amdgpu_gfx_whole_wave void @reduce_tile(ptr addrspace(1) %0, i32 %1, i32 %2, i64 %3, i64 %4, ptr addrspace(1) writeonly captures(none) %5, i32 %6, i32 %7, i32 %8) local_unnamed_addr #1 !dbg !12 {
  %10 = tail call i32 @llvm.xpu.core_id(), !dbg !13
  %11 = getelementptr float, ptr addrspace(2) @global_smem, i32 %10, !dbg !13
  store float 0.000000e+00, ptr addrspace(2) %11, align 4, !dbg !13
  tail call void @llvm.xpu.mfence.v2(i32 7), !dbg !13
  tail call void @llvm.xpu.csr_set_sync_group(i32 65535), !dbg !13
  %12 = tail call i32 @llvm.xpu.load_param(i32 0)
  %13 = tail call i32 @llvm.xpu.load_param(i32 1)
  %14 = mul i32 %7, %6
  %15 = mul i32 %14, %8
  %16 = icmp slt i32 %12, %15
  br i1 %16, label %.lr.ph, label %._crit_edge

.lr.ph:                                           ; preds = %9
  %17 = lshr i32 %10, 3
  %18 = and i32 %17, 7
  %19 = and i32 %10, 7
  %20 = zext nneg i32 %18 to i64
  %21 = mul i64 %3, %20
  %22 = shl nuw nsw i32 %19, 4
  %23 = zext nneg i32 %22 to i64
  %24 = mul i64 %4, %23
  %25 = add i64 %21, %24
  %26 = sub i32 %2, %22
  %27 = tail call i32 @llvm.smax.i32(i32 %26, i32 0)
  %28 = tail call i32 @llvm.umin.i32(i32 %27, i32 16)
  %29 = icmp slt i32 %18, %1
  %30 = shl i64 %25, 2
  %31 = getelementptr i8, ptr addrspace(1) %0, i64 %30
  %32 = shl nuw nsw i32 %28, 2
  %33 = select i1 %29, i32 %32, i32 0
  %34 = getelementptr float, ptr addrspace(1) %5, i64 %20
  %35 = and i32 %10, -8
  %36 = icmp eq i32 %19, 0
  %37 = getelementptr float, ptr addrspace(2) @global_smem, i32 %35
  %38 = getelementptr i8, ptr addrspace(2) %37, i32 4
  %39 = getelementptr i8, ptr addrspace(2) %37, i32 8
  %40 = getelementptr i8, ptr addrspace(2) %37, i32 12
  %41 = getelementptr i8, ptr addrspace(2) %37, i32 16
  %42 = getelementptr i8, ptr addrspace(2) %37, i32 20
  %43 = getelementptr i8, ptr addrspace(2) %37, i32 24
  %44 = getelementptr i8, ptr addrspace(2) %37, i32 28
  br label %45

45:                                               ; preds = %.lr.ph, %75
  %46 = phi i32 [ %12, %.lr.ph ], [ %77, %75 ]
  %47 = alloca [16 x float], align 4, !dbg !17
  call void @llvm.xpu.gm2lm_v3(ptr nonnull %47, ptr addrspace(1) %31, i32 0, i32 %33), !dbg !17
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %48 = load <16 x float>, ptr %47, align 64, !dbg !18
  %49 = call i32 @llvm.xpu.load_param(i32 2), !dbg !13
  %50 = call <16 x float> @llvm.xpu.svsllp_f(i32 32, <16 x float> %48), !dbg !13
  %51 = fadd <16 x float> %48, %50, !dbg !13
  %52 = call <16 x float> @llvm.xpu.svsllp_f(i32 64, <16 x float> %51), !dbg !13
  %53 = fadd <16 x float> %52, %51, !dbg !13
  %54 = call <16 x float> @llvm.xpu.svsllp_f(i32 128, <16 x float> %53), !dbg !13
  %55 = fadd <16 x float> %54, %53, !dbg !13
  %56 = call <16 x float> @llvm.xpu.svsllp_f(i32 256, <16 x float> %55), !dbg !13
  %57 = fadd <16 x float> %56, %55, !dbg !13
  %58 = extractelement <16 x float> %57, i64 15, !dbg !13
  store float %58, ptr addrspace(2) %11, align 4, !dbg !13
  call void @llvm.xpu.mfence.v2(i32 7), !dbg !13
  call void @llvm.xpu.csr_set_sync_group(i32 65535), !dbg !13
  br i1 %36, label %59, label %75, !dbg !13

59:                                               ; preds = %45
  %60 = load float, ptr addrspace(2) %37, align 8, !dbg !13
  %61 = load float, ptr addrspace(2) %38, align 4, !dbg !13
  %62 = load float, ptr addrspace(2) %39, align 8, !dbg !13
  %63 = load float, ptr addrspace(2) %40, align 4, !dbg !13
  %64 = load float, ptr addrspace(2) %41, align 8, !dbg !13
  %65 = load float, ptr addrspace(2) %42, align 4, !dbg !13
  %66 = load float, ptr addrspace(2) %43, align 8, !dbg !13
  %67 = load float, ptr addrspace(2) %44, align 4, !dbg !13
  %68 = fadd float %60, %61, !dbg !13
  %69 = fadd float %68, %62, !dbg !13
  %70 = fadd float %69, %63, !dbg !13
  %71 = fadd float %70, %64, !dbg !13
  %72 = fadd float %71, %65, !dbg !13
  %73 = fadd float %72, %66, !dbg !13
  %74 = fadd float %73, %67, !dbg !13
  store float %74, ptr addrspace(2) %37, align 8, !dbg !13
  br label %75, !dbg !13

75:                                               ; preds = %59, %45
  call void @llvm.xpu.mfence.v2(i32 7), !dbg !13
  call void @llvm.xpu.csr_set_sync_group(i32 65535), !dbg !13
  %76 = load float, ptr addrspace(2) %37, align 8, !dbg !13
  store float %76, ptr addrspace(1) %34, align 4, !dbg !19
  %77 = add i32 %46, %13
  %78 = icmp slt i32 %77, %15
  br i1 %78, label %45, label %._crit_edge

._crit_edge:                                      ; preds = %75, %9
  ret void, !dbg !20
}

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare i32 @llvm.xpu.core_id() #0

; Function Attrs: nounwind
; Unknown intrinsic
declare void @llvm.xpu.mfence.v2(i32) #2

; Function Attrs: nounwind
; Unknown intrinsic
declare void @llvm.xpu.csr_set_sync_group(i32) #2

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare i32 @llvm.xpu.load_param(i32) #0

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.smax.i32(i32, i32) #3

; Function Attrs: nounwind memory(argmem: readwrite)
; Unknown intrinsic
declare void @llvm.xpu.gm2lm_v3(ptr, ptr addrspace(1), i32, i32) #4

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
  br i1 %cmp.not, label %while.end, label %for.cond.preheader, !llvm.loop !21

for.body:                                         ; preds = %for.cond.preheader, %for.body
  %i.04 = phi i32 [ 0, %for.cond.preheader ], [ %inc, %for.body ]
  tail call void asm sideeffect "nop", ""() #8, !srcloc !23
  %inc = add nuw nsw i32 %i.04, 1
  %exitcond.not = icmp eq i32 %inc, %nop_time.06
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !24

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
attributes #2 = { nounwind }
attributes #3 = { mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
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
!1 = !DIFile(filename: "case.py", directory: "<run>/cases/U26e")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 1, !"wchar_size", i32 4}
!4 = !{i32 7, !"frame-pointer", i32 2}
!5 = !{!"x86_64-baidu-linux-gnu"}
!6 = !{!"KUNLUNXIN XPU C/C++ Compiler Version 4.0.0, based on clang version 19.1.7 (bdb544dfaf36eaf72cf23af662770754ad34f181)"}
!7 = !{ptr @reduce_tile, !"kernel", i32 1}
!8 = !DISubprogram(name: "llvm.xpu.svsllp_f", linkageName: "llvm.xpu.svsllp_f", scope: !9, file: !9, line: 296, type: !10, scopeLine: 296, spFlags: DISPFlagOptimized)
!9 = !DIFile(filename: "standard.py", directory: "<run>/rt-ir/triton/language")
!10 = !DISubroutineType(cc: DW_CC_normal, types: !11)
!11 = !{}
!12 = distinct !DISubprogram(name: "reduce_tile", linkageName: "reduce_tile", scope: !1, file: !1, line: 10, type: !10, scopeLine: 10, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!13 = !DILocation(line: 296, column: 36, scope: !14, inlinedAt: !15)
!14 = distinct !DILexicalBlockFile(scope: !12, file: !9, discriminator: 0)
!15 = !DILocation(line: 18, column: 55, scope: !16)
!16 = distinct !DILexicalBlockFile(scope: !12, file: !1, discriminator: 0)
!17 = !DILocation(line: 10, scope: !12)
!18 = !DILocation(line: 16, column: 21, scope: !12)
!19 = !DILocation(line: 18, column: 40, scope: !12)
!20 = !DILocation(line: 17, column: 4, scope: !12)
!21 = distinct !{!21, !22}
!22 = !{!"llvm.loop.mustprogress"}
!23 = !{i64 72950}
!24 = distinct !{!24, !22}
