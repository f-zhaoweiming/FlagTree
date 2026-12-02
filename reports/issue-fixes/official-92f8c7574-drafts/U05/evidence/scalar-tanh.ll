; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p:32:32-p1:64:64-p2:32:32-p4:32:32-p135:64:64-p134:64:64-p133:32:32-p131:64:64-i1:8:32-i8:8:32-i16:16:32-i64:64:64-f64:64:64-v512:512-a:0:32-n32-S32"
target triple = "xpu3-baidu-none-gnu"

@_ZN3xpu14XTransSpinLockE = weak hidden addrspace(1) global i32 0, align 4
@llvm.compiler.used = appending global [2 x ptr] [ptr @_ZN3xpu10xtransLockEv, ptr @_ZN3xpu12xtransUnlockEv], section "llvm.metadata"

; Function Attrs: nounwind
define dso_local amdgpu_gfx_whole_wave void @_regular(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4) local_unnamed_addr #0 !dbg !8 {
  %6 = tail call i32 @llvm.xpu.load_param(i32 0)
  %7 = tail call i32 @llvm.xpu.load_param(i32 1)
  %8 = mul i32 %3, %2
  %9 = mul i32 %8, %4
  %10 = tail call i32 @llvm.xpu.load_param(i32 2)
  %11 = tail call i32 @llvm.xpu.core_id()
  %12 = shl i32 %11, 1
  %13 = sext i32 %12 to i64, !dbg !11
  %14 = getelementptr float, ptr addrspace(1) %1, i64 %13, !dbg !11
  %15 = getelementptr float, ptr addrspace(1) %0, i64 %13, !dbg !12
  %16 = icmp slt i32 %6, %9
  br i1 %16, label %.lr.ph, label %._crit_edge

.lr.ph:                                           ; preds = %5, %.lr.ph
  %17 = phi i32 [ %24, %.lr.ph ], [ %6, %5 ]
  %18 = alloca [16 x float], align 4, !dbg !13
  call void @llvm.xpu.gm2lm_v3(ptr nonnull %18, ptr addrspace(1) %15, i32 0, i32 8), !dbg !13
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !13
  %19 = load float, ptr %18, align 4, !dbg !13
  %20 = getelementptr inbounds nuw i8, ptr %18, i32 4, !dbg !13
  %21 = load float, ptr %20, align 4, !dbg !13
  %22 = call noundef float @llvm.xpu.exp2f(float %19), !dbg !14
  %div.i = fdiv float 1.000000e+00, %22, !dbg !14
  %sub.i = fsub float %22, %div.i, !dbg !14
  %add.i = fadd float %22, %div.i, !dbg !14
  %div2.i = fdiv float %sub.i, %add.i, !dbg !14
  %23 = call noundef float @llvm.xpu.exp2f(float %21), !dbg !14
  %div.i1 = fdiv float 1.000000e+00, %23, !dbg !14
  %sub.i2 = fsub float %23, %div.i1, !dbg !14
  %add.i3 = fadd float %23, %div.i1, !dbg !14
  %div2.i4 = fdiv float %sub.i2, %add.i3, !dbg !14
  store float %div2.i, ptr %18, align 4, !dbg !15
  store float %div2.i4, ptr %20, align 4, !dbg !15
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !15
  call void @llvm.xpu.lm2gm_v3(ptr addrspace(1) %14, ptr nonnull %18, i32 0, i32 8), !dbg !15
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !15
  %24 = add i32 %17, %7
  %25 = icmp slt i32 %24, %9
  br i1 %25, label %.lr.ph, label %._crit_edge

._crit_edge:                                      ; preds = %.lr.ph, %5
  ret void, !dbg !16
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

; Function Attrs: nounwind memory(argmem: readwrite)
; Unknown intrinsic
declare void @llvm.xpu.lm2gm_v3(ptr addrspace(1), ptr, i32, i32) #2

; Function Attrs: convergent mustprogress nounwind
define internal void @_ZN3xpu10xtransLockEv() #4 {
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
  br i1 %cmp.not, label %while.end, label %for.cond.preheader, !llvm.loop !17

for.body:                                         ; preds = %for.cond.preheader, %for.body
  %i.04 = phi i32 [ 0, %for.cond.preheader ], [ %inc, %for.body ]
  tail call void asm sideeffect "nop", ""() #6, !srcloc !19
  %inc = add nuw nsw i32 %i.04, 1
  %exitcond.not = icmp eq i32 %inc, %nop_time.06
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !20

while.end:                                        ; preds = %for.cond.cleanup, %entry
  ret void
}

; Function Attrs: alwaysinline mustprogress nounwind memory(readwrite, argmem: none, inaccessiblemem: none, target_mem0: none, target_mem1: none)
define internal void @_ZN3xpu12xtransUnlockEv() #5 {
entry:
  %0 = tail call i32 @llvm.xpu.amoswap(i32 0, ptr addrspace(1) @_ZN3xpu14XTransSpinLockE)
  ret void
}

; Function Attrs: nounwind memory(argmem: readwrite)
; Unknown intrinsic
declare i32 @llvm.xpu.amoswap(i32, ptr addrspace(1)) #2

; Function Attrs: nounwind memory(argmem: readwrite)
; Unknown intrinsic
declare i32 @llvm.xpu.amoadd(i32, ptr addrspace(1)) #2

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare float @llvm.xpu.exp2f(float) #1

attributes #0 = { nounwind "correctly-rounded-divide-sqrt-fp-math"="false" "disable-tail-calls"="false" "frame-pointer"="all" "less-precise-fpmad"="false" "min-legal-vector-width"="0" "no-infs-fp-math"="false" "no-jump-tables"="false" "no-nans-fp-math"="false" "no-signed-zeros-fp-math"="false" "no-trapping-math"="false" "stack-protector-buffer-size"="8" "target-cpu"="xpu3" "unsafe-fp-math"="false" "use-soft-float"="false" }
attributes #1 = { nofree nosync nounwind memory(none) }
attributes #2 = { nounwind memory(argmem: readwrite) }
attributes #3 = { nounwind }
attributes #4 = { convergent mustprogress nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #5 = { alwaysinline mustprogress nounwind memory(readwrite, argmem: none, inaccessiblemem: none, target_mem0: none, target_mem1: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #6 = { convergent nounwind }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4}
!xpu.host.triple = !{!5}
!llvm.ident = !{!6}
!xpu.annotations = !{!7}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "regression.py", directory: "<run>/cases/U05")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 1, !"wchar_size", i32 4}
!4 = !{i32 7, !"frame-pointer", i32 2}
!5 = !{!"x86_64-baidu-linux-gnu"}
!6 = !{!"KUNLUNXIN XPU C/C++ Compiler Version 4.0.0, based on clang version 19.1.7 (bdb544dfaf36eaf72cf23af662770754ad34f181)"}
!7 = !{ptr @_regular, !"kernel", i32 1}
!8 = distinct !DISubprogram(name: "_regular", linkageName: "_regular", scope: !1, file: !1, line: 12, type: !9, scopeLine: 12, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!9 = !DISubroutineType(cc: DW_CC_normal, types: !10)
!10 = !{}
!11 = !DILocation(line: 14, column: 19, scope: !8)
!12 = !DILocation(line: 14, column: 51, scope: !8)
!13 = !DILocation(line: 14, column: 45, scope: !8)
!14 = !DILocation(line: 14, column: 37, scope: !8)
!15 = !DILocation(line: 14, column: 22, scope: !8)
!16 = !DILocation(line: 14, column: 4, scope: !8)
!17 = distinct !{!17, !18}
!18 = !{!"llvm.loop.mustprogress"}
!19 = !{i64 72950}
!20 = distinct !{!20, !18}
