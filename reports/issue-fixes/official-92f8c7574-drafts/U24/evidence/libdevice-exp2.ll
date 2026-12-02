; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p:32:32-p1:64:64-p2:32:32-p4:32:32-p135:64:64-p134:64:64-p133:32:32-p131:64:64-i1:8:32-i8:8:32-i16:16:32-i64:64:64-f64:64:64-v512:512-a:0:32-n32-S32"
target triple = "xpu3-baidu-none-gnu"

@__const._ZN3xpu5exp2fEf.T = private unnamed_addr addrspace(1) constant [32 x i64] [i64 4607182418800017408, i64 4607140297302181236, i64 4607100335213349135, i64 4607062579818421073, i64 4607027079437701499, i64 4606993883449571754, i64 4606963042313658936, i64 4606934607594512097, i64 4606908631985796885, i64 4606885169335019979, i64 4606864274668794914, i64 4606846004218661165, i64 4606830415447468583, i64 4606817567076339586, i64 4606807519112221737, i64 4606800332876043653, i64 4606796071031487437, i64 4606794797614391156, i64 4606796578062795143, i64 4606801479247646227, i64 4606809569504174299, i64 4606820918663955941, i64 4606835598087680144, i64 4606853680698631517, i64 4606875241016906669, i64 4606900355194379847, i64 4606929101050434204, i64 4606961558108475497, i64 4606997807633245319, i64 4607037932668951391, i64 4607082018078232794, i64 4607130150581978432], align 16
@_ZN3xpu14XTransSpinLockE = weak hidden addrspace(1) global i32 0, align 4
@llvm.compiler.used = appending global [2 x ptr] [ptr @_ZN3xpu10xtransLockEv, ptr @_ZN3xpu12xtransUnlockEv], section "llvm.metadata"

; Function Attrs: nounwind
define dso_local amdgpu_gfx_whole_wave void @silu(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4) local_unnamed_addr #0 !dbg !8 {
  %6 = tail call i32 @llvm.xpu.load_param(i32 0)
  %7 = tail call i32 @llvm.xpu.load_param(i32 1)
  %8 = mul i32 %3, %2
  %9 = mul i32 %8, %4
  %10 = tail call i32 @llvm.xpu.load_param(i32 2)
  %11 = tail call i32 @llvm.xpu.core_id()
  %12 = shl i32 %11, 7
  %13 = icmp slt i32 %6, %9
  br i1 %13, label %.lr.ph, label %._crit_edge

.lr.ph:                                           ; preds = %5, %51
  %14 = phi i32 [ %53, %51 ], [ %6, %5 ]
  %15 = sdiv i32 %14, %4
  %16 = sdiv i32 %15, %3
  %17 = alloca [128 x float], align 4, !dbg !11
  %18 = shl i32 %16, 13, !dbg !12
  %19 = add i32 %18, %12, !dbg !13
  %20 = sext i32 %19 to i64, !dbg !14
  %21 = getelementptr float, ptr addrspace(1) %0, i64 %20, !dbg !14
  call void @llvm.xpu.gm2lm_v3(ptr nonnull %17, ptr addrspace(1) %21, i32 0, i32 512), !dbg !11
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !11
  br label %22, !dbg !15

22:                                               ; preds = %.lr.ph, %_ZN3xpu5exp2fEf.exit29
  %23 = phi i32 [ 0, %.lr.ph ], [ %50, %_ZN3xpu5exp2fEf.exit29 ]
  %.idx = shl nuw nsw i32 %23, 3, !dbg !11
  %24 = getelementptr i8, ptr %17, i32 %.idx, !dbg !11
  %25 = load float, ptr %24, align 4, !dbg !11
  %26 = getelementptr i8, ptr %24, i32 4, !dbg !11
  %27 = load float, ptr %26, align 4, !dbg !11
  %28 = fsub float 0.000000e+00, %25, !dbg !16
  %29 = fsub float 0.000000e+00, %27, !dbg !16
  %30 = fmul float %28, 0x3FF7154760000000, !dbg !17
  %31 = fmul float %29, 0x3FF7154760000000, !dbg !17
  %conv1.i = fpext float %30 to double, !dbg !18
  %32 = bitcast double %conv1.i to i64, !dbg !18
  %shr.i.i = lshr i64 %32, 52, !dbg !18
  %conv.i.i = trunc nuw nsw i64 %shr.i.i to i32, !dbg !18
  %and.i = and i32 %conv.i.i, 2047, !dbg !18
  %cmp.not.i = icmp samesign ult i32 %and.i, 1030, !dbg !18
  br i1 %cmp.not.i, label %if.end19.i, label %if.then.i, !dbg !18, !prof !19

if.then.i:                                        ; preds = %22
  %cmp7.i = fcmp oeq float %30, 0xFFF0000000000000, !dbg !18
  br i1 %cmp7.i, label %_ZN3xpu5exp2fEf.exit, label %if.end.i, !dbg !18

if.end.i:                                         ; preds = %if.then.i
  %cmp10.not.not.i = icmp eq i32 %and.i, 2047, !dbg !18
  br i1 %cmp10.not.not.i, label %if.then11.i, label %if.end12.i, !dbg !18

if.then11.i:                                      ; preds = %if.end.i
  %add.i = fadd float %30, %30, !dbg !18
  br label %_ZN3xpu5exp2fEf.exit, !dbg !18

if.end12.i:                                       ; preds = %if.end.i
  %cmp13.i = fcmp ule float %30, 0.000000e+00, !dbg !18
  %cmp16.i = fcmp ugt float %30, -1.500000e+02, !dbg !18
  %or.cond.i = and i1 %cmp13.i, %cmp16.i, !dbg !18
  br i1 %or.cond.i, label %if.end19.i, label %_ZN3xpu5exp2fEf.exit, !dbg !18

if.end19.i:                                       ; preds = %if.end12.i, %22
  %add20.i = fadd double %conv1.i, 0x42E8000000000000, !dbg !18
  %33 = bitcast double %add20.i to i64, !dbg !18
  %sub.i = fadd double %add20.i, 0xC2E8000000000000, !dbg !18
  %sub23.i = fsub double %conv1.i, %sub.i, !dbg !18
  %rem.i = and i64 %33, 31, !dbg !18
  %arrayidx.i = getelementptr inbounds nuw i64, ptr addrspace(1) @__const._ZN3xpu5exp2fEf.T, i64 %rem.i, !dbg !18
  %34 = load i64, ptr addrspace(1) %arrayidx.i, align 8, !dbg !18, !tbaa !20
  %shl.i = shl i64 %33, 47, !dbg !18
  %add25.i = add i64 %34, %shl.i, !dbg !18
  %35 = bitcast i64 %add25.i to double, !dbg !18
  %36 = call double @llvm.fmuladd.f64(double %sub23.i, double 0x3FAC6AF84B912394, double 0x3FCEBFCE50FAC4F3), !dbg !18
  %mul.i = fmul double %sub23.i, %sub23.i, !dbg !18
  %37 = call double @llvm.fmuladd.f64(double %sub23.i, double 0x3FE62E42FF0C52D6, double 1.000000e+00), !dbg !18
  %38 = call double @llvm.fmuladd.f64(double %36, double %mul.i, double %37), !dbg !18
  %mul29.i = fmul double %38, %35, !dbg !18
  %conv30.i = fptrunc double %mul29.i to float, !dbg !18
  br label %_ZN3xpu5exp2fEf.exit, !dbg !18

_ZN3xpu5exp2fEf.exit:                             ; preds = %if.then.i, %if.then11.i, %if.end12.i, %if.end19.i
  %retval.0.i = phi float [ %add.i, %if.then11.i ], [ %conv30.i, %if.end19.i ], [ 0.000000e+00, %if.then.i ], [ 0.000000e+00, %if.end12.i ], !dbg !18
  %conv1.i2 = fpext float %31 to double, !dbg !18
  %39 = bitcast double %conv1.i2 to i64, !dbg !18
  %shr.i.i3 = lshr i64 %39, 52, !dbg !18
  %conv.i.i4 = trunc nuw nsw i64 %shr.i.i3 to i32, !dbg !18
  %and.i5 = and i32 %conv.i.i4, 2047, !dbg !18
  %cmp.not.i6 = icmp samesign ult i32 %and.i5, 1030, !dbg !18
  br i1 %cmp.not.i6, label %if.end19.i16, label %if.then.i7, !dbg !18, !prof !19

if.then.i7:                                       ; preds = %_ZN3xpu5exp2fEf.exit
  %cmp7.i8 = fcmp oeq float %31, 0xFFF0000000000000, !dbg !18
  br i1 %cmp7.i8, label %_ZN3xpu5exp2fEf.exit29, label %if.end.i9, !dbg !18

if.end.i9:                                        ; preds = %if.then.i7
  %cmp10.not.not.i10 = icmp eq i32 %and.i5, 2047, !dbg !18
  br i1 %cmp10.not.not.i10, label %if.then11.i27, label %if.end12.i11, !dbg !18

if.then11.i27:                                    ; preds = %if.end.i9
  %add.i28 = fadd float %31, %31, !dbg !18
  br label %_ZN3xpu5exp2fEf.exit29, !dbg !18

if.end12.i11:                                     ; preds = %if.end.i9
  %cmp13.i12 = fcmp ule float %31, 0.000000e+00, !dbg !18
  %cmp16.i13 = fcmp ugt float %31, -1.500000e+02, !dbg !18
  %or.cond.i14 = and i1 %cmp13.i12, %cmp16.i13, !dbg !18
  br i1 %or.cond.i14, label %if.end19.i16, label %_ZN3xpu5exp2fEf.exit29, !dbg !18

if.end19.i16:                                     ; preds = %if.end12.i11, %_ZN3xpu5exp2fEf.exit
  %add20.i17 = fadd double %conv1.i2, 0x42E8000000000000, !dbg !18
  %40 = bitcast double %add20.i17 to i64, !dbg !18
  %sub.i18 = fadd double %add20.i17, 0xC2E8000000000000, !dbg !18
  %sub23.i19 = fsub double %conv1.i2, %sub.i18, !dbg !18
  %rem.i20 = and i64 %40, 31, !dbg !18
  %arrayidx.i21 = getelementptr inbounds nuw i64, ptr addrspace(1) @__const._ZN3xpu5exp2fEf.T, i64 %rem.i20, !dbg !18
  %41 = load i64, ptr addrspace(1) %arrayidx.i21, align 8, !dbg !18, !tbaa !20
  %shl.i22 = shl i64 %40, 47, !dbg !18
  %add25.i23 = add i64 %41, %shl.i22, !dbg !18
  %42 = bitcast i64 %add25.i23 to double, !dbg !18
  %43 = call double @llvm.fmuladd.f64(double %sub23.i19, double 0x3FAC6AF84B912394, double 0x3FCEBFCE50FAC4F3), !dbg !18
  %mul.i24 = fmul double %sub23.i19, %sub23.i19, !dbg !18
  %44 = call double @llvm.fmuladd.f64(double %sub23.i19, double 0x3FE62E42FF0C52D6, double 1.000000e+00), !dbg !18
  %45 = call double @llvm.fmuladd.f64(double %43, double %mul.i24, double %44), !dbg !18
  %mul29.i25 = fmul double %45, %42, !dbg !18
  %conv30.i26 = fptrunc double %mul29.i25 to float, !dbg !18
  br label %_ZN3xpu5exp2fEf.exit29, !dbg !18

_ZN3xpu5exp2fEf.exit29:                           ; preds = %if.then.i7, %if.then11.i27, %if.end12.i11, %if.end19.i16
  %retval.0.i15 = phi float [ %add.i28, %if.then11.i27 ], [ %conv30.i26, %if.end19.i16 ], [ 0.000000e+00, %if.then.i7 ], [ 0.000000e+00, %if.end12.i11 ], !dbg !18
  %46 = fadd float %retval.0.i, 1.000000e+00, !dbg !24
  %47 = fadd float %retval.0.i15, 1.000000e+00, !dbg !24
  %48 = fdiv float %25, %46, !dbg !25
  %49 = fdiv float %27, %47, !dbg !25
  store float %48, ptr %24, align 4, !dbg !15
  store float %49, ptr %26, align 4, !dbg !15
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !15
  %50 = add nuw nsw i32 %23, 1, !dbg !15
  %exitcond.not = icmp eq i32 %50, 64, !dbg !15
  br i1 %exitcond.not, label %51, label %22, !dbg !15

51:                                               ; preds = %_ZN3xpu5exp2fEf.exit29
  %52 = getelementptr float, ptr addrspace(1) %1, i64 %20, !dbg !26
  call void @llvm.xpu.lm2gm_v3(ptr addrspace(1) %52, ptr nonnull %17, i32 0, i32 512), !dbg !15
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !15
  %53 = add i32 %14, %7
  %54 = icmp slt i32 %53, %9
  br i1 %54, label %.lr.ph, label %._crit_edge

._crit_edge:                                      ; preds = %51, %5
  ret void, !dbg !27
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
  br i1 %cmp.not, label %while.end, label %for.cond.preheader, !llvm.loop !28

for.body:                                         ; preds = %for.cond.preheader, %for.body
  %i.04 = phi i32 [ 0, %for.cond.preheader ], [ %inc, %for.body ]
  tail call void asm sideeffect "nop", ""() #7, !srcloc !30
  %inc = add nuw nsw i32 %i.04, 1
  %exitcond.not = icmp eq i32 %inc, %nop_time.06
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !31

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

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.fmuladd.f64(double, double, double) #6

attributes #0 = { nounwind "correctly-rounded-divide-sqrt-fp-math"="false" "disable-tail-calls"="false" "frame-pointer"="all" "less-precise-fpmad"="false" "min-legal-vector-width"="0" "no-infs-fp-math"="false" "no-jump-tables"="false" "no-nans-fp-math"="false" "no-signed-zeros-fp-math"="false" "no-trapping-math"="false" "stack-protector-buffer-size"="8" "target-cpu"="xpu3" "unsafe-fp-math"="false" "use-soft-float"="false" }
attributes #1 = { nofree nosync nounwind memory(none) }
attributes #2 = { nounwind memory(argmem: readwrite) }
attributes #3 = { nounwind }
attributes #4 = { convergent mustprogress nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #5 = { alwaysinline mustprogress nounwind memory(readwrite, argmem: none, inaccessiblemem: none, target_mem0: none, target_mem1: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #6 = { mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #7 = { convergent nounwind }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4}
!xpu.host.triple = !{!5}
!llvm.ident = !{!6}
!xpu.annotations = !{!7}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "case.py", directory: "<run>/cases/U24")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 1, !"wchar_size", i32 4}
!4 = !{i32 7, !"frame-pointer", i32 2}
!5 = !{!"x86_64-baidu-linux-gnu"}
!6 = !{!"KUNLUNXIN XPU C/C++ Compiler Version 4.0.0, based on clang version 19.1.7 (bdb544dfaf36eaf72cf23af662770754ad34f181)"}
!7 = !{ptr @silu, !"kernel", i32 1}
!8 = distinct !DISubprogram(name: "silu", linkageName: "silu", scope: !1, file: !1, line: 24, type: !9, scopeLine: 24, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!9 = !DISubroutineType(cc: DW_CC_normal, types: !10)
!10 = !{}
!11 = !DILocation(line: 26, column: 14, scope: !8)
!12 = !DILocation(line: 25, column: 23, scope: !8)
!13 = !DILocation(line: 25, column: 25, scope: !8)
!14 = !DILocation(line: 26, column: 16, scope: !8)
!15 = !DILocation(line: 29, column: 19, scope: !8)
!16 = !DILocation(line: 27, column: 30, scope: !8)
!17 = !DILocation(line: 27, column: 32, scope: !8)
!18 = !DILocation(line: 27, column: 29, scope: !8)
!19 = !{!"branch_weights", !"expected", i32 2000, i32 1}
!20 = !{!21, !21, i64 0}
!21 = !{!"long", !22, i64 0}
!22 = !{!"omnipotent char", !23, i64 0}
!23 = !{!"Simple C++ TBAA"}
!24 = !DILocation(line: 29, column: 25, scope: !8)
!25 = !DILocation(line: 29, column: 22, scope: !8)
!26 = !DILocation(line: 29, column: 17, scope: !8)
!27 = !DILocation(line: 29, column: 4, scope: !8)
!28 = distinct !{!28, !29}
!29 = !{!"llvm.loop.mustprogress"}
!30 = !{i64 72950}
!31 = distinct !{!31, !29}
