; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p:32:32-p1:64:64-p2:32:32-p4:32:32-p135:64:64-p134:64:64-p133:32:32-p131:64:64-i1:8:32-i8:8:32-i16:16:32-i64:64:64-f64:64:64-v512:512-a:0:32-n32-S32"
target triple = "xpu3-baidu-none-gnu"

@_ZN3xpu14XTransSpinLockE = weak hidden addrspace(1) global i32 0, align 4
@llvm.compiler.used = appending global [2 x ptr] [ptr @_ZN3xpu10xtransLockEv, ptr @_ZN3xpu12xtransUnlockEv], section "llvm.metadata"

; Function Attrs: nounwind
define dso_local amdgpu_gfx_whole_wave void @sigmoid(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4) local_unnamed_addr #0 !dbg !8 {
  %vla33.i385 = alloca [16 x float], align 64
  %vla134.i386 = alloca [16 x float], align 64
  %vla33.i321 = alloca [16 x float], align 64
  %vla134.i322 = alloca [16 x float], align 64
  %vla33.i257 = alloca [16 x float], align 64
  %vla134.i258 = alloca [16 x float], align 64
  %vla33.i193 = alloca [16 x float], align 64
  %vla134.i194 = alloca [16 x float], align 64
  %vla33.i129 = alloca [16 x float], align 64
  %vla134.i130 = alloca [16 x float], align 64
  %vla33.i65 = alloca [16 x float], align 64
  %vla134.i66 = alloca [16 x float], align 64
  %vla33.i1 = alloca [16 x float], align 64
  %vla134.i2 = alloca [16 x float], align 64
  %vla33.i = alloca [16 x float], align 64
  %vla134.i = alloca [16 x float], align 64
  %6 = tail call i32 @llvm.xpu.load_param(i32 0)
  %7 = tail call i32 @llvm.xpu.load_param(i32 1)
  %8 = mul i32 %3, %2
  %9 = mul i32 %8, %4
  %10 = tail call i32 @llvm.xpu.load_param(i32 2)
  %11 = tail call i32 @llvm.xpu.core_id()
  %12 = shl i32 %11, 7
  %13 = icmp slt i32 %6, %9
  br i1 %13, label %.lr.ph, label %._crit_edge

.lr.ph:                                           ; preds = %5
  %add.ptr3.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 4
  %add.ptr5.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 8
  %add.ptr7.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 12
  %add.ptr12.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 4
  %add.ptr16.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 8
  %add.ptr20.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 12
  %add.ptr.1.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 16
  %add.ptr3.1.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 20
  %add.ptr5.1.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 24
  %add.ptr7.1.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 28
  %add.ptr8.1.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 16
  %add.ptr12.1.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 20
  %add.ptr16.1.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 24
  %add.ptr20.1.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 28
  %add.ptr.2.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 32
  %add.ptr3.2.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 36
  %add.ptr5.2.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 40
  %add.ptr7.2.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 44
  %add.ptr8.2.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 32
  %add.ptr12.2.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 36
  %add.ptr16.2.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 40
  %add.ptr20.2.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 44
  %add.ptr.3.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 48
  %add.ptr3.3.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 52
  %add.ptr5.3.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 56
  %add.ptr7.3.i = getelementptr inbounds nuw i8, ptr %vla33.i, i32 60
  %add.ptr8.3.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 48
  %add.ptr12.3.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 52
  %add.ptr16.3.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 56
  %add.ptr20.3.i = getelementptr inbounds nuw i8, ptr %vla134.i, i32 60
  %add.ptr3.i3 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 4
  %add.ptr5.i4 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 8
  %add.ptr7.i5 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 12
  %add.ptr12.i10 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 4
  %add.ptr16.i13 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 8
  %add.ptr20.i16 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 12
  %add.ptr.1.i17 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 16
  %add.ptr3.1.i18 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 20
  %add.ptr5.1.i19 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 24
  %add.ptr7.1.i20 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 28
  %add.ptr8.1.i23 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 16
  %add.ptr12.1.i26 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 20
  %add.ptr16.1.i29 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 24
  %add.ptr20.1.i32 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 28
  %add.ptr.2.i33 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 32
  %add.ptr3.2.i34 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 36
  %add.ptr5.2.i35 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 40
  %add.ptr7.2.i36 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 44
  %add.ptr8.2.i39 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 32
  %add.ptr12.2.i42 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 36
  %add.ptr16.2.i45 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 40
  %add.ptr20.2.i48 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 44
  %add.ptr.3.i49 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 48
  %add.ptr3.3.i50 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 52
  %add.ptr5.3.i51 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 56
  %add.ptr7.3.i52 = getelementptr inbounds nuw i8, ptr %vla33.i1, i32 60
  %add.ptr8.3.i55 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 48
  %add.ptr12.3.i58 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 52
  %add.ptr16.3.i61 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 56
  %add.ptr20.3.i64 = getelementptr inbounds nuw i8, ptr %vla134.i2, i32 60
  %add.ptr3.i67 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 4
  %add.ptr5.i68 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 8
  %add.ptr7.i69 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 12
  %add.ptr12.i74 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 4
  %add.ptr16.i77 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 8
  %add.ptr20.i80 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 12
  %add.ptr.1.i81 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 16
  %add.ptr3.1.i82 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 20
  %add.ptr5.1.i83 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 24
  %add.ptr7.1.i84 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 28
  %add.ptr8.1.i87 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 16
  %add.ptr12.1.i90 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 20
  %add.ptr16.1.i93 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 24
  %add.ptr20.1.i96 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 28
  %add.ptr.2.i97 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 32
  %add.ptr3.2.i98 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 36
  %add.ptr5.2.i99 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 40
  %add.ptr7.2.i100 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 44
  %add.ptr8.2.i103 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 32
  %add.ptr12.2.i106 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 36
  %add.ptr16.2.i109 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 40
  %add.ptr20.2.i112 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 44
  %add.ptr.3.i113 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 48
  %add.ptr3.3.i114 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 52
  %add.ptr5.3.i115 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 56
  %add.ptr7.3.i116 = getelementptr inbounds nuw i8, ptr %vla33.i65, i32 60
  %add.ptr8.3.i119 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 48
  %add.ptr12.3.i122 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 52
  %add.ptr16.3.i125 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 56
  %add.ptr20.3.i128 = getelementptr inbounds nuw i8, ptr %vla134.i66, i32 60
  %add.ptr3.i131 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 4
  %add.ptr5.i132 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 8
  %add.ptr7.i133 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 12
  %add.ptr12.i138 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 4
  %add.ptr16.i141 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 8
  %add.ptr20.i144 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 12
  %add.ptr.1.i145 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 16
  %add.ptr3.1.i146 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 20
  %add.ptr5.1.i147 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 24
  %add.ptr7.1.i148 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 28
  %add.ptr8.1.i151 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 16
  %add.ptr12.1.i154 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 20
  %add.ptr16.1.i157 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 24
  %add.ptr20.1.i160 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 28
  %add.ptr.2.i161 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 32
  %add.ptr3.2.i162 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 36
  %add.ptr5.2.i163 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 40
  %add.ptr7.2.i164 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 44
  %add.ptr8.2.i167 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 32
  %add.ptr12.2.i170 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 36
  %add.ptr16.2.i173 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 40
  %add.ptr20.2.i176 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 44
  %add.ptr.3.i177 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 48
  %add.ptr3.3.i178 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 52
  %add.ptr5.3.i179 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 56
  %add.ptr7.3.i180 = getelementptr inbounds nuw i8, ptr %vla33.i129, i32 60
  %add.ptr8.3.i183 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 48
  %add.ptr12.3.i186 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 52
  %add.ptr16.3.i189 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 56
  %add.ptr20.3.i192 = getelementptr inbounds nuw i8, ptr %vla134.i130, i32 60
  %add.ptr3.i195 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 4
  %add.ptr5.i196 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 8
  %add.ptr7.i197 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 12
  %add.ptr12.i202 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 4
  %add.ptr16.i205 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 8
  %add.ptr20.i208 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 12
  %add.ptr.1.i209 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 16
  %add.ptr3.1.i210 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 20
  %add.ptr5.1.i211 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 24
  %add.ptr7.1.i212 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 28
  %add.ptr8.1.i215 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 16
  %add.ptr12.1.i218 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 20
  %add.ptr16.1.i221 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 24
  %add.ptr20.1.i224 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 28
  %add.ptr.2.i225 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 32
  %add.ptr3.2.i226 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 36
  %add.ptr5.2.i227 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 40
  %add.ptr7.2.i228 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 44
  %add.ptr8.2.i231 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 32
  %add.ptr12.2.i234 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 36
  %add.ptr16.2.i237 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 40
  %add.ptr20.2.i240 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 44
  %add.ptr.3.i241 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 48
  %add.ptr3.3.i242 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 52
  %add.ptr5.3.i243 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 56
  %add.ptr7.3.i244 = getelementptr inbounds nuw i8, ptr %vla33.i193, i32 60
  %add.ptr8.3.i247 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 48
  %add.ptr12.3.i250 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 52
  %add.ptr16.3.i253 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 56
  %add.ptr20.3.i256 = getelementptr inbounds nuw i8, ptr %vla134.i194, i32 60
  %add.ptr3.i259 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 4
  %add.ptr5.i260 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 8
  %add.ptr7.i261 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 12
  %add.ptr12.i266 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 4
  %add.ptr16.i269 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 8
  %add.ptr20.i272 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 12
  %add.ptr.1.i273 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 16
  %add.ptr3.1.i274 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 20
  %add.ptr5.1.i275 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 24
  %add.ptr7.1.i276 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 28
  %add.ptr8.1.i279 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 16
  %add.ptr12.1.i282 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 20
  %add.ptr16.1.i285 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 24
  %add.ptr20.1.i288 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 28
  %add.ptr.2.i289 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 32
  %add.ptr3.2.i290 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 36
  %add.ptr5.2.i291 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 40
  %add.ptr7.2.i292 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 44
  %add.ptr8.2.i295 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 32
  %add.ptr12.2.i298 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 36
  %add.ptr16.2.i301 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 40
  %add.ptr20.2.i304 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 44
  %add.ptr.3.i305 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 48
  %add.ptr3.3.i306 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 52
  %add.ptr5.3.i307 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 56
  %add.ptr7.3.i308 = getelementptr inbounds nuw i8, ptr %vla33.i257, i32 60
  %add.ptr8.3.i311 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 48
  %add.ptr12.3.i314 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 52
  %add.ptr16.3.i317 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 56
  %add.ptr20.3.i320 = getelementptr inbounds nuw i8, ptr %vla134.i258, i32 60
  %add.ptr3.i323 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 4
  %add.ptr5.i324 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 8
  %add.ptr7.i325 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 12
  %add.ptr12.i330 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 4
  %add.ptr16.i333 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 8
  %add.ptr20.i336 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 12
  %add.ptr.1.i337 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 16
  %add.ptr3.1.i338 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 20
  %add.ptr5.1.i339 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 24
  %add.ptr7.1.i340 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 28
  %add.ptr8.1.i343 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 16
  %add.ptr12.1.i346 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 20
  %add.ptr16.1.i349 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 24
  %add.ptr20.1.i352 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 28
  %add.ptr.2.i353 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 32
  %add.ptr3.2.i354 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 36
  %add.ptr5.2.i355 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 40
  %add.ptr7.2.i356 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 44
  %add.ptr8.2.i359 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 32
  %add.ptr12.2.i362 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 36
  %add.ptr16.2.i365 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 40
  %add.ptr20.2.i368 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 44
  %add.ptr.3.i369 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 48
  %add.ptr3.3.i370 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 52
  %add.ptr5.3.i371 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 56
  %add.ptr7.3.i372 = getelementptr inbounds nuw i8, ptr %vla33.i321, i32 60
  %add.ptr8.3.i375 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 48
  %add.ptr12.3.i378 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 52
  %add.ptr16.3.i381 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 56
  %add.ptr20.3.i384 = getelementptr inbounds nuw i8, ptr %vla134.i322, i32 60
  %add.ptr3.i387 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 4
  %add.ptr5.i388 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 8
  %add.ptr7.i389 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 12
  %add.ptr12.i394 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 4
  %add.ptr16.i397 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 8
  %add.ptr20.i400 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 12
  %add.ptr.1.i401 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 16
  %add.ptr3.1.i402 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 20
  %add.ptr5.1.i403 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 24
  %add.ptr7.1.i404 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 28
  %add.ptr8.1.i407 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 16
  %add.ptr12.1.i410 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 20
  %add.ptr16.1.i413 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 24
  %add.ptr20.1.i416 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 28
  %add.ptr.2.i417 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 32
  %add.ptr3.2.i418 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 36
  %add.ptr5.2.i419 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 40
  %add.ptr7.2.i420 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 44
  %add.ptr8.2.i423 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 32
  %add.ptr12.2.i426 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 36
  %add.ptr16.2.i429 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 40
  %add.ptr20.2.i432 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 44
  %add.ptr.3.i433 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 48
  %add.ptr3.3.i434 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 52
  %add.ptr5.3.i435 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 56
  %add.ptr7.3.i436 = getelementptr inbounds nuw i8, ptr %vla33.i385, i32 60
  %add.ptr8.3.i439 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 48
  %add.ptr12.3.i442 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 52
  %add.ptr16.3.i445 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 56
  %add.ptr20.3.i448 = getelementptr inbounds nuw i8, ptr %vla134.i386, i32 60
  br label %14

14:                                               ; preds = %.lr.ph, %14
  %15 = phi i32 [ %6, %.lr.ph ], [ %319, %14 ]
  %16 = sdiv i32 %15, %4
  %17 = sdiv i32 %16, %3
  %18 = alloca [128 x float], align 4, !dbg !11
  %19 = shl i32 %17, 13, !dbg !12
  %20 = add i32 %19, %12, !dbg !13
  %21 = sext i32 %20 to i64, !dbg !14
  %22 = getelementptr float, ptr addrspace(1) %1, i64 %21, !dbg !14
  %23 = getelementptr float, ptr addrspace(1) %0, i64 %21, !dbg !15
  call void @llvm.xpu.gm2lm_v3(ptr nonnull %18, ptr addrspace(1) %23, i32 0, i32 512), !dbg !11
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !11
  %24 = load <16 x float>, ptr %18, align 64, !dbg !11
  %25 = getelementptr inbounds nuw i8, ptr %18, i32 64, !dbg !11
  %26 = load <16 x float>, ptr %25, align 64, !dbg !11
  %27 = getelementptr inbounds nuw i8, ptr %18, i32 128, !dbg !11
  %28 = load <16 x float>, ptr %27, align 64, !dbg !11
  %29 = getelementptr inbounds nuw i8, ptr %18, i32 192, !dbg !11
  %30 = load <16 x float>, ptr %29, align 64, !dbg !11
  %31 = getelementptr inbounds nuw i8, ptr %18, i32 256, !dbg !11
  %32 = load <16 x float>, ptr %31, align 64, !dbg !11
  %33 = getelementptr inbounds nuw i8, ptr %18, i32 320, !dbg !11
  %34 = load <16 x float>, ptr %33, align 64, !dbg !11
  %35 = getelementptr inbounds nuw i8, ptr %18, i32 384, !dbg !11
  %36 = load <16 x float>, ptr %35, align 64, !dbg !11
  %37 = getelementptr inbounds nuw i8, ptr %18, i32 448, !dbg !11
  %38 = load <16 x float>, ptr %37, align 64, !dbg !11
  %39 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %24) #3, !dbg !16
  %40 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %26) #3, !dbg !16
  %41 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %28) #3, !dbg !16
  %42 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %30) #3, !dbg !16
  %43 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %32) #3, !dbg !16
  %44 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %34) #3, !dbg !16
  %45 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %36) #3, !dbg !16
  %46 = call <16 x float> asm "vsub.f.mz.rn $0{mr1}, $1, $2", "=v,r,v"(float 0.000000e+00, <16 x float> %38) #3, !dbg !16
  call void @llvm.lifetime.start.p0(ptr nonnull %vla33.i), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla134.i), !dbg !17
  %47 = bitcast <16 x float> %39 to <16 x i32>, !dbg !17
  call void @llvm.xpu.vstore_mask16_mr1(<16 x i32> %47, ptr nonnull %vla33.i, i32 0), !dbg !17
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %48 = load float, ptr %vla33.i, align 64, !dbg !17, !tbaa !18
  %49 = load float, ptr %add.ptr3.i, align 4, !dbg !17, !tbaa !18
  %50 = load float, ptr %add.ptr5.i, align 8, !dbg !17, !tbaa !18
  %51 = load float, ptr %add.ptr7.i, align 4, !dbg !17, !tbaa !18
  %52 = call float @llvm.xpu.exp2f(float %48), !dbg !17
  %53 = call float @llvm.xpu.exp2f(float %49), !dbg !17
  %54 = call float @llvm.xpu.exp2f(float %50), !dbg !17
  %55 = call float @llvm.xpu.exp2f(float %51), !dbg !17
  %add.i = fadd float %52, 1.000000e+00, !dbg !17
  %div.i = fdiv float 1.000000e+00, %add.i, !dbg !17
  store float %div.i, ptr %vla134.i, align 64, !dbg !17, !tbaa !18
  %add9.i = fadd float %53, 1.000000e+00, !dbg !17
  %div10.i = fdiv float 1.000000e+00, %add9.i, !dbg !17
  store float %div10.i, ptr %add.ptr12.i, align 4, !dbg !17, !tbaa !18
  %add13.i = fadd float %54, 1.000000e+00, !dbg !17
  %div14.i = fdiv float 1.000000e+00, %add13.i, !dbg !17
  store float %div14.i, ptr %add.ptr16.i, align 8, !dbg !17, !tbaa !18
  %add17.i = fadd float %55, 1.000000e+00, !dbg !17
  %div18.i = fdiv float 1.000000e+00, %add17.i, !dbg !17
  store float %div18.i, ptr %add.ptr20.i, align 4, !dbg !17, !tbaa !18
  %56 = load float, ptr %add.ptr.1.i, align 16, !dbg !17, !tbaa !18
  %57 = load float, ptr %add.ptr3.1.i, align 4, !dbg !17, !tbaa !18
  %58 = load float, ptr %add.ptr5.1.i, align 8, !dbg !17, !tbaa !18
  %59 = load float, ptr %add.ptr7.1.i, align 4, !dbg !17, !tbaa !18
  %60 = call float @llvm.xpu.exp2f(float %56), !dbg !17
  %61 = call float @llvm.xpu.exp2f(float %57), !dbg !17
  %62 = call float @llvm.xpu.exp2f(float %58), !dbg !17
  %63 = call float @llvm.xpu.exp2f(float %59), !dbg !17
  %add.1.i = fadd float %60, 1.000000e+00, !dbg !17
  %div.1.i = fdiv float 1.000000e+00, %add.1.i, !dbg !17
  store float %div.1.i, ptr %add.ptr8.1.i, align 16, !dbg !17, !tbaa !18
  %add9.1.i = fadd float %61, 1.000000e+00, !dbg !17
  %div10.1.i = fdiv float 1.000000e+00, %add9.1.i, !dbg !17
  store float %div10.1.i, ptr %add.ptr12.1.i, align 4, !dbg !17, !tbaa !18
  %add13.1.i = fadd float %62, 1.000000e+00, !dbg !17
  %div14.1.i = fdiv float 1.000000e+00, %add13.1.i, !dbg !17
  store float %div14.1.i, ptr %add.ptr16.1.i, align 8, !dbg !17, !tbaa !18
  %add17.1.i = fadd float %63, 1.000000e+00, !dbg !17
  %div18.1.i = fdiv float 1.000000e+00, %add17.1.i, !dbg !17
  store float %div18.1.i, ptr %add.ptr20.1.i, align 4, !dbg !17, !tbaa !18
  %64 = load float, ptr %add.ptr.2.i, align 32, !dbg !17, !tbaa !18
  %65 = load float, ptr %add.ptr3.2.i, align 4, !dbg !17, !tbaa !18
  %66 = load float, ptr %add.ptr5.2.i, align 8, !dbg !17, !tbaa !18
  %67 = load float, ptr %add.ptr7.2.i, align 4, !dbg !17, !tbaa !18
  %68 = call float @llvm.xpu.exp2f(float %64), !dbg !17
  %69 = call float @llvm.xpu.exp2f(float %65), !dbg !17
  %70 = call float @llvm.xpu.exp2f(float %66), !dbg !17
  %71 = call float @llvm.xpu.exp2f(float %67), !dbg !17
  %add.2.i = fadd float %68, 1.000000e+00, !dbg !17
  %div.2.i = fdiv float 1.000000e+00, %add.2.i, !dbg !17
  store float %div.2.i, ptr %add.ptr8.2.i, align 32, !dbg !17, !tbaa !18
  %add9.2.i = fadd float %69, 1.000000e+00, !dbg !17
  %div10.2.i = fdiv float 1.000000e+00, %add9.2.i, !dbg !17
  store float %div10.2.i, ptr %add.ptr12.2.i, align 4, !dbg !17, !tbaa !18
  %add13.2.i = fadd float %70, 1.000000e+00, !dbg !17
  %div14.2.i = fdiv float 1.000000e+00, %add13.2.i, !dbg !17
  store float %div14.2.i, ptr %add.ptr16.2.i, align 8, !dbg !17, !tbaa !18
  %add17.2.i = fadd float %71, 1.000000e+00, !dbg !17
  %div18.2.i = fdiv float 1.000000e+00, %add17.2.i, !dbg !17
  store float %div18.2.i, ptr %add.ptr20.2.i, align 4, !dbg !17, !tbaa !18
  %72 = load float, ptr %add.ptr.3.i, align 16, !dbg !17, !tbaa !18
  %73 = load float, ptr %add.ptr3.3.i, align 4, !dbg !17, !tbaa !18
  %74 = load float, ptr %add.ptr5.3.i, align 8, !dbg !17, !tbaa !18
  %75 = load float, ptr %add.ptr7.3.i, align 4, !dbg !17, !tbaa !18
  %76 = call float @llvm.xpu.exp2f(float %72), !dbg !17
  %77 = call float @llvm.xpu.exp2f(float %73), !dbg !17
  %78 = call float @llvm.xpu.exp2f(float %74), !dbg !17
  %79 = call float @llvm.xpu.exp2f(float %75), !dbg !17
  %add.3.i = fadd float %76, 1.000000e+00, !dbg !17
  %div.3.i = fdiv float 1.000000e+00, %add.3.i, !dbg !17
  store float %div.3.i, ptr %add.ptr8.3.i, align 16, !dbg !17, !tbaa !18
  %add9.3.i = fadd float %77, 1.000000e+00, !dbg !17
  %div10.3.i = fdiv float 1.000000e+00, %add9.3.i, !dbg !17
  store float %div10.3.i, ptr %add.ptr12.3.i, align 4, !dbg !17, !tbaa !18
  %add13.3.i = fadd float %78, 1.000000e+00, !dbg !17
  %div14.3.i = fdiv float 1.000000e+00, %add13.3.i, !dbg !17
  store float %div14.3.i, ptr %add.ptr16.3.i, align 8, !dbg !17, !tbaa !18
  %add17.3.i = fadd float %79, 1.000000e+00, !dbg !17
  %div18.3.i = fdiv float 1.000000e+00, %add17.3.i, !dbg !17
  store float %div18.3.i, ptr %add.ptr20.3.i, align 4, !dbg !17, !tbaa !18
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %80 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %vla134.i, i32 0), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla33.i), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla134.i), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla33.i1), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla134.i2), !dbg !17
  %81 = bitcast <16 x float> %40 to <16 x i32>, !dbg !17
  call void @llvm.xpu.vstore_mask16_mr1(<16 x i32> %81, ptr nonnull %vla33.i1, i32 0), !dbg !17
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %82 = load float, ptr %vla33.i1, align 64, !dbg !17, !tbaa !18
  %83 = load float, ptr %add.ptr3.i3, align 4, !dbg !17, !tbaa !18
  %84 = load float, ptr %add.ptr5.i4, align 8, !dbg !17, !tbaa !18
  %85 = load float, ptr %add.ptr7.i5, align 4, !dbg !17, !tbaa !18
  %86 = call float @llvm.xpu.exp2f(float %82), !dbg !17
  %87 = call float @llvm.xpu.exp2f(float %83), !dbg !17
  %88 = call float @llvm.xpu.exp2f(float %84), !dbg !17
  %89 = call float @llvm.xpu.exp2f(float %85), !dbg !17
  %add.i6 = fadd float %86, 1.000000e+00, !dbg !17
  %div.i7 = fdiv float 1.000000e+00, %add.i6, !dbg !17
  store float %div.i7, ptr %vla134.i2, align 64, !dbg !17, !tbaa !18
  %add9.i8 = fadd float %87, 1.000000e+00, !dbg !17
  %div10.i9 = fdiv float 1.000000e+00, %add9.i8, !dbg !17
  store float %div10.i9, ptr %add.ptr12.i10, align 4, !dbg !17, !tbaa !18
  %add13.i11 = fadd float %88, 1.000000e+00, !dbg !17
  %div14.i12 = fdiv float 1.000000e+00, %add13.i11, !dbg !17
  store float %div14.i12, ptr %add.ptr16.i13, align 8, !dbg !17, !tbaa !18
  %add17.i14 = fadd float %89, 1.000000e+00, !dbg !17
  %div18.i15 = fdiv float 1.000000e+00, %add17.i14, !dbg !17
  store float %div18.i15, ptr %add.ptr20.i16, align 4, !dbg !17, !tbaa !18
  %90 = load float, ptr %add.ptr.1.i17, align 16, !dbg !17, !tbaa !18
  %91 = load float, ptr %add.ptr3.1.i18, align 4, !dbg !17, !tbaa !18
  %92 = load float, ptr %add.ptr5.1.i19, align 8, !dbg !17, !tbaa !18
  %93 = load float, ptr %add.ptr7.1.i20, align 4, !dbg !17, !tbaa !18
  %94 = call float @llvm.xpu.exp2f(float %90), !dbg !17
  %95 = call float @llvm.xpu.exp2f(float %91), !dbg !17
  %96 = call float @llvm.xpu.exp2f(float %92), !dbg !17
  %97 = call float @llvm.xpu.exp2f(float %93), !dbg !17
  %add.1.i21 = fadd float %94, 1.000000e+00, !dbg !17
  %div.1.i22 = fdiv float 1.000000e+00, %add.1.i21, !dbg !17
  store float %div.1.i22, ptr %add.ptr8.1.i23, align 16, !dbg !17, !tbaa !18
  %add9.1.i24 = fadd float %95, 1.000000e+00, !dbg !17
  %div10.1.i25 = fdiv float 1.000000e+00, %add9.1.i24, !dbg !17
  store float %div10.1.i25, ptr %add.ptr12.1.i26, align 4, !dbg !17, !tbaa !18
  %add13.1.i27 = fadd float %96, 1.000000e+00, !dbg !17
  %div14.1.i28 = fdiv float 1.000000e+00, %add13.1.i27, !dbg !17
  store float %div14.1.i28, ptr %add.ptr16.1.i29, align 8, !dbg !17, !tbaa !18
  %add17.1.i30 = fadd float %97, 1.000000e+00, !dbg !17
  %div18.1.i31 = fdiv float 1.000000e+00, %add17.1.i30, !dbg !17
  store float %div18.1.i31, ptr %add.ptr20.1.i32, align 4, !dbg !17, !tbaa !18
  %98 = load float, ptr %add.ptr.2.i33, align 32, !dbg !17, !tbaa !18
  %99 = load float, ptr %add.ptr3.2.i34, align 4, !dbg !17, !tbaa !18
  %100 = load float, ptr %add.ptr5.2.i35, align 8, !dbg !17, !tbaa !18
  %101 = load float, ptr %add.ptr7.2.i36, align 4, !dbg !17, !tbaa !18
  %102 = call float @llvm.xpu.exp2f(float %98), !dbg !17
  %103 = call float @llvm.xpu.exp2f(float %99), !dbg !17
  %104 = call float @llvm.xpu.exp2f(float %100), !dbg !17
  %105 = call float @llvm.xpu.exp2f(float %101), !dbg !17
  %add.2.i37 = fadd float %102, 1.000000e+00, !dbg !17
  %div.2.i38 = fdiv float 1.000000e+00, %add.2.i37, !dbg !17
  store float %div.2.i38, ptr %add.ptr8.2.i39, align 32, !dbg !17, !tbaa !18
  %add9.2.i40 = fadd float %103, 1.000000e+00, !dbg !17
  %div10.2.i41 = fdiv float 1.000000e+00, %add9.2.i40, !dbg !17
  store float %div10.2.i41, ptr %add.ptr12.2.i42, align 4, !dbg !17, !tbaa !18
  %add13.2.i43 = fadd float %104, 1.000000e+00, !dbg !17
  %div14.2.i44 = fdiv float 1.000000e+00, %add13.2.i43, !dbg !17
  store float %div14.2.i44, ptr %add.ptr16.2.i45, align 8, !dbg !17, !tbaa !18
  %add17.2.i46 = fadd float %105, 1.000000e+00, !dbg !17
  %div18.2.i47 = fdiv float 1.000000e+00, %add17.2.i46, !dbg !17
  store float %div18.2.i47, ptr %add.ptr20.2.i48, align 4, !dbg !17, !tbaa !18
  %106 = load float, ptr %add.ptr.3.i49, align 16, !dbg !17, !tbaa !18
  %107 = load float, ptr %add.ptr3.3.i50, align 4, !dbg !17, !tbaa !18
  %108 = load float, ptr %add.ptr5.3.i51, align 8, !dbg !17, !tbaa !18
  %109 = load float, ptr %add.ptr7.3.i52, align 4, !dbg !17, !tbaa !18
  %110 = call float @llvm.xpu.exp2f(float %106), !dbg !17
  %111 = call float @llvm.xpu.exp2f(float %107), !dbg !17
  %112 = call float @llvm.xpu.exp2f(float %108), !dbg !17
  %113 = call float @llvm.xpu.exp2f(float %109), !dbg !17
  %add.3.i53 = fadd float %110, 1.000000e+00, !dbg !17
  %div.3.i54 = fdiv float 1.000000e+00, %add.3.i53, !dbg !17
  store float %div.3.i54, ptr %add.ptr8.3.i55, align 16, !dbg !17, !tbaa !18
  %add9.3.i56 = fadd float %111, 1.000000e+00, !dbg !17
  %div10.3.i57 = fdiv float 1.000000e+00, %add9.3.i56, !dbg !17
  store float %div10.3.i57, ptr %add.ptr12.3.i58, align 4, !dbg !17, !tbaa !18
  %add13.3.i59 = fadd float %112, 1.000000e+00, !dbg !17
  %div14.3.i60 = fdiv float 1.000000e+00, %add13.3.i59, !dbg !17
  store float %div14.3.i60, ptr %add.ptr16.3.i61, align 8, !dbg !17, !tbaa !18
  %add17.3.i62 = fadd float %113, 1.000000e+00, !dbg !17
  %div18.3.i63 = fdiv float 1.000000e+00, %add17.3.i62, !dbg !17
  store float %div18.3.i63, ptr %add.ptr20.3.i64, align 4, !dbg !17, !tbaa !18
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %114 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %vla134.i2, i32 0), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla33.i1), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla134.i2), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla33.i65), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla134.i66), !dbg !17
  %115 = bitcast <16 x float> %41 to <16 x i32>, !dbg !17
  call void @llvm.xpu.vstore_mask16_mr1(<16 x i32> %115, ptr nonnull %vla33.i65, i32 0), !dbg !17
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %116 = load float, ptr %vla33.i65, align 64, !dbg !17, !tbaa !18
  %117 = load float, ptr %add.ptr3.i67, align 4, !dbg !17, !tbaa !18
  %118 = load float, ptr %add.ptr5.i68, align 8, !dbg !17, !tbaa !18
  %119 = load float, ptr %add.ptr7.i69, align 4, !dbg !17, !tbaa !18
  %120 = call float @llvm.xpu.exp2f(float %116), !dbg !17
  %121 = call float @llvm.xpu.exp2f(float %117), !dbg !17
  %122 = call float @llvm.xpu.exp2f(float %118), !dbg !17
  %123 = call float @llvm.xpu.exp2f(float %119), !dbg !17
  %add.i70 = fadd float %120, 1.000000e+00, !dbg !17
  %div.i71 = fdiv float 1.000000e+00, %add.i70, !dbg !17
  store float %div.i71, ptr %vla134.i66, align 64, !dbg !17, !tbaa !18
  %add9.i72 = fadd float %121, 1.000000e+00, !dbg !17
  %div10.i73 = fdiv float 1.000000e+00, %add9.i72, !dbg !17
  store float %div10.i73, ptr %add.ptr12.i74, align 4, !dbg !17, !tbaa !18
  %add13.i75 = fadd float %122, 1.000000e+00, !dbg !17
  %div14.i76 = fdiv float 1.000000e+00, %add13.i75, !dbg !17
  store float %div14.i76, ptr %add.ptr16.i77, align 8, !dbg !17, !tbaa !18
  %add17.i78 = fadd float %123, 1.000000e+00, !dbg !17
  %div18.i79 = fdiv float 1.000000e+00, %add17.i78, !dbg !17
  store float %div18.i79, ptr %add.ptr20.i80, align 4, !dbg !17, !tbaa !18
  %124 = load float, ptr %add.ptr.1.i81, align 16, !dbg !17, !tbaa !18
  %125 = load float, ptr %add.ptr3.1.i82, align 4, !dbg !17, !tbaa !18
  %126 = load float, ptr %add.ptr5.1.i83, align 8, !dbg !17, !tbaa !18
  %127 = load float, ptr %add.ptr7.1.i84, align 4, !dbg !17, !tbaa !18
  %128 = call float @llvm.xpu.exp2f(float %124), !dbg !17
  %129 = call float @llvm.xpu.exp2f(float %125), !dbg !17
  %130 = call float @llvm.xpu.exp2f(float %126), !dbg !17
  %131 = call float @llvm.xpu.exp2f(float %127), !dbg !17
  %add.1.i85 = fadd float %128, 1.000000e+00, !dbg !17
  %div.1.i86 = fdiv float 1.000000e+00, %add.1.i85, !dbg !17
  store float %div.1.i86, ptr %add.ptr8.1.i87, align 16, !dbg !17, !tbaa !18
  %add9.1.i88 = fadd float %129, 1.000000e+00, !dbg !17
  %div10.1.i89 = fdiv float 1.000000e+00, %add9.1.i88, !dbg !17
  store float %div10.1.i89, ptr %add.ptr12.1.i90, align 4, !dbg !17, !tbaa !18
  %add13.1.i91 = fadd float %130, 1.000000e+00, !dbg !17
  %div14.1.i92 = fdiv float 1.000000e+00, %add13.1.i91, !dbg !17
  store float %div14.1.i92, ptr %add.ptr16.1.i93, align 8, !dbg !17, !tbaa !18
  %add17.1.i94 = fadd float %131, 1.000000e+00, !dbg !17
  %div18.1.i95 = fdiv float 1.000000e+00, %add17.1.i94, !dbg !17
  store float %div18.1.i95, ptr %add.ptr20.1.i96, align 4, !dbg !17, !tbaa !18
  %132 = load float, ptr %add.ptr.2.i97, align 32, !dbg !17, !tbaa !18
  %133 = load float, ptr %add.ptr3.2.i98, align 4, !dbg !17, !tbaa !18
  %134 = load float, ptr %add.ptr5.2.i99, align 8, !dbg !17, !tbaa !18
  %135 = load float, ptr %add.ptr7.2.i100, align 4, !dbg !17, !tbaa !18
  %136 = call float @llvm.xpu.exp2f(float %132), !dbg !17
  %137 = call float @llvm.xpu.exp2f(float %133), !dbg !17
  %138 = call float @llvm.xpu.exp2f(float %134), !dbg !17
  %139 = call float @llvm.xpu.exp2f(float %135), !dbg !17
  %add.2.i101 = fadd float %136, 1.000000e+00, !dbg !17
  %div.2.i102 = fdiv float 1.000000e+00, %add.2.i101, !dbg !17
  store float %div.2.i102, ptr %add.ptr8.2.i103, align 32, !dbg !17, !tbaa !18
  %add9.2.i104 = fadd float %137, 1.000000e+00, !dbg !17
  %div10.2.i105 = fdiv float 1.000000e+00, %add9.2.i104, !dbg !17
  store float %div10.2.i105, ptr %add.ptr12.2.i106, align 4, !dbg !17, !tbaa !18
  %add13.2.i107 = fadd float %138, 1.000000e+00, !dbg !17
  %div14.2.i108 = fdiv float 1.000000e+00, %add13.2.i107, !dbg !17
  store float %div14.2.i108, ptr %add.ptr16.2.i109, align 8, !dbg !17, !tbaa !18
  %add17.2.i110 = fadd float %139, 1.000000e+00, !dbg !17
  %div18.2.i111 = fdiv float 1.000000e+00, %add17.2.i110, !dbg !17
  store float %div18.2.i111, ptr %add.ptr20.2.i112, align 4, !dbg !17, !tbaa !18
  %140 = load float, ptr %add.ptr.3.i113, align 16, !dbg !17, !tbaa !18
  %141 = load float, ptr %add.ptr3.3.i114, align 4, !dbg !17, !tbaa !18
  %142 = load float, ptr %add.ptr5.3.i115, align 8, !dbg !17, !tbaa !18
  %143 = load float, ptr %add.ptr7.3.i116, align 4, !dbg !17, !tbaa !18
  %144 = call float @llvm.xpu.exp2f(float %140), !dbg !17
  %145 = call float @llvm.xpu.exp2f(float %141), !dbg !17
  %146 = call float @llvm.xpu.exp2f(float %142), !dbg !17
  %147 = call float @llvm.xpu.exp2f(float %143), !dbg !17
  %add.3.i117 = fadd float %144, 1.000000e+00, !dbg !17
  %div.3.i118 = fdiv float 1.000000e+00, %add.3.i117, !dbg !17
  store float %div.3.i118, ptr %add.ptr8.3.i119, align 16, !dbg !17, !tbaa !18
  %add9.3.i120 = fadd float %145, 1.000000e+00, !dbg !17
  %div10.3.i121 = fdiv float 1.000000e+00, %add9.3.i120, !dbg !17
  store float %div10.3.i121, ptr %add.ptr12.3.i122, align 4, !dbg !17, !tbaa !18
  %add13.3.i123 = fadd float %146, 1.000000e+00, !dbg !17
  %div14.3.i124 = fdiv float 1.000000e+00, %add13.3.i123, !dbg !17
  store float %div14.3.i124, ptr %add.ptr16.3.i125, align 8, !dbg !17, !tbaa !18
  %add17.3.i126 = fadd float %147, 1.000000e+00, !dbg !17
  %div18.3.i127 = fdiv float 1.000000e+00, %add17.3.i126, !dbg !17
  store float %div18.3.i127, ptr %add.ptr20.3.i128, align 4, !dbg !17, !tbaa !18
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %148 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %vla134.i66, i32 0), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla33.i65), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla134.i66), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla33.i129), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla134.i130), !dbg !17
  %149 = bitcast <16 x float> %42 to <16 x i32>, !dbg !17
  call void @llvm.xpu.vstore_mask16_mr1(<16 x i32> %149, ptr nonnull %vla33.i129, i32 0), !dbg !17
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %150 = load float, ptr %vla33.i129, align 64, !dbg !17, !tbaa !18
  %151 = load float, ptr %add.ptr3.i131, align 4, !dbg !17, !tbaa !18
  %152 = load float, ptr %add.ptr5.i132, align 8, !dbg !17, !tbaa !18
  %153 = load float, ptr %add.ptr7.i133, align 4, !dbg !17, !tbaa !18
  %154 = call float @llvm.xpu.exp2f(float %150), !dbg !17
  %155 = call float @llvm.xpu.exp2f(float %151), !dbg !17
  %156 = call float @llvm.xpu.exp2f(float %152), !dbg !17
  %157 = call float @llvm.xpu.exp2f(float %153), !dbg !17
  %add.i134 = fadd float %154, 1.000000e+00, !dbg !17
  %div.i135 = fdiv float 1.000000e+00, %add.i134, !dbg !17
  store float %div.i135, ptr %vla134.i130, align 64, !dbg !17, !tbaa !18
  %add9.i136 = fadd float %155, 1.000000e+00, !dbg !17
  %div10.i137 = fdiv float 1.000000e+00, %add9.i136, !dbg !17
  store float %div10.i137, ptr %add.ptr12.i138, align 4, !dbg !17, !tbaa !18
  %add13.i139 = fadd float %156, 1.000000e+00, !dbg !17
  %div14.i140 = fdiv float 1.000000e+00, %add13.i139, !dbg !17
  store float %div14.i140, ptr %add.ptr16.i141, align 8, !dbg !17, !tbaa !18
  %add17.i142 = fadd float %157, 1.000000e+00, !dbg !17
  %div18.i143 = fdiv float 1.000000e+00, %add17.i142, !dbg !17
  store float %div18.i143, ptr %add.ptr20.i144, align 4, !dbg !17, !tbaa !18
  %158 = load float, ptr %add.ptr.1.i145, align 16, !dbg !17, !tbaa !18
  %159 = load float, ptr %add.ptr3.1.i146, align 4, !dbg !17, !tbaa !18
  %160 = load float, ptr %add.ptr5.1.i147, align 8, !dbg !17, !tbaa !18
  %161 = load float, ptr %add.ptr7.1.i148, align 4, !dbg !17, !tbaa !18
  %162 = call float @llvm.xpu.exp2f(float %158), !dbg !17
  %163 = call float @llvm.xpu.exp2f(float %159), !dbg !17
  %164 = call float @llvm.xpu.exp2f(float %160), !dbg !17
  %165 = call float @llvm.xpu.exp2f(float %161), !dbg !17
  %add.1.i149 = fadd float %162, 1.000000e+00, !dbg !17
  %div.1.i150 = fdiv float 1.000000e+00, %add.1.i149, !dbg !17
  store float %div.1.i150, ptr %add.ptr8.1.i151, align 16, !dbg !17, !tbaa !18
  %add9.1.i152 = fadd float %163, 1.000000e+00, !dbg !17
  %div10.1.i153 = fdiv float 1.000000e+00, %add9.1.i152, !dbg !17
  store float %div10.1.i153, ptr %add.ptr12.1.i154, align 4, !dbg !17, !tbaa !18
  %add13.1.i155 = fadd float %164, 1.000000e+00, !dbg !17
  %div14.1.i156 = fdiv float 1.000000e+00, %add13.1.i155, !dbg !17
  store float %div14.1.i156, ptr %add.ptr16.1.i157, align 8, !dbg !17, !tbaa !18
  %add17.1.i158 = fadd float %165, 1.000000e+00, !dbg !17
  %div18.1.i159 = fdiv float 1.000000e+00, %add17.1.i158, !dbg !17
  store float %div18.1.i159, ptr %add.ptr20.1.i160, align 4, !dbg !17, !tbaa !18
  %166 = load float, ptr %add.ptr.2.i161, align 32, !dbg !17, !tbaa !18
  %167 = load float, ptr %add.ptr3.2.i162, align 4, !dbg !17, !tbaa !18
  %168 = load float, ptr %add.ptr5.2.i163, align 8, !dbg !17, !tbaa !18
  %169 = load float, ptr %add.ptr7.2.i164, align 4, !dbg !17, !tbaa !18
  %170 = call float @llvm.xpu.exp2f(float %166), !dbg !17
  %171 = call float @llvm.xpu.exp2f(float %167), !dbg !17
  %172 = call float @llvm.xpu.exp2f(float %168), !dbg !17
  %173 = call float @llvm.xpu.exp2f(float %169), !dbg !17
  %add.2.i165 = fadd float %170, 1.000000e+00, !dbg !17
  %div.2.i166 = fdiv float 1.000000e+00, %add.2.i165, !dbg !17
  store float %div.2.i166, ptr %add.ptr8.2.i167, align 32, !dbg !17, !tbaa !18
  %add9.2.i168 = fadd float %171, 1.000000e+00, !dbg !17
  %div10.2.i169 = fdiv float 1.000000e+00, %add9.2.i168, !dbg !17
  store float %div10.2.i169, ptr %add.ptr12.2.i170, align 4, !dbg !17, !tbaa !18
  %add13.2.i171 = fadd float %172, 1.000000e+00, !dbg !17
  %div14.2.i172 = fdiv float 1.000000e+00, %add13.2.i171, !dbg !17
  store float %div14.2.i172, ptr %add.ptr16.2.i173, align 8, !dbg !17, !tbaa !18
  %add17.2.i174 = fadd float %173, 1.000000e+00, !dbg !17
  %div18.2.i175 = fdiv float 1.000000e+00, %add17.2.i174, !dbg !17
  store float %div18.2.i175, ptr %add.ptr20.2.i176, align 4, !dbg !17, !tbaa !18
  %174 = load float, ptr %add.ptr.3.i177, align 16, !dbg !17, !tbaa !18
  %175 = load float, ptr %add.ptr3.3.i178, align 4, !dbg !17, !tbaa !18
  %176 = load float, ptr %add.ptr5.3.i179, align 8, !dbg !17, !tbaa !18
  %177 = load float, ptr %add.ptr7.3.i180, align 4, !dbg !17, !tbaa !18
  %178 = call float @llvm.xpu.exp2f(float %174), !dbg !17
  %179 = call float @llvm.xpu.exp2f(float %175), !dbg !17
  %180 = call float @llvm.xpu.exp2f(float %176), !dbg !17
  %181 = call float @llvm.xpu.exp2f(float %177), !dbg !17
  %add.3.i181 = fadd float %178, 1.000000e+00, !dbg !17
  %div.3.i182 = fdiv float 1.000000e+00, %add.3.i181, !dbg !17
  store float %div.3.i182, ptr %add.ptr8.3.i183, align 16, !dbg !17, !tbaa !18
  %add9.3.i184 = fadd float %179, 1.000000e+00, !dbg !17
  %div10.3.i185 = fdiv float 1.000000e+00, %add9.3.i184, !dbg !17
  store float %div10.3.i185, ptr %add.ptr12.3.i186, align 4, !dbg !17, !tbaa !18
  %add13.3.i187 = fadd float %180, 1.000000e+00, !dbg !17
  %div14.3.i188 = fdiv float 1.000000e+00, %add13.3.i187, !dbg !17
  store float %div14.3.i188, ptr %add.ptr16.3.i189, align 8, !dbg !17, !tbaa !18
  %add17.3.i190 = fadd float %181, 1.000000e+00, !dbg !17
  %div18.3.i191 = fdiv float 1.000000e+00, %add17.3.i190, !dbg !17
  store float %div18.3.i191, ptr %add.ptr20.3.i192, align 4, !dbg !17, !tbaa !18
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %182 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %vla134.i130, i32 0), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla33.i129), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla134.i130), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla33.i193), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla134.i194), !dbg !17
  %183 = bitcast <16 x float> %43 to <16 x i32>, !dbg !17
  call void @llvm.xpu.vstore_mask16_mr1(<16 x i32> %183, ptr nonnull %vla33.i193, i32 0), !dbg !17
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %184 = load float, ptr %vla33.i193, align 64, !dbg !17, !tbaa !18
  %185 = load float, ptr %add.ptr3.i195, align 4, !dbg !17, !tbaa !18
  %186 = load float, ptr %add.ptr5.i196, align 8, !dbg !17, !tbaa !18
  %187 = load float, ptr %add.ptr7.i197, align 4, !dbg !17, !tbaa !18
  %188 = call float @llvm.xpu.exp2f(float %184), !dbg !17
  %189 = call float @llvm.xpu.exp2f(float %185), !dbg !17
  %190 = call float @llvm.xpu.exp2f(float %186), !dbg !17
  %191 = call float @llvm.xpu.exp2f(float %187), !dbg !17
  %add.i198 = fadd float %188, 1.000000e+00, !dbg !17
  %div.i199 = fdiv float 1.000000e+00, %add.i198, !dbg !17
  store float %div.i199, ptr %vla134.i194, align 64, !dbg !17, !tbaa !18
  %add9.i200 = fadd float %189, 1.000000e+00, !dbg !17
  %div10.i201 = fdiv float 1.000000e+00, %add9.i200, !dbg !17
  store float %div10.i201, ptr %add.ptr12.i202, align 4, !dbg !17, !tbaa !18
  %add13.i203 = fadd float %190, 1.000000e+00, !dbg !17
  %div14.i204 = fdiv float 1.000000e+00, %add13.i203, !dbg !17
  store float %div14.i204, ptr %add.ptr16.i205, align 8, !dbg !17, !tbaa !18
  %add17.i206 = fadd float %191, 1.000000e+00, !dbg !17
  %div18.i207 = fdiv float 1.000000e+00, %add17.i206, !dbg !17
  store float %div18.i207, ptr %add.ptr20.i208, align 4, !dbg !17, !tbaa !18
  %192 = load float, ptr %add.ptr.1.i209, align 16, !dbg !17, !tbaa !18
  %193 = load float, ptr %add.ptr3.1.i210, align 4, !dbg !17, !tbaa !18
  %194 = load float, ptr %add.ptr5.1.i211, align 8, !dbg !17, !tbaa !18
  %195 = load float, ptr %add.ptr7.1.i212, align 4, !dbg !17, !tbaa !18
  %196 = call float @llvm.xpu.exp2f(float %192), !dbg !17
  %197 = call float @llvm.xpu.exp2f(float %193), !dbg !17
  %198 = call float @llvm.xpu.exp2f(float %194), !dbg !17
  %199 = call float @llvm.xpu.exp2f(float %195), !dbg !17
  %add.1.i213 = fadd float %196, 1.000000e+00, !dbg !17
  %div.1.i214 = fdiv float 1.000000e+00, %add.1.i213, !dbg !17
  store float %div.1.i214, ptr %add.ptr8.1.i215, align 16, !dbg !17, !tbaa !18
  %add9.1.i216 = fadd float %197, 1.000000e+00, !dbg !17
  %div10.1.i217 = fdiv float 1.000000e+00, %add9.1.i216, !dbg !17
  store float %div10.1.i217, ptr %add.ptr12.1.i218, align 4, !dbg !17, !tbaa !18
  %add13.1.i219 = fadd float %198, 1.000000e+00, !dbg !17
  %div14.1.i220 = fdiv float 1.000000e+00, %add13.1.i219, !dbg !17
  store float %div14.1.i220, ptr %add.ptr16.1.i221, align 8, !dbg !17, !tbaa !18
  %add17.1.i222 = fadd float %199, 1.000000e+00, !dbg !17
  %div18.1.i223 = fdiv float 1.000000e+00, %add17.1.i222, !dbg !17
  store float %div18.1.i223, ptr %add.ptr20.1.i224, align 4, !dbg !17, !tbaa !18
  %200 = load float, ptr %add.ptr.2.i225, align 32, !dbg !17, !tbaa !18
  %201 = load float, ptr %add.ptr3.2.i226, align 4, !dbg !17, !tbaa !18
  %202 = load float, ptr %add.ptr5.2.i227, align 8, !dbg !17, !tbaa !18
  %203 = load float, ptr %add.ptr7.2.i228, align 4, !dbg !17, !tbaa !18
  %204 = call float @llvm.xpu.exp2f(float %200), !dbg !17
  %205 = call float @llvm.xpu.exp2f(float %201), !dbg !17
  %206 = call float @llvm.xpu.exp2f(float %202), !dbg !17
  %207 = call float @llvm.xpu.exp2f(float %203), !dbg !17
  %add.2.i229 = fadd float %204, 1.000000e+00, !dbg !17
  %div.2.i230 = fdiv float 1.000000e+00, %add.2.i229, !dbg !17
  store float %div.2.i230, ptr %add.ptr8.2.i231, align 32, !dbg !17, !tbaa !18
  %add9.2.i232 = fadd float %205, 1.000000e+00, !dbg !17
  %div10.2.i233 = fdiv float 1.000000e+00, %add9.2.i232, !dbg !17
  store float %div10.2.i233, ptr %add.ptr12.2.i234, align 4, !dbg !17, !tbaa !18
  %add13.2.i235 = fadd float %206, 1.000000e+00, !dbg !17
  %div14.2.i236 = fdiv float 1.000000e+00, %add13.2.i235, !dbg !17
  store float %div14.2.i236, ptr %add.ptr16.2.i237, align 8, !dbg !17, !tbaa !18
  %add17.2.i238 = fadd float %207, 1.000000e+00, !dbg !17
  %div18.2.i239 = fdiv float 1.000000e+00, %add17.2.i238, !dbg !17
  store float %div18.2.i239, ptr %add.ptr20.2.i240, align 4, !dbg !17, !tbaa !18
  %208 = load float, ptr %add.ptr.3.i241, align 16, !dbg !17, !tbaa !18
  %209 = load float, ptr %add.ptr3.3.i242, align 4, !dbg !17, !tbaa !18
  %210 = load float, ptr %add.ptr5.3.i243, align 8, !dbg !17, !tbaa !18
  %211 = load float, ptr %add.ptr7.3.i244, align 4, !dbg !17, !tbaa !18
  %212 = call float @llvm.xpu.exp2f(float %208), !dbg !17
  %213 = call float @llvm.xpu.exp2f(float %209), !dbg !17
  %214 = call float @llvm.xpu.exp2f(float %210), !dbg !17
  %215 = call float @llvm.xpu.exp2f(float %211), !dbg !17
  %add.3.i245 = fadd float %212, 1.000000e+00, !dbg !17
  %div.3.i246 = fdiv float 1.000000e+00, %add.3.i245, !dbg !17
  store float %div.3.i246, ptr %add.ptr8.3.i247, align 16, !dbg !17, !tbaa !18
  %add9.3.i248 = fadd float %213, 1.000000e+00, !dbg !17
  %div10.3.i249 = fdiv float 1.000000e+00, %add9.3.i248, !dbg !17
  store float %div10.3.i249, ptr %add.ptr12.3.i250, align 4, !dbg !17, !tbaa !18
  %add13.3.i251 = fadd float %214, 1.000000e+00, !dbg !17
  %div14.3.i252 = fdiv float 1.000000e+00, %add13.3.i251, !dbg !17
  store float %div14.3.i252, ptr %add.ptr16.3.i253, align 8, !dbg !17, !tbaa !18
  %add17.3.i254 = fadd float %215, 1.000000e+00, !dbg !17
  %div18.3.i255 = fdiv float 1.000000e+00, %add17.3.i254, !dbg !17
  store float %div18.3.i255, ptr %add.ptr20.3.i256, align 4, !dbg !17, !tbaa !18
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %216 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %vla134.i194, i32 0), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla33.i193), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla134.i194), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla33.i257), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla134.i258), !dbg !17
  %217 = bitcast <16 x float> %44 to <16 x i32>, !dbg !17
  call void @llvm.xpu.vstore_mask16_mr1(<16 x i32> %217, ptr nonnull %vla33.i257, i32 0), !dbg !17
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %218 = load float, ptr %vla33.i257, align 64, !dbg !17, !tbaa !18
  %219 = load float, ptr %add.ptr3.i259, align 4, !dbg !17, !tbaa !18
  %220 = load float, ptr %add.ptr5.i260, align 8, !dbg !17, !tbaa !18
  %221 = load float, ptr %add.ptr7.i261, align 4, !dbg !17, !tbaa !18
  %222 = call float @llvm.xpu.exp2f(float %218), !dbg !17
  %223 = call float @llvm.xpu.exp2f(float %219), !dbg !17
  %224 = call float @llvm.xpu.exp2f(float %220), !dbg !17
  %225 = call float @llvm.xpu.exp2f(float %221), !dbg !17
  %add.i262 = fadd float %222, 1.000000e+00, !dbg !17
  %div.i263 = fdiv float 1.000000e+00, %add.i262, !dbg !17
  store float %div.i263, ptr %vla134.i258, align 64, !dbg !17, !tbaa !18
  %add9.i264 = fadd float %223, 1.000000e+00, !dbg !17
  %div10.i265 = fdiv float 1.000000e+00, %add9.i264, !dbg !17
  store float %div10.i265, ptr %add.ptr12.i266, align 4, !dbg !17, !tbaa !18
  %add13.i267 = fadd float %224, 1.000000e+00, !dbg !17
  %div14.i268 = fdiv float 1.000000e+00, %add13.i267, !dbg !17
  store float %div14.i268, ptr %add.ptr16.i269, align 8, !dbg !17, !tbaa !18
  %add17.i270 = fadd float %225, 1.000000e+00, !dbg !17
  %div18.i271 = fdiv float 1.000000e+00, %add17.i270, !dbg !17
  store float %div18.i271, ptr %add.ptr20.i272, align 4, !dbg !17, !tbaa !18
  %226 = load float, ptr %add.ptr.1.i273, align 16, !dbg !17, !tbaa !18
  %227 = load float, ptr %add.ptr3.1.i274, align 4, !dbg !17, !tbaa !18
  %228 = load float, ptr %add.ptr5.1.i275, align 8, !dbg !17, !tbaa !18
  %229 = load float, ptr %add.ptr7.1.i276, align 4, !dbg !17, !tbaa !18
  %230 = call float @llvm.xpu.exp2f(float %226), !dbg !17
  %231 = call float @llvm.xpu.exp2f(float %227), !dbg !17
  %232 = call float @llvm.xpu.exp2f(float %228), !dbg !17
  %233 = call float @llvm.xpu.exp2f(float %229), !dbg !17
  %add.1.i277 = fadd float %230, 1.000000e+00, !dbg !17
  %div.1.i278 = fdiv float 1.000000e+00, %add.1.i277, !dbg !17
  store float %div.1.i278, ptr %add.ptr8.1.i279, align 16, !dbg !17, !tbaa !18
  %add9.1.i280 = fadd float %231, 1.000000e+00, !dbg !17
  %div10.1.i281 = fdiv float 1.000000e+00, %add9.1.i280, !dbg !17
  store float %div10.1.i281, ptr %add.ptr12.1.i282, align 4, !dbg !17, !tbaa !18
  %add13.1.i283 = fadd float %232, 1.000000e+00, !dbg !17
  %div14.1.i284 = fdiv float 1.000000e+00, %add13.1.i283, !dbg !17
  store float %div14.1.i284, ptr %add.ptr16.1.i285, align 8, !dbg !17, !tbaa !18
  %add17.1.i286 = fadd float %233, 1.000000e+00, !dbg !17
  %div18.1.i287 = fdiv float 1.000000e+00, %add17.1.i286, !dbg !17
  store float %div18.1.i287, ptr %add.ptr20.1.i288, align 4, !dbg !17, !tbaa !18
  %234 = load float, ptr %add.ptr.2.i289, align 32, !dbg !17, !tbaa !18
  %235 = load float, ptr %add.ptr3.2.i290, align 4, !dbg !17, !tbaa !18
  %236 = load float, ptr %add.ptr5.2.i291, align 8, !dbg !17, !tbaa !18
  %237 = load float, ptr %add.ptr7.2.i292, align 4, !dbg !17, !tbaa !18
  %238 = call float @llvm.xpu.exp2f(float %234), !dbg !17
  %239 = call float @llvm.xpu.exp2f(float %235), !dbg !17
  %240 = call float @llvm.xpu.exp2f(float %236), !dbg !17
  %241 = call float @llvm.xpu.exp2f(float %237), !dbg !17
  %add.2.i293 = fadd float %238, 1.000000e+00, !dbg !17
  %div.2.i294 = fdiv float 1.000000e+00, %add.2.i293, !dbg !17
  store float %div.2.i294, ptr %add.ptr8.2.i295, align 32, !dbg !17, !tbaa !18
  %add9.2.i296 = fadd float %239, 1.000000e+00, !dbg !17
  %div10.2.i297 = fdiv float 1.000000e+00, %add9.2.i296, !dbg !17
  store float %div10.2.i297, ptr %add.ptr12.2.i298, align 4, !dbg !17, !tbaa !18
  %add13.2.i299 = fadd float %240, 1.000000e+00, !dbg !17
  %div14.2.i300 = fdiv float 1.000000e+00, %add13.2.i299, !dbg !17
  store float %div14.2.i300, ptr %add.ptr16.2.i301, align 8, !dbg !17, !tbaa !18
  %add17.2.i302 = fadd float %241, 1.000000e+00, !dbg !17
  %div18.2.i303 = fdiv float 1.000000e+00, %add17.2.i302, !dbg !17
  store float %div18.2.i303, ptr %add.ptr20.2.i304, align 4, !dbg !17, !tbaa !18
  %242 = load float, ptr %add.ptr.3.i305, align 16, !dbg !17, !tbaa !18
  %243 = load float, ptr %add.ptr3.3.i306, align 4, !dbg !17, !tbaa !18
  %244 = load float, ptr %add.ptr5.3.i307, align 8, !dbg !17, !tbaa !18
  %245 = load float, ptr %add.ptr7.3.i308, align 4, !dbg !17, !tbaa !18
  %246 = call float @llvm.xpu.exp2f(float %242), !dbg !17
  %247 = call float @llvm.xpu.exp2f(float %243), !dbg !17
  %248 = call float @llvm.xpu.exp2f(float %244), !dbg !17
  %249 = call float @llvm.xpu.exp2f(float %245), !dbg !17
  %add.3.i309 = fadd float %246, 1.000000e+00, !dbg !17
  %div.3.i310 = fdiv float 1.000000e+00, %add.3.i309, !dbg !17
  store float %div.3.i310, ptr %add.ptr8.3.i311, align 16, !dbg !17, !tbaa !18
  %add9.3.i312 = fadd float %247, 1.000000e+00, !dbg !17
  %div10.3.i313 = fdiv float 1.000000e+00, %add9.3.i312, !dbg !17
  store float %div10.3.i313, ptr %add.ptr12.3.i314, align 4, !dbg !17, !tbaa !18
  %add13.3.i315 = fadd float %248, 1.000000e+00, !dbg !17
  %div14.3.i316 = fdiv float 1.000000e+00, %add13.3.i315, !dbg !17
  store float %div14.3.i316, ptr %add.ptr16.3.i317, align 8, !dbg !17, !tbaa !18
  %add17.3.i318 = fadd float %249, 1.000000e+00, !dbg !17
  %div18.3.i319 = fdiv float 1.000000e+00, %add17.3.i318, !dbg !17
  store float %div18.3.i319, ptr %add.ptr20.3.i320, align 4, !dbg !17, !tbaa !18
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %250 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %vla134.i258, i32 0), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla33.i257), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla134.i258), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla33.i321), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla134.i322), !dbg !17
  %251 = bitcast <16 x float> %45 to <16 x i32>, !dbg !17
  call void @llvm.xpu.vstore_mask16_mr1(<16 x i32> %251, ptr nonnull %vla33.i321, i32 0), !dbg !17
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %252 = load float, ptr %vla33.i321, align 64, !dbg !17, !tbaa !18
  %253 = load float, ptr %add.ptr3.i323, align 4, !dbg !17, !tbaa !18
  %254 = load float, ptr %add.ptr5.i324, align 8, !dbg !17, !tbaa !18
  %255 = load float, ptr %add.ptr7.i325, align 4, !dbg !17, !tbaa !18
  %256 = call float @llvm.xpu.exp2f(float %252), !dbg !17
  %257 = call float @llvm.xpu.exp2f(float %253), !dbg !17
  %258 = call float @llvm.xpu.exp2f(float %254), !dbg !17
  %259 = call float @llvm.xpu.exp2f(float %255), !dbg !17
  %add.i326 = fadd float %256, 1.000000e+00, !dbg !17
  %div.i327 = fdiv float 1.000000e+00, %add.i326, !dbg !17
  store float %div.i327, ptr %vla134.i322, align 64, !dbg !17, !tbaa !18
  %add9.i328 = fadd float %257, 1.000000e+00, !dbg !17
  %div10.i329 = fdiv float 1.000000e+00, %add9.i328, !dbg !17
  store float %div10.i329, ptr %add.ptr12.i330, align 4, !dbg !17, !tbaa !18
  %add13.i331 = fadd float %258, 1.000000e+00, !dbg !17
  %div14.i332 = fdiv float 1.000000e+00, %add13.i331, !dbg !17
  store float %div14.i332, ptr %add.ptr16.i333, align 8, !dbg !17, !tbaa !18
  %add17.i334 = fadd float %259, 1.000000e+00, !dbg !17
  %div18.i335 = fdiv float 1.000000e+00, %add17.i334, !dbg !17
  store float %div18.i335, ptr %add.ptr20.i336, align 4, !dbg !17, !tbaa !18
  %260 = load float, ptr %add.ptr.1.i337, align 16, !dbg !17, !tbaa !18
  %261 = load float, ptr %add.ptr3.1.i338, align 4, !dbg !17, !tbaa !18
  %262 = load float, ptr %add.ptr5.1.i339, align 8, !dbg !17, !tbaa !18
  %263 = load float, ptr %add.ptr7.1.i340, align 4, !dbg !17, !tbaa !18
  %264 = call float @llvm.xpu.exp2f(float %260), !dbg !17
  %265 = call float @llvm.xpu.exp2f(float %261), !dbg !17
  %266 = call float @llvm.xpu.exp2f(float %262), !dbg !17
  %267 = call float @llvm.xpu.exp2f(float %263), !dbg !17
  %add.1.i341 = fadd float %264, 1.000000e+00, !dbg !17
  %div.1.i342 = fdiv float 1.000000e+00, %add.1.i341, !dbg !17
  store float %div.1.i342, ptr %add.ptr8.1.i343, align 16, !dbg !17, !tbaa !18
  %add9.1.i344 = fadd float %265, 1.000000e+00, !dbg !17
  %div10.1.i345 = fdiv float 1.000000e+00, %add9.1.i344, !dbg !17
  store float %div10.1.i345, ptr %add.ptr12.1.i346, align 4, !dbg !17, !tbaa !18
  %add13.1.i347 = fadd float %266, 1.000000e+00, !dbg !17
  %div14.1.i348 = fdiv float 1.000000e+00, %add13.1.i347, !dbg !17
  store float %div14.1.i348, ptr %add.ptr16.1.i349, align 8, !dbg !17, !tbaa !18
  %add17.1.i350 = fadd float %267, 1.000000e+00, !dbg !17
  %div18.1.i351 = fdiv float 1.000000e+00, %add17.1.i350, !dbg !17
  store float %div18.1.i351, ptr %add.ptr20.1.i352, align 4, !dbg !17, !tbaa !18
  %268 = load float, ptr %add.ptr.2.i353, align 32, !dbg !17, !tbaa !18
  %269 = load float, ptr %add.ptr3.2.i354, align 4, !dbg !17, !tbaa !18
  %270 = load float, ptr %add.ptr5.2.i355, align 8, !dbg !17, !tbaa !18
  %271 = load float, ptr %add.ptr7.2.i356, align 4, !dbg !17, !tbaa !18
  %272 = call float @llvm.xpu.exp2f(float %268), !dbg !17
  %273 = call float @llvm.xpu.exp2f(float %269), !dbg !17
  %274 = call float @llvm.xpu.exp2f(float %270), !dbg !17
  %275 = call float @llvm.xpu.exp2f(float %271), !dbg !17
  %add.2.i357 = fadd float %272, 1.000000e+00, !dbg !17
  %div.2.i358 = fdiv float 1.000000e+00, %add.2.i357, !dbg !17
  store float %div.2.i358, ptr %add.ptr8.2.i359, align 32, !dbg !17, !tbaa !18
  %add9.2.i360 = fadd float %273, 1.000000e+00, !dbg !17
  %div10.2.i361 = fdiv float 1.000000e+00, %add9.2.i360, !dbg !17
  store float %div10.2.i361, ptr %add.ptr12.2.i362, align 4, !dbg !17, !tbaa !18
  %add13.2.i363 = fadd float %274, 1.000000e+00, !dbg !17
  %div14.2.i364 = fdiv float 1.000000e+00, %add13.2.i363, !dbg !17
  store float %div14.2.i364, ptr %add.ptr16.2.i365, align 8, !dbg !17, !tbaa !18
  %add17.2.i366 = fadd float %275, 1.000000e+00, !dbg !17
  %div18.2.i367 = fdiv float 1.000000e+00, %add17.2.i366, !dbg !17
  store float %div18.2.i367, ptr %add.ptr20.2.i368, align 4, !dbg !17, !tbaa !18
  %276 = load float, ptr %add.ptr.3.i369, align 16, !dbg !17, !tbaa !18
  %277 = load float, ptr %add.ptr3.3.i370, align 4, !dbg !17, !tbaa !18
  %278 = load float, ptr %add.ptr5.3.i371, align 8, !dbg !17, !tbaa !18
  %279 = load float, ptr %add.ptr7.3.i372, align 4, !dbg !17, !tbaa !18
  %280 = call float @llvm.xpu.exp2f(float %276), !dbg !17
  %281 = call float @llvm.xpu.exp2f(float %277), !dbg !17
  %282 = call float @llvm.xpu.exp2f(float %278), !dbg !17
  %283 = call float @llvm.xpu.exp2f(float %279), !dbg !17
  %add.3.i373 = fadd float %280, 1.000000e+00, !dbg !17
  %div.3.i374 = fdiv float 1.000000e+00, %add.3.i373, !dbg !17
  store float %div.3.i374, ptr %add.ptr8.3.i375, align 16, !dbg !17, !tbaa !18
  %add9.3.i376 = fadd float %281, 1.000000e+00, !dbg !17
  %div10.3.i377 = fdiv float 1.000000e+00, %add9.3.i376, !dbg !17
  store float %div10.3.i377, ptr %add.ptr12.3.i378, align 4, !dbg !17, !tbaa !18
  %add13.3.i379 = fadd float %282, 1.000000e+00, !dbg !17
  %div14.3.i380 = fdiv float 1.000000e+00, %add13.3.i379, !dbg !17
  store float %div14.3.i380, ptr %add.ptr16.3.i381, align 8, !dbg !17, !tbaa !18
  %add17.3.i382 = fadd float %283, 1.000000e+00, !dbg !17
  %div18.3.i383 = fdiv float 1.000000e+00, %add17.3.i382, !dbg !17
  store float %div18.3.i383, ptr %add.ptr20.3.i384, align 4, !dbg !17, !tbaa !18
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %284 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %vla134.i322, i32 0), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla33.i321), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla134.i322), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla33.i385), !dbg !17
  call void @llvm.lifetime.start.p0(ptr nonnull %vla134.i386), !dbg !17
  %285 = bitcast <16 x float> %46 to <16 x i32>, !dbg !17
  call void @llvm.xpu.vstore_mask16_mr1(<16 x i32> %285, ptr nonnull %vla33.i385, i32 0), !dbg !17
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %286 = load float, ptr %vla33.i385, align 64, !dbg !17, !tbaa !18
  %287 = load float, ptr %add.ptr3.i387, align 4, !dbg !17, !tbaa !18
  %288 = load float, ptr %add.ptr5.i388, align 8, !dbg !17, !tbaa !18
  %289 = load float, ptr %add.ptr7.i389, align 4, !dbg !17, !tbaa !18
  %290 = call float @llvm.xpu.exp2f(float %286), !dbg !17
  %291 = call float @llvm.xpu.exp2f(float %287), !dbg !17
  %292 = call float @llvm.xpu.exp2f(float %288), !dbg !17
  %293 = call float @llvm.xpu.exp2f(float %289), !dbg !17
  %add.i390 = fadd float %290, 1.000000e+00, !dbg !17
  %div.i391 = fdiv float 1.000000e+00, %add.i390, !dbg !17
  store float %div.i391, ptr %vla134.i386, align 64, !dbg !17, !tbaa !18
  %add9.i392 = fadd float %291, 1.000000e+00, !dbg !17
  %div10.i393 = fdiv float 1.000000e+00, %add9.i392, !dbg !17
  store float %div10.i393, ptr %add.ptr12.i394, align 4, !dbg !17, !tbaa !18
  %add13.i395 = fadd float %292, 1.000000e+00, !dbg !17
  %div14.i396 = fdiv float 1.000000e+00, %add13.i395, !dbg !17
  store float %div14.i396, ptr %add.ptr16.i397, align 8, !dbg !17, !tbaa !18
  %add17.i398 = fadd float %293, 1.000000e+00, !dbg !17
  %div18.i399 = fdiv float 1.000000e+00, %add17.i398, !dbg !17
  store float %div18.i399, ptr %add.ptr20.i400, align 4, !dbg !17, !tbaa !18
  %294 = load float, ptr %add.ptr.1.i401, align 16, !dbg !17, !tbaa !18
  %295 = load float, ptr %add.ptr3.1.i402, align 4, !dbg !17, !tbaa !18
  %296 = load float, ptr %add.ptr5.1.i403, align 8, !dbg !17, !tbaa !18
  %297 = load float, ptr %add.ptr7.1.i404, align 4, !dbg !17, !tbaa !18
  %298 = call float @llvm.xpu.exp2f(float %294), !dbg !17
  %299 = call float @llvm.xpu.exp2f(float %295), !dbg !17
  %300 = call float @llvm.xpu.exp2f(float %296), !dbg !17
  %301 = call float @llvm.xpu.exp2f(float %297), !dbg !17
  %add.1.i405 = fadd float %298, 1.000000e+00, !dbg !17
  %div.1.i406 = fdiv float 1.000000e+00, %add.1.i405, !dbg !17
  store float %div.1.i406, ptr %add.ptr8.1.i407, align 16, !dbg !17, !tbaa !18
  %add9.1.i408 = fadd float %299, 1.000000e+00, !dbg !17
  %div10.1.i409 = fdiv float 1.000000e+00, %add9.1.i408, !dbg !17
  store float %div10.1.i409, ptr %add.ptr12.1.i410, align 4, !dbg !17, !tbaa !18
  %add13.1.i411 = fadd float %300, 1.000000e+00, !dbg !17
  %div14.1.i412 = fdiv float 1.000000e+00, %add13.1.i411, !dbg !17
  store float %div14.1.i412, ptr %add.ptr16.1.i413, align 8, !dbg !17, !tbaa !18
  %add17.1.i414 = fadd float %301, 1.000000e+00, !dbg !17
  %div18.1.i415 = fdiv float 1.000000e+00, %add17.1.i414, !dbg !17
  store float %div18.1.i415, ptr %add.ptr20.1.i416, align 4, !dbg !17, !tbaa !18
  %302 = load float, ptr %add.ptr.2.i417, align 32, !dbg !17, !tbaa !18
  %303 = load float, ptr %add.ptr3.2.i418, align 4, !dbg !17, !tbaa !18
  %304 = load float, ptr %add.ptr5.2.i419, align 8, !dbg !17, !tbaa !18
  %305 = load float, ptr %add.ptr7.2.i420, align 4, !dbg !17, !tbaa !18
  %306 = call float @llvm.xpu.exp2f(float %302), !dbg !17
  %307 = call float @llvm.xpu.exp2f(float %303), !dbg !17
  %308 = call float @llvm.xpu.exp2f(float %304), !dbg !17
  %309 = call float @llvm.xpu.exp2f(float %305), !dbg !17
  %add.2.i421 = fadd float %306, 1.000000e+00, !dbg !17
  %div.2.i422 = fdiv float 1.000000e+00, %add.2.i421, !dbg !17
  store float %div.2.i422, ptr %add.ptr8.2.i423, align 32, !dbg !17, !tbaa !18
  %add9.2.i424 = fadd float %307, 1.000000e+00, !dbg !17
  %div10.2.i425 = fdiv float 1.000000e+00, %add9.2.i424, !dbg !17
  store float %div10.2.i425, ptr %add.ptr12.2.i426, align 4, !dbg !17, !tbaa !18
  %add13.2.i427 = fadd float %308, 1.000000e+00, !dbg !17
  %div14.2.i428 = fdiv float 1.000000e+00, %add13.2.i427, !dbg !17
  store float %div14.2.i428, ptr %add.ptr16.2.i429, align 8, !dbg !17, !tbaa !18
  %add17.2.i430 = fadd float %309, 1.000000e+00, !dbg !17
  %div18.2.i431 = fdiv float 1.000000e+00, %add17.2.i430, !dbg !17
  store float %div18.2.i431, ptr %add.ptr20.2.i432, align 4, !dbg !17, !tbaa !18
  %310 = load float, ptr %add.ptr.3.i433, align 16, !dbg !17, !tbaa !18
  %311 = load float, ptr %add.ptr3.3.i434, align 4, !dbg !17, !tbaa !18
  %312 = load float, ptr %add.ptr5.3.i435, align 8, !dbg !17, !tbaa !18
  %313 = load float, ptr %add.ptr7.3.i436, align 4, !dbg !17, !tbaa !18
  %314 = call float @llvm.xpu.exp2f(float %310), !dbg !17
  %315 = call float @llvm.xpu.exp2f(float %311), !dbg !17
  %316 = call float @llvm.xpu.exp2f(float %312), !dbg !17
  %317 = call float @llvm.xpu.exp2f(float %313), !dbg !17
  %add.3.i437 = fadd float %314, 1.000000e+00, !dbg !17
  %div.3.i438 = fdiv float 1.000000e+00, %add.3.i437, !dbg !17
  store float %div.3.i438, ptr %add.ptr8.3.i439, align 16, !dbg !17, !tbaa !18
  %add9.3.i440 = fadd float %315, 1.000000e+00, !dbg !17
  %div10.3.i441 = fdiv float 1.000000e+00, %add9.3.i440, !dbg !17
  store float %div10.3.i441, ptr %add.ptr12.3.i442, align 4, !dbg !17, !tbaa !18
  %add13.3.i443 = fadd float %316, 1.000000e+00, !dbg !17
  %div14.3.i444 = fdiv float 1.000000e+00, %add13.3.i443, !dbg !17
  store float %div14.3.i444, ptr %add.ptr16.3.i445, align 8, !dbg !17, !tbaa !18
  %add17.3.i446 = fadd float %317, 1.000000e+00, !dbg !17
  %div18.3.i447 = fdiv float 1.000000e+00, %add17.3.i446, !dbg !17
  store float %div18.3.i447, ptr %add.ptr20.3.i448, align 4, !dbg !17, !tbaa !18
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !17
  %318 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %vla134.i386, i32 0), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla33.i385), !dbg !17
  call void @llvm.lifetime.end.p0(ptr nonnull %vla134.i386), !dbg !17
  store <16 x i32> %80, ptr %18, align 64, !dbg !22
  store <16 x i32> %114, ptr %25, align 64, !dbg !22
  store <16 x i32> %148, ptr %27, align 64, !dbg !22
  store <16 x i32> %182, ptr %29, align 64, !dbg !22
  store <16 x i32> %216, ptr %31, align 64, !dbg !22
  store <16 x i32> %250, ptr %33, align 64, !dbg !22
  store <16 x i32> %284, ptr %35, align 64, !dbg !22
  store <16 x i32> %318, ptr %37, align 64, !dbg !22
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !22
  call void @llvm.xpu.lm2gm_v3(ptr addrspace(1) %22, ptr nonnull %18, i32 0, i32 512), !dbg !22
  call void @llvm.xpu.mfence.v2(i32 1), !dbg !22
  %319 = add i32 %15, %7
  %320 = icmp slt i32 %319, %9
  br i1 %320, label %14, label %._crit_edge

._crit_edge:                                      ; preds = %14, %5
  ret void, !dbg !23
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
  br i1 %cmp.not, label %while.end, label %for.cond.preheader, !llvm.loop !24

for.body:                                         ; preds = %for.cond.preheader, %for.body
  %i.04 = phi i32 [ 0, %for.cond.preheader ], [ %inc, %for.body ]
  tail call void asm sideeffect "nop", ""() #9, !srcloc !26
  %inc = add nuw nsw i32 %i.04, 1
  %exitcond.not = icmp eq i32 %inc, %nop_time.06
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !27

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

; Function Attrs: nounwind memory(write, errnomem: none, target_mem0: none, target_mem1: none)
; Unknown intrinsic
declare void @llvm.xpu.vstore_mask16_mr1(<16 x i32>, ptr, i32) #6

; Function Attrs: nofree nosync nounwind memory(none)
; Unknown intrinsic
declare float @llvm.xpu.exp2f(float) #1

; Function Attrs: nofree nounwind memory(read, errnomem: none, target_mem0: none, target_mem1: none)
; Unknown intrinsic
declare <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr, i32) #7

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(ptr captures(none)) #8

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(ptr captures(none)) #8

attributes #0 = { nounwind "correctly-rounded-divide-sqrt-fp-math"="false" "disable-tail-calls"="false" "frame-pointer"="all" "less-precise-fpmad"="false" "min-legal-vector-width"="0" "no-infs-fp-math"="false" "no-jump-tables"="false" "no-nans-fp-math"="false" "no-signed-zeros-fp-math"="false" "no-trapping-math"="false" "stack-protector-buffer-size"="8" "target-cpu"="xpu3" "unsafe-fp-math"="false" "use-soft-float"="false" }
attributes #1 = { nofree nosync nounwind memory(none) }
attributes #2 = { nounwind memory(argmem: readwrite) }
attributes #3 = { nounwind }
attributes #4 = { convergent mustprogress nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #5 = { alwaysinline mustprogress nounwind memory(readwrite, argmem: none, inaccessiblemem: none, target_mem0: none, target_mem1: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #6 = { nounwind memory(write, errnomem: none, target_mem0: none, target_mem1: none) }
attributes #7 = { nofree nounwind memory(read, errnomem: none, target_mem0: none, target_mem1: none) }
attributes #8 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #9 = { convergent nounwind }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4}
!xpu.host.triple = !{!5}
!llvm.ident = !{!6}
!xpu.annotations = !{!7}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "case.py", directory: "<run>/cases/U19")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 1, !"wchar_size", i32 4}
!4 = !{i32 7, !"frame-pointer", i32 2}
!5 = !{!"x86_64-baidu-linux-gnu"}
!6 = !{!"KUNLUNXIN XPU C/C++ Compiler Version 4.0.0, based on clang version 19.1.7 (bdb544dfaf36eaf72cf23af662770754ad34f181)"}
!7 = !{ptr @sigmoid, !"kernel", i32 1}
!8 = distinct !DISubprogram(name: "sigmoid", linkageName: "sigmoid", scope: !1, file: !1, line: 9, type: !9, scopeLine: 9, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!9 = !DISubroutineType(cc: DW_CC_normal, types: !10)
!10 = !{}
!11 = !DILocation(line: 11, column: 49, scope: !8)
!12 = !DILocation(line: 10, column: 27, scope: !8)
!13 = !DILocation(line: 10, column: 35, scope: !8)
!14 = !DILocation(line: 11, column: 17, scope: !8)
!15 = !DILocation(line: 11, column: 53, scope: !8)
!16 = !DILocation(line: 11, column: 41, scope: !8)
!17 = !DILocation(line: 11, column: 27, scope: !8)
!18 = !{!19, !19, i64 0}
!19 = !{!"float", !20, i64 0}
!20 = !{!"omnipotent char", !21, i64 0}
!21 = !{!"Simple C++ TBAA"}
!22 = !DILocation(line: 11, column: 20, scope: !8)
!23 = !DILocation(line: 11, column: 4, scope: !8)
!24 = distinct !{!24, !25}
!25 = !{!"llvm.loop.mustprogress"}
!26 = !{i64 72950}
!27 = distinct !{!27, !25}
