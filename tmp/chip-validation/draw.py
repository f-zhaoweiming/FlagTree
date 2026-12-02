import cairo,math,re
from pathlib import Path
out=Path('output/chip-interfaces')
def col(hexv):
 return tuple(int(hexv[i:i+2],16)/255 for i in (0,2,4))
def box(x,y,w,h,bg,edge=None,rad=15):
 c.new_sub_path()
 for xx,yy,a in [(x+w-rad,y+rad,-90),(x+w-rad,y+h-rad,0),(x+rad,y+h-rad,90),(x+rad,y+rad,180)]:c.arc(xx,yy,rad,math.radians(a),math.radians(a+90))
 c.close_path();c.set_source_rgb(*col(bg))
 if edge:c.fill_preserve();c.set_source_rgb(*col(edge));c.set_line_width(1.7);c.stroke()
 else:c.fill()
def label(x,y,s,pt=23,color='15334A',bold=False):
 c.select_font_face('Noto Sans CJK SC',cairo.FONT_SLANT_NORMAL,cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL);c.set_font_size(pt)
 ext=c.text_extents(s); assert x+ext.width<=1240,(s,x,ext.width)
 c.set_source_rgb(*col(color));c.move_to(x,y);c.show_text(s)
def arrow(x1,y1,x2,y2):
 c.set_source_rgb(*col('537383'));c.set_line_width(2.8);c.move_to(x1,y1);c.line_to(x2,y2);c.stroke();a=math.atan2(y2-y1,x2-x1)
 c.move_to(x2,y2)
 for da in (-0.48,0.48):
  c.line_to(x2-13*math.cos(a+da),y2-13*math.sin(a+da))
 c.close_path();c.fill()
def node(x,y,w,title,sub,bg='E4F5EF',edge='AFD6C9'):
 box(x,y,w,83,bg,edge);label(x+17,y+32,title,23,bold=True);label(x+17,y+63,sub,16,'37566A')
def row(x,y,t,sub):label(x,y,t,21,'0C695D',True);label(x,y+31,sub,18)
cards=[
 ('昇腾-NPU-2201','昇腾 NPU 2201','Atlas A2 / A3 · AIC 与 AIV 数量比 1∶2','Global Memory','AIC 与 AIV 通过 GM 交换数据','AIV · 向量核','AIC · 矩阵核',['UB · 192 KiB','Vector','分块工作区','逐元素／归约'],['L1 → L0A / L0B','Cube → L0C','左右矩阵分别送入','通过 Fixpipe 写回'],'连续词项在 UB 中保留值和索引','AIC 写回 GM 后，AIV 才能接手后处理'),
 ('寒武纪-MLU590-M9','寒武纪 MLU590-M9','最多 12 个 Cluster / 卡 · 每簇 4 个 MLU Core','GDRAM · 96 GiB','每卡 L2 48 MiB；每簇共享 SRAM 2 MiB','MLU Core · 向量通路','同一 MLU Core · 张量通路',['NRAM · 512 KiB','向量计算','核私有工作区','逐元素比较／选择'],['WRAM · 512 KiB','张量计算','核私有权重存储','矩阵乘／卷积'],'NRAM 保存各词项当前最大值和首次索引','簇内复用数据时，可由 Memory Core 搬入共享 SRAM'),
 ('壁仞-166M','壁仞 壁砺 166M','两个晶粒通过 D2D 互联 · VMC → SPC → CU → EU','设备全局内存 / L2','线程块内的线程可通过 GSM 交换数据','V-Core · SIMT 向量执行','T-Core · 张量计算',['相邻线程','Warp','访问相邻 FP32 元素','Shuffle／块内归约'],['张量布局与加载','WTI / TCI','按布局选择加载方式','按原语契约执行'],'对齐用例中，16 个相邻 FP32 可合并为 64 B 访问','跨晶粒切块时，把 D2D 与布局转换计入整段耗时'),
 ('昆仑芯-P800','昆仑芯 P800 OAM','12 个通用 Cluster · 每簇 64 个逻辑 Core','Global Memory / LLC','通用 Cluster 与 SDNN 可访问的全局存储层','Cluster · 通用 SIMD','SDNN · 张量计算',['SM / LM','SIMD 向量','共享或就近存放工作块','逐路比较／横向归约'],['L1_A / L1_B','矩阵运算单元','加载左右操作数','可接受支持的后处理'],'按词项并行时，16 路最大值应保留为 16 路','按形状对照 Cluster 行核、SDNN 行核与 MMA')]
for key,title,subtitle,store,desc,left,right,ln,rn,t1,t2 in cards:
 surf=cairo.ImageSurface(cairo.FORMAT_ARGB32,1920,825);c=cairo.Context(surf);c.scale(1.5,1.5);c.set_source_rgb(*col('F6F9FA'));c.paint()
 label(40,57,title,36,bold=True);label(41,91,subtitle,20,'4C6474')
 box(40,114,1200,68,'1A3A50');label(63,157,store,26,'FFFFFF',True);label(566,155,desc,20,'DCEBF0')
 for x in (332,945):arrow(x,183,x,215)
 for x,caption,params,bg,edge in [(40,left,ln,'E4F5EF','AFD6C9'),(653,right,rn,'EAF0FC','B6C9EA')]:
  box(x,219,587,150,'FFFFFF','CFDCE3')
  label(x+21,253,caption,23,bold=True)
  node(x+19,268,239,params[0],params[2],bg,edge)
  arrow(x+267,309,x+305,309)
  node(x+315,268,252,params[1],params[3],bg,edge)
 box(40,394,1200,113,'FFFFFF','CFDCE3')
 row(63,432,'归约时看数据排列',t1);row(656,432,'调优时看数据搬运',t2)
 surf.write_to_png(str(out/'图'/(key+'.png')))
 p=out/(key+'.md');s=p.read_text();start=s.index('### ');det=s.index('<details>');rest=s[det:]
 # Keep existing technical reference text and all references searchable.
 body=s[start:det].rstrip()
 intro={'昇腾-NPU-2201':'CANN v9.2.0。A2、A3 分别核对产品支持，当前无设备账号。','寒武纪-MLU590-M9':'两台机器各 8 卡。计算目标为 mtp_592，选接口时需核对具体重载。','壁仞-166M':'实机 8 张 166M。参考手册为 SUPA 1.10 系列，现场运行时为 1.12。','昆仑芯-P800':'四台机器各自的 0 号卡已核实。XTDK 函数表共 807 个编号条目。'}[key]
 p.write_text('# '+title+' 计算接口\n\n'+f'![{title} 的存储层、计算单元与归约路径](图/{key}.png)\n\n'+intro+'\n\n<details>\n<summary>展开计算接口、适用条件和手册核对依据</summary>\n\n'+body+'\n\n</details>\n\n'+rest)
