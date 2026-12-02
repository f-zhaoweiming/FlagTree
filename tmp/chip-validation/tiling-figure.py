import cairo,math
from pathlib import Path
out=Path("output/chip-interfaces/图/跨芯片归约复用.png")
surf=cairo.ImageSurface(cairo.FORMAT_RGB24,1760,760)
c=cairo.Context(surf);c.scale(1.6,1.6)
def color(s): c.set_source_rgb(*(int(s[i:i+2],16)/255 for i in (0,2,4)))
def rect(x,y,w,h,fill):
 color(fill);c.rectangle(x,y,w,h);c.fill()
def text(x,y,s,n=17,bold=False,ink="17364A"):
 c.select_font_face("Noto Sans CJK SC",cairo.FONT_SLANT_NORMAL,cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL);c.set_font_size(n);color(ink);c.move_to(x,y);c.show_text(s)
def arrow(x1,y,x2):
 color('547888');c.set_line_width(2.5);c.move_to(x1,y);c.line_to(x2-6,y);c.stroke();c.move_to(x2,y);c.line_to(x2-9,y-5);c.line_to(x2-9,y+5);c.close_path();c.fill()
rect(0,0,1100,475,'F6F9FA');text(32,44,'把相邻词项放在一起，沿 token 更新最大值和首次索引',30,True)
text(32,82,'输入  [token, 词项]   ·   横向连续读取',17,True)
values=[[2,5,0,3],[4,1,0,6],[4,7,2,1]];first=[1,2,2,1]
for j in range(4): text(117+64*j,117,'词 '+str(j),15)
for i,row in enumerate(values):
 text(33,151+39*i,'t'+str(i),17,True)
 for j,v in enumerate(row):
  x=98+j*64;y=127+i*39
  rect(x,y,59,34,'B6E2D5' if first[j]==i else 'E3EAF0');text(x+24,y+24,str(v),18,first[j]==i)
arrow(361,179,415)
text(435,110,'每个词项独立保存一对结果',18,True)
for i,(tag,vs) in enumerate([('最大值',[4,7,2,6]),('首个索引',[1,2,2,1])]):
 text(435,151+i*43,tag,16)
 for j,v in enumerate(vs):
  x=526+j*57;y=128+i*43;rect(x,y,50,33,'D8E8F6' if i else 'C2E6DA');text(x+20,y+24,str(v),17,True)
text(775,150,'词 0 在 t1 和 t2 同为 4。',18,True)
text(775,181,'保留 t1，索引从 0 算起。',17)
text(32,277,'同一分块思路在四个后端的落点',20,True)
for j,(chip,hw,why) in enumerate([
 ('昇腾 2201','AIV / UB','向量比较与选择'),
 ('寒武纪 MLU590-M9','MLU Core / NRAM','比较值，同时维护索引'),
 ('壁仞 166M','V-Core / 相邻线程','连续访存，按需跨线程合并'),
 ('昆仑芯 P800','Cluster / SIMD','逐路更新，保留 16 个词项')]):
 x=32+j*267;rect(x,296,250,105,'FFFFFF');rect(x,296,250,4,'237568')
 text(x+12,329,chip,18,True);text(x+12,358,hw,17,True,'206659');text(x+12,384,why,15)
text(32,445,'实测边界另查：并列、NaN、±0、全负无穷、非对齐尾块。',17,False,'456476')
surf.write_to_png(str(out))
