from pathlib import Path
from collections import Counter
import re,zipfile,hashlib,io,json,subprocess
out=Path("output/chip-interfaces"); src=out/"sources"
def digest(b):return hashlib.sha256(b).hexdigest()
def decoded(i):
 if i.flag_bits & 0x800: return i.filename
 try:b=i.filename.encode("cp437")
 except UnicodeEncodeError:return i.filename
 for enc in ("utf8","gb18030"):
  try:return b.decode(enc)
  except UnicodeDecodeError:pass
 return i.filename
def covers(filename,expected):
 text=(out/filename).read_text()
 return [x for x in expected if Path(x).name not in text]
audit={}
with zipfile.ZipFile(src/"AscendC-v9.2.0-中文文档.zip") as z:
 pages=[x for x in z.namelist() if x.startswith("docs/zh/api/") and x.endswith(".md")]
 report=(out/"昇腾-NPU-2201.md").read_text()
 audit["昇腾"]={"api_md":len(pages),"source_version":"v9.2.0","report_table_sum":sum(int(v) for v in re.findall(r"^\| [^|]+ \| (\d+) \| \d+ \| \d+ \| \d+ \| \d+ \|$",report,re.M)),"hardware_test":"skipped_by_user"}
 assert audit["昇腾"]["api_md"]==audit["昇腾"]["report_table_sum"]==3243
with zipfile.ZipFile(src/"Cambricon-SDK-doc_2.9.0.zip") as z:
 files=[i for i in z.infolist() if i.filename.lower().endswith(".pdf")]
 for i in files:
  assert z.read(i).startswith(b"%PDF")
 missing=covers("寒武纪-MLU590-M9.md",[i.filename for i in files]);assert not missing
 audit["寒武纪"]={"sdk":"2.9.0","pdf_count":len(files),"missing_pdf_names_in_md":missing,"archive_sha256":digest((src/"Cambricon-SDK-doc_2.9.0.zip").read_bytes())}
with zipfile.ZipFile(src/"166开发文档全.zip") as z:
 seen=[];names=[];inner=0
 for sub in z.infolist():
  if sub.filename.startswith("__MACOSX/") or not sub.filename.endswith(".zip"):continue
  inner+=1
  with zipfile.ZipFile(io.BytesIO(z.read(sub))) as nested:
   for i in nested.infolist():
    if i.filename.startswith("__MACOSX/") or not i.filename.lower().endswith(".pdf"):continue
    body=nested.read(i);assert body.startswith(b"%PDF")
    seen.append(digest(body));names.append(decoded(i))
 missing=covers("壁仞-166M.md",names);assert not missing,missing
 audit["壁仞"]={"nested_archives":inner,"pdf_count":len(names),"distinct_pdf_sha256":len(set(seen)),"missing_pdf_names_in_md":missing,"archive_sha256":digest((src/"166开发文档全.zip").read_bytes())}
root=Path("/home/f/Documents/P800-document")
file,=root.glob("*XTDK函数*.pdf")
text=subprocess.check_output(["pdftotext","-layout",str(file),"-"]).decode()
report=(out/"昆仑芯-P800.md").read_text()
rows=re.findall(r"^\| ([\d.]+) \| `([^`]+)` \| (\d+) \|",report,re.M)
pages=text.split("\f")
missing=[]
for sec,name,page in rows:
 if not re.search(r'(?<![\w.])'+re.escape(sec)+r'\s+'+re.escape(name),pages[int(page)-1]):missing.append(sec)
assert len(set(k for k,n,p in rows))==807 and not missing
runtime=re.findall(r"^- §4\.1\.\d+ `[^`]+`",report,re.M)
xdnn=re.findall(r"^- §3\.\d+(?:\.\d+)+ `[^`]+`",report,re.M)
audit["昆仑芯"]={"xtdk_numbered":len(rows),"xtdk_missing_number_name_at_cited_page":missing,"xre_section_4_1":len(runtime),"xdnn_numbered":len(xdnn),"xtdk_source_sha256":digest(file.read_bytes())}
assert (len(files),len(seen),len(set(seen)),len(runtime),len(xdnn))==(145,83,67,23,25)
for p in out.glob("*.md"):
 if p.name.startswith("架构"):continue
 s=p.read_text()
 assert s.count("<details>")==s.count("</details>"),p
 for img in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',s):assert (p.parent/img).exists()
(out/"实测/手册核对.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False)+"\n")
print(audit)
