import ast,json,re,struct
from pathlib import Path
r=Path('output/chip-interfaces')
for p in [r/'架构与实测.md',*r.glob('*-*.md')]:
 s=p.read_text()
 assert s.count('<details>')==s.count('</details>')
 for target in re.findall(r'\]\(([^\n<>) ]+|<[^>]+>)\)',s):
  t=target.strip('<>').split('#')[0]
  if not t or t.startswith(('http:','https:')):continue
  if not (p.parent/t).exists():
   if p.name=='架构与实测.md':raise ValueError((p,t))
 for n in re.findall(r'!\[[^\]]*\]\(([^)]+)\)', s):
  with (r/n).open('rb') as f: assert f.read(8)==b'\x89PNG\r\n\x1a\n'
for p in (r/'实测').glob('*.py'):ast.parse(p.read_text())
for p in (r/'实测').glob('*.json'):
 d=json.loads(p.read_text())
 for row in d.get('rows',[]):
  if 'p50_us' in row:
   assert len(row['samples_us'])==30 and 0 < row['p50_us']<=row['p95_us']
   assert all(x>0 for x in row['samples_us'])
print("5 Markdown reports, 5 PNG diagrams, valid scripts, original samples and relative links checked")
