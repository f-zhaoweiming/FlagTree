import hashlib, concurrent.futures, os, shlex, subprocess
from urllib.parse import unquote,urlparse
from pathlib import Path
base=Path('tmp/chip-vpn-vm').resolve()
jobs=[shlex.split(l) for l in (base/'packages.plan').read_text().splitlines() if l.startswith("'")]
def fetch(j):
 url,encoded,sz,*_=j
 name=unquote(encoded);pkg,ver,arch=name.rsplit('_',2)
 meta=subprocess.check_output(['apt-cache','show',pkg+'='+ver],text=True)
 hashes={l.split(': ',1)[1] for l in meta.splitlines() if l.startswith('SHA256: ')}
 dst=base/'pkgs'/name
 if not dst.exists() or hashlib.sha256(dst.read_bytes()).hexdigest() not in hashes:
  ur='https://'+url.split('://',1)[1] if url.startswith('http://') else url
  for source in ('https://mirrors.tuna.tsinghua.edu.cn'+urlparse(ur).path,'https://mirrors.ustc.edu.cn'+urlparse(ur).path,ur):
   p=subprocess.run(['curl','-fsSL','--max-time','22','-o',str(dst)+'.part',source],stderr=subprocess.DEVNULL)
   if p.returncode==0:break
  if p.returncode:raise RuntimeError(f'下载失败 {pkg} {urlparse(url).hostname}')
  part=Path(str(dst)+'.part')
  if hashlib.sha256(part.read_bytes()).hexdigest() not in hashes:raise ValueError(f'摘要不匹配 {pkg}')
  os.replace(part,dst)
 return dst
with concurrent.futures.ThreadPoolExecutor(4) as pool: paths=list(pool.map(fetch,jobs))
for p in paths:subprocess.run(['dpkg-deb','-x',p,base/'runtime'],check=True)
print('用户目录解包完成',len(paths))
