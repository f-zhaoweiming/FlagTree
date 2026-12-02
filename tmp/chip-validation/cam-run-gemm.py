from pathlib import Path
import json, subprocess, re, sys, time
root=Path('/tmp/cam-interface.f61RD7xm')
def sample():
    text=subprocess.check_output(['cnmon'],text=True)
    rows={}
    for match in re.finditer(r'^\|\s*(\d+)\s+/\s+MLU590-M9\s+\S+\s*\|\s*([0-9a-fA-F:.]+)\s*\|\s*(\d+)%[^\n]*\n[^\n]*?\|\s*(\d+) MiB/\s*(\d+) MiB',text,re.M):
        n,pci,u,used,total=match.groups()
        rows[int(n)]=dict(pci=pci,util=int(u),memory_MiB=int(used),capacity_MiB=int(total))
    assert len(rows)==8
    return rows
a=sample();time.sleep(2);b=sample()
eligible=[i for i in a if all(x[i]["capacity_MiB"]-x[i]["memory_MiB"]>8192 for x in (a,b))]
if not eligible:raise SystemExit("No card with 8 GiB headroom")
n=1 if 1 in eligible else min(eligible,key=lambda i:(max(a[i]['util'],b[i]['util']), max(a[i]['memory_MiB'],b[i]['memory_MiB'])))
print('Selected physical card',n,b[n],file=sys.stderr,flush=True)
with (root/'bench.py').open('rb') as code:
    proc=subprocess.run(['timeout','-k','3','95','bash',str(root/'enter'),str(n),'-',b[n]['pci'],str(n),'--gemm-only'],
                        stdin=code,capture_output=True)
if proc.returncode:
    sys.stderr.write(proc.stderr.decode(errors='replace')[-1500:])
    sys.exit(proc.returncode)
txt=proc.stdout.decode()
d,_=json.JSONDecoder().raw_decode(txt[txt.index('{\n  "chip":'):])
d.update(driver="6.2.29",firmware="1.5.0",pretest_samples=[a[n],b[n]],posttest_sample=sample()[n],
         shared=any(r[n]["util"] or r[n]["memory_MiB"] for r in (a,b)))
d['shared']=bool(d['shared'])
print(json.dumps(d,indent=2,allow_nan=False))
