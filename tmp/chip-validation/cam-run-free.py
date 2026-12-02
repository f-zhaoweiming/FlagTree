"""Start only when cnmon twice reports the same physical card idle and empty."""
import os, sys, subprocess, time, re, pathlib, json
root=pathlib.Path("/tmp/cam-interface.f61RD7xm")
def inventory():
    dst={}
    s=subprocess.check_output(["cnmon"],text=True)
    for m in re.finditer(r"^\|\s*(\d+)\s+/\s+MLU590-M9\s+\S+\s*\|\s*([0-9A-Fa-f:.]+)\s*\|\s*(\d+)%[^\n]*\n[^\n]*?\|\s*(\d+) MiB/",s,re.M):
        dst[int(m[1])]=dict(pci=m[2],util=int(m[3]),memory_MiB=int(m[4]))
    if len(dst)!=8:raise RuntimeError("Unexpected cnmon inventory format")
    return dst
for attempt in range(16):
    first=inventory()
    idle=[i for i,r in first.items() if r["util"]==0 and r["memory_MiB"]==0]
    if idle:
        time.sleep(2)
        next_sample=inventory()
        idle=[i for i in idle if next_sample[i]==first[i]]
        if idle:
            chosen=idle[0];pci=first[chosen]["pci"]
            with (root/"bench.py").open("rb") as code:
                p=subprocess.run(["bash",str(root/"enter"),str(chosen),"-",pci,str(chosen)],stdin=code,
                        capture_output=True,timeout=110)
            if p.returncode:
                print(p.stderr.decode(errors="replace")[-2200:],file=sys.stderr)
                print(p.stdout.decode(errors="replace")[-450:],file=sys.stderr)
                sys.exit(p.returncode)
            raw=p.stdout.decode()
            start=raw.index('{\n  "chip":')
            d,offset=json.JSONDecoder().raw_decode(raw[start:])
            d["driver"]="6.2.29";d["firmware"]="1.5.0";d["pretest_card"]=first[chosen]
            print(json.dumps(d,indent=2,allow_nan=False));break
    if attempt==0:print("All cards have active compute or allocated memory; waiting for an idle card.",file=sys.stderr,flush=True)
    time.sleep(12)
else:
    print("No idle empty card in 16 observations",file=sys.stderr)
    sys.exit(75)
