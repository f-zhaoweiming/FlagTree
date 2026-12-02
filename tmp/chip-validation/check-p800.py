from pathlib import Path
import json,sys
sys.path.insert(0,"work/2026-11-20/issue-root-cause-audit")
from second_host import remote
out=remote(["docker","exec","zhaoweiming-f06-v51e-baseline","cat","/tmp/chip-interface-20261202-2121.json"],sudo=True,timeout=18)
d=json.loads(out)
print(d.get("active_case"),d["reported_name"],len(d["rows"]), [(r["op"],r["status"]) for r in d["rows"][-3:]])
if d["rows"]:
    Path("tmp/chip-validation/framework-partial.json").write_text(json.dumps(d,ensure_ascii=False,indent=2))
