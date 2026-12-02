from pathlib import Path
import os, re, subprocess, tempfile

base = Path("tmp/chip-vpn-vm").resolve()
target = Path.home()/".ssh/config"
source = target.read_text()
proxy = next(line for line in (base/"cambricon-ssh.conf").read_text().splitlines() if line.strip().startswith("ProxyCommand "))
new = source
for alias in ("cambricon-21", "cambricon-22"):
    pattern = re.compile(r"(?m)^Host "+alias+r"\n(?:[ \t]+[^\n]*\n)*")
    matches = list(pattern.finditer(new))
    if len(matches) != 1:
        raise SystemExit(f"Expected one existing {alias} entry")
    block = matches[0].group()
    if proxy not in block:
        if "ProxyCommand" in block or "ProxyJump" in block:
            raise SystemExit(f"Previous custom proxy in {alias}")
        block += proxy+"\n"
    block = re.sub(r"(?m)^    ControlPath .*$", "    ControlPath "+str(base/"target-%C"), block)
    new = new[:matches[0].start()]+block+new[matches[0].end():]
if new == source:
    print("Aliases already configured")
else:
    with tempfile.NamedTemporaryFile("w", dir=target.parent, prefix=".cam-ssh-", delete=False) as f:
        tmp = Path(f.name)
        f.write(new)
    try:
        for alias in ("cambricon-21", "cambricon-22"):
            result = subprocess.check_output(["ssh","-F",str(tmp),"-G",alias], text=True, stderr=subprocess.DEVNULL)
            if "127.0.0.1" not in result or str(base/"target-") not in result:
                raise SystemExit("Alias verification failed")
        if target.read_text()!=source: raise SystemExit("SSH configuration was concurrently updated")
        os.replace(tmp,target)
    finally:
        tmp.unlink(missing_ok=True)
    print("Updated the two existing Cambricon aliases")
