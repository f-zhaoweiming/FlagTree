"""Select the Python, OS and CNRT/CNNL shared libraries from the local vendor image."""
import posixpath
import hashlib, json, os, pathlib, re, shutil, subprocess, sys, tarfile, time
from pathlib import Path, PurePosixPath
base=Path(sys.argv[1]).resolve()
assert base.parent==Path("/tmp") and base.name.startswith("cam-interface.") and base.stat().st_uid==os.getuid()
stage=base/"stage"; stage.mkdir(exist_ok=True)
root=base/"rootfs"; root.mkdir(exist_ok=True)
archive=next(Path("/srv/yangle/hanwuji").glob("cambricon_pytorch_container-v26.08.0-*-ubuntu24.04-py312.tar.gz"))
def clean(name):
    p=PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts:return ""
    return str(p)
def keep(k):
    if k.startswith(("usr/lib/python3.12/","usr/lib/python3.12t/","usr/lib/python3/dist-packages/_distutils_hack/")): return "/__pycache__/" not in k
    if k in ("usr/bin/python3","usr/bin/python3.12","etc/os-release","usr/lib/os-release","etc/localtime","etc/ld.so.cache"):return True
    basename=k.split("/")[-1]
    if ".so" not in basename:return False
    if re.match(r"^(usr/)?lib(64)?/(x86_64-linux-gnu/)?[^/]+$",k):return True
    if re.match("lib(cn(rt|drv|nl|bin|dev|papi|_api|rtc|px|codec)|cndrv|cndev|cnlicense|mluops|cublas|cndnn|cn_mm|bang).*",basename) and not "/stubs/" in k: return True
    return False
entries={};aliases={};manifest=[];nbytes=0
with subprocess.Popen(["pigz","-dc","--",str(archive)],stdout=subprocess.PIPE) as gz:
    with tarfile.open(fileobj=gz.stdout, mode="r|",bufsize=1024*1024) as outer:
        for obj in outer:
            key=clean(obj.name)
            if key=="manifest.json":
                manifest=json.load(outer.extractfile(obj));continue
            if not key.endswith("/layer.tar"):continue
            if obj.islnk() or obj.issym():
                raw=obj.linkname
                if raw.startswith("/") or obj.issym(): raw=posixpath.normpath(posixpath.join(posixpath.dirname(key),raw))
                aliases[key]=raw;continue
            layer={}
            with tarfile.open(fileobj=outer.extractfile(obj),mode="r|*",bufsize=1024*1024) as tar:
                for v in tar:
                    name=clean(v.name)
                    if not name:continue
                    if "/.wh." in name or name.startswith(".wh."):
                        layer[name]=("whiteout","");continue
                    if not keep(name):continue
                    if v.isfile():
                        ident=hashlib.sha256((key+"\0"+name).encode()).hexdigest()
                        with (stage/ident).open("wb") as output:shutil.copyfileobj(tar.extractfile(v),output,1024*1024)
                        nbytes+=v.size
                        if nbytes>11*1024**3:raise RuntimeError("private runtime size exceeded 11 GiB")
                        layer[name]=("file",ident)
                    elif v.issym() or v.islnk():layer[name]=("symlink" if v.issym() else "hardlink",v.linkname)
            entries[key]=layer
    if gz.wait()!=0:raise RuntimeError("vendor archive decompression failed")
(base/"layer-index.json").write_text(json.dumps([manifest,aliases,entries]))
assert len(manifest)==1
merged={}
for layerkey in manifest[0]["Layers"]:
    key=clean(layerkey)
    visited=set()
    while key in aliases:
        if key in visited:raise ValueError("Layer reference cycle")
        visited.add(key)
        ref=aliases[key]
        normal=posixpath.normpath(posixpath.join(posixpath.dirname(key),ref))
        key=ref if ref in entries or ref in aliases else normal
    layer=entries[key]
    for k,(t,v) in layer.items():
        if t=="whiteout":
            a=PurePosixPath(k)
            stem=str(a.parent) + "/" if str(a.parent)!="." else ""
            if a.name==".wh..wh..opq":prefix=stem
            else:prefix=stem+a.name[4:];merged.pop(prefix,None);prefix+="/"
            for old in list(merged):
                if old.startswith(prefix):del merged[old]
    merged.update((k,x) for k,x in layer.items() if x[0]!="whiteout")
def canonical(k):
    for old in ("lib/","lib64/","bin/"):
        if k.startswith(old):return "usr/"+k
    return k
merged={canonical(k):v for k,v in merged.items()}
for k,(t,v) in merged.items():
    (root/k).parent.mkdir(exist_ok=True,parents=True)
for k,(t,v) in merged.items():
    if t=="file":os.link(stage/v,root/k);(root/k).chmod(0o755)
for k,(t,v) in merged.items():
    if t=="hardlink":
        dest=canonical(clean(v))
        if dest in merged and (root/dest).is_file():os.link(root/dest,root/k)
for k,(t,v) in merged.items():
    if t=="symlink" and not (root/k).exists() and not (root/k).is_symlink():(root/k).symlink_to(v)
for k in ("lib","lib64","bin"):
    (root/k).symlink_to("usr/"+k)
for n in ["proc","dev","sys","tmp","run","etc","usr","opt"]:
    (root/n).mkdir(exist_ok=True)
shutil.rmtree(stage)
dirs=sorted({"/"+str(PurePosixPath(k).parent) for k in merged if re.match(r"lib(cnrt|cnnl|cndrv|cnpapi)\.so",PurePosixPath(k).name)})
(base/"image-libpath").write_text(":".join(dirs))
print("image",manifest[0].get("RepoTags"),"retained_files",len(merged),"libdirs",dirs,"python",(root/"usr/bin/python3.12").is_file(),flush=True)
