"""Read vendor archive; materialize private runtime and BLAS libraries for this process only."""
import fnmatch
import os
import pathlib
import shutil
import tarfile
import tempfile
root=pathlib.Path(tempfile.mkdtemp(prefix="chip166-sdk-",dir="/tmp"))
print(root,flush=True)
pkg,=pathlib.Path("/data/biren-sdk/sdk").glob("birensupa-sdk_br*.run")
with pkg.open("rb") as raw:
    for _ in range(4500):
        if raw.readline().strip()==b"__ARCHIVE_BOUNDARY__":
            break
    else:
        raise ValueError("Missing vendor archive boundary")
    with tarfile.open(fileobj=raw,mode="r|gz") as archive:
        for item in archive:
            name=pathlib.PurePosixPath(item.name)
            if name.name.endswith((".deb",".gz",".tgz",".tar")):
                print("nested",str(name),item.size,flush=True)
            if not(any(fnmatch.fnmatchcase(name.name,p) for p in ("libsu*.so*","libbr*.so*","libbe*.so*","*sublas*.h","supa*.h","su_runtime*.h","su*.so*","*blas*.so*")) or str(name).endswith(("/su_device.h","/driver_types.h"))):
                continue
            if not item.isreg() and not item.issym():continue
            if item.isreg():
                dst=root/name.name
                if dst.exists():continue
                with archive.extractfile(item) as inp, dst.open("wb") as out:
                    shutil.copyfileobj(inp,out)
                os.chmod(dst,0o600)
            elif item.issym():
                dst=root/name.name
                link=pathlib.PurePosixPath(item.linkname).name
                if not dst.is_symlink() and not dst.exists() and name.name != link:
                    dst.symlink_to(link)
print("files",sorted(p.name for p in root.iterdir()),flush=True)
