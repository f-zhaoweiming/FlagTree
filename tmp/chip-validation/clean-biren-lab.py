import os,pathlib,stat
root=pathlib.Path("/tmp/chip166-sdk-jznn7ili")
assert root.parent == pathlib.Path("/tmp") and not root.is_symlink()
assert root.stat().st_uid == os.getuid() and stat.S_IMODE(root.stat().st_mode) == 0o700
items=list(root.iterdir())
assert all(file.lstat().st_uid==os.getuid() and (file.is_symlink() or file.is_file()) for file in items)
assert (root/"libsupa-runtime.so").is_symlink() and (root/"sublas.h").is_file()
for file in items:file.unlink()
root.rmdir()
print(len(items),"temporary SDK files removed")
