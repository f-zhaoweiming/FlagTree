from pathlib import Path
import json, os, shutil, stat
p=Path('/tmp/cam-interface.f61RD7xm')
assert p.parent==Path('/tmp') and not p.is_symlink()
assert p.stat().st_uid==os.getuid() and stat.S_IMODE(p.stat().st_mode)==0o700
assert (p/'image-libpath').is_file() and (p/'bench.py').is_file() and (p/'enter').is_file()
manifest=json.loads((p/'layer-index.json').read_text())[0]
assert manifest[0]['RepoTags']==['cambricon-base/pytorch:v26.08.0-torch2.13.0-torchmlu1.34.1-ubuntu24.04-py312']
assert shutil.rmtree.avoids_symlink_attacks
shutil.rmtree(p)
print('Removed this run’s private temporary runtime')
