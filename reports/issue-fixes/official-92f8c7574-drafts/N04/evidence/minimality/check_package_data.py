from pathlib import Path
import ast, contextlib, functools, hashlib, json, os, shutil, tempfile
from types import SimpleNamespace
from io import StringIO
import subprocess
import sys
def tree(source, name):
    return next(n for n in ast.parse(source).body if getattr(n,'name',None)==name)
def mod(path, name):
    return tree(path.read_text(), name)
def verify(base, patched):
    cfg='python/setup_tools/utils/xpu.py'
    stage=next(n for n in ast.walk(mod(patched/cfg,'register_cache')) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='store' and any(isinstance(c,ast.Constant) and c.value=='llvm-link' for c in ast.walk(n)))
    results=[]
    for present,copy,collect in [(True,True,True),(True,False,True),(True,True,False),(False,True,True)]:
        with tempfile.TemporaryDirectory() as temp:
            tmp=Path(temp);sdk=tmp/'sdk';(sdk/'bin').mkdir(parents=True)
            if present:(sdk/'bin/llvm-link').write_bytes(b'test SDK member\n')
            backend_dir=tmp/'third_party/xpu/backend'
            ns=dict(globals(),flagtree_backend='xpu',_llvm19_pkg=str(sdk),is_xpu=True)
            nodes=[mod(base/'python/setup_tools/setup_helper.py','FlagTreeCache'),mod((patched if collect else base)/cfg,'collect_xpu_backend_package_data')]
            exec(compile(ast.Module(body=nodes,type_ignores=[]),'<packaging rules>','exec'),ns)
            cache=ns['FlagTreeCache'].__new__(ns['FlagTreeCache']);cache.flagtree_dir=tmp;cache.cache_files={};cache.sub_dirs={'xpu':tmp};ns['cache']=cache
            if copy:
                with contextlib.redirect_stdout(StringIO()):eval(compile(ast.Expression(stage),'<staging rule>','eval'),ns)
            result=ns['collect_xpu_backend_package_data'](SimpleNamespace(backend_dir=backend_dir))
            listed='llvm19/bin/llvm-link' in result
            assert listed==(present and copy and collect)
            results.append(dict(sdk_member_present=present,staging_change=copy,collection_change=collect,staged=(backend_dir/'llvm19/bin/llvm-link').is_file(),listed_in_package_data=listed))
    return results
if __name__=='__main__':
    print(json.dumps(verify(*map(Path,sys.argv[1:])),indent=2))
