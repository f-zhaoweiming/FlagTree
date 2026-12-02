"""Extract the unmodified forward kernel from an official 05-layer-norm.py checkout."""
import argparse
import ast
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("--out", type=Path, default=Path(__file__).with_name("tutorial.py"))
args = parser.parse_args()
source = args.source.read_text()
kernel = next(node for node in ast.parse(source).body
              if isinstance(node, ast.FunctionDef) and node.name == "_layer_norm_fwd_fused")
lines = source.splitlines()[kernel.decorator_list[0].lineno - 1:kernel.end_lineno]
args.out.write_text("import triton\nimport triton.language as tl\n\n" + "\n".join(lines) + "\n")
