import ast
import re
import subprocess
import sys
from pathlib import Path


def check(folder):
    required = {"README.md", "modules.txt", "solution.py"}
    if not folder.is_dir() or folder.is_symlink():
        raise SystemExit(f"Create {folder} first.")
    for path in folder.iterdir():
        if path.is_symlink() or not path.is_file() or not re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(py|c|cc|cpp|cxx|cu|cuh|h|hpp|f90|sh|md|txt)", path.name
        ):
            raise SystemExit("Use a flat directory of source files, no links or binaries.")
        if path.stat().st_size > 1024 * 1024:
            raise SystemExit("Each file must be at most 1 MiB.")
        text = path.read_text(encoding="utf-8")
        if text.strip():
            required.discard(path.name)
    if required:
        raise SystemExit(f"Missing or empty: {sorted(required)}")
    modules = (folder / "modules.txt").read_text().splitlines()
    python = {"python/3.12-sci", "pytorch/2.6-cu124"}
    if (len(set(modules) & python) != 1 or len(set(modules)) != len(modules)
            or set(modules) - python - {"gcc/13", "cuda/12.4"}):
        raise SystemExit("List one Python stack and optional gcc/13 or cuda/12.4, one module per line.")
    tree = ast.parse((folder / "solution.py").read_text())
    if not any(isinstance(node, ast.FunctionDef) and node.name == "solve" for node in tree.body):
        raise SystemExit("Define solve in solution.py.")


if __name__ == "__main__":
    folder = Path("submissions") / sys.argv[1]
    changes = subprocess.check_output(["git", "diff", "--no-renames", "--name-only", "-z", "HEAD^1", "HEAD"])
    if not changes or any(Path(name).parent != folder for name in changes.decode().split("\0")[:-1]):
        raise SystemExit(f"Change files only inside {folder}/. Match the case of your GitHub handle.")
    check(folder)
    print("Submission layout passed. Numerical results require a separate review and run.")
