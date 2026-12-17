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
    check_modules(folder / "modules.txt")
    tree = ast.parse((folder / "solution.py").read_text())
    if not any(isinstance(node, ast.FunctionDef) and node.name == "solve" for node in tree.body):
        raise SystemExit("Define solve in solution.py.")


def check_modules(path):
    python = {"python/3.12-sci", "pytorch/2.6-cu124"}
    allowed = python | {"gcc/13", "cuda/12.4"}
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise SystemExit(
            "modules.txt is empty. List one Python stack (python/3.12-sci or pytorch/2.6-cu124), "
            "plus optional gcc/13 and/or cuda/12.4, one module per line."
        )
    seen = set()
    chosen_python = []
    for line_no, name in enumerate(lines, start=1):
        if not name.strip():
            raise SystemExit(
                f"modules.txt line {line_no} is blank. Remove empty lines and list one module per line."
            )
        if name != name.strip():
            raise SystemExit(
                f"modules.txt line {line_no} has extra spaces around {name!r}. "
                "Remove leading/trailing whitespace."
            )
        if name not in allowed:
            raise SystemExit(
                f"Unsupported module {name!r} in modules.txt (line {line_no}). "
                "Allowed: python/3.12-sci or pytorch/2.6-cu124 (choose one), plus optional gcc/13 and/or cuda/12.4."
            )
        if name in seen:
            raise SystemExit(
                f"Duplicate module {name!r} in modules.txt (line {line_no}). List each module only once."
            )
        seen.add(name)
        if name in python:
            chosen_python.append(name)
    if not chosen_python:
        raise SystemExit(
            "modules.txt is missing a Python stack. Add either python/3.12-sci or pytorch/2.6-cu124."
        )
    if len(chosen_python) > 1:
        conflict = " and ".join(chosen_python)
        raise SystemExit(
            f"modules.txt lists conflicting Python stacks ({conflict}). "
            "Keep only one: remove python/3.12-sci if you use PyTorch, or remove pytorch/2.6-cu124."
        )


if __name__ == "__main__":
    folder = Path("submissions") / sys.argv[1]
    changes = subprocess.check_output(["git", "diff", "--no-renames", "--name-only", "-z", "HEAD^1", "HEAD"])
    if not changes or any(Path(name).parent != folder for name in changes.decode().split("\0")[:-1]):
        raise SystemExit(f"Change files only inside {folder}/. Match the case of your GitHub handle.")
    check(folder)
    print("Submission layout passed. Numerical results require a separate review and run.")
