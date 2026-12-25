"""Lane isolation: every top-level directory with a pyproject.toml is a lane, and a lane's Python code
may import the standard library, third-party packages and its own packages, never another lane's.
A dynamic import must call importlib.import_module or __import__ by name with a string literal; renaming,
storing or passing those functions, or naming the module at run time, hides the target and is refused;
handing one out through getattr or a mapping hides it the same way and is refused too."""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

SKIPPED_DIRS = frozenset({".git", ".venv", "venv", "build", "dist", "__pycache__", "node_modules"})
DYNAMIC_IMPORTS = frozenset({"import_module", "__import__"})


UNREADABLE = "imports a module the boundary check cannot read; call import_module or __import__ with a string literal"


@dataclass(frozen=True)
class Violation:
    path: Path
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.message}"


def lanes(root: Path) -> list[Path]:
    return sorted(path for path in root.iterdir() if (path / "pyproject.toml").is_file())


def package_owners(root: Path) -> dict[str, str]:
    owners: dict[str, str] = {}
    for lane in lanes(root):
        for init in sorted([*lane.glob("*/__init__.py"), *lane.glob("src/*/__init__.py")]):
            package = init.parent.name
            if package == "tests":
                continue
            if owners.setdefault(package, lane.name) != lane.name:
                raise ValueError(f"package {package} is defined by both {owners[package]} and {lane.name}")
    return owners


def python_files(lane: Path) -> Iterator[Path]:
    for path in sorted(lane.rglob("*.py")):
        if SKIPPED_DIRS.isdisjoint(path.relative_to(lane).parts):
            yield path


def _is_dynamic_import(node: ast.AST) -> bool:
    name = node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else None
    return name in DYNAMIC_IMPORTS


def imports(tree: ast.AST) -> Iterator[tuple[int, str | None]]:
    """Every import as (line, module); None marks a dynamic import whose module cannot be read."""
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from ((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                yield node.lineno, node.module
            if any(alias.name in DYNAMIC_IMPORTS and alias.asname not in (None, alias.name) for alias in node.names):
                yield node.lineno, None
        elif isinstance(node, ast.Call) and _is_dynamic_import(node.func):
            first = node.args[0] if node.args else None
            yield node.lineno, first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
            # getattr(obj, "import_module") hands the function out under a name that no
            # walk over Name and Attribute nodes can see. An object that already spells
            # the function (getattr(importlib.import_module, "__name__")) is reported by
            # the branch below, so only the hidden form is added here.
            target = node.args[0] if node.args else None
            named = [kw.value for kw in node.keywords if kw.arg == "name"]
            name = node.args[1] if len(node.args) > 1 else (named[0] if named else None)
            if (not _is_dynamic_import(target) and isinstance(name, ast.Constant)
                    and name.value in DYNAMIC_IMPORTS):
                yield node.lineno, None
        elif isinstance(node, ast.Subscript):
            # globals()["__import__"] and importlib.__dict__["import_module"] hide it the same way.
            if isinstance(node.slice, ast.Constant) and node.slice.value in DYNAMIC_IMPORTS:
                yield node.lineno, None
        elif isinstance(node, (ast.Name, ast.Attribute)) and _is_dynamic_import(node) and id(node) not in called:
            yield node.lineno, None


def violations(root: Path) -> list[Violation]:
    owners = package_owners(root)
    found = []
    for lane in lanes(root):
        for path in python_files(lane):
            where = path.relative_to(root)
            for line, module in imports(ast.parse(path.read_bytes(), filename=str(path))):
                if module is None:
                    found.append(Violation(where, line, UNREADABLE))
                elif (owner := owners.get(module.partition(".")[0], lane.name)) != lane.name:
                    found.append(Violation(where, line, f"imports {module}, which belongs to lane {owner}"))
    return sorted(found, key=lambda v: (v.path, v.line, v.message))


def main(argv: Sequence[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parents[1]
    found = violations(root)
    for violation in found:
        print(violation)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
