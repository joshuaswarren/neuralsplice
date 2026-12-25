import tomllib
from pathlib import Path

import pytest
from boundaries import UNREADABLE, Violation, main, violations

REPO = Path(__file__).resolve().parents[1]


def test_console_scripts_have_one_owner():
    owners = {}
    for project in REPO.glob("*/pyproject.toml"):
        for command in tomllib.loads(project.read_text())["project"].get("scripts", {}):
            assert command not in owners, (command, owners.get(command), project)
            owners[command] = project.parent.name
    launcher = tomllib.loads((REPO / "composer/pyproject.toml").read_text())["project"]
    assert launcher["name"] == "neuralsplice"
    for command in ("splice", "neuralsplice", "hc-composer"):
        assert owners[command] == "composer"
        assert launcher["scripts"][command] == "hccomposer.cli:main"


def write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def three_lanes(root: Path, extra: dict[str, str]) -> None:
    write(
        root,
        {
            "spec-fabric/pyproject.toml": "",
            "spec-fabric/src/specfabric/__init__.py": "",
            "xkv-bridge/pyproject.toml": "",
            "xkv-bridge/xkv/__init__.py": "",
            "xkv-bridge/tests/__init__.py": "",
            "composer/pyproject.toml": "",
            "composer/src/hccomposer/__init__.py": "",
            "docs/notes.py": "import xkv\n",
            **extra,
        },
    )


def test_the_repository_keeps_its_lanes_apart():
    assert violations(REPO) == []


def test_cross_lane_imports_are_reported_where_they_occur(tmp_path, capsys):
    three_lanes(
        tmp_path,
        {
            "composer/src/hccomposer/plan.py": "import json\nimport numpy\nimport xkv.codecs\nfrom . import io\n",
            "composer/tests/test_plan.py": "from hccomposer import plan\nfrom specfabric.protocol import encode\n",
            "spec-fabric/src/specfabric/run.py": "from specfabric import protocol\nimport hccomposer\n",
            "xkv-bridge/xkv/load.py": "import importlib\n\nmod = importlib.import_module('specfabric.adapters')\n",
            "xkv-bridge/.venv/lib/site.py": "import hccomposer\n",
        },
    )
    assert violations(tmp_path) == [
        Violation(Path("composer/src/hccomposer/plan.py"), 3, "imports xkv.codecs, which belongs to lane xkv-bridge"),
        Violation(
            Path("composer/tests/test_plan.py"), 2, "imports specfabric.protocol, which belongs to lane spec-fabric"
        ),
        Violation(Path("spec-fabric/src/specfabric/run.py"), 2, "imports hccomposer, which belongs to lane composer"),
        Violation(Path("xkv-bridge/xkv/load.py"), 3, "imports specfabric.adapters, which belongs to lane spec-fabric"),
    ]
    assert main(["boundaries", str(tmp_path)]) == 1
    assert capsys.readouterr().out.splitlines()[0] == (
        "composer/src/hccomposer/plan.py:3: imports xkv.codecs, which belongs to lane xkv-bridge"
    )


def test_a_dynamic_import_must_name_its_module_where_it_is_called(tmp_path):
    three_lanes(
        tmp_path,
        {
            "composer/src/hccomposer/load.py": (
                "import importlib\n"
                "from importlib import import_module as load\n"
                "load('specfabric')\n"
                "find = importlib.import_module\n"
                "mods = list(map(importlib.import_module, ['xkv']))\n"
                "name = 'xkv'\n"
                "importlib.import_module(name)\n"
                "importlib.import_module('json')\n"
                "__import__('datetime')\n"
                "import builtins\n"
                "builtins.__import__('specfabric')\n"
                "hook = builtins.__import__\n"
            ),
        },
    )
    assert [(v.line, v.message) for v in violations(tmp_path)] == [
        *[(line, UNREADABLE) for line in (2, 4, 5, 7)],
        (11, "imports specfabric, which belongs to lane spec-fabric"),
        (12, UNREADABLE),
    ]


def test_a_package_claimed_by_two_lanes_is_refused(tmp_path):
    three_lanes(tmp_path, {"composer/src/xkv/__init__.py": ""})
    with pytest.raises(ValueError, match="package xkv is defined by both"):
        violations(tmp_path)


def test_a_dynamic_import_hidden_behind_getattr_or_a_mapping_is_refused(tmp_path):
    three_lanes(
        tmp_path,
        {
            "composer/src/hccomposer/load.py": (
                "import importlib\n"
                "import sys\n"
                "getattr(importlib, 'import_module')('specfabric')\n"
                "getattr(sys.modules['importlib'], 'import_module')('xkv')\n"
                "getattr(importlib, name='__import__')('specfabric')\n"
                "globals()['__import__']('specfabric')\n"
                "importlib.__dict__['import_module']('xkv')\n"
                "getattr(importlib, 'import_module')\n"
                "registry = {}\n"
                "registry['loader']\n"
                "getattr(importlib, 'import_module_name')\n"
                "importlib.import_module('json')\n"
            ),
        },
    )
    found = [(v.line, v.message) for v in violations(tmp_path)]
    assert found == [(line, UNREADABLE) for line in (3, 4, 5, 6, 7, 8)]


def test_a_readable_dynamic_import_is_still_read_and_reported_once(tmp_path):
    three_lanes(
        tmp_path,
        {
            "composer/src/hccomposer/load.py": (
                "import importlib\n"
                "importlib.import_module('specfabric')\n"
                "importlib.import_module('json')\n"
                "getattr(importlib.import_module, '__name__')\n"
            ),
        },
    )
    assert [(v.line, v.message) for v in violations(tmp_path)] == [
        (2, "imports specfabric, which belongs to lane spec-fabric"),
        (4, UNREADABLE),
    ]
