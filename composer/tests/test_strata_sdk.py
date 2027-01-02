"""Tests for hccomposer.strata_sdk — `splice install strata`."""

import io
import subprocess
from pathlib import Path

import pytest

from hccomposer import strata_sdk


def make_strata(tmp_path: Path) -> Path:
    """A minimal fake Strata checkout: engine/src/q4lite plus one file a
    test patch modifies."""
    strata = tmp_path / "strata"
    (strata / "engine/src/q4lite").mkdir(parents=True)
    (strata / "engine/src/q4lite/flag.txt").write_text("old\n")
    subprocess.run(["git", "init", "-q"], cwd=strata, check=True)
    subprocess.run(["git", "add", "-A"], cwd=strata, check=True)
    subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
         "-c", "user.email=t@t", "-c", "user.name=t",
         "commit", "-qm", "init"], cwd=strata, check=True)
    return strata


def make_root(tmp_path: Path, patch_text: str) -> Path:
    """A fake checkout root carrying every patch path, each with the same
    diff: the first applies and the rest then re-detect as already applied."""
    root = tmp_path / "repo"
    (root / "layer-splice/native").mkdir(parents=True)
    (root / "composer").mkdir()
    (root / "receipts/2026-12-19-rtx3090-strata-e2e-managed").mkdir(parents=True)
    (root / strata_sdk.PATCHES[0][0]).write_text(patch_text)
    for rel, _ in strata_sdk.PATCHES[1:]:
        (root / rel).write_text(patch_text)
    return root


PATCH = """\
diff --git a/engine/src/q4lite/flag.txt b/engine/src/q4lite/flag.txt
index 3b18e51..5bd3b8c 100644
--- a/engine/src/q4lite/flag.txt
+++ b/engine/src/q4lite/flag.txt
@@ -1 +1 @@
-old
+new
"""


def test_patch_state_clean_applied_conflict(tmp_path):
    strata = make_strata(tmp_path)
    patch = tmp_path / "p.diff"
    patch.write_text(PATCH)
    assert strata_sdk.patch_state(strata, patch) == "clean"
    subprocess.run(["git", "apply", str(patch)], cwd=strata, check=True)
    assert strata_sdk.patch_state(strata, patch) == "applied"
    (strata / "engine/src/q4lite/flag.txt").write_text("changed\n")
    assert strata_sdk.patch_state(strata, patch) == "conflict"


def test_install_dry_run_reports_states(tmp_path):
    strata = make_strata(tmp_path)
    root = make_root(tmp_path, PATCH)
    plan, rc = strata_sdk.install(strata, root=root, dry_run=True)
    assert rc == 0 and plan["dry_run"] is True
    assert [p["state"] for p in plan["patches"]] == ["clean"] * len(strata_sdk.PATCHES)
    assert any("not the verified" in n for n in plan["notes"])   # unpinned HEAD
    assert (strata / "engine/src/q4lite/flag.txt").read_text() == "old\n"


def test_install_applies_and_builds(tmp_path):
    strata = make_strata(tmp_path)
    root = make_root(tmp_path, PATCH)
    ran = []
    plan, rc = strata_sdk.install(
        strata, root=root, cuda_arch_arg="86",
        run=lambda argv, cwd, t: ran.append(list(map(str, argv))))
    assert rc == 0
    assert (strata / "engine/src/q4lite/flag.txt").read_text() == "new\n"
    # the fake repo carries the same diff for every patch, so the first
    # applies and the rest re-detect as already applied
    assert plan["applied"] == [strata_sdk.PATCHES[0][0]]
    assert [p["state"] for p in plan["patches"]] == ["clean"] + ["applied"] * (len(strata_sdk.PATCHES) - 1)
    kinds = [a[0] for a in ran]
    assert kinds[:3] == ["cmake", "cmake", "make"]
    assert "ls-worker-strata-q4" in ran[2]


@pytest.mark.parametrize("reported, arch", [
    ("8.6", "86"),
    ("12.0\n8.6", "86;120"),  # two unlike cards: the worker may run on either
    ("8.6\n8.6", "86"),
    ("13.0", "130"),
    ("[N/A]\n8.9", "89"),
    ("[N/A]", ""),
    ("", ""),
])
def test_the_build_covers_every_gpu_the_driver_lists(tmp_path, monkeypatch, reported, arch):
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\necho '{reported}'\n")
    smi.chmod(0o755)
    monkeypatch.setattr(strata_sdk.shutil, "which", lambda _name: str(smi))
    assert strata_sdk.cuda_arch() == arch


def test_a_build_with_no_gpu_to_ask_wants_the_architecture_named(tmp_path, monkeypatch):
    strata, root, err = make_strata(tmp_path), make_root(tmp_path, PATCH), io.StringIO()
    monkeypatch.setattr(strata_sdk, "cuda_arch", lambda: "")
    plan, rc = strata_sdk.install(strata, root=root, run=lambda *a: pytest.fail("built for a guessed card"),
                                  err=err)
    assert (plan, rc) == (None, 2) and "--cuda-arch" in err.getvalue()
    assert (strata / "engine/src/q4lite/flag.txt").read_text() == "old\n"  # stopped before any patch
    plan, rc = strata_sdk.install(strata, root=root, dry_run=True)
    assert rc == 0 and any("--cuda-arch" in note for note in plan["notes"])


def test_install_is_idempotent(tmp_path):
    strata = make_strata(tmp_path)
    root = make_root(tmp_path, PATCH)
    strata_sdk.install(strata, root=root, no_build=True)
    plan, rc = strata_sdk.install(
        strata, root=root, cuda_arch_arg="86", run=lambda *a: None)
    assert rc == 0
    assert plan["applied"] == []          # every patch detected as applied
    assert [p["state"] for p in plan["patches"]] == ["applied"] * len(strata_sdk.PATCHES)


def test_install_conflict_refuses(tmp_path):
    strata = make_strata(tmp_path)
    root = make_root(tmp_path, PATCH)
    (strata / "engine/src/q4lite/flag.txt").write_text("changed\n")
    plan, rc = strata_sdk.install(strata, root=root, cuda_arch_arg="86",
                                  run=lambda *a: pytest.fail("no build on conflict"))
    assert rc == 3
    assert plan["applied"] == []


def test_install_rejects_non_strata(tmp_path):
    not_strata = tmp_path / "elsewhere"
    not_strata.mkdir()
    plan, rc = strata_sdk.install(not_strata, root=tmp_path)
    assert rc == 2 and plan is None


def test_no_build_skips_commands(tmp_path):
    strata = make_strata(tmp_path)
    root = make_root(tmp_path, PATCH)
    plan, rc = strata_sdk.install(strata, root=root, no_build=True,
                                  run=lambda *a: pytest.fail("no build with --no-build"))
    assert rc == 0
    assert plan["applied"] == [strata_sdk.PATCHES[0][0]]


def test_cli_dry_run(tmp_path, capsys, monkeypatch):
    strata = make_strata(tmp_path)
    from hccomposer.cli import main
    monkeypatch.setattr(strata_sdk, "install",
                        lambda src, **kw: ({"strata": str(src), "dry_run": True}, 0))
    rc = main(["install", "strata", "--strata-src", str(strata), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "strata" in out


def _make_overlapping_series(tmp_path: Path) -> tuple[Path, Path]:
    """Reproduce overlapping edits, a standalone INT8 KV patch, then one more overlapping edit."""
    strata = make_strata(tmp_path)
    (strata / "engine/src/q4lite/core.cu").write_text(
        "line0\nline1\nline2\nline3\nline4\nline5\n"
    )
    subprocess.run(["git", "add", "."], cwd=strata, check=True, capture_output=True)
    subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "add core"], cwd=strata, check=True, capture_output=True)

    root = tmp_path / "ns-overlap"
    (root / "layer-splice/native").mkdir(parents=True)
    (root / "composer").mkdir()
    (root / "receipts/2026-12-19-rtx3090-strata-e2e-managed").mkdir(parents=True)

    patches = [
        """\
diff --git a/engine/src/q4lite/core.cu b/engine/src/q4lite/core.cu
--- a/engine/src/q4lite/core.cu
+++ b/engine/src/q4lite/core.cu
@@ -1,4 +1,4 @@
 line0
-line1
+line1_p0
 line2
 line3
""",
        """\
diff --git a/engine/src/q4lite/added.hpp b/engine/src/q4lite/added.hpp
new file mode 100644
--- /dev/null
+++ b/engine/src/q4lite/added.hpp
@@ -0,0 +1,2 @@
+#pragma once
+int added_flag = 1;
""",
        """\
diff --git a/engine/src/q4lite/core.cu b/engine/src/q4lite/core.cu
--- a/engine/src/q4lite/core.cu
+++ b/engine/src/q4lite/core.cu
@@ -2,4 +2,4 @@
 line1_p0
 line2
-line3
+line3_p2
 line4
""",
        """\
diff --git a/engine/src/q4lite/core.cu b/engine/src/q4lite/core.cu
--- a/engine/src/q4lite/core.cu
+++ b/engine/src/q4lite/core.cu
@@ -1,4 +1,4 @@
 line0
-line1_p0
+line1_p3
 line2
 line3_p2
""",
        """\
diff --git a/engine/src/q4lite/core.cu b/engine/src/q4lite/core.cu
--- a/engine/src/q4lite/core.cu
+++ b/engine/src/q4lite/core.cu
@@ -1,5 +1,5 @@
 line0
 line1_p3
-line2
+line2_p4
 line3_p2
 line4
""",
        PATCH,
        """\
diff --git a/engine/src/q4lite/core.cu b/engine/src/q4lite/core.cu
--- a/engine/src/q4lite/core.cu
+++ b/engine/src/q4lite/core.cu
@@ -4,3 +4,3 @@
 line3_p2
-line4
+line4_p6
 line5
""",
        """\
diff --git a/engine/src/q4lite/core.cu b/engine/src/q4lite/core.cu
--- a/engine/src/q4lite/core.cu
+++ b/engine/src/q4lite/core.cu
@@ -4,3 +4,3 @@
 line3_p2
-line4_p6
+line4_p7
 line5
""",
        """\
diff --git a/engine/src/q4lite/core.cu b/engine/src/q4lite/core.cu
--- a/engine/src/q4lite/core.cu
+++ b/engine/src/q4lite/core.cu
@@ -4,3 +4,3 @@
 line3_p2
-line4_p7
+line4_p8
 line5
""",
    ]
    for (rel, _), body in zip(strata_sdk.PATCHES, patches, strict=True):
        (root / rel).write_text(body)
    return strata, root


def test_overlapping_series_install_then_no_build_is_idempotent(tmp_path):
    strata, root = _make_overlapping_series(tmp_path)

    # Even dry-run on clean tree resolves the overlapping forward chain as clean.
    dry, rc = strata_sdk.install(strata, root=root, dry_run=True)
    assert rc == 0
    assert [p["state"] for p in dry["patches"]] == ["clean"] * len(strata_sdk.PATCHES)
    assert dry["already_applied"] is False

    # First real install applies the whole series in order.
    plan1, rc1 = strata_sdk.install(strata, root=root, no_build=True)
    assert rc1 == 0
    assert plan1["applied"] == [rel for rel, _ in strata_sdk.PATCHES]
    assert plan1["already_applied"] is False

    # Individual reverse-check on patch 0 would fail (overlapping patches 3+4),
    # yet a second `splice install strata --no-build` succeeds cleanly with rc=0.
    assert strata_sdk.patch_state(strata, root / strata_sdk.PATCHES[0][0]) == "conflict"
    plan2, rc2 = strata_sdk.install(strata, root=root, no_build=True)
    assert rc2 == 0
    assert plan2["applied"] == []
    assert plan2["already_applied"] is True
    assert [p["state"] for p in plan2["patches"]] == ["applied"] * len(strata_sdk.PATCHES)

    # Corrupting a patched line is still caught and refused with rc=3.
    (strata / "engine/src/q4lite/core.cu").write_text("corrupted\n")
    plan3, rc3 = strata_sdk.install(strata, root=root, no_build=True)
    assert rc3 == 3
    assert plan3["applied"] == []


def _retire_stale_revision(strata, root, monkeypatch) -> None:
    """Ship an older revision of patch 4 as retired, and apply it to the checkout as an older install did."""
    current = strata_sdk.PATCHES[4][0]
    old = root / "retired-p4.patch"
    old.write_text((root / current).read_text().replace("line2_p4", "line2_p4_stale"))
    monkeypatch.setattr(strata_sdk, "RETIRED", {current: (old.name,)})
    subprocess.run(["git", "apply", str(old)], cwd=strata, check=True)


def _pin(strata, monkeypatch) -> None:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=strata, capture_output=True, text=True, check=True)
    monkeypatch.setattr(strata_sdk, "STRATA_PINNED", head.stdout.strip())


def _snapshot(strata) -> tuple:
    index = subprocess.run(["git", "diff", "--cached"], cwd=strata, capture_output=True, check=True).stdout
    files = {str(p.relative_to(strata)): p.read_bytes() for p in (strata / "engine").rglob("*") if p.is_file()}
    return index, files


@pytest.mark.parametrize("case", ["unstaged edit", "staged edit", "untracked file at a patch destination",
                                  "stale install with one more line"])
def test_install_never_resets_content_it_did_not_write(tmp_path, monkeypatch, case):
    """The pinned commit does not make uncommitted content ours: refuse, and leave index and files as they were."""
    strata, root = _make_overlapping_series(tmp_path)
    core = strata / "engine/src/q4lite/core.cu"
    if case == "stale install with one more line":
        for rel, _ in strata_sdk.PATCHES[:4]:
            subprocess.run(["git", "apply", str(root / rel)], cwd=strata, check=True)
        _retire_stale_revision(strata, root, monkeypatch)
        core.write_text(core.read_text() + "my own line\n")
    else:
        core.write_text("my own work\n")  # conflicts with the series on a tree that was never patched
        if case == "staged edit":
            subprocess.run(["git", "add", str(core)], cwd=strata, check=True)
        if case == "untracked file at a patch destination":
            core.write_text(subprocess.run(["git", "show", "HEAD:engine/src/q4lite/core.cu"], cwd=strata,
                                           capture_output=True, text=True, check=True).stdout.replace("line1", "mine"))
            (strata / "engine/src/q4lite/added.hpp").write_text("my header\n")
    _pin(strata, monkeypatch)
    before = _snapshot(strata)

    err = io.StringIO()
    plan, rc = strata_sdk.install(strata, root=root, no_build=True, err=err)

    assert rc == 3 and plan["applied"] == []
    assert _snapshot(strata) == before
    assert "did not write" in err.getvalue()


def test_install_resets_stale_patch_revision_at_pinned_head(tmp_path, monkeypatch):
    """5->6 upgrade: a checkout at the pinned revision carrying an older
    revision of one tracked patch (e.g. strata-q4-sm86-win-exact.patch edited
    after the original five-patch install) is reset and the whole current
    series re-applied, instead of refusing with exit 3."""
    strata, root = _make_overlapping_series(tmp_path)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=strata, check=True,
        capture_output=True, text=True).stdout.strip()
    # The old checkout: patches 0-3 at the current revision plus a stale
    # revision of patch 4 — the patch-5-of-6 sm86-win-exact upgrade case.
    for rel, _ in strata_sdk.PATCHES[:4]:
        subprocess.run(["git", "apply", str(root / rel)], cwd=strata, check=True)
    _retire_stale_revision(strata, root, monkeypatch)

    # Off the pinned revision the same conflict still refuses.
    plan, rc = strata_sdk.install(strata, root=root, no_build=True)
    assert rc == 3

    monkeypatch.setattr(strata_sdk, "STRATA_PINNED", head)
    plan, rc = strata_sdk.install(strata, root=root, no_build=True)
    assert rc == 0
    assert plan["applied"] == [rel for rel, _ in strata_sdk.PATCHES]
    assert any("stale patch-series" in n for n in plan["notes"])
    core = (strata / "engine/src/q4lite/core.cu").read_text()
    assert "line2_p4\n" in core and "stale" not in core
    assert (strata / "engine/src/q4lite/added.hpp").is_file()
    assert (strata / "engine/src/q4lite/flag.txt").read_text() == "new\n"


@pytest.mark.parametrize("applied_count", [2, len(strata_sdk.PATCHES) - 1])
def test_overlapping_series_partial_resume(tmp_path, applied_count):
    strata, root = _make_overlapping_series(tmp_path)
    for rel, _ in strata_sdk.PATCHES[:applied_count]:
        subprocess.run(["git", "apply", str(root / rel)], cwd=strata, check=True)
    plan, rc = strata_sdk.install(strata, root=root, no_build=True)
    assert rc == 0
    assert plan["applied"] == [rel for rel, _ in strata_sdk.PATCHES[applied_count:]]
    assert (strata / "engine/src/q4lite/flag.txt").read_text() == "new\n"
    assert plan["already_applied"] is False

    plan_again, rc_again = strata_sdk.install(strata, root=root, no_build=True)
    assert rc_again == 0
    assert plan_again["applied"] == []
    assert plan_again["already_applied"] is True


def test_default_run_streams_progress_to_stderr(tmp_path):
    import io
    import sys

    buf = io.StringIO()
    strata_sdk._default_run(
        [sys.executable, "-c", "print('[ 50%] Building object'); print('[100%] Built target q4lite_gpu')"],
        tmp_path,
        30.0,
        err=buf,
    )
    out = buf.getvalue()
    assert "[ 50%] Building object" in out
    assert "[100%] Built target q4lite_gpu" in out


def test_install_reports_a_build_tool_that_cannot_start(tmp_path):
    def run(argv, cwd, timeout_s):
        raise PermissionError(13, "Permission denied", argv[0])

    err = io.StringIO()
    _plan, rc = strata_sdk.install(
        make_strata(tmp_path), root=make_root(tmp_path, PATCH), cuda_arch_arg="86", run=run, err=err)
    assert rc == 4
    assert "Permission denied: 'cmake'" in err.getvalue()


def test_a_build_that_prints_other_than_utf8_goes_on(tmp_path):
    err = io.StringIO()
    strata_sdk._default_run(["printf", r"caf\351.c: warning\n"], tmp_path, 30, err=err)
    assert "caf\N{REPLACEMENT CHARACTER}.c: warning" in err.getvalue()


def test_package_version_matches_pyproject():
    import tomllib
    import hccomposer

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    meta = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert hccomposer.__version__ == meta["project"]["version"]
    assert hccomposer.__version__ == "1.1.0"
