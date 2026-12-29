"""Receipt-schema and fail-closed pins for the local RTX 3090 external-retest
runner (tools/rtx3090_retest_local.py).

Every case runs the real runner as a subprocess against two local stand-ins:
a bare git remote whose `main` carries this tree's copy of the suite, and the
api.github.com stand-in from test_ci_rtx3090_retest. The receipt under test
is therefore the one a user gets: end to end, scored from exit codes, and
produced from origin/main while the checkout on disk is a different tree.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_ci_rtx3090_retest import LABEL, REPO, api, issue  # noqa: F401  (api is a fixture)

import rtx3090_retest_local as runner

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "tools" / "rtx3090_retest_local.py"
SUITE_FILES = (runner.WORKFLOW, "tools/ci_rtx3090_retest.py")
RECEIPT_KEYS = {"schema", "repo", "label", "head", "started", "status", "checks", "error"}
CHECK_KEYS = {"job", "status", "exit_code", "seconds", "verdict", "stdout", "stderr", "error"}


def assert_receipt_shape(receipt: dict, *, status: str, head: str | None) -> None:
    """The receipt contract: closed key sets, a closed status set, no pass without exit 0."""
    assert set(receipt) == RECEIPT_KEYS
    assert receipt["schema"] == runner.SCHEMA
    assert receipt["repo"] == REPO and receipt["label"] == LABEL
    assert receipt["head"] == head
    assert datetime.strptime(receipt["started"], "%Y-%m-%dT%H:%M:%SZ")
    assert receipt["status"] == status
    for row in receipt["checks"]:
        assert set(row) == CHECK_KEYS
        assert row["status"] in {"pass", "fail", "error"}
        assert row["exit_code"] is None or type(row["exit_code"]) is int
        assert row["seconds"] is None or isinstance(row["seconds"], float)
        assert isinstance(row["stdout"], str) and isinstance(row["stderr"], str)
        assert row["status"] != "pass" or (row["exit_code"] == 0 and row["error"] is None)
        assert row["status"] != "fail" or row["exit_code"] == 1


def git(cwd: Path, *args: str) -> str:
    # Hermetic: a host identity guard or signing policy must not refuse the
    # throwaway commits these fixture repos are made of.
    config = ("-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
              "-c", "user.name=t", "-c", "user.email=t@example.invalid")
    return subprocess.run(["git", "-C", str(cwd), *config, *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def publish(seed: Path, files: dict[str, bytes | str]) -> str:
    """Put files on the seed's main and push it; returns the new main HEAD."""
    for rel, data in files.items():
        path = seed / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
    git(seed, "add", "-A")
    git(seed, "commit", "-qm", "suite")
    git(seed, "push", "-q", "origin", "HEAD:refs/heads/main")
    return git(seed, "rev-parse", "HEAD")


@pytest.fixture()
def suite(tmp_path):
    """`origin` holds main with this tree's suite; `work` is a checkout whose
    gate script is broken, so a pass can only have come from main."""
    origin, seed, work = (tmp_path / name for name in ("origin.git", "seed", "work"))
    git(tmp_path, "init", "-q", "--bare", str(origin))
    git(origin, "symbolic-ref", "HEAD", "refs/heads/main")
    git(tmp_path, "init", "-q", str(seed))
    git(seed, "remote", "add", "origin", str(origin))
    head = publish(seed, {rel: (ROOT / rel).read_bytes() for rel in SUITE_FILES})
    git(tmp_path, "clone", "-q", str(origin), str(work))
    (work / "tools/ci_rtx3090_retest.py").write_text("raise SystemExit(7)\n")
    return SimpleNamespace(seed=seed, work=work, head=head)


def run(api, suite, *extra: str) -> tuple[subprocess.CompletedProcess, dict]:
    env = {k: v for k, v in os.environ.items() if k not in ("GITHUB_TOKEN", "GH_TOKEN")}
    result = subprocess.run(
        [sys.executable, str(RUNNER), "--repo-dir", str(suite.work),
         "--api", api.base, "--settle", "0", *extra],
        capture_output=True, text=True, env=env, check=False)
    return result, json.loads(result.stdout)


def test_clean_main_passes_from_main_not_the_checkout(api, suite, tmp_path):
    out = tmp_path / "receipts" / "rtx-3090-retest.json"
    result, receipt = run(api, suite, "--out", str(out))
    assert result.returncode == 0, result.stderr
    assert_receipt_shape(receipt, status="pass", head=suite.head)
    row, = receipt["checks"]
    assert row["job"] == "no-open-retest"
    assert row["verdict"]["status"] == "pass" and row["verdict"]["open"] == []
    assert "PASS" in row["stdout"]
    assert json.loads(out.read_text()) == receipt


def test_open_retest_item_fails(api, suite):
    api.routes[f"/repos/{REPO}/issues"] = (200, [issue(31)])
    result, receipt = run(api, suite)
    assert result.returncode == 1
    assert_receipt_shape(receipt, status="fail", head=suite.head)
    row, = receipt["checks"]
    assert row["status"] == "fail" and row["exit_code"] == 1
    assert row["verdict"]["open"][0]["number"] == 31
    assert "#31" in row["stderr"]


def test_unprovable_gate_errors(api, suite):
    api.base = "http://127.0.0.1:1"
    result, receipt = run(api, suite)
    assert result.returncode == 2
    assert_receipt_shape(receipt, status="error", head=suite.head)
    row, = receipt["checks"]
    assert row["status"] == "error" and row["exit_code"] == 2
    assert "cannot prove" in row["stderr"]


def test_unresolvable_main_head_errors(tmp_path):
    result = subprocess.run(
        [sys.executable, str(RUNNER), "--repo-dir", str(tmp_path / "not-a-repo")],
        capture_output=True, text=True, check=False)
    assert result.returncode == 2
    receipt = json.loads(result.stdout)
    assert_receipt_shape(receipt, status="error", head=None)
    assert receipt["checks"] == [] and receipt["error"]


def test_workflow_job_without_a_local_implementation_errors(api, suite):
    """A job the suite gains is read from main and refused, never skipped."""
    extra = (ROOT / runner.WORKFLOW).read_text() + (
        "  also-new:\n    runs-on: [self-hosted]\n    steps:\n      - run: echo hi\n")
    suite.head = publish(suite.seed, {runner.WORKFLOW: extra})
    result, receipt = run(api, suite)
    assert result.returncode == 2
    assert_receipt_shape(receipt, status="error", head=suite.head)
    rows = {row["job"]: row for row in receipt["checks"]}
    assert rows["no-open-retest"]["status"] == "pass"
    assert rows["also-new"]["status"] == "error"
    assert rows["also-new"]["exit_code"] is None and rows["also-new"]["error"]


def test_workflow_without_jobs_errors(api, suite):
    suite.head = publish(suite.seed, {runner.WORKFLOW: "name: RTX 3090 external retest\non: push\n"})
    result, receipt = run(api, suite)
    assert result.returncode == 2
    assert_receipt_shape(receipt, status="error", head=suite.head)
    assert receipt["checks"] == [] and "no jobs" in receipt["error"]


def test_a_proven_failure_outranks_an_unproven_check():
    assert runner.summarize(["error", "fail"]) == "fail"
    assert runner.summarize(["error", "pass"]) == "error"
    assert runner.summarize(["pass", "pass"]) == "pass"
    assert runner.summarize([]) == "error"


def test_this_trees_suite_runs_locally():
    """Adding a job here without a local implementation must fail this repo's CI."""
    text = (ROOT / runner.WORKFLOW).read_text()
    jobs = runner.workflow_jobs(text)
    assert jobs == list(runner.CHECKS)
    assert all(script in text for script, _ in runner.CHECKS.values())
