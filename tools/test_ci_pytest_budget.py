"""Exercise the worker policy and the actual gates.yaml suite launcher."""

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import ci_pytest_budget as budget
import pytest

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/gates.yaml"


@pytest.mark.parametrize(
    "cpus, slots, limit, expected",
    [
        (24, 3, 48, 7),  # three simultaneous jobs leave three cores free
        (24, 6, 48, 3),
        (8, 2, 8, 3),
        (36, 4, 4, 4),  # runner allocation is tighter than the host share
        (1, 3, 1, 1),
    ],
)
def test_job_workers(cpus, slots, limit, expected):
    assert budget.job_workers(cpus, slots, limit) == expected


def test_runner_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {1, 2, 3}, raising=False)
    monkeypatch.delenv("KEEL_ALLOCATED_CPUS", raising=False)
    quota = tmp_path / "cpu.max"
    quota.write_text("max 100000")
    assert budget.runner_limit(quota) == 3
    quota.write_text("250000 100000")
    assert budget.runner_limit(quota) == 2
    monkeypatch.setenv("KEEL_ALLOCATED_CPUS", "1")
    assert budget.runner_limit(quota) == 1


@pytest.mark.parametrize("value", ["0", "-1", "auto", ""])
def test_invalid_slot_count_fails_closed(monkeypatch, value):
    monkeypatch.setenv("CI_RUNNER_SLOTS", value)
    with pytest.raises(SystemExit, match="CI_RUNNER_SLOTS"):
        budget.setting("CI_RUNNER_SLOTS", 3)


def test_job_output_respects_host_settings():
    result = subprocess.run(
        [sys.executable, budget.__file__],
        env=dict(os.environ, CI_HOST_CPUS="8", CI_RUNNER_SLOTS="6"),
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == "workers=1\n"
    assert "host_cpus=8 runner_slots=6" in result.stderr


def test_workflow_uses_one_budget_for_both_paths():
    workflow = WORKFLOW.read_text()
    assert 'python3 tools/ci_pytest_budget.py >> "$GITHUB_OUTPUT"' in workflow
    assert workflow.count("JOB_WORKERS: ${{ steps.cpu_budget.outputs.workers }}") == 2
    assert "-n auto" not in workflow
    assert "PYTEST_ADDOPTS: -n 0" in workflow
    assert (
        '"hostSlots":%s' in workflow
        and '"$JOB_WORKERS" > "$XDG_CONFIG_HOME/squeal/config.json"' in workflow
    )


@pytest.mark.parametrize(
    "workers, lanes, repo, lane, failing",
    [
        (7, "", 7, None, ""),
        (7, "a b", 3, 4, ""),
        (2, "a b", 1, 1, "a"),
        (4, "a b", 2, 2, "repo"),
        (1, "a b", 1, 1, "repo"),
        (1, "a b", 1, 1, "a"),
    ],
)
def test_suite_launcher(tmp_path, workers, lanes, repo, lane, failing):
    step = WORKFLOW.read_text().split("- name: repo gates + lane suites", 1)[1]
    body = step.split("run: |\n", 1)[1]
    script = textwrap.dedent(re.split(r"\n {0,8}\S", body, maxsplit=1)[0])
    for name in lanes.split():
        (tmp_path / name).mkdir()
    # Replace only the pytest command. Record the arguments and ensure a one-slot
    # lane never starts before repo gates finish, even when repo gates fail.
    stub = """
    python3() {
        local suite=repo
        if [ "$3" = tests ]; then
            suite=${PWD##*/}
            if [ "$JOB_WORKERS" = 1 ] && [ ! -f "$RUNNER_TEMP/repo.done" ]; then
                echo overlap
            fi
        fi
        echo "$suite $*"
        touch "$RUNNER_TEMP/$suite.done"
        [ "$suite" != "$FAILING" ]
    }
    """
    result = subprocess.run(
        ["bash", "-e", "-c", stub + script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        env=dict(
            os.environ,
            RUNNER_TEMP=str(tmp_path),
            JOB_WORKERS=str(workers),
            LANES=lanes,
            FAILING=failing,
        ),
        timeout=10,
    )
    assert result.returncode == int(bool(failing)), result.stderr
    assert "overlap" not in result.stdout
    assert f"repo -m pytest tools formal -q -n {repo}\n" in result.stdout
    for name in lanes.split():
        assert f"{name} -m pytest tests --ignore-glob=*_live.py -q -n {lane}\n" in result.stdout
    assert result.stdout.count("-m pytest") == 1 + len(lanes.split())
