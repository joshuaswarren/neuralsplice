#!/usr/bin/env python3
"""Coreglass numerics and rounding spec receipt gate: fresh, missing, stale and CI wiring."""

from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
from pathlib import Path

import ci_coreglass_numerics_receipt as gate
import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "coreglass-specs.yaml"
TODAY = datetime.date(2027, 1, 1)

SAMPLE_NUMERICS = {
    "schema": "coreglass/spec-pack/v1",
    "pack": "numerics",
    "title": "Bit parity, ULP tolerances and rounding contracts",
    "invariants": [
        {"id": "NUM-BIT-DETERMINISM", "kind": "ulp"},
        {"id": "NUM-ULP-ACCURACY", "kind": "ulp"},
        {"id": "RND-F16-NEAREST-EVEN", "kind": "rounding"},
        {"id": "RND-F32-NEAREST-EVEN", "kind": "rounding"},
    ],
}


def make_coreglass(tmp_path: Path, numerics: dict | None = None) -> tuple[Path, str]:
    repo = tmp_path / "coreglass"
    specs = repo / "specs"
    specs.mkdir(parents=True)
    (specs / "numerics.json").write_text(
        json.dumps(numerics or SAMPLE_NUMERICS, indent=2) + "\n", encoding="utf-8"
    )
    git_env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=git_env)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True, env=git_env)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True, env=git_env)
    subprocess.run(["git", "-C", str(repo), "add", "specs/numerics.json"], check=True, env=git_env)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "specs"], check=True, env=git_env)
    sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True, env=git_env
    ).stdout.strip()
    return repo, sha


def make_fixture(tmp_path: Path, numerics: dict | None = None) -> tuple[Path, Path, Path, Path, str]:
    coreglass, sha = make_coreglass(tmp_path, numerics)
    repo = tmp_path / "neuralsplice"
    for rel in gate.WATCHED_FILES:
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"// {rel}\n", encoding="utf-8")
    workflow = repo / ".github" / "workflows" / "coreglass-specs.yaml"
    workflow.parent.mkdir(parents=True, exist_ok=True)
    workflow.write_text(f"env:\n  COREGLASS_PIN_SHA: {sha}\n", encoding="utf-8")
    receipt = repo / "receipts" / "coreglass-numerics-spec-receipt.json"
    gate.write_receipt(receipt, workflow, repo, coreglass, today=TODAY)
    return repo, workflow, receipt, coreglass, sha


def test_a_fresh_receipt_passes_offline_and_with_coreglass(tmp_path, capsys):
    repo, workflow, receipt, coreglass, _ = make_fixture(tmp_path)

    assert gate.receipt_problems(receipt, workflow, repo, today=TODAY) == []
    assert gate.receipt_problems(receipt, workflow, repo, coreglass=coreglass, today=TODAY) == []
    code = gate.main([
        "--receipt", str(receipt),
        "--workflow", str(workflow),
        "--repo-root", str(repo),
        "--coreglass", str(coreglass),
        "--today", TODAY.isoformat(),
    ])
    assert code == 0
    assert "PASS:" in capsys.readouterr().out


def test_a_removed_receipt_fails(tmp_path, capsys):
    repo, workflow, receipt, coreglass, _ = make_fixture(tmp_path)
    receipt.unlink()

    problems = gate.receipt_problems(receipt, workflow, repo, coreglass=coreglass, today=TODAY)
    assert len(problems) == 1 and problems[0].startswith("missing numerics/rounding spec receipt:")
    code = gate.main([
        "--receipt", str(receipt),
        "--workflow", str(workflow),
        "--repo-root", str(repo),
        "--coreglass", str(coreglass),
        "--today", TODAY.isoformat(),
    ])
    assert code == 1
    err = capsys.readouterr().err
    assert "FAIL: missing numerics/rounding spec receipt:" in err
    assert "--write-receipt" in err


def test_an_aged_receipt_is_stale(tmp_path):
    repo, workflow, receipt, coreglass, _ = make_fixture(tmp_path)
    later = TODAY + datetime.timedelta(days=gate.REFRESH_DAYS + 1)

    problems = gate.receipt_problems(receipt, workflow, repo, coreglass=coreglass, today=later)
    assert any("stale numerics/rounding spec receipt: refreshed" in p for p in problems)


def test_a_future_dated_receipt_is_invalid(tmp_path):
    repo, workflow, receipt, coreglass, _ = make_fixture(tmp_path)
    earlier = TODAY - datetime.timedelta(days=1)

    problems = gate.receipt_problems(receipt, workflow, repo, coreglass=coreglass, today=earlier)
    assert any("in the future" in p for p in problems)


def test_a_receipt_cannot_extend_its_own_refresh_window(tmp_path):
    repo, workflow, receipt, coreglass, _ = make_fixture(tmp_path)
    doc = json.loads(receipt.read_text(encoding="utf-8"))
    doc["refresh_days"] = 3650
    receipt.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    problems = gate.receipt_problems(receipt, workflow, repo, coreglass=coreglass, today=TODAY)
    assert any("refresh_days" in p for p in problems)


def test_a_workflow_pin_bump_makes_the_receipt_stale(tmp_path):
    repo, workflow, receipt, _, _ = make_fixture(tmp_path)
    bumped = "a" * 40
    workflow.write_text(f"env:\n  COREGLASS_PIN_SHA: {bumped}\n", encoding="utf-8")

    problems = gate.receipt_problems(receipt, workflow, repo, today=TODAY)
    assert any("stale numerics/rounding spec receipt: coreglass_commit" in p for p in problems)


def test_a_changed_numerics_pack_makes_the_receipt_stale(tmp_path):
    repo, workflow, receipt, coreglass, _ = make_fixture(tmp_path)
    edited = json.loads(json.dumps(SAMPLE_NUMERICS))
    edited["title"] = "edited numerics pack"
    (coreglass / "specs" / "numerics.json").write_text(json.dumps(edited, indent=2) + "\n", encoding="utf-8")

    problems = gate.receipt_problems(receipt, workflow, repo, coreglass=coreglass, today=TODAY)
    assert any("stale numerics/rounding spec receipt: specs/numerics.json" in p for p in problems)


def test_a_changed_watched_rounding_file_makes_the_receipt_stale(tmp_path):
    repo, workflow, receipt, coreglass, _ = make_fixture(tmp_path)
    watched = repo / gate.WATCHED_FILES[0]
    watched.write_text("// modified rounding implementation\n", encoding="utf-8")

    problems = gate.receipt_problems(receipt, workflow, repo, coreglass=coreglass, today=TODAY)
    assert any(f"stale numerics/rounding spec receipt: {gate.WATCHED_FILES[0]}" in p for p in problems)


def test_duplicate_json_keys_in_receipt_fail(tmp_path):
    repo, workflow, receipt, _, _ = make_fixture(tmp_path)
    raw = f'{{"schema": "{gate.SCHEMA}", "schema": "{gate.SCHEMA}"}}'
    receipt.write_text(raw, encoding="utf-8")

    problems = gate.receipt_problems(receipt, workflow, repo, today=TODAY)
    assert len(problems) == 1 and "duplicate key 'schema'" in problems[0]


def test_receipt_missing_rounding_invariants_fails(tmp_path):
    repo, workflow, receipt, _, _ = make_fixture(tmp_path)
    doc = json.loads(receipt.read_text(encoding="utf-8"))
    doc["invariants"] = ["NUM-BIT-DETERMINISM", "NUM-ULP-ACCURACY"]
    receipt.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    problems = gate.receipt_problems(receipt, workflow, repo, today=TODAY)
    assert any("RND-*" in p for p in problems)


def test_the_committed_receipt_matches_the_checked_in_repo():
    assert gate.receipt_problems(gate.DEFAULT_RECEIPT, gate.DEFAULT_WORKFLOW, gate.ROOT) == []


def test_the_coreglass_workflow_has_an_unfiltered_pr_job_for_numerics_receipts():
    text = WORKFLOW.read_text(encoding="utf-8")
    trigger = text.split("\njobs:", 1)[0]
    assert re.search(r"(?m)^  pull_request:\s*$", trigger)
    assert not re.search(r"(?ms)^  pull_request:\n    paths:", trigger)

    assert "\n  coreglass-numerics-spec-receipts:\n" in text
    job = text.split("\n  coreglass-numerics-spec-receipts:\n", 1)[1]
    assert "python3 tools/ci_coreglass_numerics_receipt.py" in job
    assert "--coreglass" in job
    assert "--write-receipt" not in job
    assert "continue-on-error" not in job


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
