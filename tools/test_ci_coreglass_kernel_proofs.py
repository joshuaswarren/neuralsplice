#!/usr/bin/env python3
"""Kernel-proof receipt pins: fresh, missing, stale, deleted and wired into PR CI."""

import json
import re
from pathlib import Path

import pytest

from tools import ci_coreglass_kernel_proofs as receipts

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "coreglass-specs.yaml"


def make_suite(tmp_path, files=None):
    suite = tmp_path / "Proofs"
    suite.mkdir()
    for name, text in (files or {"one.lean": "theorem one : True := trivial\n"}).items():
        path = suite / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return suite


def write_manifest(suite, tmp_path):
    manifest = tmp_path / "kernel-proof-receipts.json"
    assert receipts.write_manifest(suite, manifest) == len(list(suite.rglob("*.lean")))
    return manifest


def test_a_fresh_manifest_passes(tmp_path, capsys):
    suite = make_suite(tmp_path, {
        "one.lean": "theorem one : True := trivial\n",
        "nested/two.lean": "theorem two : True := trivial\n",
    })
    manifest = write_manifest(suite, tmp_path)

    assert receipts.manifest_problems(suite, manifest) == []
    assert receipts.main(["--suite", str(suite), "--manifest", str(manifest)]) == 0
    assert "PASS: 2 fresh receipt(s)" in capsys.readouterr().out


def test_a_proof_without_a_receipt_is_missing(tmp_path, capsys):
    suite = make_suite(tmp_path)
    manifest = write_manifest(suite, tmp_path)
    (suite / "new.lean").write_text("theorem new : True := trivial\n", encoding="utf-8")

    assert receipts.manifest_problems(suite, manifest) == ["missing kernel proof receipt: new.lean"]
    assert receipts.main(["--suite", str(suite), "--manifest", str(manifest)]) == 1
    err = capsys.readouterr().err
    assert "FAIL: missing kernel proof receipt: new.lean" in err
    assert "--write-manifest" in err


def test_a_changed_proof_makes_its_receipt_stale(tmp_path):
    suite = make_suite(tmp_path, {"nested/proof.lean": "theorem proof : True := trivial\n"})
    manifest = write_manifest(suite, tmp_path)
    (suite / "nested" / "proof.lean").write_text("theorem proof : True := trivial\n-- reviewed?\n",
                                                 encoding="utf-8")

    assert receipts.manifest_problems(suite, manifest) == ["stale kernel proof receipt: nested/proof.lean"]


def test_a_receipt_for_a_deleted_proof_fails(tmp_path):
    suite = make_suite(tmp_path)
    manifest = write_manifest(suite, tmp_path)
    (suite / "one.lean").unlink()

    assert receipts.manifest_problems(suite, manifest) == ["missing kernel proof for receipt: one.lean"]


def test_a_deleted_manifest_fails_before_anything_can_pass(tmp_path, capsys):
    suite = make_suite(tmp_path)
    manifest = tmp_path / "kernel-proof-receipts.json"

    assert receipts.main(["--suite", str(suite), "--manifest", str(manifest)]) == 1
    assert "FAIL: missing kernel proof receipt manifest:" in capsys.readouterr().err


def test_malformed_receipt_entries_are_not_treated_as_fresh(tmp_path):
    suite = make_suite(tmp_path)
    manifest = tmp_path / "kernel-proof-receipts.json"
    manifest.write_text(json.dumps({
        "schema": receipts.SCHEMA,
        "proofs": {
            "../outside.lean": "0" * 64,
            "one.lean": "not-a-sha256",
        },
    }), encoding="utf-8")

    problems = receipts.manifest_problems(suite, manifest)
    assert "invalid kernel proof receipt path: '../outside.lean'" in problems
    assert "invalid kernel proof receipt digest: one.lean" in problems
    assert "missing kernel proof receipt: one.lean" in problems


def test_a_repeated_key_in_the_manifest_is_not_a_silent_fresh_pin(tmp_path):
    suite = make_suite(tmp_path)
    manifest = tmp_path / "kernel-proof-receipts.json"
    first, repeated = "f" * 64, "0" * 64
    raw = (f'{{"schema": "{receipts.SCHEMA}", '
           f'"proofs": {{"one.lean": "{first}", "one.lean": "{repeated}"}}}}')
    manifest.write_text(raw, encoding="utf-8")

    assert receipts.manifest_problems(suite, manifest) == [
        f"invalid kernel proof receipt manifest: {manifest}: duplicate key 'one.lean'"]


def test_the_committed_manifest_matches_the_checked_in_kernel_proofs():
    assert receipts.manifest_problems(receipts.DEFAULT_SUITE, receipts.DEFAULT_MANIFEST) == []


def test_the_coreglass_workflow_has_an_unfiltered_pr_job_for_the_receipts():
    text = WORKFLOW.read_text(encoding="utf-8")
    trigger = text.split("\njobs:", 1)[0]
    assert re.search(r"(?m)^  pull_request:\s*$", trigger)
    assert not re.search(r"(?ms)^  pull_request:\n    paths:", trigger)

    assert "  coreglass-kernel-proof-receipts:\n" in text
    job = text.split("  coreglass-kernel-proof-receipts:\n", 1)[1]
    job = job.split("\n  coreglass-spec-gate:", 1)[0]
    assert "python3 tools/ci_coreglass_kernel_proofs.py" in job
    assert "--write-manifest" not in job
    assert "continue-on-error" not in job


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
