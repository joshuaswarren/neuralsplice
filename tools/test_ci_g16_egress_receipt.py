"""G16 receipt: only a fully passing airgap report records one, with the run SHA."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import ci_g16_egress_receipt as g16

ROOT = Path(g16.__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/airgap-smoke.yaml"


def passing_report(**overrides):
    report = {
        "exit": 0,
        "outbound_attempts": 0,
        "hf_hub_offline": "1",
        "steps": [
            {"step": "init", "verdict": "PASS", "detail": "", "outbound": []},
            {"step": "router door", "verdict": "PASS", "detail": "", "outbound": []},
            {"step": "native door", "verdict": "PASS", "detail": "", "outbound": []},
        ],
    }
    report.update(overrides)
    return report


def record(tmp_path: Path, report, monkeypatch, capsys, *, sha="a" * 40,
           run_id="4711", run_number="16"):
    """Run the recorder; report=None means the report file is missing."""
    path = tmp_path / "airgap-report.json"
    if report is not None:
        path.write_text(report if isinstance(report, str) else json.dumps(report), encoding="utf-8")
    out = tmp_path / "g16-egress-receipt.json"
    summary = tmp_path / "step-summary.md"
    monkeypatch.setenv("GITHUB_SHA", sha)
    monkeypatch.setenv("GITHUB_RUN_ID", run_id)
    monkeypatch.setenv("GITHUB_RUN_NUMBER", run_number)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    code = g16.main(["--report", str(path), "--out", str(out)])
    stdout = capsys.readouterr().out
    return code, out, summary, json.loads(stdout) if stdout else None


def test_passing_report_records_zero_egress_and_the_run_sha(tmp_path, monkeypatch, capsys):
    code, out, summary, printed = record(tmp_path, passing_report(), monkeypatch, capsys)
    assert code == 0
    receipt = json.loads(out.read_text(encoding="utf-8"))
    assert receipt == printed  # the job log shows the same JSON as the artifact
    assert receipt["goal"] == "G16"
    assert receipt["run_sha"] == "a" * 40
    assert receipt["run_id"] == "4711" and receipt["run_number"] == "16"
    assert receipt["outbound_cloud_calls"] == 0
    assert receipt["outbound_attempts"] == 0
    assert receipt["verdict"] == "pass"
    assert receipt["hf_hub_offline"] == "1"
    assert [row["step"] for row in receipt["steps"]] == ["init", "router door", "native door"]
    summary_text = summary.read_text(encoding="utf-8")
    assert f"`{receipt['run_sha']}`" in summary_text
    assert "0 outbound cloud network calls" in summary_text


def test_one_outbound_attempt_records_nothing(tmp_path, monkeypatch, capsys):
    steps = passing_report()["steps"]
    steps[1]["outbound"] = ["tcp 192.0.2.7:443"]
    code, out, _, printed = record(
        tmp_path, passing_report(outbound_attempts=1, steps=steps), monkeypatch, capsys)
    assert code == 2
    assert not out.exists()
    assert printed is None


def test_failed_or_skipped_step_records_nothing(tmp_path, monkeypatch, capsys):
    for verdict in ("FAIL", "SKIP"):
        report = passing_report(exit=0 if verdict == "SKIP" else 1)
        report["steps"][2]["verdict"] = verdict
        code, out, _, _ = record(tmp_path, report, monkeypatch, capsys)
        assert code == 2
        assert not out.exists()


def test_no_offline_marker_records_nothing(tmp_path, monkeypatch, capsys):
    code, out, _, _ = record(tmp_path, passing_report(hf_hub_offline="0"), monkeypatch, capsys)
    assert code == 2
    assert not out.exists()


def test_unusable_report_records_nothing(tmp_path, monkeypatch, capsys):
    for report in (None, "{not json", "[]", passing_report(steps=[]),
                   {"exit": 0, "outbound_attempts": 0, "hf_hub_offline": "1"}):
        code, out, _, _ = record(tmp_path, report, monkeypatch, capsys)
        assert code == 2
        assert not out.exists()


@pytest.mark.parametrize("sha", ["", "short", "A" * 40, "z" * 40, "a" * 39, "a" * 41,
                                 "a" * 39 + "g", " " + "a" * 40])
def test_a_receipt_without_a_usable_run_sha_is_not_recorded(tmp_path, monkeypatch, capsys, sha):
    code, out, _, _ = record(tmp_path, passing_report(), monkeypatch, capsys, sha=sha)
    assert code == 2
    assert not out.exists()


@pytest.mark.parametrize("run_id,run_number", [("", "16"), ("4711", ""), ("x", "16"), ("-1", "16")])
def test_a_receipt_without_a_usable_run_id_is_not_recorded(tmp_path, monkeypatch, capsys,
                                                           run_id, run_number):
    code, out, _, _ = record(tmp_path, passing_report(), monkeypatch, capsys,
                             run_id=run_id, run_number=run_number)
    assert code == 2
    assert not out.exists()


def test_workflow_attaches_the_receipt_only_after_a_pass():
    text = WORKFLOW.read_text(encoding="utf-8")
    audit = text.index("airgap_audit_neuralsplice")
    # the first mention of the step is the header comment; the step is next
    receipt = text.index("g16_egress_receipt", audit)
    upload = text.rindex("name: g16-egress-receipt")
    assert audit < receipt < upload  # the receipt is recorded only after the audit passed
    assert ("run: python tools/ci_g16_egress_receipt.py "
            "--report airgap-report.json --out g16-egress-receipt.json\n") in text
    assert "if-no-files-found: error" in text  # a missing receipt is not silently dropped
    assert text.count("if: always()") == 1  # only the raw report uploads on failure
    assert "continue-on-error" not in text
    assert ": write" not in text
    for path in ("tools/ci_g16_egress_receipt.py", "tools/test_ci_g16_egress_receipt.py",
                 ".github/workflows/airgap-smoke.yaml"):
        assert f"- '{path}'" in text  # edits to the receipt job trigger the job
    assert "tools/test_ci_g16_egress_receipt.py" in text.split("Outbound counter tests")[1]
