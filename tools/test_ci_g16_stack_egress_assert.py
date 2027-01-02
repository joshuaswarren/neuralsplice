"""Tests for tools/ci_g16_stack_egress_assert.py and .github/workflows/airgap-stack-smoke.yaml."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

import ci_g16_stack_egress_assert as stack_assert

ROOT = Path(stack_assert.__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/airgap-stack-smoke.yaml"
COMMIT = "a" * 40
OTHER_COMMIT = "b" * 40
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def ns_receipt(**overrides):
    data = {
        "exit": 0,
        "outbound_attempts": 0,
        "hf_hub_offline": "1",
        "commit": COMMIT,
        "modified": False,
        "steps": [
            {"step": "init", "verdict": "PASS", "detail": "", "outbound": []},
            {"step": "router door", "verdict": "PASS", "detail": "", "outbound": []},
            {"step": "native door", "verdict": "PASS", "detail": "", "outbound": []},
        ],
    }
    data.update(overrides)
    return data


def stack_receipt(*, live_darkhorse: bool = False, **overrides):
    darkhorse = (
        {"commit": OTHER_COMMIT, "modified": False, "verdict": "PASS",
         "outbound_cloud_calls": 0, "calls": [], "detail": "", "evidence": {}}
        if live_darkhorse else
        {"commit": None, "modified": None, "verdict": "NOT RUN",
         "outbound_cloud_calls": None, "calls": [], "detail": "", "evidence": {},
         "recorded_egress": {"verdict": "PASS", "outbound_cloud_calls": 0, "problem": None,
                             "source": {"kind": "recorded", "repository": "joshuaswarren/darkhorse",
                                        "run_id": 52697796525, "recorded_at": "2026-12-30T06:49:38+00:00"}}}
    )
    data = {
        "schema": "selfforge-stack-airgap-receipt/1",
        "verdict": "PASS" if live_darkhorse else "INCOMPLETE",
        "outbound_cloud_calls": 0,
        "not_run": [] if live_darkhorse else ["darkhorse"],
        "isolation": {
            "network_namespace": "net:[4026532999]",
            "interfaces": ["lo"],
            "counter_self_check": "passed",
        },
        "offline_flags": {"HF_HUB_OFFLINE": "1", "COREGLASS_AIR_GAPPED": "1"},
        "components": {
            "selfforge": {"commit": OTHER_COMMIT, "verdict": "PASS", "outbound_cloud_calls": 0,
                          "calls": [], "detail": "", "evidence": {}},
            "neuralsplice": {"commit": COMMIT, "verdict": "PASS", "outbound_cloud_calls": 0,
                             "calls": [], "detail": "",
                             "evidence": {"doctor": "passed", "answer_matches_engine": True},
                             "egress_receipt": ns_receipt()},
            "remnic": {"commit": OTHER_COMMIT, "verdict": "PASS", "outbound_cloud_calls": 0,
                       "calls": [], "detail": "", "evidence": {}},
            "coreglass": {"commit": OTHER_COMMIT, "verdict": "PASS", "outbound_cloud_calls": 0,
                          "calls": [], "detail": "", "evidence": {}},
            "darkhorse": darkhorse,
        },
        "other_steps": [{"step": "shutdown", "verdict": "PASS", "detail": "", "outbound": []}],
        "error": None,
    }
    data.update(overrides)
    return data


def verdict_doc(**overrides):
    data = {
        "schema": "selfforge-airgap-verdict/1",
        "verdict": "PASS",
        "outbound_cloud_calls": 0,
        "components": {
            name: {"verdict": "PASS", "outbound_cloud_calls": 0, "problem": None,
                   "source": {"kind": "recorded" if name == "darkhorse" else "this run"}}
            for name in ("selfforge", "neuralsplice", "remnic", "darkhorse", "coreglass")
        },
    }
    data.update(overrides)
    return data


def run_assert(tmp_path: Path, stack, ns, verdict, *, commit=COMMIT, monkeypatch=None, capsys=None):
    stack_path = tmp_path / "airgap-stack-receipt.json"
    ns_path = tmp_path / "neuralsplice.json"
    verdict_path = tmp_path / "airgap-verdict.json"
    out_path = tmp_path / "assertion.json"
    summary_path = tmp_path / "summary.md"
    for path, content in ((stack_path, stack), (ns_path, ns), (verdict_path, verdict)):
        if content is not None:
            path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    if monkeypatch is not None:
        monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))
    code = stack_assert.main([
        "--stack-receipt", str(stack_path),
        "--neuralsplice-receipt", str(ns_path),
        "--verdict", str(verdict_path),
        "--commit", commit,
        "--out", str(out_path),
    ])
    captured = capsys.readouterr() if capsys is not None else None
    return code, out_path, summary_path, captured


@pytest.mark.parametrize("live_darkhorse", [False, True])
def test_passing_cross_stack_receipts_pass_with_zero_cloud_calls(tmp_path, monkeypatch, capsys, live_darkhorse):
    code, out, summary, captured = run_assert(
        tmp_path, stack_receipt(live_darkhorse=live_darkhorse), ns_receipt(), verdict_doc(),
        monkeypatch=monkeypatch, capsys=capsys,
    )
    assert code == stack_assert.OK, captured.err
    receipt = json.loads(out.read_text(encoding="utf-8"))
    assert receipt["goal"] == "G16"
    assert receipt["schema"] == stack_assert.SCHEMA
    assert receipt["verdict"] == "PASS"
    assert receipt["commit"] == COMMIT
    assert receipt["outbound_cloud_calls"] == 0
    assert receipt["neuralsplice_outbound_cloud_calls"] == 0
    assert receipt["components"] == ["selfforge", "neuralsplice", "remnic", "darkhorse", "coreglass"]
    assert "0 outbound cloud calls" in summary.read_text(encoding="utf-8")


def test_neuralsplice_outbound_call_in_stack_receipt_fails_with_outbound(tmp_path, capsys):
    stack = stack_receipt()
    stack["outbound_cloud_calls"] = 1
    stack["verdict"] = "FAIL"
    stack["components"]["neuralsplice"]["outbound_cloud_calls"] = 1
    stack["components"]["neuralsplice"]["calls"] = ["udp DNS lookup of huggingface.co"]
    stack["components"]["neuralsplice"]["verdict"] = "FAIL"
    code, out, _, captured = run_assert(tmp_path, stack, ns_receipt(), verdict_doc(), capsys=capsys)
    assert code == stack_assert.OUTBOUND
    assert not out.exists()
    assert "outbound" in captured.err.lower()


def test_listed_call_with_zero_count_still_fails_with_outbound(tmp_path, capsys):
    stack = stack_receipt()
    stack["components"]["neuralsplice"]["calls"] = ["tcp 192.0.2.77:443"]
    code, out, _, _ = run_assert(tmp_path, stack, ns_receipt(), verdict_doc(), capsys=capsys)
    assert code == stack_assert.OUTBOUND
    assert not out.exists()


def test_neuralsplice_outbound_call_in_standalone_receipt_fails_with_outbound(tmp_path, capsys):
    ns = ns_receipt(exit=3, outbound_attempts=1)
    ns["steps"][2]["verdict"] = "FAIL"
    ns["steps"][2]["outbound"] = ["tcp 192.0.2.77:443"]
    code, out, _, _ = run_assert(tmp_path, stack_receipt(), ns, verdict_doc(), capsys=capsys)
    assert code == stack_assert.OUTBOUND
    assert not out.exists()


def test_shutdown_outbound_call_fails_with_outbound(tmp_path, capsys):
    stack = stack_receipt()
    stack["other_steps"] = [{"step": "shutdown", "verdict": "FAIL", "outbound": ["tcp 192.0.2.77:443"]}]
    code, out, _, _ = run_assert(tmp_path, stack, ns_receipt(), verdict_doc(), capsys=capsys)
    assert code == stack_assert.OUTBOUND
    assert not out.exists()


def test_verdict_outbound_call_fails_with_outbound(tmp_path, capsys):
    verdict = verdict_doc(verdict="FAIL", outbound_cloud_calls=1)
    verdict["components"]["neuralsplice"] = {
        "verdict": "FAIL", "outbound_cloud_calls": 1, "problem": "1 outbound call(s)",
        "source": {"kind": "this run"},
    }
    code, out, _, _ = run_assert(tmp_path, stack_receipt(), ns_receipt(), verdict, capsys=capsys)
    assert code == stack_assert.OUTBOUND
    assert not out.exists()


def test_missing_or_malformed_receipt_fails_closed_and_removes_stale_output(tmp_path, capsys):
    stale = tmp_path / "assertion.json"
    stale.write_text('{"verdict": "PASS"}\n', encoding="utf-8")
    code, out, _, _ = run_assert(tmp_path, stack_receipt(), None, verdict_doc(), capsys=capsys)
    assert code == stack_assert.UNVERIFIED
    assert not out.exists()

    code, out, _, _ = run_assert(tmp_path, "{bad json", ns_receipt(), verdict_doc(), capsys=capsys)
    assert code == stack_assert.UNVERIFIED
    assert not out.exists()


def test_commit_mismatch_fails_closed(tmp_path, capsys):
    stack = stack_receipt()
    stack["components"]["neuralsplice"]["commit"] = OTHER_COMMIT
    code, out, _, _ = run_assert(tmp_path, stack, ns_receipt(), verdict_doc(), capsys=capsys)
    assert code == stack_assert.UNVERIFIED
    assert not out.exists()

    ns = ns_receipt(commit=OTHER_COMMIT)
    code, out, _, _ = run_assert(tmp_path, stack_receipt(), ns, verdict_doc(), capsys=capsys)
    assert code == stack_assert.UNVERIFIED
    assert not out.exists()


def test_bad_isolation_or_offline_flag_fails_closed(tmp_path, capsys):
    for mutator in (
        lambda s: s["isolation"].__setitem__("interfaces", ["lo", "eth0"]),
        lambda s: s["isolation"].__setitem__("counter_self_check", "failed"),
        lambda s: s["offline_flags"].__setitem__("HF_HUB_OFFLINE", "0"),
    ):
        stack = copy.deepcopy(stack_receipt())
        mutator(stack)
        code, out, _, _ = run_assert(tmp_path, stack, ns_receipt(), verdict_doc(), capsys=capsys)
        assert code == stack_assert.UNVERIFIED
        assert not out.exists()


def test_skipped_step_or_boolean_zero_or_missing_evidence_fails_closed(tmp_path, capsys):
    ns_skip = ns_receipt()
    ns_skip["steps"][2]["verdict"] = "SKIP"
    assert run_assert(tmp_path, stack_receipt(), ns_skip, verdict_doc(), capsys=capsys)[0] == stack_assert.UNVERIFIED

    stack_bool = stack_receipt()
    stack_bool["components"]["neuralsplice"]["outbound_cloud_calls"] = False
    assert run_assert(tmp_path, stack_bool, ns_receipt(), verdict_doc(), capsys=capsys)[0] == stack_assert.UNVERIFIED

    stack_ev = stack_receipt()
    stack_ev["components"]["neuralsplice"]["evidence"]["answer_matches_engine"] = False
    assert run_assert(tmp_path, stack_ev, ns_receipt(), verdict_doc(), capsys=capsys)[0] == stack_assert.UNVERIFIED


def test_non_darkhorse_not_run_or_bad_recorded_darkhorse_fails_closed(tmp_path, capsys):
    stack_skip_remnic = stack_receipt(not_run=["darkhorse", "remnic"])
    assert run_assert(tmp_path, stack_skip_remnic, ns_receipt(), verdict_doc(), capsys=capsys)[0] == stack_assert.UNVERIFIED

    stack_bad_dh = stack_receipt()
    stack_bad_dh["components"]["darkhorse"]["recorded_egress"]["verdict"] = "FAIL"
    assert run_assert(tmp_path, stack_bad_dh, ns_receipt(), verdict_doc(), capsys=capsys)[0] == stack_assert.UNVERIFIED


def test_invalid_expected_commit_fails_closed(tmp_path, capsys):
    assert run_assert(tmp_path, stack_receipt(), ns_receipt(), verdict_doc(), commit="short", capsys=capsys)[0] == stack_assert.UNVERIFIED


def test_cross_stack_workflow_enforces_neuralsplice_egress_assertion():
    # python-gates has no PyYAML; airgap-stack-smoke installs it and runs this test on every PR.
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    triggers = workflow.get("on") if "on" in workflow else workflow.get(True)
    assert isinstance(triggers, dict)
    assert "pull_request" in triggers
    assert triggers["pull_request"] is None or "paths" not in triggers["pull_request"]
    assert workflow.get("permissions") == {"contents": "read"}

    env = workflow.get("env", {})
    for pin in ("SELFFORGE_PIN_SHA", "REMNIC_PIN_SHA", "COREGLASS_PIN_SHA"):
        assert SHA_RE.fullmatch(str(env.get(pin, ""))), f"{pin} must be a 40-hex commit SHA"

    job = workflow["jobs"]["five-component-smoke"]
    steps = job["steps"]
    by_name = {step.get("name"): (idx, step) for idx, step in enumerate(steps) if step.get("name")}

    required = (
        "NeuralSplice egress receipt",
        "airgap_stack_smoke",
        "airgap_verdict",
        "g16_neuralsplice_stack_egress_assert",
        "Negative controls: NeuralSplice outbound call and missing receipt must fail",
        "Cross-stack assertion tests",
    )
    for name in required:
        assert name in by_name, f"missing workflow step: {name}"
        assert not by_name[name][1].get("continue-on-error"), f"{name} must not continue-on-error"

    indices = [by_name[name][0] for name in required]
    assert indices == sorted(indices), f"steps out of order: {list(zip(required, indices))}"

    assert_run = by_name["g16_neuralsplice_stack_egress_assert"][1]["run"]
    assert "tools/ci_g16_stack_egress_assert.py" in assert_run
    for flag in ("--stack-receipt", "--neuralsplice-receipt", "--verdict", "--commit", "--out"):
        assert flag in assert_run

    neg_run = by_name["Negative controls: NeuralSplice outbound call and missing receipt must fail"][1]["run"]
    assert "tools/airgap_smoke.py" in neg_run
    assert "192.0.2.77" in neg_run
    assert "tools/ci_g16_stack_egress_assert.py" in neg_run

    upload_steps = [s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact@")]
    assertion_uploads = [s for s in upload_steps if s.get("with", {}).get("name") == "g16-stack-egress-assertion"]
    assert len(assertion_uploads) == 1
    assert assertion_uploads[0].get("if") is None
    assert assertion_uploads[0]["with"].get("if-no-files-found") == "error"
