#!/usr/bin/env python3
"""G16: assert zero NeuralSplice and cross-stack outbound cloud calls.

Validates three artifacts from the 5-component air-gapped integration run:
  1. The stack receipt from SelfForge's `tools/airgap_stack_smoke.py`
  2. NeuralSplice's own egress receipt from `tools/airgap_smoke.py`
  3. The 5-component verdict from SelfForge's `tools/airgap_verdict.py`

Exit status:
  0  all assertions pass with 0 outbound cloud calls logged
  2  unverified (missing/malformed receipt, failed/skipped step, bad commit/isolation)
  3  outbound cloud call counted or listed anywhere in the run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GOAL = "G16"
SCHEMA = "neuralsplice/g16-stack-egress-assertion/v1"
STACK_SCHEMA = "selfforge-stack-airgap-receipt/1"
VERDICT_SCHEMA = "selfforge-airgap-verdict/1"
COMPONENTS = ("selfforge", "neuralsplice", "remnic", "darkhorse", "coreglass")
REQUIRED_NS_STEPS = ("init", "router door", "native door")
SHA_RE = re.compile(r"[0-9a-f]{40}\Z")

OK, UNVERIFIED, OUTBOUND = 0, 2, 3


class Findings:
    def __init__(self) -> None:
        self.outbound = False
        self.problems: list[str] = []

    def fail(self, message: str) -> None:
        self.problems.append(message)

    def egress(self, message: str) -> None:
        self.outbound = True
        self.problems.append(message)


def _is_zero_int(value: object) -> bool:
    return type(value) is int and value == 0


def _is_positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _load_json(path: Path, label: str, findings: Findings) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        findings.fail(f"{label}: missing file {path}")
        return None
    except (OSError, ValueError) as error:
        findings.fail(f"{label}: unreadable JSON ({error})")
        return None
    if not isinstance(data, dict):
        findings.fail(f"{label}: expected JSON object")
        return None
    return data


def _check_zero_calls(label: str, count: object, entries: object, findings: Findings) -> None:
    if isinstance(entries, list) and entries:
        findings.egress(f"{label}: listed outbound call(s): {entries}")
    elif entries is not None and not isinstance(entries, list):
        findings.fail(f"{label}: outbound call list is malformed")
    if _is_positive_int(count):
        findings.egress(f"{label}: {count} outbound cloud call(s)")
    elif not _is_zero_int(count):
        findings.fail(f"{label}: outbound call count is {count!r}, not 0")


def _check_neuralsplice_receipt(data: dict[str, Any], commit: str, label: str, findings: Findings) -> None:
    _check_zero_calls(f"{label}", data.get("outbound_attempts"), None, findings)
    if data.get("exit") == OUTBOUND:
        findings.egress(f"{label}: exited {OUTBOUND} (outbound attempt)")
    elif not _is_zero_int(data.get("exit")):
        findings.fail(f"{label}: exit is {data.get('exit')!r}, not 0")
    if data.get("hf_hub_offline") != "1":
        findings.fail(f"{label}: hf_hub_offline is {data.get('hf_hub_offline')!r}, not '1'")
    if data.get("commit") != commit:
        findings.fail(f"{label}: commit {data.get('commit')!r} != tested {commit!r}")
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        findings.fail(f"{label}: missing steps")
        return
    seen: set[str] = set()
    for row in steps:
        if not isinstance(row, dict) or not isinstance(row.get("step"), str):
            findings.fail(f"{label}: malformed step row {row!r}")
            continue
        name = row["step"]
        seen.add(name)
        if row.get("outbound"):
            findings.egress(f"{label} step {name!r}: outbound {row['outbound']}")
        if row.get("verdict") != "PASS":
            findings.fail(f"{label} step {name!r}: verdict is {row.get('verdict')!r}, not 'PASS'")
    missing = [step for step in REQUIRED_NS_STEPS if step not in seen]
    if missing:
        findings.fail(f"{label}: missing required step(s): {', '.join(missing)}")


def _check_stack_isolation(stack: dict[str, Any], findings: Findings) -> None:
    isolation = stack.get("isolation")
    if not isinstance(isolation, dict):
        findings.fail("stack: missing isolation metadata")
        return
    if not isinstance(isolation.get("network_namespace"), str) or not isolation["network_namespace"]:
        findings.fail("stack: missing network_namespace")
    if isolation.get("interfaces") != ["lo"]:
        findings.fail(f"stack: interfaces {isolation.get('interfaces')!r}, expected ['lo']")
    if isolation.get("counter_self_check") != "passed":
        findings.fail(f"stack: counter_self_check is {isolation.get('counter_self_check')!r}")


def _check_darkhorse_row(row: dict[str, Any], live: bool, findings: Findings) -> None:
    if live:
        _check_zero_calls("stack darkhorse", row.get("outbound_cloud_calls"), row.get("calls"), findings)
        if row.get("verdict") != "PASS":
            findings.fail(f"stack darkhorse: verdict is {row.get('verdict')!r}, not 'PASS'")
        return
    recorded = row.get("recorded_egress")
    if not isinstance(recorded, dict):
        findings.fail("stack darkhorse: missing recorded_egress")
        return
    _check_zero_calls("stack darkhorse recorded_egress", recorded.get("outbound_cloud_calls"), None, findings)
    if recorded.get("verdict") != "PASS" or recorded.get("problem") is not None:
        findings.fail(f"stack darkhorse recorded_egress: verdict={recorded.get('verdict')!r} problem={recorded.get('problem')!r}")


def _check_stack_neuralsplice(row: dict[str, Any], commit: str, findings: Findings) -> None:
    _check_zero_calls("stack neuralsplice", row.get("outbound_cloud_calls"), row.get("calls"), findings)
    if row.get("verdict") != "PASS":
        findings.fail(f"stack neuralsplice: verdict is {row.get('verdict')!r}, not 'PASS'")
    if row.get("commit") != commit:
        findings.fail(f"stack neuralsplice: commit {row.get('commit')!r} != tested {commit!r}")
    evidence = row.get("evidence")
    if not isinstance(evidence, dict) or evidence.get("doctor") != "passed" or evidence.get("answer_matches_engine") is not True:
        findings.fail(f"stack neuralsplice: incomplete evidence {evidence!r}")
    embedded = row.get("egress_receipt")
    if not isinstance(embedded, dict):
        findings.fail("stack neuralsplice: missing embedded egress_receipt")
    else:
        _check_neuralsplice_receipt(embedded, commit, "stack neuralsplice.egress_receipt", findings)


def _check_stack_receipt(stack: dict[str, Any], commit: str, findings: Findings) -> None:
    if stack.get("schema") != STACK_SCHEMA:
        findings.fail(f"stack: schema is {stack.get('schema')!r}, not {STACK_SCHEMA!r}")
    _check_zero_calls("stack total", stack.get("outbound_cloud_calls"), None, findings)
    _check_stack_isolation(stack, findings)
    flags = stack.get("offline_flags")
    if not isinstance(flags, dict) or flags.get("HF_HUB_OFFLINE") != "1":
        findings.fail("stack: offline_flags.HF_HUB_OFFLINE is not '1'")

    not_run = stack.get("not_run")
    live_darkhorse = not_run == []
    recorded_darkhorse = not_run == ["darkhorse"]
    if not (live_darkhorse or recorded_darkhorse):
        findings.fail(f"stack: unexpected not_run components {not_run!r}")
    expected_verdict = "PASS" if live_darkhorse else "INCOMPLETE"
    if stack.get("verdict") != expected_verdict:
        findings.fail(f"stack: verdict is {stack.get('verdict')!r}, expected {expected_verdict!r}")

    components = stack.get("components")
    if not isinstance(components, dict):
        findings.fail("stack: missing components")
    else:
        for name in COMPONENTS:
            row = components.get(name)
            if not isinstance(row, dict):
                findings.fail(f"stack: missing component {name!r}")
                continue
            if name == "neuralsplice":
                _check_stack_neuralsplice(row, commit, findings)
            elif name == "darkhorse":
                _check_darkhorse_row(row, live_darkhorse, findings)
            else:
                _check_zero_calls(f"stack {name}", row.get("outbound_cloud_calls"), row.get("calls"), findings)
                if row.get("verdict") != "PASS":
                    findings.fail(f"stack {name}: verdict is {row.get('verdict')!r}, not 'PASS'")

    other_steps = stack.get("other_steps")
    if not isinstance(other_steps, list):
        findings.fail("stack: missing other_steps")
    else:
        for step in other_steps:
            if not isinstance(step, dict):
                findings.fail(f"stack: malformed other_step {step!r}")
                continue
            if step.get("outbound"):
                findings.egress(f"stack other_step {step.get('step')!r}: outbound {step['outbound']}")
            if step.get("verdict") != "PASS":
                findings.fail(f"stack other_step {step.get('step')!r}: verdict is {step.get('verdict')!r}")


def _check_verdict(verdict: dict[str, Any], findings: Findings) -> None:
    if verdict.get("schema") != VERDICT_SCHEMA:
        findings.fail(f"verdict: schema is {verdict.get('schema')!r}, not {VERDICT_SCHEMA!r}")
    _check_zero_calls("verdict total", verdict.get("outbound_cloud_calls"), None, findings)
    if verdict.get("verdict") != "PASS":
        findings.fail(f"verdict: overall verdict is {verdict.get('verdict')!r}, not 'PASS'")
    components = verdict.get("components")
    if not isinstance(components, dict):
        findings.fail("verdict: missing components")
        return
    for name in COMPONENTS:
        row = components.get(name)
        if not isinstance(row, dict):
            findings.fail(f"verdict: missing component {name!r}")
            continue
        _check_zero_calls(f"verdict {name}", row.get("outbound_cloud_calls"), None, findings)
        if row.get("verdict") != "PASS" or row.get("problem") is not None:
            findings.fail(f"verdict {name}: verdict={row.get('verdict')!r} problem={row.get('problem')!r}")


def verify(stack_path: Path, ns_path: Path, verdict_path: Path, commit: str) -> tuple[int, list[str]]:
    findings = Findings()
    if not SHA_RE.fullmatch(commit):
        findings.fail(f"commit {commit!r} is not a 40-hex commit SHA")
    stack = _load_json(stack_path, "stack receipt", findings)
    ns = _load_json(ns_path, "neuralsplice receipt", findings)
    verdict = _load_json(verdict_path, "airgap verdict", findings)
    if stack is not None:
        _check_stack_receipt(stack, commit, findings)
    if ns is not None:
        _check_neuralsplice_receipt(ns, commit, "neuralsplice receipt", findings)
    if verdict is not None:
        _check_verdict(verdict, findings)
    code = OUTBOUND if findings.outbound else UNVERIFIED if findings.problems else OK
    return code, findings.problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="G16: assert zero NeuralSplice and cross-stack outbound cloud calls.")
    parser.add_argument("--stack-receipt", type=Path, required=True)
    parser.add_argument("--neuralsplice-receipt", type=Path, required=True)
    parser.add_argument("--verdict", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.out:
        args.out.unlink(missing_ok=True)

    code, problems = verify(args.stack_receipt, args.neuralsplice_receipt, args.verdict, args.commit)
    if code != OK:
        for problem in problems:
            print(f"G16 stack egress assertion FAILED: {problem}", file=sys.stderr)
        return code

    receipt = {
        "goal": GOAL,
        "schema": SCHEMA,
        "verdict": "PASS",
        "commit": args.commit,
        "outbound_cloud_calls": 0,
        "neuralsplice_outbound_cloud_calls": 0,
        "components": list(COMPONENTS),
        "recorded_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if args.out:
        args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a", encoding="utf-8") as output:
            output.write(f"## {GOAL} cross-stack NeuralSplice offline egress assertion\n\n"
                         f"Commit `{args.commit}`: PASS — 0 outbound cloud calls logged across all 5 components.\n")
    return OK


if __name__ == "__main__":
    sys.exit(main())
