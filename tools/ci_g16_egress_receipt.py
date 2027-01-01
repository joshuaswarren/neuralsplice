#!/usr/bin/env python3
"""G16: record the air-gapped egress receipt from a passing airgap report.

Reads the JSON report tools/airgap_smoke.py wrote in CI and, only when the
smoke passed, writes and prints the egress receipt: every step passed and
the kernel packet counter saw zero outbound attempts, so zero outbound
cloud network calls. The receipt names the run SHA of the workflow run it
belongs to; GitHub Actions attaches it to that run as an artifact.

Fail closed: an unreadable report, a failed or skipped step, an attempt the
counter did catch, a missing HF_HUB_OFFLINE=1 marker or an unusable run
identity exits 2 and writes no receipt, so a red run records nothing.
GITHUB_SHA, GITHUB_RUN_ID and GITHUB_RUN_NUMBER come from the Actions env.

usage:
  python tools/ci_g16_egress_receipt.py --report airgap-report.json \
      --out g16-egress-receipt.json

Exit status:
  0  the receipt is written and printed
  2  the report or the run identity cannot be verified; no receipt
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
RECEIPT = "neuralsplice/airgap-egress/v1"
SHA = re.compile(r"[0-9a-f]{40}\Z")

OK, UNVERIFIED = 0, 2


class Unusable(Exception):
    """The report or the run identity proves nothing; record nothing."""


def load_report(path: Path) -> dict[str, Any]:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise Unusable(f"cannot read the airgap report {path}: {error}") from error
    except ValueError as error:
        raise Unusable(f"the airgap report is not JSON: {error}") from error
    if not isinstance(report, dict):
        raise Unusable("the airgap report is not an object")
    for key in ("exit", "outbound_attempts", "hf_hub_offline", "steps"):
        if key not in report:
            raise Unusable(f"the airgap report has no {key!r}")
    if not isinstance(report["steps"], list) or not report["steps"]:
        raise Unusable("the airgap report lists no steps: nothing is proven")
    for row in report["steps"]:
        if not isinstance(row, dict) or not {"step", "verdict", "outbound"} <= row.keys():
            raise Unusable(f"malformed step row: {row!r}")
    return report


def check(report: dict[str, Any]) -> None:
    """Require a fully passing smoke that counted nothing leaving the machine."""
    if report["exit"] != 0:
        raise Unusable(f"the airgap smoke did not pass (exit {report['exit']})")
    if report["hf_hub_offline"] != "1":
        raise Unusable(f"HF_HUB_OFFLINE was {report['hf_hub_offline']!r}, not the documented '1'")
    if report["outbound_attempts"] != 0:
        raise Unusable(f"{report['outbound_attempts']} outbound attempt(s), not zero")
    for row in report["steps"]:
        if row["verdict"] != "PASS":
            raise Unusable(f"step {row['step']!r} is {row['verdict']}, not PASS")
        if row["outbound"]:
            raise Unusable(f"step {row['step']!r} counted: {row['outbound']}")


def run_identity() -> dict[str, str]:
    sha = os.environ.get("GITHUB_SHA", "")
    if not SHA.fullmatch(sha):
        raise Unusable(f"GITHUB_SHA is {sha!r}, not a commit SHA: the receipt would name no run")
    identity = {"run_sha": sha}
    for key, env in (("run_id", "GITHUB_RUN_ID"), ("run_number", "GITHUB_RUN_NUMBER")):
        value = os.environ.get(env, "")
        if not value.isascii() or not value.isdecimal() or int(value) < 1:
            raise Unusable(f"{env} is {value!r}, not a workflow run {key}")
        identity[key] = value
    return identity


def build(report: dict[str, Any], identity: dict[str, str]) -> dict[str, Any]:
    return {
        "goal": GOAL,
        "receipt": RECEIPT,
        "verdict": "pass",
        **identity,
        "outbound_cloud_calls": 0,
        "outbound_attempts": report["outbound_attempts"],
        "hf_hub_offline": report["hf_hub_offline"],
        "steps": [{"step": row["step"], "verdict": row["verdict"], "outbound": row["outbound"]}
                  for row in report["steps"]],
        "recorded_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Record the G16 air-gapped egress receipt from a passing airgap report.")
    parser.add_argument("--report", type=Path, default=Path("airgap-report.json"),
                        help="the report tools/airgap_smoke.py wrote")
    parser.add_argument("--out", type=Path, required=True, help="write the receipt here")
    args = parser.parse_args(argv)
    try:
        report = load_report(args.report)
        check(report)
        receipt = build(report, run_identity())
    except Unusable as why:
        print(f"no {GOAL} receipt: {why}", file=sys.stderr)
        return UNVERIFIED
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a", encoding="utf-8") as output:
            output.write(f"## {GOAL} air-gapped egress receipt\n\n"
                         f"Run SHA `{receipt['run_sha']}`: 0 outbound cloud network calls.\n\n"
                         f"```json\n{json.dumps(receipt, indent=2)}\n```\n")
    return OK


if __name__ == "__main__":
    sys.exit(main())
