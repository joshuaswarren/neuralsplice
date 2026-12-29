#!/usr/bin/env python3
"""Local runner for the RTX 3090 external retest suite.

.github/workflows/rtx-3090-retest.yaml is the suite; CI runs it on every push
to main, on every pull request and on a schedule. This runs the same jobs
here and writes one structured receipt per check.

The suite is read and run from the current main HEAD (origin/main right now,
fetched into the local object store), never from the checkout the command
runs in: a stale branch or a modified working tree can neither pass nor fail
the retest. The checkout may be on any branch.

Anything that is not a proven pass fails closed (exit 2): an unreachable
remote, a job the workflow has and this runner cannot run, a child that
crashes or times out, a workflow without jobs.

Receipt (schema rtx3090-retest-local/1), printed to stdout and written to
--out when given:

  {"schema": ..., "repo": ..., "label": ..., "head": <main sha>,
   "started": <UTC>, "status": "pass" | "fail" | "error", "error": null | str,
   "checks": [{"job": ..., "status": ..., "exit_code": ..., "seconds": ...,
               "verdict": <the job's own report> | null, "stdout": ...,
               "stderr": ..., "error": null | str}]}

Exit codes: 0 every check passed; 1 at least one failed; 2 nothing proven.

usage:
  python3 tools/rtx3090_retest_local.py
  python3 tools/rtx3090_retest_local.py --out receipts/rtx-3090-retest-local.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from ci_rtx3090_retest import DEFAULT_LABEL, DEFAULT_REPO

WORKFLOW = ".github/workflows/rtx-3090-retest.yaml"
SCHEMA = "rtx3090-retest-local/1"
JOB_TIMEOUT_S = 600.0  # the workflow's timeout-minutes: 10
CHECK_EXIT = {0: "pass", 1: "fail"}  # any other child exit is an error
EXIT = {"pass": 0, "fail": 1, "error": 2}


def gate_args(a: argparse.Namespace, report: Path) -> list[str]:
    settle = ["--settle", str(a.settle)] if a.settle is not None else []
    api = ["--api", a.api] if a.api else []
    return ["--repo", a.repo, "--label", a.label, *settle, *api, "--report", str(report)]


# One local implementation per workflow job: (the script the job runs, its
# argv builder). A job the workflow has and this table lacks is an error.
CHECKS = {"no-open-retest": ("tools/ci_rtx3090_retest.py", gate_args)}


def git(repo: Path, *args: str) -> bytes:
    try:
        proc = subprocess.run(["git", "-C", str(repo), *args],
                              capture_output=True, check=False)
    except OSError as exc:
        raise RuntimeError(f"git {' '.join(args)}: {exc}") from exc
    if proc.returncode != 0:
        detail = proc.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)}: {detail}")
    return proc.stdout


def main_head(repo: Path) -> str:
    """origin/main as it is right now, with its objects fetched locally."""
    listed = git(repo, "ls-remote", "--exit-code", "origin", "refs/heads/main")
    git(repo, "fetch", "--quiet", "origin", "main")
    return listed.split()[0].decode()


def workflow_jobs(text: str) -> list[str]:
    """Job ids of the workflow's `jobs:` block, in file order."""
    block = re.search(r"^jobs:\n((?:[ \t]+.*\n|\n)*)", text, re.MULTILINE)
    return re.findall(r"^  ([\w-]+):[ \t]*$", block[1] if block else "", re.MULTILINE)


def run_job(job: str, head: str, workflow: str, a: argparse.Namespace,
            tree: Path) -> dict:
    started = time.monotonic()
    row = {"job": job, "status": "error", "exit_code": None, "seconds": None,
           "verdict": None, "stdout": "", "stderr": "", "error": None}

    def refuse(error: str) -> dict:
        row.update(status="error", error=error)
        return row

    if job not in CHECKS:
        return refuse("no local implementation for this workflow job")
    script, argv = CHECKS[job]
    if script not in workflow:
        return refuse(f"the workflow no longer runs {script} for this job")
    try:
        source = git(a.repo_dir, "show", f"{head}:{script}")
    except RuntimeError as exc:
        return refuse(str(exc))
    path = tree / script
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(source)
    report = tree / f"{job}.report.json"
    try:
        proc = subprocess.run([sys.executable, str(path), *argv(a, report)], cwd=tree,
                              capture_output=True, text=True, timeout=JOB_TIMEOUT_S,
                              check=False)
    except subprocess.TimeoutExpired:
        return refuse(f"{script} exceeded {JOB_TIMEOUT_S:.0f}s")
    except OSError as exc:
        return refuse(f"{script}: {exc}")
    row.update(exit_code=proc.returncode, status=CHECK_EXIT.get(proc.returncode, "error"),
               stdout=proc.stdout, stderr=proc.stderr)
    if report.exists():
        try:
            row["verdict"] = json.loads(report.read_text(encoding="utf-8"))
        except ValueError as exc:
            return refuse(f"unparseable {report.name}: {exc}")
    row["seconds"] = round(time.monotonic() - started, 3)
    return row


def summarize(statuses: list[str]) -> str:
    """A proven failure does not depend on the other checks; nothing else is a pass."""
    if "fail" in statuses:
        return "fail"
    return "pass" if statuses and set(statuses) == {"pass"} else "error"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the RTX 3090 external retest suite locally from the current main HEAD.")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--label", default=DEFAULT_LABEL)
    parser.add_argument("--api", help="the gate's API base URL instead of GitHub's")
    parser.add_argument("--settle", type=float,
                        help="seconds before the gate re-checks a clean answer "
                             "(default: the gate's own)")
    parser.add_argument("--out", type=Path, help="also write the receipt to this path")
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1],
                        help="checkout whose origin/main is the main HEAD to run")
    a = parser.parse_args(argv)

    receipt = {"schema": SCHEMA, "repo": a.repo, "label": a.label, "head": None,
               "started": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "status": "error", "checks": [], "error": None}
    try:
        head = receipt["head"] = main_head(a.repo_dir)
        workflow = git(a.repo_dir, "show", f"{head}:{WORKFLOW}").decode("utf-8")
        jobs = workflow_jobs(workflow)
        if not jobs:
            raise RuntimeError(f"{WORKFLOW} at {head} defines no jobs")
        with tempfile.TemporaryDirectory(prefix="rtx3090-retest-") as tmp:
            tree = Path(tmp)
            for job in jobs:
                print(f"running {job} at {head[:12]}", file=sys.stderr)
                receipt["checks"].append(run_job(job, head, workflow, a, tree))
            receipt["status"] = summarize([row["status"] for row in receipt["checks"]])
    # A receipt and exit 2, never a bare traceback that reads as a "fail".
    except Exception as exc:  # noqa: BLE001
        receipt["status"] = "error"
        receipt["error"] = str(exc) or repr(exc)

    for row in receipt["checks"]:
        print(f"{row['job']}: {row['status']}" + (f" - {row['error']}" if row["error"] else ""),
              file=sys.stderr)
    text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    print(f"rtx-3090-retest local: {receipt['status'].upper()}"
          + (f": {receipt['error']}" if receipt["error"] else ""), file=sys.stderr)
    return EXIT[receipt["status"]]


if __name__ == "__main__":
    sys.exit(main())
