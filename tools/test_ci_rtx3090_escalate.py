"""Escalation-path pins for the external RTX 3090 retest SLA.

A FAIL verdict on Wiktor's gist must open one tracking issue labelled
``rtx-3090-retest`` and ``priority:P0``, and a second run for that same
revision must not open another. Priority is assigned by the label, not by
a title prefix alone. A fix pull request does not count as the tracker.

The path under test is the real script, run as a subprocess against a local
stand-in for api.github.com. Verdict parsing is imported so a quoted or
fenced FAIL cannot be mistaken for a regression without a subprocess.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import pytest

import ci_rtx3090_escalate as escalate

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "ci_rtx3090_escalate.py"
WORKFLOW = ROOT / ".github" / "workflows" / "rtx-3090-retest-escalate.yaml"
DOC = ROOT / "docs" / "rtx3090-retest.md"
REPO = "joshuaswarren/neuralsplice"
REVISION = "a" * 40
LINK = f"https://gist.github.com/wjarka/{escalate.GIST_ID}/{REVISION}"
GIST_URL = f"https://gist.github.com/wjarka/{escalate.GIST_ID}"
COMMIT = "b7d047b624281971c2bc7dd6629eb21ea2e9bc8f"
GATES = f"""# RTX 3090 NeuralSplice retest

## Requested gates
| Check | Result | Evidence |
| --- | --- | --- |
| Compact long / short / streamed | PASS | No regressions |
| Default native | FAIL / incomplete | rejected 240K |
| Managed native | BLOCKED / incomplete | Host guard |

## Source and build
`git rev-parse HEAD`: `{COMMIT}`. Manual patches: `[]`.

| regression-launch-tests | 0 | logs |
"""


def issue(number: int, title: str = "retest", body: str | None = None, *,
          labels: tuple[str, ...] | list[str] = (), pr: bool = False) -> dict:
    row = {
        "number": number,
        "title": title,
        "state": "open",
        "body": body,
        "labels": [{"name": name} for name in labels],
        "html_url": f"https://github.com/{REPO}/issues/{number}",
    }
    if pr:
        row["pull_request"] = {"merged_at": None}
    return row


class Handler(BaseHTTPRequestHandler):
    gist_status: int = 200
    gist: dict = {}
    issues: list = []
    labels: dict = {}
    created: list = []
    label_creates: list = []
    label_adds: list = []
    gist_auth: list = []
    repo_auth: list = []
    fail_create: bool = False
    drop_labels: bool = False
    omit_next_link: bool = False
    gist_failures: int = 0
    gist_gets: list = []

    def log_message(self, *_args):
        pass

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b""
        return json.loads(raw.decode()) if raw else {}

    def _send(self, status: int, body, *, link: str = "") -> None:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        if link:
            self.send_header("Link", link)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _record_auth(self, path: str) -> None:
        header = self.headers.get("Authorization")
        if path.startswith("/gists/"):
            self.gist_auth.append(header)
        elif path.startswith("/repos/"):
            self.repo_auth.append(header)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        self._record_auth(path)
        if path == f"/gists/{escalate.GIST_ID}":
            self.gist_gets.append(self.headers.get("Authorization"))
            # Every request gets a fresh handler instance: the counter is
            # decremented on the class, not on the instance.
            if type(self).gist_failures > 0:
                type(self).gist_failures -= 1
                self._send(403, {"message": "rate limited"})
            else:
                self._send(self.gist_status, self.gist)
            return
        if path == f"/repos/{REPO}/issues":
            query = parse_qs(parsed.query)
            page = int(query.get("page", ["1"])[0])
            start = (page - 1) * 100
            chunk = self.issues[start:start + 100]
            link = ""
            if len(self.issues) > start + 100 and not self.omit_next_link:
                link = f'<{self.server.base}/repos/{REPO}/issues?page={page + 1}>; rel="next"'
            self._send(200, chunk, link=link)
            return
        prefix = f"/repos/{REPO}/labels/"
        if path.startswith(prefix):
            name = path[len(prefix):]
            if name in self.labels:
                self._send(200, {"name": name, "color": self.labels[name]})
            else:
                self._send(404, {"message": "Not Found"})
            return
        self._send(404, {"message": "Not Found"})

    def do_POST(self):
        path = unquote(urlparse(self.path).path)
        self._record_auth(path)
        payload = self._read_json()
        if path == f"/repos/{REPO}/labels":
            name = payload.get("name")
            self.label_creates.append(name)
            self.labels[name] = payload.get("color", "")
            self._send(201, {"name": name, "color": self.labels[name]})
            return
        if path == f"/repos/{REPO}/issues":
            if self.fail_create:
                self._send(500, {"message": "create failed"})
                return
            number = 1 + max((item["number"] for item in self.issues), default=0)
            labels = [] if self.drop_labels else list(payload.get("labels") or [])
            created = issue(number, title=payload["title"], body=payload["body"], labels=labels)
            self.issues.append(created)
            self.created.append(payload)
            self._send(201, created)
            return
        marker = "/labels"
        issue_prefix = f"/repos/{REPO}/issues/"
        if path.startswith(issue_prefix) and path.endswith(marker):
            number = int(path[len(issue_prefix):-len(marker)])
            names = list(payload.get("labels") or [])
            self.label_adds.append((number, names))
            for item in self.issues:
                if item["number"] == number:
                    have = {label["name"] for label in item["labels"]}
                    for name in names:
                        if name not in have:
                            item["labels"].append({"name": name})
                    self._send(200, item["labels"])
                    return
            self._send(404, {"message": "Not Found"})
            return
        self._send(404, {"message": "Not Found"})


@pytest.fixture()
def api():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.base = f"http://127.0.0.1:{server.server_address[1]}"
    Handler.gist_status = 200
    Handler.gist = {
        "id": escalate.GIST_ID,
        "owner": {"login": "wjarka"},
        "history": [{"version": REVISION}],
        "files": {escalate.REPORT_FILE: {"truncated": False, "content": GATES}},
    }
    Handler.issues = []
    Handler.labels = {"bug": "d73a4a", escalate.RETEST_LABEL: "0e8a16"}
    Handler.created = []
    Handler.label_creates = []
    Handler.label_adds = []
    Handler.gist_auth = []
    Handler.repo_auth = []
    Handler.fail_create = False
    Handler.drop_labels = False
    Handler.omit_next_link = False
    Handler.gist_failures = 0
    Handler.gist_gets = []
    Handler.base = server.base
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield Handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_rate_limited_gist_read_is_retried_once(api):
    """A burst-rate-limited anonymous read (403, run of 2027-01-01T03:22Z)
    is retried once after a backoff instead of failing the SLA job."""
    api.gist_failures = 1
    result = run(api, "--timeout", "2")
    assert result.returncode == 0, result.stderr
    assert "escalated: opened #1 at priority P0" in result.stdout
    assert len(api.gist_gets) == 2


def test_persistently_rate_limited_gist_read_fails_closed(api):
    api.gist_failures = 5
    result = run(api, "--timeout", "2")
    assert result.returncode == 2, result.stderr
    assert "403" in result.stderr
    assert api.created == []
    assert api.label_creates == []


def run(api, *extra: str, token: str | None = "test-token",
        report: Path | None = None) -> subprocess.CompletedProcess:
    environment = dict(os.environ)
    environment.pop("GITHUB_TOKEN", None)
    environment.pop("GH_TOKEN", None)
    if token is not None:
        environment["GITHUB_TOKEN"] = token
    command = [
        sys.executable, str(SCRIPT), "--api", api.base, "--repo", REPO,
        "--timeout", "5", *extra,
    ]
    if report is not None:
        command.extend(["--report", str(report)])
    return subprocess.run(
        command, capture_output=True, text=True, env=environment, check=False,
    )


@pytest.mark.parametrize("text,expected", [
    (GATES, "FAIL"),
    ("Overall: **FAIL**. Conditional checks skipped.", "FAIL"),
    ("Status: Regression detected on the short panel", "FAIL"),
    ("No regressions observed.\nRegression tests passed.", "PASS"),
    ("Regression: none", "PASS"),
    ("**Completed suite: FAIL — remaining gates below.**", "FAIL"),
    ("## Headline\n- **Launch failure:** startup exceeded 120 s.", "FAIL"),
    ("## Requested checks\n| Item | Result | Evidence |\n| Upgrade | **PASS** | previous FAIL |", "PASS"),
    ("Status: PASS\n> Overall: FAIL\n```\nRegression: old\n```\n## Failure logs\nFAIL", "PASS"),
    (GATES.replace("FAIL / incomplete", "PASS"), "PENDING"),
    ("No recognizable summary\n## Raw command output appendix\nPASS", "UNKNOWN"),
])
def test_verdict_ignores_logs_quotes_and_appendices(text, expected):
    assert escalate.verdict(text) == expected


def test_fail_opens_one_p0_tracker_and_a_second_run_does_not(api, tmp_path):
    """The escalation path: detect FAIL, open the tracker, assign P0, do not duplicate."""
    receipt_path = tmp_path / "escalation.json"
    first = run(api, report=receipt_path)
    assert first.returncode == 0, first.stderr
    assert f"escalated: opened #1 at priority P0 for {LINK}" in first.stdout
    assert "rejected 240K" not in first.stdout
    assert "FAIL / incomplete" not in first.stdout

    assert len(api.created) == 1
    created = api.created[0]
    assert created["title"] == (
        f"[P0] RTX 3090 external retest regression ({REVISION[:12]}) "
        f"at {COMMIT[:12]}: Default native"
    )
    assert created["labels"] == [escalate.RETEST_LABEL, escalate.PRIORITY_LABEL, escalate.BUG_LABEL]
    assert f"Regression-Id: {LINK}" in created["body"]
    assert "Priority: P0" in created["body"]
    assert "Failing case: Default native\n" in created["body"]
    assert f"Retested commit: {COMMIT}\n" in created["body"]
    assert "rejected 240K" not in created["body"]
    assert "FAIL / incomplete" not in created["body"]
    assert api.label_creates == [escalate.PRIORITY_LABEL]
    # The gist read stays anonymous even with a token in the environment:
    # the Actions GITHUB_TOKEN is an installation token and the gists API
    # answers it with 403 (run of 2027-01-01T04:15Z).
    assert api.gist_auth == [None]
    assert api.repo_auth
    assert all(header == "Bearer test-token" for header in api.repo_auth)

    receipt = json.loads(receipt_path.read_text())
    assert receipt["schema"] == escalate.SCHEMA
    assert receipt["verdict"] == "FAIL"
    assert receipt["permalink"] == LINK
    assert receipt["opened"] == 1
    assert receipt["priority"] == "P0"
    assert receipt["cases"] == ["Default native"]
    assert receipt["commit"] == COMMIT
    assert receipt["dry_run"] is False
    assert receipt["error"] is None

    second = run(api)
    assert second.returncode == 0, second.stderr
    assert f"tracked: #1 already covers {LINK}" in second.stdout
    assert len(api.created) == 1


def test_case_and_commit_come_from_the_real_report_shape(api):
    """The real report names the tested commit twice: rev-parse and the
    exact-upstream tree link. This gist has only the link."""
    api.gist["files"][escalate.REPORT_FILE]["content"] = (
        "# RTX 3090 NeuralSplice retest: `b7d047b6`, 2026-12-27\n"
        f"[Exact upstream source](https://github.com/joshuaswarren/neuralsplice/tree/{COMMIT})\n"
        "## Requested gates\n"
        "| Check | Result | Evidence |\n"
        "| --- | --- | --- |\n"
        "| Compact long / short / streamed | PASS | No regressions |\n"
        "| Default native: three starts and coding follow-up parity | FAIL / incomplete"
        " | rejected 240K |\n"
        "| Managed native 240K, zero 504 | BLOCKED / incomplete | Host guard |\n"
    )
    result = run(api)
    assert result.returncode == 0, result.stderr
    created = api.created[0]
    assert created["title"] == (
        f"[P0] RTX 3090 external retest regression ({REVISION[:12]}) "
        f"at {COMMIT[:12]}: Default native: three starts and coding follow-up parity"
    )
    assert ("Failing case: Default native: three starts and coding follow-up parity\n"
            in created["body"])
    assert f"Retested commit: {COMMIT}\n" in created["body"]
    assert "Blocked" not in created["body"]


def test_every_failing_case_is_named_and_pending_arms_are_not(api):
    api.gist["files"][escalate.REPORT_FILE]["content"] = (
        "## Requested gates\n"
        "| Check | Result | Evidence |\n"
        "| --- | --- | --- |\n"
        "| Default native | FAIL / incomplete | one |\n"
        "| Managed native | FAIL | two |\n"
        "| Short panel | BLOCKED / incomplete | three |\n"
        f"`git rev-parse HEAD`: `{COMMIT}`\n"
    )
    result = run(api)
    assert result.returncode == 0, result.stderr
    created = api.created[0]
    assert created["title"].endswith(": Default native +1 more")
    assert "Failing case: Default native\n" in created["body"]
    assert "Failing case: Managed native\n" in created["body"]
    assert "Short panel" not in created["body"]
    assert "Evidence" not in created["body"]


def test_case_names_are_sanitized_external_labels(api):
    api.gist["files"][escalate.REPORT_FILE]["content"] = (
        "## Requested gates\n"
        "| Check | Result | Evidence |\n"
        "| --- | --- | --- |\n"
        "| **Default [native](https://host.example/exfil)** `x` | FAIL | rejected 240K |\n"
        f"`git rev-parse HEAD`: `{COMMIT}`\n"
    )
    result = run(api)
    assert result.returncode == 0, result.stderr
    body = api.created[0]["body"]
    assert "Failing case: Default native (host.example/exfil) x\n" in body
    assert "**" not in body and "```" not in body
    # The only links in the issue are the gist revision permalink.
    urls = re.findall(r"https?://[^\s`]+", body)
    assert urls and all(url.startswith(GIST_URL) for url in urls)


def test_a_fail_without_a_commit_hash_files_nothing(api):
    """The tracker carries the commit hash or it does not open."""
    api.gist["files"][escalate.REPORT_FILE]["content"] = (
        "## Requested gates\n"
        "| Check | Result | Evidence |\n"
        "| --- | --- | --- |\n"
        "| Default native | FAIL / incomplete | rejected 240K |\n"
    )
    result = run(api)
    assert result.returncode == 2, result.stderr
    assert "commit" in result.stderr
    assert api.created == []
    assert api.label_creates == []


def test_detected_at_is_recorded_in_the_tracker_and_the_receipt(api, tmp_path):
    receipt_path = tmp_path / "escalation.json"
    detected = "d" * 40
    result = run(api, "--detected-at", detected, report=receipt_path)
    assert result.returncode == 0, result.stderr
    assert f"Detected at: {detected} " in api.created[0]["body"]
    receipt = json.loads(receipt_path.read_text())
    assert receipt["detected_at"] == detected


def test_detected_at_must_be_a_40_hex_commit(api):
    result = run(api, "--detected-at", "not-a-sha")
    assert result.returncode == 2, result.stderr
    assert api.created == []


def test_the_tracker_never_reads_as_its_own_regression_report():
    """ci_rtx3090_monitor needs one open fix PR per FAIL report it sees. If
    the tracker body itself parsed as a FAIL report, every fix PR would have
    to address the tracker too, so its lines are shaped to never parse as
    one - whatever the failing case names say."""
    import ci_rtx3090_monitor as monitor

    for cases in (["Default native"], ["Regression: short panel"],
                  ["Launch failure on start"], ["FAIL / incomplete"]):
        title = escalate.issue_title(LINK, cases, COMMIT)
        body = escalate.issue_body(LINK, cases, COMMIT, "d" * 40)
        assert monitor.repository_report(f"{title}\n{body}") is False, cases


def test_new_revision_opens_another_tracker(api):
    assert run(api).returncode == 0
    api.gist["history"].insert(0, {"version": "b" * 40})
    second = run(api)
    assert second.returncode == 0, second.stderr
    assert len(api.created) == 2
    assert "b" * 40 in api.created[1]["body"]
    assert "a" * 40 not in api.created[1]["body"]


def test_existing_tracker_gets_priority_and_is_not_duplicated(api):
    api.issues.append(issue(7, body=f"Reproduced on main.\n\nReport: {LINK}\n",
                            labels=[escalate.RETEST_LABEL]))
    result = run(api)
    assert result.returncode == 0, result.stderr
    assert f"assigned {escalate.PRIORITY_LABEL} to #7" in result.stdout
    assert api.created == []
    assert api.label_adds == [(7, [escalate.PRIORITY_LABEL])]
    assert api.label_creates == [escalate.PRIORITY_LABEL]
    assert _has_label(7, escalate.PRIORITY_LABEL)


def test_other_revision_does_not_cover_this_report(api):
    other = LINK[:-40] + ("c" * 40)
    api.issues.append(issue(
        8, body=f"Regression-Id: {other}",
        labels=[escalate.RETEST_LABEL, escalate.PRIORITY_LABEL],
    ))
    result = run(api)
    assert result.returncode == 0, result.stderr
    assert len(api.created) == 1
    assert LINK in api.created[0]["body"]
    assert other not in api.created[0]["body"]


def test_gist_url_without_the_revision_does_not_cover(api):
    api.issues.append(issue(
        4, body=f"see {GIST_URL}",
        labels=[escalate.RETEST_LABEL, escalate.PRIORITY_LABEL],
    ))
    result = run(api)
    assert result.returncode == 0, result.stderr
    assert len(api.created) == 1


def test_tracker_that_lost_its_labels_is_repaired_not_duplicated(api):
    api.issues.append(issue(5, body=f"Regression-Id: {LINK}\n"))
    result = run(api)
    assert result.returncode == 0, result.stderr
    assert api.created == []
    assert "tracked: #5 already covers" in result.stdout
    assert _has_label(5, escalate.RETEST_LABEL)
    assert _has_label(5, escalate.PRIORITY_LABEL)


def test_fix_pr_does_not_replace_the_tracker(api):
    api.issues.append(issue(
        9, body=f"Addresses {LINK}", pr=True,
        labels=[escalate.RETEST_LABEL, escalate.PRIORITY_LABEL],
    ))
    result = run(api)
    assert result.returncode == 0, result.stderr
    assert "escalated: opened #10 at priority P0" in result.stdout
    assert len(api.created) == 1
    assert api.label_adds == []


def test_pass_opens_nothing(api):
    api.gist["files"][escalate.REPORT_FILE]["content"] = "Overall: PASS"
    result = run(api)
    assert result.returncode == 0, result.stderr
    assert "clear: external retest is PASS" in result.stdout
    assert api.created == []
    assert api.label_creates == []
    assert api.label_adds == []


def test_pass_still_assigns_priority_to_an_open_retest_issue(api):
    api.gist["files"][escalate.REPORT_FILE]["content"] = "Overall: PASS"
    api.issues.append(issue(3, labels=[escalate.RETEST_LABEL, escalate.BUG_LABEL]))
    result = run(api)
    assert result.returncode == 0, result.stderr
    assert f"assigned {escalate.PRIORITY_LABEL} to #3" in result.stdout
    assert api.created == []
    assert _has_label(3, escalate.PRIORITY_LABEL)


def test_pending_does_not_open_a_tracker(api):
    api.gist["files"][escalate.REPORT_FILE]["content"] = GATES.replace("FAIL / incomplete", "PASS")
    result = run(api)
    assert result.returncode == 0, result.stderr
    assert "clear: external retest is PENDING" in result.stdout
    assert api.created == []


def test_quoted_and_fenced_fail_does_not_escalate(api):
    api.gist["files"][escalate.REPORT_FILE]["content"] = (
        "Status: PASS\n> Overall: FAIL\n```\nRegression: old\n```\n## Failure logs\nFAIL\n"
    )
    result = run(api)
    assert result.returncode == 0, result.stderr
    assert "clear: external retest is PASS" in result.stdout
    assert api.created == []


def test_create_failure_is_not_a_pass(api, tmp_path):
    api.fail_create = True
    receipt_path = tmp_path / "escalation.json"
    result = run(api, report=receipt_path)
    assert result.returncode == 1
    assert "Escalation failed:" in result.stderr
    assert api.created == []
    receipt = json.loads(receipt_path.read_text())
    assert receipt["opened"] is None
    assert receipt["verdict"] == "FAIL"
    assert receipt["error"]


def test_missing_token_does_not_pass_a_regression(api):
    result = run(api, token=None)
    assert result.returncode == 1
    assert api.created == []
    assert api.label_creates == []
    assert "GITHUB_TOKEN" in result.stderr


def test_dropped_labels_are_assigned_before_success(api):
    api.drop_labels = True
    result = run(api)
    assert result.returncode == 0, result.stderr
    assert "escalated: opened #1 at priority P0" in result.stdout
    added = {name for _number, names in api.label_adds for name in names}
    assert added == {escalate.RETEST_LABEL, escalate.PRIORITY_LABEL, escalate.BUG_LABEL}
    assert _has_label(1, escalate.PRIORITY_LABEL)
    assert _has_label(1, escalate.RETEST_LABEL)


def test_dry_run_prints_the_escalation_and_writes_nothing(api):
    result = run(api, "--dry-run", token=None)
    assert result.returncode == 0, result.stderr
    assert f"dry-run: would open a {escalate.PRIORITY_LABEL} tracker for {LINK}" in result.stdout
    assert api.created == []
    assert api.label_creates == []
    assert api.label_adds == []


@pytest.mark.parametrize("bad", ["owner", "truncated", "unknown", "http", "version", "shape"])
def test_unreadable_report_fails_closed_and_writes_nothing(api, bad):
    if bad == "owner":
        api.gist["owner"]["login"] = "other"
    elif bad == "truncated":
        api.gist["files"][escalate.REPORT_FILE]["truncated"] = True
    elif bad == "unknown":
        api.gist["files"][escalate.REPORT_FILE]["content"] = "unrecognized report"
    elif bad == "http":
        api.gist_status = 403
    elif bad == "version":
        api.gist["history"] = [{"version": "not-a-revision"}]
    else:
        api.gist = {"id": escalate.GIST_ID}
    result = run(api)
    assert result.returncode == 2, result.stderr
    assert api.created == []
    assert api.label_creates == []
    assert "Cannot verify RTX 3090 retest:" in result.stderr


def test_truncated_issue_list_does_not_open_a_duplicate(api):
    api.issues.extend(issue(number) for number in range(1, 101))
    api.omit_next_link = True
    result = run(api)
    assert result.returncode == 2, result.stderr
    assert api.created == []
    assert "truncated" in result.stderr


def test_tracker_on_the_next_page_is_seen(api):
    api.issues.extend(issue(number) for number in range(1, 101))
    api.issues.append(issue(
        101, body=f"Regression-Id: {LINK}",
        labels=[escalate.RETEST_LABEL, escalate.PRIORITY_LABEL],
    ))
    result = run(api)
    assert result.returncode == 0, result.stderr
    assert "tracked: #101 already covers" in result.stdout
    assert api.created == []


def test_workflow_files_the_issue_and_the_doc_assigns_p0():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")
    assert "issues: write" in workflow
    assert "pull-requests: write" not in workflow
    assert "contents: write" not in workflow
    assert "continue-on-error" not in workflow
    assert "pull_request" not in workflow
    assert 'cron: "7 */6 * * *"' in workflow
    assert "workflow_dispatch:" in workflow
    assert "default: false" in workflow
    assert "python3 tools/ci_rtx3090_escalate.py" in workflow
    assert '--repo "$GITHUB_REPOSITORY"' in workflow
    assert '--detected-at "$GITHUB_SHA"' in workflow
    assert "rtx-3090-retest-escalation.json" in workflow
    # The schedule must not be able to take the dry-run branch.
    assert 'github.event_name }}" = "workflow_dispatch"' in workflow
    assert escalate.PRIORITY_LABEL in doc
    assert escalate.GIST_ID in doc
    assert "rtx-3090-retest-escalate.yaml" in doc
    assert "Regression-Id" in doc
    assert "within 24 h" in doc
    assert "Retested commit" in doc
    assert "Failing case" in doc
    assert "Detected at" in doc


def _has_label(number: int, name: str) -> bool:
    for item in Handler.issues:
        if item["number"] == number:
            return any(label["name"] == name for label in item["labels"])
    return False
