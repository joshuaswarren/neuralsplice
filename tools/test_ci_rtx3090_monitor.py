"""Offline cases for Wiktor's report formats and the open-fix contract."""

import io
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

import ci_rtx3090_monitor as monitor

REVISION = "a" * 40
LINK = f"{monitor.GIST_URL}/{REVISION}"
GATES = """# RTX 3090 NeuralSplice retest

## Requested gates
| Check | Result | Evidence |
| --- | --- | --- |
| Compact long / short / streamed | PASS | No regressions |
| Default native | FAIL / incomplete | rejected 240K |
| Managed native | BLOCKED / incomplete | Host guard |

## Source and build
| regression-launch-tests | 0 | logs |
"""


def item(number, title="Example", body=None, *, author="user", pr=False, labelled=False):
    row = {"number": number, "state": "open", "title": title, "body": body,
           "user": {"login": author}, "labels": [{"name": "rtx-3090-retest"}] if labelled else []}
    if pr:
        row["pull_request"] = {"merged_at": None}
    return row


@pytest.fixture
def api(monkeypatch):
    gist = {"id": monitor.GIST, "owner": {"login": "wjarka"}, "history": [{"version": REVISION}],
            "files": {monitor.REPORT: {"truncated": False, "content": GATES}}}
    pages = [[]]
    created = []  # the P0 trackers the monitor POSTed, in order
    monkeypatch.setenv("GITHUB_TOKEN", "example-token")

    def fetch(request, timeout):
        assert 0 < timeout <= 30
        assert request.host == "api.github.com"
        if request.selector == f"/gists/{monitor.GIST}":
            # The gist read stays anonymous even with a token: the Actions
            # GITHUB_TOKEN is an installation token and the gists API answers
            # it with 403 (run of 2027-01-01T04:15Z).
            assert request.get_header("Authorization") is None
            data = gist
        elif request.selector == f"/repos/{monitor.REPO}/issues":
            # The P0 auto-create (G33) is a bare POST: no query string, token
            # required, and the report permalink must be in the body.
            assert request.get_method() == "POST"
            assert request.get_header("Authorization") == "Bearer example-token"
            body = json.loads(request.data)
            assert body["title"].startswith("P0: RTX 3090 retest regression detected")
            assert body["body"] and "rtx-3090-retest" in body["labels"]
            created.append(body)
            number = 900 + len(created)
            data = {"number": number,
                    "html_url": f"https://github.com/{monitor.REPO}/issues/{number}"}
        else:
            assert request.get_header("Authorization") == "Bearer example-token"
            prefix = f"/repos/{monitor.REPO}/issues?state=open&per_page=100&page="
            assert request.selector.startswith(prefix)
            data = pages[int(request.selector.removeprefix(prefix)) - 1]
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(monitor, "urlopen", fetch)
    return gist, pages, created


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
def test_verdict(text, expected):
    assert monitor.verdict(text) == expected


def test_uncovered_then_covered_then_new_revision(api, capsys):
    gist, pages, created = api
    assert monitor.main() == 1
    out = capsys.readouterr()
    assert f"Addresses {LINK}" in out.err
    assert "Created P0 issue:" in out.out, "an uncovered regression opens its P0 tracker"
    assert len(created) == 1
    pages[0].append(item(42, body=f"Addresses {LINK}", pr=True))
    assert monitor.main() == 0
    assert "open PR #42" in capsys.readouterr().out
    assert len(created) == 1, "a covered regression opens no tracker"
    gist["history"].insert(0, {"version": "b" * 40})
    assert monitor.main() == 1
    gist["files"][monitor.REPORT]["content"] = "Overall: PASS"
    assert monitor.main() == 0


def test_only_a_linked_fix_pr_counts(api):
    _, pages, _ = api
    pages[0].extend([
        item(1, f"Addresses {LINK}"),  # issue, not a PR
        item(2, "Fix RTX 3090", body=f"See {LINK}", pr=True, labelled=True),
        item(3, body=f"Fixes {monitor.GIST_URL}", pr=True),  # no revision
        item(4, body=f"> Addresses {LINK}\n```\nFixes {LINK}\n```", pr=True),
        item(5, body=f"See {LINK}"),  # unrelated reference to the report
        item(6, "Fixes #5", pr=True),
    ])
    assert monitor.main() == 1


def test_tracking_issue_and_paginated_fix(api):
    _, pages, _ = api
    pages[0] = [item(n) for n in range(1, 100)] + [item(100, body=LINK, labelled=True)]
    pages.append([item(101, "Fixes #1000", pr=True)])
    assert monitor.main() == 1
    pages[1][0]["title"] = "Fixes #100"
    assert monitor.main() == 0


def test_independent_reports_need_independent_coverage(api):
    gist, pages, _ = api
    gist["files"][monitor.REPORT]["content"] = "Status: PASS"
    pages[0] = [item(1, "RTX 3090 retest: FAIL"), item(2, "Regression: unrelated", author="wjarka")]
    assert monitor.main() == 0
    pages[0].extend([item(3, "[RTX 3090] Regression: parity", author="wjarka", pr=True),
                     item(4, "Regression: cache reuse", labelled=True),
                     item(5, body="Addresses #3", pr=True)])
    assert monitor.main() == 1
    pages[0].append(item(6, body="Addresses #4", pr=True))
    assert monitor.main() == 0


@pytest.mark.parametrize("bad", ["owner", "truncated", "unknown", "closed", "merged", "shape"])
def test_invalid_or_incomplete_answers_fail_closed(api, bad):
    gist, pages, created = api
    pr = item(9, f"Addresses {LINK}", pr=True)
    pages[0].append(pr)
    if bad == "owner":
        gist["owner"]["login"] = "other"
    elif bad == "truncated":
        gist["files"][monitor.REPORT]["truncated"] = True
    elif bad == "unknown":
        gist["files"][monitor.REPORT]["content"] = "unrecognized report"
    elif bad == "closed":
        pr["state"] = "closed"
    elif bad == "merged":
        pr["pull_request"]["merged_at"] = "2026-12-27T23:00:00Z"
    else:
        pages[0] = {}
    assert monitor.main() == 2
    assert created == [], "a fail-closed poll opens no tracker"


def test_rate_limit_is_not_a_pass(monkeypatch, capsys):
    monkeypatch.setattr(monitor.time, "sleep", lambda seconds: None)

    def unavailable(request, timeout):
        raise HTTPError(request.full_url, 403, "rate limited", {}, None)

    monkeypatch.setattr(monitor, "urlopen", unavailable)
    assert monitor.main() == 2
    assert "403" in capsys.readouterr().err


def test_rate_limited_gist_read_is_retried_once(api, monkeypatch):
    """One 403 is the shared-runner burst (run of 2027-01-01T03:22Z): retry
    after the backoff instead of failing the poll."""
    gist, _pages, _created = api
    gist["files"][monitor.REPORT]["content"] = "Overall: PASS"
    state = {"blocked": True, "slept": None}
    monkeypatch.setattr(monitor.time, "sleep", lambda seconds: state.update(slept=seconds))
    real = monitor.urlopen

    def flaky(request, timeout):
        if state["blocked"]:
            state["blocked"] = False
            raise HTTPError(request.full_url, 403, "rate limited", {}, None)
        return real(request, timeout)

    monkeypatch.setattr(monitor, "urlopen", flaky)
    assert monitor.main() == 0
    assert state["slept"] == monitor.GIST_RETRY_SECONDS


def test_server_error_is_not_retried_as_a_rate_limit(monkeypatch, capsys):
    monkeypatch.setattr(monitor.time, "sleep", lambda seconds: None)

    def unavailable(request, timeout):
        raise HTTPError(request.full_url, 500, "boom", {}, None)

    monkeypatch.setattr(monitor, "urlopen", unavailable)
    assert monitor.main() == 2
    assert "500" in capsys.readouterr().err


def test_scheduled_workflow_propagates_the_result():
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/rtx-3090-retest-monitor.yaml"
    text = workflow.read_text()
    assert 'schedule:\n    - cron: "37 */6 * * *"' in text
    assert "workflow_dispatch:" in text
    assert "run: python3 tools/ci_rtx3090_monitor.py\n" in text
    assert "continue-on-error" not in text
    # The P0 auto-create (G33) needs exactly issues: write; nothing broader.
    assert "  issues: write\n" in text
    for broad in ("contents: write", "pull-requests: write", "workflows: write", "packages: write"):
        assert broad not in text
