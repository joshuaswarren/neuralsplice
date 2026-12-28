"""Contract pins for the RTX 3090 external-retest gate (tools/ci_rtx3090_retest.py).

The gate must fail whenever an open issue or pull request carries
`rtx-3090-retest`, and it must never go green by accident: an unreachable
API, a rate limit, a search that admits it did not finish, or a payload
that answers a different question than the one asked all have to fail the
job (exit 2), not pass it.

Every case runs the real script as a subprocess against a local HTTP
server, so the exit-code contract is exercised end to end.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar
from urllib.parse import parse_qs, urlparse

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "tools" / "ci_rtx3090_retest.py"
WORKFLOW = ROOT / ".github" / "workflows" / "rtx-3090-retest.yaml"
LABEL = "rtx-3090-retest"
REPO = "joshuaswarren/neuralsplice"


def issue(number: int, *, title: str = "retest", state: str = "open",
          labels=(LABEL,), pr: bool = False) -> dict:
    row = {
        "number": number,
        "title": title,
        "state": state,
        "labels": [{"name": name} for name in labels],
        "html_url": f"https://github.com/{REPO}/issues/{number}",
    }
    if pr:
        row["pull_request"] = {"url": f"https://api.github.com/repos/{REPO}/pulls/{number}"}
    return row


class Handler(BaseHTTPRequestHandler):
    routes: ClassVar[dict] = {}
    details: ClassVar[dict] = {}  # number -> (status, body) for /issues/<n>

    def log_message(self, *args):  # keep pytest output clean
        pass

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        prefix = f"/repos/{REPO}/issues/"
        route = self.routes.get(path)
        if route is None and path.startswith(prefix) and path[len(prefix):].isdigit():
            # The authoritative per-item endpoint: 404 unless a test says otherwise.
            route = self.details.get(int(path[len(prefix):]), (404, {"message": "Not Found"}))
        if route is None:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"message": "Not Found"}')
            return
        if callable(route):
            status, body = route(query)
        else:
            status, body = route
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture()
def api():
    """A local stand-in for api.github.com; `api.routes` decides every answer."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Handler.routes = {
        f"/repos/{REPO}/issues": (200, []),
        "/search/issues": (200, {"total_count": 0, "incomplete_results": False, "items": []}),
    }
    Handler.details = {}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    Handler.base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield Handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def run(api, *extra: str, env: dict | None = None,
        settle: float = 0.0) -> subprocess.CompletedProcess:
    environment = dict(os.environ)
    environment.pop("GITHUB_TOKEN", None)
    environment.pop("GH_TOKEN", None)
    environment.update(env or {})
    # --settle 0 keeps these cases fast; the settle behaviour has its own tests.
    return subprocess.run(
        [sys.executable, str(GATE), "--api", api.base, "--repo", REPO,
         "--label", LABEL, "--settle", str(settle), *extra],
        capture_output=True, text=True, env=environment, check=False)


def test_no_open_retest_work_passes(api):
    result = run(api)
    assert result.returncode == 0, result.stderr
    assert "PASS" in result.stdout


def test_open_issue_fails(api):
    api.routes[f"/repos/{REPO}/issues"] = (200, [issue(11)])
    result = run(api)
    assert result.returncode == 1
    assert "#11" in result.stderr


def test_open_pull_request_fails(api):
    api.routes[f"/repos/{REPO}/issues"] = (200, [issue(12, pr=True)])
    result = run(api)
    assert result.returncode == 1
    assert "pull request #12" in result.stderr


def test_search_only_hit_confirmed_by_the_item_endpoint_fails(api):
    """A search lead the authoritative endpoint confirms still fails the gate."""
    api.routes["/search/issues"] = (
        200, {"total_count": 1, "incomplete_results": False, "items": [issue(13)]})
    api.details[13] = (200, issue(13))
    result = run(api)
    assert result.returncode == 1
    assert "#13" in result.stderr


def test_search_row_for_a_deleted_item_passes(api):
    """Observed live: the index keeps answering for an issue that was deleted."""
    api.routes["/search/issues"] = (
        200, {"total_count": 1, "incomplete_results": False, "items": [issue(19)]})
    api.details[19] = (404, {"message": "Not Found"})
    result = run(api)
    assert result.returncode == 0, result.stderr
    assert "PASS" in result.stdout


def test_search_row_the_item_endpoint_shows_closed_passes(api):
    api.routes["/search/issues"] = (
        200, {"total_count": 1, "incomplete_results": False, "items": [issue(20)]})
    api.details[20] = (200, issue(20, state="closed"))
    assert run(api).returncode == 0


def test_search_row_the_item_endpoint_shows_unlabelled_passes(api):
    api.routes["/search/issues"] = (
        200, {"total_count": 1, "incomplete_results": False, "items": [issue(21)]})
    api.details[21] = (200, issue(21, labels=("bug",)))
    assert run(api).returncode == 0


def test_search_row_the_item_endpoint_cannot_confirm_fails_closed(api):
    """Only a stale row is excused; an unreadable answer is not."""
    api.routes["/search/issues"] = (
        200, {"total_count": 1, "incomplete_results": False, "items": [issue(22)]})
    api.details[22] = (200, {"number": 22, "title": "retest"})
    assert run(api).returncode == 2


def test_search_row_the_item_endpoint_answers_about_another_item_fails_closed(api):
    api.routes["/search/issues"] = (
        200, {"total_count": 1, "incomplete_results": False, "items": [issue(23)]})
    api.details[23] = (200, issue(99))
    assert run(api).returncode == 2


def test_item_seen_by_both_sources_is_reported_once(api):
    api.routes[f"/repos/{REPO}/issues"] = (200, [issue(14)])
    api.routes["/search/issues"] = (
        200, {"total_count": 1, "incomplete_results": False, "items": [issue(14)]})
    result = run(api)
    assert result.returncode == 1
    assert result.stderr.count("#14") == 1


def test_incomplete_search_fails_closed(api):
    """A search that admits it did not finish proves nothing: never green."""
    api.routes["/search/issues"] = (
        200, {"total_count": 0, "incomplete_results": True, "items": []})
    result = run(api)
    assert result.returncode == 2
    assert "incomplete" in result.stderr


def test_missing_incomplete_results_field_fails_closed(api):
    api.routes["/search/issues"] = (200, {"total_count": 0, "items": []})
    assert run(api).returncode == 2


@pytest.mark.parametrize("status", [401, 403, 404, 429, 500, 502])
def test_http_errors_fail_closed(api, status):
    api.routes[f"/repos/{REPO}/issues"] = (status, {"message": "nope"})
    result = run(api)
    assert result.returncode == 2
    assert "cannot prove" in result.stderr


def test_unreachable_api_fails_closed(api):
    api.base = "http://127.0.0.1:1"
    assert run(api).returncode == 2


def test_unparseable_json_fails_closed(api):
    api.routes[f"/repos/{REPO}/issues"] = (200, b"<html>rate limited</html>")
    result = run(api)
    assert result.returncode == 2
    assert "unparseable" in result.stderr


def test_wrong_shape_fails_closed(api):
    api.routes[f"/repos/{REPO}/issues"] = (200, {"items": []})
    assert run(api).returncode == 2


def test_search_count_disagreeing_with_items_fails_closed(api):
    api.routes["/search/issues"] = (
        200, {"total_count": 0, "incomplete_results": False, "items": [issue(15)]})
    assert run(api).returncode == 2


def test_item_without_the_label_fails_closed(api):
    api.routes[f"/repos/{REPO}/issues"] = (200, [issue(16, labels=("bug",))])
    result = run(api)
    assert result.returncode == 2
    assert "without the 'rtx-3090-retest' label" in result.stderr


def test_closed_item_fails_closed(api):
    api.routes[f"/repos/{REPO}/issues"] = (200, [issue(17, state="closed")])
    assert run(api).returncode == 2


def test_token_is_never_echoed(api):
    api.routes[f"/repos/{REPO}/issues"] = (401, {"message": "Bad credentials"})
    result = run(api, env={"GITHUB_TOKEN": "s3cr3t-token-value"})
    assert result.returncode == 2
    assert "s3cr3t-token-value" not in result.stdout + result.stderr


def test_query_asks_for_open_labelled_work(api):
    """Both sources must filter on the label and on open state."""
    seen: list[dict] = []

    def record(path):
        def handler(query):
            seen.append((path, query))
            if path.startswith("/search/"):
                return 200, {"total_count": 0, "incomplete_results": False, "items": []}
            return 200, []
        return handler

    api.routes[f"/repos/{REPO}/issues"] = record(f"/repos/{REPO}/issues")
    api.routes["/search/issues"] = record("/search/issues")
    assert run(api).returncode == 0
    list_query = dict(seen[0][1])
    search_query = dict(seen[1][1])
    assert list_query["labels"] == [LABEL]
    assert list_query["state"] == ["open"]
    q = search_query["q"][0]
    assert f"repo:{REPO}" in q and f"label:{LABEL}" in q and "state:open" in q


def test_hit_that_only_shows_up_on_the_settle_recheck_fails(api):
    """A label applied moments ago is invisible; the clean answer is re-checked."""
    calls = {"n": 0}

    def list_route(query):
        calls["n"] += 1
        return 200, [] if calls["n"] == 1 else [issue(24)]

    api.routes[f"/repos/{REPO}/issues"] = list_route
    result = run(api, settle=0.2)
    assert result.returncode == 1
    assert "#24" in result.stderr
    assert calls["n"] == 2


def test_clean_answer_that_stays_clean_passes_after_the_recheck(api):
    result = run(api, settle=0.1)
    assert result.returncode == 0, result.stderr


def test_settle_defaults_to_a_real_delay():
    """The workflow relies on the default; a zero default would skip the recheck."""
    text = subprocess.run([sys.executable, str(GATE), "--help"],
                          capture_output=True, text=True, check=False).stdout
    assert "--settle" in text
    source = GATE.read_text(encoding="utf-8")
    assert 'default=15.0' in source


def test_report_records_the_verdict(api, tmp_path):
    report = tmp_path / "report.json"
    api.routes[f"/repos/{REPO}/issues"] = (200, [issue(18)])
    result = run(api, "--report", str(report))
    assert result.returncode == 1
    payload = json.loads(report.read_text())
    assert payload["status"] == "fail"
    assert payload["open"][0]["number"] == 18


def test_workflow_runs_the_gate_on_the_pinned_label():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "tools/ci_rtx3090_retest.py" in text
    assert LABEL in text
    # The gate must not be able to report success without checking.
    assert "continue-on-error" not in text
