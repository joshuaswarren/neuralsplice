#!/usr/bin/env python3
"""Open a P0 tracker when Wiktor's external RTX 3090 retest reports a failure.

The open-work gate (tools/ci_rtx3090_retest.py) only sees issues that already
exist. An update that lives only in the external gist would otherwise wait on
someone noticing it, which is how the 24 h filing SLA in
docs/rtx3090-retest.md gets missed. This job is that filing step.

It reads the latest revision of
https://gist.github.com/wjarka/2b59912554fb0513dc6a6a2a01677413
(file neuralsplice-256k-report.md). Verdicts come from the summary sections,
not from quoted reports, fenced logs or an appendix. A truncated file, an
unexpected owner, an unrecognized verdict or an unread issue list fails
closed and files nothing.

On FAIL, if no open issue already tracks that revision permalink, it opens
one titled ``[P0] RTX 3090 external retest regression``, labelled
``rtx-3090-retest``, ``priority:P0`` and ``bug``. The body is generated
here: the ``Regression-Id`` permalink, the priority, and the closure steps.
External Markdown is never copied into the issue or the log.

An open ``rtx-3090-retest`` issue that lacks ``priority:P0`` gets that label
added, whether or not this revision is a new failure. A fix pull request is
not a tracker: the merge does not close the retest, so a PR that mentions
the permalink does not suppress the issue.

Idempotent: a second run for the same revision does not open a second issue.
PASS and PENDING open nothing.

Exit codes:
  0  no regression, or every detected regression is tracked at P0
     (including an issue this run just opened or labelled)
  1  a regression was detected and the tracker was not opened, or priority
     was not assigned
  2  the report or the open-issue list could not be proved; nothing written

``GITHUB_TOKEN`` is sent only to ``/repos/`` calls. The public gist is read
anonymously. ``--dry-run`` prints the writes and performs none.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_REPO = "joshuaswarren/neuralsplice"
DEFAULT_API = "https://api.github.com"
GIST_ID = "2b59912554fb0513dc6a6a2a01677413"
AUTHOR = "wjarka"
REPORT_FILE = "neuralsplice-256k-report.md"
RETEST_LABEL = "rtx-3090-retest"
PRIORITY_LABEL = "priority:P0"
BUG_LABEL = "bug"
SCHEMA = "rtx3090-retest-escalate/1"
PER_PAGE = 100
MAX_PAGES = 10
MAX_BODY = 2_000_000
TIMEOUT = 20.0

# Created only when missing. Existing labels are not recolored.
LABELS = {
    PRIORITY_LABEL: (
        "b60205",
        "External RTX 3090 retest regression. Blocks the retest gate until closure.",
    ),
    RETEST_LABEL: (
        "0e8a16",
        "Open external RTX 3090 retest work; CI fails while anything open carries this label.",
    ),
    BUG_LABEL: ("d73a4a", "Something isn't working"),
}

_SECTIONS = {"", "headline", "summary", "requested gates", "requested checks", "results"}
_PREFIX = re.compile(
    r"^(overall|completed suite|status|verdict|result|retest)\s*:\s*"
)
_PASS = re.compile(
    r"(no regressions?|regressions?:\s*(none|fixed|resolved)|all checks passed)\b"
)
_FAIL = re.compile(
    r"(fail(?:ed)?|launch failure)\b|regression(?:[.:]|$| (in|reported|detected)\b)"
)
_PENDING = re.compile(r"(blocked|incomplete|pending|skip(?:ped)?)\b")
_PASS_WORD = re.compile(r"pass(?:ed)?\b")
_TABLE_SKIP = re.compile(r":?-+:?|result|status|verdict")
_REVISION = re.compile(r"[0-9a-f]{40}")
_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_GIST = re.compile(r"[0-9a-f]{32}")
_AUTHOR = re.compile(r"[A-Za-z0-9-]+\Z")
_FILENAME = re.compile(r"[A-Za-z0-9._-]+\Z")


class ReadError(Exception):
    """The report or the issue list cannot be proved. File nothing."""


class WriteError(Exception):
    """A detected regression was not tracked at P0."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ARG002
        return None


def _token() -> str | None:
    return os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or None


def _call(method: str, url: str, timeout: float, payload: dict | None) -> tuple[int, Any, str]:
    """One GitHub API call. The gist is anonymous; repo calls send the token."""
    path = urllib.parse.urlparse(url).path
    request = urllib.request.Request(url, method=method)
    request.add_header("Accept", "application/vnd.github+json")
    request.add_header("X-GitHub-Api-Version", "2022-11-28")
    request.add_header("User-Agent", "neuralsplice-rtx-3090-escalate")
    token = _token()
    if token and path.startswith("/repos/"):
        request.add_header("Authorization", f"Bearer {token}")
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        request.add_header("Content-Type", "application/json")
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, data=data, timeout=timeout) as response:
            status = response.status
            link = response.headers.get("Link", "")
            body = response.read(MAX_BODY + 1)
    except urllib.error.HTTPError as exc:
        status = exc.code
        link = exc.headers.get("Link", "") if exc.headers else ""
        try:
            body = exc.read(MAX_BODY + 1)
        except (OSError, ValueError):
            body = b""
    except urllib.error.URLError as exc:
        raise ReadError(f"cannot reach {path}: {exc.reason}") from None
    except TimeoutError:
        raise ReadError(f"timed out after {timeout}s reading {path}") from None
    if len(body) > MAX_BODY:
        raise ReadError(f"response from {path} exceeds {MAX_BODY} bytes")
    if 300 <= status < 400:
        raise ReadError(f"HTTP {status} redirect from {path} was not followed")
    if not body:
        return status, None, link
    try:
        return status, json.loads(body.decode("utf-8")), link
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReadError(f"unparseable JSON from {path}: {exc}") from None


def _next_link(link: str) -> str | None:
    for part in link.split(","):
        section = part.split(";")
        if len(section) < 2:
            continue
        url = section[0].strip()
        if 'rel="next"' in ";".join(section[1:]) and url.startswith("<") and url.endswith(">"):
            return url[1:-1]
    return None


def prose(markdown: str):
    """Skip quoted reports and fenced logs. Those are not the verdict."""
    fenced = False
    for line in markdown.splitlines():
        line = line.strip()
        if line.startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if fenced or line.startswith(">"):
            continue
        yield line.removeprefix("- ")


def verdict(markdown: str) -> str:
    """FAIL, PASS, PENDING or UNKNOWN from the summary, not from an appendix.

    The first explicit failure wins. PENDING is a blocked or incomplete arm
    with no failure. UNKNOWN means the report shape changed: do not guess.
    """
    results: set[str] = set()
    section = ""
    for line in prose(markdown):
        line = line.replace("*", "").replace("`", "").lower()
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        if section not in _SECTIONS:
            continue
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if len(cells) < 2 or _TABLE_SKIP.fullmatch(cells[1]):
                continue
            result = cells[1]
        else:
            result = _PREFIX.sub("", line)
        if _PASS.match(result):
            results.add("PASS")
        elif _FAIL.match(result):
            return "FAIL"
        elif _PASS_WORD.match(result):
            results.add("PASS")
        elif _PENDING.match(result):
            results.add("PENDING")
        elif result != line:
            results.add("UNKNOWN")
    if not results or "UNKNOWN" in results:
        return "UNKNOWN"
    return "PENDING" if "PENDING" in results else "PASS"


def label_names(raw: Any) -> set[str]:
    labels = raw.get("labels") if isinstance(raw, dict) else None
    if not isinstance(labels, list):
        raise ReadError("issue has no label list")
    names: set[str] = set()
    for entry in labels:
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            names.add(entry["name"])
        elif isinstance(entry, str):
            names.add(entry)
        else:
            raise ReadError("issue label is not a name")
    return names


def _has(names: set[str], label: str) -> bool:
    folded = label.casefold()
    return any(name.casefold() == folded for name in names)


def latest_report(api: str, gist_id: str, author: str, report_file: str,
                  timeout: float) -> tuple[str, str]:
    status, payload, _link = _call("GET", f"{api}/gists/{gist_id}", timeout, None)
    if status != 200 or not isinstance(payload, dict):
        raise ReadError(f"HTTP {status} reading gist {gist_id}")
    owner = payload.get("owner") if isinstance(payload.get("owner"), dict) else {}
    login = owner.get("login")
    if payload.get("id") != gist_id or not isinstance(login, str) or login.lower() != author.lower():
        raise ReadError("unexpected gist or owner")
    history = payload.get("history")
    if not isinstance(history, list) or not history or not isinstance(history[0], dict):
        raise ReadError("gist has no revision history")
    version = history[0].get("version")
    if not isinstance(version, str) or not _REVISION.fullmatch(version):
        raise ReadError("invalid gist revision")
    files = payload.get("files")
    if not isinstance(files, dict) or not isinstance(files.get(report_file), dict):
        raise ReadError(f"gist has no {report_file}")
    report = files[report_file]
    if report.get("truncated") is not False:
        raise ReadError("truncated retest report")
    content = report.get("content")
    if not isinstance(content, str):
        raise ReadError("retest report has no content")
    return f"https://gist.github.com/{author}/{gist_id}/{version}", content


def list_open(api: str, repo: str, timeout: float) -> list[dict]:
    """Open issues and pull requests. A short page ends the list; a full page
    without a next link is truncated and is not a proof that nothing is open.
    """
    items: list[dict] = []
    page = 1
    while page <= MAX_PAGES:
        url = (
            f"{api}/repos/{repo}/issues?state=open&per_page={PER_PAGE}&page={page}"
        )
        status, payload, link = _call("GET", url, timeout, None)
        if status != 200 or not isinstance(payload, list):
            raise ReadError(f"HTTP {status} listing open issues")
        for raw in payload:
            if not isinstance(raw, dict):
                raise ReadError("open issue is not a JSON object")
            number = raw.get("number")
            if type(number) is not int:
                raise ReadError("open issue has no integer number")
            if raw.get("state") != "open":
                raise ReadError(f"#{number} came back state={raw.get('state')!r}, not open")
            label_names(raw)  # refuse a row whose labels we cannot read
            items.append(raw)
        if len(payload) < PER_PAGE:
            return items
        if _next_link(link) is None:
            raise ReadError("open issue list truncated: full page without a next link")
        page += 1
    raise ReadError(f"open issue list truncated after {MAX_PAGES} pages")


def tracks(item: dict, permalink: str) -> bool:
    """An open issue (never a pull request) that names this exact revision."""
    if "pull_request" in item:
        return False
    body = item.get("body") or ""
    if not isinstance(body, str):
        raise ReadError(f"#{item['number']} body is not text")
    if any(line.strip() == f"Regression-Id: {permalink}" for line in body.splitlines()):
        return True
    names = label_names(item)
    if not _has(names, RETEST_LABEL):
        return False
    return re.search(
        rf"(?<![0-9A-Fa-f]){re.escape(permalink)}(?![0-9A-Fa-f])", body
    ) is not None


def _label_url(api: str, repo: str, name: str) -> str:
    return f"{api}/repos/{repo}/labels/{urllib.parse.quote(name, safe='')}"


def ensure_label(api: str, repo: str, name: str, timeout: float) -> None:
    status, _payload, _link = _call("GET", _label_url(api, repo, name), timeout, None)
    if status == 200:
        return
    if status != 404:
        raise WriteError(f"HTTP {status} reading label {name}")
    color, description = LABELS[name]
    status, payload, _link = _call(
        "POST",
        f"{api}/repos/{repo}/labels",
        timeout,
        {"name": name, "color": color, "description": description},
    )
    if status == 422 and isinstance(payload, dict) and "already_exists" in json.dumps(payload):
        return
    if status != 201 or not isinstance(payload, dict) or payload.get("name") != name:
        raise WriteError(f"HTTP {status} creating label {name}")


def add_label(api: str, repo: str, number: int, name: str, timeout: float) -> None:
    status, payload, _link = _call(
        "POST",
        f"{api}/repos/{repo}/issues/{number}/labels",
        timeout,
        {"labels": [name]},
    )
    if status not in (200, 201) or not isinstance(payload, list):
        raise WriteError(f"HTTP {status} assigning {name} to #{number}")
    names = label_names({"labels": payload})
    if not _has(names, name):
        raise WriteError(f"#{number} came back without {name}")


def issue_body(permalink: str) -> str:
    return (
        f"Regression-Id: {permalink}\n"
        "\n"
        "Priority: P0\n"
        "\n"
        "An external RTX 3090 retest reported a failure. "
        "`.github/workflows/rtx-3090-retest-escalate.yaml` opened this issue "
        "and assigned priority P0 so the 24 h filing SLA in "
        "docs/rtx3090-retest.md does not depend on someone noticing the report.\n"
        "\n"
        f"The report is {permalink}. This issue does not copy the external Markdown.\n"
        "\n"
        "Reproducing on a clean main build still has to add the evidence that "
        "page lists (command, build SHAs, first divergent token, stats payload, "
        "server-log lines). A report that does not reproduce is closed with a "
        "no-repro receipt, not with silence.\n"
        "\n"
        "What closes this issue is that page's closure criteria: a merged fix, "
        "a clean retest on main, a receipt under `receipts/`, and a closing "
        "comment that links both. The `rtx-3090-retest` label keeps the "
        "open-work gate red until then. The merge of the fix does not close it.\n"
        "\n"
        f"A fix pull request must contain a line `Addresses {permalink}` "
        "or `Addresses #<this issue>`.\n"
    )


def create_issue(api: str, repo: str, permalink: str, timeout: float) -> dict:
    revision = permalink.rsplit("/", 1)[-1]
    status, payload, _link = _call(
        "POST",
        f"{api}/repos/{repo}/issues",
        timeout,
        {
            "title": f"[P0] RTX 3090 external retest regression ({revision[:12]})",
            "body": issue_body(permalink),
            "labels": [RETEST_LABEL, PRIORITY_LABEL, BUG_LABEL],
        },
    )
    if status != 201 or not isinstance(payload, dict) or type(payload.get("number")) is not int:
        raise WriteError(f"HTTP {status} opening the tracker")
    if payload.get("state") != "open":
        raise WriteError(f"opened #{payload['number']} came back state={payload.get('state')!r}")
    return payload


def _require_token() -> None:
    if not _token():
        raise WriteError("GITHUB_TOKEN is required to open the tracker and assign priority")


def _remember(item: dict, name: str) -> None:
    labels = item.setdefault("labels", [])
    if not isinstance(labels, list):
        return
    if not _has(label_names(item), name):
        labels.append({"name": name})


def _assign(api: str, repo: str, item: dict, names: list[str], timeout: float,
            dry_run: bool) -> None:
    number = item["number"]
    if dry_run:
        print(f"dry-run: would assign {', '.join(names)} to #{number}")
        return
    _require_token()
    for name in names:
        ensure_label(api, repo, name, timeout)
        add_label(api, repo, number, name, timeout)
        _remember(item, name)
    print(f"assigned {', '.join(names)} to #{number}")


def assign_missing(api: str, repo: str, items: list[dict], timeout: float,
                   dry_run: bool) -> list[int]:
    """Add priority:P0 to open retest issues that lack it. Pull requests are
    not relabelled; the tracker is an issue.
    """
    assigned: list[int] = []
    for item in items:
        if "pull_request" in item:
            continue
        names = label_names(item)
        if not _has(names, RETEST_LABEL) or _has(names, PRIORITY_LABEL):
            continue
        assigned.append(item["number"])
        _assign(api, repo, item, [PRIORITY_LABEL], timeout, dry_run)
    return assigned


def repair_trackers(api: str, repo: str, items: list[dict], permalink: str,
                    timeout: float, dry_run: bool) -> None:
    """A covering issue that lost rtx-3090-retest would not trip the gate.
    Put the label, and P0, back before treating the revision as tracked.
    """
    for item in items:
        if not tracks(item, permalink):
            continue
        names = label_names(item)
        missing = [
            name for name in (RETEST_LABEL, PRIORITY_LABEL) if not _has(names, name)
        ]
        if missing:
            _assign(api, repo, item, missing, timeout, dry_run)


def escalate(api: str, repo: str, permalink: str, status: str, items: list[dict],
             timeout: float, dry_run: bool) -> dict:
    assigned = assign_missing(api, repo, items, timeout, dry_run)
    report = {
        "schema": SCHEMA,
        "verdict": status,
        "permalink": permalink,
        "opened": None,
        "assigned": assigned,
        "priority": "P0",
        "dry_run": dry_run,
        "error": None,
    }
    if status != "FAIL":
        print(f"clear: external retest is {status}; no tracker opened")
        return report
    covering = [item for item in items if tracks(item, permalink)]
    if covering:
        repair_trackers(api, repo, items, permalink, timeout, dry_run)
        numbers = ", ".join(f"#{item['number']}" for item in covering)
        print(f"tracked: {numbers} already covers {permalink}")
        return report
    if dry_run:
        print(f"dry-run: would open a {PRIORITY_LABEL} tracker for {permalink}")
        return report
    _require_token()
    for name in (PRIORITY_LABEL, RETEST_LABEL, BUG_LABEL):
        ensure_label(api, repo, name, timeout)
    created = create_issue(api, repo, permalink, timeout)
    number = created["number"]
    missing = [
        name for name in (RETEST_LABEL, PRIORITY_LABEL, BUG_LABEL)
        if not _has(label_names(created), name)
    ]
    for name in missing:
        add_label(api, repo, number, name, timeout)
    report["opened"] = number
    print(f"escalated: opened #{number} at priority P0 for {permalink}")
    print(f"https://github.com/{repo}/issues/{number}")
    return report


def _check_args(args: argparse.Namespace) -> None:
    parsed = urllib.parse.urlparse(args.api)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise ReadError(f"refusing API base {args.api!r}")
    if not _REPO.fullmatch(args.repo):
        raise ReadError(f"refusing repo {args.repo!r}")
    if not _GIST.fullmatch(args.gist):
        raise ReadError(f"refusing gist id {args.gist!r}")
    if not _AUTHOR.fullmatch(args.author) or not _FILENAME.fullmatch(args.report_file):
        raise ReadError("refusing gist author or report filename")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default=DEFAULT_API)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--gist", default=GIST_ID)
    parser.add_argument("--author", default=AUTHOR)
    parser.add_argument("--report-file", default=REPORT_FILE)
    parser.add_argument("--report", help="write a JSON receipt of this run")
    parser.add_argument("--timeout", type=float, default=TIMEOUT)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def write_report(path: str | None, payload: dict) -> None:
    if not path:
        return
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.api = args.api.rstrip("/")
    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "verdict": None,
        "permalink": None,
        "opened": None,
        "assigned": [],
        "priority": "P0",
        "dry_run": args.dry_run,
        "error": None,
    }
    try:
        _check_args(args)
        if not 0 < args.timeout <= 60:
            raise ReadError("--timeout must be between 0 and 60 seconds")
        permalink, markdown = latest_report(
            args.api, args.gist, args.author, args.report_file, args.timeout
        )
        status = verdict(markdown)
        # The permalink is ours (validated revision). The report text is not printed.
        print(f"RTX 3090 retest: {status} — {permalink}", flush=True)
        receipt["verdict"] = status
        receipt["permalink"] = permalink
        if status == "UNKNOWN":
            raise ReadError("no recognizable retest verdict")
        items = list_open(args.api, args.repo, args.timeout)
        receipt.update(escalate(
            args.api, args.repo, permalink, status, items, args.timeout, args.dry_run
        ))
        return 0
    except WriteError as exc:
        receipt["error"] = str(exc)
        print(f"Escalation failed: {exc}", file=sys.stderr)
        return 1
    except ReadError as exc:
        receipt["error"] = str(exc)
        print(f"Cannot verify RTX 3090 retest: {exc}", file=sys.stderr)
        return 2
    finally:
        write_report(args.report, receipt)


if __name__ == "__main__":
    sys.exit(main())
