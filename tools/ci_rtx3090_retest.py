#!/usr/bin/env python3
"""Gate: no open 'rtx-3090-retest' work may be outstanding.

An external RTX 3090 retest is a blocking item: while an issue or pull
request in the repository carries the `rtx-3090-retest` label and is still
open, the retest has not landed and this gate fails. When nothing open
carries the label, it passes.

Two sources are consulted:

* the REST list endpoint (`/repos/{repo}/issues?labels=...&state=open`),
  which is authoritative and immediate, and which returns pull requests as
  issues too;
* the search endpoint (`/search/issues?q=repo:... label:... state:open`),
  as a second net for anything the list filter would not surface.

The search index lags in BOTH directions: it can miss a just-opened item,
and it keeps serving rows for items that were since closed or deleted
(observed live on this repository - a deleted issue still answered as
open). So a search row is only a lead: before it may fail the gate, the
authoritative per-item endpoint has to confirm that the item exists, is
open and still carries the label. A lead the authoritative endpoint does
not confirm is stale and is dropped; a confirmed one fails the gate.

Both sources also take seconds to publish a freshly applied label: on this
repository an issue labelled at t=0 was invisible to the list endpoint and
to search, and visible to both at t=10s. A clean answer is therefore
re-checked after `--settle` seconds (default 15) before the gate passes.

Exit codes:
  0 - no open issue or pull request carries the label
  1 - at least one open issue or pull request carries the label
  2 - the gate could not prove either (HTTP error, rate limit, malformed or
      untrustworthy payload, incomplete search): fail closed, never green

Standard library only; `GITHUB_TOKEN` is read from the environment when
present (a public repository reads fine anonymously, but authenticated
search has a far higher rate limit) and is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_REPO = "joshuaswarren/neuralsplice"
DEFAULT_LABEL = "rtx-3090-retest"
DEFAULT_API = "https://api.github.com"
PER_PAGE = 100
MAX_PAGES = 5  # reporting depth only: any hit at all fails the gate


class GateError(Exception):
    """The gate cannot vouch for what it was about to check."""


class NotFound(GateError):
    """The item the search index named does not exist (any more)."""


class StaleItem(GateError):
    """A well-formed row that is closed, or no longer carries the label.

    For the authoritative list that is a contradiction and fails the gate;
    for a search lead it is the index lagging behind and is excused.
    """


def _get(url: str, token: str | None, timeout: float) -> tuple[Any, str]:
    request = urllib.request.Request(url)
    request.add_header("Accept", "application/vnd.github+json")
    request.add_header("X-GitHub-Api-Version", "2022-11-28")
    request.add_header("User-Agent", "neuralsplice-rtx-3090-retest-gate")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            link = response.headers.get("Link", "")
            body = response.read()
    except urllib.error.HTTPError as exc:
        try:
            detail = f": {exc.read().decode('utf-8', 'replace')[:200]}"
        except (OSError, ValueError):  # body already consumed or unreadable
            detail = ""
        if exc.code == 404:
            raise NotFound(f"HTTP 404 from {url}{detail}") from None
        raise GateError(f"HTTP {exc.code} from {url}{detail}") from None
    except urllib.error.URLError as exc:
        raise GateError(f"cannot reach {url}: {exc.reason}") from None
    except TimeoutError:
        raise GateError(f"timed out after {timeout}s reading {url}") from None
    if status != 200:
        raise GateError(f"HTTP {status} from {url}")
    try:
        return json.loads(body.decode("utf-8")), link
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GateError(f"unparseable JSON from {url}: {exc}") from None


def _next_link(link: str) -> str | None:
    """The `rel="next"` URL of a GitHub Link header, if there is one."""
    for part in link.split(","):
        section = part.split(";")
        if len(section) < 2:
            continue
        url = section[0].strip()
        params = ";".join(section[1:])
        if 'rel="next"' in params and url.startswith("<") and url.endswith(">"):
            return url[1:-1]
    return None


def _checked_item(raw: Any, label: str, source: str) -> dict:
    """One open, labelled issue-or-PR row, or a refusal.

    A payload that answers the wrong question (a closed item, an item
    without the label, a row without a number) is not evidence of a clean
    gate, so it fails closed rather than being skipped.
    """
    if not isinstance(raw, dict):
        raise GateError(f"{source}: item is not a JSON object")
    number = raw.get("number")
    title = raw.get("title")
    state = raw.get("state")
    labels = raw.get("labels")
    if not isinstance(number, int) or isinstance(number, bool):
        raise GateError(f"{source}: item without an integer number")
    if not isinstance(title, str):
        raise GateError(f"{source}: item #{number} has no title")
    if not isinstance(state, str):
        raise GateError(f"{source}: item #{number} has no state")
    if state != "open":
        raise StaleItem(f"{source}: item #{number} came back state={state!r}, not open")
    if not isinstance(labels, list):
        raise GateError(f"{source}: item #{number} has no label list")
    names = set()
    for entry in labels:
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            names.add(entry["name"].casefold())
        elif isinstance(entry, str):
            names.add(entry.casefold())
    if label.casefold() not in names:
        raise StaleItem(
            f"{source}: item #{number} came back without the {label!r} label"
        )
    return {
        "number": number,
        "kind": "pull request" if "pull_request" in raw else "issue",
        "title": title,
        "url": raw.get("html_url") or "",
        "source": source,
    }


def _paged(url: str, token: str | None, timeout: float, label: str,
           source: str) -> tuple[list[dict], bool]:
    """Follow `rel="next"` up to MAX_PAGES. Returns (items, truncated)."""
    items: list[dict] = []
    pages = 0
    while url:
        pages += 1
        if pages > MAX_PAGES:
            return items, True
        payload, link = _get(url, token, timeout)
        if not isinstance(payload, list):
            raise GateError(f"{source}: expected a JSON array, got {type(payload).__name__}")
        try:
            items.extend(_checked_item(raw, label, source) for raw in payload)
        except StaleItem as exc:
            # This endpoint was asked for open, labelled rows and answered
            # with something else: the answer cannot be trusted at all.
            raise GateError(str(exc)) from None
        if len(payload) < PER_PAGE:
            # A short page proves the listing ended; no Link header needed.
            return items, False
        url = _next_link(link)
        if url is None:
            raise GateError(f"{source}: full page without a next link")
    return items, False


def _search_row(raw: Any) -> int:
    """The number a search row names, or a refusal.

    Search rows are only a lead: their state and labels can be stale, so
    nothing beyond the shape is believed here. The authoritative
    per-item endpoint decides.
    """
    if not isinstance(raw, dict):
        raise GateError("search: item is not a JSON object")
    number = raw.get("number")
    if not isinstance(number, int) or isinstance(number, bool):
        raise GateError("search: item without an integer number")
    if not isinstance(raw.get("title"), str):
        raise GateError(f"search: item #{number} has no title")
    return number


def _confirmed_item(api: str, repo: str, number: int, label: str,
                    token: str | None, timeout: float) -> dict | None:
    """What the authoritative endpoint says about one search hit.

    None means the index row is stale: the item was deleted (404), or it
    is no longer open, or it no longer carries the label. Anything else
    is a real open hit; a malformed answer is a GateError.
    """
    url = f"{api}/repos/{repo}/issues/{number}"
    try:
        payload, _ = _get(url, token, timeout)
    except NotFound:
        return None
    if not isinstance(payload, dict):
        raise GateError(f"issue detail: #{number} is not a JSON object")
    if payload.get("number") != number:
        raise GateError(
            f"issue detail: asked for #{number}, got {payload.get('number')!r}")
    try:
        return _checked_item(payload, label, "issue detail")
    except StaleItem:
        # The authoritative endpoint says the item is closed or no longer
        # labelled: the index row is stale. A payload that cannot be read
        # at all raises GateError instead and still fails closed.
        return None


def open_items(api: str, repo: str, label: str, token: str | None,
               timeout: float) -> list[dict]:
    """Every open issue/PR carrying `label`, or GateError if that is unproven."""
    api = api.rstrip("/")
    query = urllib.parse.urlencode(
        {"state": "open", "labels": label, "per_page": str(PER_PAGE)})
    rest_url = f"{api}/repos/{repo}/issues?{query}"
    items, _ = _paged(rest_url, token, timeout, label, "issues list")
    known = {item["number"] for item in items}

    search_query = urllib.parse.urlencode(
        {"q": f"repo:{repo} label:{label} state:open", "per_page": str(PER_PAGE)})
    search_url = f"{api}/search/issues?{search_query}"
    found: list[Any] = []
    total: Any = None
    truncated = False
    pages = 0
    while search_url:
        pages += 1
        if pages > MAX_PAGES:
            truncated = True
            break
        payload, link = _get(search_url, token, timeout)
        if not isinstance(payload, dict):
            raise GateError("search: expected a JSON object")
        if payload.get("incomplete_results") is not False:
            # GitHub says the index did not finish answering: a zero here
            # proves nothing, so the gate cannot pass on it.
            raise GateError("search: results are marked incomplete")
        if total is None:
            total = payload.get("total_count")
            if not isinstance(total, int) or isinstance(total, bool):
                raise GateError("search: no integer total_count")
        page = payload.get("items")
        if not isinstance(page, list):
            raise GateError("search: 'items' is not a list")
        found.extend(page)
        if len(page) < PER_PAGE:
            break
        search_url = _next_link(link) or ""
        if not search_url:
            raise GateError("search: full page without a next link")
    if total < len(found) or (not truncated and total != len(found)):
        raise GateError(
            f"search: total_count {total} disagrees with {len(found)} item(s) returned"
        )
    # The search index lags in both directions: it can miss a just-opened
    # item, and it keeps serving rows for items that were closed or deleted
    # (observed live: a deleted issue still answered as open). So every
    # search lead the authoritative list did not already carry is checked
    # against the per-item endpoint before it is allowed to fail the gate.
    for number in {_search_row(raw) for raw in found} - known:
        confirmed = _confirmed_item(api, repo, number, label, token, timeout)
        if confirmed is not None:
            items.append(confirmed)

    # De-duplicate: the same row legitimately arrives from both sources.
    unique: dict[tuple[int, str], dict] = {}
    for item in items:
        unique.setdefault((item["number"], item["kind"]), item)
    return sorted(unique.values(), key=lambda item: item["number"])


def _annotate(level: str, message: str) -> None:
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::{level}::{message}")
    print(message, file=sys.stderr if level == "error" else sys.stdout)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY") or DEFAULT_REPO)
    parser.add_argument("--label", default=DEFAULT_LABEL)
    parser.add_argument("--api", default=DEFAULT_API)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--settle", type=float, default=15.0,
        help="seconds to wait before the confirming re-check of a clean "
             "answer; a label applied moments ago is not visible yet "
             "(measured: up to about ten seconds on this repository)")
    parser.add_argument("--report", help="write a JSON verdict to this path")
    args = parser.parse_args(argv)

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or None

    verdict: dict[str, Any] = {
        "repo": args.repo,
        "label": args.label,
        "open": [],
        "status": "error",
    }
    try:
        items = open_items(args.api, args.repo, args.label, token, args.timeout)
        if not items and args.settle > 0:
            # Both sources take seconds to publish a freshly applied label
            # (measured live: a label added at t=0 was invisible to the list
            # endpoint and to search, and visible to both at t=10s). A clean
            # first answer therefore only counts once it survives a re-check.
            time.sleep(args.settle)
            items = open_items(args.api, args.repo, args.label, token, args.timeout)
    except GateError as exc:
        _annotate("error", f"rtx-3090-retest gate: cannot prove the gate: {exc}")
        if args.report:
            _write_report(args.report, verdict)
        return 2

    verdict["open"] = items
    verdict["status"] = "fail" if items else "pass"
    if items:
        for item in items:
            _annotate(
                "error",
                f"open {item['kind']} #{item['number']} carries "
                f"{args.label!r}: {item['title']} {item['url']}".rstrip(),
            )
        _annotate(
            "error",
            f"rtx-3090-retest gate: FAIL - {len(items)} open {args.label} "
            f"item(s) in {args.repo}",
        )
    else:
        _annotate(
            "notice",
            f"rtx-3090-retest gate: PASS - no open {args.label} issue or pull "
            f"request in {args.repo}",
        )
    if args.report:
        _write_report(args.report, verdict)
    return 1 if items else 0


def _write_report(path: str, verdict: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(verdict, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    sys.exit(main())
