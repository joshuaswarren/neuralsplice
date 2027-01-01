#!/usr/bin/env python3
"""Poll Wiktor's current RTX 3090 report and open GitHub issues/PRs.

Run with python3 tools/ci_rtx3090_monitor.py (GITHUB_TOKEN optional).
A fix PR declares `Addresses <gist revision permalink>` or `Addresses #123`
in its title or body. Use the revision, not the mutable gist URL: a fix for
one run must not silence the next one. A tracking issue can bridge the two
by linking that same permalink and carrying the rtx-3090-retest label.
`Addresses` leaves closure to the retest. A separate `Regression: ...`
report can be filed with that label or posted by wjarka mentioning 3090.

Exit 0: no uncovered regression. Exit 1: fix PR needed. Exit 2: poll failed
or the report format changed. Never execute or echo external Markdown.
"""

import json
import os
import re
import sys
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen

# P0 issue template for RTX 3090 retest failures
P0_ISSUE_TEMPLATE = """P0: RTX 3090 retest regression detected

**Regression Report:** {report_link}

**Status:** FAIL

**Description:** The RTX 3090 retest has detected a regression. This is a P0 issue requiring immediate attention.

**Action Required:**
- Investigate the regression in the linked report
- Open a fix PR that includes `Addresses {report_link}` in the title or body
- Reference this issue in the PR description

**Tracking:** This issue was automatically created by the RTX 3090 retest monitor.

---
*This is an automated P0 issue created by the CI monitoring system.*
"""

REPO = "joshuaswarren/neuralsplice"
AUTHOR = "wjarka"
GIST = "2b59912554fb0513dc6a6a2a01677413"
REPORT = "neuralsplice-256k-report.md"
GIST_URL = f"https://gist.github.com/{AUTHOR}/{GIST}"
GIST_RETRY_SECONDS = 8.0  # backoff before the one rate-limit retry


def get(path, method="GET", data=None):
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "neuralsplice-retest"}
    # The token goes on /repos/ calls only. The gist is public and anonymous-
    # readable, and the Actions GITHUB_TOKEN is an installation token, which
    # the gists API answers with 403 (observed 2027-01-01T04:15Z); sending it
    # would turn every scheduled poll red. Anonymous reads from the shared
    # runner IP are instead burst-rate-limited (403, 2027-01-01T03:22Z),
    # which latest_report() retries once after a backoff.
    if path.startswith("/repos/") and (token := os.getenv("GITHUB_TOKEN")):
        headers["Authorization"] = f"Bearer {token}"
    if data is not None:
        headers["Content-Type"] = "application/json"
        data = data.encode()
    request = Request("https://api.github.com" + path, method=method, headers=headers, data=data)
    with urlopen(request, timeout=20) as response:
        return json.load(response)


def latest_report():
    try:
        gist = get(f"/gists/{GIST}")
    except HTTPError as exc:
        if exc.code not in (403, 429):
            raise
        time.sleep(GIST_RETRY_SECONDS)
        gist = get(f"/gists/{GIST}")
    if gist["id"] != GIST or gist["owner"]["login"].lower() != AUTHOR:
        raise ValueError("unexpected gist or owner")
    version = gist["history"][0]["version"]
    report = gist["files"][REPORT]
    if not re.fullmatch(r"[0-9a-f]{40}", version) or report["truncated"] is not False:
        raise ValueError("invalid revision or truncated retest report")
    return f"{GIST_URL}/{version}", report["content"]


def open_items():
    # GitHub's issues endpoint includes PRs, without the search index's lag.
    page = 1
    while True:
        rows = get(f"/repos/{REPO}/issues?state=open&per_page=100&page={page}")
        if not isinstance(rows, list):
            raise ValueError("expected an issues list")
        for row in rows:
            if row["state"] != "open" or type(row["number"]) is not int:
                raise ValueError("invalid open issue or PR")
            yield row
        if len(rows) < 100:
            return
        page += 1


def prose(markdown):
    """Skip quoted reports and fenced logs/examples."""
    fenced = False
    for line in markdown.splitlines():
        line = line.strip()
        if line.startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if fenced or line.startswith(">"):
            continue
        yield line.removeprefix("- ")


def verdict(markdown):
    """Read verdicts, not mentions of failures in logs, controls or earlier runs."""
    results = set()
    section = ""
    for line in prose(markdown):
        line = line.replace("*", "").replace("`", "").lower()
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        if section not in ("", "headline", "summary", "requested gates", "requested checks", "results"):
            continue
        if line.startswith("|"):
            # Wiktor's Check | Result | Evidence tables. 'FAIL / incomplete'
            # is still a failure, even beside a PASS or a resource-blocked arm.
            cells = line.strip("|").split("|")
            if len(cells) < 2:
                continue
            result = cells[1].strip()
            if re.fullmatch(r":?-+:?|result|status|verdict", result):
                continue
        else:
            result = re.sub(r"^(overall|completed suite|status|verdict|result|retest)\s*:\s*", "", line)
        if re.match(r"(no regressions?|regressions?:\s*(none|fixed|resolved)|all checks passed)\b", result):
            results.add("PASS")
        elif re.match(r"(fail(?:ed)?|launch failure)\b|regression(?:[.:]|$| (in|reported|detected)\b)", result):
            return "FAIL"
        elif re.match(r"pass(?:ed)?\b", result):
            results.add("PASS")
        elif re.match(r"(blocked|incomplete|pending|skip(?:ped)?)\b", result):
            results.add("PENDING")
        elif result != line:
            results.add("UNKNOWN")
    if not results or "UNKNOWN" in results:
        return "UNKNOWN"
    return "PENDING" if "PENDING" in results else "PASS"


def repository_report(text):
    # Allow "RTX 3090 retest: FAIL" and "[RTX 3090] Regression: ..." as titles.
    text = re.sub(r"^\[?(?:rtx[ -]?)?3090(?: retest)?\]?[: -]*", "", text, flags=re.I)
    return verdict(text) == "FAIL"


def create_p0_issue(report_link, existing_items):
    """Create a P0 issue for RTX 3090 retest regression."""
    title = "P0: RTX 3090 retest regression detected"
    body = P0_ISSUE_TEMPLATE.format(report_link=report_link)
    
    # Check if there's already an open P0 issue for this report
    for item in existing_items:
        if (item["title"].startswith("P0: RTX 3090 retest regression detected") and 
            report_link in (item["body"] or "")):
            print(f"P0 issue already exists for {report_link}")
            return False
    
    # Create the issue
    issue_data = {
        "title": title,
        "body": body,
        "labels": ["P0", "rtx-3090-retest", "regression"]
    }
    
    try:
        response = get(f"/repos/{REPO}/issues", method="POST", data=json.dumps(issue_data))
        issue_url = response.get("html_url", "")
        print(f"Created P0 issue: {issue_url}")
        return True
    except (OSError, HTTPException, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        print(f"Failed to create P0 issue: {exc}", file=sys.stderr)
        return False


def check(link, status, items):
    # Each report needs a fix of its own. Never accept a generic mention of
    # the GPU, an unrelated open PR, or a reference to an earlier revision.
    reports = {link: {link}} if status == "FAIL" else {}
    fixes = {}
    for item in items:
        ref = f'#{item["number"]}'
        text = item["title"] + "\n" + (item["body"] or "")
        labelled = any(label["name"] == "rtx-3090-retest" for label in item["labels"])
        from_wiktor = item["user"]["login"].lower() == AUTHOR
        relevant = labelled or (from_wiktor and re.search(r"\b(?:rtx[ -]?)?3090\b", text, re.I))
        if "pull_request" in item:
            if item["pull_request"]["merged_at"] is not None:
                raise ValueError("merged PR in open list")
            for line in prose(text):
                match = re.fullmatch(r"(?:addresses|fixes|resolves|closes):?\s+(\S+?)\.?", line, re.I)
                if match:
                    fixes[match[1]] = ref
        elif relevant and link in reports and link in text:
            reports[link].add(ref)
            continue
        if relevant and repository_report(text):
            reports[ref] = {ref}

    missing = False
    for report, targets in reports.items():
        pr = next((fixes[t] for t in targets if t in fixes and fixes[t] != report), None)
        if pr:
            print(f"Regression {report}: covered by open PR {pr}")
        else:
            missing = True
            print(f"Regression {report}: no open fix PR. Add this line to a fix PR: Addresses {report}",
                  file=sys.stderr)
            # Auto-create P0 issue for the regression
            if create_p0_issue(report, items):
                print(f"Auto-created P0 issue for regression: {report}")
            else:
                print(f"Failed to auto-create P0 issue for regression: {report}", file=sys.stderr)
    return int(missing)


def main():
    try:
        link, markdown = latest_report()
        status = verdict(markdown)
        print(f"RTX 3090 retest: {status} — {link}", flush=True)
        if status == "UNKNOWN":
            raise ValueError("no recognizable retest verdict")
        return check(link, status, open_items())
    except (OSError, HTTPException, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        print(f"Cannot verify RTX 3090 retest: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
