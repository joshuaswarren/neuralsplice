#!/usr/bin/env python3
"""G49: verify PR #493 Metal split-K profiling receipts are fresh and non-stale.

Queries GitHub for PR #493's current head commit and exported Metal kernels
under ``layer-splice/native/shared-prefix-metal/quantized/decode.metal``, finds
the newest successful ``shared-prefix-metal.yaml`` workflow run for that exact
head SHA, checks that its ``quantized-metal-baseline`` artifact was created
within the last 72 hours, and validates the artifact contents (commit SHA,
Metal device, baseline CSV timings/parity, AIR profiles, and Coreglass Xray
reports for every exported kernel).

Fail closed: any missing, expired, stale (>72h), future-dated, mismatched, or
malformed receipt exits 1. Transport or API errors exit 2.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
import os
import re
import sys
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

DEFAULT_REPO = "joshuaswarren/neuralsplice"
DEFAULT_PR = 493
DEFAULT_WORKFLOW = "shared-prefix-metal.yaml"
DEFAULT_ARTIFACT = "quantized-metal-baseline"
DEFAULT_MAX_AGE_HOURS = 72.0

DECODE_METAL_PATH = "layer-splice/native/shared-prefix-metal/quantized/decode.metal"
BENCH_MM_PATH = "layer-splice/native/shared-prefix-metal/quantized/bench.mm"
REQUIRED_PR_FILES = (DECODE_METAL_PATH, BENCH_MM_PATH)

EXPECTED_CSV_HEADER = ["kind", "tokens", "heads", "kv_heads", "baseline_gpu_ms", "max_abs"]
REQUIRED_KINDS = ("gqa", "mla")
MAX_FUTURE_SKEW_SECONDS = 300.0
MAX_ABS_ERROR = 1e-4

SHA_RE = re.compile(r"[0-9a-f]{40}\Z")
KERNEL_MACRO_RE = re.compile(r'\b[A-Z0-9_]*DECODE[A-Z0-9_]*\s*\(\s*"([^"]+)"')
HOST_NAME_RE = re.compile(r'\[\[\s*host_name\s*\(\s*"([^"]+)"\s*\)\s*\]\]')

OK, STALE, API_ERROR = 0, 1, 2


class StaleReceipt(Exception):
    """Profiling receipts are missing, stale, or do not match the current implementation."""


class APIFailure(Exception):
    """GitHub API query failed or returned an unexpected payload."""


class _NoCrossHostAuthRedirect(HTTPRedirectHandler):
    """Strip GitHub Bearer auth before following artifact redirects to blob storage."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        if urlparse(req.full_url).hostname != urlparse(newurl).hostname:
            redirected.remove_header("Authorization")
        return redirected


class GitHubClient:
    def __init__(self, token: str | None = None, timeout: float = 30.0) -> None:
        self._token = token if token is not None else os.getenv("GITHUB_TOKEN", "")
        self._timeout = timeout
        self._opener = build_opener(_NoCrossHostAuthRedirect())

    def _headers(self, accept: str) -> dict[str, str]:
        headers = {"Accept": accept, "User-Agent": "neuralsplice-pr493-receipts"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _fetch(self, path: str, accept: str) -> bytes:
        request = Request("https://api.github.com" + path, headers=self._headers(accept))
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                return response.read()
        except (HTTPError, URLError, HTTPException, TimeoutError, OSError) as exc:
            raise APIFailure(f"GitHub API request failed for {path}: {exc}") from exc

    def get_json(self, path: str) -> Any:
        raw = self._fetch(path, "application/vnd.github+json")
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise APIFailure(f"invalid JSON from {path}: {exc}") from exc

    def get_bytes(self, path: str) -> bytes:
        return self._fetch(path, "application/vnd.github+json")


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _build_client() -> GitHubClient:
    return GitHubClient()


def parse_utc_timestamp(value: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise StaleReceipt(f"missing or invalid UTC timestamp: {value!r}")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise StaleReceipt(f"unparseable UTC timestamp {value!r}: {exc}") from exc
    if parsed.tzinfo is None:
        raise StaleReceipt(f"timestamp {value!r} has no timezone")
    return parsed.astimezone(UTC)


def check_freshness(created_at: str, now: datetime, max_age_hours: float) -> float:
    ts = parse_utc_timestamp(created_at)
    age_seconds = (now - ts).total_seconds()
    if age_seconds < -MAX_FUTURE_SKEW_SECONDS:
        raise StaleReceipt(f"receipt timestamp {created_at} is in the future relative to {now.isoformat()}")
    if age_seconds > max_age_hours * 3600.0:
        raise StaleReceipt(
            f"receipt artifact from {created_at} is stale "
            f"({age_seconds / 3600.0:.2f}h old > {max_age_hours:g}h limit)"
        )
    return round(max(0.0, age_seconds) / 3600.0, 3)


def extract_exported_kernels(metal_source: str) -> list[str]:
    without_block_comments = re.sub(r"/\*.*?\*/", "", metal_source, flags=re.DOTALL)
    without_comments = re.sub(r"//.*", "", without_block_comments)
    kernels = set(KERNEL_MACRO_RE.findall(without_comments))
    kernels.update(HOST_NAME_RE.findall(without_comments))
    result = sorted(kernels)
    if not result:
        raise StaleReceipt(f"no exported Metal kernels found in {DECODE_METAL_PATH}")
    return result


def verify_commit_matches_head(
    receipt_commit: str,
    head_sha: str,
    commit_parents: Callable[[str], list[str]],
) -> str:
    commit = receipt_commit.strip()
    if not SHA_RE.fullmatch(commit):
        raise StaleReceipt(f"commit.txt does not contain a valid 40-hex SHA: {commit!r}")
    if commit == head_sha:
        return "exact_head"
    parents = commit_parents(commit)
    if head_sha in parents:
        return "merge_parent"
    raise StaleReceipt(
        f"receipt commit {commit} does not reference PR #493 head {head_sha} "
        f"(parents: {parents})"
    )


def _verify_baseline_csv(text: str) -> int:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or rows[0] != EXPECTED_CSV_HEADER:
        raise StaleReceipt(f"baseline.csv header mismatch: {rows[0] if rows else 'empty'!r}")
    data_rows = rows[1:]
    if not data_rows:
        raise StaleReceipt("baseline.csv has no measurement rows")
    seen_kinds: set[str] = set()
    for idx, row in enumerate(data_rows, start=2):
        if len(row) != len(EXPECTED_CSV_HEADER):
            raise StaleReceipt(f"baseline.csv row {idx} has {len(row)} columns, expected {len(EXPECTED_CSV_HEADER)}")
        kind, tokens_s, heads_s, kv_heads_s, gpu_ms_s, max_abs_s = row
        seen_kinds.add(kind)
        try:
            tokens = int(tokens_s)
            heads = int(heads_s)
            kv_heads = int(kv_heads_s)
            gpu_ms = float(gpu_ms_s)
            max_abs = float(max_abs_s)
        except ValueError as exc:
            raise StaleReceipt(f"baseline.csv row {idx} has non-numeric value: {row!r}") from exc
        if tokens <= 0 or heads <= 0 or kv_heads <= 0:
            raise StaleReceipt(f"baseline.csv row {idx} has non-positive shape: {row!r}")
        if not math.isfinite(gpu_ms) or gpu_ms <= 0.0:
            raise StaleReceipt(f"baseline.csv row {idx} has invalid baseline_gpu_ms: {gpu_ms_s!r}")
        if not math.isfinite(max_abs) or max_abs < 0.0 or max_abs > MAX_ABS_ERROR:
            raise StaleReceipt(
                f"baseline.csv row {idx} max_abs {max_abs_s!r} exceeds parity bound {MAX_ABS_ERROR:g}"
            )
    missing_kinds = [k for k in REQUIRED_KINDS if k not in seen_kinds]
    if missing_kinds:
        raise StaleReceipt(f"baseline.csv is missing kernel kinds: {missing_kinds}")
    return len(data_rows)


def _verify_kernel_receipts(entries: dict[str, bytes], kernel: str) -> None:
    air_name = f"{kernel}.air.json"
    xray_name = f"{kernel}.coreglass-xray.json"
    if air_name not in entries:
        raise StaleReceipt(f"artifact missing AIR profile receipt {air_name!r} for kernel {kernel!r}")
    if xray_name not in entries:
        raise StaleReceipt(f"artifact missing Coreglass Xray receipt {xray_name!r} for kernel {kernel!r}")

    try:
        air = json.loads(entries[air_name].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise StaleReceipt(f"{air_name} is not valid JSON: {exc}") from exc
    if not isinstance(air, dict):
        raise StaleReceipt(f"{air_name} is not a JSON object")
    if air.get("compile_error") is not None:
        raise StaleReceipt(f"{air_name} reported compile_error: {air['compile_error']!r}")
    profile = air.get("air_profile")
    if not isinstance(profile, dict) or profile.get("function_name") != kernel:
        raise StaleReceipt(
            f"{air_name} function_name {profile.get('function_name') if isinstance(profile, dict) else None!r} "
            f"does not match {kernel!r}"
        )

    try:
        xray = json.loads(entries[xray_name].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise StaleReceipt(f"{xray_name} is not valid JSON: {exc}") from exc
    if not isinstance(xray, dict) or xray.get("schema") != "coreglass/xray-report/v2":
        raise StaleReceipt(f"{xray_name} has unexpected schema: {xray.get('schema') if isinstance(xray, dict) else None!r}")
    attribution = xray.get("attribution")
    if not isinstance(attribution, list) or not attribution:
        raise StaleReceipt(f"{xray_name} has empty attribution")
    matched = any(
        isinstance(item, dict)
        and (item.get("kernel") == kernel or air_name in str(item.get("src", "")))
        for item in attribution
    )
    if not matched:
        raise StaleReceipt(f"{xray_name} attribution does not reference kernel {kernel!r}")


def verify_artifact_zip(
    zip_bytes: bytes,
    *,
    head_sha: str,
    expected_kernels: list[str],
    commit_parents: Callable[[str], list[str]],
) -> dict[str, Any]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as exc:
        raise StaleReceipt(f"profiling artifact is not a valid zip archive: {exc}") from exc

    entries: dict[str, bytes] = {}
    with zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if name in entries:
                raise StaleReceipt(f"duplicate file {name!r} inside profiling artifact")
            entries[name] = zf.read(info)

    for required in ("commit.txt", "device.txt", "baseline.csv"):
        if required not in entries:
            raise StaleReceipt(f"profiling artifact is missing {required!r}")

    receipt_commit = entries["commit.txt"].decode("utf-8", errors="replace").strip()
    commit_match = verify_commit_matches_head(receipt_commit, head_sha, commit_parents)

    device_lines = [
        line.strip()
        for line in entries["device.txt"].decode("utf-8", errors="replace").splitlines()
        if line.strip().startswith("device=") and line.strip() != "device="
    ]
    if not device_lines:
        raise StaleReceipt("device.txt does not record a Metal device name")

    baseline_rows = _verify_baseline_csv(entries["baseline.csv"].decode("utf-8", errors="replace"))
    for kernel in expected_kernels:
        _verify_kernel_receipts(entries, kernel)

    return {
        "receipt_commit": receipt_commit,
        "commit_match": commit_match,
        "device": device_lines[0].removeprefix("device="),
        "baseline_rows": baseline_rows,
        "kernels_verified": list(expected_kernels),
    }


def verify_pr_receipts(
    api: Any,
    *,
    repo: str = DEFAULT_REPO,
    pr_number: int = DEFAULT_PR,
    workflow: str = DEFAULT_WORKFLOW,
    artifact_name: str = DEFAULT_ARTIFACT,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
    now: datetime | None = None,
) -> dict[str, Any]:
    now = now or _utc_now()
    pr = api.get_json(f"/repos/{repo}/pulls/{pr_number}")
    if not isinstance(pr, dict) or not isinstance(pr.get("head"), dict):
        raise APIFailure(f"unexpected PR payload for {repo}#{pr_number}")
    head_sha = pr["head"].get("sha", "")
    if not SHA_RE.fullmatch(head_sha):
        raise APIFailure(f"invalid head SHA on {repo}#{pr_number}: {head_sha!r}")

    pr_files = api.get_json(f"/repos/{repo}/pulls/{pr_number}/files?per_page=100")
    if not isinstance(pr_files, list):
        raise APIFailure(f"unexpected PR files payload for {repo}#{pr_number}")
    filenames = {row.get("filename") for row in pr_files if isinstance(row, dict)}
    missing_impl = [f for f in REQUIRED_PR_FILES if f not in filenames]
    if missing_impl:
        raise StaleReceipt(f"PR #{pr_number} is missing Metal split-K implementation files: {missing_impl}")

    metal_blob = api.get_json(f"/repos/{repo}/contents/{DECODE_METAL_PATH}?ref={head_sha}")
    if not isinstance(metal_blob, dict) or not isinstance(metal_blob.get("content"), str):
        raise APIFailure(f"could not read {DECODE_METAL_PATH} at {head_sha}")
    metal_source = base64.b64decode(metal_blob["content"]).decode("utf-8")
    expected_kernels = extract_exported_kernels(metal_source)

    runs_payload = api.get_json(
        f"/repos/{repo}/actions/workflows/{workflow}/runs?head_sha={head_sha}&status=success&per_page=20"
    )
    runs = runs_payload.get("workflow_runs") if isinstance(runs_payload, dict) else None
    if not isinstance(runs, list):
        raise APIFailure("unexpected workflow runs payload")
    matching_runs = [
        run for run in runs
        if isinstance(run, dict)
        and run.get("head_sha") == head_sha
        and run.get("conclusion") == "success"
        and isinstance(run.get("id"), int)
    ]
    if not matching_runs:
        raise StaleReceipt(
            f"no successful {workflow} run exists for PR #{pr_number} current head {head_sha}"
        )

    candidates: list[tuple[datetime, dict[str, Any], dict[str, Any]]] = []
    for run in matching_runs:
        arts_payload = api.get_json(f"/repos/{repo}/actions/runs/{run['id']}/artifacts?per_page=100")
        arts = arts_payload.get("artifacts") if isinstance(arts_payload, dict) else None
        if not isinstance(arts, list):
            raise APIFailure(f"unexpected artifacts payload for run {run['id']}")
        for art in arts:
            if isinstance(art, dict) and art.get("name") == artifact_name and not art.get("expired", True):
                ts = parse_utc_timestamp(art.get("created_at", ""))
                candidates.append((ts, run, art))

    if not candidates:
        raise StaleReceipt(
            f"no unexpired {artifact_name!r} profiling artifact attached to PR #{pr_number} head {head_sha}"
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, run, artifact = candidates[0]
    age_hours = check_freshness(artifact["created_at"], now, max_age_hours)

    def fetch_parents(commit_sha: str) -> list[str]:
        commit_obj = api.get_json(f"/repos/{repo}/commits/{commit_sha}")
        if not isinstance(commit_obj, dict) or not isinstance(commit_obj.get("parents"), list):
            raise APIFailure(f"unexpected commit payload for {commit_sha}")
        return [p["sha"] for p in commit_obj["parents"] if isinstance(p, dict) and isinstance(p.get("sha"), str)]

    zip_bytes = api.get_bytes(f"/repos/{repo}/actions/artifacts/{artifact['id']}/zip")
    receipt_info = verify_artifact_zip(
        zip_bytes,
        head_sha=head_sha,
        expected_kernels=expected_kernels,
        commit_parents=fetch_parents,
    )

    return {
        "goal": "G49",
        "status": "fresh",
        "repo": repo,
        "pr": pr_number,
        "head_sha": head_sha,
        "head_ref": pr["head"].get("ref", ""),
        "run_id": run["id"],
        "run_url": run.get("html_url", ""),
        "artifact_id": artifact["id"],
        "artifact_name": artifact_name,
        "artifact_created_at": artifact["created_at"],
        "checked_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "age_hours": age_hours,
        "max_age_hours": max_age_hours,
        **receipt_info,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify PR #493 Metal split-K profiling receipts are fresh (<= 72h) and match current code."
    )
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--pr", type=int, default=DEFAULT_PR)
    parser.add_argument("--workflow", default=DEFAULT_WORKFLOW)
    parser.add_argument("--artifact", default=DEFAULT_ARTIFACT)
    parser.add_argument("--max-age-hours", type=float, default=DEFAULT_MAX_AGE_HOURS)
    args = parser.parse_args(argv)

    try:
        result = verify_pr_receipts(
            _build_client(),
            repo=args.repo,
            pr_number=args.pr,
            workflow=args.workflow,
            artifact_name=args.artifact,
            max_age_hours=args.max_age_hours,
            now=_utc_now(),
        )
    except StaleReceipt as exc:
        print(f"G49 PR #{args.pr} Metal profiling receipt gate: STALE - {exc}", file=sys.stderr)
        return STALE
    except APIFailure as exc:
        print(f"G49 PR #{args.pr} Metal profiling receipt gate: ERROR - {exc}", file=sys.stderr)
        return API_ERROR

    rendered = json.dumps(result, indent=2)
    print(rendered)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a", encoding="utf-8") as fh:
            fh.write(
                f"## G49: PR #{result['pr']} Metal split-K profiling receipts\n\n"
                f"- Head SHA: `{result['head_sha']}` (`{result['commit_match']}`)\n"
                f"- Artifact: `{result['artifact_name']}` (id `{result['artifact_id']}`, "
                f"created `{result['artifact_created_at']}`, age `{result['age_hours']}h` <= `{result['max_age_hours']:g}h`)\n"
                f"- Device: `{result['device']}` ({result['baseline_rows']} rows)\n"
                f"- Kernels verified: `{', '.join(result['kernels_verified'])}`\n\n"
                f"```json\n{rendered}\n```\n"
            )
    return OK


if __name__ == "__main__":
    sys.exit(main())
