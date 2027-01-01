#!/usr/bin/env python3
"""Fail CI when the Coreglass numerics and rounding spec receipt is missing or stale.

``receipts/coreglass-numerics-spec-receipt.json`` pins this repo's reviewed Coreglass
numerics and rounding contract: the ``COREGLASS_PIN_SHA`` in
``.github/workflows/coreglass-specs.yaml``, the SHA-256 and invariant list of
``specs/numerics.json`` (both ``NUM-*`` numerics and ``RND-*`` rounding invariants),
the UTC refresh date (max 90 days), and the SHA-256 digests of NeuralSplice's
registered numerics/rounding kernel and probe sources.

Removing the receipt, bumping ``COREGLASS_PIN_SHA`` without refreshing, changing
``specs/numerics.json`` or a watched rounding source without refreshing, or letting
the refresh window lapse fails CI. After reviewing a change, refresh the receipt::

    python3 tools/ci_coreglass_numerics_receipt.py --coreglass <checkout> --write-receipt
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECEIPT = ROOT / "receipts" / "coreglass-numerics-spec-receipt.json"
DEFAULT_WORKFLOW = ROOT / ".github" / "workflows" / "coreglass-specs.yaml"
SCHEMA = "neuralsplice/coreglass-numerics-spec-receipt/v1"
PACK_SCHEMA = "coreglass/spec-pack/v1"
COREGLASS_REPO = "joshuaswarren/coreglass"
PACK = "numerics"
REFRESH_DAYS = 90
WATCHED_FILES = (
    "layer-splice/native/ls_strata_q4_loop.h",
    "tools/coreglass_q4_f16.cpp",
)
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
PIN_RE = re.compile(r"^\s*COREGLASS_PIN_SHA:\s*([0-9a-f]{40})\s*$", re.MULTILINE)
REFRESH_CMD = "python3 tools/ci_coreglass_numerics_receipt.py --coreglass <checkout> --write-receipt"


class ReceiptError(Exception):
    """The receipt gate could not inspect the checkout or workflow pin."""


def utc_today() -> datetime.date:
    return datetime.datetime.now(datetime.UTC).date()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _object_without_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    seen: dict[str, object] = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate key {key!r}")
        seen[key] = value
    return seen


def _is_symlinked(root: Path, rel: str) -> bool:
    cur = root
    for part in Path(rel).parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def workflow_pin(workflow: Path) -> str:
    """Return the single 40-hex COREGLASS_PIN_SHA declared in *workflow*."""
    try:
        text = Path(workflow).read_text(encoding="utf-8")
    except OSError as exc:
        raise ReceiptError(f"cannot read workflow {workflow}: {exc}") from exc
    matches = PIN_RE.findall(text)
    if len(matches) != 1:
        raise ReceiptError(f"expected one 40-hex COREGLASS_PIN_SHA in {workflow}, found {len(matches)}")
    return matches[0]


def coreglass_head(coreglass: Path) -> str:
    """Return HEAD SHA of the Coreglass checkout, or raise ReceiptError."""
    run = subprocess.run(
        ["git", "-C", str(coreglass), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    sha = run.stdout.strip()
    if run.returncode != 0 or not HEX40.fullmatch(sha):
        raise ReceiptError(f"cannot resolve HEAD commit of Coreglass checkout {coreglass}")
    return sha


def read_numerics_pack(coreglass: Path) -> tuple[str, list[str]]:
    """Return (sha256, invariant_ids) from ``coreglass/specs/numerics.json``."""
    pack_path = Path(coreglass) / "specs" / "numerics.json"
    if pack_path.is_symlink() or not pack_path.is_file():
        raise ReceiptError(f"missing Coreglass numerics spec pack: {pack_path}")
    try:
        raw = pack_path.read_bytes()
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_object_without_duplicate_keys)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ReceiptError(f"invalid Coreglass numerics spec pack {pack_path}: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != PACK_SCHEMA or doc.get("pack") != PACK:
        raise ReceiptError(f"{pack_path} is not a {PACK_SCHEMA} {PACK} pack")
    rows = doc.get("invariants")
    if not isinstance(rows, list) or not rows:
        raise ReceiptError(f"{pack_path} has no invariants")
    ids: list[str] = []
    for row in rows:
        inv_id = row.get("id") if isinstance(row, dict) else None
        if not isinstance(inv_id, str) or not inv_id:
            raise ReceiptError(f"{pack_path} has an invariant without an id")
        ids.append(inv_id)
    if not any(i.startswith("NUM-") for i in ids) or not any(i.startswith("RND-") for i in ids):
        raise ReceiptError(f"{pack_path} must include both NUM-* and RND-* invariants")
    return sha256_bytes(raw), ids


def hash_watched_files(repo_root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for rel in WATCHED_FILES:
        path = repo_root / rel
        if _is_symlinked(repo_root, rel) or not path.is_file():
            raise ReceiptError(f"watched numerics/rounding file is missing or symlinked: {rel}")
        digests[rel] = sha256_bytes(path.read_bytes())
    return digests


def _load_receipt(receipt: Path) -> tuple[dict[str, object] | None, list[str]]:
    if receipt.is_symlink():
        return None, [f"invalid numerics/rounding spec receipt: {receipt} must be a regular file, not a symlink"]
    if not receipt.is_file():
        return None, [f"missing numerics/rounding spec receipt: {receipt}"]
    try:
        doc = json.loads(receipt.read_text(encoding="utf-8"), object_pairs_hook=_object_without_duplicate_keys)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return None, [f"invalid numerics/rounding spec receipt: {receipt}: {exc}"]
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return None, [f"invalid numerics/rounding spec receipt: {receipt}: schema must be {SCHEMA}"]
    return doc, []


def _check_metadata(doc: dict[str, object], pin: str, today: datetime.date) -> list[str]:
    problems: list[str] = []
    if doc.get("spec") != PACK_SCHEMA:
        problems.append(f"invalid numerics/rounding spec receipt: spec must be {PACK_SCHEMA}")
    if doc.get("pack") != PACK:
        problems.append(f"invalid numerics/rounding spec receipt: pack must be {PACK}")
    if doc.get("coreglass_repo") != COREGLASS_REPO:
        problems.append(f"invalid numerics/rounding spec receipt: coreglass_repo must be {COREGLASS_REPO}")

    commit = doc.get("coreglass_commit")
    if not isinstance(commit, str) or not HEX40.fullmatch(commit):
        problems.append("invalid numerics/rounding spec receipt: coreglass_commit must be a 40-hex SHA")
    elif commit != pin:
        problems.append(
            f"stale numerics/rounding spec receipt: coreglass_commit {commit} != workflow COREGLASS_PIN_SHA {pin}"
        )

    pack_sha = doc.get("numerics_pack_sha256")
    if not isinstance(pack_sha, str) or not HEX64.fullmatch(pack_sha):
        problems.append("invalid numerics/rounding spec receipt: numerics_pack_sha256 must be a 64-hex SHA-256")

    invariants = doc.get("invariants")
    if (
        not isinstance(invariants, list)
        or not invariants
        or not all(isinstance(i, str) and i for i in invariants)
        or len(set(invariants)) != len(invariants)
    ):
        problems.append("invalid numerics/rounding spec receipt: invariants must be a unique non-empty list")
    else:
        if not any(i.startswith("NUM-") for i in invariants):
            problems.append("invalid numerics/rounding spec receipt: invariants must cover NUM-* numerics contracts")
        if not any(i.startswith("RND-") for i in invariants):
            problems.append("invalid numerics/rounding spec receipt: invariants must cover RND-* rounding contracts")

    refresh_days = doc.get("refresh_days")
    if type(refresh_days) is not int or refresh_days != REFRESH_DAYS:
        problems.append(f"invalid numerics/rounding spec receipt: refresh_days must be {REFRESH_DAYS}")

    refreshed_raw = doc.get("refreshed")
    try:
        refreshed = datetime.date.fromisoformat(refreshed_raw) if isinstance(refreshed_raw, str) else None
    except ValueError:
        refreshed = None
    if refreshed is None:
        problems.append("invalid numerics/rounding spec receipt: refreshed must be YYYY-MM-DD")
    else:
        age = (today - refreshed).days
        if age < 0:
            problems.append(
                f"invalid numerics/rounding spec receipt: refreshed {refreshed} is in the future (today {today})"
            )
        elif age > REFRESH_DAYS:
            problems.append(
                f"stale numerics/rounding spec receipt: refreshed {refreshed} ({age} days old; max {REFRESH_DAYS})"
            )
    return problems


def _check_watched_files(doc: dict[str, object], repo_root: Path) -> list[str]:
    recorded = doc.get("watched_files")
    if not isinstance(recorded, dict):
        return ["invalid numerics/rounding spec receipt: watched_files must be an object"]
    problems: list[str] = []
    expected = set(WATCHED_FILES)
    for extra in sorted(set(recorded) - expected):
        problems.append(f"invalid numerics/rounding spec receipt: unexpected watched file {extra}")
    for rel in WATCHED_FILES:
        digest = recorded.get(rel)
        if digest is None:
            problems.append(f"invalid numerics/rounding spec receipt: missing watched file {rel}")
            continue
        if not isinstance(digest, str) or not HEX64.fullmatch(digest):
            problems.append(f"invalid numerics/rounding spec receipt: invalid sha256 for {rel}")
            continue
        path = repo_root / rel
        if _is_symlinked(repo_root, rel) or not path.is_file():
            problems.append(f"missing watched numerics/rounding file: {rel}")
            continue
        actual = sha256_bytes(path.read_bytes())
        if digest != actual:
            problems.append(f"stale numerics/rounding spec receipt: {rel} changed since receipt")
    return problems


def _check_coreglass_pack(doc: dict[str, object], coreglass: Path, pin: str) -> list[str]:
    problems: list[str] = []
    head = coreglass_head(coreglass)
    if head != pin:
        problems.append(
            f"stale numerics/rounding spec receipt: Coreglass checkout HEAD {head} != workflow COREGLASS_PIN_SHA {pin}"
        )
    actual_sha, actual_ids = read_numerics_pack(coreglass)
    recorded_sha = doc.get("numerics_pack_sha256")
    if isinstance(recorded_sha, str) and HEX64.fullmatch(recorded_sha) and recorded_sha != actual_sha:
        problems.append(
            f"stale numerics/rounding spec receipt: specs/numerics.json sha256 {actual_sha} != receipt {recorded_sha}"
        )
    if isinstance(doc.get("invariants"), list) and doc["invariants"] != actual_ids:
        problems.append("stale numerics/rounding spec receipt: invariants differ from specs/numerics.json")
    return problems


def receipt_problems(
    receipt: Path,
    workflow: Path,
    repo_root: Path,
    coreglass: Path | None = None,
    today: datetime.date | None = None,
) -> list[str]:
    """Return every problem with *receipt*; empty list means fresh and valid."""
    pin = workflow_pin(workflow)
    doc, fatal = _load_receipt(Path(receipt))
    if fatal or doc is None:
        return fatal
    problems = _check_metadata(doc, pin, today or utc_today())
    problems.extend(_check_watched_files(doc, Path(repo_root)))
    if coreglass is not None:
        problems.extend(_check_coreglass_pack(doc, Path(coreglass), pin))
    return problems


def write_receipt(
    receipt: Path,
    workflow: Path,
    repo_root: Path,
    coreglass: Path,
    today: datetime.date | None = None,
) -> dict[str, object]:
    """Generate and write a fresh numerics/rounding spec receipt from *coreglass* and *repo_root*."""
    pin = workflow_pin(workflow)
    head = coreglass_head(coreglass)
    if head != pin:
        raise ReceiptError(
            f"Coreglass checkout is at {head}, not workflow COREGLASS_PIN_SHA {pin}"
        )
    pack_sha, invariants = read_numerics_pack(coreglass)
    watched = hash_watched_files(Path(repo_root))
    doc: dict[str, object] = {
        "schema": SCHEMA,
        "spec": PACK_SCHEMA,
        "pack": PACK,
        "coreglass_repo": COREGLASS_REPO,
        "coreglass_commit": pin,
        "numerics_pack_sha256": pack_sha,
        "invariants": invariants,
        "refreshed": (today or utc_today()).isoformat(),
        "refresh_days": REFRESH_DAYS,
        "watched_files": watched,
    }
    receipt = Path(receipt)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT,
                        help="JSON receipt pinning Coreglass numerics and rounding specs")
    parser.add_argument("--workflow", type=Path, default=DEFAULT_WORKFLOW,
                        help="workflow file declaring COREGLASS_PIN_SHA")
    parser.add_argument("--repo-root", type=Path, default=ROOT,
                        help="repository root for watched numerics/rounding files")
    parser.add_argument("--coreglass", type=Path,
                        help="pinned Coreglass checkout; when set, verifies specs/numerics.json directly")
    parser.add_argument("--today", type=datetime.date.fromisoformat,
                        help="override UTC date (YYYY-MM-DD) for deterministic checks")
    parser.add_argument("--write-receipt", action="store_true",
                        help="refresh the receipt after reviewing spec or rounding changes (requires --coreglass)")
    args = parser.parse_args(argv)

    try:
        if args.write_receipt:
            if args.coreglass is None:
                raise ReceiptError("--write-receipt requires --coreglass <checkout>")
            doc = write_receipt(args.receipt, args.workflow, args.repo_root, args.coreglass, today=args.today)
            print(
                f"numerics spec receipt gate: wrote fresh receipt to {args.receipt} "
                f"({len(doc['invariants'])} invariants at {str(doc['coreglass_commit'])[:12]})"
            )
            return 0
        problems = receipt_problems(
            args.receipt, args.workflow, args.repo_root, coreglass=args.coreglass, today=args.today
        )
    except (OSError, ReceiptError) as exc:
        print(f"numerics spec receipt gate: FAIL: {exc}", file=sys.stderr)
        return 1

    if problems:
        for problem in problems:
            print(f"numerics spec receipt gate: FAIL: {problem}", file=sys.stderr)
        print(
            f"numerics spec receipt gate: review the spec/rounding diff, then refresh with {REFRESH_CMD}",
            file=sys.stderr,
        )
        return 1

    doc = json.loads(args.receipt.read_text(encoding="utf-8"))
    print(
        f"numerics spec receipt gate: PASS: {len(doc['invariants'])} numerics/rounding invariants "
        f"pinned at {doc['coreglass_commit'][:12]} (refreshed {doc['refreshed']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
