#!/usr/bin/env python3
"""Fail CI when a Lean kernel-proof receipt is missing or stale.

Every proof under ``formal/lean/NeuralSplice/Proofs`` is pinned by SHA-256 in
``formal/lean/kernel-proof-receipts.json``. The pin is the receipt: changing a
proof without deliberately refreshing it is stale, adding a proof without a pin
leaves that proof without a receipt, and deleting either side is incomplete.
The check is deliberately small and deterministic so it can run on every pull
request, including one that cannot or need not build the Lean toolchain.

After reviewing an intentional proof change, refresh the pins with::

    python3 tools/ci_coreglass_kernel_proofs.py --write-manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUITE = ROOT / "formal" / "lean" / "NeuralSplice" / "Proofs"
DEFAULT_MANIFEST = ROOT / "formal" / "lean" / "kernel-proof-receipts.json"
SCHEMA = "neuralsplice/coreglass-kernel-proof-receipts/v1"
SHA256 = re.compile(r"[0-9a-f]{64}")


class ReceiptError(Exception):
    """The receipt gate could not inspect the checkout."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def proof_files(suite: Path, allow_empty: bool = False) -> dict[str, Path]:
    """All Lean proof files in *suite*, keyed by their portable relative names."""
    suite = Path(suite)
    if not suite.is_dir():
        raise ReceiptError(f"kernel proof suite is missing: {suite}")
    if suite.is_symlink():
        raise ReceiptError(f"kernel proof suite must be a real directory, not a symlink: {suite}")
    files = {}
    symlinks = []
    for path in suite.rglob("*.lean"):
        nested = suite
        symlinked = path.is_symlink()
        for part in path.relative_to(suite).parts[:-1]:
            nested /= part
            symlinked = symlinked or nested.is_symlink()
        if symlinked:
            symlinks.append(path.relative_to(suite).as_posix())
        elif path.is_file():
            files[path.relative_to(suite).as_posix()] = path
    if symlinks:
        raise ReceiptError("kernel proofs must be regular files, not symlinks: " + ", ".join(sorted(symlinks)))
    if not files and not allow_empty:
        raise ReceiptError(f"no Lean kernel proof files under {suite}")
    return dict(sorted(files.items()))


def valid_receipt_name(name: str) -> bool:
    if not name or name.startswith("/") or "\\" in name or not name.endswith(".lean"):
        return False
    parts = name.split("/")
    return all(part not in ("", ".", "..") for part in parts)


def _object_without_duplicate_keys(pairs):
    """A dict that refuses a repeated JSON key instead of silently keeping the last one."""
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate key {key!r}")
        seen[key] = value
    return seen


def load_manifest(manifest: Path) -> tuple[dict[str, str], list[str], bool]:
    """The valid pins in *manifest*, its format problems, and whether it is unusable outright.

    A fatal problem means no pin could be trusted, so the gate reports only that instead of
    also listing every proof as unreceipted.
    """
    manifest = Path(manifest)
    if not manifest.is_file():
        return {}, [f"missing kernel proof receipt manifest: {manifest}"], True
    try:
        doc = json.loads(manifest.read_text(encoding="utf-8"),
                         object_pairs_hook=_object_without_duplicate_keys)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return {}, [f"invalid kernel proof receipt manifest: {manifest}: {exc}"], True
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return {}, [f"invalid kernel proof receipt manifest: {manifest}: schema must be {SCHEMA}"], True
    raw = doc.get("proofs")
    if not isinstance(raw, dict) or not raw:
        return {}, [f"invalid kernel proof receipt manifest: {manifest}: proofs must be a non-empty object"], True

    pins = {}
    problems = []
    for name, digest in sorted(raw.items()):
        if not valid_receipt_name(name):
            problems.append(f"invalid kernel proof receipt path: {name!r}")
            continue
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            problems.append(f"invalid kernel proof receipt digest: {name}")
            continue
        pins[name] = digest
    return pins, problems, False


def manifest_problems(suite: Path, manifest: Path) -> list[str]:
    """Missing, stale, dangling or malformed kernel-proof receipts."""
    pins, problems, fatal = load_manifest(manifest)
    if fatal:
        return problems
    files = proof_files(suite, allow_empty=True)

    for name, path in files.items():
        digest = pins.get(name)
        if digest is None:
            problems.append(f"missing kernel proof receipt: {name}")
        elif digest != sha256(path):
            problems.append(f"stale kernel proof receipt: {name}")
    for name in pins:
        if name not in files:
            problems.append(f"missing kernel proof for receipt: {name}")
    return problems


def write_manifest(suite: Path, manifest: Path) -> int:
    """Pin every current proof file and return the number of receipts written."""
    files = proof_files(suite)
    doc = {
        "schema": SCHEMA,
        "proofs": {name: sha256(path) for name, path in sorted(files.items())},
    }
    manifest = Path(manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return len(files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE,
                        help="directory containing the Lean kernel proofs")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="JSON receipt manifest pinning those proofs")
    parser.add_argument("--write-manifest", action="store_true",
                        help="refresh the manifest after the proof changes have been reviewed")
    args = parser.parse_args(argv)

    try:
        if args.write_manifest:
            count = write_manifest(args.suite, args.manifest)
            print(f"kernel proof receipt gate: wrote {count} fresh receipt(s) to {args.manifest}")
            return 0
        problems = manifest_problems(args.suite, args.manifest)
    except (OSError, ReceiptError) as exc:
        print(f"kernel proof receipt gate: FAIL: {exc}", file=sys.stderr)
        return 1

    if problems:
        for problem in problems:
            print(f"kernel proof receipt gate: FAIL: {problem}", file=sys.stderr)
        print("kernel proof receipt gate: review the proof diff, then refresh reviewed pins with "
              "python3 tools/ci_coreglass_kernel_proofs.py --write-manifest", file=sys.stderr)
        return 1
    count = len(proof_files(args.suite))
    print(f"kernel proof receipt gate: PASS: {count} fresh receipt(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
