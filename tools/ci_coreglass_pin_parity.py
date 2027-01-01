#!/usr/bin/env python3
"""Fail CI when this repo and omarchy-ane pin different Coreglass commits.

Both repos judge the ANE against one pinned commit of joshuaswarren/coreglass: NeuralSplice holds
its kernels and probes to the spec v1 bundle there (`COREGLASS_PIN_SHA` in
`.github/workflows/coreglass-specs.yaml`), omarchy-ane holds its hardware addresses to the same
pack (`COREGLASS_PIN` in `.github/workflows/coreglass-hw-spec.yml` there). Two different commits
mean the two repos enforce different numerics, anti-hang bounds and ANE hardware addresses: a
driver and a kernel can each pass their own repo's gate while contradicting the other's. This
gate reads omarchy-ane's pin anonymously from the raw workflow on its `main` (no token, like the
coreglass fetch) and fails until one pin is moved to the other in a reviewed change: the pins
move together, or CI stays red.

    python3 tools/ci_coreglass_pin_parity.py [--spec-workflow FILE] [--ane-workflow FILE] [--ane-pin SHA]

Exit 0 when both sides pin the same full 40-hex commit, 1 when the pins diverge or either side
has no readable full commit, 2 when omarchy-ane's pin cannot be fetched, so a network flake does
not read as a divergence.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ANE_REPOSITORY = "joshuaswarren/omarchy-ane"
ANE_WORKFLOW = ".github/workflows/coreglass-hw-spec.yml"
ANE_RAW_URL = f"https://raw.githubusercontent.com/{ANE_REPOSITORY}/main/{ANE_WORKFLOW}"
SPEC_WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "coreglass-specs.yaml"
# The assignment line in either repo: COREGLASS_PIN (omarchy-ane) or COREGLASS_PIN_SHA (here).
# Anchored on both ends, so a shortened pin, the `${#COREGLASS_PIN}` shell uses in the fetched
# workflow and the bundle digest line next to the pin here all fail to match instead of parsing.
PIN = re.compile(r"^\s*COREGLASS_PIN(?:_SHA)?:\s*([0-9a-f]{40})\s*$", re.MULTILINE)
RETRY_SECONDS = 8.0  # backoff before the one rate-limit retry


class GateError(Exception):
    """A pin is missing or malformed, which is divergence by another name."""


def pin_of(text, source):
    """The full Coreglass commit `source` pins, refusing a missing or shortened pin."""
    found = PIN.search(text)
    if not found:
        raise GateError(f"{source} pins no full 40-hex Coreglass commit "
                        f"(COREGLASS_PIN or COREGLASS_PIN_SHA)")
    return found.group(1)


def fetch_ane_workflow(url=ANE_RAW_URL):
    """omarchy-ane's coreglass workflow on `main`, read anonymously with one rate-limit retry."""
    request = Request(url, headers={"User-Agent": "neuralsplice-pin-parity"})
    for attempt in (1, 2):
        try:
            with urlopen(request, timeout=20) as response:
                return response.read().decode("utf-8")
        except HTTPError as exc:
            # Anonymous reads from a shared runner IP are burst-rate-limited (403/429), like the
            # retest gist poll: one backoff retry, then the caller reports "could not determine".
            if exc.code not in (403, 429) or attempt == 2:
                raise
            time.sleep(RETRY_SECONDS)


def compare(spec_pin, ane_pin, spec_source, ane_source, out):
    """0 when the pins are the same full commit, 1 with both sides named when they are not."""
    if spec_pin == ane_pin:
        print(f"coreglass pin parity: PASS: both repos pin {spec_pin}", file=out)
        return 0
    print("coreglass pin parity: FAIL: the repos pin different Coreglass commits", file=out)
    print(f"  {spec_source}: {spec_pin}", file=out)
    print(f"  {ane_source}: {ane_pin}", file=out)
    print("  the two repos must judge the ANE against the same pack: run the lagging repo's",
          file=out)
    print("  Coreglass gate at the other's commit, move its pin there, and land both changes;",
          file=out)
    print("  until the second lands, this gate on the first is red on purpose.", file=out)
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec-workflow", type=Path, default=SPEC_WORKFLOW, metavar="FILE",
                        help="this repo's Coreglass spec workflow (default: the repo's own)")
    parser.add_argument("--ane-workflow", type=Path, metavar="FILE",
                        help="read omarchy-ane's workflow from this file instead of fetching it")
    parser.add_argument("--ane-pin", metavar="SHA",
                        help="use this as omarchy-ane's pin instead of fetching it (wins over "
                             "--ane-workflow)")
    args = parser.parse_args(argv)
    ane_source = f"{ANE_REPOSITORY} main ({ANE_WORKFLOW})"
    spec_source = ("neuralsplice .github/workflows/coreglass-specs.yaml"
                   if args.spec_workflow == SPEC_WORKFLOW else str(args.spec_workflow))
    try:
        spec_pin = pin_of(args.spec_workflow.read_text(encoding="utf-8"), spec_source)
    except (OSError, GateError) as exc:
        print(f"coreglass pin parity: FAIL: {exc}", flush=True)
        return 1
    try:
        if args.ane_pin is not None:
            if not re.fullmatch(r"[0-9a-f]{40}", args.ane_pin):
                raise GateError(f"{args.ane_pin!r} is not a full 40-hex Coreglass commit")
            ane_pin, ane_source = args.ane_pin, "--ane-pin"
        elif args.ane_workflow is not None:
            ane_pin = pin_of(args.ane_workflow.read_text(encoding="utf-8"), str(args.ane_workflow))
        else:
            ane_pin = pin_of(fetch_ane_workflow(), ane_source)
    except GateError as exc:
        print(f"coreglass pin parity: FAIL: {exc}", flush=True)
        return 1
    except (HTTPError, URLError, HTTPException, TimeoutError, OSError) as exc:
        print(f"coreglass pin parity: could not determine omarchy-ane's pin: {exc}", flush=True)
        return 2
    return compare(spec_pin, ane_pin, spec_source, ane_source, out=sys.stdout)


if __name__ == "__main__":
    sys.exit(main())
