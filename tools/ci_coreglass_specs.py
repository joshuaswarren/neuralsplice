#!/usr/bin/env python3
"""Check NeuralSplice kernels and the pinned spec v1 bundle with the Coreglass spec runner.

`coreglass check-specs` reads the spec pack in `specs/` of a coreglass checkout and checks it by
machine, with no GPU: kernel numerics (`numerics.json`), GPU register ceilings
(`gpu-registers.json`), Neural Engine anti-hang bounds (`ane-safety.json`) and ANE hardware
addresses (`ane-hardware.json`). It exits 1 on a violation. This wrapper runs that runner on a
pinned checkout, so a spec the runner rejects fails NeuralSplice CI as well, and it refuses the ways
such a gate could pass without having checked anything:

* the checkout is not the pinned commit, so another bundle was judged;
* the `coreglass` that ran is not the one in the checkout;
* the bundle is not of schema `coreglass/spec-pack/v1`, or has no kernel-numerics,
  anti-hang, GPU-register-ceilings or ANE-hardware pack;
* the spec bundle (`specs/*.json`) is not the reviewed one, by SHA-256: an older bundle is still
  valid, so the runner alone passes a stale pin;
* a registered kernel produces no measurements or the runner does not judge them all;
* the runner passes a planted violation: a rounding vector that is not nearest-even, a bound the
  code contradicts, an output 2 ULP from its reference, a watchdog range no value is within, a
  timeout the driver refuses, a watchdog petted less than twice per timeout, a metric that was
  never measured, a recovery logged before the timeout it recovers from, a shared-memory budget
  the code contradicts, a kernel that spills, a register count that evicts warps, an ANE engine
  at an address the chip does not have.

    python3 tools/ci_coreglass_specs.py --coreglass DIR [--pin SHA] [--specs-sha256 HEX] [--report FILE]

Exit 0 when the bundle and kernel observations hold and every planted violation is rejected, 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPOSITORY = "joshuaswarren/coreglass"
PACK_SCHEMA = "coreglass/spec-pack/v1"
EVIDENCE_SCHEMA = "coreglass/spec-evidence/v1"
REPORT_SCHEMA = "coreglass/spec-check/v1"
RUNNER = Path("coreglass") / "spec_check.py"
NATIVE = Path(__file__).resolve().parents[1] / "layer-splice" / "native"

# pack -> what it bounds. These are the checks this gate exists for, so a bundle without one of them
# has not run it. Any other pack is listed under its own name, and still fails the job.
ROLES = {"numerics": "kernel numerics", "ane-safety": "anti-hang", "gpu-registers": "GPU register ceilings",
         "ane-hardware": "ANE hardware"}
REQUIRED = ("numerics", "ane-safety", "gpu-registers", "ane-hardware")


class GateError(Exception):
    """The gate cannot vouch for what it was about to check."""


def q4_f16_row(folder):
    """Measure the worker's fp16 logits kernel. Coreglass computes the expected bits."""
    source = Path(__file__).with_name("coreglass_q4_f16.cpp")
    exe = folder / "q4-f16"
    subprocess.run(["c++", "-std=c++17", "-O2", "-I", str(NATIVE), str(source), "-o", str(exe)],
                   check=True, timeout=90)
    run = subprocess.run([str(exe)], check=True, stdout=subprocess.PIPE, text=True, timeout=10)
    return [{"invariant": "RND-F16-NEAREST-EVEN", "input": value, "bits": bits}
            for value, bits in (line.split() for line in run.stdout.splitlines())]


# Each probe runs against this checkout, never a cached receipt or the pinned runner's tree.
REGISTERED_KERNELS = {"ls_q4_f16_row": q4_f16_row}


def kernel_evidence(folder):
    observations = []
    for name, probe in REGISTERED_KERNELS.items():
        try:
            rows = probe(folder)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise GateError(f"could not measure {name}: {exc}") from exc
        if not rows:
            raise GateError(f"{name} produced no observations")
        observations.extend({"note": name, **row} for row in rows)
    if not observations:
        raise GateError("no registered kernels")
    return observations


# A planted violation goes into a copy of one spec file (edit) or into a file of evidence
# (observation). The runner must report it as `kind`, under `invariant`.

def _not_nearest_even(row):
    row["vectors"][0]["bits"] = "0x3c01"  # 0x1.002p+0 is stored as 0x3c00 in fp16


def _looser_kl_ceiling(row):
    row["metrics"]["kl_nats"]["max"] = 0.02  # coreglass.gate enforces 0.01


def _empty_watchdog_range(row):
    row["metrics"]["wdt_timeout_sec"]["max"] = 4  # min stays 5


def _larger_smem_budget(row):
    row["metrics"]["smem_bytes"]["max"] = 65536  # coreglass.gate enforces 49152


class Control:
    def __init__(self, pack, planted, kind, invariant, edit=None, observation=None):
        self.pack, self.planted, self.kind, self.invariant = pack, planted, kind, invariant
        self.edit, self.observation = edit, observation

    def install(self, specs, folder):
        """(specs folder, evidence file) for the runner: an edited copy of `specs`, or `specs` and
        the planted evidence."""
        if self.edit is None:
            evidence = folder / "evidence.json"
            doc = {"schema": EVIDENCE_SCHEMA, "observations": [{"invariant": self.invariant, **self.observation}]}
            evidence.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
            return specs, evidence
        copied = folder / "specs"
        shutil.copytree(specs, copied)
        path = copied / f"{self.pack}.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        row = next((r for r in doc["invariants"] if r.get("id") == self.invariant), None)
        if row is None:
            raise GateError(f"{self.pack}.json has no {self.invariant}: rewrite this control for the new pin")
        self.edit(row)
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return copied, None


PLANTED = (
    Control("numerics", "an fp16 rounding vector that is not the nearest number, ties to even",
            "pack", "RND-F16-NEAREST-EVEN", edit=_not_nearest_even),
    Control("numerics", "a KL ceiling of 0.02 nats, which the code that enforces it does not have",
            "drift", "NUM-KL-TOP-K", edit=_looser_kl_ceiling),
    Control("numerics", "an output 2 ULP from its reference in fp16", "evidence", "NUM-ULP-ACCURACY",
            observation={"dtype": "f16", "candidate": [1.0], "reference": [1.001953125]}),
    Control("ane-safety", "a watchdog range of 5 to 4 seconds, which no value is within",
            "pack", "ANE-WDT-TIMEOUT-RANGE", edit=_empty_watchdog_range),
    Control("ane-safety", "a task-manager timeout of 50 ms, under the 100 ms the driver refuses",
            "evidence", "ANE-TM-TIMEOUT-RANGE", observation={"values": {"tm_timeout_ms": 50}}),
    Control("ane-safety", "a watchdog petted every 16 s against a 30 s timeout: less than twice",
            "evidence", "ANE-WDT-PET-INTERVAL",
            observation={"values": {"ping_interval_sec": 16, "wdt_timeout_sec": 30}}),
    Control("ane-safety", "an abort latency with nothing measured, which must not read as 0",
            "evidence", "ANE-TM-ABORT-LATENCY", observation={"values": {}}),
    Control("ane-safety", "a recovery logged before the timeout it recovers from",
            "evidence", "ANE-TM-RECOVERY",
            observation={"lines": ["ane: tm recovered: idle", "ane: tm completion failed: -110"]}),
    Control("gpu-registers", "a shared-memory budget of 64 KiB, which the code that enforces it does not have",
            "drift", "GPU-SMEM-BUDGET", edit=_larger_smem_budget),
    Control("gpu-registers", "a CUDA kernel that spills 8 bytes", "evidence", "GPU-SPILL-NVIDIA",
            observation={"values": {"spill_stores_bytes": 8, "spill_loads_bytes": 0}}),
    Control("gpu-registers", "a kernel of 48 registers on sm_86, which keeps every warp with up to 40",
            "evidence", "GPU-OCC-NVIDIA", observation={"class": "sm_86", "registers": 48}),
    Control("ane-hardware", "a T8103 engine node 0x4000 below its address, 0x26bc04000",
            "evidence", "ANE-DT-ENGINE-T8103", observation={"values": {"engine_base": 0x26bc00000}}),
)


def run_runner(python, checkout, specs, evidence=None):
    """The runner's exit code, its report (None when it printed none) and its stderr."""
    command = [python, "-m", "coreglass", "check-specs", "--specs", str(specs), "--json"]
    if evidence is not None:
        command.insert(4, str(evidence))
    run = subprocess.run(command, cwd=checkout, capture_output=True, text=True)
    try:
        report = json.loads(run.stdout)
    except ValueError:
        report = None
    return run.returncode, report, run.stderr.strip()


def bundle(specs):
    """pack -> (file, invariant ids) of the spec files, refusing one that is not of the v1 schema."""
    files = sorted(specs.glob("*.json"))
    if not files:
        raise GateError(f"{specs}: no spec files")
    table = {}
    for path in files:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise GateError(f"{path.name} is not JSON: {exc}") from exc
        rows = doc.get("invariants") if isinstance(doc, dict) else None
        if (not isinstance(doc, dict) or doc.get("schema") != PACK_SCHEMA or not isinstance(doc.get("pack"), str)
                or not isinstance(rows, list) or not rows):
            raise GateError(f"{path.name} is not a {PACK_SCHEMA} file: this is not the spec v1 bundle")
        if doc["pack"] in table:
            raise GateError(f"{path.name} claims the pack {doc['pack']} that {table[doc['pack']][0]} also claims")
        table[doc["pack"]] = (path.name, [row.get("id", "?") if isinstance(row, dict) else "?" for row in rows])
    return table


def bundle_digest(specs):
    """The SHA-256 of the spec bundle the runner reads: one line per `specs/*.json` file, sorted by
    name, each the file name and the SHA-256 of its bytes."""
    lines = "".join(f"{path.name} {hashlib.sha256(path.read_bytes()).hexdigest()}\n"
                    for path in sorted(specs.glob("*.json")))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def commit_of(checkout, pin):
    """The commit the checkout is at, which must be the pin when one is given."""
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True)
    commit = head.stdout.strip() if head.returncode == 0 else None
    if pin is not None and commit != pin:
        raise GateError(f"{checkout.name} is at {commit or 'no commit'}, not at the pinned {pin or '(empty pin)'}")
    return commit


def runner_file(python, checkout):
    """The package the runner is imported from, which must be the checkout's own."""
    probe = subprocess.run([python, "-c", "import coreglass; print(coreglass.__file__ or '')"],
                           cwd=checkout, capture_output=True, text=True)
    if probe.returncode != 0 or not probe.stdout.strip():
        why = (probe.stderr or probe.stdout).strip().splitlines()[-1:] or ["it does not import"]
        raise GateError(f"{checkout} has no coreglass to run: {why[0]}")
    origin = Path(probe.stdout.strip()).resolve()
    if not origin.is_relative_to(checkout.resolve()):
        raise GateError(f"the coreglass that would run is {origin}, not the one in {checkout}")
    return origin


def read_report(report):
    """The report as this gate reads it, or a GateError when the runner printed something else."""
    packs = report.get("packs") if isinstance(report, dict) else None
    counted = report.get("invariants") if isinstance(report, dict) else None
    if (not isinstance(report, dict) or report.get("schema") != REPORT_SCHEMA
            or not isinstance(report.get("violations"), list) or not isinstance(report.get("ok"), bool)
            or type(counted) is not int or counted < 0 or not isinstance(packs, list)):
        raise GateError(f"the runner printed no {REPORT_SCHEMA} report")
    if not all(isinstance(row, dict) for row in report["violations"] + packs):
        raise GateError("the report lists a violation or a pack that is not an object")
    if report["ok"] != (not report["violations"]):
        raise GateError("the report's ok does not follow from its violations")
    return report


def rejected(control, code, report, err):
    """The violation the runner reported for a planted one, or a GateError when it did not.

    Only exit 1 on a readable report that is not ok, and that names this violation of this kind,
    counts: an exit 0 with a violation listed, a report about something else, a failure for another
    reason, and a usage error are not the runner rejecting what was planted."""
    if code != 1:
        why = f"it exited {code}{': ' + err[:300] if err else ''}"
    else:
        try:
            report = read_report(report)
        except GateError as exc:
            why = f"it exited 1 and {exc}"
        else:
            found = [v for v in report["violations"]
                     if v.get("kind") == control.kind and v.get("invariant") == control.invariant]
            if found:
                return found[0]
            why = (f"it failed for another reason: {json.dumps(report['violations'])[:300]}"
                   if not report["ok"] else "it exited 1 on a report that says ok")
    raise GateError(f"the runner did not reject a planted violation, so the gate is vacuous: "
                    f"{control.pack}: {control.planted} ({control.invariant}); {why}")


def about(report, table):
    """Whether the report is about the bundle that was read: the same packs by file and, when it
    says ok, as many valid invariants as the pack holds rows."""
    named = {p.get("pack"): p.get("file") for p in report["packs"]}
    read = {pack: file for pack, (file, _) in table.items()}
    if len(report["packs"]) != len(table) or named != read:
        listed = lambda packs: ", ".join(f"{pack} ({file})" for pack, file in sorted(packs.items(), key=str)) or "no pack"
        raise GateError(f"the report is not about the bundle that was read: it names {listed(named)}; "
                        f"the bundle is {listed(read)}")
    rows = sum(len(ids) for _, ids in table.values())
    if report["ok"] and report["invariants"] != rows:
        raise GateError(f"the report says ok with {report['invariants']} valid invariants; the bundle has {rows} rows")


def gate(checkout, pin=None, report_file=None, python=sys.executable, out=sys.stdout, specs_sha256=None):
    """Run the spec runner on the registered kernels and the pinned bundle, then check the controls."""
    def say(text=""):
        print(text, file=out, flush=True)

    checkout = Path(checkout).resolve()
    specs, runner = checkout / "specs", checkout / RUNNER
    if not runner.is_file():
        raise GateError(f"{checkout} has no {RUNNER}: this commit predates the spec runner")
    commit = commit_of(checkout, pin)
    origin = runner_file(python, checkout)
    table = bundle(specs)
    missing = [pack for pack in REQUIRED if pack not in table]
    if missing:
        raise GateError(f"the bundle has no {', '.join(missing)} pack, so the checks this gate exists for "
                        f"did not run")
    if specs_sha256 is not None:
        digest = bundle_digest(specs)
        if digest != specs_sha256:
            raise GateError(f"stale spec bundle: specs/*.json at this pin hash to {digest}, not the reviewed "
                            f"{specs_sha256}; review the bundle's diff at the pin, then refresh the digest")
    version = subprocess.run([python, "--version"], capture_output=True, text=True).stdout.strip()
    say(f"coreglass spec gate: {REPOSITORY} at {commit or 'an unversioned tree'}"
        f"{', the pinned commit' if pin else ''}, {version}, "
        f"runner {origin.parent.relative_to(checkout.resolve())} (python -m coreglass check-specs)")

    with tempfile.TemporaryDirectory(prefix="coreglass-kernels-") as tmp:
        evidence = Path(tmp) / "evidence.json"
        observations = kernel_evidence(Path(tmp))
        say(f"registered kernels: {', '.join(REGISTERED_KERNELS)} ({len(observations)} observations)")
        evidence.write_text(json.dumps({"schema": EVIDENCE_SCHEMA, "observations": observations}), encoding="utf-8")
        code, held, err = run_runner(python, checkout, specs, evidence)
    if code != 0 and held is None:
        raise GateError(f"check-specs did not run (exit {code}): {err[-600:]}")
    held = read_report(held)
    say(f"coreglass spec runner: check-specs on {len(table)} spec files of {PACK_SCHEMA}; "
        f"report {held['schema']}")
    counts = {p.get("pack"): p.get("invariants") for p in held["packs"] if isinstance(p, dict)}
    for pack in [p for p in ROLES if p in table] + sorted(set(table) - set(ROLES)):
        file, ids = table[pack]
        bad = [v for v in held["violations"] if str(v.get("where", "")).startswith(file + ":")]
        say(f"  {ROLES.get(pack, 'pack'):<22}{file:<22}{counts.get(pack) or 0:>2} invariants  "
            f"{'ok' if not bad else str(len(bad)) + ' VIOLATED'}")
        say(f"    {' '.join(ids)}")
    if report_file:
        Path(report_file).write_text(json.dumps(held, indent=2) + "\n", encoding="utf-8")
    kernels = {f"observations[{i}]": row["note"] for i, row in enumerate(observations)}
    for v in held["violations"]:
        where = str(v.get("where"))
        if where in kernels:
            where = f"{kernels[where]}, {where}"
        say(f"    [{v.get('kind')}] {v.get('invariant')} ({where}): {v.get('detail')}")
    if code != 0 or not held["ok"]:
        subject = "kernel evidence" if any(v.get("kind") == "evidence" for v in held["violations"]) else "the bundle"
        raise GateError(f"check-specs rejected {subject} (exit {code}): {len(held['violations'])} "
                        f"violation{'s' if len(held['violations']) != 1 else ''}")
    about(held, table)
    expected = [{"observation": i, "invariant": row["invariant"], "ok": True}
                for i, row in enumerate(observations)]
    if held.get("evidence") != str(evidence) or held.get("observations") != expected:
        raise GateError("the runner did not confirm every registered kernel observation")

    say(f"  planted violations, each of which must fail the pipeline: {len(PLANTED)}")
    with tempfile.TemporaryDirectory(prefix="coreglass-spec-gate-") as tmp:
        for control in PLANTED:
            folder = Path(tmp) / control.invariant.lower()
            folder.mkdir()
            try:
                planted_specs, evidence = control.install(specs, folder)
            except GateError as exc:
                raise GateError(f"cannot plant a violation: {exc}") from exc
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise GateError(f"cannot plant {control.invariant}: {exc!r}; rewrite this control for the "
                                f"new pin") from exc
            code, report, err = run_runner(python, checkout, planted_specs, evidence)
            found = rejected(control, code, report, err)
            say(f"    rejected  {ROLES.get(control.pack, control.pack):<22}{control.kind:<9}{control.invariant}")
            say(f"      planted: {control.planted}")
            say(f"      runner:  [{found.get('kind')}] ({found.get('where')}): {found.get('detail')}")
    say(f"coreglass spec gate: PASS ({held['invariants']} invariants hold at {(commit or '?')[:12]}; "
        f"{len(PLANTED)} planted violations rejected)")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coreglass", type=Path, required=True,
                        help=f"a checkout of {REPOSITORY}: its specs/ folder and its runner")
    parser.add_argument("--pin", metavar="SHA",
                        help="the commit the checkout must be at; CI passes the workflow's pin")
    parser.add_argument("--specs-sha256", metavar="HEX",
                        help="the SHA-256 the specs/*.json bundle must have; CI passes the workflow's digest")
    parser.add_argument("--report", type=Path, metavar="FILE",
                        help="also write the runner's report of the bundle to this file")
    args = parser.parse_args(argv)
    try:
        return gate(args.coreglass, args.pin, args.report, out=sys.stdout,
                    specs_sha256=args.specs_sha256)
    except GateError as exc:
        print(f"coreglass spec gate: FAIL: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
