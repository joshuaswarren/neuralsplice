#!/usr/bin/env python3
"""The Coreglass spec gate (tools/ci_coreglass_specs.py): what it accepts, and every way it must refuse.

Hermetic. A stand-in for `coreglass check-specs` keeps the command contract (a JSON report of schema
coreglass/spec-check/v1, exit 1 on a violation) over a small bundle of the v1 schema, so these tests
cover the gate, not Coreglass. The real runner runs on the real bundle in
.github/workflows/coreglass-specs.yaml; to run it here, point COREGLASS_CHECKOUT at a checkout.
"""

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import ci_coreglass_specs as gate

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "coreglass-specs.yaml"
SCHEMA = "coreglass/spec-pack/v1"

NUMERICS = {
    "schema": SCHEMA, "pack": "numerics", "title": "Bit parity, ULP tolerances and rounding contracts",
    "invariants": [
        {"id": "NUM-KL-TOP-K", "kind": "limits", "statement": "top-k KL ceiling", "prov": "policy", "source": "stand-in",
         "metrics": {"kl_nats": {"min": 0, "max": 0.01}, "top_k": {"min": 20, "max": 20}},
         "code": {"coreglass.gate:DEFAULT_KL_MAX": "@metrics.kl_nats.max",
                  "coreglass.gate:DEFAULT_KL_TOP_K": "@metrics.top_k.max"}},
        {"id": "NUM-ULP-ACCURACY", "kind": "ulp", "statement": "1 ULP of the reference", "prov": "policy",
         "source": "stand-in", "dtypes": ["f32", "f16", "bf16"], "max_ulp": 1},
        {"id": "RND-F16-NEAREST-EVEN", "kind": "rounding", "statement": "fp16 nearest, ties to even",
         "prov": "documented", "source": "stand-in", "format": "f16", "mode": "nearest-even",
         "vectors": [{"input": "0x1.002p+0", "bits": "0x3c00"}, {"input": "0x1.0020000000001p+0", "bits": "0x3c01"}]},
    ],
}
ANE_SAFETY = {
    "schema": SCHEMA, "pack": "ane-safety", "title": "Neural Engine safety and anti-hang bounds",
    "invariants": [
        {"id": "ANE-TM-TIMEOUT-RANGE", "kind": "limits", "statement": "tm_timeout_ms range", "prov": "documented",
         "source": "stand-in", "metrics": {"tm_timeout_ms": {"min": 100, "max": 10000}}},
        {"id": "ANE-TM-ABORT-LATENCY", "kind": "limits", "statement": "abort in under 2 s, not wedged",
         "prov": "documented", "source": "stand-in",
         "metrics": {"abort_ms": {"min": 0, "below": 2000}, "wedged": {"min": 0, "max": 0}}},
        {"id": "ANE-TM-RECOVERY", "kind": "sequence", "statement": "the log of a recovery, in order",
         "prov": "documented", "source": "stand-in",
         "in_order": ["tm completion failed: -110", "tm recovered: idle"], "forbid": ["recovery deferred"]},
        {"id": "ANE-WDT-TIMEOUT-RANGE", "kind": "limits", "statement": "watchdog range", "prov": "documented",
         "source": "stand-in", "metrics": {"wdt_timeout_sec": {"min": 5, "max": 120}}},
        {"id": "ANE-WDT-PET-INTERVAL", "kind": "relation", "statement": "petted twice per timeout",
         "prov": "documented", "source": "stand-in",
         "left": "ping_interval_sec", "right": "wdt_timeout_sec", "max_ratio": 0.5},
    ],
}
GPU_REGISTERS = {
    "schema": SCHEMA, "pack": "gpu-registers", "title": "GPU register ceilings",
    "invariants": [
        {"id": "GPU-SMEM-BUDGET", "kind": "limits", "statement": "48 KiB of shared memory", "prov": "policy",
         "source": "stand-in", "metrics": {"smem_bytes": {"min": 0, "max": 49152}},
         "code": {"coreglass.gate:DEFAULT_SMEM_BUDGET": "@metrics.smem_bytes.max"}},
        {"id": "GPU-SPILL-NVIDIA", "kind": "limits", "statement": "no spills", "prov": "policy", "source": "stand-in",
         "metrics": {"spill_stores_bytes": {"min": 0, "max": 0}, "spill_loads_bytes": {"min": 0, "max": 0}}},
        {"id": "GPU-OCC-NVIDIA", "kind": "occupancy", "statement": "every warp stays resident", "prov": "documented",
         "source": "stand-in", "full_occupancy_registers": {"86": 40}},
    ],
}
ANE_HARDWARE = {
    "schema": SCHEMA, "pack": "ane-hardware", "title": "ANE hardware address facts per chip",
    "invariants": [
        {"id": "ANE-DT-ENGINE-T8103", "kind": "limits", "statement": "T8103 engine node address",
         "prov": "documented", "source": "stand-in",
         "metrics": {"engine_base": {"min": 0x26bc04000, "max": 0x26bc04000}}},
    ],
}
STAND_IN_FILES = {"numerics.json": NUMERICS, "ane-safety.json": ANE_SAFETY, "gpu-registers.json": GPU_REGISTERS,
                  "ane-hardware.json": ANE_HARDWARE}
INVARIANTS = sum(len(pack["invariants"]) for pack in STAND_IN_FILES.values())



# The command contract of `coreglass check-specs`, with six of its kinds. Marker files beside the
# stand-in bend it the way a broken or lying runner would bend it:
#   BLIND                passes everything, planted or not
#   NO_REPORT            prints no report
#   EVIDENCE_CRASHES     refuses an evidence file with a usage error (exit 2)
#   WRONG_KIND           reports an evidence violation under another kind
#   EXIT0_WITH_VIOLATION lists the violation and still exits 0
#   LIES_ABOUT_BUNDLE    reports one pack of a four-pack bundle
#   MISCOUNTS            reports too few valid invariants
#   DROPS_RESULT         silently omits the last kernel verdict
STAND_IN = '''
"""A stand-in for coreglass check-specs: the same command and report, six of its kinds."""
import argparse
import importlib
import json
import struct
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
FORMS = {"f16": (">e", ">H"), "f32": (">f", ">I")}


def stored(value, fmt):
    pack, unpack = FORMS[fmt]
    try:
        return struct.unpack(unpack, struct.pack(pack, value))[0]
    except OverflowError:
        return stored(float("inf") if value > 0 else -float("inf"), fmt)


def against_itself(inv):
    if inv["kind"] == "rounding":
        return [f"vectors[{i}]: {v['input']} is stored as {stored(float.fromhex(v['input']), inv['format']):#x}, "
                f"not {v['bits']}"
                for i, v in enumerate(inv["vectors"])
                if stored(float.fromhex(v["input"]), inv["format"]) != int(v["bits"], 16)]
    if inv["kind"] == "limits":
        return [f"metrics.{name}: no number is within these bounds"
                for name, bounds in inv["metrics"].items()
                if "min" in bounds and "max" in bounds and bounds["min"] > bounds["max"]]
    return []


def against_the_code(inv):
    out = []
    for target, field in inv.get("code", {}).items():
        module, name = target.split(":")
        want = inv
        for part in field[1:].split("."):
            want = want[part]
        have = getattr(importlib.import_module(module), name)
        if have != want:
            out.append(f"{target} is {have!r} in the code and {want!r} in the spec")
    return out


def against_evidence(inv, obs):
    if inv["kind"] == "rounding":
        expected = stored(float.fromhex(obs["input"]), inv["format"])
        return [] if int(obs["bits"], 16) == expected else [f"nearest-even gives {expected:#x}"]
    if inv["kind"] == "limits":
        out = [f"{name}: not measured" for name in inv["metrics"] if name not in obs["values"]]
        for name, bounds in inv["metrics"].items():
            value = obs["values"].get(name)
            out += [f"{name} is {value}; {side} {bounds[side]}" for side in ("min", "max")
                    if value is not None and side in bounds
                    and (value < bounds[side] if side == "min" else value > bounds[side])]
        return out
    if inv["kind"] == "relation":
        values = obs["values"]
        if values[inv["left"]] > inv["max_ratio"] * values[inv["right"]]:
            return [f"{inv['left']} is {values[inv['left']]}, more than {inv['max_ratio']} x {inv['right']}"]
        return []
    if inv["kind"] == "sequence":
        at, out = 0, []
        for wanted in inv["in_order"]:
            found = next((i for i in range(at, len(obs["lines"])) if wanted in obs["lines"][i]), None)
            if found is None:
                out.append(f"no line with {wanted!r} after the lines before it")
                break
            at = found + 1
        return out
    if inv["kind"] == "occupancy":
        most = inv["full_occupancy_registers"][obs["class"].removeprefix("sm_")]
        return [] if obs["registers"] <= most else [f"{obs['registers']} registers; up to {most} leave all resident"]
    if inv["kind"] == "ulp":
        pack, unpack = FORMS[obs["dtype"]]
        bits = [struct.unpack(unpack, struct.pack(pack, x))[0] for x in (obs["candidate"][0], obs["reference"][0])]
        return [] if abs(bits[0] - bits[1]) <= inv["max_ulp"] else [
            f"[0]: {obs['candidate'][0]!r} and {obs['reference'][0]!r} are {abs(bits[0] - bits[1])} ULP apart in "
            f"{obs['dtype']}; at most {inv['max_ulp']}"]
    return ["unknown kind"]


def main():
    parser = argparse.ArgumentParser(prog="coreglass")
    parser.add_argument("command")
    parser.add_argument("evidence", nargs="?")
    parser.add_argument("--specs", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.command != "check-specs":
        sys.exit("usage: coreglass: unknown command " + args.command)
    blind = (PACKAGE / "BLIND").exists()
    if (PACKAGE / "NO_REPORT").exists():
        print("nothing to report")
        sys.exit(0)
    if args.evidence and (PACKAGE / "EVIDENCE_CRASHES").exists():
        print("usage: coreglass check-specs: cannot read this evidence file", file=sys.stderr)
        sys.exit(2)
    evidence_kind = "unjudged" if (PACKAGE / "WRONG_KIND").exists() else "evidence"
    invariants, violations, packs = {}, [], []
    for path in sorted(Path(args.specs).glob("*.json")):
        doc = json.loads(path.read_text())
        packs.append({"file": path.name, "pack": doc["pack"], "invariants": 0})
        for i, inv in enumerate(doc["invariants"]):
            where = f"{path.name}: invariants[{i}]"
            problems = [] if blind else against_itself(inv)
            violations += [{"kind": "pack", "invariant": inv["id"], "where": where, "detail": p} for p in problems]
            violations += [{"kind": "drift", "invariant": inv["id"], "where": where, "detail": d}
                           for d in against_the_code(inv)] if not problems else []
            if not problems:
                invariants[inv["id"]] = inv
                packs[-1]["invariants"] += 1
    results = []
    if args.evidence:
        for i, obs in enumerate(json.loads(Path(args.evidence).read_text())["observations"]):
            inv = invariants.get(obs.get("invariant"))
            problems = ["it names no invariant of the pack"] if inv is None else against_evidence(inv, obs)
            if blind:
                problems = []
            results.append({"observation": i, "invariant": obs["invariant"], "ok": not problems})
            violations += [{"kind": evidence_kind, "invariant": obs.get("invariant"), "where": f"observations[{i}]",
                            "detail": p} for p in problems]
    if (PACKAGE / "LIES_ABOUT_BUNDLE").exists():
        packs = packs[:1]
    if (PACKAGE / "DROPS_RESULT").exists():
        results = results[:-1]
    report = {"schema": "coreglass/spec-check/v1", "specs": args.specs, "packs": packs,
              "invariants": 1 if (PACKAGE / "MISCOUNTS").exists() else len(invariants),
              "evidence": args.evidence, "observations": results, "violations": violations, "ok": not violations}
    print(json.dumps(report))
    sys.exit(0 if report["ok"] or (PACKAGE / "EXIT0_WITH_VIOLATION").exists() else 1)


if __name__ == "__main__":
    main()
'''


def write_spec(checkout, name, doc):
    (checkout / "specs" / name).write_text(json.dumps(doc, indent=2) + "\n")


@pytest.fixture
def runner_checkout(tmp_path):
    """A stand-in coreglass checkout: a git commit that holds a small v1 bundle and the stand-in runner."""
    root = tmp_path / "coreglass"
    pkg = root / "coreglass"
    pkg.mkdir(parents=True)
    (root / "specs").mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "__main__.py").write_text(STAND_IN)
    (pkg / "spec_check.py").write_text("# the runner module of the pinned commit\n")
    (pkg / "gate.py").write_text("DEFAULT_KL_MAX = 0.01\nDEFAULT_KL_TOP_K = 20\nDEFAULT_SMEM_BUDGET = 49152\n")
    for name, doc in STAND_IN_FILES.items():
        write_spec(root, name, doc)
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "-c", "user.name=stand-in", "-c", "user.email=stand-in@example.org", "commit", "-qm", "stand-in")
    return root


@pytest.fixture
def checkout(runner_checkout, monkeypatch):
    # Don't compile C++ for each runner fault. The kernel regression test uses the real registry.
    sample = {"invariant": "NUM-ULP-ACCURACY", "dtype": "f16", "candidate": [1.0], "reference": [1.0]}
    monkeypatch.setattr(gate, "REGISTERED_KERNELS", {"sample": lambda folder: [sample]})
    return runner_checkout


def git(checkout, *args):
    return subprocess.run(["git", "-C", str(checkout), *args], check=True, capture_output=True, text=True).stdout.strip()


def attempt(checkout, pin=None, **kwargs):
    """(exit code or None, the log) of one run of the gate, whether it passes or raises."""
    out = io.StringIO()
    try:
        return gate.gate(checkout, pin, out=out, **kwargs), out.getvalue()
    except gate.GateError as exc:
        return None, out.getvalue() + f"\nFAIL: {exc}"


def test_a_bundle_that_holds_passes_and_the_log_names_what_ran(checkout):
    code, log = attempt(checkout)
    assert code == 0
    assert "kernel numerics       numerics.json          3 invariants  ok" in log
    assert "anti-hang             ane-safety.json        5 invariants  ok" in log
    assert "GPU register ceilings gpu-registers.json     3 invariants  ok" in log
    assert "NUM-KL-TOP-K NUM-ULP-ACCURACY RND-F16-NEAREST-EVEN" in log
    assert f"planted violations, each of which must fail the pipeline: {len(gate.PLANTED)}" in log
    for control in gate.PLANTED:
        assert f"rejected  {gate.ROLES[control.pack]:<22}{control.kind:<9}{control.invariant}" in log
    short = git(checkout, "rev-parse", "HEAD")[:12]
    assert f"PASS ({INVARIANTS} invariants hold at {short}; {len(gate.PLANTED)} planted violations rejected)" in log
    assert "FAIL" not in log


def test_the_checkout_must_be_at_the_pin(checkout):
    head = git(checkout, "rev-parse", "HEAD")
    code, log = attempt(checkout, head)
    assert code == 0 and f"at {head}, the pinned commit" in log
    code, log = attempt(checkout, "0" * 40)
    assert code is None and f"is at {head}, not at the pinned {'0' * 40}" in log


def test_a_shortened_pin_is_rejected_even_when_it_resolves_to_head(checkout, capsys):
    head = git(checkout, "rev-parse", "HEAD")
    short = git(checkout, "rev-parse", "--short=12", "HEAD")
    assert len(short) < 40 and git(checkout, "rev-parse", short) == head

    assert gate.main(["--coreglass", str(checkout), "--pin", short]) == 1
    assert capsys.readouterr().out.strip() == (
        f"coreglass spec gate: FAIL: {checkout.name} is at {head}, not at the pinned {short}"
    )


def test_a_violated_bundle_fails_the_gate_and_the_log_says_which_invariant(checkout):
    numerics = json.loads(json.dumps(NUMERICS))
    numerics["invariants"][2]["vectors"][0]["bits"] = "0x3c01"
    write_spec(checkout, "numerics.json", numerics)
    code, log = attempt(checkout)
    assert code is None and "check-specs rejected the bundle (exit 1): 1 violation" in log
    assert "kernel numerics       numerics.json          2 invariants  1 VIOLATED" in log
    assert "[pack] RND-F16-NEAREST-EVEN (numerics.json: invariants[2]): vectors[0]" in log
    assert "planted violations" not in log  # a bundle that fails is not planted on


def test_a_runner_that_exits_zero_without_a_report_cannot_pass(checkout):
    (checkout / "coreglass" / "NO_REPORT").touch()
    code, log = attempt(checkout)
    assert code is None and "printed no coreglass/spec-check/v1 report" in log


@pytest.mark.parametrize("marker, how", [
    ("BLIND", "it exited 0"),
    ("WRONG_KIND", "it failed for another reason"),
    ("EXIT0_WITH_VIOLATION", "it exited 0"),
])
def test_a_runner_that_passes_or_dodges_a_planted_violation_is_a_vacuous_gate(checkout, marker, how):
    (checkout / "coreglass" / marker).touch()
    code, log = attempt(checkout)
    assert code is None and "the gate is vacuous" in log and how in log


@pytest.mark.parametrize("marker, why", [
    ("EVIDENCE_CRASHES", "check-specs did not run (exit 2)"),
    ("DROPS_RESULT", "did not confirm every registered kernel observation"),
])
def test_kernel_evidence_must_be_judged(checkout, marker, why):
    (checkout / "coreglass" / marker).touch()
    code, log = attempt(checkout)
    assert code is None and why in log and "PASS" not in log


def test_empty_registry_or_probe_cannot_pass(checkout, monkeypatch):
    monkeypatch.setattr(gate, "REGISTERED_KERNELS", {})
    assert "no registered kernels" in attempt(checkout)[1]
    gate.REGISTERED_KERNELS["silent"] = lambda folder: []
    assert "silent produced no observations" in attempt(checkout)[1]


def test_registered_kernel_violation_fails_ci(runner_checkout, tmp_path, monkeypatch, capsys):
    """Change the production kernel in a private copy, not the runner, pack or evidence."""
    args = ["--coreglass", str(runner_checkout), "--report", str(tmp_path / "report.json")]
    assert gate.main(args) == 0
    assert "registered kernels: ls_q4_f16_row" in capsys.readouterr().out
    native = tmp_path / "native"
    native.mkdir()
    for header in gate.NATIVE.glob("*.h"):
        shutil.copyfile(header, native / header.name)
    monkeypatch.setattr(gate, "NATIVE", native)
    header = native / "ls_strata_q4_loop.h"
    source = header.read_text()
    # Round halfway cases up instead of to even in the scalar tail.
    bias = "0xfffu + ((m >> 13) & 1u)"
    assert source.count(bias) == 1
    header.write_text(source.replace(bias, "0x1000u"))
    assert gate.main(args) == 1
    log = capsys.readouterr().out
    assert "[evidence] RND-F16-NEAREST-EVEN (ls_q4_f16_row," in log
    assert "PASS" not in log
    report = json.loads((tmp_path / "report.json").read_text())
    assert not report["ok"] and any(not row["ok"] for row in report["observations"])


def test_a_planted_violation_counts_as_rejected_only_when_the_runner_says_so():
    """The verdict of a planted run is read as strictly as the bundle's: exit 1, a readable report
    that is not ok, and this violation of this kind. Anything else is not a rejection."""
    control = next(c for c in gate.PLANTED if c.invariant == "NUM-ULP-ACCURACY")
    hit = {"kind": "evidence", "invariant": "NUM-ULP-ACCURACY", "where": "observations[0]", "detail": "2 ULP apart"}
    report = {"schema": "coreglass/spec-check/v1", "packs": [], "invariants": 0, "evidence": "e.json",
              "observations": [], "violations": [hit], "ok": False}
    assert gate.rejected(control, 1, report, "") == hit
    for code, other, why in [
        (0, report, "it exited 0"),                                    # listed, but the job would pass
        (1, {**report, "violations": [{**hit, "kind": "unjudged"}]}, "another reason"),
        (1, {**report, "violations": [{**hit, "invariant": "NUM-KL-TOP-K"}]}, "another reason"),
        (1, {**report, "ok": True}, "ok does not follow"),              # a report that contradicts itself
        (1, {"violations": [hit], "ok": False}, "printed no coreglass/spec-check/v1 report"),
        (1, {**report, "invariants": "9"}, "printed no coreglass/spec-check/v1 report"),
        (1, {**report, "violations": ["2 ULP apart"]}, "not an object"),  # not a traceback either
        (1, None, "printed no coreglass/spec-check/v1 report"),
        (2, None, "it exited 2: usage: coreglass check-specs"),
    ]:
        with pytest.raises(gate.GateError, match="vacuous") as refused:
            gate.rejected(control, code, other, "usage: coreglass check-specs")
        assert why in str(refused.value), (code, why, str(refused.value))


def test_a_report_with_something_that_is_not_a_violation_in_its_list_is_refused():
    """No traceback on a lying runner: the bundle's own report is read with the same care."""
    report = {"schema": "coreglass/spec-check/v1", "packs": [], "invariants": 0, "evidence": None,
              "observations": [], "violations": ["x"], "ok": False}
    with pytest.raises(gate.GateError, match="not an object"):
        gate.read_report(report)
    with pytest.raises(gate.GateError, match="not an object"):
        gate.read_report({**report, "violations": [], "ok": True, "packs": ["numerics"]})
    clean = {**report, "violations": [], "ok": True}
    assert gate.read_report(clean) is clean


@pytest.mark.parametrize("marker, how", [
    ("LIES_ABOUT_BUNDLE", "it names ane-hardware (ane-hardware.json); the bundle is ane-hardware (ane-hardware.json), "
                          "ane-safety (ane-safety.json), gpu-registers (gpu-registers.json), numerics (numerics.json)"),
    ("MISCOUNTS", "says ok with 1 valid invariants; the bundle has 12 rows"),
])
def test_a_report_that_is_not_about_the_bundle_that_was_read_cannot_pass(checkout, marker, how):
    (checkout / "coreglass" / marker).touch()
    code, log = attempt(checkout)
    assert code is None and how in log and "PASS" not in log


def test_two_spec_files_cannot_claim_one_pack(checkout):
    write_spec(checkout, "again.json", {**GPU_REGISTERS, "title": "the same pack, twice"})
    code, log = attempt(checkout)
    assert code is None and "gpu-registers.json claims the pack gpu-registers that again.json also claims" in log


@pytest.mark.parametrize("pack", ["numerics", "ane-safety", "gpu-registers", "ane-hardware"])
def test_the_bundle_must_carry_the_checks_the_gate_exists_for(checkout, pack):
    (checkout / "specs" / f"{pack}.json").unlink()
    code, log = attempt(checkout)
    assert code is None and f"the bundle has no {pack} pack" in log
    assert "PASS" not in log


def reviewed_bundle(checkout):
    """The SHA-256 of the bundle as reviewed: one "<name> <sha256>" line per specs/*.json file."""
    lines = "".join(f"{path.name} {hashlib.sha256(path.read_bytes()).hexdigest()}\n"
                    for path in sorted((checkout / "specs").glob("*.json")))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def test_a_valid_but_stale_spec_bundle_is_refused(checkout):
    reviewed = reviewed_bundle(checkout)
    assert attempt(checkout, specs_sha256=reviewed)[0] == 0
    hardware = hashlib.sha256((checkout / "specs" / "ane-hardware.json").read_bytes()).hexdigest()
    write_spec(checkout, "numerics.json", {**NUMERICS, "title": "an older revision of the numerics pack"})
    assert attempt(checkout)[0] == 0, "the runner alone accepts the older bundle"
    assert hashlib.sha256((checkout / "specs" / "ane-hardware.json").read_bytes()).hexdigest() == hardware, \
        "an older numerics pack with the same ANE hardware pack: only the bundle digest can tell"
    code, log = attempt(checkout, specs_sha256=reviewed)
    assert code is None and "stale spec bundle: specs/*.json at this pin hash to" in log
    assert gate.main(["--coreglass", str(checkout), "--specs-sha256", reviewed]) == 1
    assert gate.main(["--coreglass", str(checkout), "--specs-sha256", ""]) == 1, "an unset digest"


def test_an_empty_pin_is_refused(checkout, capsys):
    assert gate.main(["--coreglass", str(checkout), "--pin", ""]) == 1
    assert "not at the pinned (empty pin)" in capsys.readouterr().out


def test_every_required_pack_has_a_planted_violation():
    """A pack the gate requires but never plants on could go unjudged and still read as ok."""
    assert set(gate.REQUIRED) == set(gate.ROLES) == {control.pack for control in gate.PLANTED}


def test_a_bundle_of_another_schema_is_not_the_v1_bundle(checkout):
    numerics = json.loads(json.dumps(NUMERICS))
    numerics["schema"] = "coreglass/spec-pack/v2"
    write_spec(checkout, "numerics.json", numerics)
    code, log = attempt(checkout)
    assert code is None and "numerics.json is not a coreglass/spec-pack/v1 file" in log


def test_a_planted_violation_the_new_bundle_cannot_hold_stops_the_gate(checkout):
    """A pin bump that renames an invariant: the control is rewritten on purpose, not skipped."""
    numerics = json.loads(json.dumps(NUMERICS))
    del numerics["invariants"][2]
    write_spec(checkout, "numerics.json", numerics)
    code, log = attempt(checkout)
    assert code is None and "cannot plant a violation: numerics.json has no RND-F16-NEAREST-EVEN" in log
    assert "rewrite this control for the new pin" in log


def test_the_runner_must_be_the_one_in_the_checkout(tmp_path, checkout):
    foreign = tmp_path / "elsewhere" / "coreglass"
    foreign.parent.mkdir()
    shutil.move(checkout / "coreglass", foreign)
    (checkout / "coreglass").symlink_to(foreign, target_is_directory=True)
    code, log = attempt(checkout)
    assert code is None and "not the one in" in log and str(foreign) in log


def test_a_checkout_from_before_the_runner_is_refused(checkout):
    (checkout / "coreglass" / "spec_check.py").unlink()
    code, log = attempt(checkout)
    assert code is None and "predates the spec runner" in log


def test_the_report_file_holds_the_runners_report_of_the_bundle(checkout, tmp_path):
    report = tmp_path / "report.json"
    assert attempt(checkout, report_file=report)[0] == 0
    doc = json.loads(report.read_text())
    assert doc["schema"] == "coreglass/spec-check/v1" and doc["ok"] is True
    assert doc["invariants"] == INVARIANTS
    assert [p["pack"] for p in doc["packs"]] == ["ane-hardware", "ane-safety", "gpu-registers", "numerics"]


def test_main_gives_ci_the_exit_code(capsys, checkout):
    assert gate.main(["--coreglass", str(checkout)]) == 0
    assert gate.main(["--coreglass", str(checkout), "--pin", "0" * 40]) == 1
    assert gate.main(["--coreglass", str(checkout.parent / "elsewhere")]) == 1
    assert capsys.readouterr().out.count("coreglass spec gate: FAIL") == 2


def test_the_workflow_runs_the_gate_on_the_commit_it_pins():
    text = WORKFLOW.read_text()
    pin = re.search(r"^\s+COREGLASS_PIN_SHA: ([0-9a-f]{40})$", text, re.M)
    assert pin, "the workflow must pin coreglass by one full commit"
    assert text.count(pin[1]) == 1, "the pin is named once and used by reference"
    assert 'coreglass.git "$COREGLASS_PIN_SHA"' in text
    gate_step = text.split("- name: Coreglass spec runner", 1)[1].split("\n      - uses:", 1)[0]
    assert "tools/ci_coreglass_specs.py" in gate_step and '--pin "$COREGLASS_PIN_SHA"' in gate_step
    digest = re.search(r"^\s+COREGLASS_SPECS_SHA256: ([0-9a-f]{64})$", text, re.M)
    assert digest, "the workflow must pin the reviewed spec bundle by its SHA-256"
    assert text.count(digest[1]) == 1, "the digest is named once and used by reference"
    assert '--specs-sha256 "$COREGLASS_SPECS_SHA256"' in gate_step
    assert "continue-on-error" not in gate_step, "a spec violation must fail the check"
    assert re.search(r"^on:\n  push:\n    branches: \[main\]\n  pull_request:\n  workflow_dispatch:", text, re.M)
    assert "\n  coreglass-spec-gate:\n" in text
    assert "if:" not in text.split("- uses: actions/upload-artifact", 1)[0]


def test_the_real_runner_rejects_what_the_gate_plants():
    """Opt in: the real check-specs on a real checkout, as the workflow runs it (COREGLASS_CHECKOUT)."""
    real = os.environ.get("COREGLASS_CHECKOUT")
    if not real:
        pytest.skip("set COREGLASS_CHECKOUT to a coreglass checkout to run the real spec runner")
    out = io.StringIO()
    assert gate.gate(real, out=out) == 0
    assert all(role in out.getvalue() for role in gate.ROLES.values())
