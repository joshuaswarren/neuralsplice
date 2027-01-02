#!/usr/bin/env python3
"""The Coreglass pin parity gate (tools/ci_coreglass_pin_parity.py): what it passes and refuses.

Hermetic: omarchy-ane's side comes from fixture workflow text or a fake `--ane-pin`, and the one
rate-limit retry is pointed at a fake `urlopen`, so no test touches the network. The real check
against the real repos runs on CI (.github/workflows/coreglass-pin-parity.yaml) and by hand:

    python3 tools/ci_coreglass_pin_parity.py
"""

import re
from pathlib import Path
from urllib.error import HTTPError, URLError

import ci_coreglass_pin_parity as parity

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "coreglass-pin-parity.yaml"
SPEC_WORKFLOW = ROOT / ".github" / "workflows" / "coreglass-specs.yaml"

PIN = "4a2145e3316cf4b7d05d3e7576f43f13d27858f6"
OTHER = "0123456789abcdef0123456789abcdef01234567"
DIGEST = "f" * 64


def spec_workflow(pin=PIN):
    """This repo's assignment line, with the bundle digest and a fetch step that must not parse."""
    return (f"env:\n  # reviewed bundle\n  COREGLASS_PIN_SHA: {pin}\n"
            f"  COREGLASS_SPECS_SHA256: {DIGEST}\n"
            "  steps: git fetch coreglass.git \"$COREGLASS_PIN_SHA\"\n")


def ane_workflow(pin=PIN):
    """omarchy-ane's assignment line, with the shell uses that must not parse as pins."""
    return ("# the revision in the coreglass pack first, bump COREGLASS_PIN here in the\n"
            f"      COREGLASS_PIN: {pin}\n"
            "          case \"$COREGLASS_PIN\" in\n"
            "          [ \"${#COREGLASS_PIN}\" -eq 40 ] || {\n"
            "          git checkout --quiet \"$COREGLASS_PIN\"\n")


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return ane_workflow().encode("utf-8")


def test_both_assignment_grammars_parse_a_full_pin():
    assert parity.pin_of(spec_workflow(), "spec") == PIN
    assert parity.pin_of(ane_workflow(), "ane") == PIN


def test_this_repo_pins_a_full_commit_for_the_gate_to_compare():
    pin = parity.pin_of(SPEC_WORKFLOW.read_text(encoding="utf-8"), SPEC_WORKFLOW)
    assert re.fullmatch(r"[0-9a-f]{40}", pin), "the spec workflow must pin coreglass by one full commit"


def test_equal_pins_pass(tmp_path, capsys):
    spec = write(tmp_path, "coreglass-specs.yaml", spec_workflow())
    ane = write(tmp_path, "coreglass-hw-spec.yml", ane_workflow())
    assert parity.main(["--spec-workflow", spec, "--ane-workflow", ane]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and PIN in out


def test_divergent_pins_fail_and_name_both_sides(tmp_path, capsys):
    spec = write(tmp_path, "coreglass-specs.yaml", spec_workflow(PIN))
    ane = write(tmp_path, "coreglass-hw-spec.yml", ane_workflow(OTHER))
    assert parity.main(["--spec-workflow", spec, "--ane-workflow", ane]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "different Coreglass commits" in out
    assert PIN in out and OTHER in out, "the log must name which repo pins which commit"
    assert "PASS" not in out


def test_a_short_or_missing_pin_is_refused(tmp_path, capsys):
    spec = write(tmp_path, "coreglass-specs.yaml", spec_workflow(PIN))
    short = write(tmp_path, "short.yml", ane_workflow("4a2145e3316cf4b7d05d3e75"))
    assert parity.main(["--spec-workflow", spec, "--ane-workflow", short]) == 1
    assert "pins no full 40-hex Coreglass commit" in capsys.readouterr().out
    empty = write(tmp_path, "empty.yml", "env:\n  OTHER_ENV: 1\n")
    assert parity.main(["--spec-workflow", spec, "--ane-workflow", empty]) == 1
    assert "pins no full 40-hex Coreglass commit" in capsys.readouterr().out
    no_pin_here = write(tmp_path, "spec-empty.yaml", "env:\n  OTHER_ENV: 1\n")
    assert parity.main(["--spec-workflow", no_pin_here, "--ane-pin", PIN]) == 1
    assert "pins no full 40-hex Coreglass commit" in capsys.readouterr().out


def test_a_short_override_pin_is_refused(tmp_path, capsys):
    spec = write(tmp_path, "coreglass-specs.yaml", spec_workflow(PIN))
    assert parity.main(["--spec-workflow", spec, "--ane-pin", "4a2145e3"]) == 1
    assert "is not a full 40-hex Coreglass commit" in capsys.readouterr().out


def test_the_fetch_is_anonymous_and_retries_a_rate_limit(tmp_path, monkeypatch, capsys):
    calls = []

    def flaky(request, timeout=None):
        calls.append(request)
        if len(calls) == 1:
            raise HTTPError(request.full_url, 429, "rate limited", None, None)
        return FakeResponse()

    monkeypatch.setattr(parity, "urlopen", flaky)
    monkeypatch.setattr(parity.time, "sleep", lambda seconds: None)
    spec = write(tmp_path, "coreglass-specs.yaml", spec_workflow(PIN))
    assert parity.main(["--spec-workflow", spec]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and PIN in out
    assert len(calls) == 2, "one rate limit, one retry"
    assert calls[0].full_url == parity.ANE_RAW_URL
    assert "raw.githubusercontent.com/joshuaswarren/omarchy-ane/main/" in calls[0].full_url
    assert not any(key.lower() == "authorization" for key in calls[0].headers), "anonymous read"


def test_persistent_rate_limiting_could_not_determine(tmp_path, monkeypatch, capsys):
    calls = []

    def limited(request, timeout=None):
        calls.append(request)
        raise HTTPError(request.full_url, 403, "forbidden", None, None)

    monkeypatch.setattr(parity, "urlopen", limited)
    monkeypatch.setattr(parity.time, "sleep", lambda seconds: None)
    spec = write(tmp_path, "coreglass-specs.yaml", spec_workflow(PIN))
    assert parity.main(["--spec-workflow", spec]) == 2
    out = capsys.readouterr().out
    assert "could not determine omarchy-ane's pin" in out
    assert "FAIL" not in out, "a network flake must not read as a divergence"
    assert len(calls) == 2


def test_a_network_failure_could_not_determine_without_retry(tmp_path, monkeypatch, capsys):
    calls = []

    def down(request, timeout=None):
        calls.append(request)
        raise URLError("name resolution failed")

    monkeypatch.setattr(parity, "urlopen", down)
    spec = write(tmp_path, "coreglass-specs.yaml", spec_workflow(PIN))
    assert parity.main(["--spec-workflow", spec]) == 2
    assert "could not determine omarchy-ane's pin" in capsys.readouterr().out
    assert len(calls) == 1, "only a rate limit retries"


def test_the_workflow_runs_this_gate_on_every_change():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert re.search(r"^name: Coreglass pin parity$", text, re.MULTILINE)
    assert re.search(r"^on:\n  push:\n    branches: \[main\]\n  pull_request:\n"
                     r"  workflow_dispatch:", text, re.MULTILINE), \
        "no path filter: a workflow edit is exactly the change that moves a pin"
    assert "persist-credentials: false" in text
    assert "GITHUB_TOKEN" not in text and "${{ secrets" not in text, "anonymous fetch"
    assert "runs-on: [self-hosted]" in text
    assert "timeout-minutes: 5" in text
    assert "python3 tools/ci_coreglass_pin_parity.py" in text
