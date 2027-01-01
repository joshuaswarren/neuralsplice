"""The RTX 3090 issue #663 reproducer must keep describing the tree it runs in.

`plan` mode replays the retest's zero-flag default start for the retested
Qwen4-35B IQ4_XS metadata without a GPU. While the default start cannot size
a context for the 240K class it exits 1; the day a fix makes it serve the
240K class it exits 0 — either way the receipt, exit code and failure text
must agree, and the receipt must name the retested commit and the code sites.
"""

import json
import subprocess
import sys

import repro_rtx3090_native_default as repro

RETESTED = repro.RETEST_COMMIT[:12]


def run_plan(tmp_path):
    out = tmp_path / "receipt.json"
    done = subprocess.run(
        [sys.executable, str(repro.__file__), "plan", "--out", str(out)],
        capture_output=True, text=True, cwd=str(repro.ROOT), check=False)
    body = json.loads(out.read_text())
    return done, body


def test_plan_receipt_names_the_retest(tmp_path):
    done, body = run_plan(tmp_path)
    assert done.returncode in (0, 1)
    assert body["schema"] == repro.SCHEMA
    assert body["issue"] == repro.ISSUE and body["case"] == repro.CASE
    assert body["retested_commit"].startswith(RETESTED)
    assert "Stabilize recurrent GGUF launches" in body["breaker_commit"]
    for site in ("draft_gate", "context_gate", "plain_handoff"):
        assert site in body["code_sites"], body["code_sites"]


def test_plan_profile_is_the_retested_model(tmp_path):
    _, body = run_plan(tmp_path)
    profile = body["profile"]
    assert profile["arch"] == "qwen4exp"
    assert profile["quant"] == "IQ4_XS" and profile["file_type"] == 30
    assert profile["nextn_layers"] == 1          # embedded MTP
    assert profile["recurrent_state"] is True    # the b7d047b6 mask detection
    assert profile["is_iq4_xs"] is True


def test_plan_exit_and_text_agree_with_the_receipt(tmp_path):
    done, body = run_plan(tmp_path)
    assert done.returncode == (0 if body["serves_240k"] else 1)
    assert body["planned_context"] == body["native_reference_context"]
    if done.returncode == 1:
        assert body["planned_context"] < repro.RETEST_CTX
        assert "exceed_context_size_error" not in done.stderr  # plan mode launches nothing
        assert f"retest's {repro.RETEST_CTX}-token coding follow-up cannot run" in done.stderr
        assert RETESTED in done.stderr
