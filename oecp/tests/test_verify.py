import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_engine import make_stack

from oecp.verify import build_receipt, run_verify


@pytest.fixture()
def stack():
    base, upstream, adapter = make_stack()
    yield base
    adapter.shutdown()
    upstream.shutdown()


def test_verify_pass_on_conforming_shim(stack):
    res, caps = run_verify(stack, None, steps=4, timeout=10)
    assert res.tests["T0.1"] == "pass"
    assert res.tests["T0.2"] == "pass"
    assert res.tests["T0.3"] == "pass"
    assert res.tests["T0.4"] == "pass"
    for tid in ("T1.1", "T1.2", "T1.3", "T1.4", "T1.5"):
        assert res.tests[tid] == "skip"
    receipt = build_receipt(stack, caps, res, 4)
    assert receipt["verdict"] == "PASS"
    assert receipt["schema"] == "oecp-conformance-v1"
    assert receipt["engine"]["name"] == "fake-engine"


def test_verify_fails_on_dead_endpoint():
    res, caps = run_verify("http://127.0.0.1:1", None, steps=4, timeout=2)
    assert res.tests["T0.1"] == "fail"
    receipt = build_receipt("http://127.0.0.1:1", caps, res, 4)
    assert receipt["verdict"] == "FAIL"


def test_verify_main_exit_codes(stack, capsys):
    from oecp.verify import main

    assert main(["--endpoint", stack, "--steps", "4", "--timeout", "10"]) == 0
    out = capsys.readouterr().out
    assert "verdict: PASS" in out
    assert main(["--endpoint", "http://127.0.0.1:1", "--timeout", "2"]) == 1


def test_t0_2_diagnostics_for_missing_probe_ids_and_bare_hex_prefix():
    """SPEC §3.2 requires probe_token_ids and 0x-prefixed vocab_fingerprint;
    T0.2 fails closed with explicit diagnostics for SandRunes-style omissions."""
    from oecp.fingerprint import compute_vocab_fingerprint
    from oecp.verify import Result, t0_2

    probe = [1, 2, 3]
    canonical_fp = compute_vocab_fingerprint(1000, [2], probe)

    # 1. Missing probe_token_ids (SandRunes server-context.cpp omission)
    res1 = Result()
    caps_missing = {
        "models": [
            {
                "model_id": "qwen4",
                "tokenizer": {
                    "vocab_size": 1000,
                    "eos_token_ids": [2],
                    "vocab_fingerprint": canonical_fp,
                },
            }
        ]
    }
    t0_2("http://127.0.0.1:1", caps_missing, res1, timeout=1.0, model_id=None)
    assert res1.tests["T0.2"] == "fail"
    assert "probe_token_ids" in res1.details["T0.2"]

    # 2. Bare 16-hex vocab_fingerprint without 0x prefix
    res2 = Result()
    caps_bare = {
        "models": [
            {
                "model_id": "qwen4",
                "tokenizer": {
                    "vocab_size": 1000,
                    "eos_token_ids": [2],
                    "probe_token_ids": probe,
                    "vocab_fingerprint": canonical_fp.removeprefix("0x"),
                },
            }
        ]
    }
    t0_2("http://127.0.0.1:1", caps_bare, res2, timeout=1.0, model_id=None)
    assert res2.tests["T0.2"] == "fail"
    assert "missing '0x' prefix" in res2.details["T0.2"]
