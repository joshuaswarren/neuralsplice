#!/usr/bin/env python3
"""G67 CI contract & negative/positive control tests for the DGX Spark Strata Q4 concurrency gate."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import dgx_spark_strata_q4_gate as gate
import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "dgx-spark-strata-q4-concurrency.yaml"
PROMPTS = ROOT / "receipts" / "2026-12-17-gb10-strata-mtp-panel" / "strata-prompts.txt"


def test_valid_fixture_passes_verification_and_cli(tmp_path: Path):
    fixture = gate.valid_fixture()
    receipt_path = tmp_path / "valid.json"
    receipt_path.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")

    passed, checks = gate.verify_receipt_file(receipt_path)
    assert passed is True
    assert checks["failures"] == []
    assert checks["c1_aggregate_tok_s"] >= 60.0
    assert checks["c8_aggregate_tok_s"] >= 115.0
    assert checks["parity_ratio"] == 1.0
    assert checks["missing_concurrencies"] == []

    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/dgx_spark_strata_q4_gate.py"), "--verify", str(receipt_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PASS" in proc.stdout


def test_negative_control_rejects_recorded_single_slot_58_35_at_c8(tmp_path: Path):
    fixture = gate.recorded_single_slot_c8_fixture()
    assert fixture["levels"]["8"]["aggregate_tok_s"] == 58.35
    assert fixture["levels"]["8"]["eo.slots"] == 1

    receipt_path = tmp_path / "single-slot-5835.json"
    receipt_path.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")

    passed, checks = gate.verify_receipt_file(receipt_path)
    assert passed is False
    joined = " | ".join(checks["failures"]).lower()
    assert "58.35" in joined
    assert "eo.slots" in joined

    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/dgx_spark_strata_q4_gate.py"), "--verify", str(receipt_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout


def test_negative_control_rejects_c8_58_35_even_when_eo_slots_is_8():
    fixture = gate.c8_below_115_fixture(58.35)
    assert fixture["levels"]["8"]["eo.slots"] == 8

    checks = gate.evaluate_receipt(fixture)
    assert checks["pass"] is False
    assert any("58.35" in msg and "115" in msg for msg in checks["failures"])


def test_negative_control_rejects_c1_below_60():
    fixture = gate.c1_below_60_fixture(59.99)

    checks = gate.evaluate_receipt(fixture)
    assert checks["pass"] is False
    assert any("c=1" in msg and "59.99" in msg and "60" in msg for msg in checks["failures"])


def test_boundary_rounding_cannot_promote_subthreshold_measurements():
    # Exact repro: actual c=1 is 59.9962207 tok/s and actual c=8 is 114.9971703 tok/s,
    # both of which round to 60.00 / 115.00 at 2 decimal places.
    doc = gate.valid_fixture()
    for c, decode_s in [(1, 2.1168), (8, 8.835)]:
        rate = c * 127 / decode_s
        doc["levels"][str(c)] = gate._parse_worker_group(
            {
                "concurrency": c,
                "eo_slots": c,
                "identical": c,
                "total": c,
                "tokens_per_request": 128,
                "prefill_s": 1.0,
                "decode_s": decode_s,
                "c1_wall_tps": float(format(rate / c, ".2f")),
                "agg_wall_tps": float(format(rate, ".2f")),
                "gpu_gib": 20.0,
            },
            c,
        )
    checks = gate.evaluate_receipt(doc)
    assert checks["pass"] is False
    joined = " | ".join(checks["failures"])
    assert "c=1" in joined and "60.00" in joined
    assert "c=8" in joined and "115.00" in joined

    # Contradictory decode_s that yields sub-threshold actual rates must be rejected.
    contradict = gate.valid_fixture()
    contradict["levels"]["1"]["decode_s"] = 3.0
    contradict["levels"]["8"]["decode_s"] = 10.0
    c_checks = gate.evaluate_receipt(contradict)
    assert c_checks["pass"] is False
    assert any("disagrees with derived" in m for m in c_checks["failures"])

    # Sub-threshold worker-reported rate (114.50) must NOT be promoted even if decode_s implies 115.01.
    promoted = gate.valid_fixture()
    promoted["levels"]["8"] = gate._parse_worker_group(
        {
            "concurrency": 8,
            "eo_slots": 8,
            "slots": 8,
            "active_slots": 8,
            "identical": 8,
            "total": 8,
            "tokens_per_request": 128,
            "prefill_s": 1.0,
            "decode_s": (8 * 127) / 115.01,
            "c1_wall_tps": 114.50 / 8.0,
            "agg_wall_tps": 114.50,
            "ttft_s": {"mean": 0.2, "p50": 0.2, "p95": 0.2, "max": 0.2, "per_request": [0.2] * 8},
            "gpu_gib": 24.0,
            "gpu_mem_source": "cuda-delta",
        },
        8,
        require_hardware_metrics=True,
    )
    p_checks = gate.evaluate_receipt(promoted)
    assert p_checks["pass"] is False
    assert any("114.50" in m and "115.00" in m for m in p_checks["failures"])

    # High-precision sub-threshold rates (59.9999996 / 114.9999996) must NOT round up to floors.
    hi_prec = gate.valid_fixture()
    for c, rate in [(1, 59.9999996), (8, 114.9999996)]:
        hi_prec["levels"][str(c)] = gate._parse_worker_group(
            {
                "concurrency": c,
                "eo_slots": c,
                "slots": c,
                "active_slots": c,
                "identical": c,
                "total": c,
                "tokens_per_request": 128,
                "prefill_s": 1.0,
                "decode_s": (c * 127) / rate,
                "c1_wall_tps": rate / c,
                "agg_wall_tps": rate,
                "ttft_s": {"mean": 0.2, "p50": 0.2, "p95": 0.2, "max": 0.2, "per_request": [0.2] * c},
                "gpu_gib": 24.0,
                "gpu_mem_source": "cuda-delta",
            },
            c,
            require_hardware_metrics=True,
        )
    hp_checks = gate.evaluate_receipt(hi_prec)
    assert hp_checks["pass"] is False
    hp_joined = " | ".join(hp_checks["failures"])
    assert "c=1" in hp_joined and "60.00" in hp_joined
    assert "c=8" in hp_joined and "115.00" in hp_joined

    # Contradictory alias fields must be rejected (aggregate_tok_s vs agg_wall_tps; eo.slots vs eo_slots).
    with pytest.raises(gate.GateInputError, match="contradictory aggregate_tok_s"):
        gate._parse_worker_group(
            {
                "concurrency": 8,
                "eo_slots": 8,
                "slots": 8,
                "active_slots": 8,
                "identical": 8,
                "total": 8,
                "tokens_per_request": 128,
                "prefill_s": 1.0,
                "decode_s": (8 * 127) / 115.01,
                "aggregate_tok_s": 115.01,
                "agg_wall_tps": 114.50,
                "ttft_s": {"mean": 0.2, "p50": 0.2, "p95": 0.2, "max": 0.2, "per_request": [0.2] * 8},
                "gpu_gib": 24.0,
                "gpu_mem_source": "cuda-delta",
            },
            8,
            require_hardware_metrics=True,
        )
    alias_slots = gate.valid_fixture()
    alias_slots["levels"]["8"]["eo_slots"] = 1
    assert gate.evaluate_receipt(alias_slots)["pass"] is False

    alias_agg = gate.valid_fixture()
    alias_agg["levels"]["8"]["agg_wall_tps"] = 114.5
    assert gate.evaluate_receipt(alias_agg)["pass"] is False

    alias_pr = gate.valid_fixture()
    alias_pr["levels"]["1"]["c1_wall_tps"] = 59.5
    assert gate.evaluate_receipt(alias_pr)["pass"] is False

    # Non-GB10 Blackwell SKUs (GB100 / GB102) must NOT match GB10 / DGX Spark.
    for fake_gpu in ("NVIDIA GB100", "NVIDIA GB102"):
        bad_gpu = gate.valid_fixture()
        bad_gpu["host"]["gpu"] = fake_gpu
        g_checks = gate.evaluate_receipt(bad_gpu)
        assert g_checks["pass"] is False
        assert any("host.gpu" in m for m in g_checks["failures"])

    # Exact-at-floor and immediately-above-floor measurements must pass.
    at_floor = gate.valid_fixture()
    at_floor["levels"]["1"]["aggregate_tok_s"] = 60.0
    at_floor["levels"]["1"]["per_request_tok_s"] = 60.0
    at_floor["levels"]["1"]["decode_s"] = 127.0 / 60.0
    at_floor["levels"]["8"]["aggregate_tok_s"] = 115.0
    at_floor["levels"]["8"]["per_request_tok_s"] = 115.0 / 8.0
    at_floor["levels"]["8"]["decode_s"] = (8 * 127.0) / 115.0
    assert gate.evaluate_receipt(at_floor)["pass"] is True


def test_contradictory_parity_evidence_and_coverage_rejected():
    # Explicit first_diff with passing counters must be rejected.
    doc = gate.valid_fixture()
    doc["levels"]["8"]["parity"]["first_diff"] = {
        "prompt": 1,
        "token_index": 12,
        "solo_token": 41,
        "batch_token": 99,
    }
    checks = gate.evaluate_receipt(doc)
    assert checks["pass"] is False
    assert any("first_diff" in m for m in checks["failures"])

    # Incomplete parity coverage (requests=16 vs parity.total=8) must be rejected.
    cov = gate.valid_fixture()
    cov["levels"]["8"]["requests"] = 16
    cov_checks = gate.evaluate_receipt(cov)
    assert cov_checks["pass"] is False
    assert any("requests" in m for m in cov_checks["failures"])

    # Sub-1.0 parity ratio (0.99995) must be rejected with zero slack.
    ratio_doc = gate.valid_fixture()
    ratio_doc["levels"]["8"]["parity"]["ratio"] = 0.99995
    ratio_checks = gate.evaluate_receipt(ratio_doc)
    assert ratio_checks["pass"] is False
    assert any("parity.ratio" in m for m in ratio_checks["failures"])

    # Failure in an extra requested concurrency level (e.g. c=3 in 1,2,3,4,8) must fail the gate.
    extra_c = gate.valid_fixture()
    extra_c["concurrencies"] = [1, 2, 3, 4, 8]
    extra_c["eo.slots"]["3"] = 3
    extra_c["levels"]["3"] = {
        "concurrency": 3,
        "eo.slots": 3,
        "requests": 3,
        "tokens_per_request": 128,
        "aggregate_tok_s": 120.0,
        "per_request_tok_s": 40.0,
        "ttft_ms": {"mean": 250.0, "p50": 250.0, "p95": 250.0, "max": 250.0, "per_request": [250.0] * 3},
        "gpu_gib": 22.8,
        "gpu_mem_source": "cuda-delta",
        "prefill_s": 0.75,
        "decode_s": round((3 * 127) / 120.0, 9),
        "parity": {
            "identical": 2,
            "total": 3,
            "ratio": round(2 / 3, 6),
            "pass": False,
            "first_diff": {"prompt": 2, "token_index": 5, "solo_token": 11, "batch_token": 22},
        },
    }
    extra_checks = gate.evaluate_receipt(extra_c)
    assert extra_checks["pass"] is False
    assert any("c=3" in m and "parity mismatch" in m.lower() for m in extra_checks["failures"])

    # Contradictory worker slot fields (slots=1 / active_slots=1 for c=8) must be refused.
    for bad_field in ("slots", "active_slots"):
        with pytest.raises(gate.GateInputError, match=bad_field):
            gate._parse_worker_group(
                {
                    "concurrency": 8,
                    bad_field: 1,
                    "eo_slots": 8,
                    "identical": 8,
                    "total": 8,
                    "tokens_per_request": 128,
                    "prefill_s": 1.0,
                    "decode_s": 5.0,
                    "ttft_s": {"mean": 0.2, "p50": 0.2, "p95": 0.2, "max": 0.2, "per_request": [0.2] * 8},
                    "gpu_gib": 24.0,
                    "gpu_mem_source": "cuda-delta",
                },
                8,
                require_hardware_metrics=True,
            )

    # Hardware mode must reject missing per-request TTFT and unavailable GPU memory.
    with pytest.raises(gate.GateInputError, match="ttft_s"):
        gate._parse_worker_group(
            {
                "concurrency": 8,
                "eo_slots": 8,
                "identical": 8,
                "total": 8,
                "tokens_per_request": 128,
                "prefill_s": 0.2,
                "decode_s": 5.0,
                "gpu_gib": 24.0,
                "gpu_mem_source": "cuda-delta",
            },
            8,
            require_hardware_metrics=True,
        )
    with pytest.raises(gate.GateInputError, match="attributable GPU memory"):
        gate._parse_worker_group(
            {
                "concurrency": 8,
                "eo_slots": 8,
                "identical": 8,
                "total": 8,
                "tokens_per_request": 128,
                "prefill_s": 0.2,
                "decode_s": 5.0,
                "ttft_s": {"mean": 0.2, "p50": 0.2, "p95": 0.2, "max": 0.2, "per_request": [0.2] * 8},
                "gpu_gib": 8.0,
                "gpu_mem_source": "unavailable",
            },
            8,
            require_hardware_metrics=True,
        )

    # Unchanged nvidia-smi baseline must return None (not fabricate total baseline as delta).
    sampler = gate.GpuMemorySampler(0)
    sampler.baseline_mib = 8192.0
    sampler.peak_mib = 8192.0
    assert sampler.stop() is None


def test_synthetic_and_invalid_provenance_rejected_by_default(tmp_path: Path):
    # Hardware verifier must reject non-Strata engine, fake model, sweep mode, non-DGX target.
    bad_meta = gate.valid_fixture()
    bad_meta.update(
        engine="not-strata",
        model="fake-multislot-q4",
        mode="sweep",
        host={"target": "cpu"},
    )
    checks = gate.evaluate_receipt(bad_meta)
    assert checks["pass"] is False
    joined = " | ".join(checks["failures"]).lower()
    assert "engine" in joined
    assert "parity-test" in joined
    assert "dgx-spark" in joined
    assert "synthetic model" in joined

    # --mode sweep cannot be combined with a --model path.
    worker_bin = ROOT / "layer-splice" / "native" / "test_strata_q4_worker"
    if not worker_bin.exists():
        subprocess.run(["make", "-C", str(worker_bin.parent), "lsp1.o", "test_strata_q4_worker"], check=True)
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/dgx_spark_strata_q4_gate.py"),
            "--mode",
            "sweep",
            "--worker",
            str(worker_bin),
            "--model",
            "/nonexistent/model.strata",
            "--prompts",
            str(PROMPTS),
            "--gen",
            "16",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "cannot be attributed to a real --model" in proc.stderr


@pytest.mark.parametrize("raw_json", ["[]", "null", '"hello"', "42"])
def test_malformed_json_root_fails_closed_without_traceback(tmp_path: Path, raw_json: str):
    bad_path = tmp_path / "bad-root.json"
    bad_path.write_text(raw_json, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/dgx_spark_strata_q4_gate.py"), "--verify", str(bad_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "receipt root must be a JSON object" in proc.stderr


@pytest.mark.parametrize("missing_c", [1, 2, 4, 8])
def test_negative_control_rejects_missing_concurrency_level(tmp_path: Path, missing_c: int):
    fixture = gate.missing_concurrency_fixture(missing_c)
    receipt_path = tmp_path / f"missing-c{missing_c}.json"
    receipt_path.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")

    passed, checks = gate.verify_receipt_file(receipt_path)
    assert passed is False
    assert str(missing_c) in checks["missing_concurrencies"]
    assert any("missing concurrency" in msg and str(missing_c) in msg for msg in checks["failures"])

    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/dgx_spark_strata_q4_gate.py"), "--verify", str(receipt_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1


@pytest.mark.parametrize("fail_c", [1, 2, 4, 8])
def test_negative_control_rejects_parity_mismatch(tmp_path: Path, fail_c: int):
    fixture = gate.parity_mismatch_fixture(fail_c)
    receipt_path = tmp_path / f"parity-mismatch-c{fail_c}.json"
    receipt_path.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")

    passed, checks = gate.verify_receipt_file(receipt_path)
    assert passed is False
    assert any(f"c={c}" in msg and "parity mismatch" in msg.lower() for msg in checks["failures"] for c in [fail_c])

    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/dgx_spark_strata_q4_gate.py"), "--verify", str(receipt_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1


@pytest.mark.parametrize(
    "mutator, expected_substring",
    [
        (lambda d: d.pop("commit"), "commit"),
        (lambda d: d.__setitem__("commit", "unknown"), "commit"),
        (lambda d: d.__setitem__("commit", "not-a-sha"), "commit"),
        (lambda d: d["levels"]["4"].__setitem__("eo.slots", 8), "eo.slots"),
        (lambda d: d["levels"]["8"].__setitem__("gpu_gib", None), "gpu_gib"),
        (lambda d: d["levels"]["8"].__setitem__("gpu_gib", 0.0), "gpu_gib"),
        (lambda d: d["levels"]["8"].__setitem__("gpu_gib", float("nan")), "gpu_gib"),
        (lambda d: d["levels"]["2"]["ttft_ms"].__setitem__("p50", 0.0), "ttft_ms.p50"),
        (lambda d: d["levels"]["4"]["ttft_ms"].__setitem__("per_request", [100.0, 110.0]), "ttft_ms.per_request"),
        (lambda d: d["levels"]["8"].__setitem__("per_request_tok_s", None), "per_request_tok_s"),
        (lambda d: d["thresholds"].__setitem__("c8_min_aggregate_tok_s", 50.0), "mandatory floor"),
        (lambda d: d["thresholds"].__setitem__("c1_min_aggregate_tok_s", float("nan")), "invalid c1 threshold"),
        (lambda d: d["thresholds"].__setitem__("c8_min_aggregate_tok_s", "bad"), "invalid c8 threshold"),
        (lambda d: d["thresholds"].__setitem__("require_parity_ratio", 0.5), "require_parity_ratio"),
        (lambda d: d["eo.slots"].__setitem__("8", 1), "top-level eo.slots"),
        (lambda d: d["levels"]["1"].__setitem__("per_request_tok_s", 55.0), "c=1 per-request decode tok/s"),
        (lambda d: d["levels"]["8"]["parity"].__setitem__("ratio", 0.5), "disagrees"),
    ],
)
def test_fail_closed_on_malformed_or_unmatched_receipt(mutator, expected_substring: str):
    fixture = gate.valid_fixture()
    mutator(fixture)
    checks = gate.evaluate_receipt(fixture)
    assert checks["pass"] is False
    assert any(expected_substring.lower() in msg.lower() for msg in checks["failures"]), checks["failures"]


def test_stricter_custom_thresholds_are_enforced():
    fixture = gate.valid_fixture()
    checks_c8 = gate.evaluate_receipt(fixture, min_c8_agg_tps=170.0)
    assert checks_c8["pass"] is False
    assert checks_c8["c8_min_aggregate_tok_s"] == 170.0
    assert any("164.20" in msg and "170.00" in msg for msg in checks_c8["failures"])

    checks_c1 = gate.evaluate_receipt(fixture, min_c1_agg_tps=70.0)
    assert checks_c1["pass"] is False
    assert checks_c1["c1_min_aggregate_tok_s"] == 70.0
    assert any("64.50" in msg and "70.00" in msg for msg in checks_c1["failures"])


def test_parse_worker_group_fallback_uses_tokens_per_request():
    row = gate._parse_worker_group(
        {
            "concurrency": 8,
            "eo_slots": 8,
            "identical": 7,
            "total": 8,
            "tokens_per_request": 129,
            "prefill_s": 0.5,
            "decode_s": 4.0,
            "ttft_s": {"mean": 0.1, "p50": 0.1, "p95": 0.1, "max": 0.1, "per_request": [0.1] * 8},
            "gpu_gib": 24.0,
        },
        8,
    )
    # 8 requests * (129 - 1) decode tokens / 4.0 s = 256.0 tok/s (not 8 * identical / 4.0)
    assert row["aggregate_tok_s"] == 256.0
    assert row["per_request_tok_s"] == 32.0


def test_self_test_cli_passes_all_controls():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/dgx_spark_strata_q4_gate.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "recorded-single-slot-c8-58.35" in proc.stdout
    assert "c8-below-115-matched-slots" in proc.stdout
    assert "c1-decode-below-60" in proc.stdout
    assert "missing-concurrency-c1" in proc.stdout
    assert "missing-concurrency-c2" in proc.stdout
    assert "missing-concurrency-c4" in proc.stdout
    assert "missing-concurrency-c8" in proc.stdout
    assert "parity-mismatch-c8" in proc.stdout
    assert "valid-fixture-c1-2-4-8" in proc.stdout
    assert "G67 controls: PASS (9/9)" in proc.stdout


def test_one_command_end_to_end_writes_verifiable_receipt(tmp_path: Path):
    """Build test_strata_q4_worker if needed, run ONE gate command, and verify its JSON receipt."""
    native_dir = ROOT / "layer-splice" / "native"
    worker_bin = native_dir / "test_strata_q4_worker"
    if not worker_bin.exists():
        subprocess.run(["make", "-C", str(native_dir), "lsp1.o", "test_strata_q4_worker"], check=True)

    out_receipt = tmp_path / "dgx-spark-gate-receipt.json"
    commit_sha = "abcdef0123456789abcdef0123456789abcdef01"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/dgx_spark_strata_q4_gate.py"),
            "--worker",
            str(worker_bin),
            "--prompts",
            str(PROMPTS),
            "--concurrencies",
            "1,2,4,8",
            "--gen",
            "16",
            "--commit",
            commit_sha,
            "--out",
            str(out_receipt),
            "--json-stdout",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out_receipt.is_file()

    receipt = json.loads(out_receipt.read_text(encoding="utf-8"))
    assert json.loads(proc.stdout) == receipt
    assert receipt["schema"] == gate.SCHEMA
    assert receipt["measurement_kind"] == "synthetic"
    assert receipt["model"] == "synthetic-fake-multislot-q4"
    assert receipt["host"]["target"] == "synthetic-cpu"
    assert receipt["commit"] == commit_sha
    assert receipt["concurrencies"] == [1, 2, 4, 8]
    assert receipt["eo.slots"] == {"1": 1, "2": 2, "4": 4, "8": 8}
    assert receipt["verdict"] == "pass"

    for c in (1, 2, 4, 8):
        row = receipt["levels"][str(c)]
        assert row["concurrency"] == c
        assert row["eo.slots"] == c
        assert row["aggregate_tok_s"] > 0
        assert row["per_request_tok_s"] > 0
        assert row["ttft_ms"]["p50"] > 0
        assert len(row["ttft_ms"]["per_request"]) == c
        assert row["gpu_gib"] > 0
        assert row["parity"]["identical"] == c
        assert row["parity"]["total"] == c
        assert row["parity"]["ratio"] == 1.0
        assert row["parity"]["pass"] is True

    # Plain CLI --verify MUST reject synthetic receipts; --allow-synthetic accepts them.
    ver_default = subprocess.run(
        [sys.executable, str(ROOT / "tools/dgx_spark_strata_q4_gate.py"), "--verify", str(out_receipt)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver_default.returncode == 1
    assert "synthetic receipt rejected" in ver_default.stderr

    ver_syn = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/dgx_spark_strata_q4_gate.py"),
            "--verify",
            str(out_receipt),
            "--allow-synthetic",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver_syn.returncode == 0, ver_syn.stdout + ver_syn.stderr


def test_parity_test_mode_drives_matched_per_c_subprocesses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Exercise parity-test mode (the DGX Spark ls-worker-strata-q4 path) with a stub worker."""
    stub_worker = tmp_path / "fake-ls-worker-strata-q4"
    stub_worker.write_text(
        f"""#!{sys.executable}
import json, sys, time
from pathlib import Path
args = sys.argv[1:]
def get(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default
c = int(get("--concurrency", "1"))
slots = int(get("--slots", "1"))
gen = int(get("--gen", "16"))
kv = get("--kv", "fp16")
report = Path(get("--report"))
fault = get("--fault-inject", "none")
decode_s = 0.002 * (1.0 + 0.1 * c)
prefill_s = 0.0005 * c
ident = c - 1 if fault != "none" else c
doc = {{
    "slots_max": slots,
    "eo_slots": slots,
    "mode": "concurrency-gate",
    "gen": gen,
    "kv_format": kv,
    "fault": fault,
    "identical": ident,
    "total": c,
    "pass": ident == c,
    "groups": [{{
        "concurrency": c,
        "slots": c,
        "eo_slots": slots,
        "identical": ident,
        "total": c,
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "c1_wall_tps": round((gen - 1) / decode_s, 2),
        "c1_gpu_tps": round((gen - 1) / decode_s, 2),
        "agg_wall_tps": round(c * (gen - 1) / decode_s, 2),
        "agg_gpu_tps": round(c * (gen - 1) / decode_s, 2),
        "ttft_s": {{
            "mean": round(prefill_s / c, 6),
            "p50": round(prefill_s / c, 6),
            "p95": round(prefill_s / c, 6),
            "max": round(prefill_s / c, 6),
            "per_request": [round(prefill_s / c, 6)] * c,
        }},
        "gpu_gib": round(20.0 + 0.5 * c, 3),
        "gpu_mem_source": "cuda-delta",
        "state_mib": float(128 * c),
        "first_diff_prompt": 0 if ident != c else -1,
        "first_diff_tok": 1 if ident != c else -1,
        "first_diff_solo": 10 if ident != c else -1,
        "first_diff_batch": 99 if ident != c else -1,
    }}],
}}
report.write_text(json.dumps(doc))
sys.exit(0 if ident == c else 3)
""",
        encoding="utf-8",
    )
    stub_worker.chmod(0o755)

    # Disable nvidia-smi polling in unit tests so the test does not depend on host GPUs.
    monkeypatch.setattr(gate, "_query_gpu_memory_mib", lambda _gpu: None)

    fake_model = tmp_path / "Qwen4-35B-A3B-Compact.strata"
    fake_model.write_bytes(b"stub")

    # 1. On a non-DGX Spark host (e.g. x86_64 with no GB10 GPU), parity-test MUST fail closed
    #    rather than fabricating host.target='dgx-spark'.
    monkeypatch.setattr(gate, "_query_gpu_name", lambda _gpu: None)
    monkeypatch.setattr(gate.platform, "machine", lambda: "x86_64")
    x86_receipt = tmp_path / "x86-stub-receipt.json"
    rc_x86 = gate.main(
        [
            "--mode",
            "parity-test",
            "--worker",
            str(stub_worker),
            "--model",
            str(fake_model),
            "--prompts",
            str(PROMPTS),
            "--concurrencies",
            "1,2,4,8",
            "--gen",
            "32",
            "--commit",
            "1234567890abcdef1234567890abcdef12345678",
            "--out",
            str(x86_receipt),
        ]
    )
    assert rc_x86 == 1
    x86_doc = json.loads(x86_receipt.read_text(encoding="utf-8"))
    assert x86_doc["verdict"] == "fail"
    assert x86_doc["host"]["target"] != "dgx-spark"
    assert any("aarch64" in m or "gb10" in m.lower() for m in x86_doc["checks"]["failures"])

    # 2. On a DGX Spark host (Linux aarch64 + NVIDIA GB10), matched parity-test passes.
    monkeypatch.setattr(gate.platform, "system", lambda: "Linux")
    monkeypatch.setattr(gate.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(gate, "_query_gpu_name", lambda _gpu: "NVIDIA GB10")
    out_receipt = tmp_path / "matched-receipt.json"

    rc = gate.main(
        [
            "--mode",
            "parity-test",
            "--worker",
            str(stub_worker),
            "--model",
            str(fake_model),
            "--prompts",
            str(PROMPTS),
            "--concurrencies",
            "1,2,4,8",
            "--gen",
            "32",
            "--commit",
            "1234567890abcdef1234567890abcdef12345678",
            "--out",
            str(out_receipt),
        ]
    )
    assert rc == 0
    receipt = json.loads(out_receipt.read_text(encoding="utf-8"))
    assert receipt["verdict"] == "pass"
    assert receipt["host"]["target"] == "dgx-spark"
    assert receipt["host"]["gpu"] == "NVIDIA GB10"
    assert receipt["eo.slots"] == {"1": 1, "2": 2, "4": 4, "8": 8}
    assert receipt["levels"]["1"]["gpu_gib"] == 20.5
    assert receipt["levels"]["8"]["gpu_gib"] == 24.0
    assert receipt["levels"]["8"]["parity"]["identical"] == 8

    # 3. Worker reporting contradictory top-level eo_slots=1 or total=16 must fail closed (exit 2).
    bad_top_worker = tmp_path / "bad-top-ls-worker-strata-q4"
    bad_top_worker.write_text(
        stub_worker.read_text(encoding="utf-8").replace('"eo_slots": slots,', '"eo_slots": 1,', 1),
        encoding="utf-8",
    )
    bad_top_worker.chmod(0o755)
    rc_bad_top = gate.main(
        [
            "--mode",
            "parity-test",
            "--worker",
            str(bad_top_worker),
            "--model",
            str(fake_model),
            "--prompts",
            str(PROMPTS),
            "--concurrencies",
            "1,2,4,8",
            "--gen",
            "32",
            "--commit",
            "1234567890abcdef1234567890abcdef12345678",
        ]
    )
    assert rc_bad_top == 2

    # Now force parity failure via FAULT_INJECT inside stub: gate must exit 1 and write verdict=fail.
    failing_worker = tmp_path / "failing-ls-worker-strata-q4"
    failing_worker.write_text(
        stub_worker.read_text(encoding="utf-8").replace(
            'fault = get("--fault-inject", "none")',
            'fault = "swap-slots" if c == 8 else "none"',
        ),
        encoding="utf-8",
    )
    failing_worker.chmod(0o755)
    fail_receipt = tmp_path / "matched-fail-receipt.json"
    rc_fail = gate.main(
        [
            "--mode",
            "parity-test",
            "--worker",
            str(failing_worker),
            "--model",
            str(fake_model),
            "--prompts",
            str(PROMPTS),
            "--concurrencies",
            "1,2,4,8",
            "--gen",
            "32",
            "--commit",
            "1234567890abcdef1234567890abcdef12345678",
            "--out",
            str(fail_receipt),
        ]
    )
    assert rc_fail == 1
    fail_doc = json.loads(fail_receipt.read_text(encoding="utf-8"))
    assert fail_doc["verdict"] == "fail"
    assert any("c=8" in msg and "parity mismatch" in msg.lower() for msg in fail_doc["checks"]["failures"])

    # Contradictory worker report: exit 3 + pass:false + first_diff even when identical==total
    # must still fail closed (verdict=fail, exit 1).
    contradict_worker = tmp_path / "contradict-ls-worker-strata-q4"
    contradict_worker.write_text(
        stub_worker.read_text(encoding="utf-8")
        .replace(
            'ident = c - 1 if fault != "none" else c',
            'ident = c\ncontradict = (c == 8)',
        )
        .replace('"pass": ident == c,', '"pass": not contradict,')
        .replace(
            '"first_diff_prompt": 0 if ident != c else -1,',
            '"first_diff_prompt": 1 if contradict else -1,',
        )
        .replace(
            '"first_diff_tok": 1 if ident != c else -1,',
            '"first_diff_tok": 1 if contradict else -1,',
        )
        .replace(
            '"first_diff_solo": 10 if ident != c else -1,',
            '"first_diff_solo": 41 if contradict else -1,',
        )
        .replace(
            '"first_diff_batch": 99 if ident != c else -1,',
            '"first_diff_batch": 99 if contradict else -1,',
        )
        .replace("sys.exit(0 if ident == c else 3)", "sys.exit(3 if contradict else 0)"),
        encoding="utf-8",
    )
    contradict_worker.chmod(0o755)
    contradict_receipt = tmp_path / "matched-contradict-receipt.json"
    rc_contra = gate.main(
        [
            "--mode",
            "parity-test",
            "--worker",
            str(contradict_worker),
            "--model",
            str(fake_model),
            "--prompts",
            str(PROMPTS),
            "--concurrencies",
            "1,2,4,8",
            "--gen",
            "32",
            "--commit",
            "1234567890abcdef1234567890abcdef12345678",
            "--out",
            str(contradict_receipt),
        ]
    )
    assert rc_contra == 1
    contra_doc = json.loads(contradict_receipt.read_text(encoding="utf-8"))
    assert contra_doc["verdict"] == "fail"
    assert contra_doc["levels"]["8"]["parity"]["pass"] is False
    assert contra_doc["levels"]["8"]["parity"]["first_diff"] is not None
    assert any("first_diff" in msg for msg in contra_doc["checks"]["failures"])


def test_ci_workflow_contract():
    assert WORKFLOW.is_file(), f"missing CI workflow {WORKFLOW}"
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "pull_request" in text
    assert "branches: [main]" in text
    assert "tools/dgx_spark_strata_q4_gate.py --self-test" in text
    assert "tools/test_dgx_spark_strata_q4_gate.py" in text
    assert "test_strata_q4_worker" in text
    assert "--allow-synthetic" in text
    assert "continue-on-error" not in text
    assert ": write" not in text
