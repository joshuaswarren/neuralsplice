"""Model-free tests for the 13-gate planted-fault and float64 KL verification harness."""
from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from verify import cli, client, gates_core, gates_served, kl_eval
from verify.mock_server import FAULTS, Mock


def _row(ids: list[int], logits: list[float], row_lse: float) -> kl_eval.TopKRow:
    return kl_eval.TopKRow(top_ids=ids, top_logits=logits, row_lse=row_lse)


class Float64KlTests(unittest.TestCase):
    def test_identical_reversed_and_missing_support_kl(self):
        ctrl = _row([1, 2], [math.log(0.9), math.log(0.1)], 0.0)
        same = kl_eval.row_top_and_kld(ctrl, ctrl, 16, 16)
        self.assertEqual((same.kl, same.missing_support, same.ref_support), (0.0, 0, 2))
        rev_row = _row([2, 1], [math.log(0.9), math.log(0.1)], 0.0)
        rev = kl_eval.row_top_and_kld(ctrl, rev_row, 16, 16)
        self.assertAlmostEqual(rev.kl, 1.7577797, places=3)
        lse = math.log(math.exp(2.0) + math.exp(1.0))
        miss_row = _row([3, 4], [2.0, 1.0], lse)
        miss = kl_eval.row_top_and_kld(ctrl, miss_row, 16, 16)
        self.assertEqual(miss.missing_support, 2)
        self.assertTrue(math.isfinite(miss.kl) and miss.kl > 0.5)

    def test_float64_precision_preserved_below_float32_noise_floor(self):
        self.assertEqual(sys.float_info.mant_dig, 53)
        ctrl = _row([1, 2], [math.log(0.9), math.log(0.1)], 0.0)
        delta = 1e-4
        logits = [math.log(0.9) + delta, math.log(0.1)]
        lse = math.log(math.exp(logits[0]) + math.exp(logits[1]))
        got = kl_eval.row_top_and_kld(ctrl, _row([1, 2], logits, lse), 16, 16)
        exact = 0.9 * (math.log(0.9) - (logits[0] - lse)) + 0.1 * (math.log(0.1) - (logits[1] - lse))
        self.assertGreater(got.kl, 0.0)
        self.assertAlmostEqual(got.kl, exact, places=12)

    def test_tail_mass_accounting_is_nonnegative_and_exact(self):
        ref = _row([1, 2], [math.log(0.5), math.log(0.3)], 0.0)
        cand = _row([1, 2], [math.log(0.4), math.log(0.2)], 0.0)
        sample = kl_eval.row_top_and_kld(ref, cand, 16, 16)
        expected = 0.5 * math.log(0.5 / 0.4) + 0.3 * math.log(0.3 / 0.2) + 0.2 * math.log(0.2 / 0.4)
        self.assertAlmostEqual(sample.kl, expected, places=10)

    def test_rejects_empty_width_mismatch_duplicate_oob_nan_inf_and_overflow(self):
        ctrl = _row([1, 2], [math.log(0.9), math.log(0.1)], 0.0)
        with self.assertRaises(ValueError):
            kl_eval.row_top_and_kld(_row([], [], 0.0), _row([], [], 0.0), 16, 16)
        bad_rows = [
            _row([1], [-0.1], 0.0),
            _row([1, 1], [-0.7, -0.7], 0.0),
            _row([1, 16], [-0.1, -2.3], 0.0),
            _row([-1, 2], [-0.1, -2.3], 0.0),
            _row([1, 2], [math.nan, 0.0], 0.0),
            _row([1, 2], [math.inf, 0.0], 0.0),
            _row([1, 2], [1e30, 0.0], 0.0),
            _row([1, 2], [0.0, 0.0], math.nan),
            _row([1, 2], [0.0, 0.0], -5.0),
        ]
        for bad in bad_rows:
            with self.assertRaises(ValueError):
                kl_eval.row_top_and_kld(ctrl, bad, 16, 16)

    def test_evaluate_kl_doc_enforces_documented_tolerances(self):
        at_bar = {"mean_kl": kl_eval.DEFAULT_MAX_MEAN_KL, "peak_kl": kl_eval.DEFAULT_MAX_PEAK_KL, "tokens_compared": 16}
        self.assertTrue(kl_eval.evaluate_kl_doc(at_bar).passed)
        over_mean = {"mean_kl": kl_eval.DEFAULT_MAX_MEAN_KL + 1e-6, "peak_kl": 0.1, "tokens_compared": 16}
        res_mean = kl_eval.evaluate_kl_doc(over_mean)
        self.assertFalse(res_mean.passed)
        self.assertIn("mean_kl", res_mean.line)
        over_peak = {"mean_kl": 0.01, "peak_kl": kl_eval.DEFAULT_MAX_PEAK_KL + 1e-6, "tokens_compared": 16}
        res_peak = kl_eval.evaluate_kl_doc(over_peak)
        self.assertFalse(res_peak.passed)
        self.assertIn("peak_kl", res_peak.line)
        for bad in (
            {"mean_kl": -0.01, "peak_kl": 0.0, "tokens_compared": 16},
            {"mean_kl": math.nan, "peak_kl": 0.0, "tokens_compared": 16},
            {"mean_kl": True, "peak_kl": 0.0, "tokens_compared": 16},
            {"mean_kl": 0.0, "peak_kl": 0.0},
            {"mean_kl": 0.0, "peak_kl": 0.0, "tokens_compared": True},
        ):
            self.assertFalse(kl_eval.evaluate_kl_doc(bad, min_tokens=16).passed)
        self.assertTrue(kl_eval.evaluate_kl_doc({"mean_kl": 0.0, "peak_kl": 0.0}, min_tokens=0).passed)

    def test_kl_eval_command_and_trace_files_fail_closed_outside_tolerance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = {"vocab_size": 16, "rows": [{"top_ids": [1, 2], "top_logits": [math.log(0.9), math.log(0.1)], "row_lse": 0.0}]}
            cand_ok = ref
            cand_bad = {"vocab_size": 16, "rows": [{"top_ids": [2, 1], "top_logits": [math.log(0.9), math.log(0.1)], "row_lse": 0.0}]}
            ref_p, ok_p, bad_p = root / "ref.json", root / "ok.json", root / "bad.json"
            ref_p.write_text(json.dumps(ref))
            ok_p.write_text(json.dumps(cand_ok))
            bad_p.write_text(json.dumps(cand_bad))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["kl-eval", "--ref-trace", str(ref_p), "--cand-trace", str(ok_p)]), 0)
                self.assertEqual(cli.main(["kl-eval", "--ref-trace", str(ref_p), "--cand-trace", str(bad_p)]), 1)

    def test_kl_eval_self_check_cli_passes(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["kl-eval", "--self-check"])
        self.assertEqual(code, 0)
        self.assertIn("PASS kl-eval self-check", buf.getvalue())

    def test_kl_eval_custom_command_fails_on_nonzero_exit_and_high_kl(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "emit_kl.py"
            script.write_text(
                "import json, sys\n"
                "open(sys.argv[1], 'w').write(json.dumps({'mean_kl': float(sys.argv[2]), "
                "'peak_kl': float(sys.argv[3]), 'tokens_compared': 128}))\n"
            )
            py = shlex.quote(sys.executable)
            ok = kl_eval.kl_eval(f"{py} {shlex.quote(str(script))} {{out}} 0.01 0.08", "http://127.0.0.1:1")
            self.assertTrue(ok.passed)
            self.assertEqual(ok.metrics["mean_kl"], 0.01)
            bad = kl_eval.kl_eval(f"{py} {shlex.quote(str(script))} {{out}} 0.12 0.80", "http://127.0.0.1:1")
            self.assertFalse(bad.passed)
            self.assertIn("mean_kl", bad.line)
            self.assertIn("peak_kl", bad.line)
            bad_exit = kl_eval.kl_eval(f"{py} -c 'import sys; sys.exit(3)'", "http://127.0.0.1:1")
            self.assertFalse(bad_exit.passed)
            self.assertIn("exited 3", bad_exit.line)


class ThirteenGateHarnessTests(unittest.TestCase):
    def test_selftest_all_thirteen_gates_pass_clean_and_fail_planted(self):
        self.assertEqual(len(cli.ORDER), 13)
        self.assertEqual(len(FAULTS), 13)
        self.assertEqual({cli.fault_for(g) for g in cli.ORDER}, set(FAULTS))
        args = cli.parser().parse_args(["selftest"])
        clean, planted = cli.selftest(cli.inputs(args, samples=True))
        self.assertEqual(len(clean), 13)
        self.assertEqual(cli.validate_selftest(clean, planted), [])
        for res in clean:
            self.assertFalse(res.skipped, f"{res.gate} was skipped")
            self.assertTrue(res.passed, f"{res.gate} failed clean: {res.line}")
            self.assertFalse(planted[res.gate].skipped, f"{res.gate} skipped under planted fault")
            self.assertFalse(planted[res.gate].passed, f"{res.gate} stayed green under planted fault")

    def test_selftest_cli_exits_zero_and_reports_all_thirteen_gates_and_faults_by_name(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["selftest"])
        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn("selftest: 13 gates, 0 problems, 0 skipped", out)
        for gate in cli.ORDER:
            fault = cli.fault_for(gate)
            self.assertIn(f"PASS {gate}:", out)
            self.assertIn(f"planted {gate} (fault={fault}): FAIL {gate}:", out)

    def test_honest_control_gate_mock_accepts_all_thirteen_gates(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["gate", "--mock"])
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("gate: 13 passed, 0 failed, 0 skipped", out.getvalue())

    def test_validate_selftest_fails_closed_on_missing_or_skipped_gates(self):
        clean = [client.GateResult(g, True, "ok") for g in cli.ORDER]
        planted = {g: client.GateResult(g, False, "rejected") for g in cli.ORDER}
        self.assertEqual(cli.validate_selftest(clean, planted), [])

        missing_clean = cli.validate_selftest(clean[:-1], planted)
        self.assertTrue(any("missing clean gate: kl_eval" in p for p in missing_clean), missing_clean)

        planted_drop = dict(planted)
        planted_drop.pop("grounded")
        missing_planted = cli.validate_selftest(clean, planted_drop)
        self.assertTrue(any("missing planted-fault gate: grounded (fault=fabricate)" in p for p in missing_planted), missing_planted)

        skipped_clean = [client.skipped("mmlu", "missing data") if r.gate == "mmlu" else r for r in clean]
        problems_sc = cli.validate_selftest(skipped_clean, planted)
        self.assertTrue(any("mmlu was skipped on the clean stand-in" in p for p in problems_sc), problems_sc)

        planted_skip = dict(planted)
        planted_skip["tools"] = client.skipped("tools", "missing chains")
        problems_sp = cli.validate_selftest(clean, planted_skip)
        self.assertTrue(any("tools was skipped with fault tools planted" in p for p in problems_sp), problems_sp)

        planted_green = dict(planted)
        planted_green["grounded"] = client.GateResult("grounded", True, "vacuous")
        problems_pg = cli.validate_selftest(clean, planted_green)
        self.assertTrue(any("grounded stayed green with fault fabricate planted" in p for p in problems_pg), problems_pg)

    def test_validate_gate_results_fails_closed_on_missing_or_skipped_gate(self):
        full = [client.GateResult(g, True, "ok") for g in cli.ORDER]
        self.assertEqual(cli.validate_gate_results(cli.ORDER, full), [])
        missing = cli.validate_gate_results(cli.ORDER, full[:-1])
        self.assertTrue(any("missing gate(s): kl_eval" in p for p in missing), missing)
        with_skip = [client.skipped("kl_eval", "needs --kl-cmd") if r.gate == "kl_eval" else r for r in full]
        skipped_probs = cli.validate_gate_results(cli.ORDER, with_skip)
        self.assertTrue(any("skipped gate(s): kl_eval" in p for p in skipped_probs), skipped_probs)

    def test_gate_mock_fails_when_kl_eval_fault_planted(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["gate", "--mock", "--only", "kl_eval", "--fault", "kl_eval"])
        self.assertEqual(code, 1)
        self.assertIn("FAIL kl_eval:", out.getvalue())

    def test_gate_enforces_kl_tolerance_across_any_gate_metrics(self):
        clean_res = gates_core.GateResult("hashes", True, "6/6 equal", metrics={"mean_kl": 0.001, "peak_kl": 0.01})
        self.assertEqual(kl_eval.enforce_kl_tolerances([clean_res]), [])
        bad_res = gates_core.GateResult("hashes", True, "6/6 equal", metrics={"mean_kl": 0.09, "peak_kl": 0.75})
        violations = kl_eval.enforce_kl_tolerances([bad_res])
        self.assertEqual(len(violations), 1)
        self.assertIn("hashes", violations[0])
        self.assertIn("mean_kl", violations[0])
        self.assertIn("peak_kl", violations[0])

    def test_gate_fails_closed_on_zero_executed_or_skipped_gate(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["gate", "--url", "http://127.0.0.1:1", "--only", "hashes"])
        self.assertEqual(code, 1)
        self.assertIn("0 gates executed", err.getvalue())
        self.assertIn("skipped gate(s): hashes", err.getvalue())
        out2, err2 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out2), contextlib.redirect_stderr(err2):
            code2 = cli.main(["gate", "--mock", "--only", "hashes", "--skip", "hashes"])
        self.assertEqual(code2, 2)
        self.assertIn("no gates selected", err2.getvalue())

    def test_hashes_topology_layering_and_seed_shift(self):
        table = gates_core.sample_table()
        alt = "0" * 64
        table["expected"]["tp2"] = {"fibonacci-raw": {"greedy": alt, "sampled": [alt, alt]}}
        resolved = gates_core.expected(table, profile="default", tp=2, pp=1)
        self.assertEqual(resolved["fibonacci-raw"]["greedy"], alt)
        self.assertEqual(resolved["gpu-chat-no-think"]["greedy"], table["expected"]["*"]["gpu-chat-no-think"]["greedy"])
        args = cli.parser().parse_args(["mock"])
        given = cli.inputs(args, samples=True)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hashes.json"
            p.write_text(json.dumps(table))
            with cli.stand_in(given) as server, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["gate", "--url", server.url, "--hashes", str(p), "--only", "hashes"]), 0)
            with cli.stand_in(given, fault="hashes") as bad, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["gate", "--url", bad.url, "--hashes", str(p), "--only", "hashes"]), 1)

    def test_nondeterminism_fails_closed_when_load_overlap_is_unreported(self):
        table = gates_core.sample_table()
        replies = [client.Reply(200, sha256="a" * 64, tokens=4, text="same") for _ in range(16)]

        class _FakeClient:
            def together(self, *_args, **_kwargs):
                return replies, None

        res = gates_core.nondeterminism(_FakeClient(), table, n=8)
        self.assertFalse(res.passed)
        self.assertIn("load", res.line.lower())

    def test_parity_gates_fail_closed_without_cache_or_prompt_evidence(self):
        class _FakeClient:
            def __init__(self, replies):
                self._replies = list(replies)

            def post(self, *_args, **_kwargs):
                return self._replies.pop(0)

            def json(self, *_args, **_kwargs):
                return {}

        r_no_cache = client.Reply(200, sha="a" * 12, tokens=10, text="same", cached_tokens=None, prompt_tokens=200)
        res_cache = gates_core.cache_parity(_FakeClient([r_no_cache, r_no_cache, r_no_cache]), tokens=16)
        self.assertFalse(res_cache.passed)
        self.assertIn("cached_tokens", res_cache.line)
        r_short = client.Reply(200, sha="a" * 12, tokens=10, text="same", cached_tokens=200, prompt_tokens=32)
        res_short = gates_core.long_context_probe(_FakeClient([r_short, r_short]), sizes=(256,), tokens=16)
        self.assertFalse(res_short.passed)
        self.assertIn("prompt_tokens", res_short.line)

    def test_image_prefix_cache_text_only_fail_closed_and_stale_image_rejection(self):
        args = cli.parser().parse_args(["mock"])
        given = cli.inputs(args, samples=True)
        with Mock(name="text-only", supports_vision=False, delay=0.002, chunk_delay=0.0002, prefill_tps=4000.0) as m:
            res = cli.gates(given, m.url, ["image_prefix_cache"], echo=False)[0]
            self.assertTrue(res.passed, res.line)
            self.assertEqual(res.metrics["mode"], "text_only_fail_closed")
        with Mock(name="stale-img", supports_vision=True, ignore_image_content=True, delay=0.002, chunk_delay=0.0002, prefill_tps=4000.0) as m:
            res = cli.gates(given, m.url, ["image_prefix_cache"], echo=False)[0]
            self.assertFalse(res.passed, "stale image KV reuse must fail closed")

    def test_image_prefix_cache_fails_when_text_baseline_turn_fails(self):
        def row(ok=True, **kw):
            base = {
                "ok": ok,
                "status": 200 if ok else 500,
                "content": "Ack.",
                "error": "boom" if not ok else None,
                "ttft_s": 0.01,
                "prompt_tokens": 100,
                "cached_tokens": 80,
            }
            base.update(kw)
            return base

        replies = [
            row(ttft_s=0.10, prompt_tokens=100, cached_tokens=0),
            row(ok=False),
            row(ttft_s=0.01, prompt_tokens=120, cached_tokens=80, content="Red."),
            row(prompt_tokens=150, cached_tokens=120),
            row(prompt_tokens=120, cached_tokens=60),
            row(prompt_tokens=150, cached_tokens=100),
        ]
        with mock.patch.object(gates_served, "chat_request", side_effect=replies):
            res = gates_served.image_prefix_cache_gate("http://127.0.0.1:1", "mock", mock=True)
        self.assertFalse(res.passed)
        self.assertIn("turn2", res.line)

    def test_ci_workflow_runs_on_every_pr_without_path_filters(self):
        workflow = (REPO_ROOT / ".github" / "workflows" / "verify-harness.yaml").read_text(encoding="utf-8")
        self.assertIn("pull_request:", workflow)
        self.assertNotIn("paths:", workflow)
        self.assertNotIn("paths-ignore:", workflow)
        self.assertIn("python3 -m tools.verify selftest", workflow)
        self.assertIn("python3 -m tools.verify gate --mock", workflow)
        self.assertIn("python3 -m tools.verify kl-eval --self-check", workflow)
        self.assertIn("test_verify_harness.py", workflow)


if __name__ == "__main__":
    unittest.main()
