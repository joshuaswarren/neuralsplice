#!/usr/bin/env python3
"""Tests for Pillar D: SPLM codec, trainer, gate, and the Python/Zig
round-trip (numpy forward == splm-dump forward on the same blob).

Run: python3 -m unittest test_metacontroller -v   (from layer-splice/tools/)
"""

import hashlib
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metacontroller_splm as splm
import metacontroller_train as trainer
import metacontroller_gate as gate

import numpy as np

TOOLS = os.path.dirname(os.path.abspath(__file__))
SPLICE_CORE = os.path.join(TOOLS, "..", "native", "splice-core")


def make_blob(dir_, dtype=np.float32):
    rng = np.random.default_rng(7)
    w1 = rng.normal(size=(6, 11)).astype(np.float32)
    b1 = rng.normal(size=6).astype(np.float32)
    w2 = rng.normal(size=(1, 6)).astype(np.float32)
    b2 = rng.normal(size=1).astype(np.float32)
    mean = rng.normal(size=8).astype(np.float32)
    std = np.abs(rng.normal(size=8)).astype(np.float32) + 0.5
    p = os.path.join(dir_, "m.splm")
    splm.save(p, w1, b1, w2, b2, raw_feat_dim=8, mean=mean, std=std, dtype=dtype)
    return p, (w1, b1, w2, b2, mean, std)


class TestSplmCodec(unittest.TestCase):
    def test_roundtrip_f32(self):
        with tempfile.TemporaryDirectory() as d:
            p, (w1, b1, w2, b2, mean, std) = make_blob(d)
            m = splm.load(p)
            np.testing.assert_array_equal(m["w1"], w1)
            np.testing.assert_array_equal(m["b2"], b2)
            np.testing.assert_array_equal(m["mean"], mean)
            self.assertEqual(m["in_dim"], 11)
            self.assertEqual(m["raw_feat_dim"], 8)

    def test_roundtrip_f16(self):
        with tempfile.TemporaryDirectory() as d:
            p, (w1, *_rest) = make_blob(d, dtype=np.float16)
            m = splm.load(p)
            np.testing.assert_allclose(m["w1"], w1.astype(np.float16).astype(np.float32), atol=1e-3)

    def test_bad_magic_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bad.splm")
            Path(p).write_bytes(b"XXXX" + b"\x00" * 64)
            with self.assertRaises(ValueError):
                splm.load(p)

    def _mutated_blob(self, d, patch, tail=None):
        p, _ = make_blob(d)
        data = bytearray(Path(p).read_bytes())
        patch(data)
        q = os.path.join(d, "mut.splm")
        Path(q).write_bytes(bytes(data) + (tail or b""))
        return q

    def _patch_u32(self, off, val):
        return lambda data: data.__setitem__(
            slice(off, off + 4), int(val).to_bytes(4, "little"))

    def test_zig_refusals_mirrored(self):
        """load() must refuse every blob splm.zig's load() refuses."""
        cases = {
            "zero_in_dim": self._patch_u32(8, 0),
            "zero_hidden": self._patch_u32(12, 0),
            "zero_out_dim": self._patch_u32(16, 0),
            "in_dim_over_cap": self._patch_u32(8, 129),
            "raw_feat_gt_in_dim": self._patch_u32(24, 12),
            "bad_dtype": self._patch_u32(20, 2),
        }
        for name, patch in cases.items():
            with self.subTest(case=name):
                with tempfile.TemporaryDirectory() as d:
                    with self.assertRaises(ValueError):
                        splm.load(self._mutated_blob(d, patch))

    def test_truncated_weights_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p, _ = make_blob(d)
            data = Path(p).read_bytes()
            q = os.path.join(d, "mut.splm")
            Path(q).write_bytes(data[: splm.HEADER_SIZE + 4])
            with self.assertRaises(ValueError):
                splm.load(q)

    def test_truncated_norm_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p, _ = make_blob(d)
            data = Path(p).read_bytes()
            q = os.path.join(d, "mut.splm")
            Path(q).write_bytes(data[:-4])
            with self.assertRaises(ValueError):
                splm.load(q)

    def test_bad_norm_block_rejected(self):
        """Negative, NaN or subnormal std, NaN mean: all refused like Zig."""
        for name, fill in (("neg_std", -1.0), ("nan_std", float("nan")),
                           ("subnorm_std", 1e-42)):
            with self.subTest(case=name):
                with tempfile.TemporaryDirectory() as d:
                    p, _ = make_blob(d)
                    data = bytearray(Path(p).read_bytes())
                    std_off = splm.HEADER_SIZE + (6 * 11 + 6 + 6 + 1) * 4 + 8 * 4
                    data[std_off:std_off + 4] = np.float32(fill).tobytes()
                    q = os.path.join(d, "mut.splm")
                    Path(q).write_bytes(bytes(data))
                    with self.assertRaises(ValueError):
                        splm.load(q)
        with tempfile.TemporaryDirectory() as d:
            p, _ = make_blob(d)
            data = bytearray(Path(p).read_bytes())
            mean_off = splm.HEADER_SIZE + (6 * 11 + 6 + 6 + 1) * 4
            data[mean_off:mean_off + 4] = np.float32(float("nan")).tobytes()
            q = os.path.join(d, "mut.splm")
            Path(q).write_bytes(bytes(data))
            with self.assertRaises(ValueError):
                splm.load(q)
    def test_action_mask_roundtrip_and_absent(self):
        rng = np.random.default_rng(7)
        w1 = rng.normal(size=(6, 11)).astype(np.float32)
        b1 = rng.normal(size=6).astype(np.float32)
        w2 = rng.normal(size=(1, 6)).astype(np.float32)
        b2 = rng.normal(size=1).astype(np.float32)
        mean, std = np.zeros(8, np.float32), np.ones(8, np.float32)
        with tempfile.TemporaryDirectory() as d:
            masked = os.path.join(d, "masked.splm")
            splm.save(masked, w1, b1, w2, b2, raw_feat_dim=8, mean=mean, std=std,
                      action_mask=(1 << 0) | (1 << 3) | (1 << 13))
            m = splm.load(masked)
            self.assertEqual(m["action_mask"], (1 << 0) | (1 << 3) | (1 << 13))
            # weights unchanged - the mask lives in the header, never in math
            np.testing.assert_array_equal(m["w1"], w1)
            plain = os.path.join(d, "plain.splm")
            splm.save(plain, w1, b1, w2, b2, raw_feat_dim=8, mean=mean, std=std)
            self.assertIsNone(splm.load(plain)["action_mask"])

    def test_trainer_writes_coverage_mask(self):
        # Gap-1 fix: the trainer stamps the oracle-covered action set into the
        # blob; the serve argmax can then never extrapolate to uncovered arms.
        import metacontroller_train as mct
        eps_path = None
        with tempfile.TemporaryDirectory() as d:
            eps_path = Path(d) / "ep.jsonl"
            out = Path(d) / "m.splm"
            rows = []
            for act in (0, 1, 3, 13):
                rows.append(json.dumps({
                    "f": [0.1, 0, .5, 0, 0, 0, 1, 0], "action_id": act,
                    "accepted": 2, "parity_ok": 1, "coherence_ok": 1,
                    "step_ms": 4.0 if act else 8.0}))
            eps_path.write_text("\n".join(rows))
            mct.main(["--episodes", str(eps_path), "--out", str(out),
                      "--actions", "16", "--epochs", "5"])
            m = splm.load(out)
            self.assertEqual(m["action_mask"], (1 << 0) | (1 << 1) | (1 << 3) | (1 << 13))


class TestZigRoundTrip(unittest.TestCase):
    def test_zig_forward_matches_numpy(self):
        dump = shutil.which("splm-dump") or os.path.join(
            SPLICE_CORE, "zig-out", "bin", "splm-dump"
        )
        if not os.path.exists(dump):
            zig = shutil.which("zig")
            if not zig:
                self.skipTest("no zig toolchain and no splm-dump binary")
            r = subprocess.run([zig, "build"], cwd=SPLICE_CORE, capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(dump):
                self.skipTest(f"splm-dump build failed: {r.stderr[-400:]}")
        with tempfile.TemporaryDirectory() as d:
            p, _ = make_blob(d)
            x = np.random.default_rng(3).normal(size=11).astype(np.float32)
            out = subprocess.run(
                [dump, p, ",".join(f"{v:.9g}" for v in x)],
                capture_output=True, text=True, check=True,
            ).stdout
            header, res = out.strip().split("\n")
            h = json.loads(header)
            self.assertEqual((h["in_dim"], h["hidden_dim"], h["out_dim"]), (11, 6, 1))
            zig_y = json.loads(res)["out"][0]
            np_y = splm.forward(splm.load(p), x)[0]
            self.assertAlmostEqual(zig_y, float(np_y), places=5)


class TestPaired(unittest.TestCase):
    def records(self):
        # One prefill token followed by two retained tokens. Only a repeated
        # suffix makes the second token predictable on the first decision.
        for hit in (False, True):
            for k in range(9):
                prompt = [4, 5, 6, 7, 4, 5] if hit else [1, 2, 3, 7, 4, 5]
                matched = int(hit and k > 0)
                steps = [dict(f=[len(prompt)/8192, 0, .5, 0, 0, 0, 1, 0],
                              action_id=k, offered=matched, matched=matched,
                              accepted=matched+1, parity_ok=1, coherence_ok=1,
                              step_ms=1 if k == 0 else .5 if hit and k == 1 else 3)]
                if not matched:
                    steps.append(dict(steps[0], f=[7/8192, 0, .5, 0, 0, 0, 1, 0],
                                      action_id=0, step_ms=1))
                yield dict(split="dev", request_id=str(hit), arm=k, input_ids=prompt,
                           token_ids=[6, 7, 8], episodes=steps)

    def test_causal_lookup_and_paired_cost_per_emitted_token(self):
        import metacontroller_paired as paired
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "paired.splm"
            paired.train(list(self.records()), path)
            model = splm.load(path)
            for hit in (0, 1):
                x = [6/8192, 0, .5, 0, 0, 0, 1, 0, hit]
                self.assertEqual(np.argmax(splm.forward(model, x)), hit)

    def test_rejects_cross_request_trace_even_at_matching_position(self):
        import metacontroller_paired as paired
        rows = list(self.records())
        for row in rows:
            for ep in row["episodes"]:
                ep["request"] = 1
        rows[1]["episodes"][1]["request"] = 2
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            paired.train(rows, Path(d) / "crossed.splm")

    def test_refuses_leaks_bad_joins_drops_and_false_action_labels(self):
        import metacontroller_paired as paired
        for change in ({"split": "heldout"}, {"token_ids": [6, 8, 9]}, {"episodes": []},
                       {"arm": 0}, {"input_ids": [9, 9]}, {"arm": 13}):
            rows = list(self.records())
            rows[1].update(change)
            with self.assertRaises(ValueError):
                paired.train(rows, None)
        for change in ({"parity_ok": 0}, {"dropped": 1}, {"action_id": 2},
                       {"offered": 1}, {"step_ms": float("nan")}, {"accepted": 0},
                       {"f": [0]*8}):
            rows = list(self.records())
            rows[1]["episodes"][0].update(change)
            with self.assertRaises(ValueError):
                paired.train(rows, None)


class TestTrainer(unittest.TestCase):
    def episodes_file(self, d, n=300):
        rng = np.random.default_rng(1)
        lines = []
        for _ in range(n):
            k = float(rng.choice([2, 4, 8]))
            acc = int(rng.integers(0, int(k) + 1))
            ep = {
                "f": [float(v) for v in rng.normal(size=8)],
                "action_id": int(k // 2 - 1),  # k=2->0, k=4->1, k=8->3 -> clamp
                "step_ms": float(rng.uniform(20, 60)),
                "accepted": acc,
                "parity_ok": int(rng.random() > 0.05),
                "coherence_ok": int(rng.random() > 0.05),
            }
            ep["f"][1] = k
            lines.append(json.dumps(ep))
        p = os.path.join(d, "eps.jsonl")
        with open(p, "w") as f:
            f.write("\n".join(lines) + "\n")
        return p

    def test_train_produces_loadable_blob(self):
        with tempfile.TemporaryDirectory() as d:
            eps = self.episodes_file(d)
            out = os.path.join(d, "m.splm")
            trainer.main(["--episodes", eps, "--out", out, "--actions", "4", "--epochs", "30"])
            m = splm.load(out)
            self.assertEqual(m["in_dim"], 8 + 4)
            self.assertEqual(m["hidden_dim"], 32)
            x = np.zeros(12, np.float32)
            y = splm.forward(m, x)
            self.assertTrue(np.isfinite(y[0]))

    def test_reward_formula(self):
        lagged = np.zeros(8, np.float32)
        lagged[1] = 8
        # Three tokens = two accepted drafts and the target correction.
        eps = [(lagged, action, 40.0, 3, ok, ok) for action, ok in ((4, 1), (0, 1), (4, 0))]
        np.testing.assert_allclose(trainer.rewards(eps, 0.5, 10.0), [65, 75, -435])

    def test_trace_counts_override_nominal_action_width(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'trace.jsonl')
            with open(path, 'w') as f:
                json.dump(dict(f=[0]*8, action_id=14, step_ms=40, accepted=2,
                               offered=2, matched=1, parity_ok=1, coherence_ok=1), f)
            self.assertEqual(trainer.rewards(trainer.load_episodes(path), 0.5, 10)[0], 40)

    def test_large_rewards_keep_action_ranking_and_units(self):
        x = np.eye(2, dtype=np.float32)
        y = np.array([50, 5000], np.float32)
        with np.errstate(over="raise", invalid="raise"):
            w1, b1, w2, b2 = trainer.train(x, y, 32, 200, 0.01)
        pred = np.maximum(x @ w1.T + b1, 0) @ w2.T + b2
        np.testing.assert_allclose(pred.ravel(), y, atol=25)


class TestGate(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.harness = os.path.join(self.d, "oracle.py")
        with open(self.harness, "w") as f:
            f.write("print('oracle')\n")
        self.lock = os.path.join(self.d, "lock.json")
        with open(self.lock, "w") as f:
            json.dump({"harness": {self.harness: hashlib.sha256(b"print('oracle')\n").hexdigest()}}, f)
        self.parity = os.path.join(self.d, "parity.json")
        self.abba = os.path.join(self.d, "abba.json")
        self.ckpt = os.path.join(self.d, "m.splm")
        with open(self.ckpt, "wb") as f:
            f.write(b"SPLM-fake")

    def tearDown(self):
        shutil.rmtree(self.d)

    def _write(self, parity_cases=None, steered=100, static=90, unsteered=80):
        with open(self.parity, "w") as f:
            json.dump({"cases": parity_cases if parity_cases is not None else
                       [{"name": "c1", "bit_exact": True}, {"name": "c2", "bit_exact": True}]}, f)
        with open(self.abba, "w") as f:
            json.dump({"steered_tok_s": steered, "static_k_tok_s": static, "unsteered_tok_s": unsteered}, f)

    def test_promotes_when_all_locks_pass(self):
        self._write()
        dest = os.path.join(self.d, "promoted.splm")
        rc = gate.main(["--checkpoint", self.ckpt, "--lockfile", self.lock,
                        "--parity-report", self.parity, "--abba-report", self.abba,
                        "--promote-to", dest])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.exists(dest))
        rcpt = json.loads(Path(dest + ".receipt.json").read_bytes())
        self.assertTrue(rcpt["promoted"])

    def test_refuses_harness_mismatch(self):
        self._write()
        with open(self.harness, "a") as f:
            f.write("tampered")
        rc = gate.main(["--checkpoint", self.ckpt, "--lockfile", self.lock,
                        "--parity-report", self.parity, "--abba-report", self.abba])
        self.assertEqual(rc, 1)

    def test_refuses_parity_hole(self):
        self._write(parity_cases=[{"name": "c1", "bit_exact": True},
                                  {"name": "c2", "bit_exact": False}])
        rc = gate.main(["--checkpoint", self.ckpt, "--lockfile", self.lock,
                        "--parity-report", self.parity, "--abba-report", self.abba])
        self.assertEqual(rc, 1)

    def test_refuses_when_not_strictly_faster(self):
        self._write(steered=90, static=90)  # must be strictly >
        rc = gate.main(["--checkpoint", self.ckpt, "--lockfile", self.lock,
                        "--parity-report", self.parity, "--abba-report", self.abba])
        self.assertEqual(rc, 1)
        self._write(steered=85, unsteered=85)
        rc = gate.main(["--checkpoint", self.ckpt, "--lockfile", self.lock,
                        "--parity-report", self.parity, "--abba-report", self.abba])
        self.assertEqual(rc, 1)

    def test_refuses_abba_fields_past_the_float_range_or_not_finite(self):
        # JSON integers have no size limit: float(10**400) raises OverflowError,
        # which is not a ValueError, so it escaped the invalid-field handler and
        # crashed the gate outright. And float("inf") parses cleanly while
        # inf > x is True — an impossible measurement used to satisfy the ABBA
        # lock and promote the checkpoint.
        for bad in (10 ** 400, float("inf"), float("nan")):
            with self.subTest(bad=bad):
                self._write(steered=bad)
                rc = gate.main(["--checkpoint", self.ckpt, "--lockfile", self.lock,
                                "--parity-report", self.parity, "--abba-report", self.abba])
                self.assertEqual(rc, 1)
        self._write(static=float("inf"))
        rc = gate.main(["--checkpoint", self.ckpt, "--lockfile", self.lock,
                        "--parity-report", self.parity, "--abba-report", self.abba])
        self.assertEqual(rc, 1)

    def test_refuses_non_positive_tok_s(self):
        # Finite checks alone leave a hole: steered=0 strictly beats
        # static=-1 and unsteered=-2, so a report whose numbers are not
        # throughputs at all could satisfy the ABBA lock and promote.
        for steered, static, unsteered in ((0.0, -1.0, -2.0), (0.0, 90.0, 80.0),
                                           (-3.0, -4.0, -5.0)):
            with self.subTest(steered=steered, static=static, unsteered=unsteered):
                self._write(steered=steered, static=static, unsteered=unsteered)
                rc = gate.main(["--checkpoint", self.ckpt, "--lockfile", self.lock,
                                "--parity-report", self.parity, "--abba-report", self.abba])
                self.assertEqual(rc, 1)
        for field in ("static", "unsteered"):
            with self.subTest(field=field):
                self._write(**{field: 0.0})
                rc = gate.main(["--checkpoint", self.ckpt, "--lockfile", self.lock,
                                "--parity-report", self.parity, "--abba-report", self.abba])
                self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
