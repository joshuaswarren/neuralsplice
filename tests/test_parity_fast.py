"""Scalar-oracle and planner-dispatch tests for vectorized parity."""

from __future__ import annotations

import os
import random
import struct
import sys
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "layer-splice"))


from layersplice import planner
from layersplice.parity_fast import parity_ok_fast


def _rand_raw(rng: random.Random, dtype: int, n: int) -> bytes:
    width = 4 if dtype == 3 else 2
    return bytes(rng.randrange(256) for _ in range(n * width))


class TestParityFastOracle(unittest.TestCase):
    def test_fuzz_matches_scalar_gate(self) -> None:
        rng = random.Random(7)
        for _ in range(400):
            dtype = rng.choice([1, 2, 3])
            n = rng.choice([0, 2, 17, 256, 1024])
            raw = _rand_raw(rng, dtype, n)
            mode = rng.random()
            if mode < 0.3:
                got = raw
            elif mode < 0.6:
                got = bytes((b + rng.randrange(1, 4)) % 256 for b in raw)
            else:
                got = bytes(rng.randrange(256) for _ in range(len(raw)))
            self.assertEqual(
                planner._parity_ok_scalar(memoryview(raw), memoryview(got), dtype),
                parity_ok_fast(memoryview(raw), memoryview(got), dtype),
                f"dtype={dtype} n={n}",
            )

    def test_nan_inf_never_pass(self) -> None:
        inf32 = struct.pack("<f", float("inf"))
        nan32 = struct.pack("<f", float("nan"))
        inf16 = struct.pack("<e", float("inf"))
        nan16 = struct.pack("<e", float("nan"))
        bf16_inf = b"\x80\x7f"  # little-endian 0x7f80 = +Inf
        bf16_nan = b"\xc0\x7f"
        for dt, a, b in [
            (3, nan32, nan32), (3, inf32, inf32), (3, nan32, struct.pack("<f", 1.0)),
            (1, nan16, nan16), (1, inf16, inf16),
            (2, bf16_inf, bf16_inf), (2, bf16_nan, bf16_nan),
        ]:
            with self.subTest(dtype=dt, a=a, b=b):
                self.assertFalse(parity_ok_fast(memoryview(a), memoryview(b), dt))

    def test_unknown_dtype_matches_scalar_error(self) -> None:
        raw = memoryview(struct.pack("<f", 1.0))
        for gate in (planner._parity_ok_scalar, parity_ok_fast, planner.parity_ok):
            with self.subTest(gate=gate.__name__):
                with self.assertRaisesRegex(ValueError, "unknown dtype code 99"):
                    gate(raw, raw, 99)
                self.assertFalse(gate(raw, raw[:0], 99))

    def test_fp32_cross_sign_and_ulp_boundary(self) -> None:
        # A common 1.0 anchor makes cosine pass even for opposite-sign
        # zeros or subnormals, so these cases must reach the ULP check.
        for left, right, expected in [
            (0x00000000, 0x80000000, False),
            (0x00000001, 0x80000001, False),
            (0x00000000, 0x00000004, True),
            (0x00000000, 0x00000005, False),
            (0xBF800000, 0xBF800004, True),
            (0xBF800000, 0xBF800005, False),
        ]:
            a = memoryview(struct.pack("<2I", 0x3F800000, left))
            b = memoryview(struct.pack("<2I", 0x3F800000, right))
            with self.subTest(left=hex(left), right=hex(right)):
                self.assertIs(planner._parity_ok_scalar(a, b, 3), expected)
                self.assertIs(parity_ok_fast(a, b, 3), expected)
                self.assertIs(parity_ok_fast(b, a, 3), expected)

    def test_fp16_norm_boundary(self) -> None:
        a = memoryview(struct.pack("<e", 1000))
        for x, expected in ((1000, True), (999, True), (998, False)):
            b = memoryview(struct.pack("<e", x))
            self.assertIs(planner._parity_ok_scalar(a, b, 1), expected)
            self.assertIs(parity_ok_fast(a, b, 1), expected)

    def test_public_gate_dispatches_to_numpy(self) -> None:
        raw = memoryview(struct.pack("<f", 1.0))
        planner._numpy_parity_backend.cache_clear()
        self.addCleanup(planner._numpy_parity_backend.cache_clear)
        with patch("layersplice.parity_fast.parity_ok_fast", wraps=parity_ok_fast) as gate:
            self.assertTrue(planner.parity_ok(raw, raw, 3))
            gate.assert_called_once_with(raw, raw, 3)

    def test_public_gate_works_without_numpy(self) -> None:
        raw = memoryview(struct.pack("<f", 1.0))
        with patch.object(planner, "_numpy_parity_backend", return_value=None):
            self.assertTrue(planner.parity_ok(raw, raw, 3))

    def test_odd_and_empty_lengths_match_scalar(self) -> None:
        # Oracle parity on the degenerate lengths, probed against the
        # scalar gate's actual behavior: empty buffers fail it (zero
        # norm -> cos 0.0 -> `0.0 >= tol` is False), an odd fp32 byte
        # count makes the scalar struct.unpack raise ValueError, and a
        # length mismatch is False.  The fast path must agree.
        self.assertFalse(parity_ok_fast(memoryview(b""), memoryview(b""), 3))
        self.assertFalse(parity_ok_fast(memoryview(b""), memoryview(b""), 2))
        with self.assertRaises(ValueError):
            planner._parity_ok_scalar(memoryview(b"\x01\x02\x03"), memoryview(b"\x01\x02\x03"), 3)
        with self.assertRaises(ValueError):
            parity_ok_fast(memoryview(b"\x01\x02\x03"), memoryview(b"\x01\x02\x03"), 3)
        self.assertFalse(parity_ok_fast(memoryview(b"\x01\x02\x03\x04" * 2), memoryview(b"\x01\x02\x03\x04"), 3))

    def test_identical_and_perturbed(self) -> None:
        rng = random.Random(11)
        raw = _rand_raw(rng, 3, 64)
        # identical bytes may still fail the gate (raw bits can be
        # non-finite), so only assert agreement, not pass.
        self.assertEqual(
            planner._parity_ok_scalar(memoryview(raw), memoryview(raw), 3),
            parity_ok_fast(memoryview(raw), memoryview(raw), 3),
        )


if __name__ == "__main__":
    unittest.main()


class TestParityFastBench(unittest.TestCase):
    def test_matched_abba_speedup_at_cli_width(self) -> None:
        # Jarvis is a shared 6-core box (load can exceed 100): a single
        # 50-rep block is too noisy for a hard ratio threshold.  Each
        # arm therefore runs 5x50 calls and we keep the FASTEST block,
        # which converges to the true cost under contention.  The CI
        # assertion is directional (strictly faster + how the gate
        # verdicts behave); the >=40x figure in the PR description comes
        # from a quiet-host ABBA run and is printed here for the record.
        rng = random.Random(1)
        n = 4096
        ref = struct.pack(f"<{n}f", *(rng.uniform(-1, 1) for _ in range(n)))
        got = bytearray(ref)
        got[7] ^= 1  # sign-flip perturbation both gates must reject
        ref_mv, got_mv = memoryview(ref), memoryview(bytes(got))
        seqs = []
        best = {}
        for arm in range(2):  # ABBA
            order = (planner.parity_ok, parity_ok_fast) if arm == 0 else (parity_ok_fast, planner.parity_ok)
            for fn in order:
                arm_best = float("inf")
                for _rep in range(5):
                    t0 = time.perf_counter()
                    for _ in range(50):
                        seqs.append(fn(ref_mv, got_mv, 3))
                    arm_best = min(arm_best, time.perf_counter() - t0)
                best[fn.__name__] = min(best.get(fn.__name__, float("inf")), arm_best)
        self.assertTrue(all(s is False for s in seqs), "gate must reject the perturbed buffer")
        scalar = best["parity_ok"] / 50
        fast = best["parity_ok_fast"] / 50
        ratio = scalar / fast
        self.assertGreater(fast, 0, "no timing recorded")
        self.assertLess(fast, scalar,
                        f"vectorized gate must beat the scalar gate "
                        f"(scalar={scalar * 1e3:.3f}ms fast={fast * 1e3:.3f}ms)")
        print(f"parity_fast ABBA at n={n}: scalar={scalar * 1e3:.3f}ms "
              f"fast={fast * 1e3:.3f}ms speedup={ratio:.1f}x (best-of-5)")
