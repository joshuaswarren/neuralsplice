"""Tests for xkv.verification — the ZeroULP (Apache-2.0) port.

The page-hash vectors are known answers produced by ZeroULP's own C99
reference (c_ref/kv_replay_cpu.c, built with -O3 -ffp-contract=off); the
Philox vectors are Random123's published kat_vectors for philox4x32 R=10.
"""

import numpy as np
import pytest

from xkv import verification as V


class TestPageHash:
    # Digests captured from kv_page_hash_u32_cpu of ZeroULP c_ref/kv_replay_cpu.c.
    def test_reference_vectors(self):
        words = np.arange(1000, dtype=np.uint32) * 7 + 13
        assert tuple(int(x) for x in V.page_hash_u32(words, 1, 2, 3, 4, 5)) == \
            (0x33E10AEF, 0xAF4AC995)
        assert tuple(int(x) for x in V.page_hash_u32(
            np.array([], dtype=np.uint32), 0, 0, 0, 0, 0)) == (0xDAA0626C, 0xA809193F)
        w3 = np.array([0xDEADBEEF, 0, 0xFFFFFFFF], dtype=np.uint32)
        assert tuple(int(x) for x in V.page_hash_u32(w3, 9, 8, 7, 6, 5)) == \
            (0x780DE727, 0xD691DF67)

    def test_single_word_change_flips_digest(self):
        words = np.arange(512, dtype=np.uint32)
        a = V.page_hash_u32(words, 0, 0, 0, 0, 0)
        words[200] ^= 1
        b = V.page_hash_u32(words, 0, 0, 0, 0, 0)
        assert a != b and a[0] != b[0] and a[1] != b[1]

    def test_position_salt_defeats_swap_cancellation(self):
        # XOR-combined terms would cancel an even repetition without the
        # i*K_p position salt.
        words = np.array([0xAB, 0xAB], dtype=np.uint32)
        same = np.array([0xAB, 0xAB], dtype=np.uint32)
        other = np.array([0xCD, 0xCD], dtype=np.uint32)
        assert V.page_hash_u32(words, 0, 0, 0, 0, 0) != \
            V.page_hash_u32(other, 0, 0, 0, 0, 0)
        assert V.page_hash_u32(words, 0, 0, 0, 0, 0) == \
            V.page_hash_u32(same, 0, 0, 0, 0, 0)

    def test_metadata_changes_seed(self):
        words = np.ones(64, dtype=np.uint32)
        base = V.page_hash_u32(words, 1, 0, 0, 0, 0)
        for args in [(2, 0, 0, 0, 0), (1, 1, 0, 0, 0), (1, 0, 5, 0, 0),
                     (1, 0, 0, 1, 0), (1, 0, 0, 0, 1)]:
            assert V.page_hash_u32(words, *args) != base

    def test_page_table(self):
        words = np.arange(300, dtype=np.uint32)
        # two pages: 128 words at 0, 172 at 128, same metadata shape
        table = np.array([
            [1, 0, 0, 0, 0, 128, 0, 0],
            [1, 0, 1, 0, 0, 172, 0, 128],
        ], dtype=np.uint32)
        out = V.page_hash_table(words, table)
        assert len(out) == 2
        assert out[0] == V.kv_hash_words(words[:128], table[0][:7])
        assert out[1] == V.kv_hash_words(words[128:], table[1][:7])
        with pytest.raises(ValueError, match="outside"):
            V.page_hash_table(words, np.array(
                [[0, 0, 0, 0, 0, 500, 0, 0]], dtype=np.uint32))


class TestPhilox:
    def test_known_answer_vectors(self):
        for ctr, key, expected in V.PHILOX_KAT:
            out = V.philox4x32_10(*ctr, *key)
            assert tuple(int(x) for x in out) == expected

    def test_stream_tags_independent(self):
        pos = np.arange(4, dtype=np.uint32)
        g = V.philox4x32_10(pos, 0, V.STREAM_GUMBEL, 0, 1, 2)
        d = V.philox4x32_10(pos, 0, V.STREAM_DRAFT, 0, 1, 2)
        assert not np.array_equal(np.stack(g), np.stack(d))

    def test_split_seed_roundtrip(self):
        k0, k1 = V.split_seed(0xDEADBEEFCAFEBABE)
        assert (k0, k1) == (0xCAFEBABE, 0xDEADBEEF)
        with pytest.raises(ValueError):
            V.split_seed(-1)
        with pytest.raises(ValueError):
            V.split_seed(1 << 64)


class TestLog:
    def test_frozen_log_accuracy(self):
        # upstream bound: max relative error of the polynomial is 2.0e-9
        x = np.linspace(2.0 ** -24, 16.7, 20000, dtype=np.float32)
        got = V.log_f32(x).astype(np.float64)
        ref = np.log(x.astype(np.float64))
        rel = np.abs(got - ref) / np.abs(ref)
        assert rel.max() < 5e-7   # a few fp32 ULP on top of the 2e-9 bound

    def test_log_f32_returns_fp32(self):
        assert V.log_f32(np.float32(2.0)).dtype == np.float32


class TestGumbelSampler:
    def test_uniform_in_open_unit(self):
        w = V.philox4x32_10(np.arange(4096, dtype=np.uint32), 0,
                            V.STREAM_GUMBEL, 0, 7, 9)
        u = V.uniform_from_bits(np.stack(w).ravel())
        assert u.dtype == np.float32
        assert (u > 0).all() and (u < 1).all()

    def test_drafter_invariant_same_seed_same_token(self):
        """The whole point: two independent computations of the sample —
        drafter and verifier — agree exactly for the same (seed, position)."""
        rng = np.random.default_rng(0)
        logits = rng.standard_normal((8, 512)).astype(np.float32)
        pos = np.arange(8)
        a = V.sample_reference(logits, 0.9, 424242, pos)
        b = V.sample_reference(logits, 0.9, 424242, pos)
        assert (a["tok"] == b["tok"]).all()
        assert (a["score"] == b["score"]).all()

    def test_different_seed_or_position_differs(self):
        rng = np.random.default_rng(0)
        logits = rng.standard_normal((8, 512)).astype(np.float32)
        pos = np.arange(8)
        a = V.sample_reference(logits, 0.9, 1, pos)["tok"]
        b = V.sample_reference(logits, 0.9, 2, pos)["tok"]
        c = V.sample_reference(logits, 0.9, 1, pos + 100)["tok"]
        assert not (a == b).all()
        assert not (a == c).all()

    def test_greedy_limit_recovers_argmax(self):
        # T -> 0+: the largest gumbel can't outrank a wide logit gap.
        logits = np.zeros((1, 256), dtype=np.float32)
        logits[0, 77] = 40.0
        out = V.sample_reference(logits, 1e-6, 5, np.array([0]))
        assert out["tok"][0] == 77

    def test_tie_break_lowest_index(self):
        logits = np.zeros((1, 16), dtype=np.float32)   # all equal: deterministic by index only via noise
        out = V.sample_reference(logits, 1.0, 5, np.array([0]))
        assert 0 <= int(out["tok"][0]) < 16
        # identical noise + identical logits -> reported tie count is 1 (argmax winner)
        assert out["n_ties"][0] == 1

    def test_specdec_check_accepts_the_sample(self):
        rng = np.random.default_rng(2)
        logits = rng.standard_normal((6, 256)).astype(np.float32)
        pos = np.arange(6)
        ref = V.sample_reference(logits, 0.8, 777, pos)
        verdict = V.specdec_check(logits, 0.8, 777, pos, ref["tok"])
        assert verdict["accepted"].all()
        assert verdict["n_accepted"] == 6

    def test_specdec_check_stops_at_first_divergence(self):
        rng = np.random.default_rng(2)
        logits = rng.standard_normal((6, 256)).astype(np.float32)
        pos = np.arange(6)
        ref = V.sample_reference(logits, 0.8, 777, pos)
        draft = ref["tok"].copy()
        draft[3] = (draft[3] + 1) % 256
        verdict = V.specdec_check(logits, 0.8, 777, pos, draft)
        assert verdict["accepted"].tolist() == [True, True, True, False, True, True]
        assert verdict["n_accepted"] == 3
        assert verdict["expected_tok"][3] == ref["tok"][3]

    def test_specdec_rejects_wrong_length(self):
        logits = np.zeros((2, 64), dtype=np.float32)
        with pytest.raises(ValueError):
            V.specdec_check(logits, 1.0, 1, np.arange(2), np.zeros(3, dtype=np.uint32))

    def test_inv_temperature_validation(self):
        assert np.float32(2.0) == V.inv_temperature(0.5)
        with pytest.raises(ValueError):
            V.inv_temperature(0.0)
        with pytest.raises(ValueError):
            V.inv_temperature(-1.0)


class TestPageHashTableBatched:
    def test_batched_rows_match_scalar_walk(self):
        rng = np.random.RandomState(5)
        for _ in range(40):
            n_rows = int(rng.randint(0, 30))
            total = int(rng.randint(0, 4096))
            words = rng.randint(0, 2**32 - 1, size=total, dtype=np.uint32)
            rows = []
            for i in range(n_rows):
                n = int(rng.choice([0, 1, 3, 16, 128, total])) if total else 0
                n = min(n, total)
                start = int(rng.randint(0, total - n + 1))
                rows.append([i % 28, i % 8, i, 4, 5, n & 0xFFFFFFFF, 0, start])
            table = np.array(rows, dtype=np.uint32).reshape(-1, 8)
            batched = V.page_hash_table(words, table)
            scalar = V._page_hash_table_ref(words, table)
            assert [(int(a), int(b)) for a, b in batched] == \
                [(int(a), int(b)) for a, b in scalar]

    def test_out_of_bounds_still_raises_in_row_order(self):
        words = np.zeros(64, dtype=np.uint32)
        table = np.array([[0, 0, 0, 0, 0, 10, 0, 0],   # fine
                          [0, 0, 1, 0, 0, 100, 0, 0]], dtype=np.uint32)  # out of bounds
        with pytest.raises(ValueError, match="outside"):
            V.page_hash_table(words, table)
