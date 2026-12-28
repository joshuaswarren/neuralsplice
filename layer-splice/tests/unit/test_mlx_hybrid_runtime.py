# SPDX-License-Identifier: Apache-2.0
"""Unit tests for layer-splice/layersplice/mlx_hybrid_runtime.py.

Covers hybrid linear-attention (ArraysCache) + full-attention (KVCache)
optimizations for Qwen4-35B-A3B / Qwen3.5 without requiring MLX hardware:
- BoundedUntrimLedger snapshot cap and non-aliasing rollback regression.
- HybridPrefixManager deferred RESET, vectorized LCP, batch-cut exactness,
  chunked 32K prefill with intermediate cache evals, and exact token parity.
- Single-barrier eval_last_stage + unordered mx.topk abs() margin fix.
- Qwen4Trunk (hyper_connection_mixer) compatibility.
"""

from __future__ import annotations

import types
import unittest

import numpy as np

from layersplice import mlx_hybrid_runtime as mhr


class _FakeMxArray:
    """Immutable array wrapper mirroring mlx.core.array semantics."""

    def __init__(self, data):
        self.arr = np.asarray(data)

    @property
    def shape(self):
        return self.arr.shape

    def __getitem__(self, item):
        return _FakeMxArray(self.arr[item])

    def __sub__(self, other):
        b = other.arr if isinstance(other, _FakeMxArray) else other
        return _FakeMxArray(self.arr - b)

    def __abs__(self):
        return _FakeMxArray(np.abs(self.arr))

    def astype(self, dtype):
        return _FakeMxArray(self.arr.astype(dtype))

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.arr, dtype=dtype)


class _FakeMx:
    float16 = np.float16
    uint32 = np.uint32
    array = _FakeMxArray

    def __init__(self, *, reverse_topk: bool = False):
        self.eval_calls = 0
        self.eval_arg_counts: list[int] = []
        self.reverse_topk = reverse_topk

    def argmax(self, x, axis=-1):
        return _FakeMxArray(np.argmax(np.asarray(x), axis=axis))

    def topk(self, x, k=2, axis=-1):
        arr = np.asarray(x)
        # Simulate mlx.core.topk returning unordered top-k elements.
        part = np.sort(arr, axis=axis)[..., -k:]
        if not self.reverse_topk:
            part = part[..., ::-1]
        return _FakeMxArray(part)

    def eval(self, *args):
        self.eval_calls += 1
        self.eval_arg_counts.append(len(args))


class _FakeArraysCache:
    """Mimics mlx_lm.models.cache.ArraysCache (untrimmable linear_attention state)."""

    def __init__(self, size: int = 2):
        self.cache = [None] * size
        self.left_padding = None
        self.lengths = None

    def is_trimmable(self) -> bool:
        return False

    def __getitem__(self, idx):
        return self.cache[idx]

    def __setitem__(self, idx, value):
        self.cache[idx] = value


class _FakeKVCache:
    """Mimics mlx_lm.models.cache.KVCache (trimmable full self_attn state)."""

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0
        self._history: list[int] = []

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, n)
        self.offset -= n
        if n:
            del self._history[len(self._history) - n :]
            if self.offset == 0:
                self.keys = None
                self.values = None
            else:
                self.keys = _FakeMxArray(np.asarray(self.keys)[:, : self.offset])
                self.values = _FakeMxArray(np.asarray(self.values)[:, : self.offset])
        return n

    def append_tokens(self, tokens: np.ndarray) -> None:
        toks = [int(t) for t in tokens.reshape(-1)]
        self._history.extend(toks)
        self.offset += len(toks)
        vec = np.asarray(self._history, dtype=np.float32).reshape(1, -1)
        self.keys = _FakeMxArray(vec)
        self.values = _FakeMxArray(vec * 0.5)


class _FakeStateCache:
    """Generic untrimmable cache exposing only .state."""

    def __init__(self):
        self.state = [0, 0]

    def is_trimmable(self) -> bool:
        return False


def _make_hybrid_fixture(n_linear: int = 6, n_attn: int = 2, vocab: int = 64):
    """Build a deterministic position- and history-sensitive hybrid model.

    Each token updates both ArraysCache (rolling state accumulator over all
    tokens) and KVCache (exact token history). Any aliasing, missing rollback,
    or duplicate KV token changes the final hidden state and greedy argmax.
    """
    caches = [_FakeArraysCache(2) for _ in range(n_linear)] + [
        _FakeKVCache() for _ in range(n_attn)
    ]
    forward_widths: list[int] = []

    def embed_tokens(ids):
        # Shape (1, S, 1) carrying exact token IDs.
        arr = np.asarray(ids, dtype=np.float32)
        return _FakeMxArray(arr[..., None])

    def norm(h):
        return h

    def lm_head(normed):
        # Deterministically map hidden scalar per token to vocab logits.
        vals = np.asarray(normed, dtype=np.float64)  # (1, S, 1)
        B, S, _ = vals.shape
        out = np.zeros((B, S, vocab), dtype=np.float32)
        for s in range(S):
            score = float(vals[0, s, 0])
            base = int(round(abs(score))) % vocab
            for v in range(vocab):
                out[0, s, v] = -abs(((v - base + vocab // 2) % vocab) - vocab // 2) + (score % 1.0) * 0.01
            out[0, s, base] += 2.5
        return _FakeMxArray(out)

    def fwd(h, live_caches, *, ids):
        toks = np.asarray(h, dtype=np.int64).reshape(-1)
        forward_widths.append(int(toks.size))
        # Update all linear_attention ArraysCaches (recurrent state).
        lin_state = 0.0
        for idx, c in enumerate(live_caches):
            if isinstance(c, _FakeArraysCache):
                prev_conv = float(np.asarray(c[0]).reshape(-1)[0]) if c[0] is not None else 0.0
                prev_ssm = float(np.asarray(c[1]).reshape(-1)[0]) if c[1] is not None else 0.0
                for tok in toks:
                    prev_conv = (prev_conv * 0.875 + float(tok) * (idx + 1)) % 997.0
                    prev_ssm = (prev_ssm * 0.9375 + prev_conv * 0.25 + float(tok)) % 1999.0
                c[0] = _FakeMxArray(np.array([prev_conv], dtype=np.float32))
                c[1] = _FakeMxArray(np.array([prev_ssm], dtype=np.float32))
                lin_state = prev_ssm
            else:
                c.append_tokens(toks)
        # Compute per-position hidden values using BOTH KV length & recurrent state.
        kv = next(c for c in live_caches if isinstance(c, _FakeKVCache))
        # Recompute causal prefix outputs cleanly for each position in this chunk.
        hist = kv._history
        start = len(hist) - len(toks)
        out = np.zeros((1, len(toks), 1), dtype=np.float32)
        for j in range(len(toks)):
            pos = start + j + 1
            kv_mix = sum(hist[max(0, pos - 8) : pos]) % 313
            out[0, j, 0] = float((lin_state + kv_mix + pos * 3) % 509)
        return _FakeMxArray(out), []

    trunk = types.SimpleNamespace(embed_tokens=embed_tokens, norm=norm)
    model = types.SimpleNamespace(model=trunk)
    return model, lm_head, fwd, caches, forward_widths


class TestBoundedUntrimLedger(unittest.TestCase):
    def test_snapshot_count_stays_bounded_over_1024_decode_steps(self):
        caches = [_FakeArraysCache(2) for _ in range(30)]
        ledger = mhr.BoundedUntrimLedger(caches, max_recent_snaps=16, max_prefix_snaps=12)
        for step in range(1024):
            ledger.note(1)
            for c in caches:
                c[0] = _FakeMxArray([step])
                c[1] = _FakeMxArray([step * 2])
        # pos 0 + at most max_recent_snaps unpinned decode checkpoints.
        self.assertIn(0, ledger.snaps)
        self.assertLessEqual(len(ledger.snaps), 17)
        # Recent window still rolls back cleanly.
        ledger.rollback(5)
        self.assertEqual(ledger.pos, 1019)

    def test_rollback_does_not_alias_saved_snapshot_lists(self):
        # Regression: original _UntrimLedger.rollback did `c.cache = s[0]`
        # without copying the list, so the next forward's `c[0] = ...`
        # mutated self.snaps[0] in place and corrupted subsequent RESETs.
        c = _FakeArraysCache(2)
        ledger = mhr.BoundedUntrimLedger([c])
        ledger.note(4)  # snapshots pos 0 = [None, None]
        c[0] = _FakeMxArray([11])
        c[1] = _FakeMxArray([22])

        # First RESET restores pos 0.
        ledger.rollback(0xFFFFFFFF)
        self.assertEqual(ledger.pos, 0)
        self.assertEqual(c.cache, [None, None])

        # Second request mutates c.cache[0] / c.cache[1] in place.
        ledger.note(2)
        c[0] = _FakeMxArray([99])
        c[1] = _FakeMxArray([88])

        # Saved pos 0 snapshot MUST remain clean [None, None].
        self.assertEqual(ledger.snaps[0][0][1], [None, None])
        ledger.rollback(0xFFFFFFFF)
        self.assertEqual(c.cache, [None, None])

    def test_pinned_prefix_boundaries_survive_decode_eviction(self):
        c = _FakeArraysCache(2)
        ledger = mhr.BoundedUntrimLedger([c], max_recent_snaps=4, max_prefix_snaps=4)
        ledger.advance_without_snap(512)
        c[0] = _FakeMxArray([512])
        ledger.record_boundary(pin=True)
        ledger.advance_without_snap(512)
        c[0] = _FakeMxArray([1024])
        ledger.record_boundary(pin=True)

        for step in range(40):
            ledger.note(1)
            c[0] = _FakeMxArray([1024 + step])

        self.assertIn(0, ledger.snaps)
        self.assertIn(512, ledger.snaps)
        self.assertIn(1024, ledger.snaps)
        self.assertLessEqual(len(ledger.snaps), 1 + 4 + 4)

    def test_generic_state_cache_and_error_paths(self):
        sc = _FakeStateCache()
        ledger = mhr.BoundedUntrimLedger([sc])
        ledger.note(3)
        sc.state[0] = 7
        ledger.rollback(3)
        self.assertEqual(sc.state, [0, 0])
        sc.state[0] = 42
        # Snapshot was not aliased.
        self.assertEqual(ledger.snaps[0][0][1], [0, 0])
        # Missing snapshot raises KeyError.
        ledger.advance_without_snap(10)
        with self.assertRaises(KeyError):
            ledger.rollback(5)


class TestPrefixPlanningAndEvalFusion(unittest.TestCase):
    def test_common_prefix_len(self):
        a = np.arange(32768, dtype=np.uint32)
        b = a.copy()
        b[30720] = 999999
        self.assertEqual(mhr.common_prefix_len(a, b), 30720)
        self.assertEqual(mhr.common_prefix_len(a, a), 32768)
        self.assertEqual(mhr.common_prefix_len(np.empty(0, dtype=np.uint32), a), 0)

    def test_plan_prefill_chunks_and_last_matching_cut(self):
        chunks = mhr.plan_prefill_chunks(1800, 512, start=0)
        self.assertEqual(chunks, [(0, 512), (512, 1024), (1024, 1536), (1536, 1800)])
        # Off-grid start aligns to the next stride boundary.
        self.assertEqual(
            mhr.plan_prefill_chunks(1200, 512, start=300),
            [(300, 512), (512, 1024), (1024, 1200)],
        )
        # Exact batch cut matching + snap availability check.
        prev = [512, 1024, 1536, 1800]
        self.assertEqual(
            mhr.last_matching_cut(prev, 1600, 1750, 512, available_snaps={0, 512, 1024, 1536}),
            1536,
        )
        # Missing 1536 snapshot falls back to 1024.
        self.assertEqual(
            mhr.last_matching_cut(prev, 1600, 1750, 512, available_snaps={0, 512, 1024}),
            1024,
        )
        # Misaligned previous cut refuses reuse past divergence.
        self.assertEqual(
            mhr.last_matching_cut([256, 1024], 1024, 1500, 512, available_snaps={0, 256, 1024}),
            0,
        )

    def test_eval_last_stage_single_barrier_and_unordered_topk_abs(self):
        # Unordered topk returns [smaller, larger] -> abs() must keep gap >= 0.
        mx = _FakeMx(reverse_topk=True)
        logits = _FakeMxArray(np.array([[[1.0, 5.5, 3.0, -2.0]]], dtype=np.float32))
        lm_head = lambda x: logits

        top, extra = mhr.eval_last_stage(mx, _FakeMxArray([[[0.0]]]), lm_head, verify=False, send_logits=False)
        self.assertEqual(mx.eval_calls, 1)
        self.assertEqual(int(top.reshape(-1)[0]), 1)
        self.assertIsNone(extra)

        top2, gap = mhr.eval_last_stage(mx, _FakeMxArray([[[0.0]]]), lm_head, verify=True, send_logits=True)
        self.assertEqual(mx.eval_calls, 2)  # 1 additional eval, not 3!
        self.assertEqual(int(top2.reshape(-1)[0]), 1)
        self.assertAlmostEqual(float(gap.reshape(-1)[0]), 2.5, places=3)
        self.assertGreaterEqual(float(gap.reshape(-1)[0]), 0.0)

        top3, fp16_logits = mhr.eval_last_stage(mx, _FakeMxArray([[[0.0]]]), lm_head, verify=False, send_logits=True)
        self.assertEqual(mx.eval_calls, 3)  # 1 additional eval, not 2!
        self.assertEqual(fp16_logits.dtype, np.float16)
        self.assertEqual(int(top3.reshape(-1)[0]), 1)

    def test_dense_reset_reuses_only_whole_cold_prefill_chunks(self):
        for common, expected in ((3, 0), (6, 4), (9, 8)):
            cache = _FakeKVCache()
            ledger = mhr.BoundedUntrimLedger([cache])
            mgr = mhr.HybridPrefixManager(prefill_step=4)
            prompt = np.arange(9, dtype=np.uint32)
            cache.append_tokens(prompt)
            mgr.record_appended(prompt, chunk_ends=[4, 8, 9])
            mgr.on_reset_or_commit(128, 128, 0xFFFFFFFF, [cache], ledger, None)
            followup = prompt.copy()
            followup[common:] += 10
            suffix, reused = mgr.prepare_prompt(followup, [cache], ledger)
            self.assertEqual((reused, cache.offset), (expected, expected))
            np.testing.assert_array_equal(suffix, followup[expected:])


class TestHybridMonolithPrefillAndReuse(unittest.TestCase):
    def _cold_reference(self, prompt: np.ndarray, *, step_size: int = 512):
        mx = _FakeMx()
        model, lm_head, fwd, caches, widths = _make_hybrid_fixture()
        untrim = mhr.BoundedUntrimLedger(caches)
        mgr = mhr.HybridPrefixManager(enabled=False, prefill_step=step_size)
        top, logits, _ = mhr.run_monolith_step(
            mx, model.model.embed_tokens, model.model.norm, lm_head, fwd,
            caches, untrim, mgr, prompt, send_logits=True,
        )
        return int(top.reshape(-1)[0]), logits, widths, mx.eval_calls

    def test_chunked_prefill_bounds_width_evals_caches_and_matches_unchunked(self):
        prompt = np.arange(1, 2049, dtype=np.uint32)
        tok_chunked, logits_chunked, widths, evals = self._cold_reference(prompt, step_size=512)
        tok_full, logits_full, full_widths, _ = self._cold_reference(prompt, step_size=0)

        self.assertEqual(widths, [512, 512, 512, 512])
        self.assertEqual(full_widths, [2048])
        # 3 intermediate eval_caches + 1 final eval_last_stage.
        self.assertEqual(evals, 4)
        self.assertEqual(tok_chunked, tok_full)
        np.testing.assert_array_equal(logits_chunked, logits_full)

    def test_32k_style_shared_prefix_4_chats_exact_parity(self):
        mx = _FakeMx()
        model, lm_head, fwd, caches, widths = _make_hybrid_fixture()
        untrim = mhr.BoundedUntrimLedger(caches, max_recent_snaps=16, max_prefix_snaps=12)
        mgr = mhr.HybridPrefixManager(enabled=True, prefill_step=512, max_prefix_snaps=12)

        shared = np.arange(10, 10 + 1536, dtype=np.uint32)  # 3 full 512-token chunks
        chats = [
            np.concatenate([shared, np.arange(5000 + i * 300, 5000 + i * 300 + 256, dtype=np.uint32)])
            for i in range(4)
        ]

        RESET = 1 << 7
        for i, prompt in enumerate(chats):
            if i > 0:
                deferred = mgr.on_reset_or_commit(RESET, RESET, 0xFFFFFFFF, caches, untrim, None)
                self.assertTrue(deferred)
            widths.clear()
            top, logits, n_prefilled = mhr.run_monolith_step(
                mx, model.model.embed_tokens, model.model.norm, lm_head, fwd,
                caches, untrim, mgr, prompt, send_logits=True,
            )
            # Simulate 3 decode steps after each chat prompt.
            next_tok = int(top.reshape(-1)[0])
            for _ in range(3):
                dec_top, _, _ = mhr.run_monolith_step(
                    mx, model.model.embed_tokens, model.model.norm, lm_head, fwd,
                    caches, untrim, mgr, np.array([next_tok], dtype=np.uint32), send_logits=False,
                )
                next_tok = int(dec_top.reshape(-1)[0])

            ref_tok, ref_logits, _, _ = self._cold_reference(prompt, step_size=512)
            self.assertEqual(int(top.reshape(-1)[0]), ref_tok)
            np.testing.assert_array_equal(logits, ref_logits)

            kv = next(c for c in caches if isinstance(c, _FakeKVCache))
            self.assertEqual(kv.offset, len(prompt) + 3)

            if i == 0:
                self.assertEqual(n_prefilled, 1792)
                self.assertEqual(widths[:4], [512, 512, 512, 256])
            else:
                # Chats 2, 3, 4 skip all 1536 shared tokens!
                self.assertEqual(n_prefilled, 256)
                self.assertEqual(widths[0], 256)

        st = mgr.stats()
        self.assertEqual(st["hits"], 3)
        self.assertEqual(st["tokens_reused"], 3 * 1536)
        self.assertLessEqual(len(untrim.snaps), 1 + 16 + 12)

    def test_non_matching_prompt_and_speculative_flush(self):
        mx = _FakeMx()
        model, lm_head, fwd, caches, _ = _make_hybrid_fixture()
        untrim = mhr.BoundedUntrimLedger(caches)
        mgr = mhr.HybridPrefixManager(enabled=True, prefill_step=512)
        RESET = 1 << 7

        p1 = np.arange(1, 701, dtype=np.uint32)
        mhr.run_monolith_step(
            mx, model.model.embed_tokens, model.model.norm, lm_head, fwd,
            caches, untrim, mgr, p1, send_logits=False,
        )
        # Deferred RESET followed by completely disjoint prompt.
        self.assertTrue(mgr.on_reset_or_commit(RESET, RESET, 0xFFFFFFFF, caches, untrim, None))
        p2 = np.arange(9000, 9650, dtype=np.uint32)
        top2, logits2, n_prefilled = mhr.run_monolith_step(
            mx, model.model.embed_tokens, model.model.norm, lm_head, fwd,
            caches, untrim, mgr, p2, send_logits=True,
        )
        ref_tok, ref_logits, _, _ = self._cold_reference(p2, step_size=512)
        self.assertEqual(n_prefilled, 650)
        self.assertEqual(int(top2.reshape(-1)[0]), ref_tok)
        np.testing.assert_array_equal(logits2, ref_logits)

        # Deferred RESET followed by flush_pending_reset (VERIFY/DRAFT boundary).
        self.assertTrue(mgr.on_reset_or_commit(RESET, RESET, 0xFFFFFFFF, caches, untrim, None))
        mgr.flush_pending_reset(caches, untrim)
        self.assertFalse(mgr.pending_reset)
        self.assertEqual(untrim.pos, 0)
        kv = next(c for c in caches if isinstance(c, _FakeKVCache))
        self.assertEqual(kv.offset, 0)


if __name__ == "__main__":
    unittest.main()
