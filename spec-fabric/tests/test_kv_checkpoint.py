"""KV checkpoint rewind: caches that cannot trim (iSWA rotating windows,
recurrent state) must restore the committed-boundary snapshot instead of
re-evaling the whole prefix — the O(T)-per-step reset that made verify
and draft quadratic on those models. Fakes mimic the mlx_lm cache
contract: is_trimmable() flips false once a RotatingKVCache wraps, and
deepcopy(prompt_cache) is the upstream snapshot idiom."""

import sys
import types
import unittest
from unittest import mock

from specfabric.adapters import MlxLocalDraft, MlxVerifyGreedy
from specfabric.protocol import DraftStep, VocabFingerprint
from specfabric.route import SpecFabricRoute


class _PlainCache:
    """KVCache-shaped: always trimmable."""

    def __init__(self):
        self.offset = 0
        self.buf = []

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        if n:
            del self.buf[len(self.buf) - n :]

    def feed(self, toks):
        self.buf.extend(toks)
        self.offset += len(toks)


class _RecurrentCache(_PlainCache):
    """ArraysCache-shaped (recurrent and hybrid models): never trimmable."""

    def is_trimmable(self):
        return False


class _RotatingCache:
    """RotatingKVCache-shaped: trimmable until the window wraps, then the
    evicted prefix is gone — is_trimmable() reports offset < max_size."""

    def __init__(self, max_size):
        self.max_size = max_size
        self.offset = 0
        self.buf = []

    def is_trimmable(self):
        return self.offset < self.max_size

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        if n:
            del self.buf[len(self.buf) - n :]

    def feed(self, toks):
        for t in toks:
            self.buf.append(t)
            self.offset += 1
            if len(self.buf) > self.max_size:
                self.buf.pop(0)


class _Top2:
    def __init__(self, scores):
        self._s = scores

    def tolist(self):  # model argpartition(..., kth=1)[:, :2] via the two smallest
        return [sorted(range(len(r)), key=r.__getitem__)[:2] for r in self._s]

    def __getitem__(self, idx):
        if isinstance(idx, tuple):  # [:, :2]
            return self
        return _Row(self.tolist()[idx])


class _Row:
    def __init__(self, values):
        self._v = values

    def tolist(self):
        return self._v


class _Packet:
    """A small 2-D int/float result matrix the packet ops hand back."""

    def __init__(self, rows):
        self._rows = rows

    def __neg__(self):
        return _Packet([[-v for v in r] for r in self._rows])

    def tolist(self):
        return self._rows


class _Logits:
    """The logits[0, j, t] / logits[0] surface verify() reads."""

    def __init__(self, scores):
        self._s = scores  # [row][vocab]

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            _, j, t = idx
            if isinstance(t, slice):
                return _Logits([self._s[j][t]])
            return self._s[j][t]
        return self

    def __neg__(self):
        return _Logits([[-v for v in row] for row in self._s])


def _fake_mx(state):
    state.setdefault("pulls", 0)
    state.setdefault("evals", 0)
    core = types.ModuleType("mlx.core")

    class ArgmaxOut:
        def __init__(self, ids):
            self._ids = ids

        def reshape(self, *shape):
            return self  # a (1,1) device row: _forward passes it through untouched

        def astype(self, dtype):
            return self

        def __len__(self):
            return len(self._ids)  # a device row holds its tokens

        def __iter__(self):
            return iter(self._ids)

        def tolist(self):
            state["pulls"] += 1
            return self._ids

        def item(self):
            state["pulls"] += 1
            return self._ids[0]

    def argmax(logits, axis=-1):
        return ArgmaxOut([max(range(len(r)), key=lambda t: r[t]) for r in logits._s])

    def logsumexp(logits, axis=-1):
        import math

        return _Row(
            [max(r) + math.log(sum(math.exp(v - max(r)) for v in r)) for r in logits._s]
        )

    def argpartition(logits, kth=1, axis=-1):
        return _Top2(logits._s)

    def take_along_axis(a, idx, axis=-1):
        src = a.tolist() if callable(getattr(a, "tolist", None)) else a._s
        return _Packet([[src[j][t] for t in ir] for j, ir in enumerate(idx.tolist())])

    def argsort(vals, axis=-1):
        return _Packet([sorted(range(len(r)), key=r.__getitem__) for r in vals.tolist()])

    def stack(seq):
        return ArgmaxOut([a._ids[0] for a in seq])

    def eval_(*arrs):
        state["evals"] += 1

    def array(rows):
        state["fed_rows"].append(list(rows[0]))
        return rows[0]

    core.array = array
    core.argmax = argmax
    core.logsumexp = logsumexp
    core.argpartition = argpartition
    core.take_along_axis = take_along_axis
    core.argsort = argsort
    core.stack = stack
    core.eval = eval_
    core.int32 = "int32"
    mlx = types.ModuleType("mlx")
    mlx.core = core
    return {"mlx": mlx, "mlx.core": core}


def _make_verify(caches, state, argmax_token=42):
    """A MlxVerifyGreedy without the mlx imports: real verify(), fake
    model + caches. The model feeds each forwarded token into every
    cache and returns scores whose argmax is argmax_token."""
    v = MlxVerifyGreedy.__new__(MlxVerifyGreedy)
    v._cache = caches
    v._fed = []
    v._ckpt = None
    v._ckpt_len = 0
    v._max_kv = 0
    v.vocab = VocabFingerprint(1000, 7)
    v.name = "fake-verify"

    def model(rows, cache=None):
        for c in cache:
            c.feed(rows)
        return _Logits([[0.0] * argmax_token + [1.0] for _ in rows])

    v._model = model
    return v


def _make_draft(caches, state, argmax_token=42):
    d = MlxLocalDraft.__new__(MlxLocalDraft)
    d._cache = caches
    d._fed = []
    d._ckpt = None
    d._ckpt_len = 0
    d._depth = 4
    d._max_kv = 0
    d._tokenizer = mock.Mock()
    d.vocab = VocabFingerprint(1000, 7)
    d.name = "fake-draft"

    def model(rows, cache=None):
        for c in cache:
            c.feed(rows)
        # draft reads argmax over the last row only
        return _Logits([[0.0] * argmax_token + [1.0] for _ in rows])

    d._model = model
    return d


def _count_tokens(engine, new_cache):
    """Give a fake engine a model whose next token is the number of tokens its
    cache has read, so one token fed twice changes the answer."""

    def model(rows, cache=None):
        start = cache[0].offset
        for c in cache:
            c.feed(rows)
        return _Logits([[0.0] * (start + n) + [1.0] for n in range(1, len(rows) + 1)])

    def reset():  # mlx_lm.make_prompt_cache in the real method
        engine._cache = [new_cache()]
        engine._fed = []
        engine._ckpt = None
        engine._ckpt_len = 0

    engine._model = model
    engine._reset_cache = reset
    return engine


UNREWINDABLE = {
    "recurrent": _RecurrentCache,
    "wrapped window": lambda: _RotatingCache(max_size=6),
}


class _RejectedOnceDraft:
    """Drafts a wrong first token right after the prompt, then only right ones."""

    name = "rejected-once"
    vocab = VocabFingerprint(1000, 7)

    def __init__(self, prompt):
        self._prompt = prompt

    def propose(self, context, depth, step_id):
        n = len(context)
        tokens = tuple(range(n, n + depth))
        if n == len(self._prompt):
            tokens = (999, *tokens[1:])
        return DraftStep(step_id=step_id, vocab=self.vocab, tokens=tokens, engine=self.name)


class TestSamePromptAgain(unittest.TestCase):
    """An answer that ends on its second step, after a first step that emitted
    one token, leaves a checkpoint as long as the prompt itself. The same prompt
    needs the cache one token shorter, so that checkpoint must not be restored."""

    PROMPT = (1, 2, 3, 4)

    def test_verify_gives_the_same_answer_twice(self):
        for kind, new_cache in UNREWINDABLE.items():
            state = {"fed_rows": []}
            with self.subTest(kind), mock.patch.dict(sys.modules, _fake_mx(state)):
                v = _count_tokens(_make_verify([new_cache()], state), new_cache)
                route = SpecFabricRoute(_RejectedOnceDraft(self.PROMPT), v, depth=4)
                first = route.generate(self.PROMPT, max_tokens=5).tokens
                self.assertEqual(first, [4, 5, 6, 7, 8])
                self.assertEqual(v._ckpt_len, len(self.PROMPT))
                self.assertEqual(route.generate(self.PROMPT, max_tokens=5).tokens, first)

    def test_draft_gives_the_same_proposal_twice(self):
        for kind, new_cache in UNREWINDABLE.items():
            state = {"fed_rows": []}
            with self.subTest(kind), mock.patch.dict(sys.modules, _fake_mx(state)):
                d = _count_tokens(_make_draft([new_cache()], state), new_cache)
                first = d.propose(self.PROMPT, 3, step_id=1).tokens
                self.assertEqual(first, (4, 5, 6))
                d.propose([*self.PROMPT, 4], 3, step_id=2)
                self.assertEqual(d._ckpt_len, len(self.PROMPT))
                self.assertEqual(d.propose(self.PROMPT, 3, step_id=3).tokens, first)


class TestVerifyCheckpoint(unittest.TestCase):
    def test_long_optimistic_tail_is_trimmed_before_forwarding(self):
        state = {"fed_rows": []}
        prefix = list(range(7000))
        cache = _PlainCache()
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            v = _make_verify([cache], state)
            v._fed = [*prefix, 9001, 9002, 9003]
            cache.feed(v._fed)
            v.verify([*prefix, 8001, 8002], [8003, 8004])
            self.assertEqual(state["fed_rows"], [[8001], [8002, 8003, 8004]])
            self.assertEqual(v._fed, [*prefix, 8001, 8002, 8003, 8004])
            self.assertEqual(cache.buf, v._fed)

    def test_plain_cache_trims_and_never_snapshots(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            v = _make_verify([_PlainCache()], state)
            v.verify([1, 2, 3], [9, 8])
            self.assertIsNone(v._ckpt)
            state["fed_rows"].clear()
            v.verify([1, 2, 3, 9, 8], [7])  # committed prefix extended
            # rewind trims the speculative rows, then feeds the new
            # committed tail + rows — no re-feed of [1,2]
            self.assertEqual(state["fed_rows"], [[8, 7]])
            self.assertIsNone(v._ckpt)

    def test_wrapped_rotating_restores_checkpoint_not_refill(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            rot = _RotatingCache(max_size=6)
            v = _make_verify([rot], state)
            v.verify([1, 2, 3, 4], [9, 8, 7])  # committed 3, rows 4 -> offset 7 >= 6
            self.assertIsNotNone(v._ckpt)
            self.assertEqual(v._ckpt_len, 3)
            self.assertFalse(rot.is_trimmable())
            state["fed_rows"].clear()
            v.verify([1, 2, 3, 4, 9, 42], [5])  # emitted 9,42; drafted 5
            # rewind restores the ckpt (covers [1,2,3]); only the new
            # committed tokens + the row batch are forwarded
            self.assertEqual(state["fed_rows"], [[4, 9], [42, 5]])

    def test_stale_checkpoint_resets(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            rot = _RotatingCache(max_size=6)
            v = _make_verify([rot], state)
            v.verify([1, 2, 3, 4], [9, 8, 7])
            self.assertIsNotNone(v._ckpt)
            state["fed_rows"].clear()

            def fake_reset():  # mlx_lm.make_prompt_cache in the real method
                v._cache = [_RotatingCache(max_size=6)]
                v._fed = []
                v._ckpt = None
                v._ckpt_len = 0

            v._reset_cache = fake_reset
            # new session: divergence before the checkpoint's prefix —
            # ckpt_len 3 > keep 1, so a full reset + re-eval is the
            # honest answer
            v.verify([1, 99, 3, 4], [8])
            self.assertEqual(state["fed_rows"], [[1, 99, 3], [4, 8]])
            self.assertIsNone(v._ckpt)  # stale snapshot dropped, not restored

    def test_checkpoint_needed_cases(self):
        v = MlxVerifyGreedy.__new__(MlxVerifyGreedy)
        v._cache = [_PlainCache()]
        self.assertFalse(v._checkpoint_needed(10))
        rot = _RotatingCache(max_size=8)
        rot.feed([1, 2, 3])
        v._cache = [rot]
        self.assertFalse(v._checkpoint_needed(4))  # 3+4 < 8 stays trimmable
        self.assertTrue(v._checkpoint_needed(5))  # 3+5 == max_size wraps
        rot.feed([4] * 5)  # now wrapped
        self.assertTrue(v._checkpoint_needed(1))


class TestDraftCheckpoint(unittest.TestCase):
    def test_wrapped_rotating_restores_checkpoint_on_reject(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            rot = _RotatingCache(max_size=6)
            d = _make_draft([rot], state)
            d.propose([1, 2, 3, 4], 3, step_id=1)
            # committed [1,2,3] then loop feeds 4 + 2 draft rows -> offset 6
            self.assertIsNotNone(d._ckpt)
            self.assertEqual(d._ckpt_len, 3)
            self.assertFalse(rot.is_trimmable())
            state["fed_rows"].clear()
            d.propose([1, 2, 3, 4, 9], 3, step_id=2)  # diverged past slot 4
            # ckpt covers [1,2,3]; only the new committed token is re-fed
            # before the draft loop
            self.assertEqual(state["fed_rows"][0], [4])


class TestZeroSyncBatching(unittest.TestCase):
    """The packet path drains the device once per verify; the draft loop
    pulls once per step. Per-row/per-token pulls were the stall."""

    def test_verify_drains_the_device_once(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            v = _make_verify([_PlainCache()], state)
            argmax, top2 = v.verify([1, 2, 3], [9, 8])
            self.assertEqual(state["evals"], 1)
            self.assertEqual(argmax, [42, 42, 42])
            self.assertEqual(len(top2), 3)
            for table in top2:  # ids sorted desc: 42 scores 1.0, index 0 is the runner-up
                self.assertEqual(list(table), [42, 0])
                self.assertAlmostEqual(table[42] - table[0], 1.0, places=9)

    def test_baseline_step_skips_the_top2_packet(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            v = _make_verify([_PlainCache()], state)
            self.assertEqual(v.step([1, 2, 3]), 42)
            self.assertEqual(state["evals"], 1)

    def test_draft_loop_pulls_once_for_a_k_token_step(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            d = _make_draft([_PlainCache()], state)
            step = d.propose([1, 2, 3], 4, step_id=1)
            self.assertEqual(step.tokens, (42, 42, 42, 42))
            self.assertEqual(state["pulls"], 1)  # one stack().tolist(), zero .item()


class _FlipCache(_PlainCache):
    """Trimmable until flipped — models a cache that reported trimmable at
    checkpoint time but can no longer rewind when the restore runs."""

    def __init__(self):
        super().__init__()
        self.allowed = True

    def is_trimmable(self):
        return self.allowed


class TestCompactCheckpoint(unittest.TestCase):
    """The rollback checkpoint deep-copies only the caches that cannot
    rewind in place — trimmable layers stay live and roll back with a
    trim instead of copying every layer's K/V per step."""

    def test_ckpt_snapshots_only_unrewindable_caches(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            plain, rot = _PlainCache(), _RotatingCache(max_size=6)
            v = _make_verify([plain, rot], state)
            v.verify([1, 2, 3, 4], [9, 8, 7])  # rows 4 -> rot wraps -> ckpt
            self.assertIsNotNone(v._ckpt)
            self.assertIsNone(v._ckpt[0])      # trimmable stays live
            self.assertIsNotNone(v._ckpt[1])   # unrewindable snapshotted
            self.assertIsNot(v._ckpt[1], rot)

    def test_restore_trims_live_caches_keeps_identity(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            plain, rot = _PlainCache(), _RotatingCache(max_size=6)
            v = _make_verify([plain, rot], state)
            v.verify([1, 2, 3, 4], [9, 8, 7])
            v.verify([1, 2, 3, 4, 9, 42], [5])  # rewind to the ckpt
            self.assertIs(v._cache[0], plain)   # trimmed, not re-copied
            self.assertIsNot(v._cache[1], rot)  # rotating restored from snap
            self.assertEqual(v._fed, [1, 2, 3, 4, 9, 42, 5])

    def test_live_cache_that_can_no_longer_rewind_resets(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            flip, rot = _FlipCache(), _RotatingCache(max_size=6)
            v = _make_verify([flip, rot], state)
            v.verify([1, 2, 3, 4], [9, 8, 7])
            flip.allowed = False  # live entry can't trim at restore time

            def fake_reset():
                v._cache = [_PlainCache(), _RotatingCache(max_size=6)]
                v._fed = []
                v._ckpt = None
                v._ckpt_len = 0

            v._reset_cache = fake_reset
            v.verify([1, 2, 3, 4, 9, 42], [5])
            # reset -> the whole committed prefix is re-evaled, not restored:
            # fed_rows carries the first verify's own forwards (want-3 gap
            # then the rows) followed by the one-batch re-eval after reset.
            self.assertEqual(
                state["fed_rows"],
                [[1, 2, 3], [4, 9, 8, 7], [1, 2, 3, 4, 9], [42, 5]],
            )
            # the stale ckpt (len 3) is gone; the row batch took a fresh one
            self.assertEqual(v._ckpt_len, 5)

    def test_draft_ckpt_snapshots_only_unrewindable(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            plain, rot = _PlainCache(), _RotatingCache(max_size=6)
            d = _make_draft([plain, rot], state)
            d.propose([1, 2, 3, 4], 3, step_id=1)
            self.assertIsNone(d._ckpt[0])
            self.assertIsNotNone(d._ckpt[1])
            self.assertIsNot(d._ckpt[1], rot)


if __name__ == "__main__":
    unittest.main()
