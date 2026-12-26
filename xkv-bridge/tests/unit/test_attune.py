"""Receiver-aware handoff: checked end to end on a small float64 decoder with RoPE and grouped-query attention."""

import dataclasses

import numpy as np
import pytest

from xkv import attune
from xkv.desc import Descriptor, LayerFormats, TensorFormat

L, HQ, HKV, D = 3, 4, 2, 8
WIDTH = HQ * D
INV_FREQ = 10000.0 ** (-np.arange(0, D, 2) / D)
HASH = "a" * 64


def rotate(x, positions, style="split_half"):
    """RoPE as one complex product per pair, written apart from attune.relocate so that it can check it."""
    a, b = (x[..., : D // 2], x[..., D // 2 :]) if style == "split_half" else (x[..., ::2], x[..., 1::2])
    z = (a + 1j * b) * np.exp(1j * np.outer(positions, INV_FREQ))
    if style == "split_half":
        return np.concatenate((z.real, z.imag), axis=-1)
    return np.stack((z.real, z.imag), axis=-1).reshape(x.shape)


class Decoder:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)

        def w(*shape):
            return rng.normal(size=shape) / np.sqrt(shape[-1])

        self.embed = rng.normal(size=(50, WIDTH))
        self.layers = [
            (w(WIDTH, HQ * D) * 2, w(WIDTH, HKV * D) * 2, w(WIDTH, HKV * D),
             w(HQ * D, WIDTH), w(WIDTH, 64), w(64, WIDTH))
            for _ in range(L)
        ]

    def run(self, tokens, positions, cache, mask):
        """Logits, new KV and attention. cache: per layer (K, V) [H, N, D]; mask [T, N + T]: True where a query sees."""
        x, new, attention = self.embed[tokens], [], []
        for (wq, wk, wv, wo, up, down), (ck, cv) in zip(self.layers, cache, strict=True):
            h = x / np.sqrt((x**2).mean(-1, keepdims=True))
            q, k, v = (
                (h @ m).reshape(len(tokens), -1, D).transpose(1, 0, 2) for m in (wq, wk, wv)
            )
            q, k = rotate(q, positions), rotate(k, positions)
            new.append((k, v))
            k, v = (np.repeat(np.concatenate(p, axis=1), HQ // HKV, axis=0) for p in ((ck, k), (cv, v)))
            s = np.where(mask, q @ k.transpose(0, 2, 1) / np.sqrt(D), -np.inf)
            p = np.exp(s - s.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            attention.append(p)
            x = x + (p @ v).transpose(1, 0, 2).reshape(len(tokens), -1) @ wo
            h = x / np.sqrt((x**2).mean(-1, keepdims=True))
            x = x + np.maximum(h @ up, 0) @ down
        return x @ self.embed.T, new, attention

    def prefill(self, tokens, start=0, cache=None):
        cache = cache or [(np.zeros((HKV, 0, D)),) * 2] * L
        n, t = cache[0][0].shape[1], len(tokens)
        mask = np.concatenate((np.ones((t, n), bool), np.tri(t, dtype=bool)), axis=1)
        logits, new, attention = self.run(tokens, np.arange(start, start + t), cache, mask)
        return logits, [tuple(np.concatenate(p, axis=1) for p in zip(c, x, strict=True))
                        for c, x in zip(cache, new, strict=True)], attention


class Handoff:
    """A sender's 40-token message lands at another position behind another prefix, with a question after it."""

    def __init__(self):
        rng = np.random.default_rng(3)
        self.model = Decoder()
        self.message, self.prefix, self.suffix = (rng.integers(0, 50, n) for n in (40, 11, 6))
        sender_prefix = rng.integers(0, 50, 19)
        _, sent, _ = self.model.prefill(np.concatenate((sender_prefix, self.message)))
        _, self.head, _ = self.model.prefill(self.prefix)
        delta = len(self.prefix) - len(sender_prefix)
        self.spliced = [
            (attune.relocate(k[:, 19:], delta, INV_FREQ, "split_half"), v[:, 19:]) for k, v in sent
        ]
        self.dense = self.model.prefill(np.concatenate((self.prefix, self.message, self.suffix)))[0][-1]
        self.end = len(self.prefix) + len(self.message)

    def join(self, message, keep=slice(None)):
        return [
            tuple(np.concatenate((h, m[:, keep]), axis=1) for h, m in zip(hh, mm, strict=True))
            for hh, mm in zip(self.head, message, strict=True)
        ]

    def scores(self):
        _, cache, attention = self.model.prefill(self.suffix, self.end, self.join(self.spliced))
        layers = [(a[:, -1], v) for a, (_, v) in zip(attention, cache, strict=True)]
        return attune.score(layers, np.arange(len(self.prefix), self.end))

    def recomputed(self, chosen):
        """New KV for `chosen`, each seeing the prefix, earlier untouched entries and earlier recomputed ones."""
        if not chosen:
            return self.spliced
        r, c, n = np.array(chosen), len(self.prefix), len(self.message)
        stale = np.isin(np.arange(n), r, invert=True) & (np.arange(n) < r[:, None])
        mask = np.concatenate((np.ones((len(r), c), bool), stale, np.tri(len(r), dtype=bool)), axis=1)
        _, new, _ = self.model.run(self.message[r], c + r, self.join(self.spliced), mask)
        out = [tuple(a.copy() for a in kv) for kv in self.spliced]
        for kv, fresh in zip(out, new, strict=True):
            for a, b in zip(kv, fresh, strict=True):
                a[:, r] = b
        return out

    def finish(self, plan):
        cache = self.join(self.recomputed(plan.recompute), np.array(plan.retain))
        return self.model.prefill(self.suffix, self.end, cache)[0][-1]


@pytest.fixture(scope="module")
def handoff():
    return Handoff()


def descriptor(**changes):
    f = TensorFormat("bf16")
    base = Descriptor("m", 2, 2, 8, 8, "split_half", 1e4, 40, 0, f, f, extra={"attention": "full"})
    return dataclasses.replace(base, **changes)


def refuse(sender=None, receiver=None, a=HASH, b=HASH, allow=True):
    return attune.refusal(sender or descriptor(), receiver or descriptor(n_tokens=9, pos0=3),
                          sender_weights=a, receiver_weights=b, allow_approximate=allow)


@pytest.mark.parametrize("style", ["split_half", "interleaved"])
def test_relocated_keys_equal_keys_built_at_the_new_position(style):
    raw = np.random.default_rng(1).normal(size=(2, 5, D))
    old, new = (rotate(raw, np.arange(p, p + 5), style) for p in (7, 97))
    np.testing.assert_allclose(attune.relocate(old, 90, INV_FREQ, style), new, atol=1e-12)
    np.testing.assert_allclose(attune.relocate(new, -90, INV_FREQ, style), old, atol=1e-12)
    assert not np.allclose(old, new, atol=1e-2)


def test_removal_score_is_the_output_change_when_the_entry_is_masked_out():
    rng = np.random.default_rng(2)
    logits, values = rng.normal(size=(HQ, 9)) * 2, rng.normal(size=(HKV, 9, D))
    attention = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    got = attune.removal_scores(attention, values)
    for h in range(HQ):
        v = values[h // (HQ // HKV)]
        for i in range(9):
            keep = np.arange(9) != i
            p = np.exp(logits[h, keep]) / np.exp(logits[h, keep]).sum()
            assert got[h, i] == pytest.approx(np.linalg.norm(attention[h] @ v - p @ v[keep]), rel=1e-10)


def test_recomputing_the_whole_message_equals_the_full_prefill(handoff):
    plan = attune.plan(*handoff.scores(), recompute=1.0)
    assert plan.recompute == plan.retain == tuple(range(40))
    np.testing.assert_allclose(handoff.finish(plan), handoff.dense, rtol=0, atol=1e-10)


def test_partial_recompute_is_approximate_and_moves_toward_the_full_prefill(handoff):
    rec, ret = handoff.scores()
    error = [np.abs(handoff.finish(attune.plan(rec, ret, recompute=b)) - handoff.dense).max() for b in (0, 0.5, 1.0)]
    assert error[0] > 1e-3  # plain reuse is not exact, so the parity test above can fail
    assert error[2] < 1e-10 < error[1] < error[0]


def test_dropped_entries_leave_the_same_logits_as_masked_entries(handoff):
    plan = attune.plan(*handoff.scores(), recompute=0.1, retain=0.5)
    assert len(plan.recompute) == 4 and 20 <= len(plan.retain) <= 24
    assert set(plan.recompute) <= set(plan.retain) and set(plan.evict) == set(range(40)) - set(plan.retain)
    cache, t = handoff.join(handoff.recomputed(plan.recompute)), len(handoff.suffix)
    visible = np.ones(handoff.end, bool)
    visible[len(handoff.prefix) + np.array(plan.evict)] = False
    mask = np.concatenate((np.tile(visible, (t, 1)), np.tri(t, dtype=bool)), axis=1)
    masked = handoff.model.run(handoff.suffix, np.arange(handoff.end, handoff.end + t), cache, mask)[0][-1]
    np.testing.assert_allclose(handoff.finish(plan), masked, rtol=0, atol=1e-12)


def test_plan_takes_the_highest_scores_and_never_drops_a_recomputed_entry():
    recompute, retention = np.array([0, 9, 1, 8, 2.0]), np.array([5, 0, 4, 1, 3.0])
    plan = attune.plan(recompute, retention, recompute=0.2, retain=0.4)
    assert plan.recompute == (1,)  # the highest recompute score has the lowest retention score
    assert plan.retain == (0, 1, 2) and plan.evict == (3, 4)


def test_plan_defaults_keep_every_entry_and_break_ties_by_position():
    plan = attune.plan(np.zeros(25), np.zeros(25))
    assert plan.recompute == (0, 1, 2) and plan.retain == tuple(range(25)) and plan.evict == ()


def test_the_exact_path_is_the_default():
    assert refuse(allow=False) == "approximate handoff is off"
    assert refuse(allow=1) == "approximate handoff is off"
    assert refuse() is None


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"model_id": "other"}, "model_id differs"),
        ({"rope_theta": 1e6}, "rope_theta differs"),
        ({"k": TensorFormat("f16")}, "k differs"),
        ({"state_layers": [2], "state_shapes": {"delta": [4]}}, "hybrid model"),
        ({"kv_layers": [0, 2]}, "hybrid model"),
        ({"layer_formats": [LayerFormats(), LayerFormats()]}, "per-layer format"),
        ({"extra": {}}, "did not declare full attention"),
        ({"extra": {"attention": "mla"}}, "did not declare full attention"),
        ({"extra": {"attention": "sliding"}}, "did not declare full attention"),
    ],
)
def test_unsupported_pairs_are_refused_from_either_side(change, reason):
    assert reason in refuse(sender=descriptor(**change))
    assert reason in refuse(receiver=descriptor(**change))


def test_weights_must_be_the_same_content():
    assert refuse(b="b" * 64) == "effective weights differ"
    assert refuse(a="qwen", b="qwen") == "weight identity is not a content hash"


def test_scoring_refuses_a_partial_view_of_the_cache():
    attention, values = np.full((HQ, 4), 0.25), np.ones((HKV, 4, D))
    rec, ret = attune.score([(attention, values)], np.array([1, 2]))
    np.testing.assert_allclose((rec, ret), ([0.25, 0.25], [0, 0]), atol=1e-12)
    with pytest.raises(ValueError, match="whole visible cache"):
        attune.score([(attention[:, :2], values[:, :2])], np.array([0, 1]))
    with pytest.raises(ValueError, match="finite"):
        attune.score([(attention, values * np.nan)], np.array([1]))
    with pytest.raises(ValueError, match="at least one layer"):
        attune.score([], np.array([1]))
    with pytest.raises(ValueError, match="ascending"):
        attune.score([(attention, values)], np.array([2, 1]))


def test_cost_gate_needs_every_term_and_a_strict_win():
    terms = dict.fromkeys(attune.TERMS, 1.0)
    assert attune.cost_refusal(terms, 6.5) is None
    assert "does not beat" in attune.cost_refusal(terms, 6.0)
    assert attune.cost_refusal({**terms, "transport_s": 5.0}, 6.5) is not None
    for bad in (None, float("nan"), -1.0, True):
        assert attune.cost_refusal({**terms, "probe_s": bad}, 100.0) == "no measured probe_s"
    assert attune.cost_refusal({}, 1.0) == "no measured transport_s"


def test_dropping_entries_raises_the_peak_and_lowers_what_stays():
    desc = descriptor()
    full = 2 * 2 * 40 * 8 * 2 * 2  # layers x heads x tokens x head_dim x (K, V) x bf16 bytes
    assert attune.message_bytes(desc, 40, 40) == (full, full)
    assert attune.message_bytes(desc, 40, 20) == (full * 3 // 2, full // 2)


class TestRemovalScoresBatched:
    """The grouped-GEMM score path keeps the per-head result within ~1e-13
    (dgemv vs grouped dgemm reduction order) and plan() decisions identical."""

    @staticmethod
    def oracle(attention, values, entries=None):
        """The retired per-head loop, verbatim."""
        hq, n = attention.shape
        group = hq // values.shape[0]
        cols = np.arange(n) if entries is None else np.asarray(entries)
        out = np.empty((hq, cols.size), dtype=np.float64)
        for h in range(hq):
            a, v = attention[h].astype(np.float64), values[h // group].astype(np.float64)
            row = a / np.maximum(1 - a, 1e-6) * np.linalg.norm(v - a @ v, axis=1)
            out[h] = row if entries is None else row[cols]
        return out

    def layers(self, rng, n_layer, hq, hkv, n, d):
        for _ in range(n_layer):
            logits = rng.normal(size=(hq, n)) * 3
            attention = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
            yield attention, rng.normal(size=(hkv, n, d))

    @pytest.mark.parametrize("hq,hkv,n,d", [(8, 2, 37, 16), (40, 8, 129, 8), (4, 4, 11, 32)])
    def test_matches_oracle_within_reduction_tolerance(self, hq, hkv, n, d):
        rng = np.random.default_rng(7)
        for attention, values in self.layers(rng, 3, hq, hkv, n, d):
            got = attune.removal_scores(attention, values)
            np.testing.assert_allclose(got, self.oracle(attention, values), rtol=1e-13, atol=1e-15)

    def test_entries_restriction_equals_column_slice(self):
        rng = np.random.default_rng(11)
        attention, values = next(self.layers(rng, 1, 16, 4, 53, 16))
        idx = np.array([3, 5, 20, 21, 52])
        np.testing.assert_allclose(
            attune.removal_scores(attention, values, idx),
            attune.removal_scores(attention, values)[:, idx],
            rtol=0, atol=0,
        )

    def test_score_and_plan_match_oracle(self):
        rng = np.random.default_rng(13)
        n, m = 61, 24
        idx = np.sort(rng.choice(n, m, replace=False))
        layers = list(self.layers(rng, 4, 16, 4, n, 16))

        def oracle_score(ls):
            recompute, retention, heads = np.zeros(m), np.zeros(m), 0
            for attention, values in ls:
                recompute += attention[:, idx].sum(axis=0, dtype=np.float64)
                retention += self.oracle(attention, values, idx).sum(axis=0)
                heads += attention.shape[0]
            return recompute / heads, retention / heads

        rec_new, ret_new = attune.score(layers, idx)
        rec_old, ret_old = oracle_score(layers)
        np.testing.assert_allclose(rec_new, rec_old, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(ret_new, ret_old, rtol=1e-13, atol=1e-15)
        import math
        for share in (0.05, 0.25, 0.5, 1.0):
            plan_new = attune.plan(rec_new, ret_new, recompute=share, retain=0.8)
            plan_old = attune.plan(rec_old, ret_old, recompute=share, retain=0.8)
            assert plan_new.recompute == plan_old.recompute
            # retain top-k may swap entries tied with the cut within reduction noise
            k = math.ceil(0.8 * m)
            cut_old = np.partition(ret_old, m - k)[m - k]
            cut_new = np.partition(ret_new, m - k)[m - k]
            band = 1e-11 * max(abs(cut_old), abs(cut_new), 1e-300)
            for i in set(plan_old.retain) ^ set(plan_new.retain):
                assert abs(ret_old[i] - cut_old) <= band
                assert abs(ret_new[i] - cut_new) <= band

    def test_empty_entries_scores_nothing(self):
        rng = np.random.default_rng(17)
        attention, values = next(self.layers(rng, 1, 8, 2, 9, 8))
        got = attune.removal_scores(attention, values, np.array([], dtype=np.int64))
        assert got.shape == (8, 0) and got.dtype == np.float64
