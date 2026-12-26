"""Exactness tests: greedy token parity and sampled distribution
equivalence, both against deterministic references.

These are the tests that carry the "provably lossless" claim:

* Greedy: the composed stream must EQUAL the target engine's own
  greedy stream, token for token, for every step pattern.
* Sampled: the composed sampler's output distribution must equal the
  target's distribution. We prove it two ways: (a) an analytic
  per-position check of the accept/residual algebra, and (b) a seeded
  high-count empirical run whose total-variation distance to the
  target is bounded. The seed makes every run identical.
"""

import math
import random
import unittest

from specfabric.adapters import LocalReferenceDraft, LocalReferenceVerify, make_verdict
from specfabric.protocol import (
    NO_TOKEN,
    DraftStep,
    ProtocolError,
    decode_draft_step,
    decode_verify_verdict,
    encode_draft_step,
    encode_verify_verdict,
)
from specfabric.sampling import (
    emitted_tokens,
    price_two_branch,
    residual_dist,
    sample_from,
    verify_greedy,
    verify_sampled,
)

VOCAB = LocalReferenceVerify().vocab


class TestGreedyParity(unittest.TestCase):
    def test_composed_stream_equals_target_stream(self) -> None:
        """The composed speculative stream must equal the target engine's
        own greedy stream token for token over a 60-token horizon."""
        draft = LocalReferenceDraft(seed=99)
        target = LocalReferenceVerify()
        context = [3, 14, 15]
        composed: list[int] = []
        run = list(context)
        step_id = 0
        while len(composed) < 60:
            step = draft.propose(run, 4, step_id)
            argmax, _ = target.verify(run, step.tokens)
            verdict = verify_greedy(step.step_id, step.vocab, argmax, step.tokens)
            composed.extend(emitted_tokens(step.tokens, verdict))
            run.extend(emitted_tokens(step.tokens, verdict))
            step_id += 1

        target_only = list(context)
        for _ in range(60):
            argmax, _ = target.verify(target_only[:-1], (target_only[-1],))
            next_token = argmax[1]  # bonus position: argmax after the last context token
            target_only.append(next_token)
        self.assertEqual(composed[:60], target_only[len(context) : len(context) + 60])

    def test_first_mismatch_emits_target_argmax(self) -> None:
        verdict = verify_greedy(1, VOCAB, target_argmax=(7, 8, 9, 10, 11), draft_tokens=(7, 8, 5, 6))
        self.assertEqual(verdict.n_accept, 2)
        self.assertEqual(emitted_tokens((7, 8, 5, 6), verdict), (7, 8, 9))
        self.assertEqual(verdict.resample_token, NO_TOKEN)

    def test_full_accept_pays_bonus_token(self) -> None:
        verdict = verify_greedy(1, VOCAB, target_argmax=(7, 8, 9, 10), draft_tokens=(7, 8, 9))
        self.assertEqual(verdict.n_accept, 3)
        self.assertEqual(emitted_tokens((7, 8, 9), verdict), (7, 8, 9, 10))


class TestSampledExactness(unittest.TestCase):
    def test_rejection_preserves_residual_cdf_boundaries_and_rng_position(self) -> None:
        drafted = (10, 20)
        first = {10: 1.0}
        for p, q in (
            ({8: 0.375, 20: 0.125, 2: 0.25, 5: 0.25}, {20: 0.75, 5: 0.25}),
            ({9: math.ulp(0.0), 7: 3.0, 3: 1.0, 2: 0.0}, {20: 0.75, 21: 0.25}),
        ):
            residual = residual_dist(p, q)
            cutoff = residual[min(residual)]
            for u in (
                0.0,
                math.nextafter(cutoff, 0.0),
                cutoff,
                math.nextafter(cutoff, 1.0),
                math.nextafter(1.0, 0.0),
            ):
                with self.subTest(p=p, u=u):
                    expected = sample_from(residual, u)
                    draws = iter((0.25, 0.75, u, 0.5))
                    verdict = verify_sampled(12, VOCAB, (first, p, first), drafted, (first, q), draws.__next__)
                    self.assertEqual(verdict.n_accept, 1)
                    self.assertEqual(verdict.bonus_token, NO_TOKEN)
                    self.assertEqual(verdict.resample_token, expected)
                    self.assertEqual(verdict.resample_logprob, math.log(max(p[expected], 1e-300)))
                    self.assertEqual(emitted_tokens(drafted, verdict), (10, expected))
                    self.assertEqual(next(draws), 0.5)

    def test_analytic_accept_and_residual(self) -> None:
        p = {1: 0.5, 2: 0.3, 3: 0.2}
        q = {1: 0.8, 2: 0.2}
        # acceptance probability for token 1: min(1, p/q) = min(1, 0.625) = 0.625
        # residual: max(p-q,0) = {2: 0.1, 3: 0.2} normalized -> {2: 1/3, 3: 2/3}
        r = residual_dist(p, q)
        self.assertAlmostEqual(r[2], 1 / 3, places=12)
        self.assertAlmostEqual(r[3], 2 / 3, places=12)
        self.assertNotIn(1, r)

    def test_fully_covered_residual_falls_back(self) -> None:
        p = {1: 0.5, 2: 0.5}
        q = {1: 0.6, 2: 0.6}
        r = residual_dist(p, q)
        self.assertAlmostEqual(sum(r.values()), 1.0, places=12)

    def test_composed_first_token_distribution_equals_target(self) -> None:
        """Analytic composition algebra vs. a 200k-draw seeded run.

        Drafted token at position 0 is FIXED to token 1 with committed
        q0 (a legal commitment: q is the distribution, the sample is a
        realization). Accept prob a = min(1, p0[1]/q0[1]); on reject the
        first token comes from the residual norm(max(p0 - q0, 0)).
        """
        p0 = {1: 0.55, 2: 0.25, 3: 0.15, 4: 0.05}
        q0 = {1: 0.7, 2: 0.2, 3: 0.1}
        p1 = {1: 0.1, 2: 0.4, 3: 0.4, 4: 0.1}
        q1 = {2: 0.5, 3: 0.5}

        rng = random.Random(20261207).random
        counts: dict[int, int] = {}
        trials = 200_000
        for _ in range(trials):
            verdict = verify_sampled(0, VOCAB, [p0, p1, p1], [1, 2], [q0, q1], rng)
            first = emitted_tokens((1, 2), verdict)[0]
            counts[first] = counts.get(first, 0) + 1

        a = min(1.0, p0[1] / q0[1])
        r = residual_dist(p0, q0)
        expected = {
            1: a + (1 - a) * r.get(1, 0.0),
            2: (1 - a) * r.get(2, 0.0),
            3: (1 - a) * r.get(3, 0.0),
            4: (1 - a) * r.get(4, 0.0),
        }
        for token in (1, 2, 3, 4):
            self.assertAlmostEqual(
                counts.get(token, 0) / trials, expected[token], delta=0.004, msg=f"token {token}"
            )

    def test_step_level_end_to_end_via_make_verdict(self) -> None:
        draft = LocalReferenceDraft(seed=11)
        target = LocalReferenceVerify()
        rng = random.Random(5).random
        context = [3, 1, 4]
        for step_no in range(25):
            step = draft.propose(context, 4, step_no)
            verdict = make_verdict(step, target, "sampled", rng, [3, 1, 4])
            emitted = emitted_tokens(step.tokens, verdict)
            self.assertTrue(emitted)
            context.extend(emitted)

    def test_delta_commitment_is_exact_greedy_draft(self) -> None:
        # q = delta(token): accept iff u < p_t(t); composed == target
        p = {1: 0.3, 2: 0.7}
        rng = random.Random(77).random
        counts = {1: 0, 2: 0}
        trials = 100_000
        for _ in range(trials):
            verdict = verify_sampled(0, VOCAB, [p, p], [1], [{1: 1.0}], rng)
            first = emitted_tokens((1,), verdict)[0]
            counts[first] += 1
        self.assertAlmostEqual(counts[1] / trials, p[1], delta=0.004)
        self.assertAlmostEqual(counts[2] / trials, p[2], delta=0.004)


class TestTwoBranchOracle(unittest.TestCase):
    def test_picks_branch_with_longer_exact_prefix(self) -> None:
        target = [1, 2, 3, 4]
        self.assertEqual(0, price_two_branch(target, [1, 2], [1]))
        self.assertEqual(1, price_two_branch(target, [1], [1, 2, 3]))

    def test_ties_go_to_branch_a(self) -> None:
        target = [1, 2, 3]
        self.assertEqual(0, price_two_branch(target, [1, 2], [1, 2]))
        self.assertEqual(0, price_two_branch(target, [], []))

    def test_priced_choice_is_greedy_lossless(self) -> None:
        """The winning branch's committed tokens must be a prefix of the
        target's greedy stream — the pricer never invents tokens."""
        target = [7, 8, 9]
        for a, b in ([7, 8], [7]), ([9], [7, 8]), ([7], [9]):
            winner = price_two_branch(target, a, b)
            branch = (a, b)[winner]
            self.assertEqual(target[: len(branch)], branch[: len(target)])


class TestComposedThroughWire(unittest.TestCase):
    def test_sampled_wire_verdict_matches_eager_probabilities(self) -> None:
        class Target:
            vocab = VOCAB

            def verify(self, context, drafted):
                return (), tuple({token: 0.4, 63: 0.6} for token in drafted) + ({63: 1.0},)

        tokens = (1, 2, 3, 4)
        target = Target()
        for with_tables in (False, True):
            step = DraftStep(
                17, VOCAB, tokens, (math.log(0.75),) * len(tokens),
                tuple(((token, math.log(0.75)), (62, math.log(0.25))) for token in tokens)
                if with_tables else None,
            )
            step = decode_draft_step(encode_draft_step(step))
            tables = step.topk or [((token, lp),) for token, lp in zip(tokens, step.selected_logprobs)]
            linear = [{t: math.exp(lp) for t, lp in table} for table in tables]
            _, dists = target.verify((), tokens)
            for accepted in (0, 2, len(tokens)):
                with self.subTest(with_tables=with_tables, accepted=accepted):
                    draws = [0.25] * accepted + [0.75, 0.125, 0.875]
                    a, b = iter(draws), iter(draws)
                    expected = verify_sampled(step.step_id, VOCAB, dists, tokens, linear, a.__next__)
                    actual = make_verdict(step, target, "sampled", b.__next__, ())
                    self.assertEqual(actual.n_accept, accepted)
                    self.assertEqual(encode_verify_verdict(expected), encode_verify_verdict(actual))
                    self.assertEqual(next(a), next(b))

    def test_reference_engines_over_protocol_encoding(self) -> None:
        """Full loop: encode -> decode -> verify -> encode -> decode, the
        exact wire path, with reference engines."""
        draft = LocalReferenceDraft(seed=3)
        target = LocalReferenceVerify()
        rng = random.Random(8).random
        for step_id in range(10):
            step = draft.propose([2, 7, 3], 4, step_id)
            wire_step = decode_draft_step(encode_draft_step(step))
            verdict = make_verdict(wire_step, target, "sampled", rng, [2, 7, 3])
            wire_verdict = decode_verify_verdict(encode_verify_verdict(verdict))
            self.assertEqual(wire_verdict.step_id, step_id)
            emitted = emitted_tokens(wire_step.tokens, wire_verdict)
            self.assertGreaterEqual(len(emitted), 1)


if __name__ == "__main__":
    unittest.main()


def _old_sorted_dist(dist):
    return {t: dist[t] for t in sorted(dist) if dist[t] > 0.0}


def _old_sample_from(dist, u):
    """The pre-pass sample_from, verbatim."""
    if not dist:
        raise ProtocolError("cannot sample from an empty distribution")
    remaining = u
    for token, prob in _old_sorted_dist(dist).items():
        remaining -= prob
        if remaining < 0.0:
            return token
    return next(reversed(list(_old_sorted_dist(dist).keys())))


def _old_residual_dist(p_target, q):
    """The pre-pass residual_dist, verbatim."""
    residual = {
        t: max(p_target.get(t, 0.0) - q.get(t, 0.0), 0.0)
        for t in set(p_target) | set(q)
    }
    total = math.fsum(residual.values())
    if total <= 0.0:
        return _old_sorted_dist(p_target)
    return {t: v / total for t, v in residual.items() if v > 0.0}


class TestOnePassParity(unittest.TestCase):
    """The vectorized draw helpers are byte-identical to the sorted-dict
    constructions they replaced, across seeded vocab-scale dicts."""

    def test_sample_from_draws_identically_on_every_uniform(self) -> None:
        rng = random.Random(3)
        for vocab in (7, 256, 4096):
            dist = {t: (rng.random() if rng.random() > 0.1 else 0.0)
                    for t in range(vocab)}
            for u in (0.0, 0.25, 0.5, 0.9, 0.999999, 1.0,
                      rng.random(), rng.random()):
                self.assertEqual(sample_from(dist, u),
                                 _old_sample_from(dist, u))

    def test_sample_from_fallthrough_token_identical(self) -> None:
        # u >= total mass: the draw is the last positive-prob token in
        # ascending id order -- the old code's second sorted pass.
        dist = {0: 0.0, 1: 0.4, 2: 0.0, 3: 0.1}
        self.assertEqual(sample_from(dist, 1.5), _old_sample_from(dist, 1.5))
        self.assertEqual(sample_from(dist, 1.5), 3)

    def test_sample_from_all_nonpositive_refuses(self) -> None:
        # the old code's reversed() over an empty view raised
        # StopIteration; the one-pass version names the refusal
        self.assertRaises(ProtocolError, sample_from, {1: 0.0, 2: -0.5}, 0.5)
        self.assertRaises(ProtocolError, sample_from, {}, 0.5)

    def test_residual_dist_matches_the_union_construction(self) -> None:
        rng = random.Random(9)
        for _ in range(30):
            p = {t: rng.random() for t in range(rng.randrange(1, 64))}
            # q covers some of p's keys and adds q-only keys: the union
            # work the new pass skips
            q = {t: rng.random() for t in
                 random.Random(rng.random()).sample(sorted(p), k=min(len(p), rng.randrange(0, len(p))))}
            for t in range(100, 100 + rng.randrange(0, 8)):
                q[t] = rng.random()
            self.assertEqual(residual_dist(p, q), _old_residual_dist(p, q))

    def test_residual_dist_exact_cancellation_matches(self) -> None:
        p = {1: 0.5, 2: 0.5}
        q = {1: 0.5, 2: 0.5}  # total 0 -> fallback to _sorted_dist(p)
        self.assertEqual(residual_dist(p, q), _old_residual_dist(p, q))
