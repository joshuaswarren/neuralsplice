"""Deterministic tests for the reactive dual-drafter router (virtual time)."""

import unittest
from itertools import permutations
from types import SimpleNamespace

from hccomposer.hybrid_drafter import (
    RNG_NAMESPACE_BASE,
    RNG_NAMESPACE_MASK,
    AdaptiveDepth,
    DrafterKind,
    HybridDrafterConfig,
    HybridDrafterRouter,
    KVLayerAccess,
    StepObservation,
    prune_draft_tree,
)

FAST = 40.0   # cheap drafter tok/s
SLOW = 20.0   # full drafter tok/s when slower
FAST_FULL = 60.0  # full drafter tok/s when faster than cheap


def obs(pos: int, accepted: float, drafted: int, active: float = FAST,
        inactive: float = SLOW) -> StepObservation:
    return StepObservation(pos, accepted, drafted, active, inactive)


class TestHybridDrafter(unittest.TestCase):
    def test_in_window_zero_acceptance_never_triggers(self):
        r = HybridDrafterRouter()
        for _i in range(100):
            d = r.step(obs(pos=1000, accepted=0, drafted=4))
            self.assertIs(d.active, DrafterKind.CHEAP)
            self.assertFalse(d.probing)

    @staticmethod
    def _run(r: HybridDrafterRouter, n: int, pos: int, active: float, inactive: float):
        return [r.step(obs(pos=pos + i, accepted=0, drafted=4,
                           active=active, inactive=inactive)) for i in range(n)]

    def test_decay_past_edge_probes_then_locks_faster_full(self):
        r = HybridDrafterRouter()
        decisions = self._run(r, 30, 2100, FAST, FAST_FULL)
        trig = next(i for i, d in enumerate(decisions) if d.probing)
        res = next(i for i in range(trig + 1, len(decisions)) if not decisions[i].probing)
        self.assertEqual(res - trig, r.cfg.probe_steps)      # probe runs its window
        self.assertIs(decisions[res].active, DrafterKind.FULL)  # 60 >= 40 * 1.03
        self.assertTrue(decisions[res].switched)

    def test_probe_locks_back_to_cheap_when_candidate_slower(self):
        r = HybridDrafterRouter()
        decisions = self._run(r, 30, 2100, FAST, SLOW)
        trig = next(i for i, d in enumerate(decisions) if d.probing)
        res = next(i for i in range(trig + 1, len(decisions)) if not decisions[i].probing)
        self.assertIs(decisions[res].active, DrafterKind.CHEAP)  # 20 < 40 * 1.03
        self.assertFalse(decisions[res].switched)

    def test_cooldown_blocks_immediate_retrigger(self):
        cfg = HybridDrafterConfig()
        r = HybridDrafterRouter(cfg)
        pos = 2100
        decisions = []
        # past the edge, zero acceptance: trigger -> probe -> lock full
        decisions += self._run(r, 30, pos, FAST, FAST_FULL)
        self.assertTrue(any(d.switched for d in decisions))
        # drive through the cooldown: a re-probe may only fire once the full
        # cooldown has elapsed since the lock
        reprobe_step = None
        for k in range(cfg.cooldown_steps + 12):
            since_before = r.steps_since_decision
            d = r.step(obs(pos=pos + 30 + k, accepted=0, drafted=4,
                           active=FAST_FULL, inactive=FAST))
            if d.probing:
                reprobe_step = k
                self.assertGreaterEqual(since_before, cfg.cooldown_steps,
                                        "re-probe fired inside the cooldown")
                break
        self.assertIsNotNone(reprobe_step, "decay should re-probe after cooldown")

    def test_depth_scaled_trigger_never_trips_on_single_draft(self):
        cfg = HybridDrafterConfig()
        r = HybridDrafterRouter(cfg, max_drafts=1)
        pos = 3000
        # 1/1 acceptance = 1.0 per step, above min(1.35, 0.65*1)=0.65 -> no probe
        for i in range(40):
            d = r.step(obs(pos=pos + i, accepted=1, drafted=1))
            self.assertFalse(d.probing)

    def test_handoff_resets_adaptive_depth(self):
        depth = AdaptiveDepth(4)
        depth.depth = 4
        depth.latency_ewma = 9.9
        depth.acceptance_ewma = 0.1
        depth.reset_for_drafter_switch()
        self.assertEqual((depth.depth, depth.latency_ewma, depth.acceptance_ewma),
                         (1, 0.0, 0.0))

    def test_rng_namespaces_bit_disjoint(self):
        r = HybridDrafterRouter()
        for count in (1, 7, 1024, RNG_NAMESPACE_MASK):
            full = r.allocate_rng_slots(DrafterKind.FULL, count % 97 + 1)
            cheap = r.allocate_rng_slots(DrafterKind.CHEAP, count % 89 + 1)
            for s in full:
                self.assertTrue(RNG_NAMESPACE_BASE[DrafterKind.FULL] <= s <= 0x7FFF_FFFF)
            for s in cheap:
                self.assertTrue(s >= RNG_NAMESPACE_BASE[DrafterKind.CHEAP])
        self.assertTrue(RNG_NAMESPACE_BASE[DrafterKind.CHEAP]
                        > RNG_NAMESPACE_BASE[DrafterKind.FULL] + RNG_NAMESPACE_MASK)

    def test_rng_slots_advance_by_count_not_count_squared(self):
        r = HybridDrafterRouter()
        slots = r.allocate_rng_slots(DrafterKind.FULL, 5)
        self.assertEqual(len(set(slots)), 5)
        self.assertEqual(r.rng_counters[DrafterKind.FULL], 5)
        more = r.allocate_rng_slots(DrafterKind.FULL, 3)
        self.assertEqual(r.rng_counters[DrafterKind.FULL], 8)
        self.assertFalse(set(slots) & set(more))

    def test_deterministic_same_inputs_same_decisions(self):
        def run():
            r = HybridDrafterRouter()
            out = []
            pos = 2100
            for i in range(30):
                d = r.step(obs(pos=pos + i, accepted=0, drafted=4))
                out.append((d.active, d.probing))
            return out
        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()


class TestDepthTriggerAndRngSlots(unittest.TestCase):
    def test_trigger_threshold_is_callable_per_request(self):
        cfg = HybridDrafterConfig()
        self.assertEqual(cfg.trigger_threshold(1), 0.65)
        self.assertEqual(cfg.trigger_threshold(4), min(1.35, 0.65 * 4))
        self.assertEqual(cfg.trigger_threshold(8), 1.35)

    def test_allocate_rng_slots_advances_once_per_slot(self):
        r = HybridDrafterRouter()
        seen = set()
        for _ in range(20):
            slots = r.allocate_rng_slots(DrafterKind.FULL, 7)
            self.assertEqual(len(slots), 7)
            self.assertEqual(len(set(slots)), 7)
            self.assertFalse(seen & set(slots))
            seen.update(slots)
        self.assertEqual(len(seen), 140)


if __name__ == "__main__":
    unittest.main()


class TestDeepKVRead(unittest.TestCase):
    """The deep_kv_read feature path: access plan, layer map, write guard."""

    CFG = HybridDrafterConfig(deep_kv_read=True, deep_kv_floor=8,
                              loop_start=8, loop_end=16, loop_count=4)

    def test_feature_off_owns_every_layer(self):
        r = HybridDrafterRouter()
        plan = r.kv_plan(20)
        self.assertEqual(set(plan), {KVLayerAccess.OWNED})
        self.assertEqual(r.writable_layers(20), list(range(20)))

    def test_layers_below_the_floor_stay_owned_deep_ones_are_shared(self):
        r = HybridDrafterRouter(self.CFG)
        plan = r.kv_plan(40)
        self.assertEqual(plan[:8], [KVLayerAccess.OWNED] * 8)
        self.assertEqual(plan[8:], [KVLayerAccess.SHARED_READ] * 32)
        self.assertEqual(r.writable_layers(40), list(range(8)))

    def test_draft_writes_are_refused_on_shared_read_layers(self):
        r = HybridDrafterRouter(self.CFG)
        r.assert_draft_write(0)                    # owned: fine
        with self.assertRaises(ValueError, msg="deep layer write"):
            r.assert_draft_write(8)
        with self.assertRaises(ValueError):
            r.assert_draft_write(19)

    def test_physical_layer_maps_looped_passes(self):
        r = HybridDrafterRouter(self.CFG)
        # block B = 8, expanded [8, 40): pass p of physical j sits at j + p*8
        for expanded, physical in ((0, 0), (7, 7), (8, 8), (15, 15),
                                   (16, 8), (23, 15), (24, 8), (39, 15)):
            self.assertEqual(r.physical_layer(expanded), physical)

    def test_physical_layer_is_identity_when_not_looped(self):
        r = HybridDrafterRouter(HybridDrafterConfig(deep_kv_read=True,
                                                  deep_kv_floor=4))
        self.assertFalse(r.is_looped)
        self.assertEqual(r.physical_layer(17), 17)

    def test_elastic_depth_is_identity_too(self):
        cfg = HybridDrafterConfig(deep_kv_read=True, deep_kv_floor=4,
                                  loop_start=8, loop_end=16, loop_count=1)
        r = HybridDrafterRouter(cfg)
        self.assertFalse(r.is_looped)
        self.assertEqual(r.physical_layer(20), 20)

    def test_bad_geometry_is_refused_at_construction(self):
        with self.assertRaises(ValueError):
            HybridDrafterRouter(HybridDrafterConfig(deep_kv_floor=-1))
        with self.assertRaises(ValueError):
            HybridDrafterRouter(HybridDrafterConfig(loop_start=16, loop_end=8,
                                                    loop_count=2))
        with self.assertRaises(ValueError):
            HybridDrafterRouter(HybridDrafterConfig(loop_count=-2))

    def test_negative_expanded_layer_is_refused(self):
        r = HybridDrafterRouter(self.CFG)
        with self.assertRaises(ValueError):
            r.physical_layer(-1)

    def test_arbitration_is_unchanged_under_the_feature(self):
        """deep_kv_read changes KV ownership, never the probe/cooldown logic."""
        cfg = HybridDrafterConfig(deep_kv_read=True, deep_kv_floor=8,
                                  loop_start=8, loop_end=16, loop_count=4)
        routed = HybridDrafterRouter(cfg)
        plain = HybridDrafterRouter()
        for i in range(60):
            o = obs(pos=2100 + i, accepted=0, drafted=4)
            d1 = routed.step(o)
            d2 = plain.step(o)
            self.assertIs(d1.active, d2.active)
            self.assertEqual(d1.probing, d2.probing)
            self.assertEqual(d1.switched, d2.switched)


if __name__ == "__main__":
    unittest.main()


class TestExpandedKVSlots(unittest.TestCase):
    def test_48_slots_for_24_physical_layers(self):
        router = HybridDrafterRouter(HybridDrafterConfig(
            deep_kv_read=True, deep_kv_floor=18, loop_start=6, loop_end=18, loop_count=3,
        ))
        self.assertEqual([router.kv_slot(i) for i in range(48)], list(range(48)))
        self.assertEqual(router.physical_layer(30), 6)
        self.assertEqual(router.kv_slot(30), 30)
        self.assertEqual(router.kv_slot(42), 42)
        self.assertEqual(router.writable_layers(48), list(range(18)))
        with self.assertRaises(ValueError):
            router.assert_draft_write(30)

    def test_loop_block_must_fit_the_declared_depth(self):
        router = HybridDrafterRouter(HybridDrafterConfig(
            deep_kv_read=True, loop_start=2, loop_end=6, loop_count=3,
        ))
        with self.assertRaisesRegex(ValueError, "exceeds n_layers"):
            router.kv_plan(10)

    def test_negative_kv_address_is_never_writable(self):
        with self.assertRaises(ValueError):
            HybridDrafterRouter().assert_draft_write(-1)


class _DuckCandidate:
    def __init__(
        self,
        branch_id: int,
        parent_id: int | None,
        log_prob: float,
        depth: int,
        parent_score: float = 0.0,
    ) -> None:
        self.branch_id = branch_id
        self.parent_id = parent_id
        self.log_prob = log_prob
        self.depth = depth
        self.parent_score = parent_score


class TestPruneDraftTree(unittest.TestCase):
    def test_delegates_to_pruner_object_and_callable(self):
        items = [_DuckCandidate(i, None, -float(i), 0) for i in range(6)]
        calls: list[tuple[int, int, float, float]] = []

        class _MockPruner:
            def prune(self, candidates, *, keep_k, context_entropy, accept_ema):
                calls.append((len(candidates), keep_k, context_entropy, accept_ema))
                return SimpleNamespace(kept=tuple(candidates[:keep_k]))

        kept = prune_draft_tree(
            items, keep_k=3, pruner=_MockPruner(), context_entropy=1.4, accept_ema=0.75,
        )
        self.assertEqual([c.branch_id for c in kept], [0, 1, 2])
        self.assertEqual(calls, [(6, 3, 1.4, 0.75)])

        kept_fn = prune_draft_tree(items, keep_k=2, pruner=lambda cs, k: cs[-k:])
        self.assertEqual([c.branch_id for c in kept_fn], [4, 5])

    def test_fallback_preserves_parent_closure_and_bounds(self):
        ducks = [
            _DuckCandidate(0, None, -5.0, 0),
            _DuckCandidate(1, 0, -0.1, 1),
            _DuckCandidate(2, None, -1.0, 0),
        ]
        kept = prune_draft_tree(ducks, keep_k=2)
        self.assertEqual([d.branch_id for d in kept], [0, 1])
        self.assertEqual(prune_draft_tree([], keep_k=8), [])
        self.assertEqual(prune_draft_tree(ducks, keep_k=0), [])
        with self.assertRaises(ValueError):
            prune_draft_tree(ducks, keep_k=-1)

    def test_pruner_exception_fails_open_to_deterministic_fallback(self):
        ducks = [
            _DuckCandidate(0, None, -5.0, 0),
            _DuckCandidate(1, 0, -0.1, 1),
            _DuckCandidate(2, None, -1.0, 0),
        ]

        class _BrokenPruner:
            def __init__(self, exc: Exception) -> None:
                self._exc = exc

            def prune(self, candidates, *, keep_k, context_entropy, accept_ema):
                raise self._exc

        for exc in (TimeoutError("hub timeout"), RuntimeError("hub error"), OSError("sock gone")):
            kept = prune_draft_tree(ducks, keep_k=2, pruner=_BrokenPruner(exc))
            self.assertEqual([d.branch_id for d in kept], [0, 1])

        def _broken_callable(_candidates, _keep_k):
            raise TimeoutError("callable timeout")

        kept_fn = prune_draft_tree(ducks, keep_k=2, pruner=_broken_callable)
        self.assertEqual([d.branch_id for d in kept_fn], [0, 1])

    def test_fallback_permutation_invariant_under_non_finite_scores(self):
        nan_ducks = [
            _DuckCandidate(10, None, -5.0, 0),
            _DuckCandidate(20, None, float("nan"), 0),
            _DuckCandidate(30, None, -1.0, 0),
        ]
        for perm in permutations(nan_ducks):
            self.assertEqual([d.branch_id for d in prune_draft_tree(perm, keep_k=1)], [30])
            self.assertEqual([d.branch_id for d in prune_draft_tree(perm, keep_k=2)], [30, 10])
            self.assertEqual([d.branch_id for d in prune_draft_tree(perm, keep_k=3)], [30, 10, 20])

        inf_ducks = [
            _DuckCandidate(1, None, float("inf"), 0),
            _DuckCandidate(2, None, float("-inf"), 0),
            _DuckCandidate(3, None, -2.0, 0),
        ]
        for perm in permutations(inf_ducks):
            self.assertEqual([d.branch_id for d in prune_draft_tree(perm, keep_k=1)], [3])
            self.assertEqual([d.branch_id for d in prune_draft_tree(perm, keep_k=3)], [3, 1, 2])
