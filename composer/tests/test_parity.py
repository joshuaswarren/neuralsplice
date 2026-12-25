from __future__ import annotations

import hashlib
import json
import math
import os
import random
import stat
import time
from array import array
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from hccomposer.parity import (
    DEFAULT_PROMPTS,
    Generation,
    ParityLedger,
    ParityReceipt,
    compare_prompt,
    fingerprint,
    run_parity_gate,
)

VOCAB, DIM = 48, 6
SEEDS = range(12)
DRAFT_NOISE = 2.0
PROMPTS = ("alpha beta", "the cache is warm", "0123456789", "Ünïcödé ✓", "x" * 300)
Vector = tuple[int, ...]


def _signed(*parts: object, n: int) -> Vector:
    return tuple(array("b", hashlib.shake_256("/".join(map(str, parts)).encode()).digest(n)))


def _argmax(logits: Sequence[float]) -> int:
    return max(range(len(logits)), key=lambda i: (logits[i], -i))


def _logprob(logits: Sequence[float], token: int) -> float:
    top = max(logits)
    return logits[token] - top - math.log(sum(math.exp(x - top) for x in logits))


class KVCache:
    def __init__(self, vectors: Sequence[Vector] = ()):
        self.vectors: list[Vector] = []
        self.total = [0] * DIM
        for vector in vectors:
            self.append(vector)

    def append(self, vector: Vector) -> None:
        self.vectors.append(vector)
        self.total = [t + x for t, x in zip(self.total, vector, strict=True)]

    def copy(self) -> KVCache:
        clone = KVCache()
        clone.vectors, clone.total = list(self.vectors), list(self.total)
        return clone

    def __len__(self) -> int:
        return len(self.vectors)


class ToyLM:
    """Deterministic model whose next token depends only on its KV cache: the last four
    entries plus a running sum over the whole cache, as attention reads every position."""

    def __init__(self, seed: int, noise: float = 0.0):
        self.seed, self.noise = seed, noise
        self.weights = [_signed(seed, "w", t, n=DIM) for t in range(VOCAB)]

    def kv(self, token: int, position: int) -> Vector:
        return _signed(self.seed, "kv", token, position, n=DIM)

    def logits(self, cache: KVCache) -> list[float]:
        recent = cache.vectors[-4:]
        state = [sum((i + 1) * v[d] for i, v in enumerate(recent)) + cache.total[d] / 4 for d in range(DIM)]
        jitter = _signed(self.seed, "noise", len(cache), *recent[-1], n=VOCAB)
        return [
            sum(w * s for w, s in zip(self.weights[t], state, strict=True)) / 1e4 + self.noise * jitter[t] / 128
            for t in range(VOCAB)
        ]

    def prefill(self, prompt: str) -> KVCache:
        return KVCache([self.kv(b % VOCAB, i) for i, b in enumerate(prompt.encode())])

    def decode(self, cache: KVCache, steps: int) -> tuple[list[int], list[float]]:
        tokens, logprobs = [], []
        for _ in range(steps):
            logits = self.logits(cache)
            token = _argmax(logits)
            tokens.append(token)
            logprobs.append(_logprob(logits, token))
            cache.append(self.kv(token, len(cache)))
        return tokens, logprobs


def _generation(tokens: Sequence[int], logprobs: Sequence[float] | None) -> Generation:
    return Generation(" ".join(map(str, tokens)), tuple(tokens), tuple(logprobs) if logprobs is not None else None)


class Greedy:
    def __init__(self, model: ToyLM):
        self.model = model

    def generate(self, prompt: str, max_new_tokens: int) -> Generation:
        return _generation(*self.model.decode(self.model.prefill(prompt), max_new_tokens))


class SpecFabricSim:
    """Greedy speculative decoding: draft proposes, target verifies, the target's token always wins."""

    def __init__(self, draft: ToyLM, target: ToyLM, depth: int, *, off_by_one=False, report_draft_logprobs=False):
        self.draft, self.target, self.depth = draft, target, depth
        self.off_by_one, self.report_draft_logprobs = off_by_one, report_draft_logprobs
        self.accepted = self.rejected = 0

    def generate(self, prompt: str, max_new_tokens: int) -> Generation:
        cache = self.target.prefill(prompt)
        tokens: list[int] = []
        logprobs: list[float] = []
        while len(tokens) < max_new_tokens:
            proposal_cache, proposal = cache.copy(), []
            for _ in range(self.depth):
                drafted = _argmax(self.draft.logits(proposal_cache))
                proposal.append(drafted)
                proposal_cache.append(self.target.kv(drafted, len(proposal_cache)))
            for i in range(self.depth + 1):
                logits = self.target.logits(cache)
                token = _argmax(logits)
                matched = i < self.depth and proposal[i] == token
                if i < self.depth:
                    self.accepted += matched
                    self.rejected += not matched
                if i < self.depth and not matched and self.off_by_one:
                    token = proposal[i]
                scored = self.draft.logits(cache) if self.report_draft_logprobs else logits
                tokens.append(token)
                logprobs.append(_logprob(scored, token))
                cache.append(self.target.kv(token, len(cache)))
                if not matched or len(tokens) == max_new_tokens:
                    break
        return _generation(tokens, logprobs)


def _to_wire(cache: KVCache, layout: str) -> bytes:
    return b"".join(array("b", v[0::2] + v[1::2] if layout == "split-half" else v).tobytes() for v in cache.vectors)


def _from_wire(data: bytes, layout: str) -> KVCache:
    half = DIM // 2
    vectors = [tuple(array("b", data[i : i + DIM])) for i in range(0, len(data), DIM)]
    if layout == "interleaved":
        return KVCache(vectors)
    return KVCache([tuple(x for pair in zip(v[:half], v[half:], strict=True) for x in pair) for v in vectors])


class XKVSim:
    """Prefill on one engine, ship the KV cache over a wire format, decode on another engine."""

    def __init__(self, model: ToyLM, *, writer: str = "split-half", reader: str = "split-half"):
        self.model, self.writer, self.reader = model, writer, reader

    def generate(self, prompt: str, max_new_tokens: int) -> Generation:
        prefilled = self.model.prefill(prompt)
        first_logits = self.model.logits(prefilled)
        first = _argmax(first_logits)
        received = _from_wire(_to_wire(prefilled, self.writer), self.reader)
        received.append(self.model.kv(first, len(received)))
        tokens, logprobs = self.model.decode(received, max_new_tokens - 1)
        return _generation([first, *tokens], [_logprob(first_logits, first), *logprobs])


class Scripted:
    def __init__(self, *generations: Generation):
        self.generations, self.calls = generations, 0

    def generate(self, prompt: str, max_new_tokens: int) -> Generation:
        self.calls += 1
        return self.generations[(self.calls - 1) % len(self.generations)]


def gate(reference, candidate, **options):
    return run_parity_gate(
        reference,
        candidate,
        mode="m",
        fingerprint="f",
        created_at="2026-12-07T00:00:00+00:00",
        **{"prompts": PROMPTS, "max_new_tokens": 32, **options},
    )


@pytest.mark.parametrize("depth", [1, 3, 7])
def test_greedy_speculative_decoding_matches_the_target_for_every_seed(depth):
    accepted = rejected = 0
    for seed in SEEDS:
        target = ToyLM(seed)
        candidate = SpecFabricSim(ToyLM(seed, noise=DRAFT_NOISE), target, depth)
        receipt = gate(Greedy(target), candidate)
        assert receipt.passed, receipt.reasons
        accepted += candidate.accepted
        rejected += candidate.rejected
    assert accepted > 0 and rejected > 0


def test_off_by_one_acceptance_is_caught_for_every_seed():
    for seed in SEEDS:
        target = ToyLM(seed)
        buggy = SpecFabricSim(ToyLM(seed, noise=DRAFT_NOISE), target, 4, off_by_one=True)
        receipt = gate(Greedy(target), buggy)
        assert buggy.rejected > 0
        assert not receipt.passed
        assert any("diverges at token" in reason for reason in receipt.reasons)


def test_disaggregated_decode_matches_when_the_kv_layout_translates():
    for seed in SEEDS:
        model = ToyLM(seed)
        for layout in ("split-half", "interleaved"):
            assert gate(Greedy(model), XKVSim(model, writer=layout, reader=layout)).passed


def test_kv_layout_mismatch_is_caught_for_every_seed():
    for seed in SEEDS:
        model = ToyLM(seed)
        receipt = gate(Greedy(model), XKVSim(model, writer="split-half", reader="interleaved"))
        assert not receipt.passed
        divergences = [p.first_divergence for p in receipt.prompts if p.first_divergence is not None]
        assert divergences and min(divergences) >= 1


def test_logprob_limit_catches_token_exact_numerical_drift():
    target = ToyLM(3)
    drifting = SpecFabricSim(ToyLM(3, noise=DRAFT_NOISE), target, 4, report_draft_logprobs=True)
    unlimited = gate(Greedy(target), drifting)
    assert unlimited.passed
    observed = max(d for p in unlimited.prompts if (d := p.max_logprob_delta) is not None)
    assert observed > 0
    limited = gate(Greedy(target), drifting, max_logprob_delta=observed / 2)
    assert not limited.passed and "exceeds" in limited.reasons[0]
    assert gate(Greedy(target), drifting, max_logprob_delta=observed).passed


def test_unstable_reference_fails_even_when_the_candidate_matches_one_run():
    a, b = _generation([1, 2, 3], None), _generation([1, 2, 4], None)
    receipt = gate(Scripted(a, b), Scripted(a), prompts=("p",))
    assert receipt.reasons == ("prompt 0: reference output changes between runs",)


def test_unstable_candidate_fails():
    a, b = _generation([1, 2, 3], None), _generation([1, 9, 3], None)
    receipt = gate(Scripted(a), Scripted(a, b), prompts=("p",))
    assert "prompt 0: candidate output changes between runs" in receipt.reasons
    assert receipt.prompts[0].first_divergence == 1


def test_text_basis_reports_character_positions():
    ref = Generation("The answer is 42.", None, None)
    cand = Generation("The answer is 41.", (5, 6), None)
    receipt = gate(Scripted(ref), Scripted(cand), prompts=("p",))
    assert receipt.prompts[0].basis == "text"
    assert receipt.reasons == ("prompt 0: candidate diverges at character 15",)


def test_early_stop_diverges_where_the_shorter_output_ends():
    receipt = gate(Scripted(_generation([7, 8, 9], None)), Scripted(_generation([7, 8], None)), prompts=("p",))
    assert receipt.prompts[0].first_divergence == 2


def test_missing_logprobs_fail_a_required_delta_check():
    exact = _generation([1, 2], None)
    receipt = gate(Scripted(exact), Scripted(exact), prompts=("p",), max_logprob_delta=0.1)
    assert receipt.reasons == ("prompt 0: logprobs unavailable for the required delta check",)


def test_gate_needs_two_runs_per_engine():
    """the refusal names what was given, so a traceback says which knob to move"""
    with pytest.raises(ValueError, match=r"got repeats=1"):
        gate(Scripted(_generation([1], None)), Scripted(_generation([1], None)), repeats=1)


def test_gate_needs_a_prompt():
    with pytest.raises(ValueError, match="at least one prompt"):
        gate(Scripted(_generation([1], None)), Scripted(_generation([1], None)), prompts=())


def test_runs_that_compare_nothing_never_activate_a_split_mode(tmp_path):
    empty = _generation([], [])
    receipt = run_parity_gate(Scripted(empty), Scripted(empty), mode="m", fingerprint="fp", created_at="t")
    assert receipt.reasons == tuple(
        f"prompt {i}: neither engine produced output, so nothing was compared" for i in range(len(DEFAULT_PROMPTS))
    )
    ledger = ParityLedger(tmp_path)
    ledger.record(receipt)
    assert ledger.active_fingerprints() == set()


def test_default_suite_passes_for_a_correct_split_mode():
    model = ToyLM(5)
    receipt = run_parity_gate(
        Greedy(model), XKVSim(model), mode="xkv", fingerprint="f", created_at="t", max_new_tokens=16
    )
    assert receipt.passed
    assert len(receipt.prompts) == len(DEFAULT_PROMPTS)


def _receipt(fp: str, passed: bool, created_at: str):
    a, b = _generation([1, 2], None), _generation([1, 3], None)
    return run_parity_gate(
        Scripted(a), Scripted(a if passed else b), mode="m", fingerprint=fp, created_at=created_at, prompts=("p",)
    )


def test_ledger_names_receipts_by_content_and_skips_tampered_ones(tmp_path):
    ledger = ParityLedger(tmp_path)
    path = ledger.record(_receipt("fp", True, "2026-12-07T01:00:00+00:00"))
    assert path.stem == hashlib.sha256(path.read_bytes()).hexdigest()
    assert ledger.record(_receipt("fp", True, "2026-12-07T01:00:00+00:00")) == path
    assert ledger.active_fingerprints() == {"fp"}
    path.write_bytes(path.read_bytes().replace(b'"passed":true', b'"passed":false'))
    receipts, tampered = ledger.load()
    assert (receipts, tampered) == ([], [path])
    assert ledger.active_fingerprints() == set()


def test_latest_receipt_decides_activation(tmp_path):
    ledger = ParityLedger(tmp_path)
    ledger.record(_receipt("regressed", True, "2026-12-07T01:00:00+00:00"))
    ledger.record(_receipt("regressed", False, "2026-12-07T02:00:00+00:00"))
    ledger.record(_receipt("fixed", False, "2026-12-07T01:00:00+00:00"))
    ledger.record(_receipt("fixed", True, "2026-12-07T02:00:00+00:00"))
    assert ledger.active_fingerprints() == {"fixed"}


def test_fingerprint_ignores_key_order_but_not_identity():
    config = {"type": "xkv", "engines": {"prefill": "llama.cpp b6000", "decode": "oMLX 0.4"}}
    reordered = {"engines": {"decode": "oMLX 0.4", "prefill": "llama.cpp b6000"}, "type": "xkv"}
    upgraded = {"type": "xkv", "engines": {"prefill": "llama.cpp b6001", "decode": "oMLX 0.4"}}
    assert fingerprint(config) == fingerprint(reordered) != fingerprint(upgraded)


def _tie_gen(tokens, top2):
    return Generation(
        " ".join(map(str, tokens)), tuple(tokens), tuple(-0.5 for _ in tokens),
        tuple(tuple(t) for t in top2),
    )


def test_backend_argmax_tie_is_calibrated_not_failed():
    """The e2e near-tie policy inside the gate: identical top-2 sets with both
    margins under the limit annotate a tie instead of a miss."""
    ref = _tie_gen(
        [10, 11, 12, 13],
        [[(10, -0.5), (20, -1.1)], [(11, -0.5), (21, -1.1)],
         [(12, -0.63), (22, -0.86)], [(13, -0.5), (23, -1.1)]],
    )
    cand = _tie_gen(
        [10, 11, 22, 13],
        [[(10, -0.5), (20, -1.1)], [(11, -0.5), (21, -1.1)],
         [(22, -0.75), (12, -0.81)], [(13, -0.5), (23, -1.1)]],
    )
    result = compare_prompt("p", [ref, ref], [cand, cand], tie_margin=1.25)
    assert result.first_divergence == 2
    assert result.tied_at == 2
    assert result.tie_margin_seen == pytest.approx(max(0.23, 0.06))
    receipt = run_parity_gate(
        Scripted(ref), Scripted(cand),
        mode="m", fingerprint="fp", created_at="t", prompts=("p",), repeats=2,
        tie_margin=1.25,
    )
    assert receipt.passed


def test_confident_divergence_still_fails_the_gate():
    """Margins over the limit on either side are a real miss, not a tie."""
    ref = _tie_gen([10, 12], [[(10, -0.5), (20, -1.1)], [(12, -0.2), (22, -1.5)]])
    cand = _tie_gen([10, 22], [[(10, -0.5), (20, -1.1)], [(22, -0.7), (12, -0.9)]])
    result = compare_prompt("p", [ref, ref], [cand, cand], tie_margin=1.25)
    assert result.first_divergence == 1
    assert result.tied_at is None


def test_different_top2_sets_are_a_real_miss():
    ref = _tie_gen([10, 12], [[(10, -0.5), (20, -1.1)], [(12, -0.5), (22, -0.9)]])
    cand = _tie_gen([10, 33], [[(10, -0.5), (20, -1.1)], [(33, -0.6), (44, -0.7)]])
    result = compare_prompt("p", [ref, ref], [cand, cand], tie_margin=1.25)
    assert result.first_divergence == 1
    assert result.tied_at is None


def test_strict_mode_keeps_every_flip_a_miss():
    ref = _tie_gen([10, 12], [[(10, -0.5), (20, -1.1)], [(12, -0.63), (22, -0.86)]])
    cand = _tie_gen([10, 22], [[(10, -0.5), (20, -1.1)], [(22, -0.75), (12, -0.81)]])
    result = compare_prompt("p", [ref, ref], [cand, cand], tie_margin=0.0)
    assert result.first_divergence == 1
    assert result.tied_at is None


def test_unsorted_top2_cannot_fake_a_tie():
    """top_logprobs that arrive ascending yield a negative margin against the
    naive [0]-[1] diff — which always ties. The gate sorts before the diff:
    a confident margin in unsorted order is still a real miss."""
    ref = _tie_gen([10, 12], [[(10, -0.5), (20, -1.1)], [(12, -1.5), (22, -0.2)]])
    cand = _tie_gen([10, 22], [[(10, -0.5), (20, -1.1)], [(12, -0.9), (22, -0.7)]])
    result = compare_prompt("p", [ref, ref], [cand, cand], tie_margin=0.1)
    assert result.first_divergence == 1
    assert result.tied_at is None  # sorted margins 1.3 / 0.2 exceed 0.1


def test_unsorted_near_tie_still_calibrates():
    """The same unsorted evidence inside the bound must still tie — sorting
    fixes sign, not the verdict."""
    ref = _tie_gen([10, 12], [[(10, -0.5), (20, -1.1)], [(12, -0.68), (22, -0.63)]])
    cand = _tie_gen([10, 22], [[(10, -0.5), (20, -1.1)], [(12, -0.81), (22, -0.75)]])
    result = compare_prompt("p", [ref, ref], [cand, cand], tie_margin=0.1)
    assert result.first_divergence == 1
    assert result.tied_at == 1
    assert result.tie_margin_seen == pytest.approx(0.06)


def test_gate_default_tie_margin_is_tight():
    """The default must opt in to a narrow nats bound — 1.25 (~3.5x prob
    ratio) calibrated confident disagreement by accident."""
    import inspect

    assert inspect.signature(run_parity_gate).parameters["tie_margin"].default <= 0.1


def _ago(**elapsed) -> str:
    return (datetime.now(UTC) - timedelta(**elapsed)).isoformat()


def _entry(fp: str, passed: bool, created_at: str, note: str = "test") -> ParityReceipt:
    return ParityReceipt(
        mode="m", fingerprint=fp, passed=passed, reasons=(), prompts=(), max_new_tokens=1, repeats=2,
        max_logprob_delta_limit=None, created_at=created_at, tool_version=note,
    )


def _set_mtime(path: Path, **elapsed) -> None:
    os.utime(path, (time.time() - timedelta(**elapsed).total_seconds(),) * 2)


def test_ledger_prunes_by_age_and_size(tmp_path, monkeypatch):
    ledger = ParityLedger(tmp_path)
    expired = ledger.record(_entry("fp", True, _ago(days=40)))
    superseded = ledger.record(_entry("fp", False, _ago(hours=2)))
    latest = ledger.record(_entry("fp", True, _ago(hours=1)))
    assert [expired.exists(), superseded.exists(), latest.exists()] == [False, True, True]

    # Room for one receipt but not two, so the cap must evict, and must choose.
    monkeypatch.setattr(ParityLedger, "MAX_BYTES", 300)
    assert latest.stat().st_size < 300 < superseded.stat().st_size + latest.stat().st_size
    fresh = ledger.record(_entry("fp2", True, _ago(minutes=1)))
    assert sorted(tmp_path.iterdir()) == sorted([latest, fresh]), "the superseded receipt goes, the latest ones stay"
    assert ledger.active_fingerprints() == {"fp", "fp2"}


@pytest.mark.parametrize("cap", [ParityLedger.MAX_BYTES, 1])
def test_an_old_mtime_on_a_failure_never_revives_the_pass_before_it(tmp_path, monkeypatch, cap):
    monkeypatch.setattr(ParityLedger, "MAX_BYTES", cap)
    ledger = ParityLedger(tmp_path)
    passed = _entry("fp", True, _ago(hours=2))
    ledger.record(passed)
    failure = ledger.record(_entry("fp", False, _ago(hours=1)))
    ledger.record(passed)  # the older pass again, now with the newer mtime
    _set_mtime(failure, days=400)
    ledger.record(_entry("other", True, _ago(minutes=1)))
    assert failure.exists()
    assert ledger.active_fingerprints() == {"other"}


@pytest.mark.parametrize("cap", [ParityLedger.MAX_BYTES, 1])
def test_the_latest_receipt_never_expires(tmp_path, monkeypatch, cap):
    """A mode that passed long ago must not switch off because other modes were checked since."""
    monkeypatch.setattr(ParityLedger, "MAX_BYTES", cap)
    ledger = ParityLedger(tmp_path)
    for fp, passed in (("live", True), ("dead", False)):
        _set_mtime(ledger.record(_entry(fp, passed, _ago(days=400))), days=400)
    for i in range(5):
        ledger.record(_entry("busy", bool(i % 2), _ago(minutes=5 - i)))
    receipts, _ = ledger.load()
    assert {r["fingerprint"] for r in receipts} == {"live", "dead", "busy"}
    assert ledger.active_fingerprints() == {"live"}


def test_pruning_never_changes_which_fingerprints_are_active(tmp_path, monkeypatch):
    """Against a history that is never pruned, whatever the order, the mtimes and the cap."""
    monkeypatch.setattr(os, "fsync", lambda fd: None)  # 960 real ones take most of a minute on a busy disk
    rng, now = random.Random(323), datetime.now(UTC)
    for case in range(40):
        monkeypatch.setattr(ParityLedger, "MAX_BYTES", rng.choice([1, 300, 900, 1 << 20]))
        ledger, history = ParityLedger(tmp_path / str(case)), {}
        for step in range(12):
            fp, passed, age = rng.choice("abc"), rng.random() < 0.5, rng.randrange(80 * 24)
            path = ledger.record(_entry(fp, passed, (now - timedelta(hours=age)).isoformat(), note=str(step)))
            assert path.exists(), "record() returned a receipt it had already deleted"
            _set_mtime(path, hours=rng.randrange(-24, 80 * 24))
            history[fp] = max(history.get(fp, (-math.inf, False)), (-age, not passed))
            assert ledger.active_fingerprints() == {fp for fp, (_, failed) in history.items() if not failed}


def test_a_late_arriving_older_receipt_is_kept_but_does_not_decide(tmp_path, monkeypatch):
    monkeypatch.setattr(ParityLedger, "MAX_BYTES", 1)
    ledger = ParityLedger(tmp_path)
    ledger.record(_entry("fp", False, _ago(hours=1)))
    older = ledger.record(_entry("fp", True, _ago(days=90)))
    assert older.exists()
    assert ledger.active_fingerprints() == set()


@pytest.mark.parametrize("earlier,later", [
    ("2026-12-07T09:00:00+08:00", "2026-12-07T02:00:00+00:00"),
    ("2026-12-07T01:00:00Z", "2026-12-07T01:00:00.500000+00:00"),
    ("2026-12-07T01:00:00", "2026-12-06T22:00:00-05:00"),
    ("2026-12-07T01:00:00+00:00", "2026-12-07T01:00:00+00:00"),  # a tie goes to the failure
    ("t", "2026-12-07T01:00:00+00:00"),
    ("2026-12-07T01:00:00+00:00", "t"),  # an undated failure still blocks
])
def test_a_later_failure_wins_however_its_time_is_written(tmp_path, earlier, later):
    ledger = ParityLedger(tmp_path)
    for i in range(8):  # file names are hashes, so one try could pass by luck
        ledger.record(_entry(str(i), True, earlier))
        ledger.record(_entry(str(i), False, later))
    assert ledger.active_fingerprints() == set()


def test_recording_a_receipt_again_refreshes_and_repairs_it(tmp_path):
    ledger = ParityLedger(tmp_path)
    failure = _entry("fp", False, _ago(hours=1))
    path = ledger.record(failure)
    data = path.read_bytes()
    path.write_bytes(b"{}")
    _set_mtime(path, days=20)
    assert ledger.record(failure) == path
    assert path.read_bytes() == data
    assert time.time() - path.stat().st_mtime < 3600


def test_tampered_files_are_the_last_to_go(tmp_path, monkeypatch):
    ledger = ParityLedger(tmp_path)
    tampered = tmp_path / "edited.json"
    tampered.write_bytes(b"x" * 64)
    _set_mtime(tampered, days=400)
    superseded = ledger.record(_entry("fp", True, _ago(hours=2)))
    latest = ledger.record(_entry("fp", True, _ago(hours=1)))
    assert ledger.load()[1] == [tampered]
    monkeypatch.setattr(ParityLedger, "MAX_BYTES", latest.stat().st_size + 64)
    ledger.record(_entry("fp", True, _ago(minutes=30)))
    assert not superseded.exists() and tampered.exists()
    monkeypatch.setattr(ParityLedger, "MAX_BYTES", 1)
    ledger.record(_entry("fp", True, _ago(minutes=1)))
    assert not tampered.exists()


def test_two_writers_of_one_receipt_do_not_share_a_temporary_file(tmp_path, monkeypatch):
    ledger, receipt, replace = ParityLedger(tmp_path), _entry("fp", True, _ago(hours=1)), os.replace

    def second_writer_gets_in_first(temp, path):
        monkeypatch.setattr(os, "replace", replace)
        ledger.record(receipt)
        return replace(temp, path)

    monkeypatch.setattr(os, "replace", second_writer_gets_in_first)
    assert list(tmp_path.iterdir()) == [] and [ledger.record(receipt)] == list(tmp_path.iterdir())


def test_a_failed_write_leaves_nothing_behind(tmp_path, monkeypatch):
    def full(*_):
        raise OSError("no space left on device")

    monkeypatch.setattr(os, "replace", full)
    with pytest.raises(OSError, match="no space"):
        ParityLedger(tmp_path).record(_entry("fp", True, _ago(hours=1)))
    assert list(tmp_path.iterdir()) == []


def test_a_receipt_is_on_disk_before_the_ones_it_supersedes_are_deleted(tmp_path, monkeypatch):
    """A crash that kept the deletions but lost the new failure, or left it empty, would revive an older pass."""
    monkeypatch.setattr(ParityLedger, "MAX_BYTES", 1)
    ledger, steps = ParityLedger(tmp_path), []
    superseded = ledger.record(_entry("fp", True, _ago(hours=2)))
    fsync, replace, unlink = os.fsync, os.replace, Path.unlink

    def log_fsync(fd):
        info = os.fstat(fd)
        steps.append("sync directory" if stat.S_ISDIR(info.st_mode) else f"sync {info.st_size} bytes")
        fsync(fd)

    def log_replace(temp, path):
        steps.append("replace")
        replace(temp, path)

    def log_unlink(path, missing_ok=False):
        if path == superseded:
            steps.append("delete superseded")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(os, "fsync", log_fsync)
    monkeypatch.setattr(os, "replace", log_replace)
    monkeypatch.setattr(Path, "unlink", log_unlink)
    path = ledger.record(_entry("fp", False, _ago(hours=1)))
    assert steps == [f"sync {path.stat().st_size} bytes", "replace", "sync directory", "delete superseded"]


def test_a_leftover_copy_of_a_revoked_pass_is_never_read(tmp_path):
    """No index, backup or abandoned temporary file may bring back a fingerprint that has failed since."""
    ledger = ParityLedger(tmp_path)
    passed = ledger.record(_entry("fp", True, _ago(hours=2)))
    ledger.record(_entry("fp", False, _ago(hours=1)))
    for name in ("index.prev", "index.json", f"{passed.stem}.json.prev", f"{passed.stem}.0.tmp"):
        (tmp_path / name).write_bytes(passed.read_bytes())
    assert ledger.active_fingerprints() == set()
    ledger.record(_entry("other", True, _ago(minutes=1)))
    assert ledger.active_fingerprints() == {"other"}


def test_a_receipt_pruned_during_a_read_does_not_expose_the_pass_before_it(tmp_path, monkeypatch):
    """Another process replaces the failure with a newer one between our directory listing and our read."""
    ledger = ParityLedger(tmp_path)
    ledger.record(_entry("fp", True, _ago(hours=3)))
    failure = ledger.record(_entry("fp", False, _ago(hours=2)))
    read_bytes = Path.read_bytes

    def pruned_meanwhile(path):
        if path == failure and failure.exists():
            monkeypatch.setattr(Path, "read_bytes", read_bytes)
            ledger.record(_entry("fp", False, _ago(hours=1)))
            failure.unlink()
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", pruned_meanwhile)
    assert ledger.active_fingerprints() == set()
    assert not failure.exists()


def test_the_ledger_tolerates_a_receipt_pruned_mid_scan_and_gives_up_after_ten(tmp_path):
    """Another process pruning while the ledger scans is a race, not an error: retry. Ten failures in a
    row raise, rather than quietly skipping receipts."""
    import hashlib

    from hccomposer.parity import ParityLedger

    ledger = ParityLedger(tmp_path)
    body = json.dumps({"passed": True, "created_at": datetime.now(UTC).isoformat()}).encode()
    real = tmp_path / f"{hashlib.sha256(body).hexdigest()}.json"
    real.write_bytes(body)

    class _Ghost(type(real)):
        def read_bytes(self):
            raise FileNotFoundError(self)

    class _FlakyDir(type(real)):
        """The first scan lists a receipt that vanishes before it can be read; the second is clean."""

        def glob(self, pattern):
            self.calls += 1
            paths = list(super().glob(pattern))
            return [_Ghost(p) for p in paths + [self / "ghost.json"]] if self.calls == 1 else paths

    flaky = _FlakyDir(tmp_path)
    flaky.calls = 0
    ghost_ledger = ParityLedger.__new__(ParityLedger)
    ghost_ledger.directory = flaky
    receipts, sizes = ghost_ledger._read()
    assert flaky.calls == 2 and list(receipts) == [real] and sizes == {real: len(body)}

    class _Vanishing(type(real)):
        def glob(self, pattern):
            return [_Ghost(p) for p in super().glob(pattern)] or [_Ghost(tmp_path / "ghost.json")]

    empty = tmp_path / "nothing-here"
    empty.mkdir()
    gone_ledger = ParityLedger.__new__(ParityLedger)
    gone_ledger.directory = _Vanishing(empty)
    with pytest.raises(FileNotFoundError):
        gone_ledger._read()


def test_compare_prompt_refuses_an_empty_side():
    """An empty reference or candidate side is a harness bug: a named refusal, not an IndexError."""
    ref = _generation("hello", [2, 3])
    with pytest.raises(ValueError, match="at least one reference"):
        compare_prompt("p", [], [ref])
    with pytest.raises(ValueError, match="at least one candidate"):
        compare_prompt("p", [ref], [])
