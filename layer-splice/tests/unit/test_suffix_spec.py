"""Suffix speculation of the MLX worker: the same drafts as a plain reading of the method, only the target's tokens, and
fewer passes on recorded decodes.

numpy runs everywhere. The MLX half runs where MLX is installed; LS_REQUIRE_MLX=1 makes a missing MLX a failure.
"""

import importlib.util
import os
import random
import sys
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from layersplice import adapters, splice_cli, suffix_spec
from layersplice.suffix_spec import MAX_DRAFT, MAX_MATCH, SLOTS, Draft, ManagedSuffix, SuffixSpeculator, VerifyLength

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import suffix_replay

BACKENDS = [np]
if importlib.util.find_spec("mlx") or os.environ.get("LS_REQUIRE_MLX") == "1":
    import mlx.core as mx
    BACKENDS.append(mx)


@pytest.fixture(params=BACKENDS, ids=lambda xp: xp.__name__.partition(".")[0])
def xp(request):
    return request.param


# --- drafts -----------------------------------------------------------------


def matched(before, tail):
    """How many tokens at the end of two lists are the same."""
    n = 0
    while n < min(len(before), len(tail), MAX_MATCH) and before[-1 - n] == tail[-1 - n]:
        n += 1
    return n


@lru_cache(maxsize=None)
def key(tokens):
    return int(suffix_spec._hash(np, [np.array([t], np.uint32) for t in tokens[::-1]])[0])


def plain_draft(request, answers, buckets):
    """The method of the module, on lists: no arrays, no ring, every comparison written out."""
    own = max(((matched(request[:p], request), p) for p in range(1, len(request))), default=(0, 0))
    own_draft = Draft(request[own[1]:own[1] + MAX_DRAFT], False, own[0]) if own[0] else Draft([], False, 0)

    places = set()
    for width in (4, 2):
        if len(request) < width:
            continue
        wanted, kept = key(tuple(request[-width:])) % buckets, {}
        for number, answer in enumerate(answers):
            for j in range(width, len(answer)):
                if key(tuple(answer[j - width:j])) % buckets == wanted:
                    kept[number % SLOTS] = number, j       # the newest answer in a slot, and its last place
        places |= {(number, j) for number, j in kept.values() if matched(answers[number][:j], request) >= width}
    best = 0, 0, []
    for length in {matched(answers[number][:j], request) for number, j in places}:
        alive = [p for p in places if matched(answers[p[0]][:p[1]], request) >= length]
        started, votes, chain = len(alive), 0, []
        for d in range(MAX_DRAFT):
            alive = [(number, j) for number, j in alive if j + d < len(answers[number])]
            if not alive:
                break
            count = Counter(answers[number][j + d] for number, j in alive)
            newest = max(p for p in alive if count[answers[p[0]][p[1] + d]] == max(count.values()))
            chain.append(answers[newest[0]][newest[1] + d])
            votes += count[chain[-1]]
            alive = [(number, j) for number, j in alive if answers[number][j + d] == chain[-1]]
        best = max(best, (Fraction(votes, started), length, chain))
    return Draft(best[2], True, best[1]) if best[1] > own[0] else own_draft


def test_the_drafts_are_those_of_a_plain_reading_of_the_method(xp):
    rng = random.Random(388)
    sources = Counter()
    for vocab in (2, 5, 40):
        speculator, answers = SuffixSpeculator(xp, corpus_tokens=1 << 14), []
        buckets = speculator.index.shape[0] // (2 * SLOTS)
        phrases = [[rng.randrange(vocab) for _ in range(rng.randrange(3, 30))] for _ in range(6)]
        for _ in range(11):
            prompt = [rng.randrange(vocab) for _ in range(rng.randrange(1, 40))]
            request = [t for _ in range(4) for t in (*rng.choice(phrases), rng.randrange(vocab))]
            speculator.feed(prompt)
            text = list(prompt)
            for anchor in request:
                draft = speculator.draft(anchor)
                assert draft == plain_draft([*text, anchor], answers, buckets)
                sources[draft.corpus, draft.match > 0] += 1
                speculator.follow(anchor, [], xp.array(np.array([0], np.int32)), None)
                text.append(anchor)
            speculator.rewind(0xFFFFFFFF)
            answers.append(text[max(0, len(prompt) - 3):])
    assert min(sources[True, True], sources[False, True]) > 100      # both sources were compared


def test_an_overwritten_answer_is_not_drafted_from(xp):
    speculator = SuffixSpeculator(xp, corpus_tokens=1 << 14)
    speculator.ring = speculator.ring[:64]                           # room for two answers, with an index for many
    for start in (100, 200, 300, 400):
        speculator.feed([1])
        for t in range(start, start + 30):
            speculator.follow(t, [], xp.array(np.array([0], np.int32)), None)
        speculator.rewind(0xFFFFFFFF)
    speculator.feed([7])
    drafts = {}
    for start in (100, 200, 300, 400):
        speculator.feed([start + 9, start + 10, start + 11])
        drafts[start] = speculator.draft(start + 12)
    assert not drafts[100].tokens and not drafts[200].tokens
    assert drafts[300] == Draft(list(range(313, 321)), True, 4)
    assert drafts[400] == Draft(list(range(413, 421)), True, 4)


def test_a_million_tokens_are_kept_in_20_mib(xp):
    speculator = SuffixSpeculator(xp)
    assert speculator.ring.shape[0] == 1 << 20
    assert speculator.ring.nbytes + speculator.index.nbytes == 20 << 20     # vLLM: 36 MB


# --- the managed round --------------------------------------------------------


class Target:
    """Emits ``answer`` after ``prompt`` for as long as its KV holds that text, and 9999 after any other.

    At the places in ``ties`` two tokens are nearly even, and a pass of several rows picks the wrong one.
    """

    def __init__(self, xp, prompt, answer, ties=()):
        self.xp, self.text, self.kv, self.ties, self.flips = xp, [*prompt, *answer], [], set(ties), 0

    def forward(self, ids):
        out, margin = [], []
        for t in ids:
            self.kv.append(t)
            n = len(self.kv)
            known = n < len(self.text) and self.kv == self.text[:n]
            flip = known and n in self.ties and len(ids) > 1
            self.flips += flip
            out.append(self.text[n] if known and not flip else 9999)
            margin.append(0.1 if n in self.ties else 3.0)
        return self.xp.array(np.array([out], np.uint32)), self.xp.array(np.array([margin], np.float32))

    def trim(self, n):
        del self.kv[max(0, len(self.kv) - n):]


def decode(managed, target, prompt, tokens, k=MAX_DRAFT):
    """Like runManagedPipeline in driver.zig: the prompt, one round after another, then a reset."""
    target.forward(prompt)
    managed.feed(prompt)
    got, rounds, proposals = [target.text[len(prompt)]], 0, 0
    while len(got) < tokens:
        ceiling = min(k, tokens - len(got) - 1)
        new, (offered, accepted, rows, *_) = managed.round(got[-1], ceiling)
        assert accepted <= offered <= ceiling and rows == offered + 1 and len(new) == accepted + 1
        assert target.kv == target.text[:len(target.kv)], "a rejected row stayed in the KV"
        got += new
        rounds, proposals = rounds + 1, proposals + offered
    managed.rewind(0xFFFFFFFF)
    target.trim(0xFFFFFFFF)
    return got, rounds, proposals


def test_a_round_emits_only_the_target_s_tokens_and_leaves_its_kv_exact(xp):
    rng = random.Random(1)
    for length in (None, VerifyLength([10 + w for w in range(9)])):
        managed, passes, tokens = None, 0, 0
        for _ in range(12):
            prompt = [rng.randrange(6) for _ in range(rng.randrange(1, 30))]
            answer = [t for _ in range(12) for t in (*([1, 2, 3, 4, 5] * 2)[:rng.randrange(3, 9)], rng.randrange(6))]
            target = Target(xp, prompt, answer)
            if managed is None:
                managed = ManagedSuffix(xp, None, None, corpus_tokens=1 << 12)
                managed.length = length
            managed.forward, managed.trim = target.forward, target.trim
            got, rounds, _ = decode(managed, target, prompt, len(answer))
            assert got == answer
            passes, tokens = passes + rounds, tokens + len(answer) - 1
        assert passes < 0.9 * tokens


def test_a_near_tie_in_a_pass_of_several_rows_is_decoded_alone(xp):
    prompt, answer = [7, 8, 9], [1, 2, 3, 4, 5, 6] * 20
    flips = 0
    for step in (1, 2, 5, 7, 11):       # ties next to each other, and at every place of a draft
        for first in range(3, 3 + min(step, 7)):
            target = Target(xp, prompt, answer, ties=range(first, 123, step))
            managed = ManagedSuffix(xp, target.forward, target.trim, corpus_tokens=0)
            assert decode(managed, target, prompt, len(answer))[0] == answer
            flips += target.flips
    assert flips > 100


def test_an_answer_that_came_before_is_drafted_in_the_next_request(xp):
    answer = random.Random(2).sample(range(1000), 200)        # nothing repeats inside it
    managed = ManagedSuffix(xp, None, None, corpus_tokens=1 << 12)
    rounds = []
    for prompt in ([5000, 5001, 5002, 5003], [6000, 5001, 5002, 5003]):
        target = Target(xp, prompt, answer)
        managed.forward, managed.trim = target.forward, target.trim
        got, n, _ = decode(managed, target, prompt, len(answer))
        assert got == answer
        rounds.append(n)
    assert rounds == [199, 23]          # one token a round, then 9 a round: 199 = 22 * 9 + 1


def test_a_wire_commit_takes_the_draft_text_back_too(xp):
    prompt, answer = [1, 2], [10, 11, 12, 13, 10, 11, 12, 13, 10, 11, 12, 13]
    target = Target(xp, prompt, answer)
    managed = ManagedSuffix(xp, target.forward, target.trim, corpus_tokens=0)
    target.forward(prompt)
    managed.feed(prompt)
    got = [answer[0]]
    while len(got) < 9:
        got += managed.round(got[-1], 8 - len(got))[0]
    # The door goes back three tokens and asks again from there.
    target.trim(3)
    managed.rewind(3)
    assert managed.text.ids == target.kv == target.text[:len(target.kv)]
    got = got[:-3]
    while len(got) < len(answer):
        got += managed.round(got[-1], len(answer) - len(got) - 1)[0]
    assert got == answer


# --- how much to verify --------------------------------------------------------


def test_a_slow_outlier_in_the_startup_timing_does_not_stay():
    """Width 2 took 27 ms once on the runner, between 15 ms for width 1 and 14.6 ms for width 3."""
    now, slow = [0.0], {2: 27, 5: 25}

    def forward(ids):
        now[0] += slow.get(len(ids), 14 + len(ids)) / 1000
        return np.zeros(len(ids), np.int32), np.ones(len(ids))
    managed = ManagedSuffix(np, forward, lambda n: None, corpus_tokens=0, clock=lambda: now[0])
    managed.calibrate()
    assert [round(us / 1000) for us in managed.length.pass_us] == [15, 17, 17, 18, 20, 20, 21, 22, 23]


@pytest.mark.parametrize("acceptance, exact, stock", [(0.95, 7, 7), (0.5, 1, 2), (0.1, 0, 0)])
def test_the_verified_length_follows_acceptance_and_the_measured_cost(acceptance, exact, stock):
    """RTX 3090: another row costs 3.0 ms on the exact kernels and 1.0 ms on the stock ones, a plain step 8.1 ms."""
    draft = Draft(list(range(8)), True, 5)
    for table, expected in (("exact kernels", exact), ("stock kernels", stock)):
        length = VerifyLength(suffix_replay.pass_us(table))
        length.seen = {(True, 5, i): [int(1000 * acceptance), 1000] for i in range(8)}
        assert length.pick(draft, 8) == expected


def test_a_draft_that_never_pays_is_tried_again_now_and_then():
    length, draft = VerifyLength([10, 14, 18]), Draft([1, 2], False, 3)
    offered = []
    for _ in range(200):
        assert length.pick(Draft([], False, 0), 8) == length.pick(draft, 0) == 0     # rounds in between do not matter
        offered.append(length.pick(draft, 8))
        length.observe(draft, 0, min(1, offered[-1]))
    assert 0 < sum(offered[20:]) < 10
    for _ in range(300):                # the text starts to repeat
        offered.append(length.pick(draft, 8))
        length.observe(draft, offered[-1], offered[-1])
    assert offered[-1] == 2


# --- recorded decodes ------------------------------------------------------------


def test_recorded_decodes_need_fewer_passes_and_adaptive_length_does_not_lose():
    """Real answers and measured pass times: receipts/2026-12-17-rtx3090-verify-cost-w8 and three managed panels."""
    for what, answers in suffix_replay.sequences().items():
        for table in suffix_replay.COSTS:
            arms = suffix_replay.arms(answers, suffix_replay.pass_us(table))
            for name, r in arms.items():
                print(what, table, name, round(r["tokens_per_round"], 2), round(r["speedup"], 3))
            ngram, _, own, whole, adaptive, whole_served, adaptive_served = arms.values()
            assert whole["tokens_per_round"] > ngram["tokens_per_round"]
            assert whole["tokens_per_round"] >= own["tokens_per_round"]
            assert adaptive["speedup"] > max(ngram["speedup"], whole["speedup"], 1)
            assert adaptive_served["speedup"] > whole_served["speedup"]


# --- serve ------------------------------------------------------------------------


def test_serve_offers_the_drafter_on_the_engines_that_run_its_worker():
    mlx = {engine for engine, spec in adapters.SPECS.items() if spec.get("worker") == adapters.MLX_WORKER}
    assert set(splice_cli.SUFFIX_TARGETS) == mlx
    args = splice_cli.argparse.Namespace(draft_spec="suffix", draft_model="")
    assert splice_cli.managed_flags(args) == ["--draft-spec", "suffix"]
    args = splice_cli.argparse.Namespace(draft_spec="suffix", draft_corpus_tokens=0, draft_length="full")
    assert splice_cli.managed_flags(args) == ["--draft-spec", "suffix", "--draft-corpus-tokens", "0",
                                              "--draft-length", "full"]
    with pytest.raises(SystemExit):
        splice_cli.main(["serve", "--model", "m", "--draft-spec", "suffix", "--draft-model", "d.gguf"])
