# SPDX-License-Identifier: Apache-2.0
"""Speculation without a draft model, for a worker that holds the whole target.

The text that a request just produced has often been produced before: earlier in the same request, or in the answer to
another one. The words that followed it then are a good draft now. This is suffix decoding (arXiv:2411.04975), after
the GPU version in vLLM (vllm-project/vllm#60339), for the single stream of a LayerSplice worker:

* ``SuffixSpeculator`` finds the longest earlier match of the last tokens, up to MAX_MATCH. It searches the request
  itself and a ring of finished answers. Two hash tables over the ring, on the last 4 and the last 2 tokens, give the
  places to look at. Each place is then compared token by token, so a hash collision or an overwritten answer costs a
  slot and never a wrong match. When several answers match, the most frequent next token wins.
* ``VerifyLength`` decides how much of a draft to verify. Each extra row costs time and is wasted when an earlier one
  is rejected. It weighs the acceptance seen for drafts like this one against the time a pass of that width takes here.
* ``ManagedSuffix`` runs the MANAGED round of ABI.md with the two.

The arrays live where ``xp`` puts them: on the device with mlx.core, on the host with numpy. The next search is part
of the evaluation that produces the target's tokens, so a round still waits for the device once. A draft only chooses
which rows are verified. Every token that is emitted is the target's own argmax.

A pass of several rows can round differently from the pass of one row that plain decode makes. That matters where two
tokens are nearly tied, so a row of such a pass whose margin is below TIE is not used. Its place is decoded again alone.
The KV keeps the rounding of the wider passes, so a near-tie can still fall the other way than in plain decode.

At the defaults the ring and its tables hold 1M tokens in 20 MiB. vLLM needs 36 MB for the same: its entries carry the
number of the answer, and here the distance to the write position gives the age.
"""

from __future__ import annotations

import time
from typing import NamedTuple

import numpy as np

MAX_DRAFT = 8             # tokens proposed per round
MAX_MATCH = 24            # longest match looked for
CORPUS_TOKENS = 1 << 20   # finished answers kept, oldest overwritten first
KEYS = (4, 2)             # tokens hashed by each table
SLOTS = 8                 # answers kept per bucket, the newest place in each
PROMPT_CONTEXT = 3        # prompt tokens kept before an answer, so that its first tokens can be found
EMPTY = -2                # no token; the ring uses -1 between answers, so the two never match
TIE = 0.5                 # logits between the best two tokens; the tie guard of ls_bench.py uses the same
_MUL = 0x9E3779B1


class Draft(NamedTuple):
    tokens: list[int]
    corpus: bool          # from a finished answer, not from the request itself
    match: int            # tokens that matched before the first proposal


NO_DRAFT = Draft([], False, 0)


def _hash(xp, newest_first):
    """uint32 hash of the tokens before each place. ``newest_first[d]`` holds the ones d places back."""
    mul, h = xp.array(np.array([_MUL], dtype=np.uint32)), newest_first[0] * 0
    for tokens in newest_first:
        h = (h ^ tokens) * mul
    return h ^ (h >> 15)


def _search(xp, text, length, ring=None, index=None):
    """Everything ``vote`` needs, as one int32 vector.

    The request holds ``length`` tokens. Token i is at ``text[MAX_MATCH + i]``, so row p of the windows is the
    MAX_MATCH tokens before token p. Cells past ``length`` may hold anything.
    """
    size, back, ahead = text.shape[0] - MAX_MATCH, xp.arange(MAX_MATCH), xp.arange(MAX_DRAFT)
    windows = (np.lib.stride_tricks.sliding_window_view(text, MAX_MATCH)[:size] if xp is np else
               xp.as_strided(text, (size, MAX_MATCH), (1, 1)))
    tail = text[length + back]
    # run[p] counts the leading matches of the reversed window: the first
    # mismatch position (MAX_MATCH on an all-match row). argmax on the
    # complement replaces the int32 cast + cumprod + sum -- one bool reduce
    # instead of three passes, 1.4-10x on the numpy backend (the MLX
    # graph shrinks the same way).
    eq_rev = (windows == tail)[:, ::-1]
    run = xp.where(eq_rev.all(axis=1), MAX_MATCH, (~eq_rev).argmax(axis=1)).astype(xp.int32)
    place = xp.arange(size)
    # The longest match, and of those the latest.
    best = xp.argmax(xp.where(place < length, run * size + place, -1)).astype(xp.int32)
    follow = best + ahead
    found = [run[best].reshape(1),
             xp.where(follow < length, text[MAX_MATCH + xp.minimum(follow, size - 1)], -1)]
    if ring is not None:
        buckets = index.shape[0] // (len(KEYS) * SLOTS)
        newest_first = [tail[MAX_MATCH - 1 - d:MAX_MATCH - d].astype(xp.uint32) for d in range(max(KEYS))]
        place = index[xp.concatenate([
            ((_hash(xp, newest_first[:width]) & (buckets - 1)).astype(xp.int32) + table * buckets) * SLOTS
            + xp.arange(SLOTS) for table, width in enumerate(KEYS)])]
        before, after = place[:, None] - 1 - back, place[:, None] + ahead
        same = (before >= 0) & (ring[xp.maximum(before, 0)] == tail[::-1])
        last = ring.shape[0] - 1
        found += [place, xp.cumprod(same.astype(xp.int32), axis=1).sum(axis=1),
                  xp.where((place[:, None] >= 0) & (after <= last), ring[xp.clip(after, 0, last)], -1).reshape(-1)]
    return xp.concatenate([part.astype(xp.int32) for part in found])


def _until_gap(tokens):
    """The tokens before the first missing one, as a list."""
    tokens = tokens.tolist()
    return next((tokens[:i] for i, t in enumerate(tokens) if t < 0), tokens)


def _poll(places):
    """The best draft of the corpus from ``(age, match length, next tokens)`` of each place.

    For each match length, the places that match at least that much vote on one token after another, and only those
    that agree vote on the next. The most frequent token wins, the newest place on a tie. A chain scores the votes it
    got per place that started, and the longer match wins a tie.

    Semantics are the original's, verbatim -- thresholds ascending (so the
    longest match gets the last word on score ties via ``>=``), each
    threshold's voter set recomputed from ``places`` (a place whose chain
    died at a longer threshold revives with its full chain at a shorter
    one). The vote loop itself drops the Counter construction and the
    min-over-generator for a plain dict count and an inline scan, which is
    where 2000-round ABBA shows ~1.7x on this path (per decode round).
    """
    best, votes, voters = Draft([], True, 0), 0, 1
    for match in sorted({p[1] for p in places}):
        alive = [p for p in places if p[1] >= match]
        started, got, chain = len(alive), 0, []
        for d in range(MAX_DRAFT):
            alive = [p for p in alive if len(p[2]) > d]
            if not alive:
                break
            counts = {}
            for p in alive:
                t = p[2][d]
                counts[t] = counts.get(t, 0) + 1
            top = max(counts.values())
            token = newest = None
            for p in alive:
                if counts[p[2][d]] == top and (newest is None or p[0] < newest):
                    token, newest = p[2][d], p[0]
            alive = [p for p in alive if p[2][d] == token]
            chain.append(token)
            got += top
        if got * voters >= votes * started:
            best, votes, voters = Draft(chain, True, match), got, started
    return best


class SuffixSpeculator:
    """The tokens of this request and of the finished ones, and what followed the last ones before."""

    def __init__(self, xp, corpus_tokens: int = CORPUS_TOKENS):
        self.xp = xp
        self.ids: list[int] = []      # what the target's KV holds
        self.answer = None            # where the answer starts in ids, once the first round has run
        self.text = self._blank(1024)
        self.ring = self.index = None
        self.head = self.answers = 0
        if corpus_tokens:
            buckets = 16
            while buckets < corpus_tokens // 4:
                buckets *= 2
            self.ring = xp.full((corpus_tokens,), -1, dtype=xp.int32)
            self.index = xp.full((len(KEYS) * buckets * SLOTS,), -1, dtype=xp.int32)

        def search(*arrays):
            return _search(xp, *arrays)
        self._compiled = xp.compile(search) if hasattr(xp, "compile") else search

    def _blank(self, tokens):
        return self.xp.full((MAX_MATCH + tokens,), EMPTY, dtype=self.xp.int32)

    def _array(self, tokens):
        return self.xp.array(np.asarray(tokens, dtype=np.int32))

    def _write(self, at, tokens):
        """Put an array of tokens at place ``at`` of the request. The search needs a full window behind the last."""
        need, size = at + tokens.shape[0] + MAX_DRAFT, self.text.shape[0] - MAX_MATCH
        if need > size:
            while size < need:
                size *= 2
            text = self._blank(size)
            text[:self.text.shape[0]] = self.text
            self.text = text
        self.text[MAX_MATCH + at:MAX_MATCH + at + tokens.shape[0]] = tokens

    def _find(self, length):
        corpus = (self.ring, self.index) if self.answers else ()
        return self._compiled(self.text, length, *corpus)

    def warm(self):
        """Build the search now: the first one takes seconds on Metal."""
        for corpus in ((), (self.ring, self.index)) if self.ring is not None else ((),):
            np.asarray(self._compiled(self.text, self.xp.array(1), *corpus))

    def feed(self, tokens):
        """The target decoded these: a part of the prompt, or a plain step."""
        tokens = [int(t) for t in tokens]
        self._write(len(self.ids), self._array(tokens))
        self.ids += tokens

    def draft(self, anchor: int) -> Draft:
        """What may follow ``anchor``, the last token of the request. The target has not decoded it yet."""
        self._write(len(self.ids), self._array([anchor]))
        return self.vote(np.asarray(self._find(self.xp.array(len(self.ids) + 1))))

    def follow(self, anchor: int, proposals, top, margin) -> tuple[list[int], Draft, int, bool]:
        """Take ``top``, the target's argmax after ``anchor`` and after each proposal, and its ``margin`` over the next.

        Returns the tokens that are now certain, the draft for the round after, how many proposals held, and whether the
        row after those was clear. When it was a near-tie its token is left out, and there is no draft: the place has to
        be decoded alone. One evaluation gives all of it.
        """
        xp, n, at = self.xp, len(proposals), len(self.ids) + 1
        if self.answer is None:
            self.answer = len(self.ids)
        top, clear = top.reshape(-1).astype(xp.int32), xp.ones((1,), dtype=xp.int32)
        held = xp.zeros((1,), dtype=xp.int32)
        if n:
            clear = (margin.reshape(-1) >= TIE).astype(xp.int32)
            held = xp.cumprod((top[:n] == self._array(proposals)).astype(xp.int32) * clear[:n]).sum().reshape(1)
        self._write(at, top)
        out = np.asarray(xp.concatenate([held.astype(xp.int32), clear[held], top, self._find(at + 1 + held[0])]))
        held, clear = int(out[0]), bool(out[1])
        tokens = out[2:2 + held + clear].tolist()
        if tokens:
            self.ids += [anchor, *tokens[:-1]]
        return tokens, self.vote(out[3 + n:]) if clear else NO_DRAFT, held, clear

    def vote(self, found) -> Draft:
        own = Draft(_until_gap(found[1:1 + MAX_DRAFT]), False, int(found[0]))
        if not own.match:
            own = NO_DRAFT
        rest, count = found[1 + MAX_DRAFT:], len(KEYS) * SLOTS
        if not rest.size:
            return own
        place, match, following = rest[:count], rest[count:2 * count], rest[2 * count:].reshape(count, MAX_DRAFT)
        places = {}
        for i in range(count):
            if match[i] >= KEYS[i // SLOTS] and following[i][0] >= 0:
                age = (self.head - 1 - int(place[i])) % self.ring.shape[0]
                places[age] = age, int(match[i]), _until_gap(following[i])
        corpus = _poll(list(places.values()))
        return corpus if corpus.match > own.match else own

    def rewind(self, n: int):
        """The target dropped its last ``n`` rows. Dropping the start of an answer ends the request."""
        keep = max(0, len(self.ids) - n)
        if self.answer is not None and keep <= self.answer:
            self._remember(self.ids[max(0, self.answer - PROMPT_CONTEXT):])
            self.answer = None
        del self.ids[keep:]

    def _remember(self, tokens):
        """Append one finished answer to the ring and index each of its places."""
        if self.ring is None:
            return
        size = self.ring.shape[0]
        tokens = np.asarray(tokens[-(size - 1):], dtype=np.int32)
        n = len(tokens)
        if self.head + n + 1 > size:
            if self.head < size:
                self.ring[self.head:] = -1   # no answer crosses the end, and what is left there is the oldest
            self.head = 0
        self.ring[self.head:self.head + n + 1] = self._array([*tokens, -1])
        buckets = self.index.shape[0] // (len(KEYS) * SLOTS)
        cells, places = [], []
        for table, width in enumerate(KEYS):
            if n <= width:
                continue
            # Place j comes after tokens[j - width:j]. A bucket that comes up again keeps the last place.
            columns = [tokens[width - 1 - d:n - 1 - d].astype(np.uint32) for d in range(width)]
            bucket = _hash(np, columns) & (buckets - 1)
            unique, last = np.unique(bucket[::-1], return_index=True)
            cells.append((table * buckets + unique.astype(np.int64)) * SLOTS + self.answers % SLOTS)
            places.append(self.head + n - 1 - last)
        if cells:
            self.index[self._array(np.concatenate(cells))] = self._array(np.concatenate(places))
        self.head += n + 1
        self.answers += 1
        if hasattr(self.xp, "eval"):
            self.xp.eval(self.ring, self.index)


class VerifyLength:
    """How much of a draft to verify: the length that is expected to give the most tokens per microsecond."""

    HALVE_EVERY = 1024    # rounds after which old acceptance counts half
    TRY_AFTER = 32        # drafts passed over in a row before one proposal is tried again

    def __init__(self, pass_us):
        """``pass_us[w - 1]`` is the time of a pass of w rows on this host."""
        self.pass_us = list(pass_us)
        self.drift = 0.0      # a longer context makes every width slower by about the same time
        self.seen: dict[tuple, list[int]] = {}
        self.rounds = self.passed = 0

    @staticmethod
    def _kind(draft: Draft):
        """Drafts that are accepted alike: same source and about the same match."""
        m = draft.match
        return draft.corpus, m if m <= 6 else 10 if m <= 10 else 20 if m <= 20 else MAX_MATCH

    def _cost(self, rows):
        return self.pass_us[rows - 1] + max(self.drift, -self.pass_us[0] / 2)

    def pick(self, draft: Draft, limit: int) -> int:
        limit = min(limit, len(draft.tokens), len(self.pass_us) - 1)
        best, rate, expected, alive, likely = 0, 1 / self._cost(1), 1.0, 1.0, 0.5
        for i in range(limit):
            accepted, tried = self.seen.get((*self._kind(draft), i), (0, 0))
            # A place that was rarely tried is judged by the one before it. With a fixed guess, a draft that always
            # holds could stay at the length it was first cut to.
            likely = (accepted + 2 * likely) / (tried + 2)
            alive *= likely
            expected += alive
            if expected / self._cost(i + 2) > rate:
                best, rate = i + 1, expected / self._cost(i + 2)
        if limit:        # a round without a draft, or one the driver wants plain, says nothing
            self.passed = 0 if best else self.passed + 1
        if self.passed > self.TRY_AFTER:
            self.passed, best = 0, 1
        return best

    def timed(self, rows: int, us: float):
        """A pass of ``rows`` took ``us``."""
        self.drift += 0.1 * (us - self.pass_us[rows - 1] - self.drift)

    def observe(self, draft: Draft, held: int, tried: int):
        """The first ``held`` of ``tried`` proposals held. The ones after a rejected one were not tried."""
        for i in range(tried):
            count = self.seen.setdefault((*self._kind(draft), i), [0, 0])
            count[0] += i < held
            count[1] += 1
        self.rounds += 1
        if self.rounds % self.HALVE_EVERY == 0:
            self.seen = {kind: [a // 2, t // 2] for kind, (a, t) in self.seen.items()}


class ManagedSuffix:
    """The MANAGED round of ABI.md: draft, verify and commit in the worker, for one reply.

    ``forward(ids)`` decodes ``ids`` on the target and returns its argmax after each of them, and the margin of that
    logit over the next best. Neither need be evaluated. ``trim(n)`` drops the last n rows of the target's KV.
    """

    def __init__(self, xp, forward, trim, corpus_tokens: int = CORPUS_TOKENS, clock=time.perf_counter):
        self.text = SuffixSpeculator(xp, corpus_tokens)
        self.forward, self.trim, self.clock = forward, trim, clock
        self.length: VerifyLength | None = None
        self.held: tuple[int, Draft] | None = None    # the next anchor and its draft

    def calibrate(self, prompt: int = 64):
        """Time a pass of each width on this host. Without this, every round verifies the whole draft."""
        def run(rows):
            began = self.clock()
            top, margin = self.forward([1] * rows)
            np.asarray(top)
            if rows > 1:
                np.asarray(margin)       # a pass of one row does not use it
            return (self.clock() - began) * 1e6
        run(prompt)
        pass_us = []
        for rows in range(1, MAX_DRAFT + 2):
            fastest = float("inf")       # other work on the host only ever makes a pass slower
            for _ in range(6):
                fastest = min(fastest, run(rows))
                self.trim(rows)
            pass_us.append(fastest)
        self.trim(prompt)
        # A pass costs no more than a wider one, so a wider one that was faster corrects it.
        self.length = VerifyLength([min(pass_us[w:]) for w in range(len(pass_us))])

    def feed(self, tokens):
        self.held = None
        self.text.feed(tokens)

    def rewind(self, n: int):
        self.held = None
        self.text.rewind(n)

    def round(self, anchor: int, k: int) -> tuple[list[int], list[int]]:
        """(tokens, counters) of one round with at most ``k`` proposals, in the order of ABI.md."""
        began = self.clock()
        draft = self.held[1] if self.held and self.held[0] == anchor else self.text.draft(anchor)
        n = self.length.pick(draft, k) if self.length else min(k, len(draft.tokens))
        proposals = draft.tokens[:n]
        drafted = self.clock()
        tokens, following, held, clear = self.text.follow(anchor, proposals, *self.forward([anchor, *proposals]))
        if self.length:
            self.length.timed(n + 1, (self.clock() - drafted) * 1e6)
            self.length.observe(draft, held, min(held + clear, n))
        drop = n + 1 - len(tokens)
        if not tokens:       # a near-tie right after the anchor
            self.trim(n + 1)
            drop = 0
            tokens, following, *_ = self.text.follow(anchor, [], *self.forward([anchor]))
        verified = self.clock()
        if drop:
            self.trim(drop)
        self.held = tokens[-1], following
        return tokens, [n, len(tokens) - 1, n + 1, round((drafted - began) * 1e6), round((verified - drafted) * 1e6),
                        round((self.clock() - verified) * 1e6)]
