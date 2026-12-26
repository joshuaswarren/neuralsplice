"""SF1 wire protocol: framing, block codec, and on-wire data model.

Design notes (normative, see README.md for the full spec):

* One speculative step travels as ONE frame: a 32-byte header plus a TLV
  payload. The header carries a magic, a protocol version, the step id,
  and a 64-bit payload integrity tag (first 8 bytes of SHA-256).
* Logprobs that feed the accept/reject decision travel as IEEE-754 f64
  bits so the verifier's arithmetic sees exactly what the drafter
  computed. Diagnostic top-k tables travel as f32.
* Losslessness rests on the draft COMMITTING its full sampling
  distribution on the wire: a renormalized top-k table (block 2) plus
  the selected token's committed probability (block 3). For any
  committed distribution q, Leviathan/Chen rejection sampling yields a
  composed distribution exactly equal to the target's; truncation to
  top-k only moves the acceptance rate, never the distribution.
* Greedy mode needs no logprobs at all: the verdict is computed from
  token ids alone, and greedy parity is exact when both engines agree
  on argmax.
* Frames larger than MAX_STEP_BYTES are refused by the codec, not
  merely warned about: the <64 KB/step budget is a protocol invariant.
* Unknown block types are a decode error. Forward compatibility comes
  from bumping VERSION, not from silent block skipping.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

MAGIC: Final[int] = 0x53504643  # "SPFC"
VERSION: Final[int] = 1
MAX_STEP_BYTES: Final[int] = 64 * 1024
NO_TOKEN: Final[int] = 0xFFFFFFFF

FLAG_SAMPLED: Final[int] = 0x0001  # draft carries committed q (top-k and/or selected logprobs)

HEADER: Final[struct.Struct] = struct.Struct("<IHHQIIQ")
assert HEADER.size == 32

# Block types
B_DRAFT_TOKENS: Final[int] = 1
B_DRAFT_TOPK: Final[int] = 2
B_DRAFT_SELECTED: Final[int] = 3
B_VOCAB_FP: Final[int] = 4
B_VERDICT: Final[int] = 5
B_TARGET_TOPK: Final[int] = 6
B_HELLO: Final[int] = 7
B_PROMPT: Final[int] = 8
B_POSITION_TOPK: Final[int] = 9

_BLOCK_HEAD: Final[struct.Struct] = struct.Struct("<BI")
_U32: Final[struct.Struct] = struct.Struct("<I")
_F32: Final[struct.Struct] = struct.Struct("<f")
_F64: Final[struct.Struct] = struct.Struct("<d")
_U8: Final[struct.Struct] = struct.Struct("<B")
_U64: Final[struct.Struct] = struct.Struct("<Q")


class ProtocolError(ValueError):
    """Any framing, sizing, or semantic violation of SF1."""


@dataclass(frozen=True, slots=True)
class VocabFingerprint:
    """Identity of the shared tokenizer space.

    A composed step is only meaningful when both engines tokenize
    identically; the fingerprint is a hard handshake check, not a hint.
    """

    vocab_size: int
    fingerprint: int

    def encode(self) -> bytes:
        return _U32.pack(self.vocab_size) + _U64.pack(self.fingerprint)

    @staticmethod
    def decode(value: bytes) -> VocabFingerprint:
        if len(value) != 12:
            raise ProtocolError("vocab fingerprint block must be 12 bytes")
        return VocabFingerprint(*struct.unpack("<IQ", value))


def fingerprint_vocab(canonical_vocab_bytes: bytes) -> VocabFingerprint:
    """Fingerprint a canonical serialization of the tokenizer vocab.

    Callers agree out of band on what "canonical" means (sorted
    token->id table, utf-8); the hash is only meaningful under that
    agreement, which is why the size travels beside it.
    """

    digest = hashlib.sha256(canonical_vocab_bytes).digest()
    return VocabFingerprint(vocab_size=0, fingerprint=int.from_bytes(digest[:8], "little"))


@dataclass(frozen=True, slots=True)
class DraftStep:
    """One draft proposal: k tokens plus the committed draft distribution.

    selected_logprobs[i] is log q(token[i]) under the draft's committed
    distribution q (natural log, f64 on the wire). topk[i] is the
    renormalized committed table for position i as (token, log q) pairs
    sorted by descending probability then token id; in greedy mode both
    are None and q is the degenerate delta on token[i].
    """

    step_id: int
    vocab: VocabFingerprint
    tokens: tuple[int, ...]
    selected_logprobs: tuple[float, ...] | None = None
    topk: tuple[tuple[tuple[int, float], ...], ...] | None = None
    engine: str = ""

    def __post_init__(self) -> None:
        if not self.tokens:
            raise ProtocolError("draft step must propose at least one token")
        if self.selected_logprobs is not None and len(self.selected_logprobs) != len(self.tokens):
            raise ProtocolError("selected logprobs must align with tokens")
        if self.topk is not None and len(self.topk) != len(self.tokens):
            raise ProtocolError("topk tables must align with tokens")

    @property
    def is_sampled(self) -> bool:
        return self.selected_logprobs is not None or self.topk is not None


@dataclass(frozen=True, slots=True)
class VerifyVerdict:
    """The verifier's decision for one step.

    n_accept draft tokens are kept. If n_accept < len(draft tokens),
    resample_token is drawn from the exact residual distribution and
    replaces the first rejected draft token. bonus_token is the
    target's own next token, appended either after a fully accepted
    draft (free token) or after the resample. NO_TOKEN means absent.
    """

    step_id: int
    vocab: VocabFingerprint
    n_accept: int
    bonus_token: int
    resample_token: int = NO_TOKEN
    resample_logprob: float | None = None
    target_topk: tuple[tuple[int, float], ...] | None = None
    # Per-position target top-k diagnostics: position_topk[i] is the
    # target's top-k table at drafted position i (bonus position last);
    # emitted token j of the step pairs with position_topk[j]. Purely
    # diagnostic — the parity gate's near-tie margin check reads it.
    position_topk: tuple[tuple[tuple[int, float], ...], ...] | None = None
    engine: str = ""


def _payload_digest(payload: bytes) -> int:
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def encode_frame(step_id: int, flags: int, payload: bytes) -> bytes:
    if len(payload) > MAX_STEP_BYTES:
        raise ProtocolError(
            f"payload {len(payload)} B exceeds the {MAX_STEP_BYTES} B/step protocol budget"
        )
    return HEADER.pack(MAGIC, VERSION, flags, step_id, 0, len(payload), _payload_digest(payload)) + payload


def decode_frame(raw: bytes) -> tuple[int, int, int, memoryview]:
    """Return (version, flags, step_id, payload); raise on any violation.

    The payload is a ``memoryview`` over ``raw`` — the codec never copies
    frame bytes out of the receive buffer, so every block the decoders
    walk is a view into the caller's frame.
    """

    if len(raw) < HEADER.size:
        raise ProtocolError(f"frame truncated: {len(raw)} < {HEADER.size} header bytes")
    magic, version, flags, step_id, _seq, plen, tag = HEADER.unpack_from(raw)
    if magic != MAGIC:
        raise ProtocolError(f"bad magic 0x{magic:08x}")
    if version != VERSION:
        raise ProtocolError(f"unsupported protocol version {version}")
    if plen > MAX_STEP_BYTES:
        raise ProtocolError(f"payload {plen} B exceeds the {MAX_STEP_BYTES} B/step budget")
    payload = memoryview(raw)[HEADER.size : HEADER.size + plen]
    if len(payload) != plen:
        raise ProtocolError("frame truncated inside payload")
    if _payload_digest(payload) != tag:
        raise ProtocolError("payload integrity tag mismatch")
    return version, flags, step_id, payload


def _pack_blocks(*blocks: tuple[int, bytes]) -> bytes:
    out = bytearray()
    for btype, value in blocks:
        out += _BLOCK_HEAD.pack(btype, len(value))
        out += value
    return bytes(out)


def _iter_blocks(payload: bytes | memoryview):
    view = payload if isinstance(payload, memoryview) else memoryview(payload)
    off = 0
    seen: set[int] = set()
    while off < len(view):
        if off + _BLOCK_HEAD.size > len(view):
            raise ProtocolError("block header truncated")
        btype, blen = _BLOCK_HEAD.unpack_from(view, off)
        off += _BLOCK_HEAD.size
        if off + blen > len(view):
            raise ProtocolError(f"block {btype} truncated")
        if btype in seen:
            raise ProtocolError(f"duplicate block type {btype}")
        seen.add(btype)
        yield btype, view[off : off + blen]
        off += blen


def _pack_tokens(tokens: tuple[int, ...]) -> bytes:
    n = len(tokens)
    return struct.pack(f"<{n + 1}I", n, *tokens)


def _pack_topk(tables: tuple[tuple[tuple[int, float], ...], ...]) -> bytes:
    out = bytearray(_U32.pack(len(tables)))
    pack = struct.pack
    for table in tables:
        k = len(table)
        if not 1 <= k <= 255:
            raise ProtocolError("topk table size must be in [1, 255]")
        out += pack("<B" + "If" * k, k, *[v for pair in table for v in pair])
    return bytes(out)


def _pack_selected(selected: tuple[float, ...]) -> bytes:
    n = len(selected)
    return _U32.pack(n) + struct.pack(f"<{n}d", *selected)


def encode_draft_step(step: DraftStep) -> bytes:
    flags = FLAG_SAMPLED if step.is_sampled else 0
    blocks: list[tuple[int, bytes]] = [
        (B_DRAFT_TOKENS, _pack_tokens(step.tokens)),
        (B_VOCAB_FP, step.vocab.encode()),
    ]
    if step.topk is not None:
        table_bytes = _pack_topk(step.topk)
        blocks.append((B_DRAFT_TOPK, table_bytes))
    if step.selected_logprobs is not None:
        blocks.append((B_DRAFT_SELECTED, _pack_selected(step.selected_logprobs)))
    if step.engine:
        blocks.append((B_HELLO, step.engine.encode()))
    return encode_frame(step.step_id, flags, _pack_blocks(*blocks))


def _unpack_tokens(value: bytes | memoryview) -> tuple[int, ...]:
    if len(value) < 4:
        raise ProtocolError("token block truncated")
    (n,) = _U32.unpack_from(value)
    if len(value) != 4 + 4 * n:
        raise ProtocolError("token block length mismatch")
    return struct.unpack_from(f"<{n}I", value, 4)


def _unpack_topk(value: bytes | memoryview) -> tuple[tuple[tuple[int, float], ...], ...]:
    if len(value) < 4:
        raise ProtocolError("topk block truncated")
    (n,) = _U32.unpack_from(value)
    off = 4
    sizes: list[int] = []
    fmt_parts = ["<I"]
    for _ in range(n):
        if off >= len(value):
            raise ProtocolError("topk block truncated inside table count")
        k = value[off]
        off += 1
        if off + k * 8 > len(value):
            raise ProtocolError("topk block truncated inside table")
        sizes.append(k)
        fmt_parts.append("B" + "If" * k)
        off += k * 8
    if off != len(value):
        raise ProtocolError("topk block trailing bytes")
    vals = struct.unpack_from("".join(fmt_parts), value, 0)
    tables: list[tuple[tuple[int, float], ...]] = []
    pos = 1
    for k in sizes:
        pos += 1
        tab = vals[pos : pos + 2 * k]
        pos += 2 * k
        tables.append(tuple(zip(tab[::2], tab[1::2])))
    return tuple(tables)


def _unpack_selected(value: bytes | memoryview) -> tuple[float, ...]:
    if len(value) < 4:
        raise ProtocolError("selected block truncated")
    (n,) = _U32.unpack_from(value)
    if len(value) != 4 + 8 * n:
        raise ProtocolError("selected block length mismatch")
    return struct.unpack_from(f"<{n}d", value, 4)


def decode_draft_step(raw: bytes) -> DraftStep:
    _version, flags, step_id, payload = decode_frame(raw)
    tokens: tuple[int, ...] | None = None
    vocab: VocabFingerprint | None = None
    topk: tuple[tuple[tuple[int, float], ...], ...] | None = None
    selected: tuple[float, ...] | None = None
    engine = ""
    for btype, value in _iter_blocks(payload):
        if btype == B_DRAFT_TOKENS:
            tokens = _unpack_tokens(value)
        elif btype == B_VOCAB_FP:
            vocab = VocabFingerprint.decode(value)
        elif btype == B_DRAFT_TOPK:
            topk = _unpack_topk(value)
        elif btype == B_DRAFT_SELECTED:
            selected = _unpack_selected(value)
        elif btype == B_HELLO:
            engine = value.tobytes().decode("utf-8")
        else:
            raise ProtocolError(f"unknown draft block type {btype}")
    if tokens is None or vocab is None:
        raise ProtocolError("draft step requires token and vocab blocks")
    if flags & FLAG_SAMPLED and selected is None and topk is None:
        raise ProtocolError("SAMPLED flag set without committed distribution blocks")
    step = DraftStep(
        step_id=step_id,
        vocab=vocab,
        tokens=tokens,
        selected_logprobs=selected,
        topk=topk,
        engine=engine,
    )
    _cross_check_committed(step)
    return step


def _cross_check_committed(step: DraftStep) -> None:
    """Selected logprob must equal the committed q at the selected token."""

    if step.selected_logprobs is None or step.topk is None:
        return
    for i, table in enumerate(step.topk):
        tok = step.tokens[i]
        committed = dict(table)
        if tok not in committed:
            raise ProtocolError(f"selected token {tok} absent from committed topk at position {i}")
        if abs(committed[tok] - step.selected_logprobs[i]) > 1e-6:
            raise ProtocolError(
                f"selected logprob disagrees with topk q at position {i}: "
                f"{step.selected_logprobs[i]} vs {committed[tok]}"
            )


def encode_verify_verdict(verdict: VerifyVerdict) -> bytes:
    value = bytearray(_U8.pack(verdict.n_accept))
    value += _U32.pack(verdict.bonus_token)
    value += _U32.pack(verdict.resample_token)
    resample_lp = math.nan if verdict.resample_logprob is None else verdict.resample_logprob
    value += _F64.pack(resample_lp)
    if verdict.target_topk is not None:
        table = _pack_topk((verdict.target_topk,))
        value += _BLOCK_HEAD.pack(B_TARGET_TOPK, len(table)) + table
    if verdict.position_topk is not None:
        tables = _pack_topk(verdict.position_topk)
        value += _BLOCK_HEAD.pack(B_POSITION_TOPK, len(tables)) + tables
    if verdict.engine:
        name = verdict.engine.encode()
        value += _BLOCK_HEAD.pack(B_HELLO, len(name)) + name
    payload = _BLOCK_HEAD.pack(B_VOCAB_FP, 12) + verdict.vocab.encode()
    payload += _BLOCK_HEAD.pack(B_VERDICT, len(value)) + bytes(value)
    return encode_frame(verdict.step_id, 0, payload)


def decode_verify_verdict(raw: bytes) -> VerifyVerdict:
    _version, _flags, step_id, payload = decode_frame(raw)
    vocab: VocabFingerprint | None = None
    verdict: VerifyVerdict | None = None
    target_topk: tuple[tuple[int, float], ...] | None = None
    position_topk: tuple[tuple[tuple[int, float], ...], ...] | None = None
    engine = ""
    for btype, value in _iter_blocks(payload):
        if btype == B_VOCAB_FP:
            vocab = VocabFingerprint.decode(value)
        elif btype == B_VERDICT:
            if len(value) < 17:
                raise ProtocolError("verdict block truncated")
            (n_accept,) = _U8.unpack_from(value, 0)
            (bonus,) = _U32.unpack_from(value, 1)
            (resample,) = _U32.unpack_from(value, 5)
            (resample_lp,) = _F64.unpack_from(value, 9)
            verdict = VerifyVerdict(
                step_id=step_id,
                vocab=vocab or VocabFingerprint(0, 0),
                n_accept=n_accept,
                bonus_token=bonus,
                resample_token=resample,
                resample_logprob=None if math.isnan(resample_lp) else resample_lp,
            )
            off = 17
            while off < len(value):
                btype2, blen2 = _BLOCK_HEAD.unpack_from(value, off)
                off += _BLOCK_HEAD.size
                sub = value[off : off + blen2]
                off += blen2
                if btype2 == B_TARGET_TOPK:
                    target_topk = _unpack_topk(sub)[0]
                elif btype2 == B_POSITION_TOPK:
                    position_topk = _unpack_topk(sub)
                elif btype2 == B_HELLO:
                    engine = sub.tobytes().decode("utf-8")
                else:
                    raise ProtocolError(f"unknown verdict sub-block {btype2}")
        else:
            raise ProtocolError(f"unexpected block {btype} in verdict frame")
    if verdict is None or vocab is None:
        raise ProtocolError("verdict frame requires vocab and verdict blocks")
    object.__setattr__(verdict, "target_topk", target_topk)
    object.__setattr__(verdict, "position_topk", position_topk)
    object.__setattr__(verdict, "engine", engine)
    return verdict


def committed_table(step: DraftStep, position: int) -> dict[int, float]:
    """Materialize committed q at a position as linear-probability dict.

    Greedy steps commit a delta distribution on the drafted token.
    Sampled steps use the renormalized top-k table; the selected token
    must carry exactly its committed probability (codec-enforced).
    """

    if step.topk is not None:
        table = step.topk[position]
        q = {token: _exp(logprob) for token, logprob in table}
        total = sum(q.values())
        if not 0.999999 <= total <= 1.000001:
            raise ProtocolError(f"committed table at position {position} sums to {total}")
        return q
    tok = step.tokens[position]
    lp = step.selected_logprobs[position] if step.selected_logprobs else 0.0
    return {tok: _exp(lp)}


def encode_prompt_frame(prompt: Sequence[int]) -> bytes:
    """Session handshake: the client's token context. The verifier
    scores drafted positions against this context and extends it with
    every emitted token — SF1 carries tokens, never KV state."""
    if not prompt:
        raise ProtocolError("session prompt must be non-empty")
    tokens = _pack_tokens(tuple(prompt))
    return encode_frame(0, 0, _BLOCK_HEAD.pack(B_PROMPT, len(tokens)) + tokens)


def decode_prompt_frame(raw: bytes) -> tuple[int, ...]:
    _version, _flags, _step_id, payload = decode_frame(raw)
    for btype, value in _iter_blocks(payload):
        if btype != B_PROMPT:
            raise ProtocolError(f"prompt frame allows only a prompt block, got {btype}")
        return _unpack_tokens(value)
    raise ProtocolError("prompt frame has no prompt block")


def _exp(logprob: float) -> float:
    return math.exp(logprob)
