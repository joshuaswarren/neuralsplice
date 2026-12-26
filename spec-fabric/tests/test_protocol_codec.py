"""SF1 codec byte-parity: the vectorized block serializer must emit
bit-identical frames to an independent per-element reference assembly,
and the zero-copy decode path must yield the same values while keeping
block buffers as views into the caller's frame."""

import hashlib
import struct
import unittest

from specfabric.protocol import (
    B_DRAFT_SELECTED,
    B_DRAFT_TOKENS,
    B_DRAFT_TOPK,
    B_HELLO,
    B_PROMPT,
    B_TARGET_TOPK,
    B_POSITION_TOPK,
    B_VERDICT,
    B_VOCAB_FP,
    FLAG_SAMPLED,
    HEADER,
    MAGIC,
    NO_TOKEN,
    VERSION,
    DraftStep,
    ProtocolError,
    VerifyVerdict,
    VocabFingerprint,
    decode_draft_step,
    decode_frame,
    decode_prompt_frame,
    decode_verify_verdict,
    encode_draft_step,
    encode_prompt_frame,
    encode_verify_verdict,
    _iter_blocks,
)

VOCAB = VocabFingerprint(vocab_size=32000, fingerprint=0xDEADBEEF12345678)

_U8 = struct.Struct("<B")
_U32 = struct.Struct("<I")
_F32 = struct.Struct("<f")
_F64 = struct.Struct("<d")
_BLOCK_HEAD = struct.Struct("<BI")


def _f32(v: float) -> float:
    """Round to the f32-representable value the wire carries."""
    return struct.unpack("<f", struct.pack("<f", v))[0]


def _ref_tokens(tokens):
    return _U32.pack(len(tokens)) + b"".join(_U32.pack(t) for t in tokens)


def _ref_topk(tables):
    out = bytearray(_U32.pack(len(tables)))
    for table in tables:
        out += _U8.pack(len(table))
        for token, logprob in table:
            out += _U32.pack(token) + _F32.pack(logprob)
    return bytes(out)


def _ref_selected(selected):
    return _U32.pack(len(selected)) + b"".join(_F64.pack(p) for p in selected)


def _ref_blocks(*blocks):
    out = bytearray()
    for btype, value in blocks:
        out += _BLOCK_HEAD.pack(btype, len(value)) + value
    return bytes(out)


def _ref_frame(step_id, flags, payload):
    tag = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    return HEADER.pack(MAGIC, VERSION, flags, step_id, 0, len(payload), tag) + payload


def _ref_draft_frame(step):
    flags = FLAG_SAMPLED if step.is_sampled else 0
    blocks = [
        (B_DRAFT_TOKENS, _ref_tokens(step.tokens)),
        (B_VOCAB_FP, step.vocab.encode()),
    ]
    if step.topk is not None:
        blocks.append((B_DRAFT_TOPK, _ref_topk(step.topk)))
    if step.selected_logprobs is not None:
        blocks.append((B_DRAFT_SELECTED, _ref_selected(step.selected_logprobs)))
    if step.engine:
        blocks.append((B_HELLO, step.engine.encode()))
    return _ref_frame(step.step_id, flags, _ref_blocks(*blocks))


def _ref_verdict_frame(verdict):
    value = bytearray(_U8.pack(verdict.n_accept))
    value += _U32.pack(verdict.bonus_token)
    value += _U32.pack(verdict.resample_token)
    lp = float("nan") if verdict.resample_logprob is None else verdict.resample_logprob
    value += _F64.pack(lp)
    if verdict.target_topk is not None:
        table = _ref_topk((verdict.target_topk,))
        value += _BLOCK_HEAD.pack(B_TARGET_TOPK, len(table)) + table
    if verdict.position_topk is not None:
        tables = _ref_topk(verdict.position_topk)
        value += _BLOCK_HEAD.pack(B_POSITION_TOPK, len(tables)) + tables
    if verdict.engine:
        name = verdict.engine.encode()
        value += _BLOCK_HEAD.pack(B_HELLO, len(name)) + name
    payload = _BLOCK_HEAD.pack(B_VOCAB_FP, 12) + verdict.vocab.encode()
    payload += _BLOCK_HEAD.pack(B_VERDICT, len(value)) + bytes(value)
    return _ref_frame(verdict.step_id, 0, payload)


def _sampled_step(step_id=7, depth=16, k=8):
    topk = tuple(
        tuple((p * 977 + i * 131 + 11, _f32(-0.05 * (i + 1))) for i in range(k))
        for p in range(depth)
    )
    tokens = tuple(table[0][0] for table in topk)
    selected = tuple(table[0][1] for table in topk)
    return DraftStep(
        step_id=step_id,
        vocab=VOCAB,
        tokens=tokens,
        selected_logprobs=selected,
        topk=topk,
        engine="codec-bench-draft",
    )


def _greedy_step(step_id=9, depth=16):
    return DraftStep(
        step_id=step_id,
        vocab=VOCAB,
        tokens=tuple(1000 + 7 * i for i in range(depth)),
        engine="",
    )


def _verdict(step_id=7, positions=16, k=8, engine="codec-bench-target"):
    return VerifyVerdict(
        step_id=step_id,
        vocab=VOCAB,
        n_accept=positions - 1,
        bonus_token=4242,
        resample_token=NO_TOKEN,
        resample_logprob=None,
        target_topk=tuple((i * 37 + 3, _f32(-0.1 * (i + 1))) for i in range(k)),
        position_topk=tuple(
            tuple((p * 331 + i * 17 + 1, _f32(-0.2 * (i + 1))) for i in range(k))
            for p in range(positions)
        ),
        engine=engine,
    )


class TestEncodeByteParity(unittest.TestCase):
    """Candidate encoders emit bytes identical to the reference assembly."""

    def test_draft_step_sampled_bytes(self) -> None:
        step = _sampled_step()
        self.assertEqual(encode_draft_step(step), _ref_draft_frame(step))

    def test_draft_step_greedy_bytes(self) -> None:
        step = _greedy_step()
        self.assertEqual(encode_draft_step(step), _ref_draft_frame(step))

    def test_draft_step_no_engine_bytes(self) -> None:
        step = DraftStep(
            step_id=3,
            vocab=VOCAB,
            tokens=(11, 22),
            topk=(((11, -0.1), (5, -2.0)), ((22, -0.3), (9, -1.5))),
            selected_logprobs=(-0.1, -0.3),
        )
        self.assertEqual(encode_draft_step(step), _ref_draft_frame(step))

    def test_verdict_bytes(self) -> None:
        for v in (
            _verdict(),
            _verdict(engine="", positions=4, k=3),
            VerifyVerdict(step_id=5, vocab=VOCAB, n_accept=2, bonus_token=77,
                          resample_token=88, resample_logprob=-0.42),
        ):
            self.assertEqual(encode_verify_verdict(v), _ref_verdict_frame(v))

    def test_prompt_frame_bytes(self) -> None:
        prompt = tuple(range(4096)) + (65535, 0, 2**32 - 1)
        tokens = _ref_tokens(prompt)
        expected = _ref_frame(0, 0, _BLOCK_HEAD.pack(B_PROMPT, len(tokens)) + tokens)
        self.assertEqual(encode_prompt_frame(prompt), expected)


class TestDecodeParity(unittest.TestCase):
    """Candidate decoders read reference-assembled bytes correctly."""

    def test_draft_step_values(self) -> None:
        for step in (_sampled_step(), _greedy_step()):
            decoded = decode_draft_step(_ref_draft_frame(step))
            self.assertEqual(decoded.step_id, step.step_id)
            self.assertEqual(decoded.vocab, step.vocab)
            self.assertEqual(decoded.tokens, step.tokens)
            self.assertEqual(decoded.selected_logprobs, step.selected_logprobs)
            self.assertEqual(decoded.topk, step.topk)
            self.assertEqual(decoded.engine, step.engine)

    def test_verdict_values(self) -> None:
        verdict = _verdict()
        decoded = decode_verify_verdict(_ref_verdict_frame(verdict))
        self.assertEqual(decoded.step_id, verdict.step_id)
        self.assertEqual(decoded.vocab, verdict.vocab)
        self.assertEqual(decoded.n_accept, verdict.n_accept)
        self.assertEqual(decoded.bonus_token, verdict.bonus_token)
        self.assertEqual(decoded.resample_token, verdict.resample_token)
        self.assertIsNone(decoded.resample_logprob)
        self.assertEqual(decoded.target_topk, verdict.target_topk)
        self.assertEqual(decoded.position_topk, verdict.position_topk)
        self.assertEqual(decoded.engine, verdict.engine)

    def test_prompt_values(self) -> None:
        prompt = tuple(range(10000))
        frame = _ref_frame(
            0, 0, _BLOCK_HEAD.pack(B_PROMPT, len(_ref_tokens(prompt))) + _ref_tokens(prompt)
        )
        self.assertEqual(decode_prompt_frame(frame), prompt)

    def test_float_bit_exactness(self) -> None:
        lps = (-0.05, -1.3e-7, -float("inf"))
        topk = tuple(((7 + i, lp), (1, -9.9)) for i, lp in enumerate(lps))
        tokens = tuple(t[0][0] for t in topk)
        step = DraftStep(
            step_id=1, vocab=VOCAB, tokens=tokens,
            selected_logprobs=lps, topk=topk,
        )
        decoded = decode_draft_step(_ref_draft_frame(step))
        self.assertEqual(decoded.selected_logprobs, lps)
        for got, want in zip(decoded.topk, topk):
            for (gt, gl), (wt, wl) in zip(got, want):
                self.assertEqual(gt, wt)
                self.assertEqual(struct.pack("<f", gl), struct.pack("<f", wl))


class TestZeroCopyDecode(unittest.TestCase):
    """Decode must view the caller's buffer, not copy it."""

    def test_frame_payload_is_view(self) -> None:
        step = _sampled_step()
        raw = encode_draft_step(step)
        _v, _f, _sid, payload = decode_frame(raw)
        self.assertIsInstance(payload, memoryview)
        self.assertIs(payload.obj, raw)

    def test_block_values_are_views(self) -> None:
        step = _sampled_step()
        raw = encode_draft_step(step)
        _v, _f, _sid, payload = decode_frame(raw)
        blocks = list(_iter_blocks(payload))
        self.assertGreaterEqual(len(blocks), 3)
        for _btype, value in blocks:
            self.assertIsInstance(value, memoryview)
            self.assertIs(value.obj, raw)

    def test_iter_blocks_accepts_bytes(self) -> None:
        step = _greedy_step()
        _v, _f, _sid, payload = decode_frame(encode_draft_step(step))
        block_types = [b for b, _v2 in _iter_blocks(bytes(payload))]
        self.assertEqual(block_types, [B_DRAFT_TOKENS, B_VOCAB_FP])


class TestRefusals(unittest.TestCase):
    """Malformed inputs still raise ProtocolError from the vectorized paths."""

    def _frame_with_block(self, btype, value):
        payload = _BLOCK_HEAD.pack(btype, len(value)) + value
        return _ref_frame(1, FLAG_SAMPLED, payload)

    def test_token_block_truncated(self) -> None:
        with self.assertRaises(ProtocolError):
            decode_draft_step(self._frame_with_block(B_DRAFT_TOKENS, b"\x02\x00"))

    def test_token_block_length_mismatch(self) -> None:
        with self.assertRaises(ProtocolError):
            decode_draft_step(self._frame_with_block(B_DRAFT_TOKENS, _U32.pack(2) + _U32.pack(1)))

    def test_topk_truncated_inside_table(self) -> None:
        value = _U32.pack(1) + _U8.pack(4) + b"\x00" * 8
        with self.assertRaises(ProtocolError):
            decode_draft_step(self._frame_with_block(B_DRAFT_TOPK, value))

    def test_topk_trailing_bytes(self) -> None:
        table = _U32.pack(1) + _U8.pack(1) + _U32.pack(9) + _F32.pack(-0.5) + b"\xff"
        with self.assertRaises(ProtocolError):
            decode_draft_step(self._frame_with_block(B_DRAFT_TOPK, table))

    def test_selected_block_length_mismatch(self) -> None:
        with self.assertRaises(ProtocolError):
            decode_draft_step(self._frame_with_block(B_DRAFT_SELECTED, _U32.pack(3) + _F64.pack(-0.1)))

    def test_topk_table_size_refused_on_encode(self) -> None:
        step = DraftStep(
            step_id=1, vocab=VOCAB, tokens=(1,),
            topk=((),), selected_logprobs=(-0.5,),
        )
        with self.assertRaises(ProtocolError):
            encode_draft_step(step)


if __name__ == "__main__":
    unittest.main()
