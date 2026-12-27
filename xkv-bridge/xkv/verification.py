# SPDX-License-Identifier: Apache-2.0
"""Deterministic verification primitives for KV pages and T>0 sampling.

Ported from SelfHostedSI/ZeroULP (Apache-2.0):
  * c_ref/kv_replay_cpu.c — the integer-only XOR xxHash32-style KV page hash.
    Two independent 32-bit passes produce a 64-bit digest of one page's
    words. Per-word terms combine with XOR (commutative, associative), so
    any split of a page over GPU threads, SIMD groups or threadgroups gives
    the same digest. The position salt i*K_p keeps a repeated or swapped
    word from cancelling out; the xxHash32 avalanche is a bijection of
    32-bit words, so a single changed word flips both halves. It is a
    checksum against accidental drift, not a cryptographic MAC.
  * zeroulp/sametext.py — drafter-invariant speculative sampling at T>0.
    The sampler draws its noise from a Philox-4x32-10 counter keyed by
    (seed, position), maps it through a frozen fp32 Gumbel, and takes the
    argmax of logits*(1/T) + noise. Given the same seed and positions a
    drafter and a verifier produce the identical token with no shared RNG
    state, so `specdec_check` can verify a claimed draft token is *the*
    sample instead of merely an acceptable one.

The fp32 log is the frozen polynomial of ZeroULP (coefficients fitted once
in float64, rounded once to fp32 bit patterns): every step is one correctly
rounded fp32 op, so CPU and GPU give identical noise.
"""

from __future__ import annotations

import numpy as np

U32 = np.uint64(0xFFFFFFFF)

# --------------------------------------------------------------------------
# 1. Integer-only XOR xxHash32 KV page hash (c_ref/kv_replay_cpu.c)
# --------------------------------------------------------------------------

KV_PRIME32_1 = 0x9E3779B1
KV_PRIME32_2 = 0x85EBCA77
KV_PRIME32_3 = 0xC2B2AE3D
KV_PRIME32_4 = 0x27D4EB2F
KV_PRIME32_5 = 0x165667B1

KV_META_WORDS = 7   # layer_id, head_id, page_idx, kv_tag, dtype_tag, n_lo, n_hi
KV_TABLE_ROW = 8    # one page-table row: the 7 metadata words + first word index


def _u32(a):
    return np.asarray(a, dtype=np.uint32)


def kv_avalanche_u32(h):
    """The xxHash32 final mix, one uint32 or an array of them."""
    h = _u32(h)
    with np.errstate(over='ignore'):   # uint32 multiply wraps by design
        h = h ^ (h >> np.uint32(15))
        h = h * np.uint32(KV_PRIME32_2)
        h = h ^ (h >> np.uint32(13))
        h = h * np.uint32(KV_PRIME32_3)
        h = h ^ (h >> np.uint32(16))
    return h


def kv_seed_u32(meta, pass_):
    """xxh32-style mix of the 7 metadata words; `pass` picks the salt."""
    meta = _u32(meta)
    if meta.shape != (KV_META_WORDS,):
        raise ValueError(f"meta must be {KV_META_WORDS} uint32 words")
    h = np.uint32((KV_PRIME32_5 + int(pass_) * KV_PRIME32_1 + 28) & 0xFFFFFFFF)
    for k in range(KV_META_WORDS):
        h = np.uint32((int(h) + int(meta[k]) * KV_PRIME32_3) & 0xFFFFFFFF)
        h = np.uint32(((int(h) << 17) | (int(h) >> 15)) & 0xFFFFFFFF)
        h = np.uint32(int(h) * KV_PRIME32_4 & 0xFFFFFFFF)
    return kv_avalanche_u32(h)


def kv_hash_words(words, meta):
    """Two-pass XOR digest of a word page. Returns (h0, h1) uint32."""
    words = _u32(words).ravel()
    n = words.shape[0]
    idx = (np.arange(n, dtype=np.uint64) & 0xFFFFFFFF).astype(np.uint32)
    s0 = kv_seed_u32(meta, 0)
    s1 = kv_seed_u32(meta, 1)
    with np.errstate(over='ignore'):   # uint32 multiply wraps by design
        t0 = kv_avalanche_u32(words ^ (idx * np.uint32(KV_PRIME32_1) + s0))
        t1 = kv_avalanche_u32(words ^ (idx * np.uint32(KV_PRIME32_2) + s1))
    a0 = np.bitwise_xor.reduce(t0) if n else np.uint32(0)
    a1 = np.bitwise_xor.reduce(t1) if n else np.uint32(0)
    return kv_avalanche_u32(a0 ^ s0), kv_avalanche_u32(a1 ^ s1)


def page_hash_u32(words, layer_id, head_id, page_idx, kv_tag, dtype_tag):
    """64-bit digest (two 32-bit halves) of one KV-cache page."""
    words = _u32(words).ravel()
    n = words.shape[0]
    meta = np.array([layer_id, head_id, page_idx, kv_tag, dtype_tag,
                     n & 0xFFFFFFFF, (n >> 32) & 0xFFFFFFFF], dtype=np.uint32)
    return kv_hash_words(words, meta)


def _kv_seed_rows(metas, pass_):
    """kv_seed_u32 batched over a (P, KV_META_WORDS) meta matrix. Identical op
    sequence, one uint32 lane per row, so each seed is bit-identical to the
    scalar call for that row."""
    metas = np.asarray(metas, dtype=np.uint64)
    h = np.full(metas.shape[0], (KV_PRIME32_5 + int(pass_) * KV_PRIME32_1 + 28) & 0xFFFFFFFF,
                dtype=np.uint64)
    for k in range(KV_META_WORDS):
        h = (h + metas[:, k] * KV_PRIME32_3) & 0xFFFFFFFF
        h = ((h << 17) | (h >> 15)) & 0xFFFFFFFF
        h = (h * KV_PRIME32_4) & 0xFFFFFFFF
    return kv_avalanche_u32(h.astype(np.uint32))


def page_hash_table(words, table):
    """Digest every page named by a table of KV_TABLE_ROW rows.

    Each row is the 7 metadata words then the first word index of the page.
    Returns a list of (h0, h1) pairs. Raises ValueError 1 when a row points
    outside the buffer, mirroring the C reference's return codes.

    Rows sharing a page length hash in one batched avalanche pass: the XOR
    terms, the position salt and the xxHash32 mixes are the same uint32 ops
    as the scalar path, so every digest is bit-identical."""
    words = _u32(words).ravel()
    table = _u32(table).reshape(-1, KV_TABLE_ROW)
    n_total = words.shape[0]
    spans = []
    for row in table:
        n = int(row[5]) | (int(row[6]) << 32)
        start = int(row[7])
        if start > n_total or n > n_total - start:
            raise ValueError("page outside the buffer")
        spans.append((n, start))
    by_len: dict[int, list[int]] = {}
    for r, (n, _start) in enumerate(spans):
        by_len.setdefault(n, []).append(r)
    out: list = [None] * len(spans)
    with np.errstate(over='ignore'):   # uint32 multiply wraps by design
        for n, rows in by_len.items():
            metas = table[rows, :KV_META_WORDS]
            s0 = _kv_seed_rows(metas, 0).astype(np.uint64)
            s1 = _kv_seed_rows(metas, 1).astype(np.uint64)
            if n == 0:
                a0 = np.zeros(len(rows), dtype=np.uint32)
                a1 = np.zeros(len(rows), dtype=np.uint32)
            else:
                starts = np.array([spans[r][1] for r in rows], dtype=np.intp)
                page = words[starts[:, None] + np.arange(n, dtype=np.intp)]
                idx = (np.arange(n, dtype=np.uint64) & 0xFFFFFFFF).astype(np.uint32)
                t0 = kv_avalanche_u32(page ^ (idx * np.uint32(KV_PRIME32_1) + s0[:, None]).astype(np.uint32))
                t1 = kv_avalanche_u32(page ^ (idx * np.uint32(KV_PRIME32_2) + s1[:, None]).astype(np.uint32))
                a0 = np.bitwise_xor.reduce(t0, axis=1)
                a1 = np.bitwise_xor.reduce(t1, axis=1)
            h0 = kv_avalanche_u32(a0 ^ s0.astype(np.uint32))
            h1 = kv_avalanche_u32(a1 ^ s1.astype(np.uint32))
            for i, r in enumerate(rows):
                out[r] = (h0[i], h1[i])
    return out


def _page_hash_table_ref(words, table):
    """The original per-row scalar walk, kept as the parity oracle and ABBA arm."""
    words = _u32(words).ravel()
    table = _u32(table).reshape(-1, KV_TABLE_ROW)
    n_total = words.shape[0]
    out = []
    for row in table:
        meta = row[:KV_META_WORDS]
        n = int(meta[5]) | (int(meta[6]) << 32)
        start = int(row[7])
        if start > n_total or n > n_total - start:
            raise ValueError("page outside the buffer")
        out.append(kv_hash_words(words[start:start + n], meta))
    return out


# --------------------------------------------------------------------------
# 2. Philox-4x32-10 + frozen fp32 Gumbel (zeroulp/sametext.py)
# --------------------------------------------------------------------------

PHILOX_M0 = 0xD2511F53
PHILOX_M1 = 0xCD9E8D57
PHILOX_W0 = 0x9E3779B9
PHILOX_W1 = 0xBB67AE85
PHILOX_ROUNDS = 10

# Random123 known-answer vectors (philox4x32 R=10): counter, key, output.
PHILOX_KAT = (
    ((0x00000000, 0x00000000, 0x00000000, 0x00000000), (0x00000000, 0x00000000),
     (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF), (0xFFFFFFFF, 0xFFFFFFFF),
     (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0),
     (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1)),
)

# Independent sub-streams of one seed (third counter word).
STREAM_GUMBEL = 0x47554D42   # "GUMB": sampler noise
STREAM_DRAFT = 0x44524654    # "DRFT": draft-oracle coin flips
STREAM_ACCEPT = 0x41434350   # "ACCP": uniform for classic rejection sampling
STREAM_PROMPT = 0x50524D54   # "PRMT": synthetic prompt tokens


def philox4x32_10(c0, c1, c2, c3, k0, k1):
    """Philox-4x32-10 counter RNG (Salmon et al., SC'11). Arguments are
    uint32 values or broadcastable arrays; returns four uint32 arrays."""
    arrs = np.broadcast_arrays(
        *(np.asarray(x, dtype=np.uint64) for x in (c0, c1, c2, c3, k0, k1)))
    c0, c1, c2, c3, k0, k1 = (a.copy() for a in arrs)
    for r in range(PHILOX_ROUNDS):
        if r:
            k0 = (k0 + PHILOX_W0) & U32
            k1 = (k1 + PHILOX_W1) & U32
        p0 = c0 * PHILOX_M0                 # < 2^64: exact in uint64
        p1 = c2 * PHILOX_M1
        hi0, lo0 = p0 >> 32, p0 & U32
        hi1, lo1 = p1 >> 32, p1 & U32
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
    return tuple(a.astype(np.uint32) for a in (c0, c1, c2, c3))


def split_seed(seed):
    if not 0 <= int(seed) < (1 << 64):
        raise ValueError("seed must be a 64-bit unsigned integer")
    return int(seed) & 0xFFFFFFFF, (int(seed) >> 32) & 0xFFFFFFFF


# Frozen fp32 log1p polynomial: LOG_Q fitted once in float64 on 4000
# Chebyshev nodes (max rel err 2.0e-9), rounded once to fp32 bit patterns.
LOG_Q_HEX = (0xBF000000, 0x3EAAAAA7, 0xBE7FFFFA, 0x3E4CD09B, 0xBE2AAFB0,
             0x3E11BEFE, 0xBDFE0220, 0x3DF16FD2, 0xBDEEBA0B, 0x3D8E2BEE)
LN2_HI_HEX = 0x3F317200   # 0.693145751953125
LN2_LO_HEX = 0x35BFBE8E   # ln 2 - LN2_HI rounded to fp32
SQRT2_BITS = 0x3FB504F3   # fp32(sqrt 2)


def _f32(h):
    return np.array([h], dtype=np.uint32).view(np.float32)[0]


LOG_Q = tuple(_f32(h) for h in LOG_Q_HEX)
LN2_HI = _f32(LN2_HI_HEX)
LN2_LO = _f32(LN2_LO_HEX)


def log_f32(x):
    """Frozen fp32 natural log for positive normal fp32 inputs; every step
    is one correctly rounded fp32 op (bit-identical to the Metal kernel)."""
    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    e = (bits >> 23).astype(np.int32) - 127
    mb = (bits & 0x007FFFFF) | 0x3F800000
    big = mb > SQRT2_BITS
    mb = np.where(big, mb - 0x00800000, mb).astype(np.uint32)
    e = e + big.astype(np.int32)
    f = mb.view(np.float32) - np.float32(1.0)        # exact (Sterbenz)
    q = np.full_like(f, LOG_Q[-1])
    for c in LOG_Q[-2::-1]:
        q = q * f
        q = q + c
    t = f * f
    s1 = t * q
    ef = e.astype(np.float32)
    s2 = ef * LN2_LO
    s3 = s1 + s2
    s4 = f + s3
    hi = ef * LN2_HI
    return hi + s4


def uniform_from_bits(w):
    """u = (2*(w >> 9) + 1) * 2^-24: exact in fp32, never 0 and never 1."""
    k = (np.asarray(w, dtype=np.uint32) >> np.uint32(9)).astype(np.uint32)
    return (np.uint64(2) * k.astype(np.uint64) + 1).astype(np.float32) * np.float32(2.0 ** -24)


def gumbel_from_uniform(u):
    a = log_f32(u)          # < 0
    c = log_f32(-a)         # -a in [5.96e-8, 16.64]: always a normal fp32
    return -c


def gumbel_noise(seed, positions, vocab, stream=STREAM_GUMBEL):
    """The fp32 Gumbel noise matrix [len(positions), vocab] for one seed.

    Column block b of row position p is philox4x32_10(b, p, stream, 0) keyed
    by the seed, so any consumer that knows (seed, position) reproduces the
    identical noise with no shared state."""
    if vocab % 4:
        raise ValueError("vocab must be a multiple of 4")
    k0, k1 = split_seed(seed)
    b = np.arange(vocab // 4, dtype=np.uint32)[None, :]
    pos = np.asarray(positions, dtype=np.uint32)[:, None]
    w = np.stack(philox4x32_10(b, pos, np.uint32(stream),
                               np.uint32(0), k0, k1), axis=-1)
    return gumbel_from_uniform(uniform_from_bits(w.reshape(pos.shape[0], vocab)))


def inv_temperature(temperature):
    """1/T computed once in float64, rounded once to fp32 (same bits on
    every consumer)."""
    if not temperature > 0:
        raise ValueError("temperature must be > 0")
    return np.float32(1.0 / float(temperature))


def sample_reference(logits, temperature, seed, positions,
                     reversed_tiebreak=False, stream=STREAM_GUMBEL):
    """The canonical T>0 sample: argmax over logits*(1/T) + Gumbel noise.

    Returns dict(tok, score, n_ties). The winner order on (score, index) is
    strict — lowest index first, or highest with reversed_tiebreak — so the
    answer is deterministic on every consumer."""
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim == 1:
        logits = logits[None, :]
    positions = np.asarray(positions)
    if positions.ndim == 0:
        positions = positions.reshape(1)
    if logits.shape[0] != positions.shape[0]:
        raise ValueError("positions must match the logits rows")
    inv_t = inv_temperature(temperature)
    g = gumbel_noise(seed, positions, logits.shape[1], stream)
    s = (logits * np.float32(inv_t)) + g
    best = s.max(axis=1)
    hit = s == best[:, None]
    if reversed_tiebreak:
        tok = s.shape[1] - 1 - np.argmax(hit[:, ::-1], axis=1)
    else:
        tok = np.argmax(hit, axis=1)
    return {
        "tok": tok.astype(np.uint32),
        "score": s[np.arange(s.shape[0]), tok].astype(np.float32),
        "n_ties": hit.sum(axis=1).astype(np.int64),
    }


def specdec_check(logits, temperature, seed, positions, draft_tokens,
                  reversed_tiebreak=False, stream=STREAM_GUMBEL):
    """Drafter-invariant speculative-decode check.

    `draft_tokens[i]` is the drafter's claimed sample at `positions[i]` for
    `logits[i]`. Because the sample is a pure function of
    (seed, position, logits), a claimed token is *the* sample or it is
    wrong — no distribution-distance grey zone. Positions accept up to the
    first divergence; the verifier's own canonical token at that index is
    the correction a caller appends (standard speculative-decode repair).

    Returns dict(accepted, n_accepted, expected_tok, score, n_ties).
    `accepted` is the per-position match mask; `n_accepted` the length of
    the longest accepted prefix."""
    ref = sample_reference(logits, temperature, seed, positions,
                           reversed_tiebreak, stream)
    draft = np.asarray(draft_tokens, dtype=np.uint32).ravel()
    if draft.shape[0] != ref["tok"].shape[0]:
        raise ValueError("draft_tokens must match the positions")
    accepted = draft == ref["tok"]
    n_acc = int(np.argmin(accepted)) if not accepted.all() else int(accepted.size)
    return {
        "accepted": accepted,
        "n_accepted": n_acc,
        "expected_tok": ref["tok"],
        "score": ref["score"],
        "n_ties": ref["n_ties"],
    }
