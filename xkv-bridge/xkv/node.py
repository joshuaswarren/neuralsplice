"""Disaggregated prefill over XKV: the prefill node, its client, and request timing on the decode node.

A prefill node answers one request per TCP connection: REQUEST (n_tokens,
tokens_per_chunk), then n_tokens uint32 ids; it replies with one XKV sequence
whose descriptor carries the first sampled token. A zero count is not a control channel.

A decode engine (llama_serve.LlamaServe, mlx_decode.MlxDecoder) offers
  remote(seq, n_gen) -> {tokens, margins, step_ms, detail}
  local(tokens, n_gen) -> {tokens, margins, step_ms, prefill_ms}
with len(tokens) == n_gen, margins[i] the top-1 minus top-2 logit behind
tokens[i] (None when unknown), and step_ms[i] the decode step that produced
tokens[i + 1].
"""

from __future__ import annotations

import ipaddress
import json
import socket
import struct
import sys
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import admit, cold_store, costmodel, prefix_digest, ssd_kv, transport, wire
from .desc import IndexKeys, LoopCache
from .engines import ggml_state

REQUEST = struct.Struct("<II")  # n_tokens, tokens_per_chunk
PREFIX_FLAG = 1 << 31  # older nodes reject this count before reading a different request layout
PREFIX = struct.Struct("<I32s")  # shared token count and digest already held by the receiver
CHUNK_TOKENS = 1024
MAX_TOKENS = 1 << 20  # a request above this is refused before its ids are read
PREFIX_BLOCK_TOKENS = 256  # a partial prefix salvage keeps whole token blocks only
PREFIX_CACHE_SLOTS = 4  # snapshots kept per prefill node; the least recently hit goes first
F16 = wire.TensorFormat("f16")


class PrefillError(RuntimeError):
    """The prefill node could not be reached, or its reply was cut short or malformed."""


TIE_EPS = 0.25  # logits; the fragile-position epsilon of tests/cross_engine/parity.py


def first_difference(a: list[int], b: list[int]) -> int | None:
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)


def parity_audit(a: dict, b: dict, eps: float = TIE_EPS) -> dict:
    """Compare two greedy runs ({"tokens", "margins"}) token by token.

    tokens_equal is literal. When the first difference sits at a verified
    near-tie — the smallest available top-1/top-2 margin at that index below
    eps — the mismatch is a tie_flip: the engines picked between effectively
    equal logits, which cross-engine numerics decide either way; it is not a
    transport error. Margins after the first difference describe different
    token histories and are not audited. resync_at is the first later index
    where the sequences agree again (None when they never do).
    """
    ta, tb = a["tokens"], b["tokens"]
    d = first_difference(ta, tb)
    out = {"tokens_equal": d is None and len(ta) == len(tb), "first_difference": d,
           "tie_flip": False, "min_margin": None, "resync_at": None}
    if d is None:
        return out
    ma, mb = a.get("margins"), b.get("margins")
    margins = [
        m
        for m in (
            ma[d] if ma is not None and d < len(ma) else None,
            mb[d] if mb is not None and d < len(mb) else None,
        )
        if m is not None
    ]
    if margins:
        out["min_margin"] = float(min(margins))
        out["tie_flip"] = out["min_margin"] < eps
    out["resync_at"] = next(
        (i for i in range(d + 1, min(len(ta), len(tb))) if ta[i] == tb[i]), None
    )
    return out


def model_config(path: str) -> dict:
    """The KV shape of a Hugging Face config.json (its text_config for a vision-language model).

    A gated delta-net hybrid (qwen3_5) keeps KV only in its full-attention layers: n_layer counts
    those, kv_layers names them, and delta describes the linear-attention layers' recurrent state.
    mrope: llama.cpp writes M-RoPE cell positions into the state."""
    cfg = json.loads(Path(path).read_text())
    t = cfg.get("text_config", cfg)
    if (t.get("model_type") == "deepseek_v41"
            or t.get("kv_source_layer_ids") or t.get("compress_ratios")):
        # Shared-latent MLA keeps KV in a few source layers plus a sparse
        # index, not one cache per layer: a dense split-half descriptor
        # would silently missplit it. Serve 1214-class packs via mlx-serve
        # or oMLX (Engram SSD offload on); xkv split transfer is GGUF/dense only.
        raise ValueError(
            "deepseek_v41 shared-KV + sparse-indexer caches cannot be described "
            "by the dense split-half path")
    rope_cfg = t.get("rope_parameters") or t.get("rope_scaling") or {}
    if t.get("model_type") in ("glm_loop", "glm_loop_text"):
        return _glm_loop_config(t, rope_cfg)
    types = t.get("layer_types") or []
    linear = tuple(i for i, x in enumerate(types) if x == "linear_attention")
    kv_layers = [i for i in range(t["num_hidden_layers"]) if i not in linear]
    delta = None
    if linear:
        delta = ggml_state.DeltaNet(
            linear, t["linear_num_key_heads"], t["linear_num_value_heads"], t["linear_key_head_dim"],
            t["linear_value_head_dim"], t["linear_conv_kernel_dim"],
        )  # fmt: skip
    return {
        "n_layer": len(kv_layers),
        "kv_layers": kv_layers if linear else [],
        "n_head_kv": t["num_key_value_heads"],
        "head_dim": t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"],
        "rope_theta": float(t.get("rope_theta") or rope_cfg["rope_theta"]),
        "mrope": "mrope_section" in rope_cfg,
        "delta": delta,
    }


def _glm_loop_config(t: dict, rope_cfg: dict) -> dict:
    """GLM-5.4: an MLA latent cache over a looped trunk, plus the keys of its sparse-attention indexers.

    KV layers count executed layers: the prelude, each pass of the loop, the coda. Shared indexer
    layers reuse the last full one's selection, and later passes reuse the first pass's, so only
    full layers outside those passes have indexer keys."""
    start, width, coda = t["loop_prelude_layers"], t["loop_layers"], t["loop_coda_layers"]
    passes, end = t["loop_cycles"], start + width
    kinds = t["indexer_types"]
    if start + width + coda != t["num_hidden_layers"] or len(kinds) != t["num_hidden_layers"]:
        raise ValueError("GLM loop regions and indexer_types must cover num_hidden_layers")
    skip = (passes - 1) * width
    return {
        "n_layer": t["num_hidden_layers"] + skip,
        "kv_layers": [],
        "n_head_kv": 1,
        "head_dim": t["kv_lora_rank"],
        "head_dim_v": t["qk_rope_head_dim"],
        "rope_style": "interleaved",
        "rope_theta": float(rope_cfg["rope_theta"]),
        "mrope": True,
        "delta": None,
        "latent": True,
        "loop": LoopCache(start, end, passes, t["loop_swa_window"]) if passes > 1 else None,
        "index": IndexKeys(tuple(i if i < end else i + skip for i, k in enumerate(kinds) if k == "full"),
                           t["index_head_dim"], F16),
    }


def descriptor(
    c: dict,
    n_tokens: int,
    model_id: str = "",
    next_token: int = -1,
    extra=None,
    k: wire.TensorFormat = F16,
    v: wire.TensorFormat | None = None,
) -> wire.Descriptor:
    """The descriptor for model_config c, K and any indexer keys in format k and V in v (default k)."""
    d, dn, index = c["head_dim"], c.get("delta"), c.get("index")
    return wire.Descriptor(
        model_id, c["n_layer"], c["n_head_kv"], d, c.get("head_dim_v", d), c.get("rope_style", "split_half"),
        c["rope_theta"], n_tokens, 0, k, v or k,
        next_token, extra=extra or {}, kv_layers=c.get("kv_layers", []),
        state_layers=list(dn.layers) if dn else [], state_shapes=dn.shapes if dn else {},
        latent=c.get("latent", False), loop=c.get("loop"), index=replace(index, fmt=k) if index else None,
    )  # fmt: skip


def _recv_exact(sock, n: int) -> bytes:
    buf = bytearray(n)
    transport._recv_exact(sock, buf)
    return bytes(buf)


def allowed_peers(bind, allow):
    peers = {ipaddress.ip_address(peer) for peer in allow}
    if not peers and bind != "localhost" and not ipaddress.ip_address(bind).is_loopback:
        raise ValueError("non-local bind requires --allow PEER_IP")
    return peers


def peer_allowed(host, peers):
    addr = ipaddress.ip_address(host)
    return addr.is_loopback or addr in peers


def serve_prefill(engine, config: str, listener: socket.socket, *, allow=(), stop_event=None) -> None:
    """Answer requests on listener until stopped locally; closes it. A client that drops
    or truncates its request costs only that request.

    engine.prefill(tokens) -> (reply with next, prefill_ms, export_ms; llama.cpp sequence state)."""
    with listener:
        c = model_config(config)
        if c.get("latent"):
            raise ValueError("no XKV engine adapter reads a latent looped cache yet; "
                             "serve this model whole on vLLM or SGLang")
        peers = allowed_peers(listener.getsockname()[0], allow)
        if stop_event is not None:
            listener.settimeout(0.1)
        while stop_event is None or not stop_event.is_set():
            try:
                conn, addr = listener.accept()
            except TimeoutError:
                continue
            with conn:
                if not peer_allowed(addr[0], peers):
                    continue
                conn.settimeout(120)
                try:
                    _answer(engine, c, conn)
                except (OSError, ValueError) as e:
                    print(f"prefill node: request dropped: {e}", file=sys.stderr, flush=True)


def _answer(engine, c: dict, conn) -> None:
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    n, chunk = REQUEST.unpack(_recv_exact(conn, REQUEST.size))
    extended = n & PREFIX_FLAG
    n &= ~PREFIX_FLAG
    if not 0 < n <= MAX_TOKENS or not 0 < chunk <= MAX_TOKENS:
        raise ValueError(f"refused request: {n} tokens (at most {MAX_TOKENS}), {chunk} tokens per chunk (at least 1)")
    shared, have = 0, b""
    if extended:
        shared, have = PREFIX.unpack(_recv_exact(conn, PREFIX.size))
        if not 0 < shared <= n:
            raise ValueError("invalid shared prefix length")
    tokens = np.frombuffer(_recv_exact(conn, 4 * n), "<u4")
    r, blob = engine.prefill(tokens)
    t0 = time.perf_counter()
    st = ggml_state.parse(blob, c["n_head_kv"], c["head_dim"], has_cell_ext=c["mrope"], delta=c["delta"])
    extra = {"prefill_ms": r["prefill_ms"], "export_ms": r["export_ms"], "parse_ms": (time.perf_counter() - t0) * 1e3}
    if getattr(engine, "weight_precision", None):
        extra["weight_precision"] = engine.weight_precision
    desc = descriptor(c, n, engine.model_id, r["next"], extra, wire.format_of(st.k[0]), wire.format_of(st.v[0]))
    if shared:
        desc = replace(desc, tail_offset_tokens=shared)
        t1 = time.perf_counter()
        digest = prefix_digest.compute(desc, tokens, st.k, st.v, like=have.hex())
        hit = digest == have.hex()
        desc = replace(desc, prefix_hash=digest,
                       extra={**extra, "prefix_hit": hit, "digest_ms": (time.perf_counter() - t1) * 1e3})
    transport.send(conn, desc, tokens, zip(st.k, st.v, strict=True), chunk, states=st.states)


def _ms(extra: dict, key: str) -> float | None:
    value = extra.get(key)
    if type(value) is bool or type(value) not in (int, float) or value < 0:
        return None
    return float(value) / 1e3


def client_split(t_send: float, t_done: float, extra: dict) -> dict:
    """Split one client-observed fetch. Producer clocks that exceed the wall are not a split."""
    span = t_done - t_send
    pfast, export, parse = _ms(extra, "prefill_ms"), _ms(extra, "export_ms"), _ms(extra, "parse_ms")
    if parse is None and "parse_ms" not in extra:
        parse = 0.0
    consistent = (
        pfast is not None and export is not None and parse is not None and span >= 0
        and pfast + export + parse <= span + 0.001
    )
    out = {
        "pfast_s": 0.0 if pfast is None else pfast,
        "export_s": (0.0 if export is None else export) + (0.0 if parse is None else parse),
        "wire_s": 0.0,
        "clocks_consistent": consistent,
        "span_s": span,
    }
    if not consistent or pfast is None:
        return out
    wire = span - (pfast + out["export_s"])
    if wire < 0:  # within the 1 ms clock slack; keep the sum on the client span
        out["export_s"] = span - pfast
        return out
    out["wire_s"] = wire
    return out


def recurrent_ok(seq: wire.Sequence) -> bool:
    shapes = seq.desc.state_shapes or {}
    if not shapes:
        return not seq.desc.state_layers
    for layer in seq.desc.state_layers:
        got = seq.states.get(layer) or {}
        for kind, shape in shapes.items():
            arr = got.get(kind)
            if arr is None or list(arr.shape) != [int(n) for n in shape]:
                return False
    return True


def _lcp_tokens(a: bytes, ids: np.ndarray, cap: int) -> int:
    """Exact LCP of stored bytes and fetch's contiguous little-endian u32 IDs."""
    n = min(len(a) // 4, len(ids), cap)
    if n <= 0:
        return 0

    leaf = 256  # last step compares at most 1 KiB of token IDs
    lo, hi = 0, n
    if n > leaf:
        # Compare nonoverlapping windows in C without copying bytes or
        # allocating a bool mask. Start small for unrelated sessions, then
        # grow to 256 KiB windows for long matching prefixes.
        req = memoryview(ids).cast("B")
        hi = leaf
        while a.startswith(req[lo * 4 : hi * 4], lo * 4):
            if hi == n:
                return n
            step = min((hi - lo) * 4, 65_536)
            lo, hi = hi, min(n, hi + step)

        # [lo, hi) contains the first differing token. Skip runs proven
        # equal instead of re-comparing the prefix on every probe.
        while hi - lo > leaf:
            mid = (lo + hi) // 2
            if a.startswith(req[lo * 4 : mid * 4], lo * 4):
                lo = mid
            else:
                hi = mid

    mismatch = np.frombuffer(a, "<u4", hi - lo, offset=lo * 4) != ids[lo:hi]
    first = int(mismatch.argmax())
    return lo + first if mismatch[first] else hi  # the short path can be all equal


def _advertise(entries, ids, claim: int, block: int = PREFIX_BLOCK_TOKENS):
    """Pick the best cached prefix for this prompt: the longest block-aligned common prefix.

    Returns (cache_key, prefix) to advertise, or None when nothing block-aligned is shared.
    A whole snapshot advertises its stored digest as is; a partial salvage slices views of
    the stored arrays and re-digests at the shorter end. A disk-spilled snapshot only ever
    reuses its full length: slicing it would read back what spilling was meant to avoid.
    """
    end, snap, key = 0, None, None
    limit = min(claim, len(ids))
    for k, s in (entries or {}).items():
        if not isinstance(s, wire._Prefix):
            continue  # a stale digest-only entry can never advertise bytes
        snap_len = len(s.tokens) // 4
        if min(snap_len, limit) <= end:
            continue  # cannot beat the winner; equal lengths keep insertion order
        lcp = _lcp_tokens(s.tokens, ids, limit)
        usable = lcp if lcp == snap_len else (lcp // block) * block
        if usable > end and (usable == snap_len
                             or (s.desc is not None and not isinstance(s.layers, ssd_kv.SpilledLayers))):
            end, snap, key = usable, s, k
    if snap is None:
        return None
    if end == len(snap.tokens) // 4:
        return key, snap
    try:
        sliced = wire.slice_prefix(snap, end)
    except ssd_kv.KVReadError:
        # same-length disk corruption surfaces here, before the receive handler can
        # retry: evict the damaged snapshot and offer nothing (full fetch instead)
        if entries is not None:
            old = entries.pop(key, None)
            if old is not None:
                ssd_kv.release(old)
        return None
    ks, vs = zip(*sliced.layers, strict=True)
    return (key[0], prefix_digest.compute(sliced.desc, ids, ks, vs, like=key[1])), sliced


def _snapshot_host_bytes(snap) -> int:
    """Host-RAM footprint of a cached snapshot: the token bytes plus the layer
    arrays an in-memory snapshot holds. Disk-spilled and cold-seeded snapshots
    keep their layers off host RAM, so only their token bytes count against a
    host budget. A cold snapshot is never walked: reading a layer verifies its
    whole-file digest, which is a validity check, not a size measurement."""
    total = len(snap.tokens)
    if isinstance(snap.layers, (ssd_kv.SpilledLayers, cold_store.ColdLayers)):
        return total
    for k, v in snap.layers:
        for arr in (k.data, v.data):
            total += sum(a.nbytes for a in arr.values())
    return total


def _publish(prefix_cache: dict, addr, key, kept, slots: int = PREFIX_CACHE_SLOTS,
             budget_bytes: int | None = None) -> None:
    """Insert `kept` as the most recent snapshot at `addr`; LRU evicts past `slots`
    and, when `budget_bytes` is set, while the host-RAM total exceeds the budget.

    A snapshot that alone exceeds the budget is never cached: it would evict every
    other snapshot and still sit over the line, leaving the cache useless for the
    sessions whose prefixes it displaced. The previous snapshot at this key, if
    any, stays cached instead."""
    entries = prefix_cache.get(addr)
    if not isinstance(entries, OrderedDict):  # a caller-seeded plain dict becomes the LRU map
        entries = OrderedDict(entries or ())
        prefix_cache[addr] = entries
    for k, s in list(entries.items()):
        if not isinstance(s, wire._Prefix):
            del entries[k]  # a stale digest-only entry holds no KV and earns no slot
    old = entries.pop(key, None)
    if budget_bytes is not None and _snapshot_host_bytes(kept) > budget_bytes:
        # the previous snapshot is never released here: the oversized publish
        # leaves the key exactly as it found it
        if old is not None:
            entries[key] = old
            entries.move_to_end(key)
        return
    if old is not None and old is not kept:
        ssd_kv.release(old)
    entries[key] = kept
    entries.move_to_end(key)
    # the byte total is only meaningful under a budget, and measuring it walks
    # every cached snapshot - a cost no un-budgeted cache should pay per publish
    total = sum(_snapshot_host_bytes(s) for s in entries.values()) if budget_bytes is not None else 0
    while len(entries) > slots or (budget_bytes is not None and total > budget_bytes):
        victim = entries.popitem(last=False)[1]
        if victim is kept:
            # kept alone cannot be over budget (checked above), so this is the
            # slots == 0 case; the old behavior released it and left the cache empty
            ssd_kv.release(victim)
            break
        if budget_bytes is not None:
            total -= _snapshot_host_bytes(victim)
        ssd_kv.release(victim)


def _drop(prefix_cache: dict | None, addr, key) -> None:
    """Drop one snapshot at `addr`, freeing the disk pages of a spilled one."""
    if not prefix_cache:
        return
    entries = prefix_cache.get(addr)
    old = entries.pop(key, None) if entries else None
    if old is not None:
        ssd_kv.release(old)
    if entries is not None and not entries:
        prefix_cache.pop(addr, None)


def fetch(addr, tokens, tokens_per_chunk: int = CHUNK_TOKENS, *,
          prefix_tokens: int = 0, prefix_cache: dict | None = None,
          proof: dict | None = None, decode_weight_hash: str | None = None,
          stats: dict | None = None, prefix_spill=None,
          cache_slots: int = PREFIX_CACHE_SLOTS,
          cache_budget: int | None = None,
          prefix_block: int = PREFIX_BLOCK_TOKENS, cold_store=None, pool=None) -> tuple[wire.Sequence, float]:
    """Request a prefill; returns the sequence and the perf_counter time its descriptor arrived.

    With a prefix_spill (ssd_kv.PrefixSpill), the kept prefix lives on disk between requests.
    `prefix_cache[addr]` is a multi-slot LRU keyed on (model_id, prefix digest); a request
    advertises the longest block-aligned prefix it can prove, so a partially shared prompt
    still salvages whole blocks instead of falling back to a full handoff.

    With a cold_store (cold_store.ColdStore), a snapshot that has answered a hit is kept across
    restarts: a restarted node advertises it again instead of asking for the whole prefix.

    A proof is an exact pair record. Without one this still moves bytes for a
    caller that has not asked to admit the offload. With one, an unbound pair
    or a producer clock that does not fit the client wall raises AdmissionError
    and the sequence is not returned.

    `pool` (a pagepool.PagePool) recycles the layer buffers across requests:
    the kept snapshot's copies and the return's tensors die back into it.
    """
    marks: list[float] = []
    alloc = pool.acquire if pool is not None else np.empty
    ids = np.ascontiguousarray(tokens, "<u4")
    if ids.ndim != 1 or not 0 < len(ids) <= MAX_TOKENS or not 0 <= prefix_tokens <= len(ids):
        raise ValueError("invalid token or prefix count")
    if cold_store is not None:
        cold_store.settle()  # nothing reads the prefix cache under its own writer
    request = REQUEST.pack(len(ids), tokens_per_chunk)
    pending: dict = {}
    shared, have, advertised = prefix_tokens, prefix_digest.NOTHING_HELD, None
    seeded: set = set()
    if prefix_tokens:
        if prefix_cache is None:
            raise ValueError("prefix reuse requires a receiver cache")
        if cold_store is not None and not prefix_cache.get(addr):
            # a restarted node offers what it kept, instead of asking for the whole prefix
            seeded = cold_store.seed(addr, prefix_cache, cache_slots)
        match = _advertise(prefix_cache.get(addr), ids, prefix_tokens, prefix_block)
        if match is not None:
            advertised, snap = match
            shared, have = len(snap.tokens) // 4, bytes.fromhex(advertised[1])
            pending[advertised] = snap
        request = REQUEST.pack(len(ids) | PREFIX_FLAG, tokens_per_chunk) + PREFIX.pack(shared, have)
    t_send = time.perf_counter()
    try:
        with socket.create_connection(addr, timeout=120) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall(request + ids.tobytes())
            seq = transport.receive(sock, on_descriptor=lambda d: marks.append(time.perf_counter()),
                                    prefix_cache=pending, stats=stats, pool=pool)
    except ssd_kv.KVReadError:
        if advertised is not None:  # a snapshot the disk cannot return must not answer the next hit
            _drop(prefix_cache, addr, advertised)
        if seeded:
            # every snapshot at this peer came from the cold store, and one of them failed on disk:
            # ask again without offering any of them
            return fetch(addr, tokens, tokens_per_chunk, prefix_tokens=prefix_tokens, prefix_cache=prefix_cache,
                         proof=proof, decode_weight_hash=decode_weight_hash, stats=stats, prefix_spill=prefix_spill,
                         cache_slots=cache_slots, cache_budget=cache_budget,
                         prefix_block=prefix_block, pool=pool)
        raise
    t_done = time.perf_counter()
    if not marks:
        raise ValueError("prefill reply carried no descriptor")
    if not np.array_equal(seq.tokens, ids):
        raise ValueError("prefill returned different prompt IDs")
    seq.client_timing = client_split(t_send, t_done, seq.desc.extra)  # type: ignore[attr-defined]
    if proof is not None:
        prec = seq.desc.extra.get("weight_precision") or {}
        reason = admit.binds(proof, {
            "model_id": seq.desc.model_id,
            "decode_model_id": proof["pair"]["decode_model_id"],
            "n_layer": seq.desc.n_layer,
            "n_head_kv": seq.desc.n_head_kv,
            "head_dim": seq.desc.head_dim,
            "head_dim_v": seq.desc.head_dim_v,
            "rope_style": seq.desc.rope_style,
            "k_encoding": seq.desc.k.encoding,
            "v_encoding": seq.desc.v.encoding,
            "layer_formats": bool(seq.desc.layer_formats),
            "state_shapes": seq.desc.state_shapes,
            "weight_hash": prec.get("content_hash"),
            "decode_weight_hash": decode_weight_hash,
            "tokens_equal": True,
            "recurrent_ok": recurrent_ok(seq),
            "clocks_consistent": seq.client_timing["clocks_consistent"],  # type: ignore[attr-defined]
        })
        if reason:
            raise admit.AdmissionError(reason)
    if prefix_tokens:
        d = seq.desc
        if d.extra.get("prefix_hit") is not (have.hex() == d.prefix_hash):
            raise ValueError("inconsistent prefill prefix hit")
        if (d.tail_offset_tokens != shared
                or d.prefix_hash != prefix_digest.compute(d, ids, seq.k, seq.v, like=d.prefix_hash)):
            raise ValueError("prefill prefix digest mismatch")
        # Single serving thread, one owned snapshot. Never publish a partial or rejected fetch.
        key = (d.model_id, d.prefix_hash)
        kept = pending[key]
        if cold_store is not None and d.extra.get("prefix_hit"):
            # proven reusable: the only kind worth a durable copy
            cold_store.remember(key, kept, addr)
            cold_store.touch(d.prefix_hash)
        if prefix_spill is not None and not isinstance(kept.layers, ssd_kv.SpilledLayers):
            try:
                kept = prefix_spill.spill(kept)
            except OSError as e:  # the KV is good; keep it in memory and try the disk again next time
                print(f"xkv: prefix kept in memory, spill failed: {e}", file=sys.stderr, flush=True)
        try:
            _publish(prefix_cache, addr, key, kept, cache_slots, cache_budget)
        except ssd_kv.KVReadError as e:  # the KV arrived; caching it is best-effort
            print(f"xkv: prefix kept, cache publish failed: {e}", file=sys.stderr, flush=True)
        if shared < prefix_tokens:
            # A partial hit reassembled the whole claimed prefix anyway: snapshot it at
            # the claim as well so a later request matching deeper starts from there.
            grown_desc = replace(d, tail_offset_tokens=prefix_tokens, n_tokens=prefix_tokens)
            grown = wire._Prefix(
                wire._prefix_layout(grown_desc), ids[:prefix_tokens].tobytes(),
                [(wire._copy_prefix(k, prefix_tokens, alloc), wire._copy_prefix(v, prefix_tokens, alloc))
                 for k, v in zip(seq.k, seq.v, strict=True)],
                grown_desc)
            gkey = (d.model_id, prefix_digest.compute(grown_desc, ids, seq.k, seq.v, like=d.prefix_hash))
            if prefix_spill is not None:
                try:
                    grown = prefix_spill.spill(grown)
                except OSError as e:
                    print(f"xkv: prefix kept in memory, spill failed: {e}", file=sys.stderr, flush=True)
            try:
                _publish(prefix_cache, addr, gkey, grown, cache_slots, cache_budget)
            except ssd_kv.KVReadError as e:  # the KV arrived; caching it is best-effort
                print(f"xkv: prefix kept, cache publish failed: {e}", file=sys.stderr, flush=True)
    return seq, marks[0]


def until_token(start: float, end: float, step_ms: list[float], k: int) -> float:
    """Wall time from start until the engine's reply had token k: its later decode steps come off the end."""
    return end - start - sum(step_ms[k:]) / 1e3


def _weight_hash(engine) -> str | None:
    prec = getattr(engine, "weight_precision", None) or {}
    return prec.get("content_hash") or getattr(engine, "weight_content_hash", None)


def run_remote(engine, addr, tokens, n_gen: int, *, prefix_tokens: int = 0, prefix_cache=None,
               proof: dict | None = None, queue_s: float = 0.0, overlap_s: float = 0.0, prefix_spill=None,
               cache_slots: int = PREFIX_CACHE_SLOTS, cache_budget: int | None = None, cold_store=None,
               pool=None) -> dict:
    """Prefill on the node at addr, decode here; times on this host's wall clock from the request.

    ttft_s: the descriptor (with the first token) arrives; kv_s: the last KV byte arrives;
    load_s: from the last KV byte until the engine had token 0 loaded; ready_s: this engine's
    first own token (token 1), or None when n_gen < 2. A failed fetch raises PrefillError.
    A proof that does not bind, or a live sum that does not beat both endpoints, raises
    AdmissionError and returns no tokens.
    """
    t0 = time.perf_counter()
    try:
        seq, t_desc = fetch(
            addr, tokens, prefix_tokens=prefix_tokens, prefix_cache=prefix_cache,
            proof=proof, decode_weight_hash=_weight_hash(engine), prefix_spill=prefix_spill,
            cache_slots=cache_slots, cache_budget=cache_budget, cold_store=cold_store, pool=pool,
        )
    except admit.AdmissionError:
        raise
    except (OSError, ValueError) as e:
        raise PrefillError(f"prefill node {addr[0]}:{addr[1]}: {e}") from e
    t_kv = time.perf_counter()
    split = getattr(seq, "client_timing", None) or {}
    recurrent = recurrent_ok(seq)
    r = engine.remote(seq, n_gen)
    desc = seq.desc
    del seq
    threshold = getattr(engine, "q8_replay_margin", None)
    replay = {}
    if threshold is not None and any(
        desc.layer_format(which, layer).encoding == wire.Q8_0
        for layer in range(desc.n_layer) for which in (wire.K, wire.V)
    ):
        for i, gap in enumerate(r["margins"]):
            if gap is not None and not gap > threshold:
                # The response is buffered. Never replay from a suspect prefix.
                r = engine.local(tokens, n_gen)
                replay = {"local_replay_at": i, "prefill_ms": r["prefill_ms"]}
                break
    t_end = time.perf_counter()
    if proof is not None and replay:
        raise admit.AdmissionError("local replay; offload not admitted")
    fetch_overhead_s = t_kv - t0 - split.get("span_s", t_kv - t0)
    engine_import_s = until_token(t_kv, t_end, r["step_ms"], 0)
    import_s = engine_import_s + fetch_overhead_s
    dfast_s = sum(r["step_ms"]) / 1e3
    live = {
        "pfast_s": split.get("pfast_s", 0.0),
        "export_s": split.get("export_s", 0.0),
        "wire_s": split.get("wire_s", 0.0),
        "import_s": import_s,
        "dfast_s": dfast_s,
        "queue_s": queue_s,
        "overlap_s": overlap_s,
        "client_e2e_s": t_end - t0,
        "clocks_consistent": split.get("clocks_consistent") is True,
        "prompt_ids_equal": True,
        "recurrent_ok": recurrent,
        "decode_weight_hash": _weight_hash(engine),
    }
    if proof is not None:
        if engine_import_s < 0 or fetch_overhead_s < 0 or dfast_s < 0 or live["clocks_consistent"] is not True:
            raise admit.AdmissionError("unverified pair: producer clocks exceed the client wall")
        reason = admit.refusal(proof, prompt_tokens=len(tokens), live=live, complete=True)
        if reason:
            raise admit.AdmissionError(reason)
        admission = {"admitted": True, "reason": None, "live": live}
    else:
        admission = {"admitted": False, "reason": "unverified pair"}
    return {
        "tokens": r["tokens"],
        "margins": r["margins"],
        "kv_bytes": costmodel.stream_bytes(desc, CHUNK_TOKENS),
        "desc": desc.to_json().decode(),
        "admission": admission,
        "timings": {
            "ttft_s": until_token(t0, t_end, r["step_ms"], 0) if replay else t_desc - t0,
            "kv_s": t_kv - t0,
            "load_s": import_s,
            "ready_s": until_token(t0, t_end, r["step_ms"], 1) if n_gen > 1 else None,
            "total_s": t_end - t0,
            "step_ms": r["step_ms"],
            "prefill_node": desc.extra,
            "prefix_hit": bool(desc.wire_start),
            "engine": r.get("detail", {}),
            "client": live,
            **replay,
        },
    }


def run_local(engine, tokens, n_gen: int) -> dict:
    """Prefill and decode on this engine; ttft_s is the end of the prefill."""
    t0 = time.perf_counter()
    r = engine.local(tokens, n_gen)
    t_end = time.perf_counter()
    return {
        "tokens": r["tokens"],
        "margins": r["margins"],
        "timings": {
            "ttft_s": until_token(t0, t_end, r["step_ms"], 0),
            "ready_s": until_token(t0, t_end, r["step_ms"], 1) if n_gen > 1 else None,
            "total_s": t_end - t0,
            "step_ms": r["step_ms"],
            "prefill_ms": r["prefill_ms"],
        },
    }
