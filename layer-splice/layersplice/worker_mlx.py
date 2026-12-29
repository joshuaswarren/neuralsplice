"""LayerSplice mlx worker: one process owns a layer range on one device.

Input channel payloads:
  --first stage  -> token ids [1,S] u32 (embedded here)
  other stages   -> hidden    [1,S,D] fp32 (post-residual stream)
Output payloads:
  non-last stage -> hidden    [1,S,D] fp32
  --last stage   -> argmax id [1,1] u32 per input; when the input record's
                  flags carry SEND_LOGITS, an extra [1,1,V] fp16 payload
                  follows; with EXPORT_KV, 2*n_owned payloads (K,V per layer,
                  [n_kv,S,hd] bf16-bits records on the bf16 channel, layer
                  order) follow instead, streamed per layer as its forward
                  completes.
END_OF_SESSION on the last input record ends the worker.

--parts selects sub-layer components at post-residual handoff points:
  attn -> h += mixer(input_layernorm(h))            (owns KV or recurrent state)
  mlp  -> h += mlp(post_attention_layernorm(h))
  all  -> both, i.e. a whole transformer layer
"""

import argparse
import json
import os
import queue
import sys
import threading
import time

import numpy as np

try:
    from layersplice import mlx_hybrid_runtime, mlx_sushi_ports, suffix_spec
except ImportError:
    from . import mlx_hybrid_runtime, mlx_sushi_ports, suffix_spec

try:
    import mlx.core as mx
except ImportError:  # headless unit tests import the pure helpers only
    mx = None

END_OF_SESSION = 1
SEND_LOGITS = 2
EXPORT_KV = 4
VERIFY = 8
COMMIT = 16
RESET = 128
DRAFT = 32
NEXT_COMPANION = 64  # a second record follows: per-layer normed inputs
WANT_PIECES = 256
MANAGED = 1 << 20
MANAGED_DONE = DRAFT | VERIFY | COMMIT


def _is_linear_layer(layer):
    marked = getattr(layer, "is_linear", None)
    if marked is not None:
        return bool(marked)
    return (getattr(layer, "layer_type", None) == "linear_attention"
            or getattr(layer, "linear_attn", None) is not None
            or getattr(layer, "gated_delta_net", None) is not None)


def _inject(h, x, weights):
    # qwen4_exp stores the residual streams flattened on the hidden axis.
    return h + (x[..., None, :] * weights[..., None]).reshape(h.shape)


def _mlp_residual(layer, h):
    if hasattr(layer, "mlp_hyper_connection"):
        x, weights = layer.mlp_hyper_connection(h)
        return _inject(h, layer.mlp(x), weights)
    return h + layer.mlp(layer.post_attention_layernorm(h))


def _attention_residual(layer, h, mask, cache, linear, ids, conv_mask):
    if linear:
        mixer = getattr(layer, "linear_attn", None)
        if mixer is None:
            mixer = getattr(layer, "gated_delta_net", None)
        if mixer is None:
            raise RuntimeError("split linear attention requires linear_attn or gated_delta_net")
    else:
        mixer = layer.self_attn
    if hasattr(layer, "attn_hyper_connection"):
        if layer.ple is not None:
            h = h + layer.ple(h, ids, cache, mask=conv_mask)
        x, weights = layer.attn_hyper_connection(h)
        return _inject(h, mixer(x, mask, cache), weights)
    return h + mixer(layer.input_layernorm(h), mask, cache)


def _is_moe_mlp(m):
    return getattr(m, "switch_mlp", None) is not None


def _std_route_moe(m):
    # top-k softmax routing as in mlx-lm qwen3_moe/qwen3_next; group-limited
    # gates (deepseek_v2/v3 MoEGate) need their own replication
    return (_is_moe_mlp(m) and hasattr(m, "gate") and hasattr(m, "top_k")
            and hasattr(m, "norm_topk_prob"))


def _moe_routed(m, x):
    """The routed half of a standard top-k SparseMoeBlock on normed input x,
    replicating mlx_lm qwen3_moe/qwen3_next verbatim."""
    gates = mx.softmax(m.gate(x), axis=-1, precise=True)
    k = m.top_k
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if m.norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    y = m.switch_mlp(x, inds)
    return (y * scores[..., None]).sum(axis=-2)

_NP_DTYPE = {1: np.float16, 2: np.uint16, 3: np.float32, 4: np.uint32}


def _frame_array(reader, dtype_code, timeout_s):
    buf, shape, flags, end = reader.recv_frame(int(timeout_s * 1e9))
    return np.frombuffer(buf, dtype=_NP_DTYPE[dtype_code]).reshape(shape), flags, end


def _imported_layers(records, caches):
    """(K, V) of each owned layer from the records of a --chan-kv-in stream; ValueError when it is not one whole prefix.

    The upstream stage sends K then V of every layer, [heads, tokens, dim], once per forward. A cache holds no arrays
    before its first forward, so there is no shape in it to compare with: the records are checked against each other."""
    for j, c in enumerate(caches):
        if type(c).__name__ != "KVCache":
            raise ValueError(f"kv import: layer {j} has a {type(c).__name__}, not a plain KVCache")
    n = 2 * len(caches)
    if not records or len(records) % n:
        raise ValueError(f"kv import: {len(records)} records are not K and V of {len(caches)} layers")
    parts = [records[i::n] for i in range(n)]
    if any(r.ndim != 3 or r.shape[::2] != p[0].shape[::2] for p in parts for r in p):
        raise ValueError("kv import: the records of one tensor differ in heads or width")
    joined = [np.concatenate(p, axis=1) for p in parts]
    heads, tokens = joined[0].shape[:2]
    for i, a in enumerate(joined):
        if a.shape[:2] != (heads, tokens):
            raise ValueError(f"kv import: layer {i // 2} {'KV'[i % 2]} holds {a.shape[:2]} heads and tokens, "
                             f"layer 0 K holds {(heads, tokens)}")
    return list(zip(joined[::2], joined[1::2], strict=True))


def _commit_trim(arr, caches):
    n_trim = int(np.asarray(arr).reshape(-1)[0])
    for c in caches:
        if getattr(c, "is_trimmable", lambda: False)():
            c.trim(n_trim)


_UntrimLedger = mlx_hybrid_runtime.BoundedUntrimLedger


def _produce(writer, arr, flags=0, end=False):
    arr = np.ascontiguousarray(arr)
    writer.send_frame(arr.tobytes(), tuple(arr.shape),
                      flags | (END_OF_SESSION if end else 0))


def _greedy_top(normed, lm_head, *, verify_rows: bool = False):
    top, _logits = mlx_sushi_ports.greedy_lm_head_ids(
        normed, lm_head, verify_rows=verify_rows)
    return np.asarray(top).astype(np.uint32), _logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", required=True, help="lo:hi (exclusive)")
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--last", action="store_true")
    ap.add_argument("--session", required=True)
    ap.add_argument("--chan-in", required=True)
    ap.add_argument("--chan-out", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--ready-file", default="")
    ap.add_argument("--chan-kv", default="",
                    help="export owned layers' K/V here on EXPORT_KV flag")
    ap.add_argument("--chan-kv-in", default="",
                    help="import owned layers' K/V from here before ready")
    ap.add_argument("--loaded-file", default="",
                    help="touch after model load + warmup, before kv import")
    ap.add_argument("--parts", default="all",
                    choices=["all", "attn", "mlp",
                             "shared_expert", "routed_experts", "sampler"],
                    help="sub-layer components this stage computes "
                         "(post-residual handoff points)")
    ap.add_argument("--terminal-hidden", action="store_true",
                    help="emit just the residual to splice-core; stop KV controls here")
    ap.add_argument("--capabilities", action="store_true",
                    help="print this engine's composable cut-point manifest "
                         "for the loaded model as JSON and exit")
    ap.add_argument("--hop", action="store_true",
                    help="per-layer component ping-pong: one mailbox record "
                         "per (layer, component) instead of per stage")
    ap.add_argument("--chan-hop-in", default="",
                    help="consume post-sibling-component h here (hop mode)")
    ap.add_argument("--chan-hop-out", default="",
                    help="emit post-component h for non-final layers (hop mode)")
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"],
                    help="mx device this worker's layers run on")
    ap.add_argument("--draft-spec", default="", choices=["", "suffix"],
                    help="answer MANAGED rounds with drafts from this request and earlier answers")
    ap.add_argument("--draft-corpus-tokens", type=int, default=suffix_spec.CORPUS_TOKENS,
                    help="tokens of earlier answers to draft from (0: this request only)")
    ap.add_argument("--draft-length", default="adaptive", choices=["adaptive", "full"],
                    help="verify as much of a draft as pays on this host, or all of it")
    ap.add_argument("--prefill-step-size", type=int,
                    default=mlx_hybrid_runtime.env_int(
                        "LS_MLX_PREFILL_STEP", mlx_hybrid_runtime.DEFAULT_PREFILL_STEP),
                    help="chunk width for long monolith prefills (0 disables chunking)")
    ap.add_argument("--no-prefix-reuse", action="store_true",
                    help="disable lazy-RESET prefix reuse across requests")
    ap.add_argument("--untrim-window", type=int,
                    default=mlx_hybrid_runtime.env_int(
                        "LS_MLX_UNTRIM_SNAPS", mlx_hybrid_runtime.DEFAULT_RECENT_SNAPS, minimum=1),
                    help="max recent untrimmable recurrent-state rollback snapshots")
    args = ap.parse_args()
    if args.hop and args.parts not in ("attn", "mlp"):
        ap.error("--hop dispatches only attn|mlp")
    lo, hi = [int(x) for x in args.layers.split(":")]
    if args.terminal_hidden and (args.last or args.hop or args.parts not in ("attn", "all")):
        ap.error("--terminal-hidden requires a non-last attention or full stage")
    if args.parts == "sampler" and (not args.last or args.first or args.chan_kv or args.chan_kv_in):
        ap.error("sampler requires --last and hidden input, without KV channels")

    import mlx_lm
    import mlx_lm.models.cache as mcache
    from mlx_lm.models.base import create_attention_mask

    from layersplice import mailbox as mb

    try:
        from mlx_lm.models.base import create_ssm_mask
    except ImportError:
        create_ssm_mask = None

    if args.device == "cpu":
        mx.set_default_device(mx.cpu)
    model, tok = mlx_lm.load(args.model)
    lm = model if hasattr(model, "model") else model.language_model
    eog_ids = getattr(tok, "eos_token_ids", None) or {tok.eos_token_id}
    if not args.capabilities:
        print("model loaded", flush=True)
    layers = lm.model.layers
    assert 0 <= lo < hi <= len(layers)
    owned = layers[lo:hi]
    linear_layers = [_is_linear_layer(layer) for layer in owned]
    ssm_idx = next((i for i, linear in enumerate(linear_layers) if linear), None)
    fa_idx = next((i for i, linear in enumerate(linear_layers) if not linear), None)
    qwen4 = hasattr(lm.model, "hyper_connection_mixer")
    hybrid = qwen4 or ssm_idx is not None or any(hasattr(layer, "is_linear") for layer in owned)
    kv_only = not qwen4 and ssm_idx is None
    if args.draft_spec and (hybrid or not (args.first and args.last) or len(owned) != len(layers)
                            or args.parts != "all" or args.hop):
        # A recurrent state cannot drop the rows of a rejected draft.
        ap.error("--draft-spec needs the whole model in this worker, without recurrent layers")
    if args.parts == "sampler" and (hi != len(layers) or hi - lo != 1 or hybrid):
        ap.error("sampler needs the final single non-hybrid layer index")
    if args.terminal_hidden and (hi != len(layers) or
                                 (args.parts == "attn" and (hi - lo != 1 or hybrid))):
        ap.error("terminal hidden output must be final; split attention owns one non-hybrid layer")

    if args.capabilities:
        moe_idx = [lo + i for i, layer in enumerate(owned)
                   if _is_moe_mlp(getattr(layer, "mlp", None))]
        shared_idx = [lo + i for i, layer in enumerate(owned)
                      if hasattr(getattr(layer, "mlp", None), "shared_expert")]
        routed_idx = [lo + i for i, layer in enumerate(owned)
                      if _std_route_moe(getattr(layer, "mlp", None))]
        state = []
        if fa_idx is not None:
            state.append("paired KV caches" if qwen4 else "KV cache")
        if ssm_idx is not None:
            state.append("recurrent state")
        man = {
            "engine": os.environ.get("LS_ENGINE", "?"),
            "worker": os.path.basename(__file__),
            "model": args.model,
            "layers_owned": [lo, hi],
            "moe_layers": moe_idx,
            "cut_points": {
                "embed": {"stage": "--first", "in": "u32 [1,S] token ids"},
                "layer_range": {"stage": "--layers lo:hi", "n_owned": hi - lo},
                "attn": {"parts": "attn", "owns": " and ".join(state),
                         "emits": "NEXT_COMPANION post-attn residuals "
                                  "when owned layers are MoE"},
                "mlp": {"parts": "mlp"},
                "shared_expert": {"parts": "shared_expert",
                                  "layers": shared_idx or "none in range"},
                "routed_experts": {"parts": "routed_experts",
                                   "layers": routed_idx or "none in range",
                                   "gate": "standard top-k softmax only",
                                   "reads": "NEXT_COMPANION post-attn "
                                            "residuals or inline norm"},
                "lm_head": {"stage": "--last",
                            "emits": "argmax u32 (+fp16 logits on SEND_LOGITS)"},
                "sample": {"modes": ["greedy-argmax"]},
                "kv_export": {"chan": "--chan-kv", "flag": "EXPORT_KV"} if kv_only else False,
                "kv_import": {"chan": "--chan-kv-in"} if kv_only else False,
                # A managed-decode claim needs a receipt
                # (real offered/accepted + lossless verify parity). None
                # exists for this adapter, so draft/verify are explicit
                # refusals here — the DRAFT/VERIFY wire ops still exist and
                # the driver may self-draft, but the ADAPTER does not
                # advertise managed decode.
                "draft": False,
                "verify": False,
                "commit": {"flag": "COMMIT", "effect": "KV/state rollback"},
                "hop": {"parts": ["attn", "mlp"]},
            },
            "composition": {
                "order": ["embed", "attn", "shared_expert",
                          "routed_experts", "mlp", "lm_head"],
                "expert_exactness": "expert parts reproduce monolithic "
                    "MoE output when they read the companion's per-layer "
                    "post-attn residuals (each contribution uses the same "
                    "normed input the monolith used)",
            },
        }
        if qwen4:
            man["cut_points"]["shared_expert"] = man["cut_points"]["routed_experts"] = False
            man["composition"] = {"order": ["embed", "attn", "mlp", "lm_head"]}
        print(json.dumps(man, indent=1))
        return
    if not kv_only and (args.chan_kv or args.chan_kv_in):
        ap.error("KV-only handoff cannot carry recurrent state or paired KV caches")
    if qwen4 and args.parts in ("shared_expert", "routed_experts"):
        ap.error("Qwen4 hyper-connections require the complete MLP")
    if qwen4 and not args.first and args.parts in ("all", "attn") and any(layer.ple is not None for layer in owned):
        ap.error("Qwen4 PLE requires --first: hidden-only frames lack token IDs")

    def make_caches():
        return mcache.make_prompt_cache(model)[lo:hi] if hybrid else [mcache.KVCache() for _ in owned]

    caches = make_caches()
    # caches that can't trim (hybrid GDN ArraysCache) get per-position
    # state snapshots so COMMIT trims roll them back cleanly
    untrim = _UntrimLedger(caches)
    lm_head = getattr(lm, "lm_head", None)
    if args.last and lm_head is None:
        emb = lm.model.embed_tokens
        if hasattr(emb, "as_linear"):
            lm_head = emb.as_linear
        else:
            def lm_head(x):
                return x @ emb.weight.T  # tied embeddings

    out_ch = mb.ChannelWriter.attach(args.session, args.chan_out, timeout_s=120)
    kv_ch = (mb.ChannelWriter.attach(args.session, args.chan_kv, timeout_s=120)
             if args.chan_kv else None)
    # repatriation target opens its KV inbox first; in_ch opens AFTER the
    # import so its consumer cursor starts at the live write position.
    kv_in = (mb.ChannelReader.open(args.session, args.chan_kv_in, timeout_s=120)
             if args.chan_kv_in else None)

    stats = {"engine": os.environ.get("LS_ENGINE", "?"),
             "layers": [lo, hi], "parts": args.parts, "chunks": []}

    # model's native activation dtype (bf16 here); channel payloads are fp32
    h_dtype = lm.model.embed_tokens(mx.array([[1]])).dtype
    print("channels open, h_dtype", h_dtype, flush=True)

    def embed(ids):
        h = lm.model.embed_tokens(ids)
        return mx.tile(h, (1, 1, lm.model.hc)) if qwen4 else h

    def stage_input(arr):
        if args.first:
            ids = mx.array(arr.reshape(1, -1))
            return embed(ids), ids
        return mx.array(arr).astype(h_dtype), None

    def normalize(h):
        return lm.model.hyper_connection_mixer(h) if qwen4 else lm.model.norm(h)

    def _step(layer, c, h, mask, linear, ids, conv_mask, comp_x=None):
        """One layer's contribution for this stage's parts.
        Returns (h, post-attn residual or None for the companion record)."""
        comp_h = None
        if args.parts in ("all", "attn"):
            h = _attention_residual(layer, h, mask, c, linear, ids, conv_mask)
            comp_h = h
        if args.parts in ("all", "mlp"):
            h = _mlp_residual(layer, h)
        if args.parts in ("shared_expert", "routed_experts"):
            m = layer.mlp
            # the companion's per-layer post-attn residual keeps expert
            # contributions on the exact input the monolith used; without
            # it the residual stream is normed inline (exact only directly
            # after an attn stage)
            x = layer.post_attention_layernorm(
                comp_x if comp_x is not None else h)
            if _is_moe_mlp(m):
                if args.parts == "shared_expert":
                    if hasattr(m, "shared_expert"):
                        h = h + mx.sigmoid(m.shared_expert_gate(x)) \
                            * m.shared_expert(x)
                    # else: qwen3_moe-style blocks have no shared expert
                else:
                    if not _std_route_moe(m):
                        raise RuntimeError(
                            "routed_experts: MoE gate is not standard "
                            "top-k softmax; needs its own replication")
                    h = h + _moe_routed(m, x)
            else:
                h = h + m(x)
        return h, comp_h

    def recurrent_mask(h, cache):
        if create_ssm_mask is not None:
            return create_ssm_mask(h, cache)
        # Some MLX-LM versions only expose the mask on the recurrent cache.
        make_mask = getattr(cache, "make_mask", None)
        return make_mask(h.shape[1]) if make_mask is not None else None

    def masks(h, cache_list):
        # Build each mask from its own cache type before any layer updates it.
        fa_mask = ssm_mask = None
        if args.parts in ("all", "attn"):
            if fa_idx is not None:
                cache = cache_list[fa_idx]
                fa_mask = create_attention_mask(h, cache[0] if qwen4 else cache)
            if ssm_idx is not None:
                ssm_mask = recurrent_mask(h, cache_list[ssm_idx])
        return fa_mask, ssm_mask

    def fwd(h, cache_list, comp=None, *, ids=None, export_q=None):
        fa_mask, ssm_mask = masks(h, cache_list)
        comps = []
        for li, (layer, c, linear) in enumerate(zip(owned, cache_list, linear_layers, strict=True)):
            mask = ssm_mask if linear else fa_mask
            if hybrid and args.parts == "all":
                # Preserve the native decoder layer for whole-layer stages.
                h = (layer(h, mask=fa_mask, conv_mask=ssm_mask, cache=c, ids=ids)
                     if qwen4 else layer(h, mask, c))
            else:
                # Expert stages can read the upstream per-layer residual.
                cx = mx.array(comp[li]).astype(h_dtype) if comp is not None else None
                h, comp_h = _step(layer, c, h, mask, linear, ids, ssm_mask, cx)
                comps.append(comp_h)
            if export_q is not None and args.parts in ("all", "attn"):
                mx.eval(c.keys, c.values)  # schedule rows before export reads them
                export_q.put(c)
        return h, comps

    # warmup: compile every op in the owned span before the timed arm,
    # at both decode (S=4) and chunk-ish (S=128) shapes.
    for ws in (4, 128):
        warm = make_caches()
        ids = mx.array([[1] * ws])
        hw, _ = fwd(embed(ids), warm, ids=ids)
        if args.last:
            mx.eval(lm_head(normalize(hw[:, -1:, :])))
        mx.eval(hw)
        del warm
        print("warmup done S=", ws, flush=True)

    managed = None
    if args.draft_spec:
        def target(ids):
            h = lm.model.embed_tokens(mx.array([ids]))
            h, _ = fwd(h, caches)
            logits = lm_head(lm.model.norm(h))
            top = mx.argmax(logits, axis=-1, keepdims=True)
            others = mx.put_along_axis(logits, top, mx.array(-mx.inf, dtype=logits.dtype), axis=-1)
            margin = mx.take_along_axis(logits, top, axis=-1).squeeze(-1) - others.max(axis=-1)
            return top, margin.astype(mx.float32)

        def drop(n):
            for c in caches:
                c.trim(n)
        managed = suffix_spec.ManagedSuffix(mx, target, drop, args.draft_corpus_tokens)
        managed.text.warm()
        if args.draft_length == "adaptive":
            managed.calibrate()
            print("pass time by rows, us:", [round(us) for us in managed.length.pass_us], flush=True)

    if args.loaded_file:
        with open(args.loaded_file, "w") as f:
            f.write("1")

    if kv_in is not None:
        # repatriated KV streams incrementally: records arrive chunk-major —
        # for each upstream forward, 2*n_owned records (K then V per layer,
        # [n_kv,s_i,hd] u16 records carrying bf16 bits). An EOS sentinel ends
        # the stream; per-layer parts concat along the S axis.
        t_kv = time.perf_counter()
        records = []
        while True:
            rec, _flags, end = _frame_array(kv_in, kv_in.info.dtype, 600.0)
            if end:
                break
            records.append(rec)
        # every record is checked before the first cache changes
        for c, (kk, vv) in zip(caches, _imported_layers(records, caches), strict=True):
            c.keys = mx.array(kk).view(h_dtype).reshape(1, *kk.shape)
            c.values = mx.array(vv).view(h_dtype).reshape(1, *vv.shape)
            c.offset = int(kk.shape[1])
        mx.eval(caches[0].keys, caches[0].values)
        print("kv imported, offset", caches[0].offset, "in",
              round(time.perf_counter() - t_kv, 3), "s", flush=True)

    in_ch = mb.ChannelReader.open(args.session, args.chan_in, timeout_s=120,
                                  skip_existing=kv_in is not None)
    hop_in = (mb.ChannelReader.open(args.session, args.chan_hop_in,
                                    timeout_s=120)
              if args.chan_hop_in else None)
    hop_out = (mb.ChannelWriter.attach(args.session, args.chan_hop_out,
                                       timeout_s=120)
               if args.chan_hop_out else None)

    if args.ready_file:
        with open(args.ready_file, "w") as f:
            f.write("1")

    if args.hop:
        # Per-layer ping-pong: every in_ch record is one layer's post-sibling
        # hidden state. flags (incl. END_OF_SESSION) forward verbatim on every
        # hop record; the session ends when the last layer's record of the
        # last forward carries it.
        n = len(owned)
        while True:
            if args.parts == "attn":
                arr, flags, end = _frame_array(in_ch, in_ch.info.dtype, 600.0)
                t0 = time.perf_counter()
                if flags & (COMMIT | RESET):
                    trim = arr.view(np.uint32)
                    _commit_trim(trim, caches)
                    untrim.rollback(int(trim.reshape(-1)[0]))
                    if end:
                        break
                    continue
                h, ids = stage_input(arr)
                untrim.note(int(h.shape[1]))
                fa_mask, conv_mask = masks(h, caches)
                for i, (layer, c, linear) in enumerate(zip(owned, caches, linear_layers, strict=True)):
                    mask = conv_mask if linear else fa_mask
                    h = _attention_residual(layer, h, mask, c, linear, ids, conv_mask)
                    mx.eval(h)
                    _produce(out_ch, np.asarray(h.astype(mx.float32)),
                             flags=flags)
                    if i < n - 1:
                        h2, _f, _e = _frame_array(hop_in, hop_in.info.dtype,
                                                  600.0)
                        h = mx.array(h2).astype(h_dtype)
                stats["chunks"].append(
                    {"S": int(h.shape[1]),
                     "ms": round((time.perf_counter() - t0) * 1e3, 2)})
                if kv_ch is not None and flags & EXPORT_KV:
                    # .view(uint16) preserves bits, it does not convert fp16
                    # to bf16: record the native dtype so the receiver
                    # negotiates dtype 1 explicitly instead of assuming 2.
                    stats["kv_export_dtype"] = str(h_dtype)
                    with mx.stream(mx.gpu):
                        for c in caches:
                            _produce(kv_ch, np.asarray(
                                c.keys[0, :, :c.offset].view(mx.uint16)))
                            _produce(kv_ch, np.asarray(
                                c.values[0, :, :c.offset].view(mx.uint16)))
                        _produce(kv_ch, np.zeros(1, dtype=np.uint16),
                                 end=True)
                if end:
                    break
            else:  # parts == "mlp" (all+hop is meaningless)
                ended = False
                t0 = time.perf_counter()
                for i, layer in enumerate(owned):
                    h2, flags, end = _frame_array(in_ch, in_ch.info.dtype,
                                                  600.0)
                    if flags & (COMMIT | RESET):
                        _commit_trim(h2.view(np.uint32), caches)
                        ended = end
                        break
                    h = mx.array(h2).astype(h_dtype)
                    h = _mlp_residual(layer, h)
                    mx.eval(h)
                    if i < n - 1:
                        _produce(hop_out, np.asarray(h.astype(mx.float32)),
                                 flags=flags)
                    else:
                        ended = end
                        if args.last:
                            normed = normalize(h[:, -1:, :])
                            top, logits = _greedy_top(normed, lm_head)
                            if flags & SEND_LOGITS:
                                mx.eval(logits)
                            _produce(out_ch, top.reshape(1, 1, 1), flags=flags)
                            if flags & SEND_LOGITS:
                                _produce(out_ch, np.asarray(
                                    logits.astype(mx.float16)))
                        else:
                            _produce(out_ch,
                                     np.asarray(h.astype(mx.float32)),
                                     flags=flags)
                if not flags & (COMMIT | RESET):
                    stats["chunks"].append(
                        {"S": int(h.shape[1]),
                         "ms": round((time.perf_counter() - t0) * 1e3, 2)})
                if ended:
                    break
        if args.report:
            with open(args.report, "w") as f:
                json.dump(stats, f)
        return

    untrim.max_recent_snaps = max(1, int(args.untrim_window))
    prefix_mgr = mlx_hybrid_runtime.HybridPrefixManager(
        enabled=(
            args.first and args.last and args.parts == "all"
            and kv_in is None
            and not args.no_prefix_reuse
            and mlx_hybrid_runtime.env_bool("LS_MLX_PREFIX_REUSE", True)
        ),
        prefill_step=args.prefill_step_size,
    )

    while True:
        arr, flags, end = _frame_array(in_ch, in_ch.info.dtype, 600.0)
        comp = None
        if flags & NEXT_COMPANION:
            # every consumer drains the companion; only expert parts read it
            comp, _cf, end = _frame_array(in_ch, in_ch.info.dtype, 600.0)
            flags &= ~NEXT_COMPANION
        t0 = time.perf_counter()
        if flags & (COMMIT | RESET):
            # Hidden channels carry the same raw u32 control word as token channels.
            n_trim = int(arr.view(np.uint32).reshape(-1)[0])
            prefix_mgr.on_reset_or_commit(flags, RESET, n_trim, caches, untrim, managed)
            if not args.last and not args.terminal_hidden:
                _produce(out_ch, arr, flags=flags, end=end)
            if end:
                break
            continue
        if (args.first and args.last and args.parts == "all" and comp is None
                and not (flags & (MANAGED | DRAFT | VERIFY | EXPORT_KV))):
            top, extra, ran_rows = mlx_hybrid_runtime.run_monolith_step(
                mx, embed, normalize, lm_head, fwd,
                caches, untrim, prefix_mgr, arr,
                send_logits=bool(flags & SEND_LOGITS),
                managed=managed,
            )
            stats["chunks"].append(
                {"S": ran_rows, "ms": round((time.perf_counter() - t0) * 1e3, 2)})
            for index, token in enumerate(top.flat, 1):
                if int(token) in eog_ids:
                    flags |= index << 16
                    break
            _produce(out_ch, top.reshape(1, 1, 1), flags=flags, end=end)
            if extra is not None:
                _produce(out_ch, extra)
            if end:
                break
            continue
        prefix_mgr.flush_pending_reset(caches, untrim)
        prefix_mgr.invalidate()
        if flags & MANAGED and managed:
            anchor, k = (int(x) for x in arr.reshape(-1)[:2])
            tokens, counters = managed.round(anchor, k)
            eog = next((i for i, t in enumerate(tokens, 1) if t in eog_ids), 0)
            _produce(out_ch, np.array(tokens, dtype=np.uint32).reshape(1, -1, 1),
                     flags=flags & WANT_PIECES | MANAGED_DONE | eog << 16)
            _produce(out_ch, np.array(counters, dtype=np.uint32).reshape(1, -1, 1), end=end)
            stats["chunks"].append(
                {"S": counters[2], "ms": round((time.perf_counter() - t0) * 1e3, 2)})
            if end:
                break
            continue
        if flags & DRAFT:
            # autoregressive K-step draft in-worker: ingest anchor, emit K
            # argmaxes as one record (1,K,1). KV ends
            # at drafts[-2], same bookkeeping as the serial-ingest path.
            vals = np.asarray(arr).reshape(-1)
            t, k = int(vals[0]), int(vals[1])
            if not 0 < k <= out_ch.info.capacity // 4:
                raise ValueError("DRAFT length exceeds output capacity")
            drafts = []
            for _ in range(k):
                ids = mx.array([[t]])
                untrim.note(1)
                h, _ = fwd(embed(ids), caches, ids=ids)
                mx.eval(h)
                normed = normalize(h[:, -1:, :])
                top, _ = _greedy_top(normed, lm_head)
                t = int(top.reshape(-1)[0])
                drafts.append(t)
            _produce(out_ch, np.asarray(drafts, dtype=np.uint32).reshape(1, k, 1), end=end)
            stats["chunks"].append(
                {"S": k, "ms": round((time.perf_counter() - t0) * 1e3, 2)})
            if end:
                break
            continue
        h, ids = stage_input(arr)
        if managed:
            managed.feed(arr.reshape(-1))
        # A COMMIT can land on any verified row, and a recurrent state cannot drop rows:
        # one forward per row leaves a checkpoint at each of them.
        by_row = bool(flags & VERIFY and untrim.caches)
        if by_row:
            untrim.max_recent_snaps = max(untrim.max_recent_snaps, int(h.shape[1]))
        else:
            untrim.note(int(h.shape[1]))
        export_q = None
        if kv_ch is not None and flags & EXPORT_KV:
            # KV readback on B60 (~50 MB/s) serializes against its own compute
            # queue, so per-forward streaming slows prefill 4x (measured:
            # 202 vs 856 tok/s). Burst export once, during the flag-token
            # forward — the tail is C's residual import.
            # On Darwin a second thread calling into MLX races Metal's
            # command-encoder coalescing (objc_msgSend PAC crash inside
            # get_command_encoder), so the export stays on the main thread.
            export_q = None if sys.platform == "darwin" else queue.Queue()

            def exporter(pending):
                t_kv = time.perf_counter()
                n_rec = 0
                # mlx GPU ops are thread-bound: bind a stream for this thread
                with mx.stream(mx.gpu):
                    while True:
                        c = pending.get()
                        if c is None:
                            break
                        _produce(kv_ch, np.asarray(
                            c.keys[0, :, :c.offset].view(mx.uint16)))
                        _produce(kv_ch, np.asarray(
                            c.values[0, :, :c.offset].view(mx.uint16)))
                        n_rec += 2
                # EOS sentinel closes the repatriated stream
                _produce(kv_ch, np.zeros(1, dtype=np.uint16),
                         end=True)
                print(f"kv exported {n_rec} recs in",
                      round(time.perf_counter() - t_kv, 3), "s", flush=True)

            if export_q is not None:
                ex_t = threading.Thread(target=exporter, args=(export_q,), daemon=True)
                ex_t.start()

        if by_row:
            steps = []
            for i in range(int(h.shape[1])):
                untrim.note(1)
                steps.append(fwd(h[:, i:i + 1], caches, None if comp is None else comp[..., i:i + 1, :],
                                 ids=None if ids is None else ids[:, i:i + 1]))
                mx.eval(steps[-1][0])
            h = mx.concatenate([row for row, _ in steps], axis=1)
            comps = [None if c[0] is None else mx.concatenate(c, axis=1)
                     for c in zip(*(c for _, c in steps), strict=True)]
        else:
            h, comps = fwd(h, caches, comp, ids=ids, export_q=export_q)
        mx.eval(h)
        stats["chunks"].append(
            {"S": int(h.shape[1]), "ms": round((time.perf_counter() - t0) * 1e3, 2)})

        if args.last:
            normed = normalize(h if flags & VERIFY else h[:, -1:, :])
            top, logits = _greedy_top(normed, lm_head, verify_rows=bool(flags & VERIFY))
            if flags & SEND_LOGITS:
                mx.eval(logits)
            for index, token in enumerate(top.flat, 1):
                if int(token) in eog_ids:
                    flags |= index << 16
                    break
            if flags & VERIFY:
                # speculative verify: per-position argmaxes, then a commit
                # record carrying the count of speculative KV rows to trim
                _produce(out_ch, top.reshape(1, -1), flags=flags)
                if flags & SEND_LOGITS:
                    # per-position top-2 logit margin (tie-flip probe; mx.topk is unordered)
                    top2 = mx.topk(logits, k=2, axis=-1)
                    gaps = abs(top2[..., 0] - top2[..., 1]).astype(mx.float16)
                    mx.eval(gaps)
                    _produce(out_ch, np.asarray(gaps).reshape(1, -1))
                # A routed sampler owns no KV; the next frame may use another arm.
                if args.parts == "sampler":
                    if end:
                        break
                    continue
                tarr, _tf, tend = _frame_array(in_ch, in_ch.info.dtype, 600.0)
                n_trim = int(tarr.view(np.uint32).reshape(-1)[0])
                for c in caches:
                    if getattr(c, "is_trimmable", lambda: False)():
                        c.trim(n_trim)
                untrim.rollback(n_trim)
                prefix_mgr.on_trim(n_trim)
                if managed:
                    managed.rewind(n_trim)
                if tend:
                    break
            else:
                _produce(out_ch, top.reshape(1, 1, 1), flags=flags, end=end)
                if flags & SEND_LOGITS:
                    _produce(out_ch, np.asarray(logits.astype(mx.float16)))
                if flags & EXPORT_KV and export_q is not None:
                    export_q.put(None)
                    ex_t.join()
                    break  # hand the channel's consumer role to the decode stage
        else:
            emit_comp = (not args.terminal_hidden and any(c is not None for c in comps)
                       and any(_is_moe_mlp(layer.mlp) for layer in owned))
            _produce(out_ch, np.asarray(h.astype(mx.float32)),
                     flags=flags | (NEXT_COMPANION if emit_comp else 0),
                     end=False if emit_comp else end)
            if emit_comp:
                # companion: [n_owned,S,D] post-attn residuals; carries the
                # stream-end flag since it is the last record of the pair
                _produce(out_ch, np.asarray(
                    mx.stack(comps).astype(mx.float32)), end=end)

        if kv_ch is not None and (flags & EXPORT_KV) and export_q is None:
            # Synchronous export (Darwin: no exporter thread, see above).
            t_kv = time.perf_counter()
            for c in caches:
                mx.eval(c.keys, c.values)
                _produce(kv_ch, np.asarray(
                    c.keys[0, :, :c.offset].view(mx.uint16)))
                _produce(kv_ch, np.asarray(
                    c.values[0, :, :c.offset].view(mx.uint16)))
            _produce(kv_ch, np.zeros(1, dtype=np.uint16), end=True)
            print(f"kv exported {2 * len(caches)} recs in",
                  round(time.perf_counter() - t_kv, 3), "s", flush=True)
            if args.last:
                break  # hand the channel's consumer role to the decode stage

        if end:
            break

    if args.report:
        stats["prefix_cache"] = prefix_mgr.stats()
        with open(args.report, "w") as f:
            json.dump(stats, f)


if __name__ == "__main__":
    main()
