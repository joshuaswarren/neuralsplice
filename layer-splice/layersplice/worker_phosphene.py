"""LayerSplice phosphene worker: one process owns a layer range on one device.

Drives the Phosphene panel's MLX stacks — its bundled Gemma-3 text encoder
(mlx_vlm's Gemma3ForConditionalGeneration, or any plain mlx_lm checkpoint)
— as a LayerSplice stage on the frozen LSP1 SHM mailbox. macOS only: the
panel pins mlx==0.31.1 inside its own venv, so the harness spawns this file
under that interpreter (adapters.py "py" + env), never the system python.

Input channel payloads (mirrors worker_mlx.py):
  --first stage  -> token ids [1,S] u32 (embedded here)
  other stages   -> hidden    [1,S,D] fp32 (post-residual stream)
Output payloads:
  non-last stage -> hidden    [1,S,D] fp32
  --last stage   -> argmax id [1,1,1] u32 per input; when the input record's
                  flags carry SEND_LOGITS, an extra [1,1,V] fp16 payload
                  follows; with EXPORT_KV, 2*n_owned payloads (K,V per layer,
                  [n_kv,S,hd] bf16-bits records on the bf16 channel, layer
                  order) follow instead, streamed per layer as its forward
                  completes.
END_OF_SESSION on the last input record ends the worker.

--parts selects sub-layer components at post-residual handoff points:
  attn -> h += self_attn(input_layernorm(h))        (owns the KV cache)
  mlp  -> h += mlp(post_attention_layernorm(h))
  norm -> output_norm + lm_head on the last record  (the "norm+head" tail
          the component profile splits out; mid-stream records pass
          through unchanged so a norm stage can also sit at a layer seam)
  all  -> attn + mlp, i.e. a whole transformer layer
"""

import argparse
import json
import os
import queue
import sys
import threading
import time

import numpy as np

END_OF_SESSION = 1
SEND_LOGITS = 2
EXPORT_KV = 4

_NP_DTYPE = {1: np.float16, 2: np.uint16, 3: np.float32, 4: np.uint32}


def _frame_array(reader, dtype_code, timeout_s):
    buf, shape, flags, end = reader.recv_frame(int(timeout_s * 1e9))
    return np.frombuffer(buf, dtype=_NP_DTYPE[dtype_code]).reshape(shape), flags, end


def _produce(writer, arr, flags=0, end=False):
    arr = np.ascontiguousarray(arr)
    writer.send_frame(arr.tobytes(), tuple(arr.shape),
                      flags | (END_OF_SESSION if end else 0))


def _core(model):
    """The decoder stack under whatever wrapper a checkpoint loads as.

    mlx_lm's Model exposes .model.layers/.norm and .embed_tokens; mlx_vlm's
    Gemma3ForConditionalGeneration nests the same stack at
    .language_model.model. Other VLM wrappers keep it one level shallower.
    """
    for path in ("model", "language_model.model", "language_model"):
        node = model
        for attr in path.split("."):
            node = getattr(node, attr, None)
        if node is not None and hasattr(node, "layers") and hasattr(node, "norm"):
            return node
    raise AttributeError(f"no decoder stack found on {type(model).__name__}")


def _lm_head(model, core):
    head = getattr(model, "lm_head", None)
    if head is not None:
        return head
    # tied embeddings: Gemma's text stack shares embed_tokens with the head
    emb = core.embed_tokens
    if hasattr(emb, "as_linear"):
        return emb.as_linear
    return lambda x: x @ emb.weight.T


def _load(model_path):
    """mlx_lm for plain checkpoints; mlx_vlm for the conditional-generation
    wrapper Phosphene ships for gemma-3-12b-it."""
    try:
        import mlx_lm
        model, _tok = mlx_lm.load(model_path)
        return model
    except Exception:
        import mlx_vlm
        model, _proc = mlx_vlm.load(model_path)
        return model



def apply_attn_block(layer, h, mask, cache):
    """Apply one attention sub-block, honoring Gemma-3's 4-norm post_attention_layernorm."""
    out = layer.self_attn(layer.input_layernorm(h), mask, cache)
    if hasattr(layer, "pre_feedforward_layernorm"):
        out = layer.post_attention_layernorm(out)
    return h + out


def apply_mlp_block(layer, h):
    """Apply one MLP sub-block, honoring Gemma-3's pre/post_feedforward_layernorm."""
    if hasattr(layer, "pre_feedforward_layernorm"):
        out = layer.mlp(layer.pre_feedforward_layernorm(h))
        if hasattr(layer, "post_feedforward_layernorm"):
            out = layer.post_feedforward_layernorm(out)
        return h + out
    return h + layer.mlp(layer.post_attention_layernorm(h))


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
    ap.add_argument("--parts", default="all",
                    choices=["all", "attn", "mlp", "norm"],
                    help="sub-layer components this stage computes "
                         "(post-residual handoff points)")
    ap.add_argument("--hop", action="store_true",
                    help="per-layer component ping-pong: one mailbox record "
                         "per (layer, component) instead of per stage")
    ap.add_argument("--chan-hop-in", default="",
                    help="consume post-sibling-component h here (hop mode)")
    ap.add_argument("--chan-hop-out", default="",
                    help="emit post-component h for non-final layers (hop mode)")
    args = ap.parse_args()
    lo, hi = [int(x) for x in args.layers.split(":")]

    from layersplice import mailbox as mb

    import mlx.core as mx
    import mlx_lm.models.cache as mcache
    from mlx_lm.models.base import create_attention_mask

    model = _load(args.model)
    print("model loaded", flush=True)
    core = _core(model)
    layers = core.layers
    assert 0 <= lo <= hi <= len(layers)
    if lo == hi:
        assert args.parts == "norm" and not args.first, \
            "an empty layer range is only a standalone norm+head tail"
    owned = layers[lo:hi]
    caches = [mcache.KVCache() for _ in owned]
    lm_head = _lm_head(model, core)

    out_ch = mb.ChannelWriter.attach(args.session, args.chan_out, timeout_s=120)
    kv_ch = (mb.ChannelWriter.attach(args.session, args.chan_kv, timeout_s=120)
             if args.chan_kv else None)
    # repatriation target opens its KV inbox first; in_ch opens AFTER the
    # import so its consumer cursor starts at the live write position.
    kv_in = (mb.ChannelReader.open(args.session, args.chan_kv_in, timeout_s=120)
             if args.chan_kv_in else None)

    stats = {"engine": os.environ.get("LS_ENGINE", "?"),
             "layers": [lo, hi], "parts": args.parts, "chunks": [],
             # composable capability manifest: the cut-points this
             # worker advertises over lsp1.h. norm = standalone norm+head
             # tail; embed/lm_head ride --first/--last; no draft/verify ops.
             "capabilities": {
                 "layer_range": True, "embed": True,
                 "attn": True, "mlp": True, "norm": True,
                 "shared_expert": False, "routed_experts": False,
                 "lm_head": True, "kv_export": True, "kv_import": True,
                 "draft": False, "verify": False, "commit": True,
                 "sample": True, "hop": False}}

    # model's native activation dtype; channel payloads are fp32
    h_dtype = core.embed_tokens(mx.array([[1]])).dtype
    print("channels open, h_dtype", h_dtype, flush=True)

    def fwd(h, mask, cache_list):
        # post-residual handoff points: attn stage emits h+attn(norm(h));
        # mlp stage consumes that and emits h+mlp(norm2(h)); a norm stage
        # passes h through (its real work is the norm+head tail below).
        for layer, c in zip(owned, cache_list):
            if args.parts in ("all", "attn"):
                h = apply_attn_block(layer, h, mask, c)
            if args.parts in ("all", "mlp"):
                h = apply_mlp_block(layer, h)
        return h

    def emit_tail(h, flags):
        # norm+head: the last record's final-position logits and argmax —
        # shared by --last stages and standalone --parts norm stages.
        normed = core.norm(h[:, -1:, :])
        logits = lm_head(normed)
        mx.eval(logits)
        top = mx.argmax(logits, axis=-1)
        _produce(out_ch, np.asarray(top).astype(np.uint32).reshape(1, 1, 1),
                 flags=flags)
        if flags & SEND_LOGITS:
            _produce(out_ch, np.asarray(logits.astype(mx.float16)))
        return logits

    # warmup: compile every op in the owned span before the timed arm,
    # at both decode (S=4) and chunk-ish (S=128) shapes. A norm-only stage
    # owns no blocks — its one op is the norm+head tail.
    for ws in (4, 128):
        warm = [mcache.KVCache() for _ in owned]
        hw = core.embed_tokens(mx.array([[1] * ws]))
        mw = create_attention_mask(hw, warm[0]) if warm else None
        hw = fwd(hw, mw, warm)
        if args.last or args.parts == "norm":
            mx.eval(lm_head(core.norm(hw[:, -1:, :])))
        mx.eval(hw)
        del warm
        print("warmup done S=", ws, flush=True)

    if kv_in is not None:
        # repatriated KV streams incrementally: records arrive chunk-major —
        # for each upstream forward, 2*n_owned records (K then V per layer,
        # [n_kv,s_i,hd] u16 records carrying bf16 bits). An EOS sentinel ends
        # the stream; per-layer parts concat along the S axis.
        t_kv = time.perf_counter()
        k_parts = [[] for _ in caches]
        v_parts = [[] for _ in caches]
        i = 0
        while True:
            rec, _flags, end = _frame_array(kv_in, kv_in.info.dtype, 600.0)
            if end:
                break
            if i % 2 == 0:
                k_parts[(i // 2) % len(caches)].append(rec)
            else:
                v_parts[(i // 2) % len(caches)].append(rec)
            i += 1
        for j, c in enumerate(caches):
            kk = np.concatenate(k_parts[j], axis=1)
            vv = np.concatenate(v_parts[j], axis=1)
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

    def control(arr, flags, end):
        if not flags & (mb.FLAG_COMMIT | mb.FLAG_RESET):
            return False
        # Hidden mailboxes encode the same raw u32 control as token mailboxes.
        count = int(arr.view(np.uint32).item())
        if args.parts in ("all", "attn"):
            reset = flags & mb.FLAG_RESET or count == 0xFFFFFFFF
            if not reset and any(count > c.offset for c in caches):
                raise ValueError("commit trim underflow")
            for c in caches:
                c.trim(c.offset if reset else count)
        if not args.last and args.parts != "norm":
            _produce(out_ch, arr, flags=flags, end=end)
        return True

    if args.ready_file:
        with open(args.ready_file, "w") as ready:
            ready.write("1")

    if args.hop:
        # Per-layer ping-pong: every in_ch record is one layer's post-sibling
        # hidden state. flags (incl. END_OF_SESSION) forward verbatim on every
        # hop record; the session ends when the last layer's record of the
        # last forward carries it.
        n = len(owned)
        while True:
            if args.parts == "attn":
                arr, flags, end = _frame_array(in_ch, in_ch.info.dtype, 600.0)
                if control(arr, flags, end):
                    if end:
                        break
                    continue
                t0 = time.perf_counter()
                if args.first:
                    h = core.embed_tokens(
                        mx.array(arr.reshape(1, -1)))
                else:
                    h = mx.array(arr).astype(h_dtype)
                for i, (layer, c) in enumerate(zip(owned, caches)):
                    mask = create_attention_mask(h, c)
                    h = apply_attn_block(layer, h, mask, c)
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
            else:  # parts in ("mlp", "norm"): consume the sibling's records
                ended = False
                t0 = time.perf_counter()
                for i, layer in enumerate(owned):
                    h2, flags, end = _frame_array(in_ch, in_ch.info.dtype,
                                                  600.0)
                    if control(h2, flags, end):
                        ended = end
                        break
                    h = mx.array(h2).astype(h_dtype)
                    if args.parts == "mlp":
                        h = apply_mlp_block(layer, h)
                    mx.eval(h)
                    if i < n - 1:
                        _produce(hop_out, np.asarray(h.astype(mx.float32)),
                                 flags=flags)
                    else:
                        ended = end
                        if args.last or args.parts == "norm":
                            emit_tail(h, flags)
                        else:
                            _produce(out_ch,
                                     np.asarray(h.astype(mx.float32)),
                                     flags=flags)
                if not flags & (mb.FLAG_COMMIT | mb.FLAG_RESET):
                    stats["chunks"].append(
                        {"S": int(h.shape[1]),
                         "ms": round((time.perf_counter() - t0) * 1e3, 2)})
                if ended:
                    break
        if args.report:
            with open(args.report, "w") as f:
                json.dump(stats, f)
        return

    while True:
        arr, flags, end = _frame_array(in_ch, in_ch.info.dtype, 600.0)
        if control(arr, flags, end):
            if end:
                break
            continue
        t0 = time.perf_counter()
        if args.first:
            h = core.embed_tokens(mx.array(arr.reshape(1, -1)))
        else:
            h = mx.array(arr).astype(h_dtype)
        mask = create_attention_mask(h, caches[0]) if caches else None
        export_q = None
        if kv_ch is not None and flags & EXPORT_KV:
            # KV readback serializes against the compute queue on slow
            # links; burst export once, during the flag-token forward.
            export_q = queue.Queue()

            def exporter():
                t_kv = time.perf_counter()
                n_rec = 0
                # mlx GPU ops are thread-bound: bind a stream for this thread
                with mx.stream(mx.gpu):
                    while True:
                        c = export_q.get()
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

            ex_t = threading.Thread(target=exporter, daemon=True)
            ex_t.start()

        if export_q is None:
            h = fwd(h, mask, caches)
        else:
            for layer, c in zip(owned, caches):
                if args.parts in ("all", "attn"):
                    h = apply_attn_block(layer, h, mask, c)
                if args.parts in ("all", "mlp"):
                    h = apply_mlp_block(layer, h)
                if args.parts in ("all", "attn"):
                    mx.eval(c.keys, c.values)  # schedule rows before export reads them
                    export_q.put(c)
        mx.eval(h)
        stats["chunks"].append(
            {"S": int(h.shape[1]), "ms": round((time.perf_counter() - t0) * 1e3, 2)})

        if args.last or args.parts == "norm":
            emit_tail(h, flags)
            if flags & EXPORT_KV and export_q is not None:
                export_q.put(None)
                ex_t.join()
                break  # hand the channel's consumer role to the decode stage
        else:
            _produce(out_ch, np.asarray(h.astype(mx.float32)),
                     flags=flags, end=end)

        if end:
            break

    if args.report:
        with open(args.report, "w") as f:
            json.dump(stats, f)


if __name__ == "__main__":
    main()
