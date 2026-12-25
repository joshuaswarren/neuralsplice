"""LayerSplice GPU-engine worker: one process owns a layer range (or, with
--hop, a per-layer component cursor) on a torch-class engine.

Shares the frozen worker contract with worker_mlx.py and
ls-worker-llamacpp — same flags, same wire records, over liblsp1 via
lsp1py:

  --engine vllm|sglang|emmy|smoke
  --first stage  input: token ids [1,S] u32   (embedded here)
  other stages   input: hidden    [1,S,D] fp32 (post-residual stream)
  non-last       output: hidden   [1,S,D] fp32
  --last         output: argmax id [1,1] u32; with SEND_LOGITS, an extra
                 [1,1,V] fp16 logits record on chan_out
  --hop          per-record single-layer cursor: each inbound record is one
                 layer's sub-block (parts attn|mlp), hops cycle lo..hi-1;
                 cursor 0 + --first consumes ids from --chan-tok, the final
                 cursor + --last argmaxes to --chan-out2
  EXPORT_KV      stream 2*n_owned [n_kv,S,hd] u16 records (K then V per
                 layer) on --chan-kv, then an EOS sentinel
  --chan-kv-in   drain the same stream before ready (repatriation)

END_OF_SESSION on the last input record ends the worker.
"""

import argparse
import json
import os
import struct
import sys
import time

from layersplice import lsp1py
from layersplice.engines import load_backend

EOS = lsp1py.LSP1_END_OF_SESSION
SEND_LOGITS = lsp1py.LSP1_SEND_LOGITS
EXPORT_KV = lsp1py.LSP1_EXPORT_KV
COMMIT = lsp1py.LSP1_COMMIT
DRAFT = lsp1py.LSP1_DRAFT
RESET = lsp1py.LSP1_RESET
RESET_ALL = 0xFFFFFFFF

_DTYPE_NP = {lsp1py.LSP1_DTYPE_U32: "<u",  # struct fmt per elem, unused
             }


def _ids_from(buf: bytes, shape):
    n = 1
    for d in shape:
        if d:
            n *= d
    return list(struct.unpack_from("<%dI" % n, buf))


def _f32_from(buf: bytes, shape):
    n = 1
    for d in shape:
        if d:
            n *= d
    return struct.unpack_from("<%df" % n, buf)


def _recv(ch, timeout_s=600.0):
    rec = ch.consume(timeout_s)
    if rec is None:
        raise TimeoutError(f"channel {ch!r}: no record within {timeout_s}s")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", required=True, help="lo:hi (exclusive)")
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--last", action="store_true")
    ap.add_argument("--hop", action="store_true",
                    help="per-record single-layer cursor (component ring)")
    ap.add_argument("--parts", default="all", choices=["all", "attn", "mlp"])
    ap.add_argument("--session", required=True)
    ap.add_argument("--chan-in", required=True)
    ap.add_argument("--chan-out", required=True)
    ap.add_argument("--chan-tok", default="")
    ap.add_argument("--chan-out2", default="")
    ap.add_argument("--chan-kv", default="")
    ap.add_argument("--chan-kv-in", default="")
    ap.add_argument("--ready-file", default="")
    ap.add_argument("--report", default="")
    ap.add_argument("--n-ctx", type=int, default=8192)
    ap.add_argument("--engine-arg", action="append", default=[],
                    help="backend-specific k=v, repeatable")
    ap.add_argument("--capabilities", action="store_true",
                    help="print the cut-point manifest and exit")
    args = ap.parse_args()
    if args.capabilities:
        man = {
            "engine": args.engine,
            "worker": os.path.basename(__file__),
            "cut_points": {
                "layer_range": {"stage": "--layers lo:hi"},
                "embed": {"stage": "--first",
                          "in": "u32 [1,S] token ids"},
                "attn": {"parts": "attn"},
                "mlp": {"parts": "mlp"},
                "shared_expert": False,
                "routed_experts": False,
                "norm_tail": False,
                "lm_head": {"stage": "--last",
                            "emits": "argmax u32 (+logits on SEND_LOGITS)"},
                "kv_export": {"chan": "--chan-kv", "flag": "EXPORT_KV"},
                "kv_import": {"chan": "--chan-kv-in"},
                "draft_verify": False,
                "sample": {"modes": ["greedy-argmax (--last)"]},
                "hop": {"flag": "--hop"},
            },
        }
        print(json.dumps(man, indent=1))
        return
    lo, hi = [int(x) for x in args.layers.split(":")]
    n_owned = hi - lo
    component = args.hop and n_owned > 1

    kw = {}
    for kv in args.engine_arg:
        k, _, v = kv.partition("=")
        kw[k] = v
    backend = load_backend(args.engine)
    stage = backend.load(args.model, lo, hi, args.parts,
                         n_ctx=args.n_ctx, **kw)
    print(f"ls-worker-gpu: engine={args.engine} model={args.model} "
          f"layers={lo}:{hi} parts={args.parts} n_embd={stage.n_embd}",
          flush=True)

    out_ch = lsp1py.Channel.attach(args.session, args.chan_out, 120.0)
    out2 = (lsp1py.Channel.attach(args.session, args.chan_out2, 120.0)
            if args.chan_out2 else None)
    in_tok = (lsp1py.Channel.attach(args.session, args.chan_tok, 120.0)
              if args.chan_tok else None)
    kv_out = (lsp1py.Channel.attach(args.session, args.chan_kv, 120.0)
              if args.chan_kv else None)
    kv_in = (lsp1py.Channel.attach(args.session, args.chan_kv_in, 120.0)
             if args.chan_kv_in else None)

    stats = {"engine": args.engine, "layers": [lo, hi],
             "parts": args.parts, "chunks": []}

    # KV repatriation: drain 2*n_owned records (K then V per layer), EOS ends.
    if kv_in is not None:
        t_kv = time.perf_counter()
        recs = []
        while True:
            data, shape, flags = _recv(kv_in, 600.0)
            if flags & EOS:
                break
            recs.append((data, shape))
        offset = stage.kv_import(recs)
        print(f"kv imported, offset {offset} in "
              f"{time.perf_counter() - t_kv:.3f}s", flush=True)

    # repatriation consumers start past live records
    in_ch = lsp1py.Channel.attach(args.session, args.chan_in, 120.0,
                                  skip_existing=kv_in is not None)
    if args.ready_file:
        with open(args.ready_file, "w") as f:
            f.write("1")

    hop = 0
    pending_end = False
    while True:
        chan_now = in_ch
        if component and args.first and (hop % n_owned) == 0 and in_tok:
            chan_now = in_tok
        buf, shape, flags = _recv(chan_now, 600.0)
        if flags & (COMMIT | RESET):
            # Control record (door's per-request resetWorkerKv): u32
            # n_trim payload; RESET flag or n_trim==0xFFFFFFFF = full
            # reset. Mirrors ls_worker_generic.c: adjust backend KV, emit
            # no token, forward the record downstream stage-to-stage —
            # except a legacy bare-COMMIT(0xFFFFFFFF) reset, which the
            # door delivers to each worker directly.
            n_trim = _ids_from(buf, shape)[0]
            reset = bool(flags & RESET) or n_trim == RESET_ALL
            if not reset and component and n_trim:
                raise RuntimeError("cannot trim component hops")
            if reset:
                stage.kv_reset()
                hop = 0
            else:
                stage.kv_trim(n_trim)
            pending_end |= bool(flags & EOS)
            if (not reset or (flags & RESET)) and not args.last \
                    and not component:
                out_ch.produce(buf, shape=shape, flags=flags & ~EOS,
                               end=pending_end)
            if pending_end:
                break
            continue
        if flags & DRAFT:
            raise RuntimeError("FLAG_DRAFT unsupported by ls_worker_gpu")
        pending_end |= bool(flags & EOS)
        cursor = (hop % n_owned) if component else -1
        is_tok = args.first and (not component or cursor == 0)
        is_last_hop = args.last and (not component or cursor == n_owned - 1)

        t0 = time.perf_counter()
        if is_tok:
            h = stage.embed_tokens(_ids_from(buf, shape))
        else:
            h = stage.decode_hidden(buf, shape)

        h = (stage.step_component(h, cursor) if component
             else stage.forward(h))
        stats["chunks"].append(
            {"S": shape[1] or shape[0],
             "ms": round((time.perf_counter() - t0) * 1e3, 2)})

        if is_last_hop:
            tok, logits_f16 = stage.argmax_last(h)
            out_now = out2 if (component and out2) else out_ch
            out_now.produce(struct.pack("<I", tok), shape=(1, 1),
                            flags=flags & ~EOS, end=pending_end)
            if flags & SEND_LOGITS and logits_f16:
                v = len(logits_f16) // 2
                out_now.produce(logits_f16, shape=(1, 1, v))
            if flags & EXPORT_KV and kv_out is not None:
                for payload, kshape in stage.kv_export_records():
                    # Pad to the header's three dims: (*kshape, 0) on a
                    # 3-dim kshape declared 4 dims and tripped the produce
                    # guard (KV export refused for emmy/sglang/vllm).
                    kv_out.produce(payload, shape=tuple(kshape)
                                   + (0,) * (3 - len(kshape)))
                kv_out.produce(b"\x00", shape=(1,), end=True)
            if pending_end:
                break
        else:
            end_now = pending_end and (not component
                                       or cursor == n_owned - 1)
            # Backends may emit plane-encoded records (e.g. sglang's
            # (value, residual) stream pair) — declare the tensor's own
            # shape so the peer's decode_hidden can split it.
            hshape = getattr(h, "shape", None)
            out_ch.produce(stage.encode_hidden(h),
                           shape=(tuple(hshape) if hshape is not None else
                                  (1, shape[1] or shape[0], stage.n_embd)),
                           flags=flags & ~EOS, end=end_now)
            if end_now:
                break
        hop += 1

    if args.report:
        with open(args.report, "w") as f:
            json.dump(stats, f)


if __name__ == "__main__":
    main()
