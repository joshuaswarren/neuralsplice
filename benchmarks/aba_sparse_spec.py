"""ABBA benchmark: sparse KV reuse + DFlash2 speculative decoding against a stock stateless engine (G24).

Workload (prefill-heavy): every request is one shared prefix of --prefix-len
tokens plus aba_kv_reuse.SUFFIX_LEN private tokens, answered with --gen greedy
tokens. The prefix and the suffixes are random common words (aba_kv_reuse's
workload, comparable with its lease report), or with --corpus FILE the first
--prefix-len tokens of a natural-text file and its next SUFFIX_LEN-token runs
as the suffixes, so a drafter meets real text. Two arms, both driven
client-side from this host:

  A  stock llama-server, POST /completion with cache_prompt=false and no
     drafter: every request re-evaluates its whole prompt, one token per step.
  B  NeuralSplice door (`splice-core serve --managed-decode`) over an
     ls-worker-llamacpp started with `--draft-spec draft-dflash2 --draft-model
     DRAFT.gguf`, POST /v1/completions with a session root lease: the worker
     restores the leased root KV (or re-evaluates the evicted share, see
     --sparsity) and decodes the answer in managed rounds that draft with
     DFlash2 and verify on the target.

This is the combined path of door.zig runPipelineHooked: LSP1_ROOT_RESTORE
first, then only the suffix reaches the spec pipeline. A run that shows the
speed of prefix reuse alone is not a G24 result, so B must prove both
mechanisms on every timed request:

  reuse   timings.restored is true, root_n is the lease and prompt_n is the
          evaluated tail (aba_kv_reuse._lease_problem);
  spec    the door's /v1/splice/stats counters move across the request:
          spec.offered grows (drafts were offered), the growth of
          spec.accepted never exceeds it, the arm accepted at least one draft
          in total, spec_decode_active is true and managed.rounds grew;
  drafter --draft names a DFlash2 GGUF: general.architecture "dflash" with a
          selector_hidden.weight tensor and no markov_w1.weight, which is how
          llama.cpp's loader (src/models/dflash.cpp) tells DFlash2 from DFlash
          and DSpark. The file's sha256 and taps go into the report.

Control arm C (not timed, --no-control skips it): the stock server with its
own prompt cache (cache_prompt=true, one slot). Where B differs from A, the
report names the first differing index with the three ids there (A, B, C)
and counts C against A and C against B, so a difference can be read as
either "the door and stock's own cache agree, the stateless pass rounds the
other way" or "the door alone differs". The stateless A must also repeat
itself across superblocks; a baseline that does not is reported as such.

Schedule: one untimed warm-up per arm (B's seeds the root), then
--superblocks of A,B,B,A over the same request set, then C. tok/s is workload
tokens (prompt + generated) per request-second; the speedup is the paired
geometric mean of per-request tok/s ratios (B/A) with a percentile bootstrap
interval.

PASS needs every request to succeed, the reuse and spec evidence on every B
request, a DFlash2 drafter, a stateless baseline, identical raw output ids on
every paired request, speedup >= MIN_SPEEDUP and interval low > MIN_CI_LOW.
parity_verdict is PASS when everything but the two speed conditions holds;
--no-require-speed makes the exit code follow it, for a runner whose speed
says nothing about an accelerator. The report always carries the full
verdict and the decode-only split (A: predicted_ms; B: the door's managed
draft/verify/commit time), so a gain from the prefix is never read as a gain
from speculation.

usage: python -m benchmarks.aba_sparse_spec --prefix-len 4096 --draft dflash2-Q8_0.gguf
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import statistics
import struct
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from abba_harness import abba

from benchmarks import aba_kv_reuse as kv

SESSION = "aba-sparse-spec"
# The draft GGUF's header: value types llama.cpp's gguf.h defines.
_GGUF_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "q", 11: "Q", 12: "d"}
_GGUF_HEADER = struct.Struct("<IIQQ")
_GGUF_ARRAY = struct.Struct("<IQ")


def _gguf_str(data, off):
    (n,) = struct.unpack_from("<Q", data, off)
    off += 8
    if off + n > len(data):
        raise ValueError("truncated GGUF string")
    return data[off:off + n].decode("utf-8", "replace"), off + n


def _gguf_skip_value(data, off):
    """Skip one KV value (a scalar, a string or an array of either); return the new offset."""
    (ty,) = struct.unpack_from("<I", data, off)
    off += 4
    if ty == 9:
        ety, count = _GGUF_ARRAY.unpack_from(data, off)
        off += _GGUF_ARRAY.size
        if ety == 8:
            for _ in range(count):
                _, off = _gguf_str(data, off)
        elif ety in _GGUF_SCALAR:
            off += count * struct.calcsize(_GGUF_SCALAR[ety])
        else:
            raise ValueError(f"gguf array element type {ety}")
    elif ty == 8:
        _, off = _gguf_str(data, off)
    elif ty in _GGUF_SCALAR:
        off += struct.calcsize(_GGUF_SCALAR[ty])
    else:
        raise ValueError(f"gguf metadata type {ty}")
    return off


def drafter_identity(path):
    """Read a draft GGUF's metadata and tensor directory (never tensor data) and name
    the DFlash variant llama.cpp's loader picks, by its own rule in
    src/models/dflash.cpp: markov_w1.weight -> DSpark, else selector_hidden.weight
    -> DFlash2, else lilicorr.hidden_size -> LiLiCorr, else DFlash."""
    path = Path(path)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    meta, tensors = {}, []
    if path.stat().st_size < _GGUF_HEADER.size:
        raise ValueError(f"{path}: not a GGUF file")
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        try:
            magic, _version, n_tensors, n_kv = _GGUF_HEADER.unpack_from(data)
            if magic != 0x46554747:
                raise ValueError(f"{path}: not a GGUF file")
            off = _GGUF_HEADER.size
            for _ in range(n_kv):
                key, off = _gguf_str(data, off)
                (ty,) = struct.unpack_from("<I", data, off)
                if ty == 8:
                    meta[key], off = _gguf_str(data, off + 4)
                elif ty == 9:
                    # arrays that name the drafter's target layers are the only ones kept
                    (ety,) = struct.unpack_from("<I", data, off + 4)
                    end = _gguf_skip_value(data, off)
                    if ety in _GGUF_SCALAR:
                        (count,) = struct.unpack_from("<Q", data, off + 8)
                        meta[key] = list(struct.unpack_from("<" + str(count) + _GGUF_SCALAR[ety], data,
                                                            off + 4 + _GGUF_ARRAY.size))
                    off = end
                elif ty in _GGUF_SCALAR:
                    (meta[key],) = struct.unpack_from("<" + _GGUF_SCALAR[ty], data, off + 4)
                    off = _gguf_skip_value(data, off)
                else:
                    raise ValueError(f"{path}: gguf metadata type {ty}")
            for _ in range(n_tensors):
                name, off = _gguf_str(data, off)
                (ndim,) = struct.unpack_from("<I", data, off)
                if not 1 <= ndim <= 4:
                    raise ValueError(f"{path}: invalid tensor rank")
                off += 4 + 8 * ndim + 4 + 8  # rank, dimensions, ggml type, offset
                tensors.append(name)
        except struct.error as exc:
            raise ValueError(f"{path}: truncated GGUF ({exc})") from exc
    arch = meta.get("general.architecture", "")
    names = set(tensors)
    if arch != "dflash":
        variant = f"not a dflash draft (general.architecture {arch!r})"
    elif "markov_w1.weight" in names:
        variant = "dspark"
    elif "selector_hidden.weight" in names:
        variant = "dflash2"
    elif "lilicorr.hidden_size" in meta:
        variant = "lilicorr"
    else:
        variant = "dflash"
    base = {k: v for k, v in meta.items() if k.startswith("general.base_model.")}
    return {"file": path.name, "sha256": digest.hexdigest(), "bytes": path.stat().st_size,
            "general.name": meta.get("general.name"), "architecture": arch, "variant": variant,
            "block_size": meta.get("dflash.block_size"),
            "target_layers": meta.get("dflash.target_layers"), "base_model": base, "tensors": len(tensors)}


def corpus_workload(path, prefix_len, requests, tokenizer_url):
    """Token ids of a natural-text file: the shared prefix is its first --prefix-len
    tokens and each request continues it with the next SUFFIX_LEN tokens of the same
    file, so every answer follows real text and a drafter has something to draft
    from. The file is repeated until it covers every request."""
    text = Path(path).read_text(encoding="utf-8")
    ids = []
    while len(ids) < prefix_len + requests * kv.SUFFIX_LEN:
        try:
            ids += abba._ids(text, tokenizer_url)
        except ValueError as exc:
            raise SystemExit(f"--corpus {path}: {exc}") from exc
    return [ids[:prefix_len] + ids[prefix_len + i * kv.SUFFIX_LEN:prefix_len + (i + 1) * kv.SUFFIX_LEN]
            for i in range(requests)]


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def _spec_evidence(after, before):
    """Counter deltas across one request, from two /v1/splice/stats reads."""
    if before.get("mode") != "managed-decode" or after.get("mode") != "managed-decode":
        raise ValueError("expected a managed-decode door")
    if after["requests"] - before["requests"] != 1:
        raise ValueError("stats do not isolate one door request")
    managed = after.get("managed") or {}
    managed_before = before.get("managed") or {}
    return {
        "offered": after["spec"]["offered"] - before["spec"]["offered"],
        "accepted": after["spec"]["accepted"] - before["spec"]["accepted"],
        "rounds": managed.get("rounds", 0) - managed_before.get("rounds", 0),
        "decode_us": sum(managed.get(k, 0) - managed_before.get(k, 0) for k in ("draft_us", "verify_us", "commit_us")),
        "spec_decode_active": after.get("spec_decode_active"),
    }


def run_door(splice, tokens, n_gen, *, session, root_prefix):
    """One door request between two stats reads, so the drafts it offered and
    accepted are this request's own."""
    before = get_json(splice + "/v1/splice/stats")
    wall, reply = abba._post_json(splice + "/v1/completions", {
        "prompt": [int(t) for t in tokens], "max_tokens": n_gen, "temperature": 0.0,
        "session": session, "root_prefix": root_prefix,
    })
    choice = reply["choices"][0]
    ids = choice.get("token_ids", reply.get("token_ids"))
    row = abba._evidence(wall, reply, ids, choice.get("finish_reason")) | {"text": choice["text"]}
    row.update(_spec_evidence(get_json(splice + "/v1/splice/stats"), before))
    return row


def _decode_s(row):
    """Seconds the arm spent generating (not evaluating the prompt)."""
    t = row.get("server_timings") or {}
    if "decode_us" in row:
        return row["decode_us"] / 1e6
    if t.get("predicted_ms") is not None:
        return t["predicted_ms"] / 1000
    return None


def _spec_problem(row):
    """Why a splice row does not show DFlash2 drafts in its managed rounds, or None."""
    if row["offered"] <= 0:
        return "no drafts offered"
    if row["accepted"] < 0:
        return "accepted counter decreased"
    if row["accepted"] > row["offered"]:
        return f"accepted {row['accepted']} exceeds offered {row['offered']}"
    if row["rounds"] <= 0:
        return "no managed round"
    if row["spec_decode_active"] is not True:
        return f"spec_decode_active {row['spec_decode_active']!r}"
    return None


def run_stock_cache(baseline, prompts, n_gen):
    """Control arm C: the stock server with its own prompt cache (cache_prompt=true, one
    slot), one warm-up that fills the cache with the prefix, then one request per prompt.
    Not timed: only its token ids, to show where stock's own prefix reuse lands."""
    def run(t):
        return abba.run_llama(baseline, t, n_gen, cache_prompt=True, id_slot=0)
    kv._row(run, prompts[-1])  # warm-up: puts the shared prefix in the slot
    rows = [kv._row(run, tokens) for tokens in prompts]
    return [row | {"arm": "C", "request": i} for i, row in enumerate(rows)]


def _first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def _at(ids, index):
    return None if ids is None or index >= len(ids) else ids[index]


def summarize(rows, *, root_prefix, draft, control=None):
    exact, speed = [], []
    errors = [r["error"] for r in rows if r.get("error")]
    if errors:
        exact.append(f"request errors ({len(errors)}): {errors[0]}")
    splice = [r for r in rows if r["arm"] == "B" and not r.get("error")]
    off_lease = [p for r in splice if (p := kv._lease_problem(r, root_prefix)) is not None]
    if off_lease:
        exact.append(f"reuse not measured at the lease on {len(off_lease)} requests: splice "
                     f"{off_lease[0]} against root_prefix {root_prefix}")
    if any(r.get("prompt_n") != r["input_n"] or r.get("cache_n") not in (None, 0)
           for r in rows if r["arm"] == "A" and not r.get("error")):
        exact.append("stateless baseline not proven: stock must evaluate the entire prompt without cached tokens")
    if any(r.get("truncated") for r in rows):
        exact.append("truncated prompt")
    no_spec = [(r, p) for r in splice if (p := _spec_problem(r)) is not None]
    if no_spec:
        exact.append(f"DFlash2 drafts not in the managed rounds on {len(no_spec)} requests: "
                     f"request {no_spec[0][0]['request']} {no_spec[0][1]}")
    accepted = sum(r["accepted"] for r in splice)
    offered = sum(r["offered"] for r in splice)
    if splice and accepted == 0:
        exact.append(f"no draft accepted: {offered} offered, 0 accepted")
    if draft["variant"] != "dflash2":
        exact.append(f"--draft is {draft['variant']}, not a DFlash2 drafter")
    units = kv._units(rows)
    valid = [(a, b) for a, b in units if not a.get("error") and not b.get("error")]
    identical = sum(a["tokens"] == b["tokens"] for a, b in valid)
    cached = {c["request"]: c.get("tokens") for c in control or ()}
    differences = []
    for a, b in valid:
        index = _first_difference(a["tokens"], b["tokens"])
        if index is None:
            continue
        differences.append({"request": a["request"], "block": a["block"], "half": a["half"], "index": index,
                            "baseline_id": _at(a["tokens"], index), "splice_id": _at(b["tokens"], index),
                            "stock_cache_id": _at(cached.get(a["request"]), index),
                            "splice_offered": b["offered"], "splice_accepted": b["accepted"]})
    if differences:
        first = differences[0]
        exact.append(f"outputs differ on {len(differences)}/{len(units)} paired requests; first at request "
                     f"{first['request']} index {first['index']}")
    if control is None:
        stock_cache = None
    else:
        hits = [c for c in control if not c.get("error")]
        stock_cache = {
            "requests": len(control), "errors": len(control) - len(hits),
            # per paired request: does the cached stock answer equal the stateless one, and the splice one?
            "identical_to_baseline": sum(c["tokens"] == a["tokens"] for a, _ in valid
                                         for c in hits if c["request"] == a["request"]),
            "splice_identical_to_it": sum(c["tokens"] == b["tokens"] for _, b in valid
                                          for c in hits if c["request"] == b["request"]),
            "total": len(valid),
            "mean_cache_n": statistics.fmean(c["cache_n"] for c in hits) if hits and all(
                c.get("cache_n") is not None for c in hits) else None,
        }
    repeats = {}
    for a, _ in valid:
        repeats.setdefault(a["request"], set()).add(tuple(a["tokens"]))
    baseline_stable = sum(len(v) == 1 for v in repeats.values())
    if baseline_stable != len(repeats):
        exact.append(f"the stateless baseline is not repeatable on {len(repeats) - baseline_stable} requests")
    log_ratios = [math.log(kv._tok_s(b) / kv._tok_s(a)) for a, b in valid]
    speedup = math.exp(statistics.fmean(log_ratios)) if log_ratios else None
    low, high = kv.bootstrap_ci(log_ratios) if log_ratios else (None, None)
    if speedup is not None and speedup < kv.MIN_SPEEDUP:
        speed.append(f"speedup {speedup:.3f}x below {kv.MIN_SPEEDUP}x")
    if low is not None and low <= kv.MIN_CI_LOW:
        speed.append(f"bootstrap 95% lower bound {low:.3f}x not above {kv.MIN_CI_LOW}x")

    def decode(name):
        """Generation time of one arm's rows: A's predicted_ms, B's managed draft+verify+commit."""
        own = [(r["n_gen_actual"], s) for r in rows if r["arm"] == name and not r.get("error")
               and (s := _decode_s(r)) is not None]
        tokens, seconds = sum(n for n, _ in own), sum(s for _, s in own)
        return {"tokens": tokens, "seconds": seconds if own else None,
                "tok_s": tokens / seconds if seconds else None}

    baseline_decode, splice_decode = decode("A"), decode("B")
    return {
        "baseline": _arm(rows, "A"), "splice": _arm(rows, "B"),
        "parity": {"identical": identical, "total": len(units), "differences": differences,
                   "baseline_repeatable_requests": baseline_stable, "baseline_requests": len(repeats)},
        "stock_cache_control": stock_cache,
        "spec": {"offered": offered, "accepted": accepted,
                 "accept_rate": accepted / offered if offered else None,
                 "rounds": sum(r["rounds"] for r in splice),
                 "tokens_per_round": splice_decode["tokens"] / sum(r["rounds"] for r in splice)
                 if splice and sum(r["rounds"] for r in splice) else None},
        "decode": {"baseline": baseline_decode, "splice": splice_decode,
                   "ratio": splice_decode["tok_s"] / baseline_decode["tok_s"]
                   if splice_decode["tok_s"] and baseline_decode["tok_s"] else None},
        "speedup": speedup, "ci95": [low, high],
        "parity_verdict": "PASS" if not exact else "FAIL", "verdict": "PASS" if not exact + speed else "FAIL",
        "reasons": exact + speed,
    }


def _arm(rows, name):
    own = [r for r in rows if r["arm"] == name and not r.get("error")]
    return {"requests": len(own), "tok_s": statistics.fmean(map(kv._tok_s, own)) if own else None,
            "prompt_n": sum(r["prompt_n"] for r in own if r["prompt_n"] is not None),
            "restored": sum(r.get("server_timings", {}).get("restored") is True for r in own),
            "mean_wall_s": statistics.fmean(r["wall_s"] for r in own) if own else None}


def _parse(argv):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.aba_sparse_spec",
                                     description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix-len", type=kv.parse_len, default=4096, help="shared prefix tokens per request")
    parser.add_argument("--sparsity", type=kv._sparsity, default=0.0,
                        help="fraction of the prefix evicted from the resident set and re-evaluated exactly")
    parser.add_argument("--baseline", default="http://127.0.0.1:8080",
                        help="stock llama-server: /tokenize and /completion")
    parser.add_argument("--splice", default="http://127.0.0.1:18092",
                        help="NeuralSplice door over a DFlash2-drafter worker: /v1/completions, /v1/splice/stats")
    parser.add_argument("--draft", required=True, help="the worker's DFlash2 drafter GGUF (identity is read from it)")
    parser.add_argument("--target", default="", help="name of the target GGUF the server and worker load (recorded)")
    parser.add_argument("--gen", type=kv._positive, default=128, help="greedy tokens generated per request")
    parser.add_argument("--requests", type=kv._positive, default=8, help="requests per arm run")
    parser.add_argument("--superblocks", type=kv._positive, default=4, help="A,B,B,A superblocks")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--corpus", help="natural-text file for the prefix and the suffixes (default: random prose)")
    parser.add_argument("--no-control", action="store_true",
                        help="skip control arm C (stock server with its own prompt cache), which is not timed")
    parser.add_argument("--no-require-speed", action="store_true",
                        help="exit 0 when parity passes even if the speed conditions fail (the verdict still says FAIL)")
    parser.add_argument("--out", help="also write the JSON report here")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse(argv)
    try:
        draft = drafter_identity(args.draft)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"--draft {args.draft}: {exc}") from exc
    root_prefix = args.prefix_len - round(args.sparsity * args.prefix_len)
    if root_prefix < 1:
        raise SystemExit("--sparsity leaves no root to lease")
    try:
        prompts = (corpus_workload(args.corpus, args.prefix_len, args.requests, args.baseline) if args.corpus
                   else kv.workload(args.prefix_len, args.requests, args.seed, args.baseline))
        door = get_json(args.splice + "/v1/splice/stats")
    except OSError as exc:
        raise SystemExit(f"endpoints unreachable ({args.baseline}, {args.splice}): {exc}") from exc
    arms = {
        "A": lambda tokens: abba.run_llama(args.baseline, tokens, args.gen, cache_prompt=False),
        "B": lambda tokens: run_door(args.splice, tokens, args.gen, session=SESSION, root_prefix=root_prefix),
    }
    rows = kv.measure(prompts, arms, superblocks=args.superblocks)
    control = None if args.no_control else run_stock_cache(args.baseline, prompts, args.gen)
    report = {
        "harness": "benchmarks.aba_sparse_spec",
        "workload": {"prefix_len": args.prefix_len, "sparsity": args.sparsity, "root_prefix": root_prefix,
                     "suffix_len": kv.SUFFIX_LEN, "gen": args.gen, "requests": args.requests,
                     "superblocks": args.superblocks, "seed": args.seed,
                     "corpus": None if not args.corpus else {
                         "file": Path(args.corpus).name, "sha256": hashlib.sha256(Path(args.corpus).read_bytes()).hexdigest()},
                     "prompt_ids_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest()},
        "target": args.target,
        "arms": {"baseline": {"url": args.baseline, "request": "stock /completion, cache_prompt=false, no drafter"},
                 "splice": {"url": args.splice, "request": "door /v1/completions, session root lease, managed rounds",
                            "mode": door.get("mode"), "engine": door.get("engine"),
                            "spec_decode_active": door.get("spec_decode_active")},
                 "stock_cache_control": None if args.no_control else {
                     "url": args.baseline,
                     "request": "stock /completion, cache_prompt=true, one slot, no drafter; not timed"}},
        "drafter": draft,
        **summarize(rows, root_prefix=root_prefix, draft=draft, control=control),
    }
    text = json.dumps(report, indent=1)
    parity = report["parity"]
    stock_cache = report["stock_cache_control"]
    control_text = ("" if stock_cache is None else
                    f" stock-cache C=A {stock_cache['identical_to_baseline']}/{stock_cache['total']} "
                    f"B=C {stock_cache['splice_identical_to_it']}/{stock_cache['total']}")
    print(f"{report['verdict']}: speedup {report['speedup']} ci95 {report['ci95']} parity "
          f"{parity['identical']}/{parity['total']} spec {report['spec']['accepted']}/{report['spec']['offered']} "
          f"decode x{report['decode']['ratio']} drafter {draft['variant']}{control_text}")
    for reason in report["reasons"]:
        print(f"  {reason}")
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    ok = report["verdict"] == "PASS" or (args.no_require_speed and report["parity_verdict"] == "PASS")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
