#!/usr/bin/env python3
"""One arm of the RTX 3090 Q4 parity panel, in the order of the 2026-12-23 external retest:
nine buffered long requests, three streaming long requests, then short cases 0-11 twice. One
explicit-root request follows, compared with the reference arm's ordinary request.

    panel.py arm NAME --kind managed|plain [--no-long] ...   run one arm, write NAME.json
    panel.py compare REF CANDIDATE...                        exact IDs, bytes and finish reason

Run each arm under `flock /tmp/opus-ns-3090.lock` on an otherwise idle card. Arms are launched by
tools/verify_strata_3090.py: managed is a bare `splice up MODEL`, plain is the same worker with
--no-draft and the INT8 KV that `splice up` selects.
"""
import argparse
import hashlib
import http.client
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "layer-splice")]
import verify_strata_3090 as gate

LONG_N = 245_760
ROOT_N = 241_664  # the root_prefix in the external report
SHORT_GEN = 192
# Cases 0, 3, 7, 10 and 11 are the prompts the external report published. It did not publish
# the other seven topics; these use its template.
TOPICS = ("Python date parser", "SQL migration rollback", "Redis cache invalidation", "HTTP retry policy",
          "OAuth token refresh", "Kubernetes readiness probes", "CSV import pipeline", "Java thread safety",
          "log rotation", "GraphQL pagination", "test fixture design", "JSON validation")
PUBLISHED = (0, 3, 7, 10, 11)
SHORT = ("<|im_start|>user\nWrite a detailed numbered checklist of 100 practical checks for {}. Explain each item in "
         "two sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n")
MARKERS = ("AMBER-4417", "COBALT-9052", "VIOLET-2286")


def long_requests(tok):
    """A 245,760-token parser request and two follow-ups on the same history, as token IDs."""
    head = "<|im_start|>user\nDeployment service records follow.\n"
    ask = ("\nWrite a Python function parse_records(text) that parses these records into dictionaries. Skip marker "
           "lines. Return only code.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n")
    lines = []
    for i in range(9000):
        if i in (40, 4000, 7600):
            lines.append(f"marker {MARKERS[(40, 4000, 7600).index(i)]}\n")
        lines.append(f"service {i:05d}: owner=team{i * 7 % 97}; retries={i % 6}; timeout_ms={250 + i * 13 % 4750}; "
                     f"replicas={1 + i % 9}; zone=z{i % 5}; status={'ok' if i % 11 else 'degraded'}\n")
    first, last = tok.tokenize(head), tok.tokenize(ask)
    body = tok.tokenize("".join(lines))
    room = LONG_N - len(first) - len(last)
    if len(body) < room:
        raise SystemExit(f"history too short: {len(body)} < {room}")
    turn0 = first + body[:room] + last
    turn1 = turn0 + tok.tokenize(
        "def parse_records(text): ...<|im_end|>\n<|im_start|>user\nList the three marker codes in the records, in "
        "order.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n")
    turn2 = turn1 + tok.tokenize(
        ", ".join(MARKERS) + "<|im_end|>\n<|im_start|>user\nWrite unit tests for parse_records covering valid, "
        "missing and malformed fields. Return only code.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n")
    return [("parser", turn0, 192), ("retrieval", turn1, 96), ("tests", turn2, 192)]


def buffered(port, payload):
    reply, wall = gate.http_post_json(port, "/v1/completions", payload)
    choice = reply["choices"][0]
    return {"ids": choice["token_ids"], "text": choice["text"], "finish": choice["finish_reason"],
            "usage": reply.get("usage"), "timings": reply.get("timings"), "wall_s": round(wall, 3)}


def streamed(port, payload):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    conn.request("POST", "/v1/completions", json.dumps({**payload, "stream": True}),
                 {"Content-Type": "application/json"})
    resp = conn.getresponse()
    events = [line[5:].strip() for line in resp.read().split(b"\n") if line.startswith(b"data:")]
    conn.close()
    text = "".join(json.loads(e)["choices"][0].get("text") or "" for e in events
                   if e != b"[DONE]" and json.loads(e).get("choices"))
    return {"text": text, "done": events.count(b"[DONE]") == 1 and events[-1] == b"[DONE]"}


def arm(a):
    from layersplice.strata_tokenizer_srv import StrataTokenizer

    a.repo, a.model_name, a.venv_python = ROOT, a.model.stem, Path(sys.executable)
    a.out.mkdir(parents=True, exist_ok=True)
    tok = StrataTokenizer(a.tokenizer)
    port = a.port if a.kind == "managed" else a.plain_port
    result = {"arm": a.name, "kind": a.kind, "worker": a.worker_bin.name, "topics": TOPICS, "long": [],
              "stream": [], "short": [], "worker_sha256": hashlib.sha256(a.worker_bin.read_bytes()).hexdigest()}
    path = a.out / f"{a.name}.json"
    with tempfile.TemporaryDirectory(prefix=f"panel-{a.name}-", dir=a.out) as td:
        tmp, ready = Path(td), None
        if a.kind == "managed":
            procs, _ = gate.start_managed(a, tmp, tag=a.name)
        else:
            shim = tmp / "worker-int8"
            shim.write_text(f'#!/bin/sh\nexec "{a.worker_bin.resolve()}" "$@" --kv-int8\n')
            shim.chmod(0o755)
            a.worker_bin = shim
            procs, ready = gate.start_plain(a, tmp)
        try:
            result["ready_s"] = round(gate.wait_ready(port, procs, ready, timeout_s=900), 1)
            base = {"model": a.model_name, "temperature": 0}
            if not a.no_long:
                longs = long_requests(tok)
                result["long_prompt_tokens"] = [len(ids) for _, ids, _ in longs]
                for rnd in range(3):
                    for name, ids, cap in longs:
                        got = buffered(port, {**base, "prompt_token_ids": ids, "max_tokens": cap})
                        result["long"].append({"round": rnd, "case": name, **got})
                        path.write_text(json.dumps(result))
                        print(a.name, "long", rnd, name, got["wall_s"], "s", flush=True)
                for name, ids, cap in longs:
                    got = streamed(port, {**base, "prompt_token_ids": ids, "max_tokens": cap})
                    result["stream"].append({"case": name, **got})
            for rep in range(2):
                for case, topic in enumerate(TOPICS):
                    got = buffered(port, {**base, "prompt": SHORT.format(topic), "max_tokens": SHORT_GEN})
                    result["short"].append({"case": case, "repeat": rep, **got})
                    path.write_text(json.dumps(result))
            print(a.name, "short done", flush=True)
            name, ids, cap = long_requests(tok)[0]
            try:
                got = buffered(port, {**base, "prompt_token_ids": ids, "max_tokens": cap, "session": "panel",
                                      "root_prefix": ROOT_N, "root_epoch": 1})
            except (RuntimeError, OSError) as exc:
                got = {"error": str(exc)}
            result["root"] = {"case": name, **got}
            print(a.name, "root", got.get("timings") or got.get("error"), flush=True)
            result["stats"] = gate.http_get_json(port, "/v1/splice/stats")[1]
            logs = list(tmp.glob("splice-*/stage0.log")) or [a.out / "worker-plain.log"]
            result["prefill"] = gate.prefill_rows(logs[0].read_text(errors="replace"))
        finally:
            for p in procs:
                gate.kill_group(p)
            for log in tmp.glob("splice-*/*.log"):
                (a.out / f"{a.name}-{log.name}").write_bytes(log.read_bytes())
            path.write_text(json.dumps(result))


def compare(a):
    ref = json.loads(a.ref.read_text())
    ok = True
    for path in a.candidates:
        cand = json.loads(path.read_text())
        for scope, want in (("long", 9), ("short", 24)):
            pairs = list(zip(ref[scope], cand[scope]))
            if not cand[scope]:
                continue
            misses = []
            for r, c in pairs:
                if any(r[k] != c[k] for k in ("ids", "text", "finish")):
                    at = gate.first_divergence(r["ids"], c["ids"])
                    where = [c["case"], c.get("repeat", c.get("round"))]
                    replay = at and at > 1 and c["ids"][at:2 * at - 1] == r["ids"][1:at]
                    misses.append({"case": where, "first_token_difference": at, "replays_opening": bool(replay)})
            passed = len(pairs) - len(misses)
            ok &= passed == want and len(ref[scope]) == len(cand[scope]) == want
            print(f"{ref['arm']} vs {cand['arm']} {scope}: {passed}/{want}")
            for m in misses:
                print("   ", json.dumps(m))
        if root := cand.get("root"):  # reported, not part of the 9 + 24 verdict
            want = next(r for r in ref["long"] if r["case"] == root["case"])
            at = gate.first_divergence(want["ids"], root["ids"]) if "ids" in root else root["error"]
            print(f"{ref['arm']} ordinary vs {cand['arm']} explicit root: "
                  f"{'exact' if at is None else f'first difference {at}'}")
        buffered_text = {r["case"]: r["text"] for r in cand["long"]}
        for s in cand["stream"]:
            good = s["done"] and s["text"] == buffered_text[s["case"]]
            ok &= good
            print(f"{cand['arm']} stream {s['case']}: {'ok' if good else 'MISMATCH'}")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("arm")
    r.add_argument("name")
    r.add_argument("--kind", choices=("managed", "plain"), required=True)
    r.add_argument("--no-long", action="store_true")
    r.add_argument("--model", type=Path, required=True)
    r.add_argument("--tokenizer", type=Path, required=True)
    r.add_argument("--worker-bin", type=Path, required=True)
    r.add_argument("--splice-core", type=Path, required=True)
    r.add_argument("--splice-bin", default="splice")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--port", type=int, default=18192)
    r.add_argument("--tok-port", type=int, default=18193)
    r.add_argument("--plain-port", type=int, default=18292)
    c = sub.add_parser("compare")
    c.add_argument("ref", type=Path)
    c.add_argument("candidates", type=Path, nargs="+")
    a = p.parse_args()
    if a.cmd == "compare":
        return compare(a)
    arm(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
