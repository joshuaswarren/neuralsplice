"""Decode-node HTTP service: one decode engine, one request at a time, on the thread that calls serve_forever.

MLX streams belong to the thread that created them, so requests are not handed to other threads.

POST /v1/decode  {"prompt": [ids], "n_gen": N, "prefill": "host:port" | null}
  prefill set: that prefill node computes the KV and the first token, and the
  KV streams here over XKV; null: this engine prefills the prompt itself.
  200 {"tokens", "margins", "path": "remote" | "local", "engine", "model",
       "kv_bytes" (remote), "timings"}; see xkv.node.run_remote / run_local.
  400 bad request, 502 prefill node unreachable or failed, 500 engine error.
GET /v1/health -> {"engine", "model"}

usage:
  List each permitted remote destination with --allow-prefill HOST:PORT.
  For remote clients use --bind LOCAL_IP --allow CLIENT_IP on a trusted network.
  --cold-store DIR keeps a shared prefix that has answered a hit across restarts of this service.
  python -m xkv.service PORT mlx MODEL_DIR [DTYPE [PREFILL_STEP]]
  python -m xkv.service PORT llama TOOL MODEL.gguf [KV_TYPE]
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

from . import admit, cold_store, node, pagepool, precision, ssd_kv

MAX_BODY = 64 << 20


class BadRequest(ValueError):
    pass


def parse_request(body: bytes) -> tuple[list[int], int, tuple[str, int] | None, int, dict]:
    try:
        req = json.loads(body)
    except (ValueError, RecursionError) as e:
        raise BadRequest(f"body is not JSON: {e}") from None
    if not isinstance(req, dict):
        raise BadRequest("body must be a JSON object")
    prompt, n_gen, prefill = req.get("prompt"), req.get("n_gen"), req.get("prefill")
    if not isinstance(prompt, list) or not 0 < len(prompt) <= node.MAX_TOKENS:
        raise BadRequest("prompt must be a non-empty list of token ids")
    if not all(type(t) is int and 0 <= t < 2**32 for t in prompt):
        raise BadRequest("prompt token ids must be integers in [0, 2**32)")
    if type(n_gen) is not int or not 1 <= n_gen <= node.MAX_TOKENS:
        raise BadRequest("n_gen must be an integer >= 1")
    prefix = req.get("prefix_tokens", 0)
    if type(prefix) is not int or not 0 <= prefix <= len(prompt) or (prefix and prefill is None):
        raise BadRequest("prefix_tokens must name a prefix of a remote prompt")
    extras = {key: req[key] for key in ("queue_s", "overlap_s") if key in req}
    if prefill is None:
        return prompt, n_gen, None, 0, extras
    return prompt, n_gen, endpoint(prefill), prefix, extras


def endpoint(prefill: str) -> tuple[str, int]:
    host, sep, port = prefill.rpartition(":") if isinstance(prefill, str) else ("", "", "")
    if not sep or not host or len(port) > 5 or not port.isascii() or not port.isdigit() or not 0 < int(port) < 65536:
        raise BadRequest('prefill must be "host:port" or null')
    return host.strip("[]"), int(port)


_POOL_AUTO = object()  # Service default: run its own PagePool


class Service(HTTPServer):
    def __init__(self, addr, engine, kind: str, *, allow=(), allow_prefill=(), proofs=(),
                 require_admission: bool = True, prefix_spill: ssd_kv.PrefixSpill | None = None,
                 prefix_cache_slots: int = node.PREFIX_CACHE_SLOTS,
                 prefix_cache_budget: int | None = None, cold_store: cold_store.ColdStore | None = None,
                 page_pool=_POOL_AUTO):
        self.peers = node.allowed_peers(addr[0], allow)
        self.allow_prefill = frozenset(allow_prefill)
        super().__init__(addr, _Handler)
        self.engine, self.kind = engine, kind
        self.prefix_cache = {}
        self.prefix_cache_slots = prefix_cache_slots
        self.prefix_cache_budget = prefix_cache_budget
        self.prefix_spill = prefix_spill
        self.cold_store = cold_store
        # One pool serves every request: imported KV buffers recycle across fetches.
        self.page_pool = pagepool.PagePool() if page_pool is _POOL_AUTO else page_pool
        self.proofs = tuple(proofs)
        self.require_admission = require_admission

    def _proof_for(self, n_tokens: int, extras: dict) -> tuple[dict | None, str]:
        reason = "unverified pair"
        for proof in self.proofs:
            pair = proof.get("pair") if isinstance(proof, dict) else None
            if not isinstance(pair, dict) or pair.get("decode_model_id") != self.engine.model_id:
                continue
            reason = admit.refusal(proof, prompt_tokens=n_tokens, live=extras) or ""
            if reason == "":
                return proof, ""
        return None, reason or "unverified pair"

    def verify_request(self, request, client_address):
        return node.peer_allowed(client_address[0], self.peers)

    def decode(self, body: bytes, *, arrived: float | None = None) -> tuple[int, dict]:
        try:
            prompt, n_gen, prefill, prefix, extras = parse_request(body)
        except BadRequest as e:
            return 400, {"error": str(e)}
        if prefill is None:
            out = node.run_local(self.engine, prompt, n_gen)
            reply = {"path": "local", "engine": self.kind, "model": self.engine.model_id, **out,
                     "admission": {"admitted": False, "reason": "not an offload"}}
            return 200, reply
        if prefill not in self.allow_prefill:
            return 403, {"error": "prefill endpoint not allowed"}
        proof = None
        queue_s, overlap_s = 0.0, 0.0
        if self.require_admission:
            # A negative client duration must not offset the service's own wait.
            clocks = {}
            for key in ("queue_s", "overlap_s"):
                seconds = admit.nonnegative_seconds(extras.get(key))
                if seconds is None:
                    reason = f"{'bad' if key in extras else 'missing'} live {key}"
                    return 409, {"error": reason, "admission": {"admitted": False, "reason": reason}}
                clocks[key] = seconds
            own = 0.0 if arrived is None else max(0.0, time.perf_counter() - arrived)
            queue_s = clocks["queue_s"] + own
            overlap_s = clocks["overlap_s"]
            proof, reason = self._proof_for(len(prompt), {"queue_s": queue_s, "overlap_s": overlap_s})
            if proof is None:
                return 409, {"error": reason, "admission": {"admitted": False, "reason": reason}}
        try:
            out = node.run_remote(
                self.engine, prefill, prompt, n_gen, prefix_tokens=prefix, prefix_cache=self.prefix_cache,
                proof=proof, queue_s=queue_s, overlap_s=overlap_s, prefix_spill=self.prefix_spill,
                cache_slots=self.prefix_cache_slots, cache_budget=self.prefix_cache_budget,
                cold_store=self.cold_store, pool=self.page_pool,
            )
        except admit.AdmissionError as e:
            return 409, {"error": str(e), "admission": {"admitted": False, "reason": str(e)}}
        except node.PrefillError as e:
            return 502, {"error": str(e)}
        reply = {"path": "remote", "engine": self.kind, "model": self.engine.model_id, **out}
        if proof is None:
            reply["admission"] = {"admitted": False, "reason": "admission not required by this process"}
        elif reply.get("admission", {}).get("admitted") is not True:
            reason = "unverified pair"
            return 409, {"error": reason, "admission": {"admitted": False, "reason": reason}}
        pre = (out.get("timings") or {}).get("prefill_node", {}).get("weight_precision")
        dec = getattr(self.engine, "weight_precision", None)
        reply["weight_precision"] = {"prefill": pre, "decode": dec, "matched": precision.matches(pre, dec)}
        return 200, reply


class _Handler(BaseHTTPRequestHandler):
    timeout = 30
    server: Service

    def _reply(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path != "/v1/health":
            return self._reply(404, {"error": "not found"})
        self._reply(200, {"engine": self.server.kind, "model": self.server.engine.model_id})

    def do_POST(self) -> None:
        if self.path != "/v1/decode":
            return self._reply(404, {"error": "not found"})
        n = self.headers.get("Content-Length", "")
        if (len(self.headers.get_all("Content-Length", [])) != 1 or "Transfer-Encoding" in self.headers
                or len(n) > 8 or not n.isascii() or not n.isdigit() or not 0 < int(n) <= MAX_BODY):
            return self._reply(400, {"error": f"Content-Length must be 1..{MAX_BODY}"})
        try:
            body = self.rfile.read(int(n))
            if len(body) != int(n):
                return self._reply(400, {"error": "short body"})
            code, obj = self.server.decode(body, arrived=time.perf_counter())
        except Exception as e:  # the engine failed; the client gets the reason, the log the traceback
            traceback.print_exc()
            code, obj = 500, {"error": f"{type(e).__name__}: {e}"}
        self._reply(code, obj)


def _engine(kind: str, args: list[str]):
    if kind == "mlx":
        from .engines.mlx_decode import MlxDecoder

        return MlxDecoder.load(*args)
    if kind == "llama":
        from .engines.llama_serve import LlamaServe

        return LlamaServe(*args)
    raise SystemExit(f"unknown engine {kind}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("port", type=int)
    p.add_argument("kind", choices=("mlx", "llama"))
    p.add_argument("args", nargs="+")
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--allow", action="append", default=[], metavar="PEER_IP")
    p.add_argument("--allow-prefill", action="append", type=endpoint, default=[], metavar="HOST:PORT")
    p.add_argument("--offload-proof", action="append", default=[], metavar="PATH",
                   help="exact pair record; remote offload is refused without one that admits")
    p.add_argument("--prefix-spill", metavar="DIR",
                   help="keep the shared prefix in an unnamed O_DIRECT file in DIR instead of in memory")
    p.add_argument("--cold-store", metavar="DIR",
                   help="keep a shared prefix that has answered a hit in DIR across restarts of this service")
    p.add_argument("--cold-store-max-gb", type=float, default=0.0, metavar="GB",
                   help="evict oldest-used entries past this size (0: no budget)")
    p.add_argument("--page-pool-gb", type=float, default=pagepool.POOL_MAX_BYTES / (1 << 30), metavar="GB",
                   help="recycle imported-KV buffers up to this size across requests (0: allocate fresh)")
    a = p.parse_args()
    port, kind = a.port, a.kind
    proofs = []
    for path in a.offload_proof:
        with open(path, encoding="utf-8") as proof_file:
            proofs.append(json.load(proof_file))
    spill = ssd_kv.PrefixSpill(ssd_kv.BlockStore(a.prefix_spill)) if a.prefix_spill else None
    cold = None
    if a.cold_store:
        if a.cold_store_max_gb < 0:
            p.error("--cold-store-max-gb must not be negative")
        cold = cold_store.ColdStore(a.cold_store, max_bytes=int(a.cold_store_max_gb * (1 << 30)))
    if a.page_pool_gb < 0:
        p.error("--page-pool-gb must not be negative")
    srv = Service((a.bind, port), _engine(kind, a.args), kind, allow=a.allow,
                  allow_prefill=a.allow_prefill, proofs=proofs, require_admission=True, prefix_spill=spill,
                  cold_store=cold,
                  page_pool=pagepool.PagePool(int(a.page_pool_gb * (1 << 30))) if a.page_pool_gb else None)
    print(f"xkv decode service: {kind} {srv.engine.model_id} on :{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
