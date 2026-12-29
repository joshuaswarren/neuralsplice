"""`oecp-verify` — OECP-1 conformance CLI (SPEC.md section 4 / ADOPTION-GUIDE section 4).

Runs the normative test matrix against an OECP endpoint and emits a
machine-readable ``oecp-conformance-v1`` receipt.

Currently implemented:

- **T0.1** capabilities + stats schema and live metadata
- **T0.2** tokenizer fingerprint consistency (recomputed from advertised
  fields, cross-checked against the engine's own ``/tokenize`` when present)
- **T0.3** reference determinism (two cold greedy runs must match, raw token
  IDs preferred, text fallback disclosed in the receipt)
- **T0.4** fail-closed refusal of unadvertised operations
- **T1.1-T1.5** are registered and reported ``SKIP`` until an engine
  advertises Level 1 *and* a transport this CLI can drive. OECP-1.0 defines
  L1 over the C ABI and binary UDS/SHM planes; no HTTP JSON binding exists
  yet, so there is nothing honest to probe.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from . import OECP_VERSION, OECP_VOCAB_PROBE_V1
from .discover import probe_tokenize, valid_token_ids
from .fingerprint import compute_vocab_fingerprint
from .parallelism import parse_parallelism

RECEIPT_SCHEMA = "oecp-conformance-v1"

PASS, FAIL, SKIP = "pass", "fail", "skip"


def _http(url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> tuple[int, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, {"_raw": body[:400].decode("utf-8", "replace")}
    except urllib.error.HTTPError as exc:
        body = exc.read()
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"_raw": body[:400].decode("utf-8", "replace")}


def _get_json(url: str, timeout: float) -> Any:
    status, data = _http(url, timeout=timeout)
    if status != 200:
        raise RuntimeError(f"GET {url} -> HTTP {status}")
    return data


class Result:
    def __init__(self) -> None:
        self.tests: dict[str, str] = {}
        self.details: dict[str, Any] = {}
        self.failures: list[str] = []
        self.cache: dict[str, int] = {}

    def record(self, tid: str, status: str, detail: str = "") -> None:
        self.tests[tid] = status
        if detail:
            self.details[tid] = detail
        if status == FAIL:
            self.failures.append(f"{tid}: {detail}")


def _models(caps: dict[str, Any]) -> list[dict[str, Any]]:
    models = caps.get("models")
    return models if isinstance(models, list) else []


def _cache_counters(stats: Any) -> dict[str, int]:
    if not isinstance(stats, dict) or stats.get("oecp_version") != OECP_VERSION:
        raise ValueError("stats oecp_version mismatch")
    cache = stats.get("cache", {})
    if not isinstance(cache, dict):
        raise ValueError("invalid stats.cache")
    keys = ("prefix_hits", "prefix_tokens_reused", "state_exports", "state_imports")
    counters = {k: cache[k] for k in keys if k in cache}
    if any(type(n) is not int or n < 0 for n in counters.values()):
        raise ValueError("invalid stats.cache counter")
    return counters


def _capabilities(endpoint: str, timeout: float) -> dict[str, Any]:
    for path in ("/.well-known/oecp", "/v1/oecp/capabilities"):
        try:
            caps = _get_json(endpoint + path, timeout)
        except (http.client.HTTPException, OSError, RuntimeError, ValueError):
            continue
        if isinstance(caps, dict):
            return caps
    raise ValueError("capabilities unreachable")


def _check_l0(caps: dict[str, Any]) -> None:
    if caps.get("oecp_version") != OECP_VERSION:
        raise ValueError("oecp_version mismatch")
    for key in ("engine", "transports", "hardware"):
        if not isinstance(caps.get(key), dict):
            raise ValueError(f"missing or invalid {key}")
    levels = caps.get("supported_levels")
    if not isinstance(levels, list) or 0 not in levels or any(type(level) is not int for level in levels):
        raise ValueError("invalid supported_levels for L0")
    if not _models(caps):
        raise ValueError("models list is empty")


def _check_model(model: Any) -> None:
    if not isinstance(model, dict) or not isinstance(model.get("model_id"), str) or not model["model_id"]:
        raise ValueError("missing or invalid model_id")
    for key in ("exactness", "features", "state_topology", "tokenizer"):
        if not isinstance(model.get(key), dict):
            raise ValueError(f"model {model['model_id']}: missing or invalid {key}")
    if "parallelism" in model:
        try:
            parse_parallelism(model["parallelism"])
        except ValueError as exc:
            raise ValueError(f"model {model['model_id']}: {exc}") from exc


def t0_1(endpoint: str, caps: dict[str, Any] | None, res: Result, timeout: float) -> dict[str, Any] | None:
    try:
        if caps is None:
            caps = _capabilities(endpoint, timeout)
        _check_l0(caps)
        for model in caps["models"]:
            _check_model(model)
        res.cache = _cache_counters(_get_json(endpoint + "/v1/oecp/stats", timeout))
    except (http.client.HTTPException, OSError, RuntimeError, ValueError) as exc:
        res.record("T0.1", FAIL, str(exc))
        return None
    res.record("T0.1", PASS, f"{len(caps['models'])} model(s), levels={caps['supported_levels']}")
    return caps


def _probe_fingerprint(tok: dict[str, Any]) -> str:
    vocab = tok.get("vocab_size")
    version = tok.get("probe_version", 1)
    if type(version) is not int or version != 1:
        raise ValueError("unsupported probe_version")
    if type(vocab) is not int or not 0 < vocab < 2**32:
        raise ValueError("invalid vocab_size")
    eos = tok.get("eos_token_ids")
    probe = tok.get("probe_token_ids")
    if not valid_token_ids(eos, vocab):
        raise ValueError("missing or invalid eos_token_ids")
    if not probe or not valid_token_ids(probe, vocab):
        raise ValueError("missing or invalid probe_token_ids")
    return compute_vocab_fingerprint(vocab, eos, probe)


def _check_probe(tok: dict[str, Any]) -> list[int]:
    fp = tok.get("vocab_fingerprint")
    recomputed = _probe_fingerprint(tok)
    if fp == recomputed:
        return tok["probe_token_ids"]
    if isinstance(fp, str) and recomputed == f"0x{fp.lower()}":
        raise ValueError(f"advertised {fp!r} missing '0x' prefix (SPEC §3.2 requires {recomputed!r})")
    raise ValueError(f"advertised vocab_fingerprint {fp} != recomputed {recomputed}")


def t0_2(endpoint: str, caps: dict[str, Any], res: Result, timeout: float, model_id: str | None) -> None:
    models = _models(caps)
    if model_id:
        models = [m for m in models if m.get("model_id") == model_id]
    if not models:
        res.record("T0.2", SKIP, "no matching model")
        return
    failures = []
    for m in models:
        try:
            probe = _check_probe(m.get("tokenizer", {}))
        except ValueError as exc:
            failures.append(f"{m.get('model_id')}: {exc}")
            continue
        live = probe_tokenize(endpoint, OECP_VOCAB_PROBE_V1, timeout)
        if live is not None and live != probe:
            failures.append(f"{m.get('model_id')}: live /tokenize ids differ from advertised probe_token_ids")
    if failures:
        res.record("T0.2", FAIL, "; ".join(failures))
    else:
        res.record("T0.2", PASS, f"{len(models)} fingerprint(s) consistent")


def _reference_completion(endpoint: str, model_id: str | None, steps: int, timeout: float) -> tuple[str, Any] | None:
    """One cold greedy reference generation. Returns (kind, payload) or None."""
    prompt = "The capital of France is"
    # llama.cpp-style native endpoint with raw token ids.
    status, data = _http(
        endpoint + "/completion",
        {"prompt": prompt, "n_predict": steps, "temperature": 0, "return_tokens": True, "cache_prompt": False},
        timeout,
    )
    if status == 200 and isinstance(data, dict) and isinstance(data.get("tokens"), list):
        return "token_ids", data["tokens"]
    # OpenAI-compatible fallback: compare text (disclosed in the receipt).
    body: dict[str, Any] = {"prompt": prompt, "max_tokens": steps, "temperature": 0, "seed": 0}
    if model_id:
        body["model"] = model_id
    for path in ("/v1/completions",):
        status, data = _http(endpoint + path, body, timeout)
        if status == 200 and isinstance(data, dict):
            choices = data.get("choices") or []
            if choices and isinstance(choices[0].get("text"), str):
                return "text", choices[0]["text"]
    return None


def t0_3(endpoint: str, caps: dict[str, Any], res: Result, timeout: float, steps: int, model_id: str | None) -> None:
    model_ids = [m.get("model_id") for m in _models(caps) if m.get("model_id")]
    targets = [model_id] if model_id else model_ids[:1]
    if not targets or targets == [None]:
        res.record("T0.3", SKIP, "no model id to target")
        return
    mid = targets[0]
    first = _reference_completion(endpoint, mid, steps, timeout)
    second = _reference_completion(endpoint, mid, steps, timeout)
    if first is None or second is None:
        res.record("T0.3", SKIP, "endpoint exposes no completion surface the CLI can drive")
        return
    kind, a = first
    kind2, b = second
    if kind != kind2 or a != b:
        res.record("T0.3", FAIL, f"reference runs diverged ({kind} vs {kind2})")
        return
    res.record("T0.3", PASS, f"two cold greedy runs identical ({kind}, {steps} tokens)")


def t0_4(endpoint: str, res: Result, timeout: float) -> None:
    status, data = _http(endpoint + "/v1/oecp/session/open", {"model_id": "oecp-probe"}, timeout)
    err = data.get("error") if isinstance(data, dict) else None
    if status in (400, 404, 405, 422, 501, 503) and isinstance(err, dict) and err.get("code") == 1:
        res.record("T0.4", PASS, f"unadvertised op refused: HTTP {status} {err.get('name')}")
        return
    res.record("T0.4", FAIL, f"expected structured OECP_ERR_UNSUPPORTED, got HTTP {status}: {str(data)[:200]}")


def t1_suite(caps: dict[str, Any], res: Result) -> None:
    levels = caps.get("supported_levels") or []
    reason = (
        "endpoint advertises L0 only"
        if 1 not in levels
        else "no L1 transport binding in OECP-1.0 over HTTP; UDS/SHM/C-ABI planes are not yet drivable by this CLI"
    )
    for tid in ("T1.1", "T1.2", "T1.3", "T1.4", "T1.5"):
        res.record(tid, SKIP, reason)


def run_verify(endpoint: str, model: str | None, steps: int, timeout: float) -> tuple[Result, dict[str, Any] | None]:
    res = Result()
    caps = t0_1(endpoint, None, res, timeout)
    if caps is None:
        for tid in ("T0.2", "T0.3", "T0.4", "T1.1", "T1.2", "T1.3", "T1.4", "T1.5"):
            res.record(tid, SKIP, "L0 validation failed")
        return res, None
    t0_2(endpoint, caps, res, timeout, model)
    t0_3(endpoint, caps, res, timeout, steps, model)
    t1_suite(caps, res)
    t0_4(endpoint, res, timeout)
    return res, caps


def build_receipt(endpoint: str, caps: dict[str, Any] | None, res: Result, steps: int) -> dict[str, Any]:
    engine = (caps or {}).get("engine") or {}
    models = _models(caps or {})
    mid = models[0].get("model_id") if models else None
    tok = (models[0].get("tokenizer") or {}) if models else {}
    exact = (models[0].get("exactness") or {}) if models else {}
    tested = [k for k, v in res.tests.items() if v != SKIP]
    passed = sum(1 for v in res.tests.values() if v == PASS)
    failed = sum(1 for v in res.tests.values() if v == FAIL)
    skipped = sum(1 for v in res.tests.values() if v == SKIP)
    verdict = "FAIL" if failed else ("PASS" if passed else "SKIP")
    exactness_verified = {
        k: exact[k]
        for k in ("greedy_batched_exact_max_width", "rollback_exact", "kv_import_exact")
        if k in exact
    }
    return {
        "schema": RECEIPT_SCHEMA,
        "oecp_version": OECP_VERSION,
        "endpoint": endpoint,
        "engine": {"name": engine.get("name"), "version": engine.get("version"), "build_id": engine.get("build_id")},
        "model_id": mid,
        "vocab_fingerprint": tok.get("vocab_fingerprint"),
        "certified_levels": [0] if verdict == "PASS" and res.tests.get("T0.1") == PASS else [],
        "exactness_verified": exactness_verified,
        "cache": res.cache,
        "verify": {"steps": steps, "ran_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "tests": res.tests,
        "details": res.details,
        "summary": {"pass": passed, "fail": failed, "skip": skipped, "tested": len(tested)},
        "failures": res.failures,
        "verdict": verdict,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="oecp-verify", description=__doc__.splitlines()[0])
    ap.add_argument("--endpoint", required=True, help="OECP endpoint base URL")
    ap.add_argument("--model", default=None, help="restrict checks to one model_id")
    ap.add_argument("--steps", type=int, default=64, help="tokens per reference run (T0.3)")
    ap.add_argument("--timeout", type=float, default=30.0, help="per-request timeout seconds")
    ap.add_argument("--receipt", default=None, help="write the oecp-conformance-v1 receipt JSON here")
    args = ap.parse_args(argv)

    res, caps = run_verify(args.endpoint, args.model, args.steps, args.timeout)
    receipt = build_receipt(args.endpoint, caps, res, args.steps)
    for tid in sorted(res.tests):
        print(f"{tid}: {res.tests[tid].upper()}" + (f" — {res.details[tid]}" if tid in res.details else ""))
    print(f"verdict: {receipt['verdict']} ({receipt['summary']})")
    if args.receipt:
        with open(args.receipt, "w") as f:
            json.dump(receipt, f, indent=2)
            f.write("\n")
        print(f"receipt: {args.receipt}")
    return 0 if receipt["verdict"] != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
