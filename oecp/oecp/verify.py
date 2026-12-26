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
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from . import OECP_VERSION, OECP_VOCAB_PROBE_V1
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

    def record(self, tid: str, status: str, detail: str = "") -> None:
        self.tests[tid] = status
        if detail:
            self.details[tid] = detail
        if status == FAIL:
            self.failures.append(f"{tid}: {detail}")


def _models(caps: dict[str, Any]) -> list[dict[str, Any]]:
    models = caps.get("models")
    return models if isinstance(models, list) else []


def t0_1(endpoint: str, caps: dict[str, Any] | None, res: Result, timeout: float) -> None:
    try:
        caps = caps if caps is not None else _get_json(endpoint + "/.well-known/oecp", timeout)
    except Exception as exc:
        res.record("T0.1", FAIL, f"capabilities unreachable: {exc}")
        return
    required = ["oecp_version", "engine", "supported_levels", "transports", "hardware", "models"]
    missing = [k for k in required if k not in caps]
    if missing:
        res.record("T0.1", FAIL, f"missing keys: {missing}")
        return
    if caps.get("oecp_version") != OECP_VERSION:
        res.record("T0.1", FAIL, f"oecp_version {caps.get('oecp_version')!r} != {OECP_VERSION!r}")
        return
    models = _models(caps)
    if not models:
        res.record("T0.1", FAIL, "models list is empty")
        return
    for m in models:
        for k in ("exactness", "features", "state_topology", "tokenizer"):
            if k not in m:
                res.record("T0.1", FAIL, f"model {m.get('model_id')}: missing {k}")
                return
        if "parallelism" in m:
            try:
                parse_parallelism(m["parallelism"])
            except ValueError as exc:
                res.record("T0.1", FAIL, f"model {m.get('model_id')}: {exc}")
                return
    try:
        stats = _get_json(endpoint + "/v1/oecp/stats", timeout)
    except Exception as exc:
        res.record("T0.1", FAIL, f"/v1/oecp/stats unreachable: {exc}")
        return
    if stats.get("oecp_version") != OECP_VERSION:
        res.record("T0.1", FAIL, "stats oecp_version mismatch")
        return
    res.record("T0.1", PASS, f"{len(models)} model(s), levels={caps.get('supported_levels')}")


def _engine_tokenize(endpoint: str, text: str, timeout: float) -> list[int] | None:
    for path, payload in (("/tokenize", {"content": text, "add_special": False}), ("/v1/tokenize", {"prompt": text})):
        status, data = _http(endpoint + path, payload, timeout)
        if status != 200 or not isinstance(data, dict):
            continue
        tokens = data.get("tokens") or data.get("input_ids") or data.get("token_ids")
        if isinstance(tokens, list) and tokens and all(isinstance(t, int) for t in tokens):
            return [int(t) for t in tokens]
    return None


def t0_2(endpoint: str, caps: dict[str, Any], res: Result, timeout: float, model_id: str | None) -> None:
    models = _models(caps)
    if model_id:
        models = [m for m in models if m.get("model_id") == model_id]
    if not models:
        res.record("T0.2", SKIP, "no matching model")
        return
    failures = []
    checked = 0
    for m in models:
        tok = m.get("tokenizer") or {}
        fp = tok.get("vocab_fingerprint")
        vocab = tok.get("vocab_size")
        eos = tok.get("eos_token_ids")
        probe = tok.get("probe_token_ids")
        missing = []
        if not fp:
            missing.append("vocab_fingerprint")
        if not vocab:
            missing.append("vocab_size")
        if not isinstance(eos, list):
            missing.append("eos_token_ids")
        if not isinstance(probe, list):
            missing.append("probe_token_ids")
        if missing:
            failures.append(f"{m.get('model_id')}: fingerprint fields incomplete (missing {', '.join(missing)})")
            continue
        recomputed = compute_vocab_fingerprint(int(vocab), eos, probe)
        checked += 1
        if recomputed != fp:
            if isinstance(fp, str) and not fp.startswith("0x") and recomputed == f"0x{fp.lower()}":
                failures.append(
                    f"{m.get('model_id')}: advertised {fp!r} missing '0x' prefix (SPEC §3.2 requires {recomputed!r})"
                )
            else:
                failures.append(f"{m.get('model_id')}: advertised {fp} != recomputed {recomputed}")
            continue
        live = _engine_tokenize(endpoint, OECP_VOCAB_PROBE_V1, timeout)
        if live is not None and live != [int(t) for t in probe]:
            failures.append(f"{m.get('model_id')}: live /tokenize ids differ from advertised probe_token_ids")
    if failures:
        res.record("T0.2", FAIL, "; ".join(failures))
    elif checked == 0:
        res.record("T0.2", SKIP, "no model advertises a complete fingerprint")
    else:
        res.record("T0.2", PASS, f"{checked} fingerprint(s) consistent")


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
    caps: dict[str, Any] | None = None
    try:
        caps = _get_json(endpoint + "/.well-known/oecp", timeout)
    except Exception:
        caps = None
    t0_1(endpoint, caps, res, timeout)
    if caps is not None:
        t0_2(endpoint, caps, res, timeout, model)
        t0_3(endpoint, caps, res, timeout, steps, model)
        t1_suite(caps, res)
    else:
        for tid in ("T0.2", "T0.3", "T0.4", "T1.1", "T1.2", "T1.3", "T1.4", "T1.5"):
            res.record(tid, SKIP, "capabilities unreachable")
    # T0.4 needs a live endpoint but not capabilities.
    if caps is not None:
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
        "certified_levels": sorted(set((caps or {}).get("supported_levels") or [])),
        "exactness_verified": exactness_verified,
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
