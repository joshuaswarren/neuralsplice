"""Whole-prefill offload admission. One decision.

The composer router cannot import this package (lane boundary). It runs
`python xkv/admit.py check` on the same file. The decode service imports it.

A failed comparison is not localized here. `xkv/bisect.py` names the first
diverging bitexact.trace.v1 stage; that diagnostic does not admit a pair.

A pair is admitted only when a prior exact comparison recorded content-identical
weights and reference-equivalent boundary state, recurrent arrays, next id and
continuation, and the exposed time

    Pfast + export + wire + import + Dfast + queue - overlap

 is strictly less than both endpoints alone. Before releasing tokens, the
 measured client wall plus queue must also beat both endpoints. Matching
 weight labels, a requantized checkpoint, or a nonzero KL tolerance is not
 that comparison. No record means the pair is unverified and is not admitted.

overlap_s is time the caller already counted in more than one term. This
function does not invent hidden overlap. shortcut: no stage trace here,
upgrade when a live trace reports hidden time.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Mapping
from pathlib import Path

TERMS = ("pfast_s", "export_s", "wire_s", "import_s", "dfast_s", "queue_s")
_HASH = re.compile(r"^[0-9a-f]{64}$")
_FLAGS = ("tokens_equal", "state_equal", "recurrent_equal", "continuation_equal")


class AdmissionError(ValueError):
    """The pair is not admitted. The caller must not release its tokens."""


def nonnegative_seconds(value: object) -> float | None:
    """A finite JSON duration in seconds, or None when it cannot be used."""
    if type(value) not in (int, float):
        return None
    try:
        seconds = float(value)
    except OverflowError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _num(obj: Mapping, key: str) -> float | str:
    if key not in obj:
        return f"missing {key}"
    seconds = nonnegative_seconds(obj[key])
    return seconds if seconds is not None else f"bad {key}"


def _record(proof: Mapping) -> str | None:
    """None when the record is an exact matched-precision comparison that itself wins."""
    if not isinstance(proof, dict):
        return "unverified pair"
    pair = proof.get("pair")
    ver = proof.get("verification")
    measured = proof.get("measured")
    if not isinstance(pair, dict) or not isinstance(ver, dict) or not isinstance(measured, dict):
        return "unverified pair"
    if ver.get("weight_identity") != "content-hash":
        return "unverified pair: weight identity is not a content hash"
    if ver.get("requantized") is not False:
        return "unverified pair: requantized weights"
    kl = ver.get("kl_tolerance")
    if type(kl) is bool or type(kl) not in (int, float) or kl != 0:
        return "unverified pair: KL tolerance"
    for flag in _FLAGS:
        if ver.get(flag) is not True:
            return f"unverified pair: {flag} is not exact"
    layout = ver.get("layout")
    permutation = (
        isinstance(layout, dict)
        and set(layout) == {"permutation", "inverse"}
        and type(layout.get("permutation")) is str
        and type(layout.get("inverse")) is str
        and layout["permutation"]
        and layout["inverse"]
        and ver.get("inverse_applied") is True
    )
    if layout != "identity" and not permutation:
        return "unverified pair: layout has no exact inverse"
    weights = _weights(pair)
    if isinstance(weights, str):
        return weights
    abi = pair.get("state_abi")
    if not isinstance(abi, dict):
        return "unverified pair: no state abi"
    for key in ("n_layer", "n_head_kv", "head_dim", "head_dim_v"):
        if type(abi.get(key)) is not int or abi[key] < 1:
            return f"unverified pair: bad {key}"
    if type(abi.get("rope_style")) is not str or not abi["rope_style"]:
        return "unverified pair: bad rope"
    if type(abi.get("k_encoding")) is not str or type(abi.get("v_encoding")) is not str:
        return "unverified pair: bad state encoding"
    shapes = abi.get("state_shapes")
    if not isinstance(shapes, dict):
        return "unverified pair: recurrent shapes not recorded"
    if measured.get("source") != "live-client":
        return "unverified pair: timing was not measured by a live client"
    lo, hi = measured.get("prompt_lo"), measured.get("prompt_hi")
    if type(lo) is not int or type(hi) is not int or not 1 <= lo <= hi:
        return "unverified pair: bad length bucket"
    if _beats(measured) is not None:
        return "unverified pair: measured crossover does not win"
    return certunda_gap(proof)


def certunda_gap(proof) -> str | None:
    """None when Certunda metadata is absent or every borderline layer was recomputed exactly.

    arXiv:2612.12468 stores a value only when its error interval rounds to one BF16
    value, or after an exact recompute. A cast through FP32 can round twice, and a
    tile-dependent running max is not the certified attention path. k_c=16 is the
    chunk that paper certified. This does not replace the content-hash check.
    """
    if not isinstance(proof, dict) or "certunda" not in proof:
        return None
    block = proof["certunda"]
    if not isinstance(block, dict) or block.get("version") != "certunda.border.v1":
        return "unverified pair: certunda metadata"
    if block.get("rounding") != "bitpattern":
        return "unverified pair: certunda rounding must use the BF16 bit pattern, not a cast through FP32"
    if block.get("k_c") != 16:
        return "unverified pair: certunda k_c must be 16"
    if block.get("running_max") != "integer-base-2":
        return "unverified pair: certunda running max must be an integer base-2"
    layers = block.get("layers")
    if not isinstance(layers, list) or not layers:
        return "unverified pair: certunda names no layers"
    seen: set[str] = set()
    for layer in layers:
        if not isinstance(layer, dict):
            return "unverified pair: certunda layer is not an object"
        name, outputs, borderline = layer.get("name"), layer.get("outputs"), layer.get("borderline")
        if type(name) is not str or not name or name in seen:
            return "unverified pair: certunda layer name"
        seen.add(name)
        if type(outputs) is bool or type(outputs) is not int or outputs < 1:
            return f"unverified pair: certunda layer {name} outputs"
        if type(borderline) is bool or type(borderline) is not int or not 0 <= borderline <= outputs:
            return f"unverified pair: certunda layer {name} borderline"
        if layer.get("certified") is not True:
            return f"unverified pair: certunda layer {name} is not certified"
    return None


def borderline_layers(proof) -> list[str]:
    """Certified layers whose fast path crossed a rounding boundary and was recomputed."""
    if certunda_gap(proof) is not None or not isinstance(proof, dict):
        return []
    block = proof.get("certunda")
    if not isinstance(block, dict):
        return []
    return [layer["name"] for layer in block["layers"] if layer["borderline"] > 0]


def _weights(pair: Mapping) -> str | None:
    pre, dec = pair.get("prefill_weight"), pair.get("decode_weight")
    if not isinstance(pre, dict) or not isinstance(dec, dict):
        return "unverified pair: no weight record"
    for side in (pre, dec):
        if side.get("type") in (None, "", "unknown") or side.get("scheme") in (None, "", "unknown"):
            return "unverified pair: weight label is unknown"
        if not _HASH.fullmatch(str(side.get("content_hash", ""))):
            return "unverified pair: weight hash is not a content hash"
    if pre["content_hash"] != dec["content_hash"] or pre["type"] != dec["type"] or pre["scheme"] != dec["scheme"]:
        return "unverified pair: effective weights differ"
    if type(pair.get("prefill_model_id")) is not str or type(pair.get("decode_model_id")) is not str:
        return "unverified pair: no model id"
    return None


def _beats(timing: Mapping, *, bound_from: Mapping | None = None) -> str | None:
    """None when the exposed sum is strictly under both standalone times."""
    source = bound_from or timing
    numbers: dict[str, float] = {}
    for key in (*TERMS, "overlap_s"):
        got = _num(timing, key)
        if isinstance(got, str):
            return got
        numbers[key] = got
    ta, tb = _num(source, "ta_s"), _num(source, "tb_s")
    if isinstance(ta, str):
        return ta
    if isinstance(tb, str):
        return tb
    exposed = sum(numbers[key] for key in TERMS) - numbers["overlap_s"]
    if exposed < 0:
        return "overlap exceeds the serial sum"
    if not exposed < min(ta, tb):
        return "offload does not beat both endpoints alone"
    return None


def binds(proof: Mapping, observed: Mapping) -> str | None:
    """None when this live descriptor is the verified pair, not merely the same label."""
    reason = _record(proof)
    if reason:
        return reason
    if not isinstance(observed, dict):
        return "unverified pair: no live observation"
    pair = proof["pair"]
    abi = pair["state_abi"]
    want = {
        "model_id": pair["prefill_model_id"],
        "decode_model_id": pair["decode_model_id"],
        "n_layer": abi["n_layer"],
        "n_head_kv": abi["n_head_kv"],
        "head_dim": abi["head_dim"],
        "head_dim_v": abi["head_dim_v"],
        "rope_style": abi["rope_style"],
        "k_encoding": abi["k_encoding"],
        "v_encoding": abi["v_encoding"],
        "weight_hash": pair["prefill_weight"]["content_hash"],
        "decode_weight_hash": pair["decode_weight"]["content_hash"],
    }
    for key, expected in want.items():
        if observed.get(key) != expected:
            return f"unverified pair: {key} mismatch"
    if observed.get("layer_formats"):
        return "unverified pair: per-layer format override"
    if observed.get("state_shapes") != abi["state_shapes"]:
        return "unverified pair: recurrent shape mismatch"
    for key in ("tokens_equal", "recurrent_ok", "clocks_consistent"):
        if observed.get(key) is not True:
            return f"unverified pair: {key} failed"
    return None


def refusal(
    proof,
    *,
    prompt_tokens: int,
    live: Mapping | None = None,
    complete: bool = False,
    timing: bool = True,
    observed: Mapping | None = None,
) -> str | None:
    """None means admit. Any string is a refusal; the pair must not be released."""
    reason = _record(proof)
    if reason:
        return reason
    if observed is not None:
        reason = binds(proof, observed)
        if reason:
            return reason
    if not timing:
        return None
    if type(prompt_tokens) is not int or isinstance(prompt_tokens, bool) or prompt_tokens < 1:
        return "bad prompt length"
    measured = proof["measured"]
    if not measured["prompt_lo"] <= prompt_tokens <= measured["prompt_hi"]:
        return "no measured bucket for this prompt length"
    if complete:
        if not isinstance(live, dict):
            return "no live client timing"
        for key in (*TERMS, "overlap_s", "client_e2e_s"):
            if key not in live:
                return f"missing live {key}"
        used = live
    else:
        used = dict(measured)
        if live:
            if not isinstance(live, dict):
                return "bad live timing"
            used.update(live)
    reason = _beats(used, bound_from=measured)
    if reason:
        return reason
    faster_endpoint = min(float(measured["ta_s"]), float(measured["tb_s"]))
    if isinstance(live, dict) and "client_wall_s" in live:
        wall = _num(live, "client_wall_s")
        if isinstance(wall, str):
            return wall
        if not wall < faster_endpoint:
            return "live client wall does not beat both endpoints"
    if complete:
        e2e = _num(used, "client_e2e_s")
        if isinstance(e2e, str):
            return e2e
        queue = float(used["queue_s"])
        accounted = sum(float(used[key]) for key in TERMS) - float(used["overlap_s"]) - queue
        if abs(accounted - e2e) > max(0.05, 0.1 * e2e):
            return "live components do not account for the client clock"
        # The accounting tolerance reconciles clocks; it is not a speedup
        # tolerance. client_e2e_s starts after the separately charged queue.
        if not e2e + queue < faster_endpoint:
            return "live client wall plus queue does not beat both endpoints"
    return None


def _load_bisect():
    import importlib.util

    path = Path(__file__).with_name("bisect.py")
    spec = importlib.util.spec_from_file_location("xkv_bisect", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError("bisect.py is missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bisect_cli(raw: str) -> int:
    try:
        req = json.loads(raw or "null")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not isinstance(req, dict):
        print("body must be an object", file=sys.stderr)
        return 2
    try:
        found = _load_bisect().diagnose(req.get("left"), req.get("right"))
    except Exception as exc:
        name = type(exc).__name__
        if name not in ("TraceError", "FileNotFoundError"):
            raise
        json.dump({"diverged": None, "error": str(exc)}, sys.stdout)
        sys.stdout.write("\n")
        return 1
    if "proof" in req:
        reason = certunda_gap(req["proof"])
        if reason:
            json.dump({"diverged": None, "error": reason, "admitted": False}, sys.stdout)
            sys.stdout.write("\n")
            return 1
        if isinstance(req["proof"], dict) and "certunda" in req["proof"]:
            names = borderline_layers(req["proof"])
            found["borderline_layers"] = names
            found["diverged_borderline"] = found.get("stage") in names
            found["borderline_certified"] = True
    json.dump(found, sys.stdout)
    sys.stdout.write("\n")
    return 0 if not found["diverged"] else 1


def _main(argv: list[str]) -> int:
    if argv == ["bisect"]:
        return _bisect_cli(sys.stdin.read())
    if argv != ["check"]:
        print("usage: admit.py check|bisect", file=sys.stderr)
        return 2
    try:
        req = json.loads(sys.stdin.read() or "null")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not isinstance(req, dict):
        print("body must be an object", file=sys.stderr)
        return 2
    reason = refusal(
        req.get("proof"),
        prompt_tokens=req.get("prompt_tokens", 0),
        live=req.get("live"),
        complete=req.get("complete") is True,
        timing=req.get("timing", True) is not False,
        observed=req.get("observed"),
    )
    json.dump({"admitted": reason is None, "reason": reason}, sys.stdout)
    sys.stdout.write("\n")
    return 0 if reason is None else 1


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
