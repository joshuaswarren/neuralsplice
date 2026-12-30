"""Probe an upstream OpenAI-compatible engine and build the OECP-1 L0
capabilities document (SPEC.md section 3.1).

The adapter is a shim: it never invents capability. Anything the upstream
does not expose is reported ``absent`` or omitted, and exactness claims the
adapter cannot substantiate stay at their fail-closed defaults.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import platform
import subprocess
import urllib.error
import urllib.request
from typing import Any, TypeGuard

from . import OECP_ABI_VERSION, OECP_VERSION, OECP_VOCAB_PROBE_V1
from .cxl_shm import is_cxl_shm_available
from .fingerprint import compute_vocab_fingerprint, gguf_attention_facts, gguf_model_facts
from .parallelism import parse_parallelism
from .uds_bin import UDS_MAX_PAYLOAD, is_uds_bin_available, probe_uds_bin

TIMEOUT_S = 5.0

# GGUF architecture -> OECP state_topology.kind. Anything not listed is
# reported as "unknown" rather than guessed.
_ARCH_TOPOLOGY = {
    "llama": "dense_kv",
    "qwen2": "dense_kv",
    "qwen3": "dense_kv",
    "qwen3moe": "dense_kv",
    "gemma3": "dense_kv",
    "gemma4": "dense_kv",
    "glm4": "dense_kv",
    "glm4moe": "dense_kv",
    "minicpm5_moe": "dense_kv",
    "qwen3next": "hybrid_gdn",
    "qwen35": "hybrid_gdn",
    "qwen35moe": "hybrid_gdn",
    "qwen3_5": "hybrid_gdn",
    "qwen3_5moe": "hybrid_gdn",
    "qwen3_8": "hybrid_gdn",
    "qwen4exp": "hybrid_gdn",
    "qwen4": "hybrid_gdn",
    "deepseek2": "mla_latent",
    "deepseek3": "mla_latent",
    "deepseek4": "mla_latent",
    "kimi_linear": "hybrid_gdn",
    "lfm2": "hybrid_gdn",
    "lfm2moe": "hybrid_gdn",
    "lfm3": "hybrid_gdn",
    "nemochonk": "hybrid_gdn",
    "mamba": "ssm_mamba",
    "falcon_h1": "hybrid_gdn",
}


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = TIMEOUT_S) -> Any:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except http.client.HTTPException as exc:  # a cut or non-HTTP reply raises these; they are not OSErrors
        raise OSError(f"the reply from {url} failed: {exc!r}") from exc


def http_get(url: str, timeout: float = TIMEOUT_S) -> Any:
    return http_json(url, timeout=timeout)


def _gpu_summary() -> dict[str, Any]:
    try:
        out = (
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            .stdout.strip()
            .splitlines()
        )
    except (OSError, subprocess.SubprocessError):
        return {"accelerator_kind": "unknown", "device_name": platform.machine()}
    if not out:
        return {"accelerator_kind": "unknown", "device_name": platform.machine()}
    # Of several GPUs, the one with the most memory speaks for the host; the first line is only the lowest bus address.
    rows = [(name.strip(), int("".join(c for c in mem if c.isdigit()) or 0))
            for name, _, mem in (line.partition(",") for line in out)]
    name, mib = max(rows, key=lambda row: row[1])
    # nvidia-smi lists CUDA devices only, whatever they are called ("Tesla T4" has no vendor in its name).
    hardware: dict[str, Any] = {"accelerator_kind": "cuda", "device_name": name}
    if mib:
        hardware["memory_total_bytes"] = mib * 1024 * 1024
    return hardware


def valid_token_ids(ids: Any, vocab_size: int = 2**32) -> TypeGuard[list[int]]:
    return isinstance(ids, list) and all(type(t) is int and 0 <= t < vocab_size for t in ids)


def probe_tokenize(base: str, text: str, timeout: float = TIMEOUT_S) -> list[int] | None:
    """Best-effort probe-string tokenization via the engine's own endpoints."""
    for path, payload in (
        ("/tokenize", {"content": text, "add_special": False, "parse_special": True}),
        ("/v1/tokenize", {"prompt": text}),
    ):
        try:
            data = http_json(base + path, payload, timeout)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        tokens = data.get("tokens") or data.get("input_ids") or data.get("token_ids")
        if tokens and valid_token_ids(tokens):
            return tokens
    return None


def discover_models(base: str) -> list[dict[str, Any]]:
    """Return the loaded-model descriptors advertised by the upstream."""
    models: list[dict[str, Any]] = []
    try:
        listing = http_get(base + "/v1/models")
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        listing = {}
    entries = listing.get("data") or listing.get("models") or []
    for entry in entries:
        mid = entry.get("id") or entry.get("name") or entry.get("model")
        if not mid:
            continue
        models.append({"model_id": str(mid), "_raw": entry})
    return models


def _props(base: str) -> dict[str, Any]:
    try:
        data = http_get(base + "/props")
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _tokenize_probe_or_fallback(base: str, facts: dict[str, Any]) -> tuple[list[int] | None, str]:
    """Tokenize the OECP probe via the engine; fall back to a declared id list."""
    ids = probe_tokenize(base, OECP_VOCAB_PROBE_V1)
    if ids is not None:
        return ids, "engine_tokenize"
    declared = facts.get("probe_token_ids")
    if isinstance(declared, list):
        return [int(t) for t in declared], "declared"
    return None, "unavailable"


def build_capabilities(
    base: str,
    engine_name: str,
    gguf_path: str | None = None,
    declared: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the L0 capabilities document for the upstream at ``base``."""
    declared = declared or {}
    props = _props(base)
    facts = gguf_model_facts(gguf_path) if gguf_path else {}

    engine: dict[str, Any] = {"name": engine_name}
    build_info = props.get("build_info")
    if isinstance(build_info, str) and build_info:
        engine["version"] = build_info
        engine["build_id"] = build_info
    alias = props.get("model_alias")
    if isinstance(alias, str) and alias:
        engine["model_alias"] = alias

    models_out: list[dict[str, Any]] = []
    for model in discover_models(base):
        mid = model["model_id"]
        entry: dict[str, Any] = {
            "model_id": mid,
            "architecture": facts.get("architecture", "unknown"),
        }
        # A /v1/models extension is optional, not an OECP conformance claim.
        # Never infer the group from host inventory or a sibling model.
        if "parallelism" in model["_raw"]:
            with contextlib.suppress(ValueError):
                entry["parallelism"] = parse_parallelism(model["_raw"]["parallelism"])
        if facts.get("general_name"):
            entry["general_name"] = facts["general_name"]
        vocab_size = declared.get("vocab_size") or facts.get("vocab_size")
        eos_ids = declared.get("eos_token_ids") or facts.get("eos_token_ids") or []
        probe_ids, probe_source = _tokenize_probe_or_fallback(base, declared)
        if vocab_size and eos_ids is not None and probe_ids is not None:
            fingerprint = compute_vocab_fingerprint(int(vocab_size), eos_ids, probe_ids)
            entry["tokenizer"] = {
                "vocab_size": int(vocab_size),
                "eos_token_ids": [int(e) for e in eos_ids],
                "vocab_fingerprint": fingerprint,
                "probe_version": 1,
                "probe_token_ids": probe_ids,
                "probe_source": probe_source,
            }
        else:
            entry["tokenizer"] = {"vocab_fingerprint": None, "probe_version": 1}
        arch = entry["architecture"]
        topology_kind = _ARCH_TOPOLOGY.get(arch, "unknown")
        attn = gguf_attention_facts(gguf_path) if gguf_path else {}
        entry["state_topology"] = {
            "kind": topology_kind,
            "kv_layers": [],
            "recurrent_layers": [],
            "mla_layers": [],
            "kv_dtype": "undeclared",
            "rope_style": "undeclared",
            "rope_theta": None,
            "dim_order": "undeclared",
            "hadamard_k": 0,
            "hadamard_v": 0,
            # KVQSA: the hybrid SWA/global mask facts a top-K page
            # handoff needs. Fields the GGUF does not declare stay null;
            # "encoding" names the wire format the adapter speaks, not a
            # claim the upstream can produce the summary.
            "kvqsa": {
                "summary_encoding": "xkv-kvqsa-bitset/1",
                "kv_layers_declared": attn.get("n_layer"),
                "swa_window_tokens": attn.get("sliding_window"),
                "swa_global_pattern": attn.get("sliding_window_pattern"),
            },
        }
        # An L0 shim cannot substantiate any exactness claim beyond the
        # fail-closed defaults; batched verify width 1 is always honest.
        entry["exactness"] = {
            "reference_mode": True,
            "greedy_batched_exact_max_width": 1,
            "rollback_exact": False,
            "rollback_strategy": "undeclared",
            "rollback_max_depth": 0,
            "kv_import_exact": False,
            "concurrency_exact": False,
            "calibration": "l0_shim_uncalibrated",
        }
        entry["features"] = {
            "prefill": "supported" if _upstream_alive(base) else "absent",
            "verify_batch": "absent",
            "verify_sampled": "absent",
            "verify_prefix_early_stop": "absent",
            "commit_rewind": "absent",
            "checkpoint": "absent",
            "draft": "absent",
            "managed_round": "absent",
            "native_drafters": [],
            "step_metrics_tap": "absent",
            "state_export": "absent",
            "state_import": "absent",
            "prefix_hash_dedup": "absent",
            "layer_span": "absent",
            "sublayer_parts": [],
            "tap_layers": "absent",
            "carrier_layout": "none",
        }
        models_out.append(entry)

    uds_available = is_uds_bin_available()
    uds_path = declared.get("uds_bin_path")
    uds_desc: dict[str, Any] = {
        "supported": uds_available,
        "version": OECP_ABI_VERSION if uds_available else 0,
        "max_payload_bytes": UDS_MAX_PAYLOAD,
        "mode": "0600",
    }
    if isinstance(uds_path, str) and uds_path:
        uds_desc["path"] = uds_path
        uds_desc["live"] = probe_uds_bin(uds_path) if uds_available else False

    cxl_available = is_cxl_shm_available()
    bulk_state: list[str] = ["cxl_shm"] if cxl_available else []
    transports: dict[str, Any] = {
        "http": {"base_url": base},
        "uds_bin": uds_desc,
        "shm_spsc": {"supported": False, "version": 0},
        "bulk_state": bulk_state,
    }
    cxl_path = declared.get("cxl_shm_path")
    if isinstance(cxl_path, str) and cxl_path:
        transports["cxl_shm"] = {
            "supported": cxl_available,
            "version": OECP_ABI_VERSION if cxl_available else 0,
            "path": cxl_path,
            "mode": "0600",
        }

    caps: dict[str, Any] = {
        "oecp_version": OECP_VERSION,
        "engine": engine,
        "supported_levels": [0],
        "transports": transports,
        "hardware": _gpu_summary(),
        "models": models_out,
        "adapter": {
            "kind": "oecp-l0-shim",
            "note": "L0 discovery shim over an OpenAI-compatible upstream; "
            "no L1/L2 operations are implemented by this adapter.",
        },
    }
    return caps


_ALIVE_PROBE_DONE: dict[str, bool] = {}


def _upstream_alive(base: str) -> bool:
    if base in _ALIVE_PROBE_DONE:
        return _ALIVE_PROBE_DONE[base]
    ok = False
    for path in ("/health", "/v1/models"):
        try:
            http_get(base + path, timeout=2.0)
            ok = True
            break
        except (urllib.error.URLError, OSError, json.JSONDecodeError):
            continue
    _ALIVE_PROBE_DONE[base] = ok
    return ok
