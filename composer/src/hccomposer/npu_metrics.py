"""Pure-stdlib Prometheus text exposition renderer for NeuralSplice NPU telemetry.

Renders ``FleetMeshRouter.npu_status()`` into Prometheus 0.0.4 text format
(``text/plain; version=0.0.4; charset=utf-8``) with:
- Zero duplicate ``# HELP`` / ``# TYPE`` declarations per metric family.
- Proper Prometheus label value escaping (``\\``, ``"``, ``\\n``).
- Strict finite numeric filtering (skips ``None``, ``bool``, ``NaN``, ``Inf``).
- Zero ``numpy`` or third-party imports.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

_REQUEST_COUNTER_KEYS: dict[str, str] = {
    "router": "requests",
    "multimodal": "prespliced_requests",
    "kv_evict": "requests",
    "tree_pruner": "requests",
    "watchdog": "streams_monitored",
    "thinking_budget": "requests",
    "prompt_shield": "requests",
    "egress_shield": "requests",
    "semantic_cache": "lookups",
    "tool_pruner": "calls",
    "turn_compactor": "calls",
    "anti_spiral": "requests",
}

_ACTION_MAPPINGS: dict[str, tuple[tuple[str, str], ...]] = {
    "router": (
        ("npu_calls", "npu_calls"),
        ("sticky_hits", "sticky_hits"),
    ),
    "multimodal": (
        ("audio_parts", "audio_parts_total"),
        ("image_parts", "image_parts_total"),
        ("fail_open", "fail_open_count"),
        ("rejected", "rejected_count"),
    ),
    "kv_evict": (
        ("compacted", "compacted_requests"),
        ("pages_evicted", "pages_evicted_total"),
        ("bypassed", "bypassed_requests"),
    ),
    "tree_pruner": (
        ("branches_scored", "branches_scored_total"),
        ("branches_kept", "branches_kept_total"),
    ),
    "watchdog": (
        ("spirals_detected", "spirals_detected"),
        ("recoveries_attempted", "recoveries_attempted"),
        ("recoveries_succeeded", "recoveries_succeeded"),
        ("aborted_streams", "aborted_streams"),
        ("greedy_bypassed", "greedy_bypassed"),
    ),
    "thinking_budget": (
        ("caller_preserved", "caller_preserved"),
    ),
    "prompt_shield": (
        ("warned", "warned"),
        ("blocked", "blocked"),
        ("clean", "clean"),
        ("bypassed", "bypassed"),
        ("secret_matches", "secret_matches"),
    ),
    "egress_shield": (
        ("redacted", "redacted"),
        ("warned", "warned"),
        ("blocked", "blocked"),
        ("clean", "clean"),
        ("bypassed", "bypassed"),
        ("redactions_total", "redactions_total"),
    ),
    "semantic_cache": (
        ("hits", "hits"),
        ("misses", "misses"),
        ("bypasses", "bypasses"),
        ("invariant_rejects", "invariant_rejects"),
        ("stores", "stores"),
        ("evictions", "evictions"),
        ("expirations", "expirations"),
        ("hub_errors", "hub_errors"),
    ),
    "tool_pruner": (
        ("pruned", "pruned_requests"),
        ("tools_dropped", "total_tools_dropped"),
        ("sticky_hits", "sticky_hits"),
        ("sticky_refreshes", "sticky_refreshes"),
        ("fail_open", "fail_open_count"),
    ),
    "turn_compactor": (
        ("compacted", "compacted_requests"),
        ("turns_dropped", "total_turns_dropped"),
        ("fail_open", "fail_open_count"),
        ("bypassed", "bypassed_requests"),
    ),
    "anti_spiral": (
        ("nudged", "nudged"),
        ("bypassed", "bypassed"),
        ("greedy_bypassed", "greedy_bypassed"),
        ("caller_preserved", "caller_preserved"),
        ("session_feedback_events", "session_feedback_events"),
    ),
}

_LATENCY_KEYS: tuple[str, ...] = ("npu_ms_total", "total_npu_ms", "embed_ms_total", "total_ms")


def _escape_label_value(val: str) -> str:
    return val.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labels: Mapping[str, str]) -> str:
    if not labels:
        return ""
    parts = [f'{k}="{_escape_label_value(str(v))}"' for k, v in labels.items()]
    return "{" + ",".join(parts) + "}"


def _finite_number(val: Any) -> int | float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        try:
            f = float(val)
        except OverflowError:
            return None
        return val if math.isfinite(f) else None
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    return None


def _format_number(val: int | float) -> str:
    if isinstance(val, int):
        return str(val)
    formatted = f"{val:.6f}".rstrip("0").rstrip(".")
    return formatted if formatted and formatted != "-0" else "0"


def _append_family(
    lines: list[str],
    name: str,
    metric_type: str,
    help_text: str,
    samples: list[tuple[Mapping[str, str], int | float]],
) -> None:
    finite_samples = [
        (labels, value)
        for labels, value in samples
        if _finite_number(value) is not None
    ]
    if not finite_samples:
        return
    lines.append(f"# HELP {name} {help_text}")
    lines.append(f"# TYPE {name} {metric_type}")
    for labels, value in finite_samples:
        lines.append(f"{name}{_format_labels(labels)} {_format_number(value)}")


def render_prometheus_metrics(npu_status: Mapping[str, Any]) -> str:
    """Render ``FleetMeshRouter.npu_status()`` as Prometheus 0.0.4 text exposition."""
    enabled_samples: list[tuple[Mapping[str, str], int | float]] = []
    request_samples: list[tuple[Mapping[str, str], int | float]] = []
    action_samples: list[tuple[Mapping[str, str], int | float]] = []
    chars_saved_samples: list[tuple[Mapping[str, str], int | float]] = []
    cpu_fallback_samples: list[tuple[Mapping[str, str], int | float]] = []
    latency_samples: list[tuple[Mapping[str, str], int | float]] = []
    cache_hit_rate_samples: list[tuple[Mapping[str, str], int | float]] = []
    cache_entries_samples: list[tuple[Mapping[str, str], int | float]] = []
    anti_spiral_sessions_samples: list[tuple[Mapping[str, str], int | float]] = []

    for subsystem, raw_tele in npu_status.items():
        if not isinstance(subsystem, str) or not isinstance(raw_tele, Mapping):
            continue
        is_enabled = 1 if bool(raw_tele.get("enabled")) else 0
        enabled_samples.append(({"subsystem": subsystem}, is_enabled))

        req_key = _REQUEST_COUNTER_KEYS.get(subsystem, "requests")
        req_val = _finite_number(raw_tele.get(req_key))
        if req_val is not None:
            request_samples.append(({"subsystem": subsystem}, req_val))

        for action_name, tele_key in _ACTION_MAPPINGS.get(subsystem, ()):
            act_val = _finite_number(raw_tele.get(tele_key))
            if act_val is not None:
                action_samples.append(({"subsystem": subsystem, "action": action_name}, act_val))

        if subsystem == "kv_evict":
            saved = _finite_number(raw_tele.get("chars_saved_total"))
            if saved is not None:
                chars_saved_samples.append(({"subsystem": subsystem}, saved))
        elif subsystem == "turn_compactor":
            before = _finite_number(raw_tele.get("total_chars_before"))
            after = _finite_number(raw_tele.get("total_chars_after"))
            if before is not None and after is not None:
                try:
                    diff = before - after
                except OverflowError:
                    diff = float("inf")
                derived = _finite_number(max(0, diff))
                if derived is not None:
                    chars_saved_samples.append(({"subsystem": subsystem}, derived))

        fb_val = _finite_number(raw_tele.get("cpu_fallbacks"))
        if fb_val is not None:
            cpu_fallback_samples.append(({"subsystem": subsystem}, fb_val))

        for lat_key in _LATENCY_KEYS:
            lat_val = _finite_number(raw_tele.get(lat_key))
            if lat_val is not None:
                latency_samples.append(({"subsystem": subsystem}, lat_val))
                break

        if subsystem == "semantic_cache":
            hr = _finite_number(raw_tele.get("hit_rate"))
            if hr is not None:
                cache_hit_rate_samples.append(({}, hr))
            elif is_enabled:
                lookups = _finite_number(raw_tele.get("lookups"))
                if lookups == 0:
                    cache_hit_rate_samples.append(({}, 0.0))
            entries = _finite_number(raw_tele.get("entries"))
            if entries is not None:
                cache_entries_samples.append(({}, entries))

        if subsystem == "anti_spiral":
            tracked = _finite_number(raw_tele.get("tracked_sessions"))
            if tracked is not None:
                anti_spiral_sessions_samples.append(({}, tracked))

    lines: list[str] = []
    _append_family(
        lines,
        "splice_npu_subsystem_enabled",
        "gauge",
        "Whether each NeuralSplice NPU subsystem is enabled (1) or disabled (0).",
        enabled_samples,
    )
    _append_family(
        lines,
        "splice_npu_requests_total",
        "counter",
        "Total requests or streams inspected by each NeuralSplice NPU subsystem.",
        request_samples,
    )
    _append_family(
        lines,
        "splice_npu_actions_total",
        "counter",
        "Total subsystem actions taken by each NeuralSplice NPU subsystem.",
        action_samples,
    )
    _append_family(
        lines,
        "splice_npu_chars_saved_total",
        "counter",
        "Total prompt characters saved by NPU compaction subsystems.",
        chars_saved_samples,
    )
    _append_family(
        lines,
        "splice_npu_cpu_fallbacks_total",
        "counter",
        "Total CPU fallback evaluations per NeuralSplice NPU subsystem.",
        cpu_fallback_samples,
    )
    _append_family(
        lines,
        "splice_npu_latency_ms_total",
        "counter",
        "Cumulative NPU inference/embedding latency in milliseconds per subsystem.",
        latency_samples,
    )
    _append_family(
        lines,
        "splice_npu_semantic_cache_hit_rate",
        "gauge",
        "Semantic response cache hit ratio in [0, 1].",
        cache_hit_rate_samples,
    )
    _append_family(
        lines,
        "splice_npu_semantic_cache_entries",
        "gauge",
        "Current number of cached entries in the NPU semantic response cache.",
        cache_entries_samples,
    )
    _append_family(
        lines,
        "splice_npu_anti_spiral_tracked_sessions",
        "gauge",
        "Current number of active tracked sessions in NpuAntiSpiralSampler.",
        anti_spiral_sessions_samples,
    )
    return "\n".join(lines) + "\n"
