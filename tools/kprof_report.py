#!/usr/bin/env python3
"""Aggregate libkprof JSON files (tools/cupti_kprof.cpp) into per-arm kernel-share tables.

Usage: kprof_report.py DIR   (reads DIR/kprof-A-*.json plain and DIR/kprof-B-*.json managed)
CUPTI returns mangled kernel names; the ggml_type enum values below are llama.cpp's.
"""
import collections
import glob
import json
import math
import re
import sys

GGML_TYPE = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
             16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S"}


class ProfError(ValueError):
    """A kprof JSON that does not meet the record contract, with the file named."""

RULES = [  # (regex on the mangled name, label builder)
    (r"mul_mat_vec_qIL9ggml_type(\d+)ELi(\d+)", lambda m: f"mmvq {GGML_TYPE.get(int(m[1]), 't' + m[1])} ncols={m[2]}"),
    (r"mul_mat_vec_fI", lambda m: "mmvf (GEMV f32/f16)"),
    (r"quantize_q8_1", lambda m: "quantize_q8_1"),
    (r"flash_attn_ext_f16ILi(\d+)ELi\d+ELi(\d+)", lambda m: f"fattn_f16 D={m[1]} ncols={m[2]}"),
    (r"flash_attn_ext_vecILi(\d+)ELi(\d+)", lambda m: f"fattn_vec D={m[1]} ncols={m[2]}"),
    (r"flash_attn_stream_k_fixup", lambda m: "fattn_stream_k_fixup"),
    (r"flash_attn", lambda m: "fattn_other"),
    (r"gated_delta_net", lambda m: "delta-net (gated_delta_net)"),
    (r"ssm_conv|ssm_scan", lambda m: "ssm"),
    (r"rms_norm", lambda m: "rms_norm"),
    (r"mul_mat_q", lambda m: "mmq (batched)"),
    (r"k_get_rows|mul_mat_id|get_rows", lambda m: "moe_id/get_rows"),
    (r"rope", lambda m: "rope"),
    (r"bin_bcast", lambda m: "bin_bcast (add/mul)"),
    (r"unary|silu|swiglu|glu|gelu", lambda m: "unary/glu"),
    (r"soft_max|topk|argsort", lambda m: "softmax/topk"),
    (r"cpy|dup|concat", lambda m: "copy/concat"),
]


def family(name):
    for pat, label in RULES:
        m = re.search(pat, name)
        if m:
            return label(m)
    return "other"


def _finite(v):
    """The #418 _measurement shape: numbers only, bools excluded, NaN/inf out."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load(paths):
    """Aggregate the per-file contract (total_kernel_ns, total_kernels, window_ns
    finite >= 0; kernels a list of {name, n, ns, reg}) refusing by file and field
    name — a truncated or malformed capture names itself, like the MATRIX.json
    loader's #418 holes, instead of dying as a bare KeyError mid-aggregate."""
    agg = collections.defaultdict(lambda: [0, 0, 0])  # launches, ns, regs
    total_ns = window = 0.0
    total_n = 0  # a count, not a measure: starting it at 0.0 prints "3.0 kernels"
    for p in paths:
        with open(p) as fh:
            try:
                d = json.load(fh)
            except json.JSONDecodeError as exc:
                raise ProfError(f"{p}: unreadable kprof JSON: {exc}") from None
        if not isinstance(d, dict):
            raise ProfError(f"{p}: top level must be a JSON object")
        for key in ("total_kernel_ns", "window_ns"):
            v = d.get(key)
            if not _finite(v) or v < 0:
                raise ProfError(f"{p}: {key} must be a finite number >= 0, got {v!r}")
        # a launch count, not a measure: refusing non-ints keeps the header's
        # {n} plain (1,234,567, not 1.23457e+06) like the per-kernel n and reg
        if type(d.get("total_kernels")) is not int or d["total_kernels"] < 0:
            raise ProfError(f"{p}: total_kernels must be a non-negative int, "
                            f"got {d.get('total_kernels')!r}")
        kernels = d.get("kernels")
        if not isinstance(kernels, list):
            raise ProfError(f"{p}: kernels must be a list")
        total_ns += d["total_kernel_ns"]
        total_n += d["total_kernels"]
        window += d["window_ns"]
        for i, k in enumerate(kernels):
            if not isinstance(k, dict):
                raise ProfError(f"{p}: kernels[{i}] must be an object")
            name = k.get("name")
            if not isinstance(name, str) or not name:
                raise ProfError(f"{p}: kernels[{i}].name must be a non-empty string, got {name!r}")
            for key, v, want_int in (("n", k.get("n"), True), ("ns", k.get("ns"), False),
                                     ("reg", k.get("reg"), True)):
                bad = (type(v) is not int or v < 0) if want_int else (not _finite(v) or v < 0)
                if bad:
                    raise ProfError(f"{p}: kernels[{i}].{key} must be a "
                                    f"{'finite number' if not want_int else 'non-negative int'} >= 0, got {v!r}")
            a = agg[family(name)]
            a[0] += k["n"]
            a[1] += k["ns"]
            a[2] = max(a[2], k["reg"])
    return agg, total_ns, total_n, window


def table(label, paths, top=16):
    agg, tot, n, win = load(paths)
    if not tot:
        return f"### {label}: no data ({len(paths)} files)\n"
    if win:
        head = (f"### {label} ({len(paths)} worker runs; {n} kernels, {tot / 1e6:.1f} ms GPU kernel time, "
                f"{win / 1e6:.1f} ms summed window, {100 * tot / win:.0f}% GPU-busy)")
    else:
        # a capture with no window cannot state GPU-busy: say so instead of
        # dividing by zero
        head = (f"### {label} ({len(paths)} worker runs; {n} kernels, "
                f"{tot / 1e6:.1f} ms GPU kernel time, window unknown)")
    rows = ["| kernel family | share | time (ms) | launches | us/launch | regs |", "|---|---:|---:|---:|---:|---:|"]
    for fam, (cnt, ns, reg) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:top]:
        # a family with zero recorded launches (CUPTI registers before the
        # first launch) has no per-launch time: an en dash, not 0/0
        per_launch = f"{ns / cnt / 1e3:.1f}" if cnt else "–"
        rows.append(f"| {fam} | {100 * ns / tot:.1f}% | {ns / 1e6:.2f} | {cnt} | {per_launch} | {reg} |")
    return "\n".join([head, ""] + rows) + "\n"


if __name__ == "__main__":
    base = sys.argv[1]
    # Optional second argument names the managed arm's drafter and K; the default is the 5060 Ti receipt's.
    managed = sys.argv[2] if len(sys.argv) > 2 else "ngram-simple, K=3"
    for arm, label in (("A", "A plain decode"), ("B", f"B managed split-VERIFY ({managed})")):
        print(table(label, sorted(glob.glob(f"{base}/kprof-{arm}-*.json"))))
