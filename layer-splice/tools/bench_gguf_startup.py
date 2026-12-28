"""Compare prelaunch GGUF model profiling at the exact base and candidate SHAs.

Uses locally generated, realistically sized tokenizer headers, not weight
loading. Per-file FADV_DONTNEED requests eviction before cold-labelled legs;
no global page-cache settings are changed or cache misses assumed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import struct
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

from layersplice import auto_router

ORDER = "ABBA"
VOCABS = (152_064, 262_144)


def text(x: bytes) -> bytes:
    return struct.pack("<Q", len(x)) + x


def fixture(path: Path, vocab: int) -> None:
    scalars = {
        "llama.block_count": 48, "llama.embedding_length": 4096,
        "llama.attention.head_count": 32, "llama.attention.head_count_kv": 8,
        "llama.feed_forward_length": 14336, "llama.context_length": 131072,
        "tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 2,
    }
    arrays = {"tokenizer.ggml.tokens": 8, "tokenizer.ggml.merges": 8,
              "tokenizer.ggml.token_type": 5, "tokenizer.ggml.scores": 6}
    with path.open("wb") as f:
        f.write(struct.pack("<IIQQ", 0x46554747, 3, 0, len(scalars) + len(arrays) + 1))
        f.write(text(b"general.architecture") + struct.pack("<I", 8) + text(b"llama"))
        for key, val in scalars.items():
            f.write(text(key.encode()) + struct.pack("<II", 4, val))
        for key, typ in arrays.items():
            f.write(text(key.encode()) + struct.pack("<IIQ", 9, typ, vocab))
            if key.endswith(".tokens"):
                for i in range(vocab):
                    f.write(text(f"token_{i:x}".encode()))
            elif key.endswith(".merges"):
                for i in range(vocab):
                    f.write(text(f"x{i:x} y{i+1:x}".encode()))
            else:
                f.write(bytes(vocab * 4))
        f.flush()
        os.fsync(f.fileno())


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("layersplice._baseline_auto_router", path)
    module = importlib.util.module_from_spec(spec)
    # The dataclasses in the base resolve annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def evict_hint(path: Path) -> None:
    with path.open("rb") as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def measure(baseline, path: Path, blocks: int) -> dict:
    arms = {"A": baseline, "B": auto_router}
    model = str(path)
    reference = baseline.read_gguf_meta(model)
    if auto_router.read_gguf_meta(model) != reference:
        raise RuntimeError("raw GGUF metadata/tokenizer fingerprint differs")
    expected = asdict(baseline.profile_gguf(model))
    # These hybrid-only fields were added after some baselines. They must
    # still be empty for the dense Llama fixture; compare all other fields
    # exactly rather than dropping fields from the candidate profile.
    expected.setdefault("layer_bytes", ())
    expected.setdefault("attention_mask", ())
    expected.setdefault("recurrent_bytes", 0)
    actual = asdict(auto_router.profile_gguf(model))
    if actual != expected:
        changed = sorted(k for k in expected.keys() | actual.keys()
                         if k not in expected or k not in actual or expected[k] != actual[k])
        raise RuntimeError(f"prelaunch model profile differs: {', '.join(changed)}")
    result = {"bytes": path.stat().st_size, "tokens": reference["_token_count"],
              "token_map": reference["_token_map"], "cases": {}}
    for condition in ("warm", "evict_hint"):
        rows = []
        for arm in ORDER * blocks:
            if condition == "evict_hint":
                evict_hint(path)
            start = perf_counter_ns()
            got = arms[arm].profile_gguf(model)
            ms = (perf_counter_ns() - start) / 1e6
            if got.tokenizer_fp != expected["tokenizer_fp"]:
                raise RuntimeError(f"arm {arm} emitted a different tokenizer map")
            rows.append({"arm": arm, "ms": ms})
        med = {arm: statistics.median(row["ms"] for row in rows if row["arm"] == arm)
               for arm in arms}
        result["cases"][condition] = {"median_ms": med, "speedup": med["A"] / med["B"], "legs": rows}
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--base-sha", required=True)
    ap.add_argument("--head-sha", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--blocks", type=int, default=4)
    args = ap.parse_args()
    if args.blocks < 1:
        ap.error("--blocks must be positive")
    baseline = load_baseline(args.baseline)
    report = {"base": args.base_sha, "head": args.head_sha, "order": ORDER * args.blocks, "fixtures": []}
    with tempfile.TemporaryDirectory(prefix="gguf-startup-") as tmp:
        for vocab in VOCABS:
            path = Path(tmp) / f"vocab-{vocab}.gguf"
            fixture(path, vocab)
            report["fixtures"].append(measure(baseline, path, args.blocks))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("| Vocab | Cache condition | Identical profile | Base -> PR | Reduction |")
    print("|---:|---|---|---:|---:|")
    for row in report["fixtures"]:
        for cache, case in row["cases"].items():
            a, b = (case["median_ms"][arm] for arm in ("A", "B"))
            print(f"| {row['tokens']} | {cache} | yes | {a:.2f} -> {b:.2f} ms | {100 * (1 - b / a):.1f}% |")


if __name__ == "__main__":
    main()
