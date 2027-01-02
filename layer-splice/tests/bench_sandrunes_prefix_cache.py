"""Measure cold vs warm prefix reuse on a running, idle SandRunes /completion server."""

import argparse
import json
import math
import time
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen

LENGTHS = (32768, 65536, 131072, 196608, 245760)
TAIL = 32
GENERATE = 16


def require(condition, message):
    if not condition:
        raise ValueError(message)


def token_ids(value):
    return isinstance(value, list) and all(type(token) is int and token >= 0 for token in value)


def complete(url, prompt, *, cached, count, timeout):
    request = Request(url.rstrip("/") + "/completion", json.dumps({
        "prompt": prompt, "id_slot": 0, "cache_prompt": cached, "n_predict": count,
        "temperature": 0, "ignore_eos": True, "return_tokens": True, "stream": False,
    }).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urlopen(request, timeout=timeout) as response:
        raw = response.read()
    wall_ms = (time.perf_counter() - start) * 1000
    reply = json.loads(raw)
    require(isinstance(reply, dict), "expected a /completion response object")
    require(reply.get("id_slot") == 0, "server did not honor slot 0")
    require(reply.get("truncated") is False, "prompt truncated or missing truncation status")
    require(reply.get("tokens_evaluated") == len(prompt), "server changed the input token count")
    ids = reply.get("tokens")
    require(token_ids(ids) and len(ids) == count, f"expected {count} output token IDs")
    timing = reply.get("timings")
    require(isinstance(timing, dict), "missing /completion timings")
    reused, processed, prefill = (timing.get(key) for key in ("cache_n", "prompt_n", "prompt_ms"))
    require(type(reused) is int and type(processed) is int and reused >= 0 and processed > 0
            and reused + processed == len(prompt), "invalid cache_n + prompt_n prompt accounting")
    require(type(prefill) in (int, float) and math.isfinite(prefill) and prefill >= 0, "invalid prompt_ms timing")
    return ids, {"reused_tokens": reused, "prefill_ms": prefill, "wall_ms": wall_ms}


def measure_prefix(url, tokens, n, timeout):
    prefix, follow = tokens[:n], tokens[:n + TAIL]
    other = next((token for token in prefix if token != follow[n]), None)
    require(other is not None, "corpus needs distinct token IDs for the forked prompt")
    legs = []
    reference = None
    for mode in ("cold", "warm", "warm", "cold"):
        warm = mode == "warm"
        if warm:
            _, seed = complete(url, [*prefix, other], cached=False, count=1, timeout=timeout)
            require(seed["reused_tokens"] == 0, "seed unexpectedly reported cold reuse")
        ids, leg = complete(url, follow, cached=warm, count=GENERATE, timeout=timeout)
        reused = leg["reused_tokens"]
        if warm:
            require(n * 95 <= reused * 100 and reused <= n, f"warm reuse was {reused}/{n}; need 95-100%")
        else:
            require(reused == 0, f"cold reuse was {reused}; expected zero")
        if reference is None:
            reference = ids
        require(ids == reference, f"greedy token parity failed on {mode} leg at prefix {n}")
        legs.append({"mode": mode, **leg})
    return {
        "prefix_tokens": n, "prompt_tokens": len(follow), "completion_token_ids": reference, "legs": legs,
        "median_ms": {
            mode: {key: median(leg[key] for leg in legs if leg["mode"] == mode) for key in ("prefill_ms", "wall_ms")}
            for mode in ("cold", "warm")
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="direct SandRunes HTTP base URL, without /v1")
    parser.add_argument("tokens", type=Path, help="JSON array of token IDs from the served model's tokenizer")
    parser.add_argument("--lengths", nargs="+", type=int, default=LENGTHS, help="prefix lengths in tokens")
    parser.add_argument("--timeout", type=int, default=900, help="HTTP read timeout in seconds")
    args = parser.parse_args(argv)
    try:
        require(min(args.lengths) > 0 and args.timeout > 0, "lengths and timeout must be positive")
        tokens = json.loads(args.tokens.read_text(encoding="utf-8"))
        minimum = max(args.lengths) + TAIL
        require(token_ids(tokens) and len(tokens) >= minimum, f"need a JSON array of at least {minimum} token IDs")
        for n in args.lengths:
            print(json.dumps(measure_prefix(args.url, tokens, n, args.timeout)), flush=True)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
