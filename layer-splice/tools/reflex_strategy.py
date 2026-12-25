"""Train a request-level Neural Reflex SPLM on exact paired development JSONL.

Build libreflex.so with make in native/, apply llama-ls-partial.patch, and pass
-DNEURAL_REFLEX_DIR=/absolute/path/to/native to the llama.cpp CMake configure.
Set LS_REFLEX_POLICY to the output file for a single-slot llama-server with
--spec-type ngram-simple,draft-dflash, ngram n/m/min-hits 8/8/1 and a matching
draft model. Without that variable, the original draft chain is unchanged.

For --resident, run all three forced arms in that same combined configuration.
The printed LS_REFLEX_PLAIN_US enables online DFlash pricing. Leave it unset
for static controls and the prompt-only ablation. Uncached requests can retire
the draft KV after a failed re-probe; cached requests keep both states current.
"""

import argparse
import ctypes as ct
import json
import math
from pathlib import Path

from metacontroller_paired import checked_ids, fit

ARMS = ("native", "ngram8", "dflash")


def load(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    prompt = [ct.POINTER(ct.c_int32), ct.c_size_t]
    lib.neural_reflex_features.argtypes = [*prompt, ct.POINTER(ct.c_float)]
    lib.neural_reflex_features.restype = None
    lib.neural_reflex_load.argtypes = [ct.c_char_p]
    lib.neural_reflex_load.restype = ct.c_void_p
    lib.neural_reflex_pick.argtypes = [ct.c_void_p, *prompt]
    lib.neural_reflex_free.argtypes = [ct.c_void_p]
    lib.neural_reflex_free.restype = None
    return lib


def _finite_positive_ms(value):
    """A positive wall time a float can hold. json.loads reads a whole number
    of any size: math.isfinite on one past the float range raises
    OverflowError, which is not this module's ValueError refusal."""
    # The type gate must run before math.isfinite: a wrong-typed value
    # (str, None) raises TypeError there, and a bool is type-checked here
    # anyway because type(True) is bool, not int.
    if type(value) not in (float, int):
        return False
    try:
        return math.isfinite(value) and value > 0
    except OverflowError:
        return False


def check_row(row):
    try:
        labeled = (row["split"] == "dev" and row["arm"] in ARMS
                   and isinstance(row["request_id"], (str, int)) and row["request_id"] != "")
        ms = row["wall_ms"]
    except (KeyError, TypeError):
        raise ValueError("expected a labeled development strategy") from None
    if not labeled:
        raise ValueError("expected a labeled development strategy")
    if not _finite_positive_ms(ms):
        raise ValueError("invalid wall time")
    return checked_ids(row)


def paired(rows):
    pairs = {}
    runtimes = set()
    for row in rows:
        ids, tokens = check_row(row)
        arm, key = row["arm"], row["request_id"]
        if not row.get("libcuda_sha") or row.get("verify_env") not in (["LS_CUDA_VERIFY=0"], ["LS_CUDA_VERIFY=1"]):
            raise ValueError("expected a pinned CUDA library and verify mode")
        runtimes.add((row["libcuda_sha"], row["verify_env"][0]))
        try:
            identity = ids, tokens, row["finish"]
        except KeyError:
            raise ValueError("expected a labeled development strategy") from None
        reference, times = pairs.setdefault(key, (identity, {}))
        if arm in times or identity != reference:
            raise ValueError(f"{key}: duplicate or non-exact arm")
        times[arm] = row["wall_ms"]
    if len(runtimes) != 1:
        raise ValueError("expected exactly one runtime across the development sweep")
    return pairs


def resident_action(row):
    _, ids = check_row(row)
    arm, proposed, accepted = (row.get(k) for k in ("selected", "proposed", "accepted"))
    if (not all(type(v) is int for v in (arm, proposed, accepted))
            or arm != ARMS.index(row["arm"]) or not 0 <= accepted <= proposed):
        raise ValueError("invalid resident arm or proposal counters")
    return arm, proposed, len(ids)


def plain_timing(row, length):
    ms, n = row.get("predicted_ms"), row.get("predicted_n")
    if (not _finite_positive_ms(ms) or type(n) is not int or n != length):
        raise ValueError("invalid resident plain decode timing")
    return ms, n - 1  # llama-server charges the first token to prefill


def resident_plain_us(rows):
    """Require observed choices and actual proposals, not just requested modes."""
    elapsed_ms = 0.0
    steps = 0
    active = set()
    for row in rows:
        arm, proposed, length = resident_action(row)
        if proposed:
            active.add(arm)
        if arm == 0:
            ms, decode_steps = plain_timing(row, length)
            elapsed_ms += ms
            steps += decode_steps
    if active != {1, 2} or not steps:
        raise ValueError("expected resident plain and two active speculative arms")
    price = round(1000 * elapsed_ms / steps)
    if not 0 < price < 2**31:
        raise ValueError("unrepresentable resident decode price")
    return price


def train(lib, rows, dest):
    observations = [[] for _ in ARMS]
    for key, ((ids, _, _), times) in paired(rows).items():
        if len(times) != len(ARMS):
            raise ValueError(f"{key}: missing control")
        x = (ct.c_float * 6)()
        lib.neural_reflex_features((ct.c_int32 * len(ids))(*ids), len(ids), x)
        for i, arm in enumerate(ARMS[1:], 1):
            observations[i].append((list(x), math.log(times["native"]) - math.log(times[arm])))
    fit(observations, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("dev", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--resident", action="store_true", help="verify actuation and report the plain decode cost")
    args = parser.parse_args()
    with args.dev.open() as f:
        rows = [json.loads(line) for line in f]
    price = resident_plain_us(rows) if args.resident else None
    train(load(args.library), rows, args.out)
    if price is not None:
        print(f"LS_REFLEX_PLAIN_US={price}")
