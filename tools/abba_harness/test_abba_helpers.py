"""The ABBA receipt classifiers: what a warm-cache claim must prove, on paper.

No server, no network, no silicon: every function here takes the receipt
dictionaries that run_job writes and decides whether the numbers hang
together. These tests pin the refusals so a looser rewrite fails here
instead of promoting a batch on evidence that does not add up.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abba


def row(tokens, *, finish="stop", cache_n=0, input_n=None, timings=None, id_slot=0, **extra):
    tokens = list(tokens)
    return {
        "tokens": tokens, "finish": finish, "cache_n": cache_n,
        "prompt_n": (input_n if input_n is not None else 10) - cache_n,
        "input_n": (input_n if input_n is not None else 10),
        "prompt_sha": "same", "group": 0, "id": "a", "id_slot": id_slot,
        "server_timings": timings or {}, **extra,
    }


def good_ref(tokens=(1, 2, 3), **kw):
    return row(tokens, **kw)


def test_first_difference_finds_divergence_length_and_equality():
    assert abba._first_difference([1, 2, 3], [1, 2, 3]) is None
    assert abba._first_difference([1, 2, 3], [1, 9, 3]) == 1
    assert abba._first_difference([1, 2, 3], [1, 2]) == 2
    assert abba._first_difference([], [1]) == 0


def test_valid_ids_takes_a_nonempty_list_of_uint32_only():
    assert abba._valid_ids([1, 2**32 - 1])
    assert not abba._valid_ids([])
    assert not abba._valid_ids([True])  # a bool is not an int here
    assert not abba._valid_ids([-1]) and not abba._valid_ids([2**32])
    assert not abba._valid_ids("123") and not abba._valid_ids(None)


def test_finish_stop_may_be_shorter_but_a_length_stop_must_fill_the_limit():
    assert abba._finish_error("stop", 3, 64) is None
    assert abba._finish_error("eos", 64, 64) is None
    assert abba._finish_error("length", 64, 64) is None
    assert abba._finish_error("length", 63, 64) == "short length stop"
    assert abba._finish_error("stop", 65, 64) == "invalid stop or output length"
    assert abba._finish_error("nonsense", 3, 64) == "invalid stop or output length"


def test_prompt_accounting_must_add_up():
    assert abba._cache_error(good_ref(cache_n=4)) is None
    bad = good_ref(cache_n=4, input_n=9, prompt_n=6)  # 4 + 6 != 9: the row contradicts itself
    assert abba._cache_error(bad) == "inconsistent prompt accounting"
    restore = good_ref(cache_n=4, timings={"restored_n": 5})
    assert "restore cursor" in abba._cache_error(restore)
    silent = good_ref(cache_n=10, timings={})  # a full hit must carry boundary logits
    assert "boundary logits" in abba._cache_error(silent)
    full = good_ref(cache_n=10, timings={"boundary_logits": True, "restored_n": 10})
    assert abba._cache_error(full) is None


def test_a_root_lease_needs_epoch_fill_and_exact_boundary_evidence():
    assert abba._lease_error(good_ref()) is None  # no lease requested
    no_evidence = good_ref(cache_n=4, requested_root_n=6, timings={})
    assert "root epoch/fill" in abba._lease_error(no_evidence)
    drift = good_ref(cache_n=4, requested_root_n=6, timings={"root_epoch": 1, "fills": 1, "root_n": 5})
    assert "root boundary mismatch" == abba._lease_error(drift)
    replayed = good_ref(cache_n=3, requested_root_n=6, timings={"root_epoch": 1, "fills": 0, "root_n": 6})
    assert "replayed part of the root" in abba._lease_error(replayed)
    solid = good_ref(cache_n=6, requested_root_n=6, timings={"root_epoch": 2, "fills": 0, "root_n": 6})
    assert abba._lease_error(solid) is None


def test_row_error_names_the_first_thing_wrong():
    assert abba._row_error(good_ref(), 64) is None
    assert abba._row_error({"error": "boom"}, 64) == "boom"
    assert abba._row_error({"tokens": [1], "truncated": True}, 64) == "truncated or missing IDs"
    assert abba._row_error({"tokens": [True]}, 64) == "truncated or missing IDs"
    slot = good_ref(requested_slot=1, id_slot=0)
    assert abba._row_error(slot, 64) == "slot mismatch"


def test_comparison_checks_inputs_cache_stream_and_finish():
    ref, cand = good_ref(), good_ref(cache_n=4)
    assert abba._comparison(ref, cand, 64, 4) is None
    assert abba._comparison(ref, good_ref(prompt_sha="other"), 64, 0) == "request mismatch"
    assert abba._comparison(ref, good_ref(cache_n=0), 64, 1) == "missing promised cache hit"
    assert abba._comparison(ref, good_ref((1, 2, 4)), 64, 0) == "first differing token 2"
    full_but_cut = good_ref((1, 2, 3), finish="length")  # size == limit, so the row itself is fine
    assert abba._comparison(ref, full_but_cut, 3, 0) == "different finish"


def test_arm_error_demands_the_full_palindrome_order_and_a_clean_control():
    order = [(0, "a"), (1, "b"), (1, "b"), (0, "a")]
    arm = {"n_gen": 64, "cache_prompt": True, "rows": [good_ref(group=g, id=i) for g, i in order]}
    assert abba._arm_error(arm, order, 64) is None
    assert abba._arm_error({**arm, "rows": arm["rows"][:-1]}, order, 64) == "incomplete or reordered arm"
    control = {"n_gen": 64, "cache_prompt": False, "rows": [good_ref(cache_n=4, group=g, id=i) for g, i in order]}
    assert "cache-off control reported a hit" in (abba._arm_error(control, order, 64) or "")


def test_promotion_refuses_self_reference_and_unsigned_stock():
    candidate = {"inputs": {"waves": [[{"id": "a"}]], "n_gen": 64}, "arm": {"kind": "llama", "cache_prompt": True, "rows": []}}
    assert abba.promotion_errors(candidate, candidate) == ["reference must be a distinct stock serial receipt"]
    signed = {"self_reference": False, "arm": {"kind": "llama", "width": 1}, "rows": [{"cache_n": 0}], "signoff": "stock-serial-greedy"}
    assert abba._stock_reference_error(signed) is None
    assert "signoff" in abba._stock_reference_error({**signed, "signoff": "trust-me"})
    assert "width" in abba._stock_reference_error({**signed, "arm": {"kind": "llama", "width": 4}})
    assert "cache-off" in abba._stock_reference_error({**signed, "rows": [{"cache_n": 9}]})


def test_job_errors_demand_the_same_inputs_and_carry_the_row_id():
    waves = [[{"id": "a"}], [{"id": "b"}]]
    inputs = {"waves": waves, "n_gen": 64}

    def arm(rows):
        return {"inputs": inputs, "n_gen": 64, "cache_prompt": True, "arm": {"kind": "llama"}, "rows": rows}

    ref = arm([good_ref((1, 2, 3), group=0, id="a"), good_ref((4,), group=1, id="b")])
    cand = arm([good_ref((1, 2, 3), cache_n=4, group=0, id="a"), good_ref((4,), cache_n=2, group=1, id="b")])
    assert abba.job_errors(ref, cand) == []

    drifted = arm([good_ref((1, 2, 3), group=0, id="a"), good_ref((9,), group=1, id="b")])
    assert abba.job_errors(ref, drifted) == ["b: first differing token 0"]
    assert abba.job_errors(ref, {**cand, "inputs": {"waves": waves, "n_gen": 32}}) == ["absent arm or different inputs"]
    assert abba.job_errors(ref, {**cand, "rows": cand["rows"][:1]}) == ["incomplete or reordered arm"]
    assert abba.job_errors(ref, cand, min_cache={"zz": 1}) == ["unknown cache-hit request"]
