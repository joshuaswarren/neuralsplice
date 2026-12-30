"""The G24 verdict on answers counted by hand.

The gate exists to refuse a claim, so the tests care most about the refusing:
an unpaired run, a median-of-medians that hides drift, a CI that straddles the
floor, and a missing quality number all have to fail, not round up.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g24_abba_gate as g


def _row(arm, prompt, tok_s, leg=0):
    return {"arm": arm, "prompt": prompt, "tok_s": tok_s, "leg": leg}


def test_ratio_is_formed_inside_each_prompt_and_not_across_them():
    # plain 10 and 40 tok/s; spec 20 and 120. Per-prompt 2.0x and 3.0x -> mean 2.5x.
    # Pooling all rows instead would give (140/2)/(50/2) = 2.8x, which is the bug.
    ratios, _ = g.per_prompt_ratios([
        _row("plain", "a", 10), _row("spec", "a", 20),
        _row("plain", "b", 40), _row("spec", "b", 120)])
    assert ratios == {"a": 2.0, "b": 3.0}


def test_a_slow_prompt_cannot_outvote_a_fast_one():
    # Prompt "b" is 10x faster, so a pooled ratio would be dragged towards it.
    ratios, _ = g.per_prompt_ratios([
        _row("plain", "a", 5), _row("spec", "a", 15),
        _row("plain", "b", 500), _row("spec", "b", 500)])
    assert ratios["b"] == 1.0
    assert sum(ratios.values()) / 2 == 2.0


def test_abba_order_cancels_drift_that_a_median_of_medians_would_report_as_gain():
    # A machine that slows 10% per leg. Both arms see it; the quotient does not.
    # plain legs sit at positions 0 and 3, spec at 1 and 2, which is what ABBA buys.
    rows = [
        _row("plain", "a", 100, leg=0), _row("spec", "a", 190, leg=1),
        _row("spec", "a", 171, leg=2), _row("plain", "a", 81, leg=3),
    ]
    ratios, legs = g.per_prompt_ratios(rows)
    # plain mean 90.5, spec mean 180.5 -> 1.994x, despite a 29% swing between legs.
    assert ratios["a"] == pytest.approx(180.5 / 90.5, rel=1e-9)
    assert legs["a"]["plain"] == [0, 3] and legs["a"]["spec"] == [1, 2]


def test_the_plain_and_spec_arm_names_of_the_existing_harness_both_count():
    assert g.arm_kind("natorig") == "plain" and g.arm_kind("dflash2") == "spec"
    assert g.arm_kind("plain") == "plain" and g.arm_kind("spec") == "spec"
    assert g.arm_kind("eagle3") is None


def test_a_prompt_timed_on_one_side_only_is_dropped_and_not_imputed():
    ratios, _ = g.per_prompt_ratios([
        _row("plain", "a", 10), _row("spec", "a", 20),
        _row("plain", "b", 30)])
    assert ratios == {"a": 2.0}
    assert g.per_prompt_ratios([_row("spec", "c", 9)])[0] == {}


def test_unusable_timings_never_become_ratios():
    ratios, _ = g.per_prompt_ratios([
        _row("plain", "a", 0), _row("spec", "a", 20),        # zero plain mean
        _row("plain", "b", None), _row("spec", "b", 20),      # missing timing
        _row("plain", "c", -5), _row("spec", "c", 20),        # negative
        _row("plain", "d", 10), _row("spec", "d", 20)])
    assert ratios == {"d": 2.0}


def test_bootstrap_interval_brackets_the_mean_and_moves_with_the_spread():
    tight = [2.4, 2.5, 2.6, 2.5]
    wide = [1.0, 4.0, 1.1, 3.9]
    lo_t, hi_t, mean_t = g.bootstrap_ci(tight, iters=2000)
    lo_w, hi_w, mean_w = g.bootstrap_ci(wide, iters=2000)
    assert lo_t < mean_t < hi_t and lo_w < mean_w < hi_w
    assert (hi_t - lo_t) < (hi_w - lo_w)
    assert mean_t == pytest.approx(2.5)


def test_the_interval_is_deterministic_for_a_given_seed():
    values = [2.1, 2.4, 1.9, 2.8]
    assert g.bootstrap_ci(values, iters=500, seed=7) == g.bootstrap_ci(values, iters=500, seed=7)


def test_a_2x_point_estimate_whose_ci_straddles_1_9_fails():
    # Mean above the 2.0 floor, but the resampled lower bound sits under 1.9:
    # exactly the case the CI clause exists to catch.
    ratios = {"a": 2.0, "b": 2.0, "c": 2.0, "d": 2.0, "e": 1.0, "f": 3.2}
    low, high, _ = g.bootstrap_ci(list(ratios.values()), iters=5000)
    verdict = g.gate(ratios, low, high, ppl=0.01)
    assert verdict["checks"]["point_ratio"]["ok"] is True
    assert verdict["checks"]["ci_low"]["ok"] is False
    assert verdict["passed"] is False and "ci_low" in verdict["failed"]


def test_a_clean_run_passes_both_clauses():
    ratios = {c: 2.6 for c in "abcdefgh"}
    low, high, _ = g.bootstrap_ci(list(ratios.values()), iters=1000)
    verdict = g.gate(ratios, low, high, ppl=0.02)
    assert verdict["passed"] is True and verdict["failed"] == []


def test_missing_perplexity_fails_even_when_the_speed_side_is_inarguable():
    ratios = {c: 3.0 for c in "abcd"}
    low, high, _ = g.bootstrap_ci(list(ratios.values()), iters=500)
    verdict = g.gate(ratios, low, high, ppl=None)
    assert verdict["passed"] is False
    assert verdict["checks"]["perplexity"]["value"] is None
    assert "perplexity" in verdict["failed"]


def test_perplexity_delta_is_relative_and_signed():
    assert g.perplexity_delta(6.0, 6.3) == pytest.approx(0.05)
    assert g.perplexity_delta(6.0, 5.7) == pytest.approx(-0.05)
    with pytest.raises(ValueError):
        g.perplexity_delta(0.0, 6.0)


def test_a_5_percent_regression_is_not_parity():
    # The clause is "<5%", so exactly 5% does not carry it.
    ratios = {c: 2.6 for c in "abcd"}
    low, high, _ = g.bootstrap_ci(list(ratios.values()), iters=500)
    assert g.gate(ratios, low, high, ppl=0.05)["passed"] is False
    assert g.gate(ratios, low, high, ppl=0.049)["passed"] is True
    # Identical perplexity is the expected result, and it passes.
    assert g.gate(ratios, low, high, ppl=0.0)["passed"] is True


def test_an_implausibly_better_perplexity_is_refused_the_way_a_loss_is():
    # Suffix drafting emits the target's own argmax, so it cannot lower
    # perplexity. A 20% "improvement" is a mistyped baseline or another
    # tokenizer, and reading it as a pass would hide that.
    ratios = {c: 2.6 for c in "abcd"}
    low, high, _ = g.bootstrap_ci(list(ratios.values()), iters=500)
    assert g.gate(ratios, low, high, ppl=-0.20)["passed"] is False
    assert g.gate(ratios, low, high, ppl=-0.049)["passed"] is True


def test_an_unscorable_run_exits_2_and_never_passes(tmp_path, capsys):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert g.main(["--rows", str(empty)]) == 2

    unpaired = tmp_path / "unpaired.jsonl"
    unpaired.write_text('{"arm": "plain", "prompt": "a", "tok_s": 10}\n'
                        '{"arm": "spec", "prompt": "b", "tok_s": 20}')
    assert g.main(["--rows", str(unpaired)]) == 2
    assert "nothing to score" in capsys.readouterr().err


def test_the_cli_writes_the_verdict_and_its_exit_code_matches_it(tmp_path):
    rows = tmp_path / "rows.jsonl"
    lines = []
    for name, base in (("a", 10.0), ("b", 20.0), ("c", 30.0), ("d", 15.0), ("e", 25.0)):
        lines.append(f'{{"arm": "natorig", "prompt": "{name}", "tok_s": {base}, "leg": 0}}')
        lines.append(f'{{"arm": "dflash2", "prompt": "{name}", "tok_s": {base * 2.4}, "leg": 1}}')
    rows.write_text("\n".join(lines))
    out = tmp_path / "verdict.json"

    assert g.main(["--rows", str(rows), "--ppl-baseline", "6.40",
                   "--ppl-candidate", "6.43", "--json", str(out)]) == 0
    verdict = __import__("json").loads(out.read_text())
    assert verdict["verdict"]["passed"] is True
    assert verdict["ppl_delta"] == pytest.approx(0.03 / 6.40)

    assert g.main(["--rows", str(rows)]) == 1
