"""The figures that tools/dspark_bench.py reports, on answers counted by hand."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dspark_bench


def _row(arm, leg, prompt, ids, ms, drafted=0, accepted=0):
    return {"arm": arm, "leg": leg, "prompt": prompt, "ids": ids, "n": len(ids), "ms": ms,
            "drafted": drafted, "accepted": accepted}


def test_acceptance_counts_the_targets_token_of_each_round_and_not_the_prompts():
    # 13 tokens: 1 from the prompt, then 4 rounds that accept 3, 2, 3 and 0 of the 4 drafted tokens.
    ids = list(range(13))
    got = dspark_bench.summarize([_row("plain", 0, "a", ids, 130), _row("n4", 1, "a", ids, 65, 16, 8)])
    assert got["n4"]["acceptance_length"] == 3.0
    assert got["n4"]["acceptance_rate"] == 0.5
    assert got["n4"]["speedup"] == 2.0 and got["n4"]["tokens_per_second"] == 200.0
    assert got["plain"]["acceptance_length"] == 1.0 and got["plain"]["acceptance_rate"] is None


def test_parity_is_against_the_first_plain_leg_and_names_the_first_difference():
    rows = [_row("plain", 0, "a", [5, 6, 7], 30), _row("plain", 0, "b", [1, 2, 3], 30),
            _row("n4", 1, "a", [5, 6, 7], 30, 4, 1), _row("n4", 1, "b", [1, 9, 3], 30, 4, 1),
            _row("plain", 2, "a", [5, 6], 20), _row("plain", 2, "b", [1, 2, 3], 30)]
    got = dspark_bench.summarize(rows)
    assert got["n4"]["same_tokens"] == 1 and got["n4"]["answers"] == 2
    assert got["n4"]["differs"] == [{"prompt": "b", "leg": 1, "at": 1}]
    assert got["plain"]["differs"] == [{"prompt": "a", "leg": 2, "at": 2}]
