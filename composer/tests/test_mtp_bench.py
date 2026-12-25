from collections.abc import Mapping
from typing import Any

import pytest

from hccomposer.engine import OpenAICompletions
from hccomposer.mtp_bench import (
    BONSAI_PTQ1,
    CONTRACT,
    DEFAULT_WIDTHS,
    draft_rows,
    parse_verify,
    run_mtp_bench,
    verify_body,
)


class _Engine(OpenAICompletions):
    def __init__(self, replies: list[Mapping[str, Any]], posts: list[Mapping[str, Any]]):
        def post(url: str, body: Mapping[str, Any], timeout_s: float) -> Mapping[str, Any]:
            posts.append({"url": url, "body": dict(body)})
            return replies.pop(0)

        super().__init__("http://127.0.0.1:8080", BONSAI_PTQ1, post=post)


def _reply(width: int, verify_ms: float, *, mtp: dict[str, Any] | None = None) -> dict[str, Any]:
    block: dict[str, Any] = {
        "version": 1,
        "contract": CONTRACT,
        "rows": width,
        "accepted": [1] * width,
        "verify_ms": verify_ms,
        "batched": True,
    }
    if mtp is not None:
        block["mtp"] = mtp
    return {"choices": [{"text": ""}], "ns_mtp_verify": block}


def test_default_model_is_the_bonsai_ptq1_pack():
    assert BONSAI_PTQ1 == "Ternary-Bonsai-2.5-27B-PTQ1_0"
    assert DEFAULT_WIDTHS == (1, 4, 8, 16)


def test_one_post_carries_every_row_and_mtp_only_on_the_widest():
    posts: list[Mapping[str, Any]] = []
    replies = [
        _reply(1, 10.0),
        _reply(4, 12.0),
        _reply(8, 11.0),
        _reply(16, 18.0, mtp={"drafted": 8, "accepted": 5, "draft_ms": 2.0}),
    ]
    ticks = iter([0.0, 0.01, 1.0, 1.01, 2.0, 2.01, 3.0, 3.01])
    report = run_mtp_bench(_Engine(replies, posts), clock=lambda: next(ticks))
    assert len(posts) == 4
    for post, width in zip(posts, DEFAULT_WIDTHS, strict=True):
        assert post["url"].endswith("/v1/completions")
        payload = post["body"]["ns_mtp_verify"]
        assert payload["batched"] is True
        assert payload["contract"] == CONTRACT
        assert len(payload["rows"]) == width
        assert all(len(row) == 8 for row in payload["rows"])
        assert payload["builtin_mtp"] is (width == 16)
    assert report.model == BONSAI_PTQ1
    assert report.verify_ms == (10.0, 12.0, 11.0, 18.0)
    assert report.drafted == 8 and report.accepted == 5
    assert report.acceptance == pytest.approx(5 / 8)
    assert report.committed_per_ms == pytest.approx((1 + 5) / (18.0 + 2.0))
    assert replies == []


def test_non_batched_reply_is_not_retried_as_sequential_rows():
    posts: list[Mapping[str, Any]] = []
    engine = _Engine([{"choices": [{"text": ""}], "ns_mtp_verify": {"batched": False, "rows": 1}}], posts)
    with pytest.raises(ValueError, match="refusing to score rows one at a time"):
        run_mtp_bench(engine, (1,), clock=lambda: 0.0)
    assert len(posts) == 1


def test_row_count_mismatch_and_mtp_bounds():
    with pytest.raises(ValueError, match="requested 2"):
        parse_verify(_reply(1, 1.0) , 2)
    with pytest.raises(ValueError, match="accepted count"):
        parse_verify(_reply(1, 1.0, mtp={"drafted": 2, "accepted": 3, "draft_ms": 0}), 1)
    with pytest.raises(ValueError, match="non-empty"):
        verify_body([[]], builtin_mtp=False)


def test_reply_numbers_must_be_real_measurements():
    # NaN/-Infinity pass a bare `< 0` bound and +Infinity too; a reply can carry
    # all three under the default JSON decoder.
    for bad in (float("nan"), float("inf"), -float("inf"), "12", None):
        with pytest.raises(ValueError, match="verify_ms"):
            parse_verify(_reply(1, bad), 1)
    with pytest.raises(ValueError, match="verify_ms"):
        parse_verify(_reply(1, 10**400), 1)


def test_reply_booleans_are_not_measurements():
    # `True` is an int in Python: it passed every shape check and measured
    # 1.0 ms of verify, 1 drafted token, 1 accepted row.
    with pytest.raises(ValueError, match="verify_ms"):
        parse_verify(_reply(1, True), 1)
    bad_rows = _reply(1, 1.0)
    bad_rows["ns_mtp_verify"]["accepted"] = [True]
    with pytest.raises(ValueError, match="non-negative int"):
        parse_verify(bad_rows, 1)
    for bad in (True, 1.5, None):
        with pytest.raises(ValueError, match="drafted count"):
            parse_verify(_reply(1, 1.0, mtp={"drafted": bad, "accepted": 0, "draft_ms": 0.0}), 1)
    with pytest.raises(ValueError, match="accepted count"):
        parse_verify(_reply(1, 1.0, mtp={"drafted": 2, "accepted": True, "draft_ms": 0.0}), 1)
    with pytest.raises(ValueError, match="draft_ms"):
        parse_verify(_reply(1, 1.0, mtp={"drafted": 2, "accepted": 1, "draft_ms": float("nan")}), 1)


def test_row_count_must_be_a_real_count():
    with pytest.raises(ValueError, match="requested 1"):
        parse_verify(_reply(1, 1.0) | {"ns_mtp_verify": {**_reply(1, 1.0)["ns_mtp_verify"], "rows": True}}, 1)


def test_draft_rows_are_stable_and_widths_must_climb():
    assert draft_rows(2, 3, 242) == draft_rows(2, 3, 242)
    assert len({token for row in draft_rows(4, 4, 242) for token in row}) > 1
    with pytest.raises(ValueError, match="ascending"):
        run_mtp_bench(_Engine([], []), (4, 1), clock=lambda: 0.0)


def test_cli_defaults_to_the_bonsai_pack():
    from hccomposer.cli import _parser

    args = _parser().parse_args(["mtp-bench", "http://127.0.0.1:8080"])
    assert args.model == BONSAI_PTQ1
    assert args.widths == DEFAULT_WIDTHS
    assert args.seed == 242
    assert args.run.__name__ == "_mtp_bench"
