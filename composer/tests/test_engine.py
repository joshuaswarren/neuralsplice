import itertools
import random
from collections.abc import Mapping
from typing import Any

import pytest

from hccomposer.engine import FILLER, OpenAICompletions, bench, cost_from_bench, kv_handoff
from hccomposer.parity import Generation
from hccomposer.planner import EngineCost

TRUTH = EngineCost("sim", (0.02, 1e-4, 1e-9), (0.01, 2e-7), "given")


class SimulatedServer:
    """An OpenAI-compatible completion endpoint whose time cost follows a known model on a virtual clock.
    It also answers llama.cpp slot save and restore of its last prompt's KV state at `kv_Bps` (out, in).
    `timings` adds llama.cpp's generation timings; `prefill_jitter_s` adds seeded noise to every prefill."""

    TOKENS_PER_FILLER, TAG_TOKENS, KV_BYTES_PER_TOKEN = 10, 3, 1000

    def __init__(
        self,
        cost: EngineCost,
        *,
        usage: bool = True,
        max_generated: int | None = None,
        kv_Bps: tuple[float, float] = (2e9, 5e9),
        restore_loses_bytes: bool = False,
        slot_holds: int | None = None,
        timings: bool = False,
        prefill_jitter_s: float = 0.0,
    ):
        self.cost, self.usage, self.max_generated = cost, usage, max_generated
        self.kv_Bps, self.restore_loses_bytes, self.slot_holds = kv_Bps, restore_loses_bytes, slot_holds
        self.timings, self.prefill_jitter_s, self.rng = timings, prefill_jitter_s, random.Random(0)
        self.now = 0.0
        self.kv_tokens = 0
        self.requests: list[tuple[str, Mapping[str, Any]]] = []

    def clock(self) -> float:
        return self.now

    def post(self, url: str, body: Mapping[str, Any], timeout_s: float) -> dict[str, Any]:
        self.requests.append((url, body))
        if "/slots/0?action=" in url:
            return self.slot(url.rsplit("=", 1)[1])
        prompt_tokens = self.TAG_TOKENS + body["prompt"].count(FILLER) * self.TOKENS_PER_FILLER
        generated = min(body["max_tokens"], self.max_generated or body["max_tokens"])
        decode_s = self.cost.decode_run(prompt_tokens + 1, generated - 1)
        self.now += self.cost.prefill(prompt_tokens) + self.rng.uniform(0, self.prefill_jitter_s) + decode_s
        self.kv_tokens = prompt_tokens
        response: dict = {"choices": [{"text": "x" * generated}]}
        if self.usage:
            response["usage"] = {"prompt_tokens": prompt_tokens, "completion_tokens": generated}
        if self.timings:
            response["timings"] = {"predicted_n": generated, "predicted_ms": decode_s * 1000}
        return response

    def slot(self, action: str) -> dict[str, Any]:
        tokens = self.slot_holds or self.kv_tokens
        size = tokens * self.KV_BYTES_PER_TOKEN
        if action == "save":
            self.now += size / self.kv_Bps[0]
            return {"n_saved": tokens, "n_written": size}
        self.now += size / self.kv_Bps[1]
        return {"n_restored": tokens, "n_read": size // 2 if self.restore_loses_bytes else size}


def run_bench(server: SimulatedServer, lengths=(512, 2048, 8192)):
    engine = OpenAICompletions("http://engine:8080/v1/", "m", post=server.post)
    counter = itertools.count()
    return bench(engine, lengths, clock=server.clock, nonce=lambda: str(next(counter)))


def test_bench_recovers_the_engine_cost_model():
    server = SimulatedServer(TRUTH)
    cost = cost_from_bench("sim", run_bench(server))
    assert cost.basis == "measured"
    assert cost.prefill_s == pytest.approx(TRUTH.prefill_s, rel=1e-6)
    assert cost.decode_s == pytest.approx(TRUTH.decode_s, rel=1e-6)


def test_llama_cpp_timings_keep_prefill_noise_out_of_the_decode_rate():
    points = run_bench(SimulatedServer(TRUTH, timings=True, prefill_jitter_s=0.05))
    assert {p.decode_clock for p in points} == {"server"}
    assert cost_from_bench("sim", points).decode_s == pytest.approx(TRUTH.decode_s, rel=1e-6)


def test_every_bench_request_starts_with_a_fresh_tag_so_no_prefix_cache_applies():
    server = SimulatedServer(TRUTH)
    run_bench(server)
    tags = [body["prompt"].split("]", 1)[0] for _, body in server.requests]
    assert len(tags) == 7 and len(set(tags)) == 7
    assert all(url == "http://engine:8080/v1/completions" for url, _ in server.requests)
    assert all(body["ignore_eos"] for _, body in server.requests)


def test_bench_requires_usage_counts():
    with pytest.raises(ValueError, match="usage"):
        run_bench(SimulatedServer(TRUTH, usage=False))


def test_bench_rejects_an_engine_that_stops_early():
    with pytest.raises(ValueError, match="stopped after 1 token"):
        run_bench(SimulatedServer(TRUTH, max_generated=1))


@pytest.mark.parametrize(
    "bad_usage",
    [[], "many", {"total_tokens": 3}, {"prompt_tokens": "64"},
     {"prompt_tokens": 8, "completion_tokens": "x"}, {"prompt_tokens": 0},
     {"prompt_tokens": 10**400}],
)
def test_bench_rejects_usage_counts_it_cannot_read(bad_usage):
    """A non-llama engine's usage block in an unexpected shape is a ValueError, never a KeyError/TypeError."""

    class BadUsage(SimulatedServer):
        def post(self, url, body, timeout_s):
            reply = super().post(url, body, timeout_s)
            reply["usage"] = bad_usage
            return reply

    with pytest.raises(ValueError, match="usage"):
        run_bench(BadUsage(TRUTH))


@pytest.mark.parametrize(
    "bad_timings",
    [
        "fast",
        {"predicted_ms": 12.0},
        {"predicted_n": "64", "predicted_ms": 12.0},
        {"predicted_n": 1, "predicted_ms": 12.0},
        {"predicted_n": 64, "predicted_ms": 0},
        {"predicted_n": 64, "predicted_ms": float("inf")},
        {"predicted_n": 64, "predicted_ms": 10**400},
        {"predicted_n": float("inf"), "predicted_ms": 12.0},
        {"predicted_n": 10**400, "predicted_ms": 12.0},
        {"predicted_n": 64, "predicted_ms": True},
    ],
)
def test_bench_falls_back_to_the_client_clock_on_foreign_timings(bad_timings):
    """A timings block that is not llama.cpp's shape is ignored, not a crash."""

    class ForeignTimings(SimulatedServer):
        def post(self, url, body, timeout_s):
            reply = super().post(url, body, timeout_s)
            reply["timings"] = bad_timings
            return reply

    points = run_bench(ForeignTimings(TRUTH))
    assert {p.decode_clock for p in points} == {"client"}
    assert all(p.decode_s_per_token > 0 for p in points)


def run_handoff(server: SimulatedServer):
    engine = OpenAICompletions("http://engine:8080/v1/", "m", post=server.post)
    return kv_handoff(engine, 4096, "kv.bin", clock=server.clock, nonce=lambda: "n")


def test_kv_handoff_times_the_engines_own_slot_save_and_restore():
    server = SimulatedServer(TRUTH)
    kv = run_handoff(server)
    assert kv.tokens == pytest.approx(4096, rel=0.01)
    assert kv.export_bytes == kv.import_bytes == kv.tokens * SimulatedServer.KV_BYTES_PER_TOKEN
    assert server.requests[-3][1]["id_slot"] == 0
    assert server.requests[-2:] == [
        ("http://engine:8080/slots/0?action=save", {"filename": "kv.bin"}),
        ("http://engine:8080/slots/0?action=restore", {"filename": "kv.bin"}),
    ]
    cost = cost_from_bench("sim", run_bench(server), kv)
    assert (cost.kv_export_Bps, cost.kv_import_Bps) == pytest.approx((2e9, 5e9))


@pytest.mark.parametrize(
    ("fault", "error", "last_action"),
    [
        ({"restore_loses_bytes": True}, "did not read back", "restore"),
        ({"slot_holds": 16}, "not the 40.*-token probe's size", "save"),
    ],
)
def test_kv_handoff_refuses_a_state_of_another_size(fault, error, last_action):
    server = SimulatedServer(TRUTH, **fault)
    with pytest.raises(ValueError, match=error):
        run_handoff(server)
    assert server.requests[-1][0].endswith(f"action={last_action}")


def test_generate_is_greedy_and_reads_legacy_and_llama_cpp_logprobs_only_when_complete():
    llama_cpp = [{"id": 7, "token": "a", "logprob": -0.1}, {"id": 9, "token": "b", "logprob": -0.3}]
    replies = [
        {"tokens": ["a", "b"], "token_logprobs": [-0.1, -0.2]},
        {"tokens": ["a", "b"], "token_logprobs": [None, -0.2]},
        {"content": llama_cpp},
        {"content": [{"token": "a", "logprob": -0.1}, *llama_cpp[1:]]},
        None,
    ]
    bodies = []

    def post(url, body, timeout_s):
        bodies.append(body)
        return {"choices": [{"text": "ab", "logprobs": replies[len(bodies) - 1]}]}

    engine = OpenAICompletions("http://engine:8080", "m", post=post)
    assert engine.generate("p", 2) == Generation("ab", ("a", "b"), (-0.1, -0.2))
    assert engine.generate("p", 2) == Generation("ab", ("a", "b"), None)
    assert engine.generate("p", 2) == Generation("ab", (7, 9), (-0.1, -0.3))
    assert engine.generate("p", 2) == Generation("ab", None, (-0.1, -0.3))
    assert engine.generate("p", 2) == Generation("ab", None, None)
    assert {k: bodies[0][k] for k in ("temperature", "top_p", "seed", "logprobs", "max_tokens")} == {
        "temperature": 0,
        "top_p": 1,
        "seed": 0,
        "logprobs": 2,
        "max_tokens": 2,
    }


def test_generate_reads_top_logprobs_into_top2():
    llama_cpp = [
        {"id": 7, "token": "a", "logprob": -0.1,
         "top_logprobs": [{"id": 7, "logprob": -0.1}, {"id": 9, "logprob": -0.6}]},
        {"id": 9, "token": "b", "logprob": -0.3,
         "top_logprobs": [{"id": 9, "logprob": -0.3}, {"id": 7, "logprob": -1.9}]},
    ]

    def post(url, body, timeout_s):
        return {"choices": [{"text": "ab", "logprobs": {"content": llama_cpp}}]}

    engine = OpenAICompletions("http://engine:8080", "m", post=post)
    assert engine.generate("p", 2) == Generation(
        "ab", (7, 9), (-0.1, -0.3), top2=(((7, -0.1), (9, -0.6)), ((9, -0.3), (7, -1.9)))
    )


def test_generate_refuses_a_reply_whose_shapes_are_not_objects():
    """A server reply is wire JSON: a missing or empty choices list, a choice that is not an object, a logprobs
    block that is not an object, or logprob entries that are not objects used to end the parity run in
    AttributeError, KeyError, IndexError or TypeError instead of this module's named ValueError."""
    shapes = [
        {},
        {"choices": []},
        {"choices": "ab"},
        {"choices": ["ab"]},
        {"choices": [{"logprobs": None}]},
        {"choices": [{"text": "ab", "logprobs": ["a"]}]},
        {"choices": [{"text": "ab", "logprobs": {"content": ["a"]}}]},
        {"choices": [{"text": "ab", "logprobs": {"content": [None]}}]},
        {"choices": [{"text": "ab", "logprobs": {"content": [{"id": 1, "logprob": -0.1, "top_logprobs": "ab"}]}}]},
        {"choices": [{"text": "ab", "logprobs": {"content": [{"id": 1, "logprob": -0.1, "top_logprobs": [7]}]}}]},
    ]
    for shape in shapes:
        engine = OpenAICompletions("http://engine:8080", "m", post=lambda url, body, timeout_s, s=shape: s)
        with pytest.raises(ValueError):
            engine.generate("p", 2)


def test_generate_still_accepts_absent_and_empty_top_logprobs():
    def post(url, body, timeout_s):
        return {"choices": [{"text": "ab", "logprobs": {"content": [
            {"id": 7, "logprob": -0.1, "top_logprobs": []},
            {"id": 9, "logprob": -0.3},
        ]}}]}

    engine = OpenAICompletions("http://engine:8080", "m", post=post)
    assert engine.generate("p", 2) == Generation("ab", (7, 9), (-0.1, -0.3))
