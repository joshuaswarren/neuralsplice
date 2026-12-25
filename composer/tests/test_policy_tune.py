"""`hccomposer.policy_tune`: propose, measure and verify policy configs for a
specific model on a specific machine, and save the best one that is lossless.

Built on the repo's own pieces rather than beside them: `engine.bench` measures
tok/s and TTFT, `parity.run_parity_gate` gates losslessness and `parity.ParityLedger`
records what is active. The tuner only composes them.

Two rules the tests pin:

- A config that fails parity is never saved, however fast it is.
- When the machine cannot give a stable measurement, there is no winner. An
  unstable reference (a shared GPU changing batch composition) is reported as
  such and produces no profile, rather than a profile built on noise.
"""

import argparse
import json
from array import array

import pytest

from hccomposer import policy_tune, reward_swap
from hccomposer.parity import ParityReceipt, PromptResult


def bench_point(ttft_s, decode_s_per_token):
    from hccomposer.engine import BenchPoint

    return (
        BenchPoint(
            prompt_tokens=512,
            prefill_s=ttft_s,
            decode_context=512.0,
            decode_s_per_token=decode_s_per_token,
            decode_clock="server",
        ),
    )


def receipt(passed, stable=True):
    return ParityReceipt(
        mode="xkv:fast->slow",
        fingerprint="abc123",
        passed=passed,
        reasons=() if passed else ("prompt 0: candidate diverges at token 4",),
        prompts=(
            PromptResult(
                prompt_sha256="00",
                basis="tokens",
                compared=64,
                first_divergence=None,
                max_logprob_delta=0.0,
                reference_stable=stable,
                candidate_stable=stable,
            ),
        ),
        max_new_tokens=64,
        repeats=2,
        max_logprob_delta_limit=None,
        created_at="2026-12-15T00:00:00+00:00",
        tool_version="test",
    )


def test_a_whole_number_past_the_float_range_is_unmeasurable():
    from hccomposer.engine import BenchPoint

    def point(value):
        return BenchPoint(prompt_tokens=512, prefill_s=value, decode_context=512.0,
                          decode_s_per_token=1.0 / 32, decode_clock="server")

    assert policy_tune._score([point(10 ** 400)]) is None
    assert policy_tune._score([point(0.5)]) is not None


def test_the_fastest_lossless_config_wins_and_is_saved():
    speeds = {"k4": (0.030, 0.012), "k8": (0.031, 0.010), "monolith": (0.029, 0.020)}
    result = policy_tune.tune(
        candidates=("k4", "k8", "monolith"),
        bench=lambda cfg: bench_point(*speeds[cfg]),
        parity=lambda cfg: receipt(True),
        objective="total",
    )
    # k8 decodes fastest, and its TTFT is within noise of the others.
    assert result.chosen == "k8"
    assert result.profile["objective"] == "total"
    assert {c["config"] for c in result.profile["candidates"]} == {"k4", "k8", "monolith"}


def test_a_config_that_fails_parity_is_never_chosen_however_fast(tmp_path):
    def parity(cfg):
        return receipt(cfg != "turbo")

    result = policy_tune.tune(
        candidates=("safe", "turbo"),
        bench=lambda cfg: bench_point(0.010, 0.001) if cfg == "turbo" else bench_point(0.030, 0.015),
        parity=parity,
        objective="total",
    )
    # turbo is 15x faster and lossy: it is recorded as rejected, not chosen.
    assert result.chosen == "safe"
    assert result.rejected == {"turbo": ("prompt 0: candidate diverges at token 4",)}


def test_an_unstable_reference_means_no_winner_rather_than_a_wrong_one():
    # A shared GPU changing batch composition makes the reference itself change
    # between runs. Nothing can be verified against a moving reference.
    result = policy_tune.tune(
        candidates=("k4",),
        bench=lambda cfg: bench_point(0.030, 0.012),
        parity=lambda cfg: receipt(True, stable=False),
        objective="total",
    )
    assert result.chosen is None
    assert any("stable" in reason for reason in result.unverified["k4"])


@pytest.mark.parametrize("reward,expected", [("vram", "small"), ("latency", "fast")])
def test_vram_reward_swap_requires_zero_ulp_and_records_resource_measurements(tmp_path, reward, expected):
    reference = b"\x3f\x80\x00\x00"
    speeds = {"fast": (0.010, 0.010), "small": (0.010, 0.020), "lossy": (0.001, 0.001)}
    memory = {"fast": 12, "small": 4, "lossy": 1}
    outputs = {"fast": reference, "small": reference, "lossy": b"\x3f\x80\x00\x01"}
    result = reward_swap.tune(
        candidates=tuple(speeds),
        bench=lambda cfg: bench_point(*speeds[cfg]),
        parity=lambda cfg: receipt(True),
        reward=reward,
        vram=lambda cfg: memory[cfg],
        output_bits=lambda cfg: outputs[cfg],
        reference_bits=reference,
    )
    assert result.chosen == expected
    assert result.rejected == {"lossy": ("0-ULP parity",)}
    assert {c["config"]: c["vram_bytes"] for c in result.profile["candidates"]} == {"fast": 12, "small": 4}
    assert all(c["zero_ulp"] is True for c in result.profile["candidates"])
    path = tmp_path / f"{reward}.json"
    policy_tune.save(result, path)
    loaded = policy_tune.load(path)
    assert loaded.chosen == expected
    loaded_rows = {c["config"]: (c["vram_bytes"], c["zero_ulp"]) for c in loaded.profile["candidates"]}
    assert loaded_rows == {"fast": (12, True), "small": (4, True)}


def test_reference_is_snapshotted_before_candidate_output_callbacks():
    backing = array("f", [1.0])
    reference = memoryview(backing).toreadonly()

    def reused_output(_cfg):
        backing[0] = 1.0000001192092896
        return memoryview(backing).toreadonly()

    result = reward_swap.tune(
        candidates=("shared-buffer",), bench=lambda cfg: pytest.fail("drift was benchmarked"),
        parity=lambda cfg: pytest.fail("drift reached parity"), reward="latency",
        vram=lambda cfg: 1, output_bits=reused_output, reference_bits=reference,
    )
    assert result.chosen is None
    assert result.rejected == {"shared-buffer": ("0-ULP parity",)}


@pytest.mark.parametrize("drift_first", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_shared_buffer_drift_never_rejects_the_exact_candidate(drift_first, shared):
    backing = array("f", [1.0])
    reference = memoryview(backing).toreadonly()
    drift = 1.0000001192092896

    def output(cfg):
        value = drift if cfg == "drift" else 1.0
        if shared:
            backing[0] = value
            return memoryview(backing).toreadonly()
        return array("f", [value]).tobytes()

    candidates = ("drift", "exact") if drift_first else ("exact", "drift")
    result = reward_swap.tune(
        candidates=candidates, bench=lambda cfg: bench_point(0.01, 0.01), parity=lambda cfg: receipt(True),
        reward="latency", vram=lambda cfg: 1, output_bits=output, reference_bits=reference,
    )
    assert result.chosen == "exact"
    assert result.rejected == {"drift": ("0-ULP parity",)}


@pytest.mark.parametrize("bad_vram", [float("nan"), float("inf")])
def test_rejected_nonfinite_metrics_never_enter_a_winners_json_profile(tmp_path, bad_vram):
    reference = b"\x3f\x80\x00\x00"
    speeds = {"good": (0.01, 0.01), "bad": (0.01, 0.02)}
    result = reward_swap.tune(
        candidates=("good", "bad"), bench=lambda cfg: bench_point(*speeds[cfg]), parity=lambda cfg: receipt(True),
        reward="latency", vram=lambda cfg: 0 if cfg == "good" else bad_vram,
        output_bits=lambda cfg: reference, reference_bits=reference,
    )
    assert result.chosen == "good"
    assert result.rejected["bad"] == ("invalid metrics",)
    assert [row["config"] for row in result.profile["candidates"]] == ["good"]
    json.dumps(result.profile, allow_nan=False)
    path = tmp_path / "profile.json"
    policy_tune.save(result, path)
    assert policy_tune.load(path).chosen == "good"


@pytest.mark.parametrize("missing", ["vram", "output_bits", "reference_bits"])
def test_vram_reward_refuses_to_guess_without_raw_output_and_vram(missing):
    measurements = {
        "vram": lambda cfg: 4,
        "output_bits": lambda cfg: b"\x3f\x80\x00\x00",
        "reference_bits": b"\x3f\x80\x00\x00",
    }
    measurements.pop(missing)
    with pytest.raises(ValueError, match="require vram and raw FP32 reference/output"):
        reward_swap.tune(
            candidates=("fast",), bench=lambda cfg: bench_point(0.01, 0.01),
            parity=lambda cfg: receipt(True), reward="vram", **measurements,
        )


def test_ttft_objective_picks_by_time_to_first_token():
    speeds = {"deep-prefill": (0.060, 0.010), "shallow": (0.020, 0.018)}
    result = policy_tune.tune(
        candidates=tuple(speeds),
        bench=lambda cfg: bench_point(*speeds[cfg]),
        parity=lambda cfg: receipt(True),
        objective="ttft",
    )
    assert result.chosen == "shallow"
    result = policy_tune.tune(
        candidates=tuple(speeds),
        bench=lambda cfg: bench_point(*speeds[cfg]),
        parity=lambda cfg: receipt(True),
        objective="total",
    )
    # For total time, decode dominates over 256 tokens and deep-prefill wins.
    assert result.chosen == "deep-prefill"


def test_a_bench_that_fails_does_not_lose_the_other_candidates():
    def bench(cfg):
        if cfg == "broken":
            raise ValueError("the engine stopped after 1 token(s)")
        return bench_point(0.030, 0.012)

    result = policy_tune.tune(
        candidates=("broken", "fine"),
        bench=bench,
        parity=lambda cfg: receipt(True),
        objective="total",
    )
    assert result.chosen == "fine"
    assert "unmeasurable" in result.unverified["broken"][0]


def test_profile_round_trips_and_names_the_reference(tmp_path):
    result = policy_tune.tune(
        candidates=("k4",),
        bench=lambda cfg: bench_point(0.030, 0.012),
        parity=lambda cfg: receipt(True),
        objective="total",
        model="selfforge-35b",
        host="studio",
    )
    path = tmp_path / "policy.json"
    policy_tune.save(result, path)
    data = json.loads(path.read_text())
    assert data["version"] == policy_tune.VERSION
    assert data["model"] == "selfforge-35b" and data["host"] == "studio"
    assert data["chosen"] == "k4"
    # Every measured number is in the file, so a reader can audit the choice.
    assert data["candidates"][0]["decode_tok_per_s"] == pytest.approx(1 / 0.012)
    loaded = policy_tune.load(path)
    assert loaded.profile == result.profile


def test_a_saved_profile_carries_the_parity_fingerprint_that_admits_it(tmp_path):
    result = policy_tune.tune(
        candidates=("k4",),
        bench=lambda cfg: bench_point(0.030, 0.012),
        parity=lambda cfg: receipt(True),
        objective="total",
    )
    assert result.profile["candidates"][0]["parity_fingerprint"] == "abc123"


def test_served_adapters_bench_and_gate_each_alias_against_the_reference():
    """The real adapters, with only the HTTP layer faked.

    A candidate is a model alias on one server: the same engine, one policy
    config per alias. Bench measures each; parity gates it against the
    reference alias, which is the engine's own default.
    """
    calls = {"bench": [], "parity": []}

    class FakeEngine:
        def __init__(self, root, model, *, timeout_s=600.0, post=None):
            self.model = model

        def complete(self, prompt, max_tokens, **options):
            calls["bench"].append(self.model)
            # Two distinct decode rates: the candidate is faster. A real server
            # reports them in `timings`; without that block the bench falls back
            # to wall-clock differences, which say nothing on a fake.
            per_token = 0.010 if self.model == "selfforge-k8" else 0.020
            n = max(max_tokens - 1, 1)
            return {
                "usage": {"prompt_tokens": 512, "completion_tokens": max_tokens},
                "choices": [{"text": "x" * max_tokens, "logprobs": {"tokens": [7] * n, "token_logprobs": [-0.1] * n}}],
                "timings": {"predicted_n": max_tokens, "predicted_ms": per_token * 1000 * (max_tokens - 1)},
            }

    def fake_gate(
        reference, candidate, *, mode, fingerprint, created_at, max_new_tokens, repeats, max_logprob_delta, tie_margin
    ):
        calls["parity"].append(candidate.model)
        passed = candidate.model != "selfforge-lossy"
        return receipt(passed)

    result = policy_tune.tune_served(
        url="http://127.0.0.1:8090",
        reference="selfforge-35b",
        candidates=("selfforge-k8", "selfforge-lossy"),
        objective="total",
        _engine=FakeEngine,
        _gate=fake_gate,
        _lengths=(512,),
        _decode_tokens=8,
    )
    assert result.chosen == "selfforge-k8"
    # Every alias was measured (bench warms and calibrates, so several calls
    # each), and every alias was gated exactly once, including the loser.
    assert set(calls["bench"]) == {"selfforge-k8", "selfforge-lossy"}
    assert sorted(calls["parity"]) == ["selfforge-k8", "selfforge-lossy"]
    assert "selfforge-lossy" in result.rejected
    # The reference is never a candidate: it is what the candidates are judged against.
    assert "selfforge-35b" not in calls["bench"]


def test_the_tune_cli_handler_reaches_the_adapter(monkeypatch, tmp_path):
    """The `splice engines tune` handler itself, not just the library.

    A name the handler uses but never imports fails here instead of at an
    operator's terminal. The adapter is replaced by a recording stand-in, so
    the argparse namespace, the handler and the save path are real and no
    socket is opened.
    """
    from hccomposer import cli

    seen = {}

    def fake_tune_served(**kwargs):
        seen.update(kwargs)
        return policy_tune.tune(
            candidates=tuple(kwargs["candidates"]),
            bench=lambda cfg: bench_point(0.030, 0.012),
            parity=lambda cfg: receipt(True),
            objective=kwargs["objective"],
        )

    monkeypatch.setattr(cli, "tune_served", fake_tune_served)
    path = tmp_path / "policy.json"
    rc = cli._engines_tune(
        argparse.Namespace(
            url="http://127.0.0.1:8090",
            reference="selfforge-35b",
            candidate=["selfforge-k4", "selfforge-k8"],
            out=str(path),
            objective="total",
            host=None,
            tie_margin=0.0,
            repeats=1,
        )
    )
    assert rc == 0
    assert seen["url"] == "http://127.0.0.1:8090" and seen["reference"] == "selfforge-35b"
    assert seen["candidates"] == ("selfforge-k4", "selfforge-k8")
    data = json.loads(path.read_text())
    assert data["chosen"] in ("selfforge-k4", "selfforge-k8")


def test_a_nan_decode_rate_is_unmeasurable_not_a_zero_cost_win():
    assert policy_tune._score(bench_point(0.030, float("nan"))) is None
    assert policy_tune._score(bench_point(float("nan"), 0.010)) is None
    assert policy_tune._score(bench_point(0.030, float("inf"))) is None


def test_a_finite_bench_still_scores():
    ttft, tok_per_s, total = policy_tune._score(bench_point(0.030, 0.010))
    assert ttft == 0.030 and tok_per_s == pytest.approx(100.0)
    assert total == pytest.approx(0.030 + 256 * 0.010)


def test_the_first_candidate_being_nan_cannot_win_the_profile():
    speeds = {"garbled": (float("nan"), float("nan")), "honest": (0.030, 0.015)}
    result = policy_tune.tune(
        candidates=("garbled", "honest"),
        bench=lambda cfg: bench_point(*speeds[cfg]),
        parity=lambda cfg: receipt(True),
        objective="total",
    )
    # min() keeps a nan when it comes first: without the refuse, "garbled"
    # would be chosen on a number that was never measured.
    assert result.chosen == "honest"
    assert result.unverified["garbled"] == ("unmeasurable: no decode rate",)
    assert {c["config"] for c in result.profile["candidates"]} == {"honest"}
