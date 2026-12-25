import itertools
import math
import random
from dataclasses import replace

import pytest

from hccomposer.linkprobe import LinkMeasurement
from hccomposer.planner import (
    EngineCost,
    LinkCost,
    ModelShape,
    Request,
    Single,
    SpecFabric,
    XKVBridge,
    choose,
    crossover_segments,
    estimate,
    expected_tokens_per_round,
    fit_engine_cost,
    roofline_cost,
    specfabric_break_even_acceptance,
)

LLAMA_70B = ModelShape(n_layers=80, n_heads=64, n_kv_heads=8, head_dim=128, kv_bytes_per_elem=2)
MAC_70B = EngineCost("mac-70b", (0.2, 1 / 150, 0.0), (0.080, 0.0), "given")
SPARK_1B = EngineCost("spark-1b", (0.02, 1 / 20000, 0.0), (0.004, 0.0), "given")
SPARK_70B = EngineCost("spark-70b", (0.0, 1 / 900, 0.0), (0.030, 0.0), "given")
GBE_1 = LinkCost("1GbE", 300e-6, 117.5e6)
GBE_10 = LinkCost("10GbE", 100e-6, 1.175e9)
GBE_100 = LinkCost("100GbE", 50e-6, 11.75e9)


def first_win(segments, label):
    return next((s.first_prompt_tokens for s in segments if s.winner == label), None)
@pytest.mark.parametrize("bad", [-1, 10**400, 1.5, True, "5", None])
def test_request_refuses_counts_that_overflow_or_underflow_the_math(bad):
    # 10**400 tokens raised OverflowError: int too large to convert to float
    # inside decode_run(); a negative prompt priced total_s negative, which
    # wins every min() - a garbage plan chosen silently. bool counts as an
    # int subclass silently too.
    with pytest.raises(ValueError, match="must be an integer"):
        Request(bad, 8)
    with pytest.raises(ValueError, match="must be an integer"):
        Request(8, bad)


def test_request_at_the_float_exact_boundary_still_estimates():
    r = Request(2**53, 2**53)
    assert r.prompt_tokens == 2**53


def first_win(segments, label):
    return next((s.first_prompt_tokens for s in segments if s.winner == label), None)


def test_kv_bytes_per_token_counts_keys_and_values_in_every_layer():
    assert LLAMA_70B.kv_bytes_per_token == 327_680


def test_shape_from_hf_config():
    dense = ModelShape.from_hf_config({"num_hidden_layers": 32, "num_attention_heads": 32, "hidden_size": 4096}, 2)
    assert dense == ModelShape(32, 32, 32, 128, 2)
    qwen = ModelShape.from_hf_config(
        {
            "num_hidden_layers": 64,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "hidden_size": 5120,
            "head_dim": 128,
        },
        2,
    )
    assert (qwen.n_kv_heads, qwen.attention_width) == (8, 8192)


def test_shape_rejects_latent_attention():
    with pytest.raises(ValueError, match="MLA"):
        ModelShape.from_hf_config(
            {"num_hidden_layers": 61, "num_attention_heads": 128, "hidden_size": 7168, "kv_lora_rank": 512}, 2
        )


def test_shape_prices_shared_kv_sources():
    v41 = {
        "model_type": "deepseek_v41",
        "text_config": {
            "num_hidden_layers": 40, "num_attention_heads": 64,
            "num_key_value_heads": 1, "hidden_size": 5120, "head_dim": 512,
            "index_head_dim": 128,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
        },
    }
    shape = ModelShape.from_hf_config(v41, 2)
    # sources 2/8/14 pool a (512-dim latent + 128-dim index key) bf16 per
    # 2 tokens; source 20 pools one per token (ratio 1)
    assert shape.kv_bytes_per_token == 3200
    # the dense formula would price 40 full layers instead (~25x over)
    assert shape.kv_bytes_per_token < 2 * 40 * 1 * 512 * 2 // 25


def test_fit_recovers_exact_cost_curves():
    p, d = (0.05, 1e-3, 1e-8), (0.02, 3e-7)
    cost = fit_engine_cost(
        "e",
        [(n, p[0] + p[1] * n + p[2] * n * n) for n in (512, 2048, 8192, 32768)],
        [(c, d[0] + d[1] * c) for c in (1024, 16384)],
    )
    assert cost.prefill_s == pytest.approx(p, rel=1e-6)
    assert cost.decode_s == pytest.approx(d, rel=1e-6)
    assert cost.basis == "measured"


def test_fit_drops_a_term_rather_than_go_negative():
    concave = [(n, 0.1 + 2e-3 * n - 1e-8 * n * n) for n in (1000, 4000, 16000, 32000)]
    cost = fit_engine_cost("e", concave, [(1, 0.01)])
    assert min(cost.prefill_s) >= 0
    assert cost.prefill_s[2] == 0.0


def test_fit_with_one_length_is_linear_prefill_and_constant_decode():
    cost = fit_engine_cost("e", [(2048, 1.0), (2048, 1.2)], [(2048, 0.05), (2048, 0.07)])
    assert cost.prefill_s == pytest.approx((0.0, 1.1 / 2048, 0.0))
    assert cost.decode_s == pytest.approx((0.06, 0.0))


def test_fit_needs_a_point():
    with pytest.raises(ValueError):
        fit_engine_cost("e", [], [(1, 0.01)])


def test_decode_run_is_the_sum_of_per_token_costs():
    cost = EngineCost("e", (0, 0, 0), (0.01, 2e-6), "given")
    assert cost.decode_run(5000, 300) == pytest.approx(sum(cost.decode(5000 + i) for i in range(300)))


def test_roofline_uses_attention_width_for_the_quadratic_term():
    shape = ModelShape(n_layers=10, n_heads=8, n_kv_heads=2, head_dim=64, kv_bytes_per_elem=2)
    cost = roofline_cost(
        "r",
        shape,
        active_params=1e9,
        weight_bytes=2e9,
        peak_flops=1e14,
        memory_Bps=1e12,
        compute_efficiency=0.5,
        memory_efficiency=0.8,
    )
    assert cost.prefill_s == pytest.approx((0.0, 2e9 / 5e13, 2 * 10 * 512 / 5e13))
    assert cost.decode_s == pytest.approx((2e9 / 8e11, shape.kv_bytes_per_token / 8e11))


def test_link_cost_from_measurement_takes_the_slower_direction_by_default():
    m = LinkMeasurement("p:1", 40.0, 55.0, 90.0, 3.1e9, 4, 2.9e9, 4, None, "unknown", "t")
    assert LinkCost.from_measurement("l", m) == LinkCost("l", 55e-6, 2.9e9)
    assert LinkCost.from_measurement("l", m, "up").Bps == 3.1e9


@pytest.mark.parametrize("acceptance, drafts, expected", [(0.0, 5, 1.0), (1.0, 4, 5.0), (0.8, 4, 3.3616)])
def test_expected_tokens_per_round(acceptance, drafts, expected):
    assert expected_tokens_per_round(acceptance, drafts) == pytest.approx(expected)


def test_specfabric_is_rtt_bound_and_wins_on_1gbe():
    req = Request(200, 512)
    alone = estimate(Single(MAC_70B), req).total_s
    on_1g = estimate(SpecFabric(SPARK_1B, MAC_70B, GBE_1, 0.7, "batched"), req).total_s
    on_100g = estimate(SpecFabric(SPARK_1B, MAC_70B, GBE_100, 0.7, "batched"), req).total_s
    assert alone / on_1g > 1.5
    assert on_1g / on_100g == pytest.approx(1.0, abs=0.01)


def test_specfabric_cannot_win_when_the_target_scores_one_token_per_pass():
    req = Request(200, 512)
    alone = estimate(Single(MAC_70B), req).total_s
    for acceptance in (0.5, 0.9, 1.0):
        for link in (GBE_1, GBE_100):
            assert estimate(SpecFabric(SPARK_1B, MAC_70B, link, acceptance, "sequential"), req).total_s > alone


def test_specfabric_loses_over_a_wan_rtt():
    wan = SpecFabric(SPARK_1B, MAC_70B, LinkCost("wan", 0.2, 12.5e6), 0.7, "batched")
    plan = choose([Single(MAC_70B), wan], Request(200, 512), active=lambda m: True)
    assert plan.chosen.label == "single:mac-70b"


def test_break_even_acceptance_separates_wins_from_losses():
    mode = SpecFabric(SPARK_1B, MAC_70B, GBE_1, 0.0, "batched")
    req = Request(200, 512)
    alpha = specfabric_break_even_acceptance(mode, req)
    alone = estimate(Single(MAC_70B), req).total_s
    assert alpha is not None and 0.0 < alpha < 0.7
    assert estimate(SpecFabric(SPARK_1B, MAC_70B, GBE_1, min(1.0, alpha + 1e-9), "batched"), req).total_s < alone
    assert estimate(SpecFabric(SPARK_1B, MAC_70B, GBE_1, alpha - 1e-3, "batched"), req).total_s >= alone


def test_break_even_is_none_when_the_draft_is_slower_than_the_target():
    slow_draft = EngineCost("slow", (0.0, 1e-4, 0.0), (0.1, 0.0), "given")
    assert (
        specfabric_break_even_acceptance(SpecFabric(slow_draft, MAC_70B, GBE_1, 0.0, "batched"), Request(200, 64))
        is None
    )


def test_acceptance_outside_unit_interval_is_rejected():
    with pytest.raises(ValueError):
        SpecFabric(SPARK_1B, MAC_70B, GBE_1, 1.2, "batched")


@pytest.mark.parametrize("max_draft", [0, -4, 2.5, True])
def test_specfabric_rejects_unusable_max_draft(max_draft):
    # estimate() iterates range(1, max_draft + 1) into min(): max_draft < 1 is a
    # bare "empty sequence" ValueError there, a non-int a TypeError in range.
    with pytest.raises(ValueError, match="max_draft"):
        SpecFabric(SPARK_1B, MAC_70B, GBE_1, 0.7, "batched", max_draft=max_draft)


@pytest.mark.parametrize("field,value", [
    ("wire_bytes_per_draft_token", -1),
    ("wire_bytes_per_draft_token", float("nan")),
    ("round_overhead_s", -0.2),
    ("round_overhead_s", float("inf")),
])
def test_specfabric_rejects_unphysical_round_prices(field, value):
    # A negative or non-finite per-round price would underprice specfabric
    # silently instead of being refused.
    with pytest.raises(ValueError, match=field):
        SpecFabric(SPARK_1B, MAC_70B, GBE_1, 0.7, "batched", **{field: value})


@pytest.mark.parametrize("Bps", [0.0, -1.175e9, float("nan"), float("inf"), 10**400])
def test_link_rejects_unphysical_bandwidth(Bps):
    with pytest.raises(ValueError):
        LinkCost("bad", 100e-6, Bps)


@pytest.mark.parametrize("rtt_s", [-1e-4, float("nan"), float("inf"), 10**400])
def test_link_rejects_unphysical_rtt(rtt_s):
    with pytest.raises(ValueError):
        LinkCost("bad", rtt_s, 1.175e9)


def test_link_from_measurement_rejects_a_dead_direction():
    m = LinkMeasurement("p:1", 40.0, 55.0, 90.0, 3.1e9, 4, 0.0, 4, None, "unknown", "t")
    with pytest.raises(ValueError):
        LinkCost.from_measurement("l", m)


@pytest.mark.parametrize("field", ["n_layers", "n_heads", "n_kv_heads", "head_dim"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_model_shape_rejects_unphysical_dims(field, value):
    with pytest.raises(ValueError):
        replace(LLAMA_70B, **{field: value})


@pytest.mark.parametrize(
    "kv_bytes_per_elem",
    [0.0, -2.0, float("nan"), float("inf"), 10 ** 400, True, None, "2"],
)
def test_model_shape_rejects_unphysical_kv_elem(kv_bytes_per_elem):
    with pytest.raises(ValueError):
        replace(LLAMA_70B, kv_bytes_per_elem=kv_bytes_per_elem)


@pytest.mark.parametrize(
    "override", [-1.0, float("nan"), float("inf"), 10 ** 400, True, "2"]
)
def test_model_shape_rejects_unphysical_kv_override(override):
    with pytest.raises(ValueError):
        replace(LLAMA_70B, kv_per_token_override=override)


def test_xkv_rejects_unphysical_handoff():
    for handoff_s in (-0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            XKVBridge(SPARK_70B, MAC_70B, GBE_1, LLAMA_70B, layer_pipelined=True, handoff_s=handoff_s)


def test_xkv_rejects_non_bool_layer_pipelined():
    with pytest.raises(ValueError):
        XKVBridge(SPARK_70B, MAC_70B, GBE_1, LLAMA_70B, layer_pipelined="yes", handoff_s=0.5)


def test_xkv_zero_layer_shape_is_refused_at_construction():
    with pytest.raises(ValueError):
        XKVBridge(SPARK_70B, MAC_70B, GBE_1, ModelShape(0, 64, 8, 128, 2), True, 0.5)


@pytest.mark.parametrize("overhead", [-0.1, float("nan"), float("inf")])
def test_specfabric_rejects_unphysical_round_overhead(overhead):
    with pytest.raises(ValueError):
        SpecFabric(SPARK_1B, MAC_70B, GBE_1, 0.7, "batched", round_overhead_s=overhead)


@pytest.mark.parametrize("max_draft", [0, -1, 2.5, True])
def test_specfabric_rejects_unphysical_max_draft(max_draft):
    with pytest.raises(ValueError):
        SpecFabric(SPARK_1B, MAC_70B, GBE_1, 0.7, "batched", max_draft=max_draft)


def test_specfabric_rejects_negative_wire_bytes():
    with pytest.raises(ValueError):
        SpecFabric(SPARK_1B, MAC_70B, GBE_1, 0.7, "batched", wire_bytes_per_draft_token=-1)


@pytest.mark.parametrize("Bps", [0.0, -2e9, float("nan"), float("inf"), 10**400])
def test_engine_cost_rejects_unphysical_kv_bandwidth(Bps):
    with pytest.raises(ValueError):
        replace(MAC_70B, kv_import_Bps=Bps)


@pytest.mark.parametrize(
    ("export_Bps", "import_Bps", "seconds_per_byte"),
    [(None, None, 1 / 1.175e9), (2e9, 4e9, 1 / 1.175e9 + 1 / 2e9 + 1 / 4e9)],
)
def test_xkv_crossover_matches_the_closed_form(export_Bps, import_Bps, seconds_per_byte):
    mac = EngineCost("mac", (0.0, 1 / 150, 0.0), (0.08, 0.0), "given", kv_import_Bps=import_Bps)
    spark = EngineCost("spark", SPARK_70B.prefill_s, SPARK_70B.decode_s, "given", kv_export_Bps=export_Bps)
    link = LinkCost("10GbE", 0.0, 1.175e9)
    xkv = XKVBridge(spark, mac, link, LLAMA_70B, layer_pipelined=False, handoff_s=0.5)
    saving_per_token = 1 / 150 - 1 / 900 - LLAMA_70B.kv_bytes_per_token * seconds_per_byte
    segments = crossover_segments([Single(mac), xkv], output_tokens=64)
    assert [s.winner for s in segments] == ["single:mac", xkv.label]
    assert segments[1].first_prompt_tokens == math.floor(0.5 / saving_per_token) + 1
    unmeasured_note = "unmeasured" in estimate(xkv, Request(4096, 64)).detail
    assert unmeasured_note == (export_Bps is None)


def test_xkv_crossover_never_rises_with_bandwidth():
    crossovers = []
    for Bps in (117.5e6, 1.175e9, 2.94e9, 11.75e9):
        xkv = XKVBridge(SPARK_70B, MAC_70B, LinkCost("l", 100e-6, Bps), LLAMA_70B, layer_pipelined=True, handoff_s=0.5)
        crossovers.append(first_win(crossover_segments([Single(MAC_70B), xkv], 64), xkv.label))
    assert None not in crossovers
    assert crossovers == sorted(crossovers, reverse=True)
    assert crossovers[0] > crossovers[-1]


def test_fast_prefill_target_needs_long_prompts_on_10gbe_and_short_on_100gbe():
    shape = ModelShape(n_layers=48, n_heads=32, n_kv_heads=8, head_dim=128, kv_bytes_per_elem=2)
    mac = EngineCost("mac", (0.0, 1 / 12000, 1.05e-8), (0.012, 0.0), "given")
    dgpu = EngineCost("dgpu", (0.0, 1 / 96000, 1.05e-8 / 8), (0.006, 0.0), "given")
    first = {}
    for link in (GBE_1, GBE_10, GBE_100):
        xkv = XKVBridge(dgpu, mac, link, shape, layer_pipelined=True, handoff_s=0.05)
        first[link.name] = first_win(crossover_segments([Single(mac), xkv], 128), xkv.label)
    assert first["1GbE"] is None
    assert 4096 <= first["10GbE"] <= 32768
    assert first["100GbE"] < 4096


def test_xkv_ttft_counts_the_handoff_the_estimate_charges():
    # xkv measures ttft as the descriptor's arrival: session handoff, the hop out
    # and back, and the prefill (the prefill node samples token 1 itself).
    xkv = XKVBridge(SPARK_70B, MAC_70B, GBE_10, LLAMA_70B, layer_pipelined=True, handoff_s=0.5)
    est = estimate(xkv, Request(4096, 64))
    assert est.ttft_s == pytest.approx(0.5 + GBE_10.rtt_s + SPARK_70B.prefill(4096))
    free = estimate(replace(xkv, handoff_s=0.0), Request(4096, 64))
    assert free.ttft_s == pytest.approx(GBE_10.rtt_s + SPARK_70B.prefill(4096))


def test_choose_never_activates_a_split_mode_without_parity():
    xkv = XKVBridge(SPARK_70B, MAC_70B, GBE_10, LLAMA_70B, layer_pipelined=True, handoff_s=0.5)
    req = Request(8000, 64)
    gated = choose([Single(MAC_70B), xkv], req, active=lambda m: False)
    assert (gated.chosen.label, gated.gated) == ("single:mac-70b", (xkv.label,))
    opened = choose([Single(MAC_70B), xkv], req, active=lambda m: m is xkv)
    assert (opened.chosen.label, opened.gated) == (xkv.label, ())


def test_choose_requires_a_single_engine_reference():
    xkv = XKVBridge(SPARK_70B, MAC_70B, GBE_10, LLAMA_70B, layer_pipelined=True, handoff_s=0.5)
    with pytest.raises(ValueError):
        choose([xkv], Request(1000, 64), active=lambda m: True)


def test_ttft_objective_prefers_fast_prefill_over_fast_decode():
    quick_start = EngineCost("quick-start", (0.0, 1e-4, 0.0), (0.05, 0.0), "given")
    quick_decode = EngineCost("quick-decode", (0.0, 1e-3, 0.0), (0.01, 0.0), "given")
    modes = [Single(quick_start), Single(quick_decode)]
    req = Request(2000, 400)
    assert choose(modes, req, active=lambda m: True).chosen.label == "single:quick-decode"
    assert choose(modes, req, active=lambda m: True, objective="ttft").chosen.label == "single:quick-start"


@pytest.mark.parametrize("seed", range(20))
def test_segments_tile_the_range_and_change_winner_exactly_at_each_boundary(seed):
    rng = random.Random(seed)

    def engine(name: str) -> EngineCost:
        return EngineCost(
            name,
            (rng.uniform(0, 0.5), rng.uniform(1e-5, 5e-3), rng.uniform(0, 5e-8)),
            (rng.uniform(0.005, 0.1), rng.uniform(0, 1e-6)),
            "given",
        )

    target, draft, prefill = engine("target"), engine("draft"), engine("prefill")
    link = LinkCost("l", rng.uniform(1e-5, 1e-3), rng.uniform(1e8, 1e10))
    modes = [
        Single(target),
        SpecFabric(draft, target, link, rng.uniform(0, 1), rng.choice(["batched", "sequential"])),
        XKVBridge(prefill, target, link, LLAMA_70B, layer_pipelined=rng.random() < 0.5, handoff_s=rng.uniform(0, 1)),
    ]
    output = rng.randint(1, 1024)
    segments = crossover_segments(modes, output, min_prompt=16, max_prompt=65536)

    def winner(prompt: int) -> str:
        return min((estimate(m, Request(prompt, output)) for m in modes), key=lambda e: e.total_s).label

    assert segments[0].first_prompt_tokens == 16 and segments[-1].last_prompt_tokens == 65536
    for before, after in itertools.pairwise(segments):
        assert before.last_prompt_tokens + 1 == after.first_prompt_tokens
        assert before.winner != after.winner
        assert winner(before.last_prompt_tokens) == before.winner
        assert winner(after.first_prompt_tokens) == after.winner


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.01, "fast"])
def test_engine_cost_rejects_unphysical_prefill_coefficients(bad):
    """min(key=total_s) treats a NaN cost as 'no change': a corrupt coefficient
    listed first would win every route; a negative one always wins."""
    for slot in range(3):
        prefill = tuple(bad if i == slot else 0.1 for i in range(3))
        with pytest.raises(ValueError, match="prefill_s"):
            EngineCost("e", prefill, (0.01, 0.0), "given")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.01, "fast"])
def test_engine_cost_rejects_unphysical_decode_coefficients(bad):
    for slot in range(2):
        decode = tuple(bad if i == slot else 0.1 for i in range(2))
        with pytest.raises(ValueError, match="decode_s"):
            EngineCost("e", (0.1, 0.0, 0.0), decode, "given")


@pytest.mark.parametrize("coeffs", [(0.1,), (0.1, 0.2, 0.3, 0.4), "0.1", None])
def test_engine_cost_rejects_misshapen_cost_tuples(coeffs):
    with pytest.raises(ValueError, match="prefill_s"):
        EngineCost("e", coeffs, (0.01, 0.0), "given")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.5])
def test_specfabric_rejects_unphysical_round_overhead(bad):
    with pytest.raises(ValueError, match="round_overhead_s"):
        SpecFabric(SPARK_1B, MAC_70B, GBE_1, 0.7, "batched", round_overhead_s=bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.5])
def test_xkv_rejects_unphysical_handoff(bad):
    with pytest.raises(ValueError, match="handoff_s"):
        XKVBridge(SPARK_70B, MAC_70B, GBE_10, LLAMA_70B, layer_pipelined=True, handoff_s=bad)


def test_xkv_rejects_a_non_bool_pipelined_flag():
    with pytest.raises(ValueError, match="layer_pipelined"):
        XKVBridge(SPARK_70B, MAC_70B, GBE_10, LLAMA_70B, layer_pipelined="yes", handoff_s=0.5)


@pytest.mark.parametrize("field,value", [
    ("n_layers", 0), ("n_layers", -40), ("n_layers", 40.0), ("n_heads", 0),
    ("n_kv_heads", -1), ("head_dim", "128"),
    ("kv_bytes_per_elem", float("nan")), ("kv_bytes_per_elem", -2.0),
    ("kv_per_token_override", float("inf")), ("kv_per_token_override", -1.0),
])
def test_shape_rejects_unphysical_geometry(field, value):
    """n_layers feeds estimate()'s moved/n_layers division — 0 would crash,
    and a NaN or negative geometry silently reprices the KV transfer."""
    with pytest.raises(ValueError):
        replace(LLAMA_70B, **{field: value})
