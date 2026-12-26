"""Ling preflight tests with the published text geometry, no weights or engine."""

import json

import pytest

from layersplice import auto_router, ling_flash


@pytest.fixture
def config():
    # inclusionAI/Ling-3.3-flash@dc830a57, reduced to public layout fields.
    return {
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "model_type": "bailing_moe_v3_vl",
        "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]},
        "text_config": {
            "model_type": "bailing_hybrid", "num_hidden_layers": 72,
            "layer_group_size": [1, 1, 1, 1, 1, 1, 1, 0] * 9,
            "max_position_embeddings": 1_048_576,
            "index_n_heads": 32, "index_head_dim": 128, "index_compress_ratio": 4, "index_topk": 2048,
            "mrope_section": [8, 12, 12], "kda_safe_gate": True, "kda_lower_bound": -5.0,
            "num_attention_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4,
            "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64,
            "v_head_dim": 128, "hidden_size": 4096, "vocab_size": 157184,
            "intermediate_size": 10240, "num_experts": 512, "first_k_dense_replace": 4,
            "num_experts_per_tok": 8, "moe_intermediate_size": 1280,
            "num_shared_experts": 1, "moe_shared_expert_intermediate_size": 1280,
        },
    }


@pytest.fixture
def checkpoint(tmp_path, config):
    model = tmp_path / "renamed"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (model / "part.safetensors").write_bytes(b"partial placeholder")
    return model


@pytest.fixture
def layout(config):
    return ling_flash.Layout.from_config({**config, **config["text_config"]})


def test_profile_uses_physical_mixer_schedule(checkpoint):
    profile = auto_router.profile_model(str(checkpoint))
    assert (profile.model_type, profile.n_layers, profile.kv_layers, profile.recurrent_layers) == (
        "ling_3_3_flash", 72, 9, 63,
    )
    assert profile.is_recurrent
    assert profile.quant_bits == 8 and profile.ling.weight_block == (128, 128)
    assert profile.ling.csa_layers == tuple(range(7, 72, 8))
    assert sorted((*profile.ling.csa_layers, *profile.ling.kda_layers)) == list(range(72))
    assert (profile.ling.index_heads, profile.ling.ratio, profile.ling.index_topk_groups) == (32, 4, 512)
    assert profile.ling.safe_gate_lower_bound == -5.0
    assert 560 < profile.params_total < 570
    assert 21 < profile.params_active < 29
    # A stock decoder, even one that can spawn and verify other models,
    # is not a license to launch Ling with a dense/generic cache ABI.
    route = auto_router.decide(profile, {"llamacpp": {"spawnable": True, "verify": True}})
    assert not route.engine and "planning only" in route.reasons[0]


def test_counts_alone_are_not_a_layer_schedule(config):
    flags = config["text_config"]["layer_group_size"]
    flags[0], flags[7] = flags[7], flags[0]
    with pytest.raises(ValueError, match="7 KDA"):
        ling_flash.Layout.from_config({**config, **config["text_config"]})


def test_budget_distinguishes_resident_paged_kv_from_fixed_state(layout):
    short = ling_flash.plan_memory(layout, 17, context_tokens=64, live_sequences=2, retained_checkpoints=3,
                                   cached_pages=1)
    longer = ling_flash.plan_memory(layout, 17, context_tokens=65, live_sequences=2, retained_checkpoints=3,
                                    cached_pages=1)
    assert short.weights_bytes == 566_702_211_967 and short.weights_source == "published-checkpoint"
    assert short.headroom_bytes == 113_340_442_394
    assert longer.allocated_tokens_per_sequence == 128
    # One cached page plus one/two live 64-token pages for each sequence.
    assert short.csa_kv_bytes == 3 * 64 * 9 * 576 * 2
    assert longer.csa_kv_bytes - short.csa_kv_bytes == 2 * 64 * 9 * 576 * 2
    assert short.csa_index_bytes == 3 * 16 * 9 * (128 + 4)
    assert longer.csa_index_bytes - short.csa_index_bytes == 2 * 16 * 9 * (128 + 4)
    assert short.csa_raw_ring_bytes == longer.csa_raw_ring_bytes == 2 * 9 * 4 * (2 * 2 * 128 + 24)
    state = 63 * (64 * 128 * 128 * 4 + 3 * 64 * 128 * 3 * 2)
    assert short.kda_live_bytes == longer.kda_live_bytes == 2 * state
    assert short.kda_checkpoint_bytes == longer.kda_checkpoint_bytes == 3 * state
    assert longer.total_bytes == sum((longer.weights_bytes, longer.headroom_bytes, longer.csa_kv_bytes,
                                     longer.csa_index_bytes, longer.csa_raw_ring_bytes, longer.kda_live_bytes,
                                     longer.kda_checkpoint_bytes))


def test_exact_memory_boundary_and_full_context(layout):
    local = ling_flash.WEIGHT_BYTES + 450
    shape = {"context_tokens": 128, "live_sequences": 3, "retained_checkpoints": 1, "cached_pages": 2}
    planned = ling_flash.plan_memory(layout, local, **shape)
    assert (planned.weights_source, planned.weights_bytes) == ("local-shards", local)
    at_limit = ling_flash.plan_memory(layout, local, **shape, budget_bytes=planned.total_bytes)
    below = ling_flash.plan_memory(layout, local, **shape, budget_bytes=planned.total_bytes - 1)
    assert at_limit.fits_budget and at_limit.max_context_tokens == 128
    assert not below.fits_budget and below.max_context_tokens == 64
    full = ling_flash.plan_memory(layout, local, context_tokens=1_048_576, budget_bytes=10**13)
    assert full.max_context_tokens == 1_048_576
    # A 2,048-token top-k selection is not a storage cap: the complete prompt
    # remains available to the 9 sparse attention layers.
    assert full.csa_kv_bytes == 9 * 1_048_576 * 576 * 2
    assert full.csa_index_bytes == 9 * (1_048_576 // 4) * (128 + 4)


def complete_prefix(layout):
    return {
        "kv_tokens": dict.fromkeys(layout.csa_layers, 192),
        "index_groups": dict.fromkeys(layout.csa_layers, 48),
        "state_checkpoints": dict.fromkeys(layout.kda_layers, (64, 128, 186, 192)),
    }


def test_repac_uses_only_aligned_common_snapshots(layout):
    inventory = complete_prefix(layout)
    route = ling_flash.route_prefix(layout, 188, **inventory, alignment=64)
    assert (route.reuse_tokens, route.replay_tokens) == (128, 60)
    assert route.csa_kv_layers == layout.csa_layers and route.kda_state_layers == layout.kda_layers
    inventory["state_checkpoints"][layout.kda_layers[-1]] = (64, 160, 192)
    assert ling_flash.route_prefix(layout, 188, **inventory, alignment=64).reuse_tokens == 64
    del inventory["state_checkpoints"][layout.kda_layers[-1]]
    assert ling_flash.route_prefix(layout, 188, **inventory, alignment=64).reuse_tokens == 0


@pytest.mark.parametrize("plane,short_coverage", [("kv_tokens", 127), ("index_groups", 31)])
def test_repac_rewinds_if_any_csa_plane_is_short(layout, plane, short_coverage):
    inventory = complete_prefix(layout)
    inventory[plane][layout.csa_layers[4]] = short_coverage
    route = ling_flash.route_prefix(layout, 192, **inventory, alignment=64)
    assert (route.reuse_tokens, route.replay_tokens) == (64, 128)


def test_cli_receipt_uses_preflight_without_probing_workers(checkpoint, layout, tmp_path, monkeypatch, capsys):
    def no_worker_probe():
        pytest.fail("a Ling preflight should not probe or start managed workers")

    monkeypatch.setattr(auto_router, "probe_engines", no_worker_probe)
    inventory = tmp_path / "prefix.json"
    inventory.write_text(json.dumps({"shared_tokens": 140, **complete_prefix(layout)}), encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    args = ["--model", str(checkpoint), "--n-ctx", "4096", "--ling-sequences", "2", "--ling-checkpoints", "1",
            "--ling-prefix-inventory", str(inventory), "--emit-receipt", str(receipt), "--json"]
    assert auto_router.main([*args, "--budget-gb", "700"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == json.loads(receipt.read_text())
    assert out["plan"] is None and not out["route"]["managed_decode"]
    assert out["model"]["ling"]["index_topk_groups"] == 512
    assert out["prefix"]["reuse_tokens"] == 128 and out["prefix"]["replay_tokens"] == 12
    assert out["memory"]["live_sequences"] == 2 and out["memory"]["retained_checkpoints"] == 1
    assert auto_router.main([*args, "--budget-gb", "680"]) == 1
    assert not json.loads(capsys.readouterr().out)["memory"]["fits_budget"]
