"""Offline, metadata-only Hy4.1-Flash (hy_v4_flash + DFly2.1) routing tests.

Config shapes mirror tencent/Hy4.1-flash (text_config trunk + dfly_* head
fields, no speculative_config) and the DFly2 quant packs (which add
speculative_config {"method": "dfly"} and dfly_mtp_fusion "slot0")."""
import os

import pytest

from layersplice import adapters, auto_router as ar, release_models
from test_auto_router import _engines, _hf_dir, _mk_gguf

# Sparse attention at index 0, then every 4th from 5 (the real layout):
# DFA taps [25,29,33,37,41] are all sparse layers.
LAYER_TYPES = ["sliding_attention"] * 42
for _i in (0, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41):
    LAYER_TYPES[_i] = "deepseek_sparse_attention"
assert LAYER_TYPES.count("deepseek_sparse_attention") == 11

TEXT = dict(model_type="hy_v4_flash", architectures=["HYV4FlashForCausalLM"],
            num_hidden_layers=42, hidden_size=3072, intermediate_size=13824,
            num_attention_heads=32, num_key_value_heads=32, head_dim=64,
            vocab_size=120128, max_position_embeddings=1048576,
            q_lora_rank=1024, kv_lora_rank=512,
            qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256,
            swa_num_attention_heads=64, swa_qk_nope_head_dim=192,
            swa_qk_rope_head_dim=64, swa_v_head_dim=256, sliding_window=512,
            compressed_indexer_candidate_topk=2048, compressed_indexer_compress_ratio=4,
            compressed_indexer_head_dim=128, compressed_indexer_num_attention_heads=16,
            n_routed_experts=512, num_experts_per_tok=16,
            moe_intermediate_size=1536, n_shared_experts=1,
            enable_ihc=True, hc_mult=4,
            layer_types=LAYER_TYPES, indexer_types=["full"] * 42,
            mlp_layer_types=["dense"] + ["sparse"] * 41)

# Upstream Hy4.1-flash: dfly_* head fields exist but no speculative_config —
# fuse012 is the training-time head, not a loadable DFly2.1 drafter.
UPSTREAM = dict(model_type="hy_v4_flash",
                architectures=["HYV4FlashForConditionalGeneration"],
                text_config=dict(TEXT),
                dfly_num_hidden_layers=5, dfly_mtp_fusion="fuse012",
                dfly_target_index_layer=[25, 29, 33, 37, 41],
                dfly_target_kv_layers=[25, 29, 33, 37, 41],
                dfly_target_index_topk=2048, dfly_mask_token_id=120009)

# A DFly2 pack adds the loadable head: speculative_config method dfly +
# fusion slot0 + hidden correction.
DFLY2 = dict(UPSTREAM,
             speculative_config={"method": "dfly", "model": "dfly",
                                 "num_speculative_tokens": 5,
                                 "draft_sample_method": "probabilistic"},
             dfly_mtp_fusion="slot0", dfly_enable_hidden_correction=True)


def test_canonical_aliases_hy4_spellings():
    assert release_models.canonical("hy_v4_flash") == "hy_v4_flash"
    assert release_models.canonical("hy4_flash") == "hy_v4_flash"   # TensorFold's family dir
    assert release_models.canonical("HyV4Flash") == "hy_v4_flash"


def test_normalize_detects_wrapper_and_inner_arch():
    cfg = release_models.normalize_hf(dict(UPSTREAM), "/x/Hy4.1-flash")
    assert cfg["model_type"] == "hy_v4_flash"
    bare = {k: v for k, v in TEXT.items() if k != "model_type"}
    cfg = release_models.normalize_hf(bare, "/x/Hy4.1-flash")
    assert cfg["model_type"] == "hy_v4_flash"


def test_dfly_head_requires_a_declared_drafter():
    merged = {**DFLY2, **DFLY2["text_config"]}
    head = release_models.dfly_head(merged)
    assert head["layers"] == 5 and head["tokens"] == 5
    assert head["index_layers"] == [25, 29, 33, 37, 41]
    # The upstream config falls back to a plain trunk.
    assert release_models.dfly_head({**UPSTREAM, **UPSTREAM["text_config"]}) is None
    assert release_models.dfly_head(dict(speculative_config={"method": "eagle"})) is None


@pytest.mark.parametrize("mutate", [
    lambda c: c.update(dfly_mtp_fusion="fuse012"),
    lambda c: c.update(dfly_enable_hidden_correction=False),
    lambda c: c["speculative_config"].update(num_speculative_tokens=0),
    lambda c: c.update(dfly_num_hidden_layers=4),
    lambda c: c.update(dfly_target_index_layer=[4, 29, 33, 37, 41]),   # taps a sliding layer
    lambda c: c.update(dfly_target_kv_layers=[25, 29, 33, 37, 42]),   # out of range
    lambda c: c.update(dfly_mask_token_id=120128),                    # >= vocab_size
    lambda c: c.update(dfly_target_index_topk=1024),                  # != candidate_topk
])
def test_dfly_head_refuses_a_contradictory_config(mutate):
    merged = {**DFLY2, **DFLY2["text_config"],
              "speculative_config": dict(DFLY2["speculative_config"])}
    mutate(merged)
    with pytest.raises(ValueError, match="DFly2"):
        release_models.dfly_head(merged)


def test_profile_hf_sizes_the_mla_trunk(tmp_path):
    d = _hf_dir(str(tmp_path), "Hy4.1-flash", UPSTREAM)
    p = ar.profile_hf(d)
    assert p.model_type == "hy_v4_flash" and p.n_layers == 42 and p.is_moe
    assert p.latent_kv == 512 + 64           # kv_lora_rank + qk_rope_head_dim
    assert p.attention_layers == 42 and p.sliding_layers == 31
    assert p.dsa_top_k == 2048
    assert p.dense_prefix_layers == 1 and p.num_experts == 512 and p.top_k == 16
    assert p.dfly_layers == 0 and p.dfly_tokens == 0  # upstream head is not loadable


def test_profile_hf_reads_the_dfly2_head(tmp_path):
    d = _hf_dir(str(tmp_path), "Hy4-flash-DFly2", DFLY2)
    p = ar.profile_hf(d)
    assert (p.dfly_layers, p.dfly_tokens) == (5, 5)


def test_profile_gguf_prices_the_latent_cache(tmp_path):
    f = os.path.join(str(tmp_path), "Hy4.1-flash-Q4_K_M.gguf")
    _mk_gguf(f, "hy_v4_flash", 42, 3072, 120128, heads=32, kv_heads=32,
             experts=512, topk=16,
             extra=[("hy_v4_flash.attention.kv_lora_rank", 4, 512),
                    ("hy_v4_flash.rope.dimension_count", 4, 64),
                    ("hy_v4_flash.attention.indexer.top_k", 4, 2048)])
    p = ar.profile_gguf(f)
    assert p.arch == "hy_v4_flash" and p.model_type == "hy_v4_flash"
    assert p.latent_kv == 576 and p.dsa_top_k == 2048


def test_decide_routes_hy4_whole(tmp_path):
    """A hy_v4_flash pack never splits across doors: its mixer and FFN slots
    differ per layer, so only whole-model workers qualify."""
    f = os.path.join(str(tmp_path), "Hy4.1-flash-Q4_K_M.gguf")
    _mk_gguf(f, "hy_v4_flash", 42, 3072, 120128, heads=32, kv_heads=32, experts=512, topk=16)
    p = ar.profile_gguf(f)
    engines = _engines(("llamacpp", "omarchy-mlx"))
    r = ar.decide(p, engines)
    assert r.engine == "llamacpp"
    assert any("omarchy-mlx skipped: no whole-model adapter" in s for s in r.reasons)


def test_sushi_manifest_claims_hy4():
    assert "hy_v4_flash" in adapters.SPECS["sushi"]["model_types"]
