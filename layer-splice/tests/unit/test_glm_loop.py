"""GLM-5.4 (glm_loop) from its published metadata: loop geometry, cache sizes, cuts and drafters. No weights."""
import pytest
from test_auto_router import _hf_dir, _mk_gguf

from layersplice import auto_router as ar
from layersplice import gpu_budget, release_models, splice_cli

KINDS = ["full"] * 3 + (["shared"] * 3 + ["full"]) * 18 + ["shared"] * 3
# zai-org/GLM-5.4 config.json at e123c583d8ce, the fields that size the model.
TEXT = dict(model_type="glm_loop_text", num_hidden_layers=78, hidden_size=6144, vocab_size=154880,
            num_attention_heads=64, num_key_value_heads=64, intermediate_size=12288, moe_intermediate_size=2048,
            n_routed_experts=256, num_experts_per_tok=8, n_shared_experts=1, first_k_dense_replace=3,
            q_lora_rank=2048, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256,
            index_head_dim=128, index_n_heads=32, index_topk=2048, indexer_types=KINDS, tie_word_embeddings=False,
            loop_prelude_layers=26, loop_layers=28, loop_coda_layers=24, loop_cycles=2, loop_swa_window=128,
            max_position_embeddings=1048576, num_nextn_predict_layers=1)
MXFP8 = dict(quant_method="mxfp8", fmt="e4m3", scale_fmt="ue8m0", weight_block_size=[1, 32])
MTOK = 1 << 20


def _config(quant=MXFP8, **text):
    return dict(model_type="glm_loop", architectures=["GlmLoopForConditionalGeneration"],
                text_config={**TEXT, **text}, quantization_config=quant)


def _gguf(path, arch="glm-loop", **over):
    """llama.cpp#35707's keys for the same checkpoint."""
    f = {"loop.start": 26, "loop.end": 54, "loop.count": 2, "attention.sliding_window": 128,
         "attention.indexer.types": [int(k == "full") for k in KINDS], "attention.indexer.top_k": 2048,
         "attention.indexer.key_length": 128, "attention.q_lora_rank": 2048, "attention.kv_lora_rank": 512,
         "attention.key_length": 576, "attention.value_length": 512, "attention.key_length_mla": 256,
         "attention.value_length_mla": 256, "rope.dimension_count": 64, "context_length": MTOK,
         "expert_feed_forward_length": 2048, "expert_shared_count": 1, "leading_dense_block_count": 3, **over}
    _mk_gguf(path, arch, 78, 6144, 154880, 256, 8, 64, 1, 12288,
             [(f"{arch}.{k}", 4, v) for k, v in f.items() if v is not None])
    return str(path)


@pytest.fixture(params=["hf", "gguf"])
def glm(request, tmp_path):
    if request.param == "hf":
        return ar.profile_model(_hf_dir(tmp_path, "GLM-5.4", _config()))
    return ar.profile_model(_gguf(tmp_path / "GLM-5.4-Q2_K.gguf"))


def test_the_loop_runs_twice_over_one_set_of_weights(glm):
    assert glm.model_type == "glm_loop"
    assert (glm.n_layers, glm.physical_layers, glm.loop_span) == (106, 78, (26, 82))
    # The published tensors hold 743.38B text parameters without the MTP layer. The second pass
    # adds work, not parameters.
    assert glm.params_total == pytest.approx(743.38, rel=1e-3)
    assert glm.params_active == pytest.approx(55.43, rel=1e-2)
    assert glm.context_length == MTOK and glm.dsa_top_k == 2048


@pytest.mark.parametrize("want, cut", [(20, 20), (26, 26), (40, 26), (60, 82), (82, 82), (90, 90)])
def test_no_cut_separates_the_two_passes(glm, want, cut):
    assert ar.legal_split_cut(glm, want) == cut


def test_the_second_pass_caches_only_its_window(glm):
    latent, keys = 512 + 64, 21 * 128  # elements per token: one layer, and all full indexers
    # The launch budget sizes the FIRST loop pass: every KV-bearing layer
    # holds up to n_ctx tokens before any window eviction (probe-proven: the
    # steady-state window shape let a 13.4 GiB first pass onto a card with
    # 1.8 GiB free). The second pass's window is an eviction outcome, not
    # the launch shape, so the budget no longer returns it.
    assert gpu_budget.kv_ctx_bytes(glm, MTOK) == 2 * MTOK * (106 * latent + keys)
    # Below the window, every pass holds every token.
    assert gpu_budget.kv_ctx_bytes(glm, 100) == 2 * 100 * (106 * latent + keys)
    # The parked-root budget sizes per-head K and V planes, so it does not apply.
    assert splice_cli._parked_root_int8_kv(glm, 1 << 18) is None
    glm.size_bytes = 1
    assert gpu_budget.gpu_bytes_for(glm, 106, MTOK) == 1 + gpu_budget.kv_ctx_bytes(glm, MTOK)


@pytest.mark.parametrize("quant, name, bits", [
    (MXFP8, "MXFP8", 8),
    (dict(quant_method="modelopt_mixed", quant_algo="MIXED_PRECISION",
          quantized_layers={"mlp.experts.0.up_proj": dict(group_size=16, quant_algo="NVFP4")}), "NVFP4", 4),
    (dict(quant_method="mxfp4", fp8_channelwise_layers=["mlp.up_proj"]), "MXFP4", 4),
    (dict(quant_method="compressed-tensors",
          config_groups={"W8A8": dict(weights=dict(num_bits=8, type="int"))}), "INT8", 8),
    (dict(quant_method="modelopt_mixed", quantized_layers=None), "", 0),
    ({}, "", 0),
])
def test_published_quantizations_are_named(tmp_path, quant, name, bits):
    p = ar.profile_model(_hf_dir(tmp_path, "m", _config(quant)))
    assert (p.quant_name, p.quant_bits) == (name, bits)


@pytest.mark.parametrize("bad", [
    dict(loop_coda_layers=23), dict(loop_cycles=0), dict(loop_swa_window=None), dict(indexer_types=KINDS[:-1]),
    dict(indexer_types=["shared", *KINDS[1:]]), dict(indexer_types=["dense"] * 78),
])
def test_a_malformed_loop_is_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        ar.profile_model(_hf_dir(tmp_path, "m", _config(**bad)))


@pytest.mark.parametrize("bad", [{"loop.start": None}, {"loop.end": 26}, {"attention.indexer.types": None},
                                 {"attention.sliding_window": None}, {"attention.kv_lora_rank": None}])
def test_a_gguf_without_the_loop_metadata_is_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        ar.profile_model(_gguf(tmp_path / "m.gguf", **bad))


@pytest.mark.parametrize("target, label, taps, matches", [
    # Taps count executed layers, second pass included: 82 enters the coda, 106 is the last state.
    ("glm-loop", "GLM-5.4", [82, 88, 94, 100, 106], True),
    ("glm-loop", "GLM-5.4", [82, 88, 94, 100, 107], False),
    ("glm-loop", "GLM-5.3", [82, 88, 94, 100, 106], False),
    ("glm5_next", "GLM-5.3", [10, 20, 77], True),
    ("glm5_next", "GLM-5.4", [10, 20, 77], False),
    ("glm5_next", "GLM-5.3", [10, 20, 78], False),
])
def test_a_dflash2_drafter_is_matched_to_its_own_glm(tmp_path, monkeypatch, target, label, taps, matches):
    monkeypatch.delenv("LS_DFLASH2_DRAFT", raising=False)
    model = tmp_path / "target.gguf"
    if target == "glm-loop":
        _gguf(model)
    else:
        _mk_gguf(model, target, 78, 6144, 154880)
    draft = tmp_path / f"{label}-DFlash2.gguf"
    _mk_gguf(draft, "dflash", 5, 6144, 154880, extra=[("dflash.target_layers", 4, taps)])
    assert splice_cli.find_dflash2_draft(str(model), []) == (str(draft) if matches else "")


def test_family_names():
    for name in ("glm_loop", "glm-loop", "glm_loop_text"):
        assert release_models.canonical(name) == "glm_loop"
    bare = dict(TEXT, model_type=None, architectures=["GlmLoopForCausalLM"])
    assert release_models.normalize_hf(bare, "x")["model_type"] == "glm_loop"
