"""Offline, metadata-only copies of the released text layouts. No engine required."""
import json
import re
import sys

import pytest

from layersplice import auto_router as ar, splice_cli
from test_auto_router import _engines, _hf_dir, _mk_gguf


MUSE = dict(model_type="muse_glimmer", architectures=["MuseGlimmerForConditionalGeneration"],
            text_config=dict(model_type="muse_glimmer_text", num_hidden_layers=52, hidden_size=6656,
                             num_attention_heads=32, num_key_value_heads=2, head_dim=128,
                             intermediate_size=19968, vocab_size=202048, sliding_window=2048,
                             layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * 13,
                             layer_rope_theta=[500000, 500000, 500000, 0] * 13))
NANO_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
NANO = dict(dim=3072, n_layers=72, head_dim=256, hidden_dim=12288, n_heads=16, n_kv_heads=1,
            vocab_size=262144, nope="nope", hybrid_layer_pattern=NANO_PATTERN, ffn_type="squared_relu",
            gdp=dict(n_qk_heads=24, n_v_heads=24, qk_head_dim=128, v_head_dim=64, num_householder=3),
            dsa=dict(topk=2048, rope_head_dim=0, match_nope=True,
                     sharing=",".join("full" if c == "*" else "off" for c in NANO_PATTERN)),
            moe=dict(num_experts=512, num_experts_per_tok=10, expert_hidden_dim=4096,
                     num_shared_experts=1, expert_latent_dim=768, experts_fake_quant="mxfp4"),
            mtp=dict(n_layers=1, depth=3))
CASCADE_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
CASCADE = dict(model_type="nemotron_h", architectures=["NemotronHForCausalLM"],
               num_hidden_layers=52, hidden_size=2688, num_attention_heads=32, num_key_value_heads=2,
               head_dim=128, vocab_size=131072, n_routed_experts=128, num_experts_per_tok=6,
               intermediate_size=1856, moe_intermediate_size=1856, moe_shared_expert_intermediate_size=3712,
               mamba_num_heads=64, mamba_head_dim=64, hybrid_override_pattern=CASCADE_PATTERN)


def _gguf(path, family, extra=(), nextn=1):
    if family == "muse_glimmer":
        _mk_gguf(path, "muse-glimmer", 52, 6656, 202048, heads=32, kv_heads=2, inter=19968,
                 extra=[("muse-glimmer.attention.key_length", 4, 128),
                        ("muse-glimmer.attention.sliding_window_pattern", 4, [1, 1, 1, 0] * 13), *extra])
    elif family == "nemotron_cascade3":
        _mk_gguf(path, "nemotron_h_moe", 52, 2688, 131072, 128, 6, 32,
                 [2 if c == "*" else 0 for c in CASCADE_PATTERN],
                 [1856 if c == "E" else 0 for c in CASCADE_PATTERN],
                 [("general.name", 8, "Nemotron-Labs-Cascade-3-30B-A3B"),
                  ("nemotron_h_moe.expert_feed_forward_length", 4, 1856),
                  ("nemotron_h_moe.expert_shared_feed_forward_length", 4, 3712),
                  ("nemotron_h_moe.attention.key_length", 4, 128), *extra])
    elif family == "mistral5":
        # DwarfStar keeps standalone dense slots and stores MTP outside block_count.
        _mk_gguf(path, family, 44, 3072, 262144, 512, 10, 16, 1, 12288,
                 [("mistral5.hybrid_layer_pattern", 8, NANO_PATTERN),
                  ("mistral5.expert_latent_dim", 4, 768), ("mistral5.expert_feed_forward_length", 4, 4096),
                  ("mistral5.expert_shared_count", 4, 1), ("mistral5.dsa.top_k", 4, 2048),
                  ("mistral5.attention.key_length", 4, 256), ("mistral5.nextn_predict_layers", 4, 1),
                  ("tokenizer.ggml.pre", 8, "tekken"), *extra])
    else:
        # llama.cpp fuses [-E] into the preceding mixer and appends the NextN block.
        blocks = re.findall(r"[M*][-E]?", NANO_PATTERN) + ["*E"] * nextn
        _mk_gguf(path, family, len(blocks), 3072, 262144, 512, 10, 16,
                 [int("*" in b) for b in blocks], [12288 if "-" in b else 0 for b in blocks],
                 [("nemochonk.nextn_predict_layers", 4, nextn), ("nemochonk.attention.key_length", 4, 256),
                  ("nemochonk.expert_feed_forward_length", 4, [4096 if "E" in b else 0 for b in blocks]),
                  ("nemochonk.moe_latent_size", 4, 768), ("nemochonk.expert_shared_count", 4, 1),
                  ("nemochonk.attention.indexer.top_k", 4, 2048), ("general.file_type", 4, 38), *extra])


@pytest.mark.parametrize("family,config,name", [
    ("muse_glimmer", MUSE, "generic"),
    ("mistral5", dict(NANO, model_type="mistral5"), "mistral-5-nano"),
    ("nemochonk", dict(NANO, model_type="nemochonk", num_hidden_layers=40), "generic"),
    ("nemotron_cascade3", CASCADE, "Nemotron-Labs-Cascade-3-30B-A3B"),
])
def test_release_hf_and_gguf_geometry_and_adapter_routes(tmp_path, family, config, name):
    hf = ar.profile_model(_hf_dir(tmp_path, name, config))
    path = tmp_path / "target.gguf"
    _gguf(path, family)
    gg = ar.profile_model(str(path))
    assert hf.model_type == gg.model_type == gg.arch == family
    assert hf.params_total == pytest.approx(gg.params_total)
    assert hf.params_active == pytest.approx(gg.params_active)
    for p in (hf, gg):
        if family == "muse_glimmer":
            assert (p.n_layers, p.sliding_layers, p.attention_layers, p.head_dim) == (52, 39, 52, 128)
            assert not p.is_moe and 27 < p.params_active == p.params_total < 30
        elif family == "nemotron_cascade3":
            assert (p.n_layers, p.attention_layers, p.recurrent_layers, p.moe_layers) == (52, 6, 23, 23)
            assert (p.n_kv, p.shared_intermediate, p.top_k) == (2, 3712, 6)
            assert 30 < p.params_total < 33 and 3 < p.params_active < 4
        else:
            assert p.n_layers == (44 if p is gg and family == "mistral5" else 40)
            assert (p.attention_layers, p.recurrent_layers, p.moe_layers) == (8, 32, 28)
            assert (p.n_kv, p.head_dim, p.dsa_top_k, p.nextn_layers) == (1, 256, 2048, 1)
            assert (p.num_experts, p.top_k, p.moe_intermediate) == (512, 10, 4096)
            assert 93 < p.params_total < 97 and 6 < p.params_active < 8
            if p is hf or family == "nemochonk":
                assert p.quant_bits == 4
    engines = _engines(("llamacpp", "omlx", "mlxserve-native", "prismml", "strata-q4", "mlx-lm"))
    assert ar.decide(hf, engines).engine == "omlx"
    assert not ar.decide(hf, _engines(("mlxserve-native", "llamacpp", "sushi"))).engine
    route = ar.decide(gg, engines)
    if family == "mistral5":
        assert not route.engine  # DwarfStar is not an LSP1 llama.cpp worker
        return
    assert (route.engine, route.mode) == ("llamacpp", "monolith")
    assert f"0:{gg.n_layers}" in ar.emit_plan(gg, route, "release")["stages"][0]["argv"]
    assert splice_cli.alternate_env(gg, route, True)["SPLICE_SPECHASH_PRIMARY"] == "0"
    with pytest.raises(ValueError, match="split"):
        ar.decide(gg, engines, budget_gb=1e-10)


def test_original_mistral_params_and_tekken_are_detected_without_filename_hints(tmp_path):
    (tmp_path / "params.json").write_text(json.dumps(NANO))
    (tmp_path / "tekken.json").write_text("{}")
    p = ar.profile_model(str(tmp_path))
    assert p.model_type == "nemochonk" and p.tokenizer_fp and p.n_layers == 40
    assert not ar.decide(p, _engines(("omlx", "mlx-lm"))).engine
    (tmp_path / "params.json").write_text(json.dumps({"dim": 4096, "n_layers": 32}))
    with pytest.raises(ValueError):
        ar.profile_model(str(tmp_path))


def test_other_nemotron_h_is_not_cascade(tmp_path):
    p = ar.profile_model(_hf_dir(tmp_path, "Nemotron-3-Nano", CASCADE))
    assert p.model_type == "nemotron_h"


@pytest.mark.parametrize("family,updates", [
    ("muse_glimmer", {"layer_types": ["full_attention"] * 52}),
    ("muse_glimmer", {"layer_rope_theta": [500000] * 52}),
    ("muse_glimmer", {"num_hidden_layers": 51}),
    ("muse_glimmer", {"num_key_value_heads": 0}),
    ("mistral5", {"gdp": dict(NANO["gdp"], n_v_heads=0)}),
    ("mistral5", {"ffn_type": "swiglu"}),
    ("nemochonk", {"n_kv_heads": 2}),
    ("nemochonk", {"hidden_size": 4096}),
    ("nemochonk", {"moe": dict(NANO["moe"], expert_latent_dim=6000)}),
    ("nemochonk", {"quantization": "invalid"}),
    ("nemochonk", {"nope": "rope"}),
    ("nemochonk", {"hybrid_layer_pattern": NANO_PATTERN[:-1]}),
    ("nemochonk", {"dsa": dict(NANO["dsa"], sharing="off,full")}),
    ("nemochonk", {"dsa": dict(NANO["dsa"], topk=0)}),
    ("nemochonk", {"moe": dict(NANO["moe"], num_experts_per_tok=513)}),
    ("nemotron_cascade3", {"hybrid_override_pattern": "M" * 52}),
    ("nemotron_cascade3", {"hybrid_override_pattern": CASCADE_PATTERN[:-1]}),
    ("nemotron_cascade3", {"n_routed_experts": 0}),
])
def test_bad_hf_layout_fails_closed(tmp_path, family, updates):
    base = {"muse_glimmer": MUSE["text_config"], "nemotron_cascade3": CASCADE}.get(family, NANO)
    cfg = dict(base, model_type=family, **updates)
    with pytest.raises(ValueError):
        ar.profile_model(_hf_dir(tmp_path, "invalid", cfg))


@pytest.mark.parametrize("family,key,value", [
    ("muse_glimmer", "muse-glimmer.attention.sliding_window_pattern", [1, 1, 0] * 13),
    ("nemotron_cascade3", "nemotron_h_moe.attention.head_count_kv", [2] * 6 + [0] * 45),
    ("nemochonk", "nemochonk.nextn_predict_layers", 3),
    ("muse_glimmer", "muse-glimmer.attention.head_count_kv", [2] * 51 + [0]),
    ("nemochonk", "nemochonk.attention.head_count_kv", [2] * 41),
    ("nemochonk", "nemochonk.expert_used_count", 513),
    ("nemochonk", "nemochonk.attention.value_length", 128),
    ("mistral5", "mistral5.gdp.num_householder", 2),
])
def test_bad_gguf_layout_fails_closed(tmp_path, family, key, value):
    target = tmp_path / "target.gguf"
    _gguf(target, family, [(key, 4, value)])
    with pytest.raises(ValueError):
        ar.profile_model(str(target))


@pytest.mark.parametrize("nextn", [0, 1, 2])
def test_mtp_does_not_extend_nemochonk_trunk(tmp_path, nextn):
    path = tmp_path / "target.gguf"
    _gguf(path, "nemochonk", nextn=nextn)
    p = ar.profile_model(str(path))
    assert (p.n_layers, p.nextn_layers, p.attention_layers, p.moe_layers) == (40, nextn, 8, 28)


def test_mistral5_wrong_pretokenizer_is_rejected_by_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SPLICE_CORE_BIN", sys.executable)
    path = tmp_path / "m5.gguf"
    _gguf(path, "mistral5", [("tokenizer.ggml.pre", 8, "other")])
    assert splice_cli.main(["serve", "--model", str(path), "--dry-run"]) == 2
    assert "Tekken" in capsys.readouterr().err


def test_dflash2_rejects_conflicting_target_and_token_maps(tmp_path, monkeypatch):
    target = tmp_path / "qwen.gguf"
    tokens = ("tokenizer.ggml.tokens", 9, (b"a", b"b", b"c"))
    _mk_gguf(target, "qwen4exp", vocab=3, extra=[tokens])
    draft = tmp_path / "dflash2.gguf"
    monkeypatch.setenv("LS_DFLASH2_DRAFT", str(draft))
    for bad in [("dflash.target_architecture", 8, "llama"), ("dflash.vocab_size", 4, 4),
                ("tokenizer.ggml.tokens", 9, (b"b", b"a", b"c"))]:
        _mk_gguf(draft, "dflash", 5, vocab=3, extra=[("dflash.target_layers", 4, [1, 3]), tokens, bad])
        assert not splice_cli.find_dflash2_draft(target, [])
    _mk_gguf(draft, "dflash", 5, vocab=3, extra=[("dflash.target_layers", 4, [1, 3]), tokens])
    assert splice_cli.find_dflash2_draft(target, []) == str(draft)
    hf = _hf_dir(tmp_path, "qwen", {"model_type": "qwen4exp"})
    assert not splice_cli.find_dflash2_draft(hf, [])


@pytest.mark.parametrize("family,label", [("qwen4exp", "Qwen4"), ("inkling2", "Inkling-2"),
                                          ("muse_glimmer", "Muse-Glimmer"), ("nemochonk", "NemoChonk"),
                                          ("glm5-next", "GLM-5.3"), ("glm5_next", "GLM5-Next")])
def test_serve_discovery_is_bound_to_target(tmp_path, monkeypatch, capsys, family, label):
    for key in ("SPLICE_CORE_BIN", "LS_LLAMACPP_BIN", "LS_LLAMA_SERVER_BIN"):
        monkeypatch.setenv(key, sys.executable)
    # A real llama-server on PATH (a lab host) would emit a second,
    # byte-identical candidate arm; the test pins draft selection, not
    # server enumeration, so hide PATH discovery.
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.delenv("LS_DFLASH2_DRAFT", raising=False)
    model = tmp_path / "model.gguf"
    if family in {"nemochonk", "muse_glimmer"}:
        _gguf(model, family)
    else:
        _mk_gguf(model, family)
    p = ar.profile_model(str(model))
    wrong = "Inkling-2" if family == "qwen4exp" else "Qwen4"
    root = tmp_path / "shared"
    root.mkdir()
    good = root / f"{label}-DFlash-2-Q4.gguf"
    for name, depth, hidden, tap in [(f"{wrong}-DFlash2-Q8_0", 5, p.hidden, 3),
                                     (f"{label}-DFlash2-Q8_0", 5, p.hidden + 1, 3),
                                     (f"{label}-DFlash2-taps", 5, p.hidden, p.n_layers),
                                     (good.stem, 5, p.hidden, 3)]:
        _mk_gguf(root / f"{name}.gguf", "dflash", depth, hidden, p.vocab,
                 extra=[("dflash.target_layers", 4, [0, tap])])
    (tmp_path / "dflash2-Q8_0.gguf").write_bytes(b"GGUF")
    _mk_gguf(root / f"{label}-DFlash2-ordinary.gguf", "llama", 5, p.hidden, p.vocab)
    argv = ["serve", "--model", str(model), "--models-root", str(root), "--dry-run"]
    assert splice_cli.main(argv) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [c["path"] for c in doc["draft_candidates"] if c["method"] == "draft-dflash2"] == [str(good)]
    # llama-server may speculate only where every layer keeps a K/V cache.
    arms = [cmd[cmd.index("--model-draft") + 1] for cmd in doc["native_candidates"] if "draft-dflash2" in cmd]
    recurrent = family in {"nemochonk", "qwen4exp"}
    assert arms == ([] if recurrent else [str(good)])
    assert not any("draft-mtp" in cmd for cmd in doc["native_candidates"])
    good.unlink()
    assert not splice_cli.find_dflash2_draft(str(model), [root])


def test_dflash2_not_for_other_families_or_wrong_muse_depth(tmp_path, monkeypatch):
    model = tmp_path / "target.gguf"
    draft = tmp_path / "dflash2.gguf"
    _mk_gguf(draft, "dflash", 4, 6656, 202048, extra=[("dflash.target_layers", 4, [0, 3])])
    monkeypatch.setenv("LS_DFLASH2_DRAFT", str(draft))
    _mk_gguf(model, "llama", 52, 6656, 202048)
    assert not splice_cli.find_dflash2_draft(str(model), [])
    _gguf(model, "muse_glimmer")
    assert not splice_cli.find_dflash2_draft(str(model), [])
