"""auto_router unit tests: profiling, decision bands, draft discovery,
plan emission. No GPU, no live engines — probe_engines is faked."""
import json
import os
import struct
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from layersplice import auto_router as ar


def _hf_dir(tmp, name, cfg, tokenizer=True):
    d = os.path.join(tmp, name)
    os.makedirs(d)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f)
    if tokenizer:
        with open(os.path.join(d, "tokenizer.json"), "w") as f:
            f.write('{"tok": "' + name.split("-")[0] + '"}')
    return d


DENSE_CFG = dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3",
                 num_hidden_layers=64, hidden_size=5120, vocab_size=151936,
                 num_attention_heads=40, num_key_value_heads=8, head_dim=128,
                 intermediate_size=25600, tie_word_embeddings=True)

MOE_CFG = dict(architectures=["Qwen3MoeForCausalLM"], model_type="qwen3_moe",
               num_hidden_layers=48, hidden_size=2048, vocab_size=151936,
               num_attention_heads=32, num_key_value_heads=4, head_dim=128,
               intermediate_size=6144, moe_intermediate_size=768,
               num_experts=128, num_experts_per_tok=8)

DS_CFG = dict(architectures=["DeepseekV3ForCausalLM"], model_type="deepseek_v3",
              num_hidden_layers=61, hidden_size=7168, vocab_size=129280,
              num_attention_heads=128, num_key_value_heads=128, head_dim=128,
              intermediate_size=18432, moe_intermediate_size=2048,
              n_routed_experts=256, num_experts_per_tok=8,
              n_shared_experts=1, first_k_dense_replace=3,
              q_lora_rank=1536, kv_lora_rank=512,
              qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128)


def _mk_gguf(path, arch="qwen3", n_layers=28, hidden=2048, vocab=151936,
             experts=0, topk=0, heads=16, kv_heads=4, inter=8192, extra=()):
    """Minimal GGUF: header + kv entries (u32/i32 scalars + one string)."""
    kvs = [
        ("general.architecture", 8, arch),
        (f"{arch}.block_count", 4, n_layers),
        (f"{arch}.embedding_length", 4, hidden),
        (f"{arch}.attention.head_count", 4, heads),
        (f"{arch}.attention.head_count_kv", 4, kv_heads),
        (f"{arch}.rope.freq_base", 4, 1000000),
        (f"{arch}.feed_forward_length", 4, inter),
        (f"{arch}.vocab_size", 4, vocab),
    ]
    if experts:
        kvs += [(f"{arch}.expert_count", 4, experts),
                (f"{arch}.expert_used_count", 4, topk),
                (f"{arch}.expert_feed_forward_length", 4, 768)]
    # A fixture may override a default scalar with a per-layer vector.
    # Real GGUFs cannot contain duplicate metadata keys.
    kvs = {row[0]: row for row in (*kvs, *extra)}.values()
    body = struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs))
    for key, ty, val in kvs:
        body += struct.pack("<Q", len(key)) + key.encode()
        body += struct.pack("<I", 9 if isinstance(val, list) else ty)
        if ty == 9:
            body += struct.pack("<IQ", 8, len(val))
            body += b"".join(struct.pack("<Q", len(token)) + token for token in val)
        elif ty == 8:
            body += struct.pack("<Q", len(val)) + val.encode()
        elif isinstance(val, list):
            body += struct.pack("<IQ", ty, len(val))
            body += struct.pack(f"<{len(val)}{'?' if ty == 7 else 'I'}", *val)
        else:
            body += struct.pack("<?" if ty == 7 else "<I", val)
    with open(path, "wb") as f:
        f.write(body)


# ------------------------------------------------------------ profile -----

def test_hf_dense_profile(tmp_path):
    d = _hf_dir(str(tmp_path), "qwen3-32b", DENSE_CFG)
    p = ar.profile_model(d)
    assert not p.is_moe and p.n_layers == 64 and p.vocab == 151936
    # embed 151936*5120 + 64*(attn ~ 3.4e7 + mlp 3.9e8) ~ 32B
    assert 28 < p.params_total < 36
    assert p.params_active == p.params_total


def test_hf_moe_profile(tmp_path):
    d = _hf_dir(str(tmp_path), "qwen3-30b-a3b", MOE_CFG)
    p = ar.profile_model(d)
    assert p.is_moe and p.num_experts == 128 and p.top_k == 8
    # Qwen3-30B-A3B: ~30B total, ~3B active
    assert 28 < p.params_total < 34
    assert 2.5 < p.params_active < 4.5
    assert p.params_active < p.params_total * 0.3


V41_CFG = dict(architectures=["DeepseekV41ForCausalLM"], model_type="deepseek_v41",
               text_config=dict(
                   num_hidden_layers=40, hidden_size=5120, vocab_size=129280,
                   num_attention_heads=64, num_key_value_heads=1, head_dim=512,
                   q_lora_rank=1280, o_lora_rank=1024, o_groups=8,
                   moe_intermediate_size=2304, n_routed_experts=384,
                   n_shared_experts=1, num_experts_per_tok=6,
                   kv_source_layer_ids=[2, 8, 14, 20],
                   index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
                   compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
                   tie_word_embeddings=False))


def test_hf_deepseek_v41_profile(tmp_path):
    d = _hf_dir(str(tmp_path), "ds-v41", V41_CFG)
    p = ar.profile_model(d)
    assert p.is_moe and p.num_experts == 384 and p.top_k == 6
    assert p.model_type == "deepseek_v41"
    # ~551B total (545B MoE + 5B shared-latent attn + 1.3B embed), ~16B active
    assert 500 < p.params_total < 620
    assert 10 < p.params_active < 25
    assert p.params_active < p.params_total * 0.05


def test_hf_deepseek_profile(tmp_path):
    d = _hf_dir(str(tmp_path), "ds-v3", DS_CFG)
    p = ar.profile_model(d)
    assert p.is_moe and p.num_experts == 256
    assert p.dense_prefix_layers == 3
    # shared expert counted once: 256*2048 + 1*2048 moe width per moe layer
    assert 650 < p.params_total < 700
    assert 35 < p.params_active < 45  # ~37B active


def test_gguf_profile(tmp_path):
    f = str(tmp_path / "Qwen3-32B-Q4_K_M.gguf")
    _mk_gguf(f, "qwen3", n_layers=64, hidden=5120, heads=40, kv_heads=8,
             inter=25600)
    p = ar.profile_model(f)
    assert p.fmt == "gguf" and not p.is_moe
    assert p.n_layers == 64 and p.vocab == 151936
    assert 28 < p.params_total < 36


def test_gguf_moe_profile(tmp_path):
    f = str(tmp_path / "Qwen3-30B-A3B-Q4.gguf")
    _mk_gguf(f, "qwen3moe", n_layers=48, hidden=2048, experts=128, topk=8)
    p = ar.profile_model(f)
    assert p.is_moe and p.num_experts == 128 and p.top_k == 8


# ----------------------------------------------------------- discover -----

def test_discover_draft(tmp_path):
    t = str(tmp_path)
    tgt = _hf_dir(t, "Qwen3-32B", DENSE_CFG)
    _hf_dir(t, "Qwen3-0.6B",
            dict(DENSE_CFG, num_hidden_layers=28, hidden_size=1024,
                 num_attention_heads=16, num_key_value_heads=8,
                 intermediate_size=3072))
    _hf_dir(t, "Qwen3-14B",
            dict(DENSE_CFG, num_hidden_layers=40, hidden_size=4096,
                 num_attention_heads=32, intermediate_size=12288))
    _hf_dir(t, "Llama-8B",
            dict(DENSE_CFG, architectures=["LlamaForCausalLM"],
                 model_type="llama", vocab_size=128256))
    p = ar.profile_model(tgt)
    got = ar.discover_draft(p, [t])
    assert got.endswith("Qwen3-0.6B")


def test_discover_draft_rejects_moe_and_wrong_vocab(tmp_path):
    t = str(tmp_path)
    tgt = _hf_dir(t, "Qwen3-32B", DENSE_CFG)
    _hf_dir(t, "Qwen3-small-moe", dict(MOE_CFG))
    _hf_dir(t, "Qwen3-wrongvocab", dict(DENSE_CFG, num_hidden_layers=12,
                                        hidden_size=1024,
                                        num_attention_heads=16,
                                        intermediate_size=3072,
                                        vocab_size=32000))
    p = ar.profile_model(tgt)
    assert ar.discover_draft(p, [t]) == ""


# ------------------------------------------------------------ decide ------

def _engines(ok=("llamacpp", "llamacpp-cpu")):
    e = {k: {"spawnable": False, "kind": "bin", "verify": False}
         for k in ar.adapters.SPECS}
    for k in ok:
        e[k] = {"spawnable": True, "kind": "bin",
                "verify": ar.adapters.SPECS[k].get("verify", False)}
    return e


def test_verify_is_the_adapter_spec_fact():
    """Every worker that answers VERIFY and rolls back on COMMIT is draftable; the rest never are."""
    got = {e: i["verify"] for e, i in ar.probe_engines().items()}
    for eng in ("llamacpp", "llamacpp-cpu", "omarchy-mlx", "mlx-lm", "mlx-serve", "omlx"):
        assert got[eng], eng
    for eng in ("phosphene", "mlxserve-native", "sushi", "mtplx"):
        assert not got[eng], eng


def test_decide_draft_verifies_on_an_mlx_engine(tmp_path):
    d = _hf_dir(str(tmp_path), "big", DENSE_CFG)
    r = ar.decide(ar.profile_model(d), _engines(("mlx-lm", "llamacpp-cpu")), draft_path="/draft")
    # an HF target never routes to llama.cpp, and its draft runs on the same mlx engine
    assert (r.mode, r.engine, r.draft_engine, r.verify) == ("specsplit", "mlx-lm", "mlx-lm", True)


def test_decide_an_engine_without_verify_stays_monolith(tmp_path):
    d = _hf_dir(str(tmp_path), "big", DENSE_CFG)
    r = ar.decide(ar.profile_model(d), _engines(("phosphene",)), draft_path="/draft")
    assert (r.mode, r.engine, r.verify) == ("monolith", "phosphene", False)
    assert "lacks FLAG_VERIFY" in r.reasons[-1]


def test_omlx_spawns_the_omlx_engine_worker(tmp_path, monkeypatch):
    """The oMLX route runs oMLX's own BatchedEngine (worker_omlx.py), and only
    where its interpreter imports oMLX from OMLX_SRC, on every platform."""
    assert ar.adapters.SPECS["omlx"]["worker"].endswith("worker_omlx.py")
    src = tmp_path / "omlx-src"
    src.mkdir()
    py = tmp_path / "py"
    py.write_text(f'#!/bin/sh\ncase "$PYTHONPATH" in *{src}*) exit 0;; esac\nexit 1\n')
    py.chmod(0o755)
    monkeypatch.setenv("LS_OMLX_PY", str(py))
    for platform in ("darwin", "linux"):
        monkeypatch.setattr(sys, "platform", platform)
        monkeypatch.delenv("OMLX_SRC", raising=False)
        assert not ar.probe_engines()["omlx"]["spawnable"], platform
        monkeypatch.setenv("OMLX_SRC", str(src))
        assert ar.probe_engines()["omlx"]["spawnable"], platform


def test_decide_moe_monolith(tmp_path):
    d = _hf_dir(str(tmp_path), "moe", MOE_CFG)
    r = ar.decide(ar.profile_model(d), _engines())
    assert r.mode == "monolith"


def test_decide_dense_small_monolith(tmp_path):
    d = _hf_dir(str(tmp_path), "small",
                dict(DENSE_CFG, num_hidden_layers=28, hidden_size=2048,
                     num_attention_heads=16, intermediate_size=8192))
    p = ar.profile_model(d)
    assert p.params_total < ar.DENSE_SPEC_MIN_B
    r = ar.decide(p, _engines(), draft_path="/x")
    assert r.mode == "monolith"


def _big_gguf(tmp_path):
    """A dense 32B GGUF: the llama.cpp workers load GGUF only."""
    f = str(tmp_path / "Qwen3-32B-Q4_K_M.gguf")
    _mk_gguf(f, "qwen3", n_layers=64, hidden=5120, heads=40, kv_heads=8, inter=25600)
    return f


def test_decide_dense_big_specsplit(tmp_path):
    r = ar.decide(ar.profile_model(_big_gguf(tmp_path)), _engines(), draft_path="/draft")
    assert r.mode == "specsplit" and r.spec_k == 4
    assert r.draft_engine == "llamacpp-cpu"


def test_decide_an_hf_pack_never_routes_to_a_gguf_worker(tmp_path):
    d = _hf_dir(str(tmp_path), "big", DENSE_CFG)
    r = ar.decide(ar.profile_model(d), _engines(), draft_path="/draft")
    assert not r.engine and "loads GGUF only" in r.reasons[0]


def test_decide_dense_big_no_draft(tmp_path):
    r = ar.decide(ar.profile_model(_big_gguf(tmp_path)), _engines())
    assert r.mode == "monolith" and any("draft" in x for x in r.reasons)


def test_manifest_only_sushi_is_not_a_forward_target(monkeypatch):
    monkeypatch.setenv("LS_SUSHI_BIN", sys.executable)
    assert not ar.probe_engines()["sushi"]["spawnable"]
def test_specsplit_draft_that_stops_profiling_fails_the_plan(tmp_path, monkeypatch):
    """A draft that profiled at discovery but cannot be profiled at plan time
    must refuse the plan loudly - never ship a fabricated 0-layer stage."""
    tokens = [("tokenizer.ggml.tokens", 9, (b"a", b"b", b"c"))]
    target = str(tmp_path / "Qwen3-32B-Q4_K_M.gguf")
    _mk_gguf(target, "qwen3", n_layers=64, hidden=5120, heads=40,
             kv_heads=8, inter=25600, vocab=3, extra=tokens)
    draft = str(tmp_path / "Qwen3-0.6B-Q4_K_M.gguf")
    _mk_gguf(draft, "qwen3", n_layers=4, hidden=1024, vocab=3,
             extra=tokens)
    real = ar.profile_model
    seen = {"draft": 0}

    def flaky(path):
        if path == draft:
            seen["draft"] += 1
            if seen["draft"] > 1:
                raise ValueError("the draft vanished mid-plan")
        return real(path)

    monkeypatch.setattr(ar, "profile_model", flaky)
    monkeypatch.setattr(ar, "probe_engines", lambda: _engines())
    receipt = tmp_path / "receipt.json"
    rc = ar.main(["--model", target, "--draft", draft,
                  "--emit-receipt", str(receipt)])
    assert rc == 1
    out = json.loads(receipt.read_text())
    assert out["route"]["manifest_ok"] is False
    assert "the draft vanished mid-plan" in out["route"]["manifest_error"]
    assert any("draft profile:" in r for r in out["route"]["reasons"])
    assert out["plan"] is None
    assert "0:0" not in receipt.read_text()


def test_prismml_spec_entry_and_spawnable_gate():
    spec = ar.adapters.SPECS["prismml"]
    assert spec["bin"] == "ls-worker-prismml"
    assert spec["gguf"] and spec["verify"]
    assert not ar.probe_engines()["prismml"]["spawnable"]


def test_decide_no_engines(tmp_path):
    d = _hf_dir(str(tmp_path), "big", DENSE_CFG)
    r = ar.decide(ar.profile_model(d), _engines(ok=()))
    assert r.mode == "monolith" and "no spawnable" in r.reasons[0]


def test_decide_budget_forces_split(tmp_path):
    p = ar.profile_model(_big_gguf(tmp_path))
    p.size_bytes = 18 * 10**9  # the stub file holds metadata, no tensors
    r = ar.decide(p, _engines(), draft_path="/draft", budget_gb=1.0)
    assert r.mode == "split" and r.cut == 32


def test_handoff_tiers_keep_independent_decode_and_controller_state(tmp_path):
    from types import SimpleNamespace

    from layersplice import persist_state

    big = ar.profile_model(_hf_dir(str(tmp_path), "qwen-large", DENSE_CFG))
    draft = _hf_dir(str(tmp_path), "qwen-draft", dict(DENSE_CFG, num_hidden_layers=4))
    worker = ar.profile_model(_big_gguf(tmp_path))
    worker.size_bytes = 18 * 10**9
    observed = []

    def managed(profile, route, body):
        args = SimpleNamespace(model=profile.path, draft=route.draft_model)
        observed.append((route, persist_state.reflex_state_path(profile, route, args),
                         persist_state.admission_path(profile, route, args)))
        return {"choices": [{"message": {"content": body["model"]}}]}

    planner = ar.handoff_executor(big, _engines(("mlx-lm",)), managed, draft_path=draft, spec_k=3)
    coder = ar.handoff_executor(worker, _engines(), managed, budget_gb=1)
    for call, name in [(planner, "big"), (coder, "worker"), (planner, "big")]:
        result = call({"model": name, "messages": [{"role": "user", "content": "implement"}]})
        assert result["choices"][0]["message"]["content"] == name
    assert [(r.engine, r.mode, r.spec_k) for r, _, _ in observed] == [
        ("mlx-lm", "specsplit", 3), ("llamacpp", "split", 0), ("mlx-lm", "specsplit", 3)]
    assert observed[0][1:] == observed[2][1:]
    assert observed[0][1] != observed[1][1] and observed[0][2] != observed[1][2]


def test_handoff_unavailable_tier_and_incompatible_draft_fail_closed(tmp_path):
    import pytest

    big = ar.profile_model(_hf_dir(str(tmp_path), "large", DENSE_CFG))

    def never_run(*args):
        raise AssertionError("unavailable tier ran")

    with pytest.raises(RuntimeError, match="no spawnable engine"):
        ar.handoff_executor(big, _engines(()), never_run)({})
    with pytest.raises(ValueError, match="incompatible draft"):
        ar.handoff_executor(big, _engines(("mlx-lm",)), never_run, draft_path=_big_gguf(tmp_path))


# --------------------------------------------------------- plan emit ------

def test_emit_plan_monolith(tmp_path):
    d = _hf_dir(str(tmp_path), "big", DENSE_CFG)
    p = ar.profile_model(d)
    r = ar.Route(mode="monolith", engine="llamacpp")
    plan = ar.emit_plan(p, r, "t1")
    names = {c["name"] for c in plan["channels"]}
    assert names == {"drv2a", "b2drv"}
    assert len(plan["stages"]) == 1
    argv = plan["stages"][0]["argv"]
    assert "--first" in argv and "--last" in argv
    assert "0:64" in argv


def test_emit_plan_gpu_budget_refuses_unknown_context(tmp_path):
    d = _hf_dir(str(tmp_path), "big", DENSE_CFG)
    p = ar.profile_model(d)
    r = ar.Route(mode="monolith", engine="llamacpp")
    with pytest.raises(ValueError, match="gpu budgeting needs a context"):
        ar.emit_plan(p, r, "tg", gpu={"vram_bytes": 8 * 2**30})
    # gpu["n_ctx"] alone satisfies the requirement
    plan = ar.emit_plan(p, r, "tg2", gpu={"vram_bytes": 8 * 2**30,
                                          "n_ctx": 4096})
    assert any("--n-ctx" in s["argv"] for s in plan["stages"])


def test_emit_plan_specsplit(tmp_path, monkeypatch):
    monkeypatch.setenv("SPLICE_TEST_PARENT", "not-for-receipts")
    t = str(tmp_path)
    d = _hf_dir(t, "big", DENSE_CFG)
    dr = _hf_dir(t, "Qwen3-0.6B",
                 dict(DENSE_CFG, num_hidden_layers=28, hidden_size=1024,
                      num_attention_heads=16, intermediate_size=3072))
    p = ar.profile_model(d)
    r = ar.Route(mode="specsplit", engine="llamacpp",
                 draft_engine="llamacpp-cpu", draft_model=dr, spec_k=4)
    plan = ar.emit_plan(p, r, "t2", n_ctx=2048)
    for stage in plan["stages"]:
        argv = stage["argv"]
        assert argv.count("--n-ctx") == 1
        assert argv[argv.index("--n-ctx") + 1] == "2048"
    names = {c["name"] for c in plan["channels"]}
    assert names == {"drv2a", "b2drv", "d2w", "w2d"}
    assert len(plan["stages"]) == 2
    assert "0:28" in plan["stages"][1]["argv"]
    assert "not-for-receipts" not in json.dumps(plan)
    assert plan["stages"][1]["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert r.serve["drafter"] == "d2w:w2d"


def test_tier2_requires_live_door(tmp_path, monkeypatch, capsys):
    from layersplice import splice_cli
    model = tmp_path / "qwen.gguf"
    _mk_gguf(model)
    for key in ("SPLICE_CORE_BIN", "LS_LLAMACPP_BIN", "LS_LLAMA_SERVER_BIN"):
        monkeypatch.setenv(key, sys.executable)
    path = str(tmp_path / "advisory page")
    args = ["serve", "--model", str(model), "--dry-run", "--tier2-shm", path]
    assert splice_cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    cmd = result["door"]
    assert cmd[cmd.index("--tier2-shm") + 1] == path
    assert result["native_candidates"] == []


def test_hot_expert_admission(tmp_path, monkeypatch, capsys):
    from layersplice import splice_cli
    model = tmp_path / "mix.gguf"
    _mk_gguf(model, arch="qwen3moe", experts=128, topk=8)
    for key in ("SPLICE_CORE_BIN", "LS_LLAMACPP_CPU_BIN"):
        monkeypatch.setenv(key, sys.executable)
    args = ["serve", "--model", str(model), "--hot-experts", "4", "--dry-run"]
    assert splice_cli.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["native_candidates"] == []
    assert "--expert-heat" in out["plan"]["stages"][0]["argv"]
    assert out["door"][out["door"].index("--expert-heat") + 1] == "28:128:4"
    assert splice_cli.main(args + ["--n-ctx", "32"]) == 2
    _mk_gguf(model)
    assert splice_cli.main(args) == 2


def test_online_alternate_admission(tmp_path, monkeypatch, capsys):
    from layersplice import splice_cli
    model = tmp_path / "qwen.gguf"
    _mk_gguf(model, kv_heads=8)
    for key in ("SPLICE_CORE_BIN", "LS_LLAMACPP_BIN", "LS_LLAMACPP_CPU_BIN"):
        monkeypatch.setenv(key, sys.executable)
    args = ["serve", "--model", str(model), "--dry-run", "--metacontroller", "online",
            "--component-profile", "p.json", "--mc-state", "state.json",
            "--alt-target", "llamacpp-cpu"]
    assert splice_cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    cmd = result["door"]
    for flag, value in [("--metacontroller", "online"), ("--component-profile", "p.json"),
                        ("--mc-state", "state.json"), ("--alt-target", "alt_in:alt_out"),
                        ("--kv-host-arm", "1"), ("--n-ctx", "8192")]:
        assert cmd[cmd.index(flag) + 1] == value
    primary, alt = result["plan"]["stages"]
    assert alt["ready_file"] != primary["ready_file"]
    assert alt["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert {"alt_in", "alt_out", "--first", "--last", str(model)} <= set(alt["argv"])
    assert [c["shape"] for c in result["plan"]["channels"]] == [[1, 8192], [1, 1, 151936]] * 2
    assert result["door_env"] == {"SPLICE_SPECHASH_PRIMARY": "0x68887bb7c9754469",
                                  "SPLICE_SPECHASH_ALT": "0x68887bb7c9754469"}
    assert splice_cli.main(args + ["--budget-gb", "0.00000001"]) != 0
    assert splice_cli.main(args + ["--mc-state", str(model)]) != 0
    monkeypatch.setenv("LS_LLAMACPP_CPU_BIN", str(tmp_path / "missing"))
    assert splice_cli.main(args) != 0
    monkeypatch.setenv("LS_LLAMACPP_CPU_BIN", sys.executable)
    _mk_gguf(model, hidden=0)
    assert splice_cli.main(args) != 0
    _mk_gguf(model, arch="unknown")
    assert splice_cli.main(args) != 0


def test_emit_plan_split(tmp_path):
    d = _hf_dir(str(tmp_path), "big", DENSE_CFG)
    p = ar.profile_model(d)
    r = ar.Route(mode="split", engine="llamacpp", cut=32)
    plan = ar.emit_plan(p, r, "t3", n_ctx=512)
    shapes = {c["name"]: c["shape"] for c in plan["channels"]}
    # The door sends the whole prompt in one record, including across the cut.
    assert shapes["a2b"] == [1, shapes["drv2a"][1], p.hidden]
    assert len(plan["stages"]) == 2
    assert "--first" in plan["stages"][0]["argv"]
    assert "--last" in plan["stages"][1]["argv"]


def test_alternate_gguf_families(tmp_path, monkeypatch, capsys):
    from layersplice import splice_cli
    model = tmp_path / 'alt.gguf'
    for key in ('SPLICE_CORE_BIN', 'LS_LLAMACPP_BIN', 'LS_LLAMACPP_CPU_BIN'):
        monkeypatch.setenv(key, sys.executable)
    for arch in ('qwen3moe', 'mistral3', 'minimax-m2', 'qwen35moe', 'glm4moe', 'kimi-linear'):
        _mk_gguf(model, arch=arch)
        assert splice_cli.main(['serve', '--dry-run', '--model', str(model),
                                '--metacontroller', 'online', '--alt-target', 'llamacpp-cpu']) == 0
        env = json.loads(capsys.readouterr().out)['door_env']
        assert env['SPLICE_SPECHASH_PRIMARY'] == env['SPLICE_SPECHASH_ALT']
        assert (int(env['SPLICE_SPECHASH_ALT'], 16) == 0) == (arch in {'qwen35moe', 'glm4moe', 'kimi-linear'})


def test_alternate_env_rejects_nonfinite_rope_theta(tmp_path):
    """A NaN or +inf rope.freq_base must not reach the descriptor hash — the
    subprocess path refused to serialize it."""
    from layersplice import splice_cli
    model = tmp_path / 'nonfinite.gguf'
    _mk_gguf(model, arch='qwen3')
    for bad in (float('nan'), float('inf')):
        p = ar.profile_model(str(model))
        p.rope_theta = bad
        try:
            splice_cli.alternate_env(p, ar.decide(p, _engines()), True)
        except ValueError as exc:
            assert 'cannot verify' in str(exc)
        else:
            raise AssertionError(f'alternate_env accepted rope_theta={bad}')


def test_inprocess_spec_hash_matches_xkv_swapgate(tmp_path):
    """The in-process spec hash is byte-equal to the xkv.swapgate subprocess
    output (the call it replaced) for every RoPE style, and matches the
    commit-pinned golden. xkv-bridge ships beside layer-splice in the repo,
    so the live check is skipped, not faked, on trees without it."""
    import os
    import subprocess
    from layersplice import splice_cli
    bridge = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "xkv-bridge")
    golden = {"qwen3": "0x68887bb7c9754469"}  # commit-pinned vector
    for arch, style, kw in (
            ("qwen3", "split_half", dict(n_layers=64, n_kv=8, head_dim=128,
                                         head_dim_v=128, rope_theta=1000000.0)),
            ("llama", "interleaved", dict(n_layers=32, n_kv=8, head_dim=128,
                                          head_dim_v=128, rope_theta=500000.0)),
            ("gemma3", "split_half", dict(n_layers=48, n_kv=4, head_dim=256,
                                          head_dim_v=256, rope_theta=10000.0))):
        desc = dict(version=1, model_id=f"{arch}-t", n_layer=kw["n_layers"],
                    n_head_kv=kw["n_kv"], head_dim=kw["head_dim"],
                    head_dim_v=kw["head_dim_v"], rope_style=style,
                    rope_theta=kw["rope_theta"], n_tokens=0, pos0=0,
                    k={"encoding": "f16"}, v={"encoding": "f16"})
        got = splice_cli._xkv_spec_hash(desc)
        if arch in golden:
            assert got == golden[arch]
        if os.path.isdir(os.path.join(bridge, "xkv")):
            out = subprocess.check_output(
                [sys.executable, "-m", "xkv.swapgate", "hash"], cwd=bridge,
                input=json.dumps(desc, allow_nan=False), text=True).strip()
            assert got == out, f"{arch}: in-process {got} != swapgate {out}"


def test_public_dense_draft_override_actually_starts_a_drafter(tmp_path, monkeypatch, capsys):
    from layersplice import splice_cli
    monkeypatch.delenv("LS_CUDA_VERIFY", raising=False)
    target, draft = tmp_path / "4b.gguf", tmp_path / "draft.gguf"
    tokens = [("tokenizer.ggml.tokens", 9, (b"a", b"b", b"c"))]
    _mk_gguf(target, n_layers=36, hidden=2560, heads=32, inter=9728, vocab=3, extra=tokens)
    _mk_gguf(draft, hidden=1024, inter=3072, vocab=3, extra=tokens)
    for key in ("SPLICE_CORE_BIN", "LS_LLAMACPP_BIN", "LS_LLAMACPP_CPU_BIN"):
        monkeypatch.setenv(key, sys.executable)
    argv = ["serve", "--model", str(target), "--draft", str(draft), "--dry-run"]
    assert splice_cli.main(argv) == 0
    assert len(json.loads(capsys.readouterr().out)["plan"]["stages"]) == 1
    assert splice_cli.main([*argv, "--spec-k", "3"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["plan"]["stages"][1]["model"] == str(draft)
    assert out["door"][out["door"].index("--spec-k") + 1] == "3"
    assert "--meta-max-k" not in out["door"]
    assert "--shared-gpu" not in out["door"]
    monkeypatch.setenv("LS_LLAMACPP_CPU_BIN", str(tmp_path / "unavailable"))
    assert splice_cli.main([*argv, "--spec-k", "2", "--meta-max-k", "3", "--metacontroller", "online"]) == 0
    door = json.loads(capsys.readouterr().out)["door"]
    assert door[door.index("--meta-max-k") + 1] == "3"
    assert door[door.index("--spec-k") + 1] == "2"
    assert "--shared-gpu" in door
    monkeypatch.setenv("LS_CUDA_VERIFY", "0")
    assert splice_cli.main([*argv, "--spec-k", "3"]) == 0
    assert "--shared-gpu" not in json.loads(capsys.readouterr().out)["door"]
    monkeypatch.setenv("LS_CUDA_VERIFY", "1")
    assert splice_cli.main([*argv, "--spec-k", "3"]) == 0
    assert "--shared-gpu" in json.loads(capsys.readouterr().out)["door"]
    _mk_gguf(draft, vocab=4000)
    assert splice_cli.main([*argv, "--spec-k", "3"]) == 2
    assert "incompatible draft" in capsys.readouterr().err


def test_inkling_loop_uses_expanded_cache_slots_without_counting_weights_twice(tmp_path):
    model = tmp_path / "loop.gguf"
    _mk_gguf(model, "inkling2_loop", 24, 2304, 201024, 128, 8, [24]*24, [8]*24,
             extra=[("inkling2_loop.loop.start", 4, 6), ("inkling2_loop.loop.end", 4, 18),
                    ("inkling2_loop.loop.count", 4, 3), ("inkling2_loop.vocab_size_unpadded", 4, 200058)])
    p = ar.profile_model(str(model))
    assert p.n_layers == 48 and p.n_kv == 8
    assert p.vocab == 200058
    from layersplice import splice_cli
    assert splice_cli.alternate_env(p, ar.decide(p, _engines()), True)["SPLICE_SPECHASH_ALT"] == "0"
    plan = ar.emit_plan(p, ar.decide(p, _engines()), "inkling")
    assert "0:48" in plan["stages"][0]["argv"]
    assert plan["channels"][1]["shape"][-1] == 200058
    _mk_gguf(model, "inkling2", 24, 2304, 201024, 128, 8, 24, 8,
             extra=[("inkling2.vocab_size_unpadded", 4, 200058)])
    assert ar.profile_model(str(model)).params_total == p.params_total


def test_public_qwen4_moe_explicit_spec_and_exact_token_map(tmp_path, monkeypatch, capsys):
    from layersplice import splice_cli
    target, draft = tmp_path / "target.gguf", tmp_path / "draft.gguf"
    for key in ("SPLICE_CORE_BIN", "LS_LLAMACPP_BIN", "LS_LLAMACPP_CPU_BIN"):
        monkeypatch.setenv(key, sys.executable)

    def model(path, tokens=(b"a", b"\xff", b"bc"), eos=2):
        _mk_gguf(path, "qwen4exp", vocab=3, experts=128, topk=8,
                 extra=[("tokenizer.ggml.tokens", 9, tokens), ("tokenizer.ggml.eos_token_id", 4, eos)])

    monkeypatch.setenv("LS_LLAMA_SERVER_BIN", sys.executable)
    model(target)
    model(draft)
    argv = ["serve", "--model", str(target), "--draft", str(draft), "--dry-run"]
    assert splice_cli.main(argv) == 0
    assert len(json.loads(capsys.readouterr().out)["plan"]["stages"]) == 1
    argv.extend(["--spec-k", "3"])
    assert splice_cli.main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["plan"]["stages"][1]["model"] == str(draft)
    assert "--drafter" in result["door"]
    for tokens, eos in [([b"a", b"\xfe", b"bc"], 2), ([b"a", b"\xff", b"bc"], 1),
                        ([b"bc", b"\xff", b"a"], 2)]:
        model(draft, tokens, eos)
        assert splice_cli.main(argv) == 2
        assert "incompatible draft" in capsys.readouterr().err
    _mk_gguf(draft, "qwen4exp", vocab=3)
    assert splice_cli.main(argv) == 2
    _mk_gguf(target, "qwen4exp", n_layers=41, experts=128, topk=8,
             extra=[("qwen4exp.nextn_predict_layers", 4, 1)])
    capsys.readouterr()
    assert splice_cli.main(["serve", "--model", str(target), "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "0:40" in out["plan"]["stages"][0]["argv"]
    # Its recurrent layers rule out llama-server speculation, embedded MTP head included.
    assert out["native_candidates"] and not any("--spec-type" in cmd for cmd in out["native_candidates"])


def test_recurrent_models_are_told_apart_from_dense_ones(tmp_path):
    def profile(name, arch, extra=()):
        _mk_gguf(tmp_path / name, arch, n_layers=8, extra=extra)
        return ar.profile_model(str(tmp_path / name))

    assert not profile("dense.gguf", "qwen3").is_recurrent
    assert profile("default-interval.gguf", "qwen4exp").is_recurrent
    assert profile("interval.gguf", "qwen35", [("qwen35.full_attention_interval", 4, 4)]).is_recurrent
    # These families ship no mask or interval. Only the state they size gives them away.
    for arch, key in (("nemotron_h", "ssm.state_size"), ("falcon-h1", "ssm.state_size"), ("mamba", "ssm.state_size"),
                      ("rwkv7", "wkv.head_size"), ("lfm2", "shortconv.l_cache")):
        assert profile(f"{arch}.gguf", arch, [(f"{arch}.{key}", 4, 16)]).is_recurrent, arch
    assert ar.ModelProfile(path="", fmt="gguf", n_layers=8, attention_layers=2, recurrent_layers=6).is_recurrent
    assert ar.ModelProfile(path="", fmt="hf", n_layers=8, recurrent_layers=8).is_recurrent
    # Sliding-window layers are still K/V caches, and a looped trunk counts its passes as layers.
    assert not ar.ModelProfile(path="", fmt="gguf", n_layers=8, attention_layers=2, sliding_layers=6).is_recurrent
    assert not ar.ModelProfile(path="", fmt="gguf", n_layers=12, attention_layers=8, loop_start=0, loop_end=4,
                               loop_count=2).is_recurrent


@pytest.mark.parametrize("mask, recurrent", [
    ([True, True, True, False] * 2, True),
    ([True] * 8, True),  # no K/V layer left to compare with the layer count
    ([True, True, True, False], True),  # shorter than the trunk, so it gives no layer count
    ([False] * 8, False),
    ([False] * 8 + [True], False),  # only the NextN block behind the trunk
    (True, True),  # llama.cpp saves a mask that is the same for every layer as one bool
    (False, False),
])
def test_a_layer_mask_with_a_recurrent_layer_rules_out_native_speculation(tmp_path, mask, recurrent):
    """Read as dense, such a model is served with unchecked llama-server speculation at 240K tokens."""
    _mk_gguf(tmp_path / "m.gguf", "qwen35", n_layers=8, extra=[("qwen35.attention.recurrent_layers", 7, mask)])
    assert ar.profile_model(str(tmp_path / "m.gguf")).is_recurrent == recurrent


@pytest.mark.parametrize("mask, recurrent", [
    ([False] * 8 + [True], False),  # the NextN block is behind the trunk, however often the loop runs
    ([False] * 7 + [True, False], True),
])
def test_a_looped_trunk_ends_where_its_physical_layers_do(tmp_path, mask, recurrent):
    """n_layers counts the passes of a loop. The mask does not, so cutting it there took in the NextN block."""
    _mk_gguf(tmp_path / "m.gguf", "qwen35", n_layers=9, extra=[
        ("qwen35.nextn_predict_layers", 4, 1), ("qwen35.loop.start", 4, 2), ("qwen35.loop.end", 4, 4),
        ("qwen35.loop.count", 4, 2), ("qwen35.attention.recurrent_layers", 7, mask)])
    p = ar.profile_model(str(tmp_path / "m.gguf"))
    assert (p.n_layers, p.physical_layers, p.is_recurrent) == (10, 8, recurrent)


def test_one_bool_for_every_layer_overrides_the_default_interval(tmp_path):
    """As in llama.cpp, where the interval is read only if there is no mask."""
    def profile(mask):
        _mk_gguf(tmp_path / "m.gguf", "qwen4exp", n_layers=8, extra=[("qwen4exp.attention.recurrent_layers", 7, mask)])
        return ar.profile_model(str(tmp_path / "m.gguf"))
    assert (profile(False).attention_layers, profile(False).is_recurrent) == (8, False)
    assert (profile(True).attention_layers, profile(True).is_recurrent) == (0, True)


def test_minimax_01_is_recurrent_without_saying_so(tmp_path):
    """llama.cpp's converter writes no mask, no interval and no state size for it."""
    _mk_gguf(tmp_path / "m.gguf", "minimax-01", n_layers=80)
    p = ar.profile_model(str(tmp_path / "m.gguf"))
    assert (p.attention_layers, p.is_recurrent) == (10, True)


def test_public_gguf_plan_includes_native_spec_controls(tmp_path, monkeypatch, capsys):
    from layersplice import splice_cli
    model, draft = tmp_path / 'target.gguf', tmp_path / 'draft.gguf'
    tokens = [("tokenizer.ggml.tokens", 9, (b"a", b"b", b"c"))]
    _mk_gguf(model, n_layers=64, hidden=5120, heads=40, inter=25600, vocab=3, extra=tokens)
    _mk_gguf(draft, vocab=3, extra=tokens)
    for key in ('SPLICE_CORE_BIN', 'LS_LLAMACPP_BIN', 'LS_LLAMA_SERVER_BIN'):
        monkeypatch.setenv(key, sys.executable)
    assert splice_cli.main(['serve', '--model', str(model), '--dry-run']) == 0
    plans = json.loads(capsys.readouterr().out)['native_candidates']
    assert '--spec-type' not in plans[0]
    variants = {c[c.index('--spec-type') + 1]: c for c in plans if '--spec-type' in c}
    assert 'ngram-simple' in variants
    simple = variants['draft-simple']
    assert simple[simple.index('--model-draft') + 1] == str(draft)


# ------------------------------------------------- spawnable gating ------

def test_gguf_route_never_picks_an_mlx_worker(tmp_path):
    f = str(tmp_path / "qwen.gguf")
    _mk_gguf(f)
    p = ar.profile_model(f)
    r = ar.decide(p, _engines(ok=("llamacpp", "mlx-lm", "omarchy-mlx",
                                  "phosphene")))
    assert r.engine == "llamacpp"
    for eng in ("mlx-lm", "omarchy-mlx", "phosphene"):
        assert any(eng + " skipped" in x for x in r.reasons), eng
    r = ar.decide(p, _engines(ok=("mlx-lm",)))
    assert any("mlx-lm skipped" in x for x in r.reasons)
    assert "no spawnable engines" in r.reasons[-1]


def test_mlx_worker_probe_uses_the_spec_interpreter(tmp_path, monkeypatch):
    """Off macOS a py-worker that needs mlx is spawnable only when the spec's
    interpreter imports it — a spawn must not die on ImportError."""
    monkeypatch.setattr(sys, "platform", "linux")
    bad = tmp_path / "py-no-mlx"
    bad.write_text("#!/bin/sh\nexit 1\n")
    bad.chmod(0o755)
    good = tmp_path / "py-mlx"
    good.write_text("#!/bin/sh\nexit 0\n")
    good.chmod(0o755)
    for eng in ("omarchy-mlx", "mlx-lm", "omlx", "phosphene"):
        env = f"LS_{eng.upper().replace('-', '_')}_PY"
        monkeypatch.setenv(env, str(bad))
        assert not ar.probe_engines()[eng]["spawnable"], eng
        monkeypatch.setenv(env, str(good))
        assert ar.probe_engines()[eng]["spawnable"], eng
        monkeypatch.delenv(env)
    # macOS keeps the cheap existence check — mlx exists there natively
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("LS_MLX_LM_PY", str(bad))
    assert ar.probe_engines()["mlx-lm"]["spawnable"]


# ------------------------------------------------- looped-MoE (WB #233) ----

def _mk_looped(path, arch="inkling2_loop", n_layers=24, start=6, end=18, count=3,
               experts=128, topk=8, **kw):
    _mk_gguf(path, arch, n_layers, 2304, 201024, experts, topk,
             [24] * n_layers, [8] * n_layers,
             extra=[(f"{arch}.loop.start", 4, start),
                    (f"{arch}.loop.end", 4, end),
                    (f"{arch}.loop.count", 4, count),
                    (f"{arch}.vocab_size_unpadded", 4, 200058)], **kw)
    return path


def test_looped_profile_exposes_geometry_and_working_set(tmp_path):
    p = ar.profile_model(str(_mk_looped(tmp_path / "i.gguf")))
    assert p.is_looped and (p.loop_start, p.loop_end, p.loop_count) == (6, 18, 3)
    assert p.n_layers == 48 and p.physical_layers == 24
    assert p.loop_span == (6, 42)
    # ~1.75x8 unique experts/layer/token across the three passes
    assert ar.expert_working_set(p) == 14
    # plain MoE budgets top_k exactly; dense budgets nothing
    m, d = tmp_path / "m.gguf", tmp_path / "d.gguf"
    _mk_gguf(m, arch="qwen3moe", experts=128, topk=8)
    _mk_gguf(d, arch="qwen3")
    q = ar.profile_model(str(m))
    assert not q.is_looped and ar.expert_working_set(q) == 8
    assert ar.expert_working_set(ar.profile_model(str(d))) == 0
    # working set never exceeds the bank
    s = ar.profile_model(str(_mk_looped(tmp_path / "s.gguf", experts=4, topk=4)))
    assert ar.expert_working_set(s) == 4


def test_loop_keys_on_any_arch_make_it_looped(tmp_path):
    # GLM-5.4-style: a non-inkling arch shipping the same loop.* keys
    p = ar.profile_model(str(_mk_looped(tmp_path / "g.gguf", arch="qwen3moe",
                                        n_layers=12, start=4, end=10, count=2)))
    assert p.is_looped and p.loop_span == (4, 16) and p.n_layers == 18


def test_legal_split_cut_stays_outside_the_loop_span(tmp_path):
    p = ar.profile_model(str(_mk_looped(tmp_path / "i.gguf")))
    # want=24 sits mid-block: every interior cut strands some physical
    # layer's passes; the only legal cuts are <=6 or >=42
    assert ar.legal_split_cut(p, 24) == 6
    assert ar.legal_split_cut(p, 40) == 42
    m = tmp_path / "m.gguf"
    _mk_gguf(m, arch="qwen3moe")
    q = ar.profile_model(str(m))
    assert ar.legal_split_cut(q, 14) == 14  # non-looped: unchanged


def test_legal_split_cut_passes_through_a_cut_that_is_already_legal(tmp_path):
    p = ar.profile_model(str(_mk_looped(tmp_path / "i.gguf")))
    lo, hi = p.loop_span  # (6, 42) of 48 expanded layers
    assert ar.legal_split_cut(p, lo) == lo
    assert ar.legal_split_cut(p, hi) == hi
    assert ar.legal_split_cut(p, 3) == 3
    assert ar.legal_split_cut(p, p.n_layers - 1) == p.n_layers - 1


def test_legal_split_cut_refuses_a_fully_looped_model():
    # synthetic profile whose loop_span is the whole expanded model: no
    # interior cut exists, so a snap has no candidate to land on
    p = ar.ModelProfile(path="x", fmt="gguf", model_type="inkling2_loop",
                        n_layers=24, loop_start=0, loop_end=8, loop_count=3)
    assert p.is_looped and p.loop_span == (0, p.n_layers)
    try:
        ar.legal_split_cut(p, 12)
        raise AssertionError("expected a refusal, got a cut")
    except ValueError as error:
        assert "no interior cut" in str(error)


def test_decide_split_snapps_cut_to_the_block_boundary(tmp_path):
    model = _mk_looped(tmp_path / "i.gguf")
    with open(model, "ab") as f:  # pad so size_bytes clears the tiny budget
        f.write(b"\0" * (2 * 1024 * 1024))
    p = ar.profile_model(str(model))
    r = ar.decide(p, _engines(), budget_gb=0.001)  # weights >> budget -> split
    assert r.mode == "split" and r.cut == 6
    assert any("one node" in why for why in r.reasons)
    plan = ar.emit_plan(p, r, "loop")
    ranges = [st["argv"][st["argv"].index("--layers") + 1]
              for st in plan["stages"]]
    assert ranges == ["0:6", "6:48"]


def test_hot_experts_clamps_to_the_looped_working_set(tmp_path, monkeypatch, capsys):
    from layersplice import splice_cli
    model = tmp_path / "loop.gguf"
    _mk_looped(model)
    for key in ("SPLICE_CORE_BIN", "LS_LLAMACPP_CPU_BIN"):
        monkeypatch.setenv(key, sys.executable)
    args = ["serve", "--model", str(model), "--hot-experts", "8", "--dry-run"]
    assert splice_cli.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    # 8 < ceil(1.75*8)=14 unique experts/layer/token over 3 passes -> clamped
    assert out["door"][out["door"].index("--expert-heat") + 1] == "48:128:14"
    args[args.index("8")] = "14"
    assert splice_cli.main(args) == 0  # at the working set: no clamp


@pytest.mark.parametrize("number", ["Infinity", "-Infinity", "NaN", "1e400"])
def test_a_non_finite_config_number_is_refused(tmp_path, number):
    """Python's json reads Infinity/NaN literals and overflows 1e400 to inf;
    int(inf) then raised OverflowError — outside every caller's except."""
    d = _hf_dir(str(tmp_path), "nonfinite", DENSE_CFG)
    path = os.path.join(d, "config.json")
    with open(path) as f:
        text = f.read().replace('"hidden_size": 5120', f'"hidden_size": {number}')
    assert number in text
    with open(path, "w") as f:
        f.write(text)
    with pytest.raises(ValueError):
        ar.profile_model(d)


def test_a_non_finite_gguf_scalar_is_refused(tmp_path):
    """A GGUF f64 field carrying inf must refuse as ValueError at the metadata
    seam — not escape int() as OverflowError past every caller's except."""
    path = tmp_path / "nonfinite.gguf"
    key = "qwen3.block_count"
    body = struct.pack("<IIQQ", 0x46554747, 3, 0, 1)
    body += struct.pack("<Q", len(key)) + key.encode()
    body += struct.pack("<I", 12) + struct.pack("<d", float("inf"))
    path.write_bytes(body)
    with pytest.raises(ValueError):
        ar.profile_model(str(path))


def test_a_non_finite_gguf_array_element_is_refused(tmp_path):
    path = tmp_path / "nonfinite.gguf"
    key = "qwen3.attention.head_count"
    body = struct.pack("<IIQQ", 0x46554747, 3, 0, 1)
    body += struct.pack("<Q", len(key)) + key.encode()
    body += struct.pack("<I", 9) + struct.pack("<IQ", 6, 4)
    body += struct.pack("<4f", 16.0, 16.0, float("inf"), 16.0)
    path.write_bytes(body)
    with pytest.raises(ValueError):
        ar.profile_model(str(path))
