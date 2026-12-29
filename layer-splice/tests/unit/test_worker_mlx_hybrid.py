"""Exercise the MLX worker's hybrid forwards without MLX or model weights."""

import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from layersplice import mailbox, worker_mlx


class KVCache:
    def __init__(self):
        self.offset = 0

    def is_trimmable(self):
        return True

    def trim(self, n):
        self.offset = max(0, self.offset - n)


class ArraysCache:
    def __init__(self):
        self.cache = [0]
        self.left_padding = self.lengths = None

    def is_trimmable(self):
        return False

    def make_mask(self, length):
        return ("ssm", self.cache[0], length)


class FullLayer:
    def input_layernorm(self, h):
        return h

    post_attention_layernorm = input_layernorm

    def self_attn(self, h, mask, cache):
        assert isinstance(cache, KVCache)
        assert mask == ("causal", cache.offset, h.shape[1])
        cache.offset += h.shape[1]
        return h

    def mlp(self, h):
        return h

    def __call__(self, h, mask, cache):
        h = h + self.self_attn(self.input_layernorm(h), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class LinearLayer:
    def __init__(self, mixer_name, *, marked):
        if marked:
            self.is_linear = True
        setattr(self, mixer_name, self.mix)

    input_layernorm = FullLayer.input_layernorm
    post_attention_layernorm = FullLayer.post_attention_layernorm
    mlp = FullLayer.mlp

    def mix(self, h, mask, cache):
        assert isinstance(cache, ArraysCache)
        assert mask == ("ssm", cache.cache[0], h.shape[1])
        prior = cache.cache[0]
        cache.cache[0] += h.shape[1]
        return 2 * h + prior

    def __call__(self, h, mask, cache):
        h = h + self.mix(self.input_layernorm(h), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class CacheList(tuple):
    def is_trimmable(self):
        return True

    def trim(self, n):
        for cache in self:
            cache.trim(n)


class Qwen4Layer:
    def __init__(self, linear, mixer_name="linear_attn"):
        self.layer_type = "linear_attention" if linear else "full_attention"
        self.ple = self.lookup if linear else None
        if linear:
            setattr(self, mixer_name, self.mix)
        else:
            self.self_attn = self.full_attention

    mix = LinearLayer.mix

    def lookup(self, h, ids, cache, *, mask):
        assert mask == cache.make_mask(h.shape[1])
        assert ids.shape == h.shape[:2]
        return ids[..., None]

    def full_attention(self, x, mask, cache):
        assert isinstance(cache, CacheList) and len(cache) == 2
        return FullLayer().self_attn(x, mask, cache[0])

    def attn_hyper_connection(self, h):
        assert h.shape[-1] == 2
        return h[..., :1], np.broadcast_to([1, 2], h.shape)

    mlp_hyper_connection = attn_hyper_connection
    mlp = FullLayer.mlp

    def __call__(self, h, *, mask, conv_mask, cache, ids):
        assert h.shape[-1] == 2
        if self.ple:
            h = h + self.ple(h, ids, cache, mask=conv_mask)
            x = self.mix(h[..., :1], conv_mask, cache)
        else:
            x = self.self_attn(h[..., :1], mask, cache)
        h = h + x * [1, 2]
        return h + h[..., :1] * [1, 2]


@pytest.fixture
def run_worker(monkeypatch):
    def run(*, parts="all", span="0:2", mixer_name="linear_attn", marked=True,
            hop=False, moe=False, has_ssm_helper=True, controls=(), extra_args=(), qwen4=False, first_stage=True):
        full = FullLayer()
        if marked:
            full.is_linear = False
        rec = LinearLayer(mixer_name, marked=marked)
        if moe:
            def mlp(h):
                return h

            mlp.switch_mlp = object()
            rec.mlp = mlp
        if qwen4:
            full, rec = Qwen4Layer(False), Qwen4Layer(True, mixer_name)
        layers = [full, rec]
        lo, hi = (int(n) for n in span.split(":"))

        lm, models, cache, base = (ModuleType(name) for name in (
            "mlx_lm", "mlx_lm.models", "mlx_lm.models.cache", "mlx_lm.models.base"))
        lm.models, models.cache, models.base = models, cache, base
        model = SimpleNamespace(model=SimpleNamespace(
            layers=layers, embed_tokens=lambda ids: np.asarray(ids, dtype=np.float32)[..., None]))
        lm.load = lambda _: (model, SimpleNamespace(eos_token_ids={0}))
        cache.KVCache = KVCache
        cache.make_prompt_cache = lambda _: [ArraysCache() if layer is rec else KVCache() for layer in layers]
        if qwen4:
            model.model.hc = 2
            model.model.hyper_connection_mixer = lambda h: h.sum(axis=-1, keepdims=True)
            model.lm_head = lambda h: -np.abs(np.arange(512) - h)
            cache.make_prompt_cache = lambda _: [CacheList((KVCache(), KVCache())), ArraysCache()]
        base.create_attention_mask = lambda h, c: ("causal", c.offset, h.shape[1])
        if has_ssm_helper:
            base.create_ssm_mask = lambda h, c: c.make_mask(h.shape[1])
        for module in (lm, models, cache, base):
            monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(worker_mlx, "mx", SimpleNamespace(
            array=np.array, eval=lambda *_: None, float32=np.float32, stack=np.stack, tile=np.tile, argmax=np.argmax))

        def reader(dtype, *records):
            frames = iter((arr.tobytes(), arr.shape, flags, bool(flags & worker_mlx.END_OF_SESSION))
                          for arr, flags in records)
            return SimpleNamespace(info=SimpleNamespace(dtype=dtype), recv_frame=lambda _: next(frames))

        first, followup = np.array([[1, 2]], dtype=np.uint32), np.array([[3]], dtype=np.uint32)
        readers = {"in": reader(4, (first, 0), *controls, (followup, worker_mlx.END_OF_SESSION))}
        if hop:
            assert hi - lo == 2
            sibling = np.array([[[10], [20], [30]]], dtype=np.float32)
            if qwen4:
                sibling = np.tile(sibling, (1, 1, 2))
            readers["hop"] = reader(3, (sibling[:, :2], 0), (sibling[:, 2:], 0))
        outputs = []

        def send_frame(data, shape, flags):
            if not flags & (worker_mlx.COMMIT | worker_mlx.RESET):
                dtype = np.uint32 if "--last" in extra_args else np.float32
                outputs.append(np.frombuffer(data, dtype).reshape(shape))

        monkeypatch.setattr(mailbox.ChannelReader, "open", lambda _s, name, **_: readers[name])
        monkeypatch.setattr(mailbox.ChannelWriter, "attach", lambda *_a, **_kw: SimpleNamespace(send_frame=send_frame))
        argv = ["worker_mlx", "--model", "toy", "--layers", span, "--parts", parts,
                "--session", "test", "--chan-in", "in", "--chan-out", "out"]
        if first_stage:
            argv.append("--first")
        if hop:
            argv += ["--hop", "--chan-hop-in", "hop"]
        monkeypatch.setattr(sys, "argv", argv + list(extra_args))
        worker_mlx.main()
        return [out.flatten().tolist() for out in outputs]

    return run


@pytest.mark.parametrize(("parts", "expected"), [
    ("all", [[24, 48], [76]]),
    ("attn", [[6, 12], [20]]),
    ("mlp", [[4, 8], [12]]),
])
@pytest.mark.parametrize(("mixer_name", "marked"), [
    ("linear_attn", True), ("linear_attn", False), ("gated_delta_net", False),
])
def test_hybrid_parts_dispatch_to_the_right_mixer_and_cache(run_worker, parts, expected, mixer_name, marked):
    assert run_worker(parts=parts, mixer_name=mixer_name, marked=marked) == expected


@pytest.mark.parametrize(("span", "expected"), [("0:1", [[2, 4], [6]]), ("1:2", [[3, 6], [11]])])
def test_attention_on_one_layer_of_a_hybrid_model(run_worker, span, expected):
    assert run_worker(parts="attn", span=span) == expected


def test_native_linear_layer_without_a_split_mixer_still_works(run_worker):
    assert run_worker(mixer_name="mix") == [[24, 48], [76]]
    with pytest.raises(RuntimeError, match="split linear attention requires linear_attn or gated_delta_net"):
        run_worker(parts="attn", mixer_name="mix")


def test_recurrent_mask_can_come_from_the_cache(run_worker):
    assert run_worker(parts="attn", has_ssm_helper=False) == [[6, 12], [20]]


def test_hybrid_moe_attention_emits_per_layer_residuals(run_worker):
    assert run_worker(parts="attn", moe=True) == [[6, 12], [2, 4, 6, 12], [20], [6, 20]]


def test_hybrid_attention_hop_rolls_back_recurrent_state(run_worker):
    trim = np.array([2], dtype=np.uint32)
    assert run_worker(parts="attn", hop=True, controls=[(trim, worker_mlx.COMMIT)]) == [[2, 4], [30, 60], [6], [90]]


@pytest.mark.parametrize(("parts", "expected"), [
    ("all", [[30, 58, 60, 116], [94, 182]]),
    ("attn", [[9, 16, 18, 32], [29, 52]]),
    ("mlp", [[4, 7, 8, 14], [12, 21]]),
])
def test_qwen4_keyword_layers_and_split_streams(run_worker, parts, expected):
    assert run_worker(qwen4=True, parts=parts) == expected


@pytest.mark.parametrize("mixer_name", ["linear_attn", "gated_delta_net"])
def test_qwen4_attention_hop_keeps_ids_for_ple(run_worker, mixer_name):
    assert run_worker(qwen4=True, mixer_name=mixer_name, parts="attn", hop=True) == [
        [2, 3, 4, 6], [33, 55, 66, 110], [6, 9], [101, 169]]


def test_qwen4_ple_refuses_hidden_only_input(run_worker, capsys):
    with pytest.raises(SystemExit):
        run_worker(qwen4=True, first_stage=False)
    assert "hidden-only frames lack token IDs" in capsys.readouterr().err


def test_qwen4_full_only_uses_paired_cache_and_final_mixer(run_worker):
    assert run_worker(qwen4=True, span="0:1", extra_args=["--last"]) == [[22], [33]]


@pytest.mark.parametrize("mixer_name", ["linear_attn", "mix"])
def test_qwen4_monolith_uses_token_ids_and_both_cache_masks(run_worker, mixer_name):
    assert run_worker(qwen4=True, mixer_name=mixer_name, extra_args=["--last"]) == [[176], [276]]


def test_qwen4_native_only_linear_layer_refuses_split_attention(run_worker):
    with pytest.raises(RuntimeError, match="split linear attention requires linear_attn or gated_delta_net"):
        run_worker(qwen4=True, mixer_name="mix", parts="attn")


@pytest.mark.parametrize("qwen4", [False, True])
def test_capabilities_do_not_offer_kv_only_handoff(run_worker, capsys, qwen4):
    run_worker(qwen4=qwen4, extra_args=["--capabilities"])
    out = capsys.readouterr().out
    cuts = json.loads(out)["cut_points"]
    assert not cuts.get("kv_export") and not cuts.get("kv_import")
    assert "recurrent" in cuts["attn"]["owns"]


@pytest.mark.parametrize("channel", ["--chan-kv", "--chan-kv-in"])
def test_recurrent_cache_cannot_use_a_kv_only_channel(run_worker, capsys, channel):
    with pytest.raises(SystemExit) as error:
        run_worker(extra_args=[channel, "kv"])
    assert error.value.code == 2
    assert "KV-only handoff cannot carry recurrent state" in capsys.readouterr().err
