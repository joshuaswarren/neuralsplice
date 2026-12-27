"""Exercise the MLX worker's hybrid forwards without MLX or model weights."""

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


@pytest.fixture
def run_worker(monkeypatch):
    def run(*, parts="all", span="0:2", mixer_name="linear_attn", marked=True,
            hop=False, moe=False, has_ssm_helper=True, controls=(), extra_args=()):
        full = FullLayer()
        if marked:
            full.is_linear = False
        rec = LinearLayer(mixer_name, marked=marked)
        if moe:
            def mlp(h):
                return h

            mlp.switch_mlp = object()
            rec.mlp = mlp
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
        base.create_attention_mask = lambda h, c: ("causal", c.offset, h.shape[1])
        if has_ssm_helper:
            base.create_ssm_mask = lambda h, c: c.make_mask(h.shape[1])
        for module in (lm, models, cache, base):
            monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(worker_mlx, "mx", SimpleNamespace(
            array=np.array, eval=lambda *_: None, float32=np.float32, stack=np.stack))

        def reader(dtype, *records):
            frames = iter((arr.tobytes(), arr.shape, flags, bool(flags & worker_mlx.END_OF_SESSION))
                          for arr, flags in records)
            return SimpleNamespace(info=SimpleNamespace(dtype=dtype), recv_frame=lambda _: next(frames))

        first, followup = np.array([[1, 2]], dtype=np.uint32), np.array([[3]], dtype=np.uint32)
        readers = {"in": reader(4, (first, 0), *controls, (followup, worker_mlx.END_OF_SESSION))}
        if hop:
            assert hi - lo == 2
            readers["hop"] = reader(3, (np.array([[[10], [20]]], dtype=np.float32), 0),
                                   (np.array([[[30]]], dtype=np.float32), 0))
        outputs = []

        def send_frame(data, shape, flags):
            if not flags & (worker_mlx.COMMIT | worker_mlx.RESET):
                outputs.append(np.frombuffer(data, np.float32).reshape(shape))

        monkeypatch.setattr(mailbox.ChannelReader, "open", lambda _s, name, **_: readers[name])
        monkeypatch.setattr(mailbox.ChannelWriter, "attach", lambda *_a, **_kw: SimpleNamespace(send_frame=send_frame))
        argv = ["worker_mlx", "--model", "toy", "--layers", span, "--parts", parts,
                "--first", "--session", "test", "--chan-in", "in", "--chan-out", "out"]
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


@pytest.mark.parametrize("channel", ["--chan-kv", "--chan-kv-in"])
def test_recurrent_cache_cannot_use_a_kv_only_channel(run_worker, capsys, channel):
    with pytest.raises(SystemExit) as error:
        run_worker(extra_args=[channel, "kv"])
    assert error.value.code == 2
    assert "KV-only handoff cannot carry recurrent state" in capsys.readouterr().err
