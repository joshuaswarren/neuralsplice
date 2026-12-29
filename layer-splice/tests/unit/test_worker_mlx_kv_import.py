"""worker_mlx main() over real mailboxes, with small numpy models in place of MLX.

The model's next token depends on every row that its caches hold, so a worker that continues from an imported prefix
gives the token of the worker that computed the prefix, and any other cache content gives another one."""

import os
import sys
import threading
import time
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from layersplice import mailbox as mb
from layersplice import worker_mlx

WIDTH, VOCAB = 2, 97
WAIT_NS = int(30e9)


class KVCache:
    """mlx-lm's KVCache as this worker sees it: it holds no arrays before its first forward."""

    def __init__(self):
        self.keys = self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        if self.keys is not None:
            keys = np.concatenate([self.keys[:, :, :self.offset], keys], axis=2)
            values = np.concatenate([self.values[:, :, :self.offset], values], axis=2)
        self.keys, self.values, self.offset = keys, values, keys.shape[2]
        return keys, values

    def is_trimmable(self):
        return True

    def trim(self, n):
        self.offset -= n


class Layer:
    def __init__(self, scale):
        self.scale = scale

    def input_layernorm(self, h):
        return h

    post_attention_layernorm = input_layernorm

    def self_attn(self, x, mask, cache):
        keys, values = cache.update_and_fetch(x[:, None], self.scale * x[:, None])
        rows = (keys + values).sum(axis=(0, 1, 3)).cumsum()[-x.shape[1]:]  # causal: a row sees itself and the past
        return np.broadcast_to(rows[None, :, None] % 31, x.shape).astype(x.dtype)

    def mlp(self, x):
        return np.zeros_like(x)


class Model:
    def __init__(self):
        self.model = types.SimpleNamespace(
            layers=[Layer(2), Layer(3)], norm=lambda h: h,
            embed_tokens=lambda ids: np.repeat(np.asarray(ids)[..., None], WIDTH, axis=-1).astype(np.float16))

    def lm_head(self, h):
        return np.eye(VOCAB)[(h.sum(-1) % VOCAB).astype(int)]

    def forward(self, ids, caches):
        h = self.model.embed_tokens(np.array([ids]))
        for layer, cache in zip(self.model.layers, caches):
            h = h + layer.self_attn(h, None, cache)
        return int(self.lm_head(h[:, -1:]).argmax())


def exported(model, *chunks):
    """The caches after the chunks, and the records that an EXPORT_KV of each chunk sends: K, V per layer."""
    caches, records = [KVCache(), KVCache()], []
    for chunk in chunks:
        starts = [c.offset for c in caches]
        model.forward(chunk, caches)
        records += [a[0, :, s:] for c, s in zip(caches, starts) for a in (c.keys, c.values)]
    return caches, records


class Worker:
    def __init__(self, session, ready):
        self.ready, self.errors = ready, []
        self.inp = mb.ChannelWriter.create(session, "in", (1, 8), "u32")
        self.kv = mb.ChannelWriter.create(session, "kvin", (2, 8, WIDTH), "fp16")
        mb.ChannelWriter.create(session, "out", (1, 8), "u32")
        self.out = mb.ChannelReader.open(session, "out")
        self.thread = threading.Thread(target=self._main, daemon=True)
        self.thread.start()

    def _main(self):
        try:
            worker_mlx.main()
        except BaseException as e:  # the test looks at whatever ended the worker
            self.errors.append(e)

    def send_kv(self, records):
        for r in records:
            self.kv.send_frame(np.ascontiguousarray(r).tobytes(), r.shape, 0, WAIT_NS)
        self.kv.send_frame(b"\0\0", (1,), mb.FLAG_END_OF_SESSION, WAIT_NS)

    def last_token(self, token):
        """The worker's answer to one token, which also ends its session."""
        deadline = time.monotonic() + 30
        while not self.ready.exists():
            assert self.errors == [], self.errors
            assert time.monotonic() < deadline, "the worker did not become ready"
            time.sleep(0.01)
        self.inp.send_frame(np.array([[token]], "<u4").tobytes(), (1, 1), mb.FLAG_END_OF_SESSION, WAIT_NS)
        self.thread.join(30)  # the reply waits in its slot, so the worker can end before it is read
        assert self.errors == [], self.errors
        assert not self.thread.is_alive()
        return int(np.frombuffer(self.out.recv_frame(WAIT_NS)[0], "<u4")[0])

    def exchange(self, tokens, flags=0, *, reply=True):
        self.inp.send_frame(np.array([tokens], "<u4").tobytes(), (1, len(tokens)), flags, WAIT_NS)
        return np.frombuffer(self.out.recv_frame(WAIT_NS)[0], "<u4").tolist() if reply else None

    def refusal(self):
        self.thread.join(30)
        assert not self.thread.is_alive() and len(self.errors) == 1 and not self.ready.exists()
        return self.errors[0]


@pytest.fixture
def start(monkeypatch, tmp_path):
    session = f"kvimport{os.getpid()}-{time.monotonic_ns()}"

    def run(model, cache_class=KVCache, *, kv_import=True, extra=()):
        fake_mx = types.SimpleNamespace(array=np.array, argmax=np.argmax, eval=lambda *_: None,
                                        concatenate=np.concatenate,
                                        float16=np.float16, float32=np.float32, uint16=np.uint16)
        monkeypatch.setattr(worker_mlx, "mx", fake_mx)
        monkeypatch.setattr(worker_mlx.mlx_sushi_ports, "mx", fake_mx)
        lm, models, cache, base = (types.ModuleType(n) for n in (
            "mlx_lm", "mlx_lm.models", "mlx_lm.models.cache", "mlx_lm.models.base"))
        lm.load = lambda _path: (model, types.SimpleNamespace(eos_token_ids={VOCAB}))
        lm.models, models.cache, models.base = models, cache, base
        cache.KVCache = cache_class
        cache.__dict__["make_prompt_cache"] = lambda m: m.make_cache()
        base.create_attention_mask = lambda _h, _cache: "full"
        base.__dict__["create_ssm_mask"] = lambda _h, _cache: "linear"
        for module in (lm, models, cache, base):
            monkeypatch.setitem(sys.modules, module.__name__, module)
        ready = tmp_path / "ready"
        monkeypatch.setattr(sys, "argv", [
            "worker_mlx", "--model", "toy", "--layers", "0:2", "--first", "--last", "--session", session,
            "--chan-in", "in", "--chan-out", "out", "--ready-file", str(ready),
            *(["--chan-kv-in", "kvin"] if kv_import else []), *extra])
        return Worker(session, ready)

    yield run
    mb.destroy(session)


@pytest.mark.parametrize("chunks", [([3, 5, 2],), ([3, 5], [2])], ids=["one forward", "two forwards"])
def test_a_worker_continues_from_the_imported_prefix(start, chunks):
    model = Model()
    caches, records = exported(model, *chunks)
    worker = start(model)
    worker.send_kv(records)
    got = worker.last_token(7)
    assert got == model.forward([7], caches)
    assert got != model.forward([7], [KVCache(), KVCache()])


def _shorter(records, *which):
    return [r[:, :-1] if i in which else r for i, r in enumerate(records)]


@pytest.mark.parametrize("damage", [
    lambda r: [],
    lambda r: r[:-1],
    lambda r: r[:-2],
    lambda r: _shorter(r, 3),
    lambda r: _shorter(r, 2, 3),
    lambda r: [*r[:-1], np.repeat(r[-1], 2, axis=0)],
], ids=["empty", "no last values", "no last layer", "short values", "short layer", "other head count"])
def test_a_stream_that_is_not_one_whole_prefix_is_refused(start, damage):
    model = Model()
    worker = start(model)
    worker.send_kv(damage(exported(model, [3, 5, 2])[1]))
    error = worker.refusal()
    assert isinstance(error, ValueError) and str(error).startswith("kv import: "), repr(error)


def test_a_cache_that_is_not_a_plain_one_is_refused(start):
    model = Model()
    worker = start(model, type("RotatingKVCache", (KVCache,), {}))
    worker.send_kv(exported(model, [3, 5, 2])[1])
    error = worker.refusal()
    assert isinstance(error, ValueError) and "RotatingKVCache" in str(error), repr(error)


class ArraysCache:
    def __init__(self):
        self.cache = [0]
        self.left_padding = self.lengths = None

    def is_trimmable(self):
        return False


class DecoderLayer:
    def __init__(self, linear):
        self.is_linear = linear
        if linear:
            self.linear_attn = self.recur
        else:
            self.self_attn = Layer(2).self_attn

    def recur(self, h, mask, cache):
        assert mask == "linear" and isinstance(cache, ArraysCache)
        # Order-dependent state: a wrong rewind changes every later token.
        out = np.empty_like(h)
        for i in range(h.shape[1]):
            cache.cache[0] = (3 * cache.cache[0] + 2 * h[:, i]) % 31
            out[:, i] = cache.cache[0]
        return out

    def __call__(self, h, mask, cache):
        if hasattr(self, "linear_attn"):
            return h + self.linear_attn(h, mask, cache)
        assert mask == "full" and isinstance(cache, KVCache)
        return h + self.self_attn(h, mask, cache)


class HybridModel(Model):
    def __init__(self):
        super().__init__()
        self.model.layers = [DecoderLayer(True), DecoderLayer(False)]

    def make_cache(self):
        return [ArraysCache(), KVCache()]


def test_linear_first_hybrid_warms_and_decodes(start):
    worker = start(HybridModel(), kv_import=False)
    assert worker.last_token(7) == 46


def test_qwen35_moe_uses_its_wrapped_language_model(start):
    lm = HybridModel()
    model = types.SimpleNamespace(language_model=lm, make_cache=lm.make_cache)
    assert start(model, kv_import=False).last_token(7) == 46


@pytest.mark.parametrize("n_trim", [0, 1, 2, 3])
def test_a_recurrent_verify_is_serial_decode_at_every_commit(start, n_trim):
    draft = [8, 9, 10]
    lm = HybridModel()

    def serial(tokens):
        caches, out = lm.make_cache(), []
        for t in tokens:
            h = lm.model.embed_tokens(np.array([[t]]))
            for layer, cache in zip(lm.model.layers, caches, strict=True):
                h = layer(h, "linear" if hasattr(layer, "linear_attn") else "full", cache)
            out.append(int(lm.lm_head(h).argmax()))
        return out

    worker = start(lm, kv_import=False, extra=["--untrim-window", "1"])
    assert worker.exchange([7]) == serial([7])
    assert worker.exchange(draft, mb.FLAG_VERIFY) == serial([7, *draft])[1:]
    worker.exchange([n_trim], mb.FLAG_COMMIT, reply=False)
    kept = [7, *draft[:len(draft) - n_trim]]
    assert worker.last_token(11) == serial([*kept, 11])[-1]
