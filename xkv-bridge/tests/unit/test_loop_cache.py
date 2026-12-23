"""GLM-5.4's cache on the wire: latent planes, a loop whose later passes keep a window, and indexer keys."""

import json
import socket
import threading
from dataclasses import replace

import numpy as np
import pytest

from xkv import costmodel, node, swapgate, transport, wire
from xkv.desc import Descriptor, IndexKeys, LoopCache, TensorFormat
from xkv.tensor import F16, EncodedTensor

FMT = TensorFormat(F16)
KINDS = ["full"] * 3 + (["shared"] * 3 + ["full"]) * 18 + ["shared"] * 3
GLM = dict(model_type="glm_loop_text", num_hidden_layers=78, hidden_size=6144, num_attention_heads=64,
           num_key_value_heads=64, kv_lora_rank=512, qk_rope_head_dim=64, index_head_dim=128, indexer_types=KINDS,
           loop_prelude_layers=26, loop_layers=28, loop_coda_layers=24, loop_cycles=2, loop_swa_window=128,
           rope_parameters=dict(rope_theta=8000000, mrope_section=[8, 12, 12]))
# A small loop: one prelude layer, two layers run three times with a window of four tokens, one coda layer.
SMALL = LoopCache(start=1, end=3, count=3, window=4)


def _config(tmp_path, **over):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(dict(model_type="glm_loop", text_config={**GLM, **over})))
    return node.model_config(str(path))


def _desc(n, **over):
    return Descriptor("small", 8, 1, 16, 8, "interleaved", 1e4, n, 0, FMT, FMT, latent=True, loop=SMALL,
                      index=IndexKeys((0, 1, 7), 4, FMT), **over)


def _tensor(rng, h, n, d):
    return EncodedTensor(F16, (h, n, d), "hf", 0, {"x": rng.normal(size=(h, n, d)).astype("<f2")})


def _layers(desc, seed=0):
    rng = np.random.default_rng(seed)
    return [tuple(_tensor(rng, h, desc.n_tokens - desc.first_token(i), d) for _, h, d in wire.layer_planes(desc, i))
            for i in range(desc.n_layer)]


def _stream(desc, layers, chunk=3):
    out = []
    w = wire.Writer(wire.collect(out), desc)
    w.tokens(range(desc.n_tokens))
    for i, (k, v, *index) in enumerate(layers):
        w.layer(i, k, v, chunk, *index)
    w.end()
    return b"".join(out)


def _same(seq, layers):
    for i, (k, v, *index) in enumerate(layers):
        assert np.array_equal(seq.k[i].data["x"], k.data["x"]) and np.array_equal(seq.v[i].data["x"], v.data["x"])
        assert (i in seq.index) == bool(index)
        if index:
            assert np.array_equal(seq.index[i].data["x"], index[0].data["x"])


def test_glm_5_4_is_described_by_executed_layers(tmp_path):
    c = _config(tmp_path)
    d = Descriptor.from_json(node.descriptor(c, 1000, "zai-org/GLM-5.4").to_json())
    assert (d.n_layer, d.n_head_kv, d.head_dim, d.head_dim_v, d.latent) == (106, 1, 512, 64, True)
    assert d.loop == LoopCache(26, 54, 2, 128)
    # 21 full indexers, none in the second pass [54, 82), and the coda counted after it.
    assert len(d.index.layers) == 21 and not set(d.index.layers) & set(range(54, 82))
    assert d.index.layers[:5] == (0, 1, 2, 6, 10) and d.index.layers[-1] == 74 + 28
    assert [d.first_token(i) for i in (0, 53, 54, 81, 82, 105)] == [0, 0, 872, 872, 0, 0]


def test_the_second_pass_adds_almost_nothing_to_a_handoff(tmp_path):
    d = node.descriptor(_config(tmp_path), 100_000)
    whole = costmodel.stream_bytes(replace(d, loop=replace(d.loop, window=d.n_tokens)), 4096)
    got = costmodel.stream_bytes(d, 4096)
    assert got / whole < 0.75
    assert got == pytest.approx(2 * 100_000 * (78 * 576 + 21 * 128) + 2 * 28 * 128 * 576, rel=1e-3)


@pytest.mark.parametrize("n", [1, 3, 4, 5, 11])
def test_a_looped_cache_round_trips_exactly(n):
    d = _desc(n)
    layers = _layers(d)
    raw = _stream(d, layers)
    assert len(raw) == costmodel.stream_bytes(d, 3)
    seq = wire.read(raw)
    assert seq.desc == d
    _same(seq, layers)
    assert seq.k[4].shape[1] == min(n, 4) and seq.k[2].shape[1] == n


def test_a_looped_cache_crosses_a_socket():
    d = _desc(11)
    layers, seen = _layers(d), []
    a, b = socket.socketpair()
    with a, b:
        t = threading.Thread(target=transport.send, args=(a, d, range(11), iter(layers), 4))
        t.start()
        seq = transport.receive(b, on_layer=lambda i, *tensors: seen.append((i, len(tensors))))
        t.join()
    _same(seq, layers)
    assert sorted(seen) == [(i, 3 if i in (0, 1, 7) else 2) for i in range(8)]


def test_a_stream_missing_window_tokens_or_index_keys_is_refused():
    d = _desc(11)
    layers = _layers(d)
    for i, drop in ((4, 0), (7, 2)):
        out = []
        w = wire.Writer(wire.collect(out), d)
        w.tokens(range(11))
        for j, (k, v, *index) in enumerate(layers):
            if j != i:
                w.layer(j, k, v, 64, *index)
                continue
            for which, t in enumerate((k, v, *index)):
                if which != drop:
                    w.chunk(j, which, d.first_token(j), t)
        w.end()
        with pytest.raises(ValueError):
            wire.read(b"".join(out))


def test_the_writer_refuses_tensors_the_descriptor_does_not_name():
    d = _desc(11)
    w = wire.Writer(lambda parts: None, d)
    layers = _layers(d)
    full = _tensor(np.random.default_rng(1), 1, 11, 16), _tensor(np.random.default_rng(1), 1, 11, 8)
    with pytest.raises(ValueError):
        w.layer(4, *full, 64)  # a later pass must send its window, not every token
    with pytest.raises(ValueError):
        w.layer(0, *layers[0][:2], 64)  # indexer keys missing
    with pytest.raises(ValueError):
        w.layer(2, *layers[2], 64, layers[0][2])  # and not expected here


@pytest.mark.parametrize("change", [
    {"loop": {"start": 1, "end": 3, "count": 4, "window": 4}},
    {"loop": {"start": 3, "end": 3, "count": 2, "window": 4}},
    {"loop": {"start": 1, "end": 3, "count": 3, "window": 0}}, {"loop": {"start": 1, "end": 3, "count": 3}},
    {"loop": [1, 3, 3, 4]}, {"index": {"layers": [8], "dim": 4, "fmt": {"encoding": "f16"}}},
    {"index": {"layers": [1, 1], "dim": 4, "fmt": {"encoding": "f16"}}},
    {"index": {"layers": [1], "dim": 0, "fmt": {}}},
    {"latent": 1}, {"kv_layers": list(range(8))}, {"prefix_hash": "abc", "tail_offset_tokens": 4},
])
def test_a_malformed_layout_is_refused(change):
    with pytest.raises(ValueError):
        Descriptor.from_json(json.dumps({**json.loads(_desc(11).to_json()), **change}).encode())


def test_only_the_same_layout_can_take_the_cache():
    d = _desc(11)
    plain = replace(d, latent=False, loop=None, index=None)
    assert swapgate.compatible(d, d) and swapgate.compatible(plain, plain)
    for other in (plain, replace(d, latent=False), replace(d, loop=replace(SMALL, window=5)),
                  replace(d, index=IndexKeys((0, 1), 4, FMT))):
        assert not swapgate.compatible(d, other)
        assert swapgate.spec_hash(d) != swapgate.spec_hash(other)
    assert swapgate.compatible(d, replace(d, index=replace(d.index, fmt=TensorFormat("bf16"))))
    with pytest.raises(ValueError, match="moves whole"):
        swapgate.slice_desc(d, 0, 4)


def test_ordinary_streams_keep_their_bytes_and_hash():
    plain = Descriptor("m", 2, 3, 64, 64, "split_half", 1e5, 47, 0, FMT, FMT)
    assert not {"latent", "loop", "index"} & set(json.loads(plain.to_json()))
    assert set(swapgate.spec(plain)) == set(swapgate.COMPAT_FIELDS)


def test_no_engine_adapter_claims_this_cache(tmp_path):
    _config(tmp_path)
    with socket.socket() as s, pytest.raises(ValueError, match="no XKV engine adapter"):
        s.bind(("127.0.0.1", 0))
        node.serve_prefill(None, str(tmp_path / "config.json"), s)
