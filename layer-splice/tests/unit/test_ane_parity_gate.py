"""The 0-ULP gate of the ANE drafter, on the CPU. It must pass exact rows and refuse one changed bit.

A random two-layer Qwen3.5 stands in for the model. CPU scores rounded to fp16 stand in for the ANE.
"""

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
from tier2_ane import parity
from tier2_ane.branch_mlp import BranchMLP, BranchWorker

WIDTH = 3


def test_digest_covers_what_later_tokens_read_and_no_spare_capacity():
    numpy = SimpleNamespace(contiguous=np.ascontiguousarray, uint8=np.uint8)
    keys = np.arange(12, dtype=np.float32).reshape(1, 1, 6, 2)
    conv = np.ones((1, 3, 2), dtype=np.float32)

    def digest(keys=keys, conv=conv, offset=4):  # `state` as mlx-lm 0.32 reports it
        return parity.cache_digest(numpy, [
            SimpleNamespace(keys=keys, values=keys, offset=offset, state=(keys, keys, offset)),
            SimpleNamespace(cache=[conv, None], state=([conv, None], None, None))])

    def one_ulp(array, *at):
        array = array.copy()
        array[at] = np.nextafter(array[at], np.float32(np.inf))
        return array

    assert digest(keys=one_ulp(keys, 0, 0, 5, 1)) == digest()
    assert digest(keys=one_ulp(keys, 0, 0, 3, 1)) != digest()
    assert digest(conv=one_ulp(conv, 0, 2, 1)) != digest()
    assert digest(offset=3) != digest()


@pytest.fixture
def tiny(monkeypatch):
    """A model that mostly counts round cycles of eight tokens, and a prompt it wrote itself."""
    mx = pytest.importorskip('mlx.core')
    qwen3_5 = pytest.importorskip('mlx_lm.models.qwen3_5')
    import mlx.nn as nn
    from mlx_lm.models.cache import make_prompt_cache

    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(mx.metal, 'is_available', lambda: False)
    mx.random.seed(0)
    text = dict(model_type='qwen3_5_text', hidden_size=512, intermediate_size=512, num_hidden_layers=2,
                full_attention_interval=2, num_attention_heads=8, num_key_value_heads=8, head_dim=64,
                linear_conv_kernel_dim=4, linear_num_value_heads=8, linear_num_key_heads=8,
                linear_key_head_dim=64, linear_value_head_dim=64, vocab_size=64, rms_norm_eps=1e-6,
                max_position_embeddings=512, tie_word_embeddings=False)
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(dict(model_type='qwen3_5', text_config=text)))
    lm = model.language_model
    before = mx.array([t + 7 if t % 8 == 0 else t - 1 for t in range(64)])
    lm.lm_head.weight = lm.model.embed_tokens.weight[before]
    nn.quantize(model, group_size=64, bits=4)
    model.eval()
    mx.eval(model.parameters())
    prompt, cache = [1, 9, 17], make_prompt_cache(model)
    row = prompt
    for _ in range(45):
        row = [int(mx.argmax(model(mx.array([row]), cache=cache)[0, -1]).item())]
        prompt = prompt + row
    yield model, prompt
    mx.set_default_device(device)


def test_gate_passes_every_width_and_cut(tiny):
    gate = parity.check_rows(*tiny, WIDTH)
    assert gate['rows'] == [2, 3, 4] and gate['max_ulp'] == 0
    assert len(set(gate['serial_cache_sha256'])) == WIDTH + 1


def test_gate_refuses_one_ulp_in_one_row(tiny, monkeypatch):
    import mlx.core as mx
    from tier2_ane import exact_rows

    exact = exact_rows.exact_rows

    def off_by_one_ulp(*args):
        rows, checkpoints = exact(*args)
        rows = np.array(rows)
        rows[0, 1, 0] = np.nextafter(rows[0, 1, 0], np.float32(np.inf))
        return mx.array(rows), checkpoints

    monkeypatch.setattr(exact_rows, 'exact_rows', off_by_one_ulp)
    with pytest.raises(RuntimeError, match='raw logits differ at width 2, row 1'):
        parity.check_rows(*tiny, WIDTH)


def test_gate_refuses_a_cache_that_was_not_rewound(tiny, monkeypatch):
    monkeypatch.setattr(parity, 'restore', lambda *_: None)
    with pytest.raises(RuntimeError, match='cache differs at width 2, cut 1'):
        parity.check_rows(*tiny, WIDTH)


def test_branch_drafts_leave_tokens_and_prompt_cache_bit_exact(tiny, capsys):
    from horizon_bench import decode

    model, prompt = tiny
    # One wrong step a cycle: the drafter learns it, the model never writes it, and that draft is rewound.
    prompt = [40 if token % 8 == 5 else token for token in prompt]
    net = BranchMLP(prompt, WIDTH)

    def ane(suffix):
        return nullcontext(net.cpu(net.inputs(suffix)).astype(np.float16))

    ids, plain = decode(model, prompt, (), 32, WIDTH, [], 'plain', None)
    for arm in ('mlp_cpu', 'mlp_ane'):
        with BranchWorker(net, arm, ane, audit=True) as worker:
            drafted, result = decode(model, prompt, (), 32, WIDTH, [], arm, worker, audit=True)
        assert drafted == ids and result['cache_sha256'] == plain['cache_sha256']
        assert result['accepted'] and result['repairs']
        assert '"max_ulp": 0' in capsys.readouterr().out
