"""BranchMLP drafts through the real verifier and mlx-lm caches, on the CPU: every bit as in plain decode.

A random two-layer Qwen3.5 stands in for the model. CPU scores rounded to fp16 stand in for the ANE.
"""

import json
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
from tier2_ane.branch_cache import BranchCache
from tier2_ane.branch_mlp import BranchWorker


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


@pytest.mark.parametrize('unseen', [0, 4])  # prompt tokens the drafter was not trained on
@pytest.mark.parametrize('width', [3, 7])  # 7 fills the verifier's eight rows
def test_drafts_leave_tokens_and_prompt_cache_bit_exact(tiny, capsys, width, unseen):
    from horizon_bench import decode

    model, prompt = tiny
    # One wrong step a cycle: the drafter learns it, the model never writes it, and that draft is rewound.
    prompt = [40 if token % 8 == 5 else token for token in prompt]
    with BranchCache(lambda net: nullcontext(), width) as cache:  # the net a second turn would get
        cache.get(prompt[:len(prompt) - unseen])
        reused = cache.get(prompt)
    assert (reused.hit, reused.stale) == ('prefix' if unseen else 'exact', unseen)
    net = reused.net

    def ane(suffix):
        return nullcontext(net.cpu(net.inputs(suffix)).astype(np.float16))

    ids, plain = decode(model, prompt, (), 32, width, [], 'plain', None)
    for arm in ('mlp_cpu', 'mlp_ane'):
        with BranchWorker(net, arm, ane, audit=True) as worker:
            drafted, result = decode(model, prompt, (), 32, width, [], arm, worker, audit=True)
        assert drafted == ids and result['cache_sha256'] == plain['cache_sha256']
        assert result['accepted'] and result['repairs']  # rows that were kept, and rows that were rewound
        assert max(map(len, worker.spans)) == width
        audit = json.loads(capsys.readouterr().out)
        assert (audit['max_ulp'], audit['raw_rows_checked']) == (0, result['rounds'] + result['offered'])
