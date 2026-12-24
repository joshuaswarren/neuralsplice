"""max_ulp=0 has to mean something: the checks behind it must reject a one-ulp error.

All but the last test run without MLX. They drive the real check_rows, decode and
decode_conducted against a small numpy model that has one KV cache and one recurrent state.
"""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
from tier2_ane.branch_cache import BranchCache
from tier2_ane.branch_mlp import BranchMLP, BranchWorker
from tier2_ane.conductor import DEFAULT, MAX_WIDTH, WIDTHS, Conductor, Decision

VOCAB = 64
LOOP = [41, 42, 43, 44, 3, 7, 8, 9]
PROMPT = [*range(11, 19), 7, 8, 9, *LOOP]
# 60 and 61 are in no prompt. They cut loops short, so a draft that expects the rest is rejected.
TARGET = [*LOOP, *LOOP[:3], 60, 61, *LOOP, *LOOP[:5], 60, *LOOP, *LOOP]


# Both caches have the state of mlx-lm 0.32. Before that, KVCache gave only its live rows and
# ArraysCache only its list of arrays.
class KVCache:
    def __init__(self):
        self.keys, self.values, self.offset = np.zeros((1, 1, 128, 1), np.uint32), np.zeros((1, 1, 128, 1)), 0

    @property
    def state(self):
        return self.keys, self.values, self.offset

    def trim(self, n):
        self.offset -= n  # The trimmed rows stay in the buffer.


class ArraysCache:
    def __init__(self):
        self.cache, self.left_padding, self.lengths = [np.zeros(4, np.float32)], None, None

    @property
    def state(self):
        return self.cache, self.left_padding, self.lengths

    @state.setter
    def state(self, value):
        self.cache, self.left_padding, self.lengths = value


def step(token, cache):
    """One row of logits. Every bit depends on both caches, so a wrong cache cannot hide."""
    kv, recurrent = cache
    kv.keys[0, 0, kv.offset] = token
    kv.offset += 1
    recurrent.cache = [np.tanh(np.roll(recurrent.cache[0], 1) * 0.9 + np.float32(token) / 50)]
    seen = kv.keys[0, 0, :kv.offset, 0].tolist()
    noise = np.random.default_rng([len(seen), sum(seen)]).random(VOCAB, np.float32)
    logits = noise + recurrent.cache[0].sum()
    script = PROMPT + TARGET
    if seen == script[:len(seen)] and len(seen) < len(script):
        logits[script[len(seen)]] += 5
    return logits.astype(np.float32)


def model(ids, cache):
    return np.stack([step(token, cache) for token in ids[0]])[None]


def exact_rows(model, ids, cache):
    rows, checkpoints = [], []
    for token in ids:
        rows.append(step(token, cache))
        checkpoints.append([cache[1].cache.copy()])
    return np.stack(rows)[None], checkpoints


@pytest.fixture
def verifier(monkeypatch):
    """Install the numpy model as MLX. Returns a function that swaps in a broken verifier."""
    core = ModuleType('mlx.core')
    vars(core).update(array=lambda v, dtype: np.array(v, dtype), uint32=np.uint32, uint8=np.uint8,
                      argmax=np.argmax, contiguous=np.ascontiguousarray,
                      eval=lambda *a: None, async_eval=lambda *a: None)
    caches = ModuleType('mlx_lm.models.cache')
    vars(caches).update(KVCache=KVCache, ArraysCache=ArraysCache,
                        make_prompt_cache=lambda model: [KVCache(), ArraysCache()])
    rows = ModuleType('tier2_ane.exact_rows')
    vars(rows).update(exact_rows=exact_rows, row_entropies=lambda logits: np.zeros(len(logits)))
    mlx = ModuleType('mlx')
    mlx.core = core
    for mod in (mlx, core, ModuleType('mlx_lm'), ModuleType('mlx_lm.models'), caches, rows):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return lambda broken: monkeypatch.setattr(rows, 'exact_rows', broken)


def one_ulp(size, row):
    """A verifier whose logits are wrong by one ulp, in one value of one row, at one batch size."""
    def broken(model, ids, cache):
        logits, checkpoints = exact_rows(model, ids, cache)
        if len(ids) == size:
            logits[0, row, 17] = np.nextafter(logits[0, row, 17], np.float32(np.inf))
        return logits, checkpoints
    return broken


def bad_checkpoint(size, row):
    """A verifier whose recurrent state after one row is wrong by one ulp."""
    def broken(model, ids, cache):
        logits, checkpoints = exact_rows(model, ids, cache)
        if len(ids) == size:
            state = checkpoints[row][0][0].copy()
            state[2] = np.nextafter(state[2], np.float32(np.inf))
            checkpoints[row][0] = [state]
        return logits, checkpoints
    return broken


# ---- the startup check ------------------------------------------------------


@pytest.mark.parametrize('width', [3, 7])
def test_check_rows_accepts_an_exact_verifier(verifier, width):
    from tier2_ane.parity import check_rows

    gate = check_rows(model, PROMPT, width)
    assert (gate['max_ulp'], gate['rows']) == (0, list(range(2, width + 2)))


@pytest.mark.parametrize(('size', 'row'), [(2, 0), (2, 1), (5, 2), (8, 0), (8, 7)])
def test_check_rows_rejects_one_ulp_in_any_row(verifier, size, row):
    from tier2_ane.parity import check_rows

    verifier(one_ulp(size, row))
    with pytest.raises(RuntimeError, match=f'raw logits differ at width {size}, row {row}'):
        check_rows(model, PROMPT, 7)


@pytest.mark.parametrize(('size', 'row'), [(2, 0), (8, 0), (8, 6)])
def test_check_rows_rejects_one_ulp_in_any_checkpoint(verifier, size, row):
    from tier2_ane.parity import check_rows

    verifier(bad_checkpoint(size, row))
    with pytest.raises(RuntimeError, match=f'cache differs at width {size}, cut {row + 1}'):
        check_rows(model, PROMPT, 7)


# ---- the audited decode -----------------------------------------------------


@pytest.fixture(scope='module')
def nets():
    """Drafters by (width, prompt tokens they were not trained on)."""
    return {(width, stale): BranchMLP(PROMPT[:len(PROMPT) - stale], width) for width in (3, 7) for stale in (0, 2)}


def plain():
    from horizon_bench import decode

    ids, result = decode(model, PROMPT, set(), len(TARGET), 3, [], 'plain', None)
    assert ids == TARGET
    return result


def drafted(net, width):
    from horizon_bench import decode

    with BranchWorker(net, 'mlp_late', None) as worker:
        return decode(model, PROMPT, set(), len(TARGET), width, [], 'mlp_late', worker, True)


@pytest.mark.parametrize('stale', [0, 2])
@pytest.mark.parametrize('width', [3, 7])
def test_a_fresh_or_stale_drafter_commits_what_plain_decode_does(verifier, nets, capsys, width, stale):
    ids, result = drafted(nets[width, stale], width)
    assert ids == TARGET and result['cache_sha256'] == plain()['cache_sha256']
    # Without both accepted and rejected drafts, the audit would have checked nothing new.
    assert 0 < result['accepted'] < result['offered']
    audit = json.loads(capsys.readouterr().out.splitlines()[0])
    assert (audit['max_ulp'], audit['raw_rows_checked']) == (0, result['rounds'] + result['offered'])


def test_the_audit_checks_batches_of_eight_rows(verifier, nets):
    verifier(one_ulp(8, 7))
    with pytest.raises(RuntimeError, match=r'raw logits differ at round \d+, row 7'):
        drafted(nets[7, 0], 7)


def test_the_audit_rejects_a_bad_rollback(verifier, nets):
    def broken(model, ids, cache):
        logits, checkpoints = exact_rows(model, ids, cache)
        return logits, [checkpoints[0]] * len(ids)  # always rolls back to the first row

    verifier(broken)
    with pytest.raises(RuntimeError, match='cache differs at round'):
        drafted(nets[3, 0], 3)


class Punctual(Conductor):
    """The policy always answers in time. On a busy host a late answer would mean the default width."""

    def begin(self, history):
        ticket = super().begin(history)
        self.pending.result(timeout=30)
        return ticket


def conducted(net, width=WIDTHS[-1]):
    from horizon_bench import _MlpSource, decode_conducted

    deepest = Decision(width=width, source='mlp', prefetch=0, budget=DEFAULT.budget)
    # An extra row costs nothing, so the conductor may go as deep as it is asked to.
    free_rows = dict.fromkeys(range(1, MAX_WIDTH + 2), 1.0)
    policy = SimpleNamespace(features=lambda history, live: np.zeros(1), decide=lambda scores: deepest,
                             _width_cost=0.0)
    with BranchWorker(net, 'mlp_cpu', None) as worker, \
         Punctual(policy, lambda x: x, {'mlp': _MlpSource(worker)}, verify_ms=free_rows) as conductor:
        return decode_conducted(model, PROMPT, set(), len(TARGET), conductor, True)


@pytest.fixture
def batches(verifier):
    """The row counts the verifier was asked for."""
    sizes = []

    def recording(model, ids, cache):
        sizes.append(len(ids))
        return exact_rows(model, ids, cache)

    verifier(recording)
    return sizes


@pytest.mark.parametrize('width', [5, 6, 7])
def test_the_conductor_is_exact_past_four_with_a_new_reused_or_extended_drafter(batches, capsys, width):
    want = plain()['cache_sha256']
    with BranchCache(lambda net: nullcontext(), width) as cache:
        for prompt, hit in ((PROMPT[:-2], 'miss'), (PROMPT[:-2], 'exact'), (PROMPT, 'prefix')):
            drafter = cache.get(prompt)
            assert drafter.hit == hit
            batches.clear()
            ids, result = conducted(drafter.net, width)
            assert ids == TARGET and result['cache_sha256'] == want
            assert max(batches) == width + 1  # otherwise the audit saw no deeper batch than before
            assert 0 < result['accepted'] < result['offered']
            audit = json.loads(capsys.readouterr().out)
            assert (audit['max_ulp'], audit['raw_rows_checked']) == (0, result['rounds'] + result['offered'])


@pytest.mark.parametrize('row', [0, 5, 7])
def test_the_conductor_audit_rejects_one_ulp_in_a_batch_of_eight(verifier, nets, row):
    verifier(one_ulp(8, row))
    with pytest.raises(RuntimeError, match=rf'conductor: raw logits differ at round \d+, row {row}'):
        conducted(nets[7, 2], 7)  # the test above shows that this drafter fills all eight rows


def test_the_conductor_commits_what_plain_decode_does(verifier, nets):
    ids, result = conducted(nets[7, 2])
    assert ids == TARGET and result['cache_sha256'] == plain()['cache_sha256']
    assert result['offered'] > 0


def test_the_conductor_audit_rejects_one_ulp(verifier, nets):
    def broken(model, ids, cache):
        return one_ulp(len(ids), len(ids) - 1)(model, ids, cache)

    verifier(broken)
    with pytest.raises(RuntimeError, match='conductor: raw logits differ'):
        conducted(nets[7, 0])


# ---- the real verifier ------------------------------------------------------


def test_the_verifier_matches_the_installed_mlx_lm():
    """exact_rows repeats part of mlx-lm's Qwen3.5 layer, so a new release can break it."""
    mx = pytest.importorskip('mlx.core')
    pytest.importorskip('mlx_lm')
    if mx.metal.is_available():
        pytest.skip('covers the CPU path; horizon_bench checks the Metal kernel at startup')
    from mlx import nn
    from mlx_lm.models import qwen3_5
    from tier2_ane.parity import check_rows

    mx.random.seed(7)
    net = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(dict(
        model_type='qwen3_5', hidden_size=512, intermediate_size=512, num_hidden_layers=2, full_attention_interval=2,
        num_attention_heads=8, num_key_value_heads=4, head_dim=64, linear_num_value_heads=8, linear_num_key_heads=8,
        linear_key_head_dim=64, linear_value_head_dim=64, vocab_size=512, tie_word_embeddings=True)))
    nn.quantize(net, group_size=64, bits=4)
    net.eval()
    assert check_rows(net, PROMPT, 7)['max_ulp'] == 0
