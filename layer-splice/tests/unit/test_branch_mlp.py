"""Neural proposals never see the target continuation before a verify cut."""

import struct
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
from tier2_ane.branch_mlp import BranchMLP, emit_mlp
from tier2_ane.horizon import verified


@pytest.fixture(scope='module')
def net():
    return BranchMLP([*range(11, 28), 7, 8, 9, 10, 41, 42, 43, 44, 45, 46, 3, 4, 5, 10, 51, 52, 53], 3)


def test_trained_neural_spans_depend_on_context_and_actual_cut(net):
    scores = net.cpu(net.inputs([7, 8, 9]))
    assert net.pick(scores, (10,), 3) == (41, 42, 43)
    assert net.pick(scores, (10, 41, 42, 43), 2) == (44, 45)
    assert net.pick(scores, (10, 41, 99), 3) == ()
    assert net.pick(scores, (999,), 3) == ()
    assert net.pick(scores, (10,), 0) == ()
    other = net.cpu(net.inputs([3, 4, 5]))
    assert net.pick(other, (10,), 3) == (51, 52, 53)
    assert verified(net.pick(other, (10,), 3), [51, 88, 53, 54]) == (51, 88)


def test_late_cpu_uses_one_row_and_same_model(net):
    batch = net.inputs([999, 8, 9])
    late = net.inputs([999, 8, 9], 10)
    assert late.shape == (1, batch.shape[1])
    np.testing.assert_array_equal(late[0], batch[net.index[10]])
    assert net.pick(net.cpu(late), (10,), 3) == net.pick(net.cpu(batch), (10,), 3)
    with pytest.raises(ValueError, match='finite'):
        net.pick(np.full_like(net.cpu(late), np.nan), (10,), 3)


def test_mil_serializes_all_learned_layers_in_execution_order(net, tmp_path):
    program = emit_mlp(tmp_path, net)
    mil = program.read_text()
    assert mil.count('matmul(') == 3 and mil.count('relu(') == 2
    blob = (tmp_path / 'weights.bin').read_bytes()
    assert struct.unpack_from('<II', blob) == (3, 2)
    offset = 64
    for w in net.weights:
        assert f'offset = uint64({offset})' in mil
        magic, kind, length, data = struct.unpack_from('<IIQQ', blob, offset)
        assert (magic, kind, length, data) == (0xDEADBEEF, 1, w.size * 2, offset + 64)
        assert blob[data:data + length] == w.astype('<f2').tobytes()
        offset = data + length
    assert offset == len(blob)


def test_repetition_does_not_multiply_the_learning_rate():
    with np.errstate(over='raise', invalid='raise'):
        net = BranchMLP([1, 2, 3] * 80, 3)
    assert net.pick(net.cpu(net.inputs([1, 2, 3])), (1,), 3) == (2, 3, 1)


def test_many_distinct_contexts_sharing_six_tokens_stay_finite():
    prompt = np.random.default_rng(1).integers(0, 6, 256).tolist()
    with np.errstate(over='raise', invalid='raise'):
        net = BranchMLP(prompt, 1)
        assert np.isfinite(net.cpu(net.inputs(prompt))).all()


def test_async_batch_and_late_row_bind_to_same_verified_cut(net):
    from tier2_ane.branch_mlp import BranchWorker

    for arm in ('mlp_cpu', 'mlp_late'):
        with BranchWorker(net, arm, None) as worker:
            history = [7, 8, 9]
            job = worker.start(history)
            history.extend([10, 41])
            assert worker.finish(job, (10, 41), 2) == (42, 43)
            assert worker.finish(worker.start(history), (999,), 3) == ()
            assert len(worker.times) == (1 if arm == 'mlp_late' else 2)
            assert min(worker.times) > 0


def test_audit_refuses_ane_scores_that_differ_from_the_cpu(net):
    from tier2_ane.branch_mlp import BranchWorker

    def propose(scores):
        with BranchWorker(net, 'mlp_ane', lambda _: nullcontext(scores), audit=True) as worker:
            return worker.finish(worker.start([7, 8, 9]), (10,), 3)

    scores = net.cpu(net.inputs([7, 8, 9])).astype(np.float16)
    assert propose(scores) == (41, 42, 43)
    with pytest.raises(AssertionError, match='tolerance'):
        propose(np.roll(scores, 1, axis=0))


def test_mirrors_balance_arm_positions_without_fixed_neighbors():
    from horizon_bench import schedule

    arms = tuple('abcde')
    order = list(schedule(arms, 5))
    assert order[:5] == list(arms)
    timed = order[5:]
    assert len(timed) == 50
    for i in range(0, 50, 10):
        assert sorted(timed[i:i + 5]) == list(arms)
        assert timed[i:i + 5] == timed[i + 5:i + 10][::-1]
    for pos in range(5):
        assert set(timed[pos::10]) == set(arms)
    assert {timed[i - 1] for i in range(1, len(timed)) if timed[i] == 'e'} >= set('abcd')


def test_neural_draft_can_restart_after_out_of_vocabulary_context(net):
    scores = net.cpu(net.inputs([101, 102, 103]))
    assert net.pick(scores, (41,), 3) == (42, 43, 44)
