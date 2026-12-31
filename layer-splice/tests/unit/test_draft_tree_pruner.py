"""Unit tests for Batch-64 NPU speculative draft-tree pruner (Invention #2)."""

from __future__ import annotations

from itertools import permutations
import json
from pathlib import Path
import socket
import struct
import sys
import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / 'layer-splice' / 'tier2-ane'))
sys.path.insert(0, str(_ROOT / 'composer' / 'src'))

from hccomposer.hybrid_drafter import prune_draft_tree  # noqa: E402
from tier2_ane.hailo import CMD_INFER, CMD_LIST, CMD_LOAD, HailoHubClient  # noqa: E402
from tier2_ane.tree_pruner import (  # noqa: E402
    DFC_TREE_PRUNER_SCRIPT,
    TREE_FEAT_DIM,
    TREE_MAX_BRANCHES,
    TREE_PRUNER_SLOT,
    TREE_PRUNER_SOURCES,
    CandidateBranch,
    NpuDraftTreePruner,
    build_tree_pruner_weights_and_calib,
    compile_tree_pruner_hef,
    default_tree_pruner_weights,
    export_tree_pruner_onnx,
    featurize_candidate_branches,
    select_pruned_branches,
    tree_pruner_mlp_forward,
)


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        data = conn.recv(remaining)
        if not data:
            raise EOFError('short read')
        chunks.append(data)
        remaining -= len(data)
    return b''.join(chunks)


class _MockHubServer:
    """Minimal in-process Unix-socket hailo-hub test double for draft_tree_pruner."""

    def __init__(self, sock_path: Path, handler):
        self.sock_path = sock_path
        self.handler = handler
        self.calls: list[tuple[int, str, int]] = []
        self.delay_s: float = 0.0
        self.fail_status: int = 0
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if sock_path.exists():
            sock_path.unlink()
        self._sock.bind(str(sock_path))
        self._sock.listen(16)
        self._sock.settimeout(0.05)
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _MockHubServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close()
        self.sock_path.unlink(missing_ok=True)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            try:
                hdr = _recv_exact(conn, 7)
                cmd, slot_len, payload_len = struct.unpack('<BHI', hdr)
                slot = _recv_exact(conn, slot_len).decode('utf-8')
                payload = _recv_exact(conn, payload_len)
            except (EOFError, OSError):
                return
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            self.calls.append((cmd, slot, len(payload)))
            if self.fail_status != 0:
                body = b'injected hub error'
                resp = struct.pack('<BII', self.fail_status, len(body), 0) + body
            elif cmd == CMD_LIST:
                body = json.dumps({'device_id': 'usb/002:003', 'slots': {TREE_PRUNER_SLOT: {}}}).encode()
                resp = struct.pack('<BII', 0, len(body), 10) + body
            elif cmd == CMD_LOAD:
                body = f'loaded:{slot}'.encode()
                resp = struct.pack('<BII', 0, len(body), 250) + body
            elif cmd == CMD_INFER:
                body = self.handler(slot, payload)
                resp = struct.pack('<BII', 0, len(body), 310) + body
            else:
                body = b'unsupported cmd'
                resp = struct.pack('<BII', 4, len(body), 0) + body
            try:
                conn.sendall(resp)
            except OSError:
                pass


def _make_tree(n: int = 64, seed: int = 42) -> list[CandidateBranch]:
    rng = np.random.default_rng(seed)
    branches: list[CandidateBranch] = []
    depths: dict[int, int] = {}
    p_scores: dict[int, float] = {}
    sib_counts: dict[int | None, int] = {}
    for bid in range(n):
        if bid < 4:
            pid = None
            depth = 0
            ps = 0.0
        else:
            pid = int(rng.integers(0, bid))
            depth = depths[pid] + 1
            ps = p_scores[pid]
        sr = sib_counts.get(pid, 0)
        sib_counts[pid] = sr + 1
        lp = float(-rng.exponential(0.6 + 0.1 * depth))
        depths[bid] = depth
        p_scores[bid] = ps + lp
        branches.append(
            CandidateBranch(
                branch_id=bid,
                parent_id=pid,
                token_id=int(rng.integers(1, 50000)),
                source=TREE_PRUNER_SOURCES[bid % len(TREE_PRUNER_SOURCES)],
                log_prob=lp,
                depth=depth,
                prefix_match_len=int(rng.integers(0, 12)),
                token_recurrence=float(rng.uniform(0.0, 6.0)),
                local_entropy=float(rng.uniform(0.1, 4.0)),
                sibling_rank=sr,
                parent_score=ps,
                length_ratio=float(rng.uniform(0.2, 1.5)),
            )
        )
    return branches


def _assert_parent_closure(all_branches: list[CandidateBranch], kept: tuple[CandidateBranch, ...] | list[CandidateBranch]) -> None:
    all_ids = {b.branch_id for b in all_branches}
    kept_ids = {b.branch_id for b in kept}
    seen_so_far: set[int] = set()
    for b in kept:
        if b.parent_id is not None and b.parent_id in all_ids:
            assert b.parent_id in kept_ids, f'orphan child {b.branch_id} missing parent {b.parent_id}'
            assert b.parent_id in seen_so_far, f'parent {b.parent_id} must precede child {b.branch_id}'
        seen_so_far.add(b.branch_id)


def test_featurize_candidate_branches_shape_sources_and_bounds():
    branches = _make_tree(TREE_MAX_BRANCHES)
    feats = featurize_candidate_branches(branches, context_entropy=1.4, accept_ema=0.72)
    assert feats.shape == (TREE_MAX_BRANCHES, TREE_FEAT_DIM)
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()

    # Source one-hot encoding across [0..3].
    for i, b in enumerate(branches):
        expected = np.zeros(4, dtype=np.float32)
        expected[TREE_PRUNER_SOURCES.index(b.source)] = 1.0
        np.testing.assert_array_equal(feats[i, :4], expected)

    # Empty input returns (0, 64) float32 cleanly.
    empty = featurize_candidate_branches([], context_entropy=1.0, accept_ema=0.5)
    assert empty.shape == (0, TREE_FEAT_DIM) and empty.dtype == np.float32

    # Strict prefix causality: adding a child or later sibling never mutates any parent feature.
    parents_only = [
        CandidateBranch(
            branch_id=0, parent_id=None, token_id=101, source='mtp',
            log_prob=-0.4, depth=0, prefix_match_len=2, token_recurrence=1.5,
            local_entropy=0.9, sibling_rank=0, parent_score=0.0, length_ratio=0.5,
        ),
        CandidateBranch(
            branch_id=1, parent_id=None, token_id=202, source='dflash2',
            log_prob=-1.2, depth=0, prefix_match_len=0, token_recurrence=0.2,
            local_entropy=2.1, sibling_rank=1, parent_score=0.0, length_ratio=0.5,
        ),
    ]
    with_children = parents_only + [
        CandidateBranch(
            branch_id=2, parent_id=0, token_id=303, source='ngram',
            log_prob=-0.1, depth=1, prefix_match_len=6, token_recurrence=4.0,
            local_entropy=0.3, sibling_rank=0, parent_score=-0.4, length_ratio=1.0,
        ),
        CandidateBranch(
            branch_id=3, parent_id=0, token_id=404, source='convcache',
            log_prob=-8.5, depth=3, prefix_match_len=1, token_recurrence=0.0,
            local_entropy=5.5, sibling_rank=1, parent_score=-0.4, length_ratio=1.8,
        ),
    ]
    f_before = featurize_candidate_branches(parents_only, context_entropy=1.3, accept_ema=0.65)
    f_after = featurize_candidate_branches(with_children, context_entropy=1.3, accept_ema=0.65)
    np.testing.assert_array_equal(f_before, f_after[:len(parents_only)])

    # Non-finite or negative structural inputs are rejected at the boundary.
    with pytest.raises(ValueError, match='finite'):
        featurize_candidate_branches(branches[:2], context_entropy=float('nan'))
    with pytest.raises(ValueError, match='depth'):
        featurize_candidate_branches([CandidateBranch(branch_id=0, depth=-1)])


def test_mlp_reference_shapes_and_weight_determinism():
    weights, calib = build_tree_pruner_weights_and_calib(n_samples=16, seed=99)
    assert calib.shape == (16, TREE_MAX_BRANCHES, 1, TREE_FEAT_DIM)
    assert calib.dtype == np.float32

    # NHWC, NCHW, and 2D forward paths agree within FP32 rounding.
    nhwc = calib[:1]
    nchw = np.transpose(nhwc, (0, 3, 1, 2))
    flat = nhwc[0, :, 0, :]
    y_nhwc = tree_pruner_mlp_forward(nhwc, weights)
    y_nchw = tree_pruner_mlp_forward(nchw, weights)
    y_flat = tree_pruner_mlp_forward(flat, weights)
    assert y_nhwc.shape == (1, TREE_MAX_BRANCHES, 1, 1)
    assert y_nchw.shape == (1, 1, TREE_MAX_BRANCHES, 1)
    assert y_flat.shape == (TREE_MAX_BRANCHES,)
    np.testing.assert_allclose(y_nhwc.reshape(-1), y_flat, atol=1e-6)
    np.testing.assert_allclose(y_nchw.reshape(-1), y_flat, atol=1e-6)

    # Default weights match the 300-sample build bit-for-bit (and 1024-sample compile).
    w_def = default_tree_pruner_weights()
    w_300, _ = build_tree_pruner_weights_and_calib(n_samples=300, seed=20261231)
    for k in ('w1', 'b1', 'w2', 'b2'):
        np.testing.assert_array_equal(getattr(w_def, k), getattr(w_300, k))


def test_onnx_export_checker_and_ort_fp32_parity(tmp_path: Path):
    pytest.importorskip('onnx')
    weights = default_tree_pruner_weights()
    onnx_path = tmp_path / 'draft_tree_pruner.onnx'
    report = export_tree_pruner_onnx(onnx_path, weights)
    assert onnx_path.is_file()
    assert report['passed'] is True
    assert report['opset'] == 13
    assert report['ir_version'] == 8
    assert report['max_abs_err'] <= 1e-4


def test_compile_tree_pruner_hef_a16_w16_contract(tmp_path: Path, monkeypatch):
    onnx_path = tmp_path / 'draft_tree_pruner.onnx'
    onnx_path.write_bytes(b'dummy-onnx')
    calib = np.zeros((32, TREE_MAX_BRANCHES, 1, TREE_FEAT_DIM), dtype=np.float32)

    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, 'hailo_sdk_client', sdk)
    runner = sdk.ClientRunner.return_value
    runner.compile.return_value = b'HEF-a16-w16-bytes'

    out_hef = tmp_path / 'draft_tree_pruner.hef'
    info = compile_tree_pruner_hef(onnx_path, calib, out_hef)
    sdk.ClientRunner.assert_called_once_with(hw_arch='hailo10h')
    runner.translate_onnx_model.assert_called_once_with(str(onnx_path), TREE_PRUNER_SLOT)
    script = runner.load_model_script.call_args.args[0]
    assert 'quantization_param(input_layer1, precision_mode=a16_w16)' in script
    assert 'quantization_param([conv1, conv2], precision_mode=a16_w16)' in script
    assert 'calibset_size=32' in script
    assert script.endswith(DFC_TREE_PRUNER_SCRIPT)
    assert out_hef.read_bytes() == b'HEF-a16-w16-bytes'
    assert info['precision_mode'] == 'a16_w16'
    assert info['hw_arch'] == 'hailo10h'
    assert info['calib_samples'] == 32


def test_parent_closure_invariant_and_deterministic_tie_breaking():
    # Deep high-scoring child whose ancestors have low scores must pull ancestors in.
    branches = [
        CandidateBranch(branch_id=10, parent_id=None, depth=0),
        CandidateBranch(branch_id=20, parent_id=10, depth=1),
        CandidateBranch(branch_id=30, parent_id=20, depth=2),
        CandidateBranch(branch_id=40, parent_id=None, depth=0),
        CandidateBranch(branch_id=50, parent_id=40, depth=1),
    ]
    scores = np.array([0.1, 0.2, 9.5, 2.0, 1.9], dtype=np.float32)

    kept, idxs = select_pruned_branches(branches, scores, keep_k=4)
    assert len(kept) == 4
    kept_ids = [b.branch_id for b in kept]
    assert {10, 20, 30, 40} == set(kept_ids)
    _assert_parent_closure(branches, kept)
    assert len(idxs) == 4

    # Budget too small (keep_k=2) for depth-2 chain (cost 3) skips it rather than orphaning!
    kept_small, _ = select_pruned_branches(branches, scores, keep_k=2)
    assert len(kept_small) == 2
    assert {40, 50} == {b.branch_id for b in kept_small}
    _assert_parent_closure(branches, kept_small)

    # Exact score ties break deterministically by (depth, branch_id).
    tied = [
        CandidateBranch(branch_id=5, parent_id=None, depth=0),
        CandidateBranch(branch_id=2, parent_id=None, depth=0),
        CandidateBranch(branch_id=9, parent_id=2, depth=1),
        CandidateBranch(branch_id=1, parent_id=None, depth=0),
    ]
    equal_scores = np.ones(len(tied), dtype=np.float32)
    k1, _ = select_pruned_branches(tied, equal_scores, keep_k=2)
    k2, _ = select_pruned_branches(tied, equal_scores, keep_k=2)
    assert [b.branch_id for b in k1] == [1, 2]
    assert k1 == k2

    # Cyclic parent links are rejected loudly.
    cyclic = [
        CandidateBranch(branch_id=1, parent_id=2, depth=0),
        CandidateBranch(branch_id=2, parent_id=1, depth=1),
    ]
    with pytest.raises(ValueError, match='cyclic'):
        select_pruned_branches(cyclic, np.array([1.0, 2.0], dtype=np.float32), keep_k=2)


def test_npu_draft_tree_pruner_batch64_single_usb_call_over_mock_hub(tmp_path: Path):
    sock_path = tmp_path / 'hailo-hub.sock'
    weights = default_tree_pruner_weights()
    branches = _make_tree(TREE_MAX_BRANCHES, seed=123)

    def infer_handler(slot: str, payload: bytes) -> bytes:
        assert slot == TREE_PRUNER_SLOT
        assert len(payload) == TREE_MAX_BRANCHES * TREE_FEAT_DIM * 4
        x_nhwc = np.frombuffer(payload, dtype='<f4').reshape(1, TREE_MAX_BRANCHES, 1, TREE_FEAT_DIM)
        y_nhwc = tree_pruner_mlp_forward(x_nhwc, weights)
        return y_nhwc.astype('<f4').tobytes()

    with _MockHubServer(sock_path, infer_handler) as srv:
        pruner = NpuDraftTreePruner(sock_path=sock_path, keep_k=16, weights=weights)
        res = pruner.prune(branches, context_entropy=1.2, accept_ema=0.68)

        assert res.backend == 'hailo-hub'
        assert res.fallback_reason is None
        assert res.infer_us == 310
        assert len(res.kept) == 16
        assert pruner.hub_calls == 1
        assert pruner.cpu_fallback_calls == 0
        # Strictly ONE CMD_INFER USB call for all 64 candidate branches!
        infer_calls = [c for c in srv.calls if c[0] == CMD_INFER and c[1] == TREE_PRUNER_SLOT]
        assert len(infer_calls) == 1
        assert infer_calls[0][2] == TREE_MAX_BRANCHES * TREE_FEAT_DIM * 4
        _assert_parent_closure(branches, res.kept)

        # Matches exact CPU reference scores and selection.
        ref_feats = featurize_candidate_branches(branches, context_entropy=1.2, accept_ema=0.68)
        ref_scores = tree_pruner_mlp_forward(ref_feats, weights)
        np.testing.assert_allclose(res.scores, ref_scores, atol=1e-5)
        ref_kept, _ = select_pruned_branches(branches, ref_scores, keep_k=16)
        assert res.kept == ref_kept


@pytest.mark.parametrize('fault', ['timeout', 'non_finite', 'bad_length', 'hub_error', 'missing_sock'])
def test_npu_draft_tree_pruner_fail_open_cpu_fallback(tmp_path: Path, fault: str):
    sock_path = tmp_path / 'hailo-hub.sock'
    weights = default_tree_pruner_weights()
    branches = _make_tree(24, seed=77)
    ref_feats = featurize_candidate_branches(branches, context_entropy=1.0, accept_ema=0.5)
    ref_scores = tree_pruner_mlp_forward(ref_feats, weights)
    ref_kept, _ = select_pruned_branches(branches, ref_scores, keep_k=8)

    if fault == 'missing_sock':
        pruner = NpuDraftTreePruner(sock_path=tmp_path / 'does-not-exist.sock', weights=weights)
        res = pruner.prune(branches, keep_k=8)
    else:
        def handler(_slot: str, _payload: bytes) -> bytes:
            if fault == 'non_finite':
                arr = np.full(TREE_MAX_BRANCHES, np.nan, dtype='<f4')
                return arr.tobytes()
            if fault == 'bad_length':
                return b'\x00' * 16
            return np.zeros(TREE_MAX_BRANCHES, dtype='<f4').tobytes()

        with _MockHubServer(sock_path, handler) as srv:
            if fault == 'timeout':
                srv.delay_s = 0.2
            elif fault == 'hub_error':
                srv.fail_status = 3
            pruner = NpuDraftTreePruner(
                sock_path=sock_path, timeout_ms=40 if fault == 'timeout' else 500, weights=weights,
            )
            res = pruner.prune(branches, keep_k=8)

    assert res.backend == 'cpu'
    assert res.fallback_reason is not None
    assert pruner.cpu_fallback_calls == 1
    assert res.kept == ref_kept
    np.testing.assert_allclose(res.scores, ref_scores, atol=1e-6)
    _assert_parent_closure(branches, res.kept)


def test_npu_draft_tree_pruner_padding_chunking_and_fail_closed(tmp_path: Path):
    sock_path = tmp_path / 'hailo-hub.sock'
    weights = default_tree_pruner_weights()

    def infer_handler(_slot: str, payload: bytes) -> bytes:
        x_nhwc = np.frombuffer(payload, dtype='<f4').reshape(1, TREE_MAX_BRANCHES, 1, TREE_FEAT_DIM)
        return tree_pruner_mlp_forward(x_nhwc, weights).astype('<f4').tobytes()

    with _MockHubServer(sock_path, infer_handler) as srv:
        pruner = NpuDraftTreePruner(sock_path=sock_path, weights=weights)

        # Empty input makes zero hub calls.
        empty_res = pruner.prune([], keep_k=8)
        assert empty_res.kept == () and empty_res.backend == 'empty'
        assert len(srv.calls) == 0

        # < 64 branches pads into a single USB call.
        small = _make_tree(12, seed=5)
        small_res = pruner.prune(small, keep_k=6)
        assert len(small_res.kept) == 6 and small_res.backend == 'hailo-hub'
        assert len(srv.calls) == 1
        _assert_parent_closure(small, small_res.kept)

        # > 64 branches chunks cleanly across 2 USB calls.
        large = _make_tree(80, seed=9)
        large_res = pruner.prune(large, keep_k=16)
        assert len(large_res.kept) == 16 and large_res.backend == 'hailo-hub'
        assert len(srv.calls) == 3  # 1 + 2
        _assert_parent_closure(large, large_res.kept)

        # fail_open=False surfaces hub faults directly.
        srv.fail_status = 3
        strict = NpuDraftTreePruner(sock_path=sock_path, weights=weights, fail_open=False)
        with pytest.raises(RuntimeError, match='injected hub error'):
            strict.prune(small, keep_k=4)


def test_hybrid_drafter_prune_draft_tree_integration(tmp_path: Path):
    sock_path = tmp_path / 'hailo-hub.sock'
    weights = default_tree_pruner_weights()
    branches = _make_tree(40, seed=314)

    def infer_handler(_slot: str, payload: bytes) -> bytes:
        x_nhwc = np.frombuffer(payload, dtype='<f4').reshape(1, TREE_MAX_BRANCHES, 1, TREE_FEAT_DIM)
        return tree_pruner_mlp_forward(x_nhwc, weights).astype('<f4').tobytes()

    with _MockHubServer(sock_path, infer_handler):
        pruner = NpuDraftTreePruner(sock_path=sock_path, weights=weights)
        kept = prune_draft_tree(branches, keep_k=8, pruner=pruner)
        assert len(kept) == 8
        assert pruner.last_backend == 'hailo-hub'
        _assert_parent_closure(branches, kept)

    # Without explicit pruner, defaults cleanly (fails open to CPU when hub socket is absent).
    kept_default = prune_draft_tree(branches, keep_k=8)
    assert len(kept_default) == 8
    _assert_parent_closure(branches, kept_default)

    # Pure-Python fallback handles duck-typed candidates and preserves parent closure.
    class _Duck:
        def __init__(self, branch_id: int, parent_id: int | None, log_prob: float, depth: int):
            self.branch_id = branch_id
            self.parent_id = parent_id
            self.log_prob = log_prob
            self.parent_score = 0.0
            self.depth = depth

    ducks = [_Duck(0, None, -5.0, 0), _Duck(1, 0, -0.1, 1), _Duck(2, None, -1.0, 0)]
    kept_ducks = prune_draft_tree(ducks, keep_k=2)
    assert [d.branch_id for d in kept_ducks] == [0, 1]
    assert prune_draft_tree([], keep_k=8) == []
    assert prune_draft_tree(ducks, keep_k=0) == []

    # Permutation invariance with non-finite scores: every permutation of [-5, NaN, -1]
    # selects the exact same winner (-1) and exact same top-2 ([-1, -5]) ahead of NaN.
    nan_ducks = [
        _Duck(10, None, -5.0, 0),
        _Duck(20, None, float('nan'), 0),
        _Duck(30, None, -1.0, 0),
    ]
    for perm in permutations(nan_ducks):
        assert [d.branch_id for d in prune_draft_tree(perm, keep_k=1)] == [30]
        assert [d.branch_id for d in prune_draft_tree(perm, keep_k=2)] == [30, 10]
        assert [d.branch_id for d in prune_draft_tree(perm, keep_k=3)] == [30, 10, 20]
