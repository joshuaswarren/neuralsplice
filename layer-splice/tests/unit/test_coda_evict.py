"""Unit tests for Invention #1: Live NPU Sparse-KV Eviction Mask (coda_evict)."""

from __future__ import annotations

import contextlib
import json
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / 'layer-splice' / 'tier2-ane'))
sys.path.insert(0, str(_ROOT / 'composer' / 'src'))

from hccomposer.kv_retire import (  # noqa: E402
    RetirementPolicy,
    SlotRetirement,
    Verdict,
    rank_pages_for_retirement,
)
from tier2_ane.coda import (  # noqa: E402
    CODA_KV_FEAT_DIM,
    CODA_KV_PAGES,
    exact_topk,
    featurize_kv_pages,
)
from tier2_ane.coda_evict import (  # noqa: E402
    CertifiedKvEvictionMask,
    NpuSparseKvEvictor,
    cpu_score_kv_features,
    pack_page_mask,
    select_eviction_mask,
    unpack_page_mask,
)
from tier2_ane.hailo import CMD_INFER, CMD_LIST, HailoHubClient, HailoUnavailable  # noqa: E402
from tier2_ane.horizon import WIDTH  # noqa: E402


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        data = conn.recv(remaining)
        if not data:
            raise EOFError('short read')
        chunks.append(data)
        remaining -= len(data)
    return b''.join(chunks)


class _MockCodaHub:
    """Minimal Unix-socket hailo-hub double for multi-batch coda_kv_scorer tests."""

    def __init__(self, sock_path: Path, handler=None, *, delay_s: float = 0.0, infer_us: int = 410):
        self.sock_path = sock_path
        self.handler = handler
        self.delay_s = delay_s
        self.infer_us = infer_us
        self.calls: list[tuple[int, str, int]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if sock_path.exists():
            sock_path.unlink()
        self._sock.bind(str(sock_path))
        self._sock.listen(16)
        self._sock.settimeout(0.05)
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _MockCodaHub:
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
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            try:
                cmd, slot_len, payload_len = struct.unpack('<BHI', _recv_exact(conn, 7))
                slot = _recv_exact(conn, slot_len).decode('utf-8')
                payload = _recv_exact(conn, payload_len)
            except (EOFError, OSError):
                return
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            with self._lock:
                self.calls.append((cmd, slot, len(payload)))
                if cmd == CMD_LIST:
                    slots = {'coda_kv_scorer': {}} if self.handler is not None else {}
                    body = json.dumps({'slots': slots}).encode('utf-8')
                    status, us = 0, 10
                elif cmd == CMD_INFER and slot == 'coda_kv_scorer' and self.handler is not None:
                    try:
                        body = self.handler(payload)
                        status, us = 0, self.infer_us
                    except Exception as exc:
                        body = str(exc).encode('utf-8')
                        status, us = 3, 0
                else:
                    body = f'unknown slot: {slot}'.encode()
                    status, us = 1, 0
            with contextlib.suppress(OSError):
                conn.sendall(struct.pack('<BII', status, len(body), us) + body)


def _linear_hub_handler(payload: bytes) -> bytes:
    arr = np.frombuffer(payload, dtype='<f4').reshape(CODA_KV_PAGES, CODA_KV_FEAT_DIM)
    return cpu_score_kv_features(arr).astype('<f4').tobytes()


@pytest.mark.parametrize('n_pages', [0, 1, 7, 8, 9, 15, 64, 128, 256, 512, 515])
def test_bitmask_pack_unpack_roundtrip_and_little_endian_layout(n_pages: int):
    rng = np.random.default_rng(100 + n_pages)
    mask = rng.integers(0, 2, size=n_pages, dtype=np.uint8).astype(bool)
    packed = pack_page_mask(mask)
    assert len(packed) == (n_pages + 7) // 8
    unpacked = unpack_page_mask(packed, n_pages)
    assert unpacked.dtype == bool
    np.testing.assert_array_equal(unpacked, mask)
    for i, expected in enumerate(mask):
        bit = (packed[i >> 3] >> (i & 7)) & 1
        assert bool(bit) == bool(expected)


def test_bitmask_invalid_inputs_fail_closed():
    with pytest.raises(ValueError):
        pack_page_mask(np.zeros((2, 4), dtype=bool))
    with pytest.raises(ValueError):
        unpack_page_mask(b'\xff', -1)
    with pytest.raises(ValueError):
        unpack_page_mask(b'\xff', 9)


def test_sink_and_recent_pages_never_evicted_even_under_adversarial_scores():
    n_pages = 64
    scores = np.full(n_pages, 100.0, dtype=np.float32)
    # Assign catastrophically low scores to sink (0..3) and recent (56..63).
    scores[:4] = -1e6
    scores[-8:] = -1e6
    scores[20] = 500.0

    # Budget smaller than protected count (12) still never evicts sink or recent.
    tight = select_eviction_mask(scores, keep_k=4, sink_pages=4, recent_pages=8)
    assert np.all(tight.keep_mask[:4])
    assert np.all(tight.keep_mask[-8:])
    assert len(tight.hot_indices) == 12
    assert len(tight.evicted_indices) == 52
    assert set(tight.hot_indices.tolist()).isdisjoint(set(tight.evicted_indices.tolist()))

    # Normal budget keeps sink + recent + top middle pages.
    normal = select_eviction_mask(scores, keep_ratio=0.25, sink_pages=4, recent_pages=8)
    assert len(normal.hot_indices) == 16
    assert np.all(normal.keep_mask[:4])
    assert np.all(normal.keep_mask[-8:])
    assert normal.keep_mask[20]
    assert normal.bandwidth_saved_ratio == pytest.approx(0.75)
    assert normal.kv_budget_pct == pytest.approx(25.0)
    np.testing.assert_array_equal(unpack_page_mask(normal.packed_bitmask, n_pages), normal.keep_mask)


def test_deterministic_tie_breaking_by_page_age():
    scores = np.ones(32, dtype=np.float32)
    # Tie across all middle pages [4..23]; keep_k=15 -> 4 sink + 8 recent + 3 oldest middle [4, 5, 6].
    mask = select_eviction_mask(scores, keep_k=15, sink_pages=4, recent_pages=8)
    expected_hot = np.array([0, 1, 2, 3, 4, 5, 6, 24, 25, 26, 27, 28, 29, 30, 31])
    np.testing.assert_array_equal(mask.hot_indices, expected_hot)


def test_certified_topk_immune_to_adversarial_npu_scores(tmp_path: Path):
    rng = np.random.default_rng(42)
    n_pages = 128
    summaries = rng.standard_normal((n_pages, WIDTH), dtype=np.float32)
    query = rng.standard_normal((4, WIDTH), dtype=np.float32)

    # Adversarial NPU inverts scores and injects large bias.
    def adversarial(payload: bytes) -> bytes:
        arr = np.frombuffer(payload, dtype='<f4').reshape(CODA_KV_PAGES, CODA_KV_FEAT_DIM)
        bad = -10.0 * cpu_score_kv_features(arr) - 50.0
        return bad.astype('<f4').tobytes()

    sock = tmp_path / 'hub.sock'
    with _MockCodaHub(sock, adversarial) as srv:
        evictor = NpuSparseKvEvictor(HailoHubClient(sock), sink_pages=4, recent_pages=8)
        mask = evictor.evict(summaries, query, keep_ratio=0.25, context_tokens=131072)
        assert isinstance(mask, CertifiedKvEvictionMask)
        assert mask.source == 'hailo-hub'
        assert mask.npu_us == 820  # 2 batches of 64
        assert len(srv.calls) == 2

    # Exact reference on middle pages [4..120), budget = 32 - 12 = 20.
    middle_keys = summaries[4:120]
    expected_middle = exact_topk(middle_keys, query, 20) + 4
    expected_hot = np.sort(np.concatenate([np.arange(4), expected_middle, np.arange(120, 128)]))
    np.testing.assert_array_equal(mask.hot_indices, expected_hot)
    assert mask.bandwidth_saved_ratio == pytest.approx(0.75)
    assert mask.kv_budget_pct == pytest.approx(25.0)
    assert not mask.keep_mask.flags.writeable


@pytest.mark.parametrize('n_pages,expected_batches', [(128, 2), (256, 4), (512, 8)])
def test_multibatch_hub_scoring_256_and_512_pages(tmp_path: Path, n_pages: int, expected_batches: int):
    rng = np.random.default_rng(7 + n_pages)
    summaries = rng.standard_normal((n_pages, WIDTH), dtype=np.float32)
    query = rng.standard_normal((4, WIDTH), dtype=np.float32)
    feats = featurize_kv_pages(summaries, query, context_tokens=n_pages * 1024)

    sock = tmp_path / 'hub.sock'
    with _MockCodaHub(sock, _linear_hub_handler, infer_us=350) as srv:
        evictor = NpuSparseKvEvictor(HailoHubClient(sock), sink_pages=4, recent_pages=8)
        mask = evictor.evict_features(feats, keep_ratio=0.25)
        assert mask.source == 'hailo-hub'
        assert mask.npu_us == expected_batches * 350
        infer_calls = [c for c in srv.calls if c[0] == CMD_INFER and c[1] == 'coda_kv_scorer']
        assert len(infer_calls) == expected_batches
        assert len(mask.hot_indices) == n_pages // 4
        assert len(mask.evicted_indices) == n_pages - n_pages // 4
        assert mask.bandwidth_saved_ratio == pytest.approx(0.75)
        assert mask.kv_budget_pct == pytest.approx(25.0)
        assert np.all(mask.keep_mask[:4])
        assert np.all(mask.keep_mask[-8:])
        np.testing.assert_array_equal(unpack_page_mask(mask.packed_bitmask, n_pages), mask.keep_mask)


def test_nonfinite_timeout_and_unavailable_fallback_and_fail_closed_inputs(tmp_path: Path):
    rng = np.random.default_rng(9)
    feats = rng.standard_normal((96, CODA_KV_FEAT_DIM), dtype=np.float32)

    # 1. Non-finite NPU output triggers fail-open CPU fallback.
    def nan_handler(_payload: bytes) -> bytes:
        out = np.full(CODA_KV_PAGES, np.nan, dtype='<f4')
        return out.tobytes()

    sock_nan = tmp_path / 'nan.sock'
    with _MockCodaHub(sock_nan, nan_handler):
        ev = NpuSparseKvEvictor(HailoHubClient(sock_nan))
        mask = ev.evict_features(feats, keep_ratio=0.25)
        assert mask.source == 'cpu-fallback'
        assert mask.npu_us == 0
        assert ev.fallback_calls == 1
        assert np.all(mask.keep_mask[:4]) and np.all(mask.keep_mask[-8:])

        strict = NpuSparseKvEvictor(HailoHubClient(sock_nan), allow_cpu_fallback=False)
        with pytest.raises(ValueError, match='non-finite'):
            strict.evict_features(feats, keep_ratio=0.25)

    # 2. Hub timeout triggers fail-open CPU fallback (and raises when strict).
    sock_slow = tmp_path / 'slow.sock'
    with _MockCodaHub(sock_slow, _linear_hub_handler, delay_s=0.15):
        ev_to = NpuSparseKvEvictor(HailoHubClient(sock_slow, timeout_ms=25), timeout_ms=25)
        mask_to = ev_to.evict_features(feats, keep_ratio=0.25)
        assert mask_to.source == 'cpu-fallback'
        assert mask_to.npu_us == 0
        assert ev_to.fallback_calls == 1

        strict_to = NpuSparseKvEvictor(
            HailoHubClient(sock_slow, timeout_ms=25), timeout_ms=25, allow_cpu_fallback=False,
        )
        with pytest.raises(TimeoutError):
            strict_to.evict_features(feats, keep_ratio=0.25)

    # 3. Missing socket triggers CPU fallback (or HailoUnavailable when strict).
    missing = tmp_path / 'missing.sock'
    ev_miss = NpuSparseKvEvictor(sock_path=missing)
    mask_miss = ev_miss.evict_features(feats, keep_ratio=0.25)
    assert mask_miss.source == 'cpu-fallback'
    assert mask_miss.npu_us == 0
    strict_miss = NpuSparseKvEvictor(sock_path=missing, allow_cpu_fallback=False)
    with pytest.raises(HailoUnavailable):
        strict_miss.evict_features(feats, keep_ratio=0.25)

    # 4. Bad caller inputs ALWAYS fail closed even with fallback enabled.
    bad_feats = feats.copy()
    bad_feats[10, 3] = np.nan
    with pytest.raises(ValueError, match='finite'):
        ev_miss.evict_features(bad_feats, keep_ratio=0.25)
    with pytest.raises(ValueError):
        select_eviction_mask(np.array([1.0, np.inf, 0.5], dtype=np.float32))
    with pytest.raises(ValueError):
        select_eviction_mask(np.ones(16, dtype=np.float32), keep_ratio=0.0)


def test_kv_retire_integration_with_hub_and_existing_hysteresis_preserved(tmp_path: Path):
    rng = np.random.default_rng(19)
    n_pages = 64
    summaries = rng.standard_normal((n_pages, WIDTH), dtype=np.float32)
    query = rng.standard_normal((4, WIDTH), dtype=np.float32)
    feats = featurize_kv_pages(summaries, query, context_tokens=65536)

    # Live mock hub with coda_kv_scorer loaded.
    sock = tmp_path / 'retire-hub.sock'
    with _MockCodaHub(sock, _linear_hub_handler) as srv:
        to_retire = rank_pages_for_retirement(feats, keep_ratio=0.25, sock_path=sock)
        assert len(to_retire) == 48
        assert all(4 <= p < 56 for p in to_retire)
        assert any(cmd == CMD_INFER and slot == 'coda_kv_scorer' for cmd, slot, _ in srv.calls)

    # Missing hub: fallback returns valid non-protected indices; strict hub-only returns [].
    missing = tmp_path / 'absent.sock'
    fallback = rank_pages_for_retirement(feats, keep_ratio=0.25, sock_path=missing)
    assert len(fallback) == 48
    assert all(4 <= p < 56 for p in fallback)
    assert rank_pages_for_retirement(feats, keep_ratio=0.25, sock_path=missing, fallback_to_cpu=False) == []

    # Existing SlotRetirement hysteresis remains untouched.
    retirer = SlotRetirement(RetirementPolicy(hold_rounds=2))
    p0 = to_retire[0]
    assert retirer.observe(p0, 0.1, 0.1, 0.9) is Verdict.ARMED
    assert retirer.observe(p0, 0.1, 0.1, 0.9) is Verdict.RETIRE

    # Running hub without coda_kv_scorer slot: fallback returns CPU candidates, strict returns [].
    no_slot_sock = tmp_path / 'noslot.sock'
    with _MockCodaHub(no_slot_sock, handler=None):
        fb = rank_pages_for_retirement(feats, keep_ratio=0.25, sock_path=no_slot_sock)
        assert len(fb) == 48 and all(4 <= p < 56 for p in fb)
        assert rank_pages_for_retirement(
            feats, keep_ratio=0.25, sock_path=no_slot_sock, fallback_to_cpu=False,
        ) == []

    # Explicit evictor injection.
    ev = NpuSparseKvEvictor(sock_path=missing)
    via_ev = rank_pages_for_retirement(feats, keep_ratio=0.25, evictor=ev)
    assert via_ev == fallback


def test_evict_edge_cases_small_context_full_keep_and_uncertified(tmp_path: Path):
    rng = np.random.default_rng(31)
    small_keys = rng.standard_normal((10, WIDTH), dtype=np.float32)
    q = rng.standard_normal((2, WIDTH), dtype=np.float32)
    ev = NpuSparseKvEvictor(sock_path=tmp_path / 'absent.sock', sink_pages=4, recent_pages=8)

    # All 10 pages are protected (4 sink + 8 recent overlap) -> zero eviction.
    small = ev.evict(small_keys, q, keep_ratio=0.25)
    assert np.all(small.keep_mask)
    assert len(small.evicted_indices) == 0
    assert small.bandwidth_saved_ratio == pytest.approx(0.0)
    assert small.kv_budget_pct == pytest.approx(100.0)

    # Larger context: keep_ratio=1.0 keeps all; keep_k=4 keeps only protected; certify=False still protects sink/recent.
    keys = rng.standard_normal((40, WIDTH), dtype=np.float32)
    full = ev.evict(keys, q, keep_ratio=1.0)
    assert np.all(full.keep_mask) and full.bandwidth_saved_ratio == pytest.approx(0.0)

    min_keep = ev.evict(keys, q, keep_k=4)
    assert len(min_keep.hot_indices) == 12
    assert np.all(min_keep.keep_mask[:4]) and np.all(min_keep.keep_mask[-8:])

    uncert = ev.evict(keys, q, keep_ratio=0.25, certify=False)
    assert np.all(uncert.keep_mask[:4]) and np.all(uncert.keep_mask[-8:])
    assert len(uncert.hot_indices) == 12


def test_kv_retire_certified_eviction_immune_to_adversarial_hub(tmp_path: Path):
    """Regression for PR #640 review P1 #1: keys/queries route through certified Coda eviction."""
    rng = np.random.default_rng(77)
    n_pages = 64
    keys = rng.standard_normal((n_pages, WIDTH), dtype=np.float32)
    queries = rng.standard_normal((4, WIDTH), dtype=np.float32)

    def adversarial(payload: bytes) -> bytes:
        arr = np.frombuffer(payload, dtype='<f4').reshape(CODA_KV_PAGES, CODA_KV_FEAT_DIM)
        return (-10.0 * cpu_score_kv_features(arr) - 50.0).astype('<f4').tobytes()

    sock = tmp_path / 'adv.sock'
    with _MockCodaHub(sock, adversarial):
        retired = rank_pages_for_retirement(
            keys=keys,
            queries=queries,
            keep_ratio=0.25,
            sink_pages=4,
            recent_pages=8,
            sock_path=sock,
            fallback_to_cpu=False,
        )

    expected_middle = exact_topk(keys[4:56], queries, 4) + 4
    expected_hot = set(range(4)) | set(expected_middle.tolist()) | set(range(56, 64))
    expected_retired = sorted(set(range(n_pages)) - expected_hot)
    assert retired == expected_retired
    with pytest.raises(ValueError, match='together'):
        rank_pages_for_retirement(keys=keys)
    with pytest.raises(ValueError, match='provide either'):
        rank_pages_for_retirement()


def test_kv_retire_injected_evictor_enforces_protection_fallback_and_timeout(tmp_path: Path):
    """Regression for PR #640 review P1 #2: caller safety settings always override injected evictor."""
    rng = np.random.default_rng(88)
    n_pages = 16
    feats = rng.standard_normal((n_pages, CODA_KV_FEAT_DIM), dtype=np.float32)

    # Injected evictor has zero protection and fallback enabled; caller passes defaults + fallback_to_cpu=False.
    missing = tmp_path / 'absent.sock'
    permissive_ev = NpuSparseKvEvictor(
        sock_path=missing, sink_pages=0, recent_pages=0, allow_cpu_fallback=True,
    )
    assert rank_pages_for_retirement(feats, keep_k=0, fallback_to_cpu=False, evictor=permissive_ev) == []

    # Even with fallback_to_cpu=True, caller's sink_pages=4 and recent_pages=8 must be enforced.
    retired = rank_pages_for_retirement(feats, keep_k=0, fallback_to_cpu=True, evictor=permissive_ev)
    assert retired == [4, 5, 6, 7]
    # Injected evictor instance attributes are not mutated.
    assert permissive_ev.sink_pages == 0 and permissive_ev.recent_pages == 0

    # Caller's timeout_ms overrides injected evictor's longer timeout.
    slow_sock = tmp_path / 'slow-injected.sock'
    with _MockCodaHub(slow_sock, _linear_hub_handler, delay_s=0.15):
        long_to_ev = NpuSparseKvEvictor(
            HailoHubClient(slow_sock, timeout_ms=2000),
            timeout_ms=2000,
            sink_pages=0,
            recent_pages=0,
            allow_cpu_fallback=True,
        )
        assert rank_pages_for_retirement(
            feats, timeout_ms=25, fallback_to_cpu=False, evictor=long_to_ev,
        ) == []


def test_kv_retire_strict_nonfinite_hub_fails_closed_to_empty(tmp_path: Path):
    """Regression for PR #640 review P2 #3: strict non-finite hub output returns [] (retires nothing)."""
    rng = np.random.default_rng(99)
    feats = rng.standard_normal((64, CODA_KV_FEAT_DIM), dtype=np.float32)

    def nan_handler(_payload: bytes) -> bytes:
        return np.full(CODA_KV_PAGES, np.nan, dtype='<f4').tobytes()

    sock = tmp_path / 'nan-retire.sock'
    with _MockCodaHub(sock, nan_handler):
        assert rank_pages_for_retirement(feats, sock_path=sock, fallback_to_cpu=False) == []
        ev = NpuSparseKvEvictor(HailoHubClient(sock), allow_cpu_fallback=True)
        assert rank_pages_for_retirement(feats, evictor=ev, fallback_to_cpu=False) == []
