"""Cross-lane integration test wiring `NpuDraftTreePruner` into `hccomposer.hybrid_drafter.prune_draft_tree`."""

from __future__ import annotations

import contextlib
import socket
import struct
import sys
import threading
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / 'layer-splice' / 'tier2-ane'), str(_ROOT / 'composer' / 'src')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hccomposer.hybrid_drafter import prune_draft_tree
from tier2_ane.hailo import CMD_INFER
from tier2_ane.tree_pruner import (
    TREE_FEAT_DIM,
    TREE_MAX_BRANCHES,
    TREE_PRUNER_SLOT,
    TREE_PRUNER_SOURCES,
    CandidateBranch,
    NpuDraftTreePruner,
    default_tree_pruner_weights,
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


def _make_tree(n: int = 32) -> list[CandidateBranch]:
    rng = np.random.default_rng(2026)
    branches: list[CandidateBranch] = []
    depths: dict[int, int] = {}
    for bid in range(n):
        pid = None if bid < 4 else int(rng.integers(0, bid))
        depth = 0 if pid is None else depths[pid] + 1
        depths[bid] = depth
        branches.append(
            CandidateBranch(
                branch_id=bid,
                parent_id=pid,
                token_id=100 + bid,
                source=TREE_PRUNER_SOURCES[bid % len(TREE_PRUNER_SOURCES)],
                log_prob=float(-rng.exponential(0.7 + 0.1 * depth)),
                depth=depth,
                prefix_match_len=bid % 6,
                token_recurrence=float(bid % 4),
                local_entropy=1.0,
                sibling_rank=bid % 3,
                parent_score=0.0 if pid is None else -0.5,
                length_ratio=0.5,
            )
        )
    return branches


def test_real_npu_pruner_wires_into_hybrid_drafter_prune_draft_tree(tmp_path: Path):
    sock_path = tmp_path / 'hailo-hub.sock'
    weights = default_tree_pruner_weights()
    branches = _make_tree(32)
    stop = threading.Event()
    srv_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv_sock.bind(str(sock_path))
    srv_sock.listen(8)
    srv_sock.settimeout(0.05)

    def serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = srv_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                try:
                    cmd, slot_len, payload_len = struct.unpack('<BHI', _recv_exact(conn, 7))
                    slot = _recv_exact(conn, slot_len).decode('utf-8')
                    payload = _recv_exact(conn, payload_len)
                except (EOFError, OSError):
                    continue
                if cmd == CMD_INFER and slot == TREE_PRUNER_SLOT:
                    x = np.frombuffer(payload, dtype='<f4').reshape(1, TREE_MAX_BRANCHES, 1, TREE_FEAT_DIM)
                    body = tree_pruner_mlp_forward(x, weights).astype('<f4').tobytes()
                    resp = struct.pack('<BII', 0, len(body), 280) + body
                else:
                    body = b'unexpected'
                    resp = struct.pack('<BII', 1, len(body), 0) + body
                with contextlib.suppress(OSError):
                    conn.sendall(resp)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        pruner = NpuDraftTreePruner(sock_path=sock_path, weights=weights)
        kept = prune_draft_tree(branches, keep_k=8, pruner=pruner, context_entropy=1.2, accept_ema=0.7)
        assert len(kept) == 8
        assert pruner.last_backend == 'hailo-hub'
        assert pruner.hub_calls == 1
        kept_ids = {b.branch_id for b in kept}
        for b in kept:
            if b.parent_id is not None:
                assert b.parent_id in kept_ids
    finally:
        stop.set()
        thread.join(timeout=2.0)
        srv_sock.close()
        sock_path.unlink(missing_ok=True)

    # Also verify fail-open CPU fallback when NpuDraftTreePruner cannot reach the socket.
    offline = NpuDraftTreePruner(sock_path=tmp_path / 'absent.sock', weights=weights)
    kept_cpu = prune_draft_tree(branches, keep_k=8, pruner=offline, context_entropy=1.2, accept_ema=0.7)
    assert len(kept_cpu) == 8
    assert offline.last_backend == 'cpu'
    assert [b.branch_id for b in kept_cpu] == [b.branch_id for b in kept]
