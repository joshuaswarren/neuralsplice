"""layersplice.lsp1py — ctypes shim over liblsp1.so against the frozen ABI.

Two contracts get tested, not re-implemented: (1) the shim marshals the C API
correctly (round-trip, EOS, peek/ack backpressure, skip_existing), and
(2) the C impl and the pure-Python mailbox.py are wire-identical in both
directions (py-producer -> C-consumer and back).
"""

import ctypes
import os
import struct
import threading
from pathlib import Path

import pytest

pytest.importorskip("layersplice.lsp1py", reason="liblsp1.so not built")

from layersplice import lsp1py, mailbox as mb

pytestmark = pytest.mark.usefixtures("private_shm")


@pytest.fixture(scope="module")
def _lib():
    try:
        return lsp1py.lib()
    except OSError as e:
        pytest.skip(f"liblsp1.so unavailable: {e}")


def _mk(session, name="ch", cap=4096, dtype=lsp1py.LSP1_DTYPE_FP32):
    lsp1py.session_dir(session)
    return lsp1py.Channel.create(
        lsp1py.channel_path(session, name), name, cap, dtype, 3)


def test_session_paths(_lib, monkeypatch):
    monkeypatch.delenv("LSP1_SHM_DIR", raising=False)
    # Linux defaults to /dev/shm; macOS defaults to /tmp (mailbox.py parity).
    base = b"/tmp" if os.uname().sysname == "Darwin" else b"/dev/shm"
    d = lsp1py.session_dir("lspy_paths")
    assert d == base + b"/layersplice-lspy_paths"
    p = lsp1py.channel_path("lspy_paths", "a2b")
    assert p == base + b"/layersplice-lspy_paths/a2b.shm"


def test_session_dir_env_override(_lib, monkeypatch, tmp_path):
    # C impl honors LSP1_SHM_DIR on Linux too (mailbox.py/Zig parity).
    monkeypatch.setenv("LSP1_SHM_DIR", str(tmp_path))
    assert lsp1py.session_dir("envsess") == str(tmp_path).encode() + b"/layersplice-envsess"
    monkeypatch.delenv("LSP1_SHM_DIR")
    base = b"/tmp" if os.uname().sysname == "Darwin" else b"/dev/shm"
    assert lsp1py.session_dir("envsess") == base + b"/layersplice-envsess"


@pytest.mark.skipif(not Path("/proc/self/maps").exists(), reason="Linux mapping accounting")
def test_unpublished_channel_does_not_leak_mappings_or_fds(_lib, tmp_path):
    path = tmp_path / "unpublished"
    path.write_bytes(bytes(4100))
    with pytest.raises(OSError):
        lsp1py.Channel.open(str(path), timeout_s=0.01)
    assert str(path) not in Path("/proc/self/maps").read_text()
    # The requested size is outside the signed off_t domain.
    with pytest.raises(OSError):
        lsp1py.Channel.create(str(path), "huge", 1 << 63, lsp1py.LSP1_DTYPE_FP32, 1)
    assert path not in {fd.resolve() for fd in Path("/proc/self/fd").iterdir()}


def test_roundtrip_frames_and_eos(_lib):
    prod = _mk("lspy_rt")
    cons = lsp1py.Channel.open(lsp1py.channel_path("lspy_rt", "ch"),
                               timeout_s=10)
    got = []

    def reader():
        while True:
            data, shape, flags = cons.consume(timeout_s=10)
            if flags & lsp1py.LSP1_END_OF_SESSION:
                return
            got.append((data, shape, flags))

    t = threading.Thread(target=reader)
    t.start()
    for i in range(5):
        payload = struct.pack("<6f", *[float(i + j) for j in range(6)])
        prod.produce(payload, shape=(1, 2, 3))
    prod.produce(b"\x00" * 4, shape=(1, 1, 1), end=True)
    t.join(timeout=15)
    assert not t.is_alive()
    assert len(got) == 5
    for i, (data, shape, flags) in enumerate(got):
        assert shape == (1, 2, 3)
        assert flags == 0
        assert struct.unpack("<6f", data) == tuple(
            float(i + j) for j in range(6))


def test_peek_zero_copy_then_ack(_lib):
    prod = _mk("lspy_zc")
    cons = lsp1py.Channel.open(lsp1py.channel_path("lspy_zc", "ch"),
                               timeout_s=10)
    payload = struct.pack("<4I", 9, 8, 7, 6)
    prod.produce(payload, shape=(1, 1, 4))
    assert cons.wait(5.0)
    view, shape, flags = cons.peek()
    assert shape == (1, 1, 4)
    assert bytes(view) == payload
    cons.ack()
    # the ack released the slot; the next produce must not block
    prod.produce(payload, shape=(1, 1, 4))


def test_kv_export_pads_a_3dim_kshape_to_the_wire_header(_lib):
    """ls_worker_gpu ships KV records as shape=(*kshape, 0): on a 3-dim
    engine kshape (emmy/sglang/vllm yield (n_kv, ntok, head_dim)) that was a
    4-dim declaration the produce guard now refuses, dropping the whole KV
    export. The caller pads to three dims instead, so a 3-dim kshape crosses
    the wire with shape and payload intact."""
    prod = _mk("lspy_kv3", cap=1 << 17)
    cons = lsp1py.Channel.open(lsp1py.channel_path("lspy_kv3", "ch"),
                               timeout_s=10)
    for kshape in ((8, 16, 64), (1, 4096)):
        wire = tuple(kshape) + (0,) * (3 - len(kshape))
        assert len(wire) == 3
        # peek() sizes the view by prod of the *nonzero* dims * dtype
        # (a padding 0 keeps the record at the real tensor size), so the
        # payload is exactly that span.
        n = 4
        for d in wire:
            n *= d or 1
        payload = bytes(i % 251 for i in range(n))
        prod.produce(payload, shape=wire)
        assert cons.wait(5.0)
        view, shape, _flags = cons.peek()
        assert shape == wire
        assert bytes(view) == payload
        cons.ack()


def test_respawn_resumes_after_ack_without_skipping_pending(_lib):
    sid = f"resume{os.getpid()}"
    with _mk(sid) as prod:
        prod.produce(b"prev", shape=(1, 1, 1))
        with lsp1py.Channel.attach(sid, "ch") as first:
            assert first.consume(timeout_s=1)[0] == b"prev"
        with lsp1py.Channel.attach(sid, "ch") as replacement:
            assert not replacement.wait(0.01)
        reader = mb.ChannelReader.open(sid, "ch")
        with pytest.raises(TimeoutError):
            reader.peek(10_000_000)
        reader.close()
        prod.produce(b"next", shape=(1, 1, 1))
        with lsp1py.Channel.attach(sid, "ch") as pending:
            assert pending.consume(timeout_s=1)[0] == b"next"


def test_skip_existing_cursor(_lib):
    """Repatriation-attach pattern: the takeover consumer sees only records
    produced after its open. The mid-stream record must still be acked by the
    outgoing consumer — a skipped-but-unacked slot stalls the producer, by
    ABI design."""
    prod = _mk("lspy_skip")
    old = lsp1py.Channel.open(lsp1py.channel_path("lspy_skip", "ch"),
                              timeout_s=10)
    prod.produce(b"one" * 8, shape=(1, 2, 3))  # 24 B = 6 fp32
    old.consume(timeout_s=5)  # delivered + acked
    prod.produce(b"two" * 8, shape=(1, 2, 3))  # in flight at attach time
    new = lsp1py.Channel.open(lsp1py.channel_path("lspy_skip", "ch"),
                              skip_existing=True, timeout_s=10)
    assert not new.wait(0.3)  # seq2 invisible to the takeover cursor
    old.consume(timeout_s=5)  # outgoing consumer owns+acks it
    prod.produce(b"tri" * 8, shape=(1, 2, 3))
    data, _, _ = new.consume(timeout_s=5)
    assert data == b"tri" * 8


def test_cross_impl_py_producer_c_consumer(_lib):
    """mailbox.py writer -> lsp1py reader: wire-identical ABI. Single-slot
    backpressure means the reader must drain each record before the next
    send returns — interleave produce/consume here."""
    sid = "lspy_x_p2c"
    mb.session_dir(sid)
    mb.ChannelWriter.create(sid, "ch", (1, 3, 4), "fp32")
    w = mb.ChannelWriter.attach(sid, "ch", timeout_s=10)
    r = lsp1py.Channel.attach(sid, "ch", timeout_s=10)
    w.send_frame(struct.pack("<12f", *range(12)), (1, 3, 4), 0)
    data, shape, flags = r.consume(5.0)
    assert shape == (1, 3, 4)
    assert struct.unpack("<12f", data) == tuple(range(12))
    w.send_frame(b"\x00" * 4, (1, 1, 1), mb.FLAG_END_OF_SESSION)
    _d, _s, f2 = r.consume(5.0)
    assert f2 & lsp1py.LSP1_END_OF_SESSION


def test_prompt_progress_is_the_word_the_door_reads(_lib):
    """ls-worker-llamacpp reports with the C call and the door reads offset 56 (ABI.md) in Zig. If they disagree,
    a 240K prompt ends in a 504 again and every one-language test still passes."""
    path = Path(lsp1py.channel_path("lspy_progress", "ch").decode())
    report = _lib.lsp1_progress
    report.argtypes, report.restype = [ctypes.c_void_p], None
    with _mk("lspy_progress") as ch:
        before = path.read_bytes()[:mb.HEADER_SIZE]
        assert before[56:60] == bytes(4)
        for _ in range(3):
            report(ch._h)
        assert path.read_bytes()[:mb.HEADER_SIZE] == before[:56] + struct.pack("<I", 3) + before[60:]
        ch.produce(b"\0" * 4, (1, 1), 0)
        assert struct.unpack_from("<I", path.read_bytes(), 56) == (3,)  # a reply does not clear it
    with _mk("lspy_progress"):
        assert path.read_bytes()[56:60] == bytes(4)  # a replacement worker's channel starts over


def test_cross_impl_c_producer_py_consumer(_lib):
    """lsp1py writer -> mailbox.py reader: wire-identical ABI."""
    sid = "lspy_x_c2p"
    mb.session_dir(sid)
    mb.ChannelWriter.create(sid, "ch", (1, 2, 3), "fp32")
    p = lsp1py.Channel.attach(sid, "ch", timeout_s=10)
    r = mb.ChannelReader.open(sid, "ch", timeout_s=10)
    p.produce(struct.pack("<6f", *[0.5 * i for i in range(6)]),
              shape=(1, 2, 3))
    buf, shape, flags, end = r.recv_frame(int(5e9))
    assert shape == (1, 2, 3)
    assert struct.unpack("<6f", buf) == tuple(0.5 * i for i in range(6))
    p.produce(b"\x00" * 4, shape=(1, 1, 1), end=True)
    buf2, _s2, f2, e2 = r.recv_frame(int(5e9))
    assert e2 and f2 & mb.FLAG_END_OF_SESSION
