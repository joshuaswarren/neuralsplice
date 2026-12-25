"""Mailbox unit tests: header layout, seq protocol, payload integrity, EOS."""

import os
import struct

import pytest

from layersplice import mailbox

SESS = "pytest-mailbox"
pytestmark = pytest.mark.usefixtures("private_shm")


def _open_pair(shape=(1, 1, 8), dtype="fp32"):
    w = mailbox.ChannelWriter.create(SESS, "a2b", shape, dtype)
    r = mailbox.ChannelReader.open(SESS, "a2b")
    return w, r


def test_header_layout():
    w, r = _open_pair()
    mm = w._v.mv
    assert struct.unpack_from("<I", mm, 0)[0] == mailbox.MAGIC
    assert struct.unpack_from("<I", mm, 4)[0] == mailbox.ABI_VERSION
    assert struct.unpack_from("<I", mm, 8)[0] == mailbox.DTYPE_FP32
    assert struct.unpack_from("<I", mm, 12)[0] == 3
    assert struct.unpack_from("<Q", mm, 16)[0] == 8 * 4
    assert mm[24:27] == b"a2b"
    assert struct.unpack_from("<III", mm, 192) == (1, 1, 8)
    # doorbells live on separate 64B lines
    assert 64 <= mailbox._OFF_WRITE_SEQ < 128 <= mailbox._OFF_READ_SEQ
    assert r.info.capacity == 32


def test_send_recv_roundtrip():
    w, r = _open_pair()
    payload = struct.pack("<8f", *range(8))
    w.send(payload)
    out, end = r.recv()
    assert bytes(out) == payload
    assert not end
    assert r._v.u32(mailbox._OFF_READ_SEQ) == 1


def test_seq_increments_and_backpressure():
    w, r = _open_pair()
    payload = struct.pack("<8f", *range(8))
    for i in range(1, 4):
        w.send(payload)
        out, _ = r.recv()
        assert r._v.u32(mailbox._OFF_READ_SEQ) == i


def test_payload_size_mismatch_refused():
    w, _r = _open_pair()
    with pytest.raises(ValueError, match="capacity"):
        w.send(b"\x00" * 12)


def test_end_of_session_flag():
    w, r = _open_pair()
    w.send(struct.pack("<8f", *range(8)))
    r.recv()
    w.finish()
    assert r._v.u32(mailbox._OFF_FLAGS) & mailbox.FLAG_END_OF_SESSION


def test_two_process_handoff():
    """Fork a consumer; verify payload + ordering across the process boundary."""
    w, _ = _open_pair(shape=(1, 1, 4))
    payload = struct.pack("<4f", 1.5, 2.5, 3.5, 4.5)
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        r = mailbox.ChannelReader.open(SESS, "a2b")
        got, end = r.recv()
        os.write(w_fd, bytes(got) + (b"E" if end else b"N"))
        os._exit(0)
    os.close(w_fd)
    w.send(payload)
    w.finish()
    got = os.read(r_fd, 17)
    os.waitpid(pid, 0)
    os.close(r_fd)
    assert got[:16] == payload


def test_frame_roundtrip_variable_shape():
    """send_frame/recv_frame carry per-record shape + flags under capacity."""
    w, r = _open_pair(shape=(1, 8, 4))
    small = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    w.send_frame(small, (1, 1, 4), flags=mailbox.FLAG_SEND_LOGITS)
    buf, shape, flags, end = r.recv_frame()
    assert buf == small
    assert shape == (1, 1, 4)
    assert flags == mailbox.FLAG_SEND_LOGITS
    assert not end
    full = struct.pack("<32f", *range(32))
    w.send_frame(full, (1, 8, 4))
    buf, shape, flags, _end = r.recv_frame()
    assert buf == full and shape == (1, 8, 4)
    assert flags & mailbox.FLAG_END_OF_SESSION == 0


def test_frame_over_capacity_refused():
    w, _r = _open_pair(shape=(1, 1, 8))
    with pytest.raises(ValueError, match="capacity"):
        w.send_frame(b"\x00" * 36, (1, 1, 9))


def test_create_refuses_shapes_the_header_cannot_carry():
    """The header stores one ndim word and only three shape words: a 4-dim
    shape wrote ndim=4 with a truncated 3-word dim list (readers then sized
    the payload by prod of the wrong shape), and a non-positive dim made
    _capacity <= 0, shrinking the file below HEADER_SIZE."""
    for bad in ((), (1, 1, 2, 4), (1, 0, 4), (1, -2, 4)):
        with pytest.raises(ValueError, match="shape"):
            mailbox.ChannelWriter.create(SESS, "bad-%s" % (bad,), bad, "u32")


def test_send_frame_refuses_shapes_the_record_cannot_carry():
    """A 4-dim record shape used to be min()'d to 3 dims on the wire: the
    reader's prod(shape)*dtype_size then under-read the payload and reshaped
    it to the wrong tensor with no error."""
    w, _r = _open_pair()
    with pytest.raises(ValueError, match="shape"):
        w.send_frame(struct.pack("<8f", *range(8)), (1, 1, 2, 4))
    with pytest.raises(ValueError, match="shape"):
        w.send_frame(struct.pack("<8f", *range(8)), (1, -1, 8))


def test_lsp1py_produce_refuses_shapes_the_record_cannot_carry():
    """The ctypes binding had the same silent truncation (dims[3:] dropped)
    plus a worse one: c_uint32 wraps a negative dim to ~4 billion, and the C
    peek then clamps nbytes to capacity, handing the consumer a garbage
    payload. The guard fires before lib() is touched, so no liblsp1.so is
    needed here."""
    from layersplice import lsp1py

    ch = lsp1py.Channel.__new__(lsp1py.Channel)
    ch._h = 0
    for bad in ((1, 1, 2, 4), (1, -1, 8)):
        with pytest.raises(ValueError, match="shape"):
            ch.produce(b"\x00" * 32, shape=bad)


def test_reader_skip_existing():
    """skip_existing seeds the cursor at the live write_seq: a consumer that
    joins mid-stream (the KV-repatriation handoff) ignores the pending record
    and sees only records produced after it opens. The prior consumer still
    acks what it read so the producer unblocks."""
    w, r1 = _open_pair()
    w.send(struct.pack("<8f", *range(8)))
    r2 = mailbox.ChannelReader.open(SESS, "a2b", skip_existing=True)
    out, _ = r1.recv()
    assert bytes(out) == struct.pack("<8f", *range(8))
    w.send(struct.pack("<8f", *[9.0] * 8))
    buf, _shape, _flags, _end = r2.recv_frame()
    assert buf == struct.pack("<8f", *[9.0] * 8)


def test_u32_dtype():
    w, r = _open_pair(shape=(1, 4), dtype="u32")
    payload = struct.pack("<4I", 10, 20, 30, 40)
    w.send_frame(payload, (1, 4))
    buf, shape, _flags, _end = r.recv_frame()
    assert buf == payload
    assert w.info.dtype == mailbox.DTYPE_U32


def test_skip_existing_releases_pending_slot():
    """A consumer joining mid-stream with skip_existing must ack the pending
    slot: otherwise the single-slot channel stays full and the producer wedges
    in _wait_slot_free forever (2-host in-leg takeover failure mode)."""
    w = mailbox.ChannelWriter.create(SESS, "a2b", (1, 4), "u32")
    w.send_frame(struct.pack("<4I", 1, 2, 3, 4), (1, 4))
    # slot is now full (wseq=1, rseq=0); a skip_existing join must release it
    r = mailbox.ChannelReader.open(SESS, "a2b", skip_existing=True)
    assert r._v.u32(mailbox._OFF_READ_SEQ) == 1
    # producer must be able to write immediately — would wedge before the fix
    w.send_frame(struct.pack("<4I", 5, 6, 7, 8), (1, 4),
                 deadline_ns=int(2e9))
    buf, shape, _flags, _end = r.recv_frame(deadline_ns=int(2e9))
    assert buf == struct.pack("<4I", 5, 6, 7, 8)


def test_reattached_producer_continues_published_sequence():
    w, r = _open_pair()
    try:
        w.send(bytes(32))
        r.recv_frame(int(1e9))
        w.close()
        w = mailbox.ChannelWriter.attach(SESS, 'a2b')
        w.send(b'x' * 32)
        assert r.recv_frame(int(1e8))[0] == b'x' * 32
    finally:
        w.close()
        r.close()


def test_managed_flags_match_lsp1_h_and_share_no_bit():
    import re
    from pathlib import Path

    header = (Path(__file__).resolve().parents[2] / "native" / "lsp1.h").read_text()
    flags = {name: int(value, 0) for name, value in re.findall(r"#define (LSP1_\w+)\s+(0x[0-9a-fA-F]+|\d+)u\n", header)}
    assert mailbox.FLAG_MANAGED == flags["LSP1_MANAGED"]
    assert mailbox.FLAG_MANAGED_DONE == flags["LSP1_DRAFT"] | flags["LSP1_VERIFY"] | flags["LSP1_COMMIT"]
    assert "(LSP1_DRAFT | LSP1_VERIFY | LSP1_COMMIT)" in header
    # A flag that reused the request bit would turn some other record into a managed round.
    others = [name for name, value in flags.items() if value & mailbox.FLAG_MANAGED and name not in ("LSP1_MANAGED", "LSP1_MAGIC")]
    assert others == [], others
