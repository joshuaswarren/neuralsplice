import ctypes
import multiprocessing
import queue
import socket
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from xkv import costmodel, transport, wire
from xkv.tensor import BF16, F8E4M3, Q8_0, encode, q8_0_to_mlx_affine

H, S, D, L = 2, 40, 64, 4
WAIT_S = 30  # a deadlock bound, never a delay: every wait below ends on an event


def _desc(fmt):
    return wire.Descriptor("t", L, H, D, D, "split_half", 1e4, S, 0, fmt, fmt)


def _layers(enc, **kw):
    rng = np.random.default_rng(5)

    def one():
        return encode(rng.standard_normal((H, S, D)), enc, **kw)

    return [(one(), one()) for _ in range(L)]


CASES = {
    "bf16": (wire.TensorFormat(BF16), lambda: _layers(BF16)),
    "f8": (wire.TensorFormat(F8E4M3), lambda: _layers(F8E4M3, scale=np.array([0.5, 4.0]))),
    "q8_0": (wire.TensorFormat(Q8_0), lambda: _layers(Q8_0)),
    "mlx-affine8": (
        wire.TensorFormat("mlx_affine", group_size=32, bits=8, scale_dtype="f32"),
        lambda: [(q8_0_to_mlx_affine(k), q8_0_to_mlx_affine(v)) for k, v in _layers(Q8_0)],
    ),
}


def _receive_in_thread(sock, on_layer=None, on_descriptor=None, prefix_cache=None):
    box: dict = {}

    def run():
        try:
            box["seq"] = transport.receive(sock, on_layer, on_descriptor, prefix_cache=prefix_cache)
        except Exception as e:
            box["error"] = e

    t = threading.Thread(target=run)
    t.start()
    return t, box


@pytest.mark.parametrize("end", [21, S])
def test_prefix_tail_cost_matches_actual_transmission(end):
    fmt, make = CASES["q8_0"]
    layers, cache = make(), {}
    for hit in (False, True):
        desc = replace(_desc(fmt), prefix_hash="shared", tail_offset_tokens=end, extra={"prefix_hit": hit})
        a, b = socket.socketpair()
        with a, b:
            t, box = _receive_in_thread(b, prefix_cache=cache)
            sent = transport.send(a, desc, np.arange(S), layers, 16)
            t.join(WAIT_S)
        assert sent == costmodel.stream_bytes(desc, 16)
        np.testing.assert_array_equal(box["seq"].v[-1].decode(), layers[-1][1].decode())


@pytest.mark.parametrize("name", list(CASES))
def test_socket_roundtrip_is_byte_exact_and_reports_layers_in_order(name):
    fmt, make = CASES[name]
    layers = make()
    a, b = socket.socketpair()
    seen = []
    t, box = _receive_in_thread(b, lambda i, k, v: seen.append(i))
    sent = transport.send(a, _desc(fmt), np.arange(S), iter(layers), tokens_per_chunk=16)
    t.join(WAIT_S)
    a.close()
    b.close()
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), _desc(fmt))
    w.tokens(np.arange(S))
    for i, (k, v) in enumerate(layers):
        w.layer(i, k, v, 16)
    w.end()
    assert sent == len(b"".join(frames))
    seq = box["seq"]
    assert seen == list(range(L)) and seq.tokens.tolist() == list(range(S))
    for (k, v), rk, rv in zip(layers, seq.k, seq.v, strict=True):
        assert np.array_equal(k.decode(), rk.decode()) and np.array_equal(v.decode(), rv.decode())


@pytest.mark.parametrize("crc_min_bytes", [0, 64 << 10])
def test_a_corrupt_chunk_is_named_and_its_layer_is_never_delivered(monkeypatch, crc_min_bytes):
    monkeypatch.setattr(transport, "CRC_MIN_BYTES", crc_min_bytes)
    fmt, make = CASES["bf16"]
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), _desc(fmt))
    for i, (k, v) in enumerate(make()):
        w.layer(i, k, v, tokens_per_chunk=16)  # frame 0 is the descriptor, then 6 per layer: layer 1 is frames 7-12
    w.end()
    bad = bytearray(frames[9])
    bad[-1] ^= 0x01
    frames[9] = bytes(bad)
    a, b = socket.socketpair()
    seen = []
    t, box = _receive_in_thread(b, lambda i, k, v: seen.append(i))
    a.sendall(b"".join(frames))
    t.join(WAIT_S)
    a.close()
    b.close()
    assert str(box["error"]) == "corrupt XKV frame 9"
    assert seen == [0]
    assert not [x for x in threading.enumerate() if x.name.startswith("xkv-verify")]


def test_layer_is_delivered_before_the_next_one_is_produced():
    """Each layer must reach the receiver while the producer still holds the next one."""
    fmt, make = CASES["bf16"]
    layers = make()
    delivered = [threading.Event() for _ in range(L)]
    a, b = socket.socketpair()
    t, box = _receive_in_thread(b, lambda i, k, v: delivered[i].set())

    def producer():
        for i, kv in enumerate(layers):
            if i:
                assert delivered[i - 1].wait(WAIT_S), f"layer {i - 1} was not delivered before layer {i}"
            yield kv

    transport.send(a, _desc(fmt), [], producer(), tokens_per_chunk=8)
    t.join(WAIT_S)
    a.close()
    b.close()
    assert "seq" in box


def test_producer_failure_sends_no_end_and_reraises():
    fmt, make = CASES["q8_0"]
    layers = make()

    def producer():
        yield layers[0]
        raise RuntimeError("export failed")

    a, b = socket.socketpair()
    t, box = _receive_in_thread(b)
    with pytest.raises(RuntimeError, match="export failed"):
        transport.send(a, _desc(fmt), [], producer(), tokens_per_chunk=8)
    a.close()
    t.join(WAIT_S)
    b.close()
    assert "truncated" in str(box["error"])


def test_closed_receiver_fails_the_sender_without_hanging():
    fmt, make = CASES["bf16"]
    a, b = socket.socketpair()
    b.close()
    with pytest.raises(OSError):
        transport.send(a, _desc(fmt), [], iter(make() * 8), tokens_per_chunk=8, depth=1)
    a.close()


def test_receiver_refuses_a_huge_length_before_allocating():
    a, b = socket.socketpair()
    a.sendall(wire.FRAME.pack(wire.MAGIC, wire.DESCRIPTOR, 0, 0, 0, 0, 1 << 40))
    with pytest.raises(ValueError, match="corrupt"):
        transport.receive(b)
    a.close()
    b.close()


def test_large_frames_survive_partial_sends():
    fmt = wire.TensorFormat(BF16)
    desc = wire.Descriptor("t", 1, 4, 128, 128, "split_half", 1e4, 4096, 0, fmt, fmt)
    rng = np.random.default_rng(6)
    k, v = (encode(rng.standard_normal((4, 4096, 128)), BF16) for _ in "kv")
    a, b = socket.socketpair()
    a.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
    t, box = _receive_in_thread(b)
    transport.send(a, desc, [], [(k, v)], tokens_per_chunk=3000)
    t.join(WAIT_S)
    a.close()
    b.close()
    assert np.array_equal(box["seq"].k[0].data["x"], k.data["x"])
    assert np.array_equal(box["seq"].v[0].data["x"], v.data["x"])


def test_a_chunk_frame_shorter_than_its_header_is_refused_before_reading_on():
    fmt, _ = CASES["bf16"]
    out: list[bytes] = []
    w = wire.Writer(wire.collect(out), _desc(fmt))
    w._frame(wire.CHUNK_FRAME)
    w.end()
    a, b = socket.socketpair()
    a.sendall(b"".join(out))
    with pytest.raises(ValueError, match="corrupt XKV frame 1"):
        transport.receive(b)
    with pytest.raises(ValueError, match="corrupt XKV frame 1"):
        wire.read(b"".join(out))
    a.close()
    b.close()


class _StalledSocket:
    """A socket whose sendmsg accepts nothing."""

    def sendmsg(self, buffers):
        return 0


def test_a_send_that_writes_zero_bytes_fails_instead_of_spinning():
    fmt, make = CASES["bf16"]
    with pytest.raises(ConnectionError):
        transport.send(_StalledSocket(), _desc(fmt), [], iter(make()), tokens_per_chunk=8)


def test_sender_stops_pulling_layers_once_the_writer_failed():
    fmt, make = CASES["bf16"]
    layers = make() * 2
    pulled = []

    def producer():
        for kv in layers:
            pulled.append(1)
            yield kv

    a, b = socket.socketpair()
    b.close()
    with pytest.raises(OSError):
        transport.send(a, _desc(fmt), [], producer(), tokens_per_chunk=8, depth=1)
    a.close()
    # Early stop, not an exact overshoot: how many layers the puller gets
    # through before the writer's EPIPE is visible is CPU-timing dependent
    # (3 observed on a loaded 4-core host; CI failed the same bound once
    # on the runner, run 51290876632, 2026-12-23). The invariant the
    # original <=2 guarded is that the sender stops pulling once the
    # writer has failed instead of draining the producer.
    assert len(pulled) < len(layers)


class _Unopenable:
    def __iter__(self):
        raise RuntimeError("no layers")


def test_an_iterable_that_cannot_open_leaves_no_writer_thread():
    fmt, _ = CASES["bf16"]
    a, b = socket.socketpair()
    with pytest.raises(RuntimeError, match="no layers"):
        transport.send(a, _desc(fmt), [], _Unopenable(), tokens_per_chunk=8)
    a.close()
    b.close()
    names = ("xkv-send", "xkv-frame", "xkv-crc", "xkv-stage")
    assert not [t for t in threading.enumerate() if t.name.startswith(names)]


def test_descriptor_callback_fires_once_before_any_layer():
    fmt, make = CASES["f8"]
    a, b = socket.socketpair()
    events: list = []
    t, box = _receive_in_thread(b, lambda i, k, v: events.append(i), lambda d: events.append(d))
    desc = _desc(fmt)
    transport.send(a, desc, np.arange(S), iter(make()), tokens_per_chunk=16)
    t.join(WAIT_S)
    a.close()
    b.close()
    assert "seq" in box
    assert events == [desc, *range(L)]


def _frame_parts(fmt, layers, tokens_per_chunk=16):
    """The stream's frames as the writer emits them: one parts tuple per frame."""
    out: list[tuple] = []
    w = wire.Writer(lambda parts: out.append(parts), _desc(fmt))
    w.tokens(np.arange(S))
    for i, (k, v) in enumerate(layers):
        w.layer(i, k, v, tokens_per_chunk)
    w.end()
    return out


def test_stage_batches_packs_order_preserving_batches_of_sixteen():
    fmt, make = CASES["bf16"]
    frames = _frame_parts(fmt, make(), tokens_per_chunk=8)  # 10 chunk frames per layer
    batches = transport.stage_batches(frames)
    assert len(batches) == 3  # 43 frames pack 16 / 16 / 11
    assert b"".join(batches) == b"".join(b"".join(f) for f in frames)  # bytes and order identical


def test_stage_batches_splits_on_the_byte_capacity_and_stages_an_oversized_frame_alone():
    fmt, make = CASES["bf16"]
    frames = _frame_parts(fmt, make(), tokens_per_chunk=8)
    big = (b"x" * 7000,)  # one frame whose parts exceed the byte capacity
    batches = transport.stage_batches([*frames, big], cap_frames=16, cap_bytes=6000)
    sizes = [len(b) for b in batches]
    assert sizes.count(7000) == 1  # the oversized frame stages alone
    assert all(n <= 6000 or n == 7000 for n in sizes)
    assert b"".join(batches) == b"".join(b"".join(f) for f in [*frames, big])


class _CountingSocket:
    """Accepts every byte, recording each send call's requested length."""

    def __init__(self):
        self.calls, self.requests, self.wire = 0, [], bytearray()

    def sendmsg(self, buffers):
        data = b"".join(bytes(v) for v in buffers)
        self.calls += 1
        self.requests.append(len(data))
        self.wire += data
        return len(data)


def _send_with_staging_failure(where):
    # Run in a child so a regression cannot strand pytest in send()'s joins.
    final_flush = where == "final-flush"
    ring_size = 8 if final_flush else 1
    ready, ended = threading.Event(), threading.Event()
    failure = MemoryError(f"injected {where} failure")
    frame, flush = wire.frame, transport._StagedPacker.flush

    class ObservedQueue(queue.Queue):
        def put(self, item, *args, **kwargs):
            super().put(item, *args, **kwargs)
            if self.maxsize == ring_size:
                self.count = getattr(self, "count", 0) + 1
                if (final_flush and item is transport._END) or (not final_flush and self.count == 2):
                    ready.set()

        def get(self, *args, **kwargs):
            item = super().get(*args, **kwargs)
            if item is transport._END and self.maxsize == ring_size:
                ended.set()
            return item

    def frame_after_queueing(ftype, seq, parts):
        if ftype == wire.DESCRIPTOR:
            # While the stager waits for this future, either TOKENS fills the
            # one-slot ring or the framer queues the entire one-layer stream
            # and its terminal marker.
            assert ready.wait(WAIT_S), "framer did not reach the intended queue state"
            if not final_flush:
                raise failure
        return frame(ftype, seq, parts)

    def fail_flush(self):
        if ended.is_set():
            raise failure
        return flush(self)

    fmt, make = CASES["bf16"]
    sock = _CountingSocket()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(transport, "FRAMED_RING", ring_size)
        mp.setattr(transport, "CRC_MIN_BYTES", 0)
        mp.setattr(transport, "queue", SimpleNamespace(Queue=ObservedQueue, Empty=queue.Empty))
        mp.setattr(wire, "frame", frame_after_queueing)
        if final_flush:
            mp.setattr(transport._StagedPacker, "flush", fail_flush)
        with pytest.raises(MemoryError) as caught:
            transport.send(sock, replace(_desc(fmt), n_layer=1), [], make()[:1], tokens_per_chunk=S)
        assert caught.value is failure
    assert not sock.wire.endswith(b"".join(wire.frame(wire.END, 4, ())))
    assert not [t for t in threading.enumerate() if t.name.startswith("xkv-")]


@pytest.mark.parametrize("where", ["crc-future", "final-flush"])
def test_staging_failure_does_not_deadlock_sender(where):
    proc = multiprocessing.get_context("spawn").Process(target=_send_with_staging_failure, args=(where,))
    proc.start()
    try:
        proc.join(WAIT_S)
        assert proc.exitcode is not None, f"XKV send deadlocked after {where} failure"
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join(WAIT_S)
        proc.close()


def test_ready_frame_cuts_through_a_pending_crc(monkeypatch):
    fmt, make = CASES["bf16"]
    second_queued = threading.Event()
    first_sent = threading.Event()
    frame = wire.frame

    class ObservedQueue(queue.Queue):
        def put(self, item, *args, **kwargs):
            super().put(item, *args, **kwargs)
            if self.maxsize == transport.FRAMED_RING:
                self.count = getattr(self, "count", 0) + 1
                if self.count == 2:
                    second_queued.set()

    class Socket(_CountingSocket):
        def sendmsg(self, buffers):
            size = super().sendmsg(buffers)
            first_sent.set()
            return size

    def gated_frame(ftype, seq, parts):
        if ftype == wire.DESCRIPTOR:
            assert second_queued.wait(WAIT_S), "no successor was queued"
        if ftype == wire.TOKENS:
            assert first_sent.wait(WAIT_S), "ready descriptor held behind the next CRC"
        return frame(ftype, seq, parts)

    sock = Socket()
    layers = make()
    expected = b"".join(b"".join(parts) for parts in _frame_parts(fmt, layers))
    monkeypatch.setattr(transport, "CRC_MIN_BYTES", 0)
    monkeypatch.setattr(transport, "queue", SimpleNamespace(Queue=ObservedQueue, Empty=queue.Empty))
    monkeypatch.setattr(wire, "frame", gated_frame)
    transport.send(sock, _desc(fmt), np.arange(S), layers, tokens_per_chunk=16)
    assert sock.wire == expected


def test_only_large_frame_crcs_start_affined_workers(monkeypatch):
    fmt, make = CASES["bf16"]
    framed, verified, affined = [], [], []
    frame, check = wire.frame, wire.chunk_crc_ok

    def track_frame(ftype, seq, parts):
        framed.append((ftype, seq, threading.current_thread().name))
        return frame(ftype, seq, parts)

    def track_check(header, chunk_head, targets):
        verified.append(threading.current_thread().name)
        return check(header, chunk_head, targets)

    def set_affinity(pid, cpus):
        assert pid == 0
        affined.append((threading.current_thread().name, cpus))

    monkeypatch.setattr(transport, "CRC_MIN_BYTES", 4096)
    monkeypatch.setattr(transport.os, "sched_getaffinity", lambda pid: {2, 3}, raising=False)
    monkeypatch.setattr(transport.os, "sched_setaffinity", set_affinity, raising=False)
    monkeypatch.setenv("XKV_CRC_CPUS", "3")
    monkeypatch.setattr(wire, "frame", track_frame)
    monkeypatch.setattr(wire, "chunk_crc_ok", track_check)
    monkeypatch.setattr(sys, "platform", "linux")

    def transfer(chunk):
        a, b = socket.socketpair()
        with a, b:
            t, box = _receive_in_thread(b)
            transport.send(a, _desc(fmt), np.arange(S), make(), tokens_per_chunk=chunk)
            t.join(WAIT_S)
        assert "seq" in box

    transfer(8)  # 2 KiB payloads: no checksum worker starts on either side.
    assert not affined
    assert all(not name.startswith("xkv-crc") for _, _, name in framed)
    assert all(not name.startswith("xkv-verify") for name in verified)

    framed.clear()
    verified.clear()
    transfer(16)  # 4 KiB payloads plus the chunk header; the 8-token tail stays inline.
    assert {name.rsplit("_", 1)[0] for name, _ in affined} == {"xkv-crc", "xkv-verify"}
    assert all(cpus == {3} for _, cpus in affined)
    assert {name.startswith("xkv-crc") for ftype, _, name in framed if ftype == wire.CHUNK_FRAME} == {True, False}
    assert {name.startswith("xkv-verify") for name in verified} == {True, False}


def test_macos_qos_is_requested_by_the_crc_worker_not_the_caller(monkeypatch):
    calls = []

    def request_qos(qos, priority):
        calls.append((threading.current_thread().name, qos, priority))
        return 0

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda _: SimpleNamespace(pthread_set_qos_class_self_np=request_qos))
    with transport._crc_pool("xkv-crc") as pool:
        assert not calls
        assert pool.submit(lambda: 42).result() == 42
    assert calls == [("xkv-crc_0", 0x21, 0)]


@pytest.mark.parametrize("iov_max", [1, 2])
def test_scatter_receive_retries_short_reads_and_stops_at_the_chunk_boundary(monkeypatch, iov_max):
    monkeypatch.setattr(transport, "_iov_limit", lambda: iov_max)
    fmt, make = CASES["bf16"]
    layers = make()
    data = b"".join(b"".join(parts) for parts in _frame_parts(fmt, layers)) + b"next stream"

    class Socket:
        def __init__(self):
            self.unread = memoryview(data)
            self.scattered = 0

        def recv_into(self, target):
            return self._read([target], len(target))

        def recvmsg_into(self, targets):
            assert 0 < len(targets) <= iov_max
            self.scattered += 1
            return self._read(targets, 2301), [], 0, None  # splits a head buffer

        def _read(self, targets, budget):
            copied = 0
            for target in targets:
                n = min(len(target), len(self.unread), budget - copied)
                target[:n], self.unread = self.unread[:n], self.unread[n:]
                copied += n
                if copied == budget:
                    break
            return copied

    sock = Socket()
    result = transport.receive(sock)
    assert sock.scattered
    assert sock.unread == b"next stream"
    np.testing.assert_array_equal(result.k[-1].data["x"], layers[-1][0].data["x"])


def test_staged_sending_costs_one_call_per_batch_with_identical_bytes(monkeypatch):
    fmt, make = CASES["bf16"]
    layers = make()
    frames = _frame_parts(fmt, layers, tokens_per_chunk=8)
    reference = b"".join(b"".join(f) for f in frames)

    per_frame, staged = _CountingSocket(), _CountingSocket()
    monkeypatch.setattr(transport, "STAGE_FRAMES", 1)  # a batch of one frame = the per-frame path
    transport.send(per_frame, _desc(fmt), np.arange(S), iter(layers), tokens_per_chunk=8)
    monkeypatch.setattr(transport, "STAGE_FRAMES", 16)
    transport.send(staged, _desc(fmt), np.arange(S), iter(layers), tokens_per_chunk=8)

    assert per_frame.calls == len(frames)  # one call per frame
    assert staged.calls <= per_frame.calls // 2  # coalesced at least two frames per call
    assert bytes(per_frame.wire) == bytes(staged.wire) == reference  # byte-identical on the wire


class _HalfSocket:
    """Accepts at most half of each request, so every multi-frame batch splits."""

    def __init__(self):
        self.requests = []

    def sendmsg(self, buffers):
        data = b"".join(bytes(v) for v in buffers)
        self.requests.append(len(data))
        return max(1, len(data) // 2)


def test_a_congested_wire_shrinks_the_staged_batch_bytes(monkeypatch):
    fmt, make = CASES["bf16"]
    monkeypatch.setattr(transport, "STAGE_BYTES", 64 << 10)
    monkeypatch.setattr(transport, "STAGE_FLOOR_BYTES", 8 << 10)
    sock = _HalfSocket()
    # 32 layers of 4 KiB chunks: three full batches drive the capacity to the floor
    transport.send(sock, _desc(fmt), np.arange(S), iter(make() * 8), tokens_per_chunk=16)
    assert min(sock.requests) <= 8 << 10  # later batches stage no more than the floor's bytes


def test_vector_staging_transfers_the_original_chunk_buffers():
    payload = np.arange(64, dtype="<u2")
    header = b"header"
    packer = transport._StagedPacker([4096], iov_max=16)
    assert packer.add((header, payload)) is None
    parts, nbytes = packer.flush()
    assert parts[0] is header and parts[1] is payload
    assert nbytes == len(header) + payload.nbytes
    assert packer.flush() is None


@pytest.mark.parametrize("limit", [1, 2, 16])
def test_vector_sends_resume_by_bytes_across_part_boundaries(limit):
    class FragmentingSocket:
        def __init__(self):
            self.wire = bytearray()
            self.caps = iter((2, 1, 5, 3, 2, 4, 99, 99, 99))
            self.calls = 0

        def sendmsg(self, parts):
            assert 0 < len(parts) <= limit
            chunk = b"".join(parts)[:next(self.caps)]
            self.wire.extend(chunk)
            self.calls += 1
            return len(chunk)

    # A partial write splits an element of the non-byte-format array.
    # Include empty buffers at both an internal boundary and the tail.
    parts = [b"hdr", b"", np.arange(6, dtype="<u2"), b"tail", b""]
    reference = b"".join(parts)
    sock = FragmentingSocket()
    total = transport._send_vectors(sock, parts, len(reference), limit)
    assert sock.wire == reference
    assert total == sock.calls > 1


def test_stage_cuts_the_batch_before_exceeding_the_os_vector_budget():
    packer = transport._StagedPacker([4096], iov_max=4)
    assert packer.add((b"a", b"b", b"c")) is None
    assert packer.add((b"d", b"e")) == ([b"a", b"b", b"c"], 3)
    assert packer.flush() == ([b"d", b"e"], 2)


def test_adaptive_capacity_halves_on_split_sends_and_grows_back_on_clean_ones():
    assert transport._adapt(transport.STAGE_BYTES, 2) == transport.STAGE_BYTES // 2
    assert transport._adapt(transport.STAGE_BYTES, 1) == transport.STAGE_BYTES
    assert transport._adapt(transport.STAGE_FLOOR_BYTES, 9) == transport.STAGE_FLOOR_BYTES
    assert transport._adapt(transport.STAGE_FLOOR_BYTES, 1) == transport.STAGE_FLOOR_BYTES * 2


class _WindowsSocket:
    """A socket shaped like CPython's Windows socket: sendall present, sendmsg absent."""

    def __init__(self):
        self.calls, self.requests, self.wire = 0, [], bytearray()

    def sendall(self, data):
        self.calls += 1
        data = bytes(data)
        self.requests.append(len(data))
        self.wire += data


@pytest.mark.parametrize("name", list(CASES))
def test_send_falls_back_to_sendall_where_sendmsg_is_missing(name):
    """Windows sockets have no sendmsg; the staged batch still goes out byte-identical.

    CPython exposes socket.sendmsg on Unix only (Cranot, #289). The staged send path
    must degrade to sendall instead of raising AttributeError, or every XKV transfer
    fails on Windows before the first layer.
    """
    fmt, make = CASES[name]
    frames = _frame_parts(fmt, layers := make(), tokens_per_chunk=8)
    reference = b"".join(b"".join(f) for f in frames)

    unix, windows = _CountingSocket(), _WindowsSocket()
    transport.send(unix, _desc(fmt), np.arange(S), iter(layers), tokens_per_chunk=8)
    transport.send(windows, _desc(fmt), np.arange(S), iter(layers), tokens_per_chunk=8)

    # The contract is the byte stream, not the call count. Batching legitimately
    # differs between the two paths: _adapt reacts to the calls a send reports, and
    # sendall cannot report a split, so the fallback always looks clean and keeps its
    # capacity where a splitting sendmsg run would halve it. Comparing call counts
    # would pin that internal divergence instead of the guarantee that matters.
    assert bytes(unix.wire) == bytes(windows.wire) == reference
    assert all(n > 0 for n in windows.requests)  # every sendall carried a staged batch
    assert windows.calls == len(windows.requests)


def test_the_sendmsg_probe_follows_the_object_not_the_platform():
    assert transport._has_sendmsg(_CountingSocket()) is True
    assert transport._has_sendmsg(_WindowsSocket()) is False


def test_the_fallback_counts_as_one_clean_send_for_backpressure():
    """sendall cannot report a split, so it must not push _adapt toward the floor."""
    cap = 32 << 10
    calls = transport._sendmsg_all(_WindowsSocket(), bytearray(8))
    assert calls == 1
    assert transport._adapt(cap, calls) == min(transport.STAGE_BYTES, cap * 2)
