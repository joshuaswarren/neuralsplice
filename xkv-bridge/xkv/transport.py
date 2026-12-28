"""XKV over a stream socket: a layer-pipelined sender and an incremental receiver.

Both sides run large CRC-32 jobs beside the socket and check small frames
inline. A ready send batch goes out even if the next CRC is still running.
Unix sockets scatter/gather directly from and into the tensor buffers. On
macOS, CRC workers request performance-core QoS; on Linux, XKV_CRC_CPUS
can pin just these workers to a comma-separated list of allowed CPU IDs.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from . import wire
from .tensor import EncodedTensor

_END, _ABORT = object(), object()
CRC_THREADS = 4
CRC_MIN_BYTES = 64 << 10
FRAMED_RING = 2 * CRC_THREADS  # ring 1: framed (CRC queued or done), not yet staged
STAGE_FRAMES = 16  # frames per send batch
STAGE_BYTES = 1 << 20  # staged-batch byte capacity; a larger frame stages alone
STAGE_FLOOR_BYTES = 64 << 10  # the floor a congested wire's staged bytes fall to
STAGE_BATCHES = 4  # ring 2: staged batches waiting for the wire


def _prefer_p_core() -> None:
    from ctypes import CDLL

    CDLL(None).pthread_set_qos_class_self_np(0x21, 0)  # QOS_CLASS_USER_INTERACTIVE, not hard affinity


def _crc_pool(name: str) -> ThreadPoolExecutor:
    if sys.platform == "darwin":
        return ThreadPoolExecutor(CRC_THREADS, thread_name_prefix=name, initializer=_prefer_p_core)
    if sys.platform == "linux" and (pin := os.getenv("XKV_CRC_CPUS")):
        cpus = {int(cpu) for cpu in pin.split(",")}
        if not cpus <= os.sched_getaffinity(0):
            raise ValueError("XKV_CRC_CPUS must name only CPUs in the caller's affinity mask")
        return ThreadPoolExecutor(
            CRC_THREADS, thread_name_prefix=name, initializer=os.sched_setaffinity, initargs=(0, cpus)
        )
    return ThreadPoolExecutor(CRC_THREADS, thread_name_prefix=name)


class _PooledWriter(wire.Writer):
    """Send completed frames or futures for expensive CRCs to the same ordered sink."""

    def __init__(self, sink, desc: wire.Descriptor, pool: ThreadPoolExecutor):
        self.pool = pool
        super().__init__(sink, desc)

    def _frame(self, ftype: int, *parts) -> None:
        if sum(memoryview(p).nbytes for p in parts) >= CRC_MIN_BYTES:
            self.sink(self.pool.submit(wire.frame, ftype, self.seq, parts))
        else:
            self.sink(wire.frame(ftype, self.seq, parts))
        self.seq += 1


def _adapt(cap: int, calls: int) -> int:
    """Adaptive backpressure: a send the socket had to split (its buffer filled)
    halves the staged batch's bytes toward the floor; a clean one-call send grows
    them back toward the full capacity."""
    return min(STAGE_BYTES, cap * 2) if calls == 1 else max(STAGE_FLOOR_BYTES, cap // 2)


class _StagedPacker:
    """Bound a stage by frame count, bytes, and (for sendmsg) vector length.
    The wire thread adapts the byte capacity to the socket's drain rate."""

    def __init__(self, cap: list[int], frames: int | None = None, *, iov_max: int = 0):
        self.cap = cap
        self.frames = STAGE_FRAMES if frames is None else frames
        self.iov_max = iov_max
        self.batch, self.bytes, self.n = [], 0, 0

    def add(self, parts):
        """Add one frame; return the batch it flushed, if any."""
        n = sum(memoryview(p).nbytes for p in parts)
        out = None
        if self.n and (self.n >= self.frames or self.bytes + n > self.cap[0]
                       or (self.iov_max and len(self.batch) + len(parts) > self.iov_max)):
            out = self.flush()
        self.batch += parts
        self.bytes += n
        self.n += 1
        return out

    def flush(self):
        """Transfer ownership of the batch, without copying any Unix payload."""
        if not self.n:
            return None
        out = (self.batch, self.bytes) if self.iov_max else b"".join(self.batch)
        self.batch, self.bytes, self.n = [], 0, 0
        return out


def stage_batches(parts_list, cap_frames: int | None = None, cap_bytes: int | None = None) -> list[bytes]:
    """The packing the stager runs: one stream's frames, in order, grouped into
    contiguous batches of at most `cap_frames` frames and `cap_bytes` bytes (the
    module constants when omitted) — a batch flushed before the next frame would
    exceed the bytes, a larger frame alone. Concatenating the batches reproduces
    the stream's bytes exactly."""
    packer = _StagedPacker([STAGE_BYTES if cap_bytes is None else cap_bytes], cap_frames)
    batches = []
    for parts in parts_list:
        if (batch := packer.add(parts)) is not None:
            batches.append(batch)
    if (batch := packer.flush()) is not None:
        batches.append(batch)
    return batches


def send(
    sock,
    desc: wire.Descriptor,
    tokens,
    layers: Iterable[tuple[EncodedTensor, EncodedTensor]],
    tokens_per_chunk: int,
    depth: int = 2,
    states: Iterable[tuple[int, str, np.ndarray]] = (),
) -> int:
    """Stream one sequence and return the bytes sent.

    `states` are a hybrid model's recurrent states, (layer, kind, array), sent
    after the tokens. `layers` yields (K, V) in layer order, as prefill or a cache
    export produces them. A framer thread cuts layer l into frames while the
    iterator produces layer l + 1; CRC_THREADS compute frame CRCs; a stager
    gathers finished frame parts into bounded batches and a sender thread puts
    them on the wire in order. Sockets with sendmsg scatter/gather the original
    buffers; sendall-only sockets keep the contiguous fallback. As with CRC
    workers, input buffers must not be mutated until send returns.
    At most `depth` produced layers wait for
    the framer, and a layer is pulled only once it has a place. The staged
    batch's byte capacity follows the wire's drain rate, and a partial batch is
    flushed whenever the next frame isn't ready, so a stalled producer or CRC
    never holds staged bytes hostage. If the iterator raises, no END frame is sent,
    so the receiver sees a truncated stream.
    """
    layers_q: queue.Queue = queue.Queue()
    room = threading.Semaphore(depth)
    framed_q: queue.Queue = queue.Queue(maxsize=FRAMED_RING)
    staged_q: queue.Queue = queue.Queue(maxsize=STAGE_BATCHES)
    sent, failure = [0], []
    cap = [STAGE_BYTES]
    iov_max = _iov_limit() if _has_sendmsg(sock) else 0

    def sink(frame) -> None:
        if failure:
            raise failure[0]
        framed_q.put(frame)

    def stager() -> None:
        item = None
        try:
            packer = _StagedPacker(cap, iov_max=iov_max)

            def flush():
                if packer.n:
                    staged_q.put(packer.flush())

            while True:
                try:
                    item = framed_q.get_nowait()
                except queue.Empty:
                    flush()
                    item = framed_q.get()
                if item is _END:
                    break
                if failure:
                    continue  # the wire already failed; drain the ring
                if isinstance(item, Future):
                    if not item.done():
                        flush()
                    parts = item.result()
                else:
                    parts = item
                if (batch := packer.add(parts)) is not None:
                    staged_q.put(batch)
            flush()
        except Exception as e:
            if not failure:
                failure.append(e)
            # A framer already blocked in put() can't see failure until there
            # is room. Keep consuming until it can enqueue its terminal marker.
            # The final flush can fail after that marker was already taken.
            if item is not _END:
                for _ in iter(framed_q.get, _END):
                    pass
        finally:
            staged_q.put(_END)

    def sender() -> None:
        while (buf := staged_q.get()) is not _END:
            if not failure:
                try:
                    if iov_max:
                        parts, nbytes = buf
                        calls = _send_vectors(sock, parts, nbytes, iov_max)
                    else:
                        nbytes = len(buf)
                        calls = _sendmsg_all(sock, buf)
                    sent[0] += nbytes
                    cap[0] = _adapt(cap[0], calls)
                except Exception as e:
                    failure.append(e)

    def take():
        item = layers_q.get()
        room.release()
        return item

    def framer(pool) -> None:
        item = None
        try:
            w = _PooledWriter(sink, desc, pool)
            w.tokens(tokens)
            for s in states:
                w.state(*s)
            layer = 0
            while (item := take()) is not _END and item is not _ABORT:
                k, v, *index = item
                w.layer(layer, k, v, tokens_per_chunk, *index)
                layer += 1
            if item is _END:
                w.end()
        except Exception as e:
            if not failure:
                failure.append(e)
            while item is not _END and item is not _ABORT:  # keep the producer unblocked
                item = take()
        finally:
            framed_q.put(_END)

    it = iter(layers)
    with _crc_pool("xkv-crc") as pool:
        threads = [threading.Thread(target=framer, args=(pool,), name="xkv-frame"),
                   threading.Thread(target=stager, name="xkv-stage"),
                   threading.Thread(target=sender, name="xkv-send")]  # fmt: skip
        for t in threads:
            t.start()
        try:
            while room.acquire() and not failure and (kv := next(it, _END)) is not _END:
                layers_q.put(kv)
        except BaseException:
            layers_q.put(_ABORT)
            for t in threads:
                t.join()
            raise
        layers_q.put(_END)
        for t in threads:
            t.join()
    if failure:
        raise failure[0]
    return sent[0]


class _Verifier:
    """Checks chunk CRCs on CRC_THREADS threads; results are read back in arrival order,
    so the first mismatch reported is the earliest corrupt frame."""

    def __init__(self):
        self.pool = _crc_pool("xkv-verify")
        self.pending: deque = deque()

    def check(self, seq: int, header, chunk_head, targets, n: int) -> None:
        if n < CRC_MIN_BYTES:
            if not wire.chunk_crc_ok(header, chunk_head, targets):
                self.drain()
                raise ValueError(f"corrupt XKV frame {seq}")
            return
        job = self.pool.submit(wire.chunk_crc_ok, bytes(header), bytes(chunk_head), targets)
        self.pending.append((seq, job))

    def _pop(self) -> None:
        seq, fut = self.pending.popleft()
        if not fut.result():
            raise ValueError(f"corrupt XKV frame {seq}")

    def poll(self) -> None:
        """Read back the finished checks at the front of the queue; raise a mismatch."""
        while self.pending and self.pending[0][1].done():
            self._pop()

    def drain(self) -> None:
        """Wait for every check queued so far; raise the first mismatch."""
        while self.pending:
            self._pop()

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)


def receive(
    sock,
    on_layer: Callable[..., None] | None = None,
    on_descriptor: Callable[[wire.Descriptor], None] | None = None,
    *,
    prefix_cache: dict | None = None,
    stats: dict | None = None,
    pool=None,
) -> wire.Sequence:
    """Read one sequence; call on_descriptor(desc) when the descriptor arrives, and
    on_layer(l, K, V) as soon as layer l is complete and its CRCs are checked. An
    indexed layer passes its indexer keys as a fourth argument.

    The descriptor carries the prefill engine's first token, so a server can
    emit it before the KV arrives. Chunk bytes go from the socket straight
    into the layer's final arrays; their CRCs are checked beside the socket.
    `pool` (a pagepool.PagePool) recycles those arrays across requests.
    """
    r = wire.Reader(prefix_cache, pool)
    recvmsg_into = getattr(sock, "recvmsg_into", None)
    iov_max = _iov_limit() if callable(recvmsg_into) else 0
    header, chunk_head = bytearray(wire.FRAME.size), bytearray(wire.CHUNK.size)
    verifier = _Verifier()
    rx = 0
    try:
        while not r.done:
            _recv_exact(sock, header)
            rx += wire.FRAME.size
            n = r.payload_len(header)
            ftype = wire.FRAME.unpack(header)[1]
            if ftype == wire.CHUNK_FRAME:
                _recv_exact(sock, chunk_head)
                targets = r.chunk_targets(header, chunk_head)
                if iov_max and len(targets) > 1:
                    _recv_vectors(recvmsg_into, targets, n - wire.CHUNK.size, iov_max)
                else:
                    for tg in targets:
                        _recv_exact(sock, tg)
                rx += n
                verifier.check(r.seq, header, chunk_head, targets, n)
                layer = r.record_chunk(chunk_head, targets)
            else:
                payload = bytearray(n)
                _recv_exact(sock, payload)
                rx += n
                layer = r.push(header, payload)
                if ftype == wire.DESCRIPTOR and on_descriptor is not None:
                    on_descriptor(r.require_desc())
            if layer is not None and on_layer is not None:
                verifier.drain()  # a delivered layer has had every CRC checked
                on_layer(layer, *r.layers[layer])
            else:
                verifier.poll()
        verifier.drain()
    finally:
        verifier.close()
    if stats is not None:
        stats["rx_bytes"] = rx
    return r.finish()


def _recv_exact(sock, buf) -> None:
    mv, o = memoryview(buf), 0
    while o < len(mv):
        n = sock.recv_into(mv[o:])
        if n == 0:
            raise ValueError("truncated XKV stream")
        o += n


def _recv_vectors(recvmsg_into, targets, total: int, limit: int) -> None:
    """Fill final tensor views without crossing the current frame boundary."""
    first = skip = 0
    pending = targets if len(targets) <= limit else targets[:limit]
    while total:
        n, _, _, _ = recvmsg_into(pending)
        if not n:
            raise ValueError("truncated XKV stream")
        total -= n
        if not total:
            return
        skip += n
        while skip >= len(targets[first]):
            skip -= len(targets[first])
            first += 1
        pending = targets[first : first + limit]
        if skip:
            pending[0] = pending[0][skip:]


def _has_sendmsg(sock) -> bool:
    """CPython exposes socket.sendmsg on Unix only; Windows sockets do not have it.

    Probed on the object rather than on sys.platform so a test double that models
    a Windows socket behaves like one, and so a future stdlib adding sendmsg to
    Windows is picked up without an edit here.
    """
    return callable(getattr(sock, "sendmsg", None))


def _iov_limit() -> int:
    try:
        limit = os.sysconf("SC_IOV_MAX")
    except (AttributeError, OSError, ValueError):
        limit = -1
    return limit if limit > 0 else 16  # POSIX minimum if indeterminate


def _send_vectors(sock, parts: list, total: int, limit: int) -> int:
    """Write all buffers, preserving the exact byte offset after short sends."""
    calls, first = 0, 0
    while total:
        end = first + limit
        n = sock.sendmsg(parts if first == 0 and end >= len(parts) else parts[first:end])
        if not n:
            raise ConnectionError("XKV sendmsg wrote 0 bytes with data pending")
        calls += 1
        total -= n
        if not total:
            break
        # Only inspect buffer lengths on a short write, not the one-call path.
        while n >= (size := memoryview(parts[first]).nbytes):
            n -= size
            first += 1
        if n:
            # This is the sender's private list; the underlying data stays
            # owned until the last write without a payload copy.
            parts[first] = memoryview(parts[first]).cast("B")[n:]
    return calls


def _sendmsg_all(sock, buf) -> int:
    """sendall for one staged buffer; returns the send calls used (1 is a clean send)."""
    view, total, calls = memoryview(buf).cast("B"), len(buf), 0
    if not _has_sendmsg(sock):
        # Windows fallback: one sendall for the whole staged batch. sendall has no
        # scatter/gather, so it never reports a partial write and always counts as
        # one clean call — the staged buffer is already contiguous, which is the
        # case this path exists to exploit. Byte-identical on the wire to the
        # sendmsg path (test_transport pins that); only the split-detection that
        # drives _adapt's congestion backoff is unavailable there.
        sock.sendall(view)
        return 1
    o = 0
    while o < total:
        n = sock.sendmsg([view[o:]])
        if n == 0:
            raise ConnectionError("XKV sendmsg wrote 0 bytes with data pending")
        o += n
        calls += 1
    return calls
