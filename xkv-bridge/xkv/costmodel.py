"""Exact XKV byte counts and a virtual-clock model of layer-streamed transfer.

Link payload rate = line rate x payload / (payload + per-packet overhead):
  TCP/IPv4 with timestamps: payload = MTU - 52 (IP 20, TCP 20, options 12),
    overhead = 38 (Ethernet 14 + FCS 4 + preamble 8 + inter-frame gap 12).
  RoCEv2: payload = RDMA MTU, overhead = 82 (Ethernet 14, IPv4 20, UDP 8,
    BTH 12, ICRC 4, FCS 4, preamble 8, gap 12).
These are wire ceilings; measured links land below them.
"""

from __future__ import annotations

from dataclasses import dataclass

from .wire import FRAME, Descriptor, chunk_frame_bytes, layer_planes

_ETH = 38


@dataclass(frozen=True)
class Link:
    name: str
    line_rate_bps: float
    payload: int
    overhead: int
    one_way_latency_s: float

    @property
    def payload_rate_bps(self) -> float:
        return self.line_rate_bps * self.payload / (self.payload + self.overhead)

    def transfer_s(self, n_bytes: int) -> float:
        return n_bytes * 8 / self.payload_rate_bps


def tcp(name: str, gbps: float, mtu: int, latency_s: float) -> Link:
    return Link(name, gbps * 1e9, mtu - 52, 52 + _ETH, latency_s)


LINKS = {
    "1GbE": tcp("1GbE TCP MTU 1500", 1, 1500, 50e-6),
    "2.5GbE": tcp("2.5GbE TCP MTU 1500", 2.5, 1500, 50e-6),
    "10GbE": tcp("10GbE TCP MTU 9000", 10, 9000, 20e-6),
    "100GbE": tcp("100GbE TCP MTU 9000", 100, 9000, 10e-6),
    "100GbE-RoCE": Link("100GbE RoCEv2 MTU 4096", 100e9, 4096, 82, 5e-6),
}


def layer_bytes(desc: Descriptor, n_tokens: int, tokens_per_chunk: int, layer: int = 0) -> int:
    """Bytes on the wire for one layer's K and V, and any indexer keys, chunk frames included."""
    if tokens_per_chunk <= 0:
        raise ValueError("tokens_per_chunk must be positive")
    planes = layer_planes(desc, layer)
    total, a = 0, 0
    while a < n_tokens:
        t = min(tokens_per_chunk, n_tokens - a)
        total += sum(chunk_frame_bytes(fmt, h, t, d) for fmt, h, d in planes)
        a += t
    return total


def stream_bytes(desc: Descriptor, tokens_per_chunk: int) -> int:
    head = FRAME.size + len(desc.to_json()) + FRAME.size + 4 * desc.n_tokens + FRAME.size
    sent = desc.n_tokens - desc.wire_start
    if desc.layer_formats or desc.loop or desc.index:
        body = sum(layer_bytes(desc, sent - desc.first_token(i), tokens_per_chunk, i) for i in range(desc.n_layer))
    else:
        body = desc.n_layer * layer_bytes(desc, sent, tokens_per_chunk)
    return head + desc.state_frame_bytes() + body


@dataclass(frozen=True)
class StreamTimeline:
    prefill_done_s: float
    last_byte_s: float
    serial_s: float  # prefill, then the whole transfer

    @property
    def exposed_s(self) -> float:
        """Time the decoder waits after prefill ends."""
        return self.last_byte_s - self.prefill_done_s


def simulate(layer_compute_s: list[float], layer_wire_bytes: list[int], link: Link) -> StreamTimeline:
    """Layer l is sent once prefill has computed it and the link is free.

    Deterministic event model: no wall clock, no threads.
    """
    clock, link_free = 0.0, 0.0
    for compute, nbytes in zip(layer_compute_s, layer_wire_bytes, strict=True):
        clock += compute
        link_free = max(clock, link_free) + link.transfer_s(nbytes)
    total_wire = link.transfer_s(sum(layer_wire_bytes))
    last = link_free + link.one_way_latency_s
    return StreamTimeline(clock, last, clock + total_wire + link.one_way_latency_s)
