"""KV-aware swap gate for co-resident engines.

A swap between engines is free of attention-state risk at two boundaries:

  REQUEST   no sequence is live; nothing carries. Always clean.
  PHASE     prefill -> decode; the prompt's whole KV crosses once, as one
            XKV stream -- the baseline handoff.

Inside decode (MID_SEQUENCE), moving the sequence to a healthier engine is
allowed only when the measured per-token latency drift of the degraded
engine, projected over the remaining decode, exceeds the one-time cost of
streaming the live layer-KV slice -- the amortization threshold. Below it the
transfer costs more latency than the swap saves, so the sequence stays put.
The gate returns the numbers with every decision, not just a bool.

The slice itself rides the same XKV stream as a full handoff, narrowed to
model layers [layer_lo, layer_hi) through the descriptor's kv_layers map, so
the receiver grafts exactly the drifted layers and keeps its own KV for the
rest.
"""

from __future__ import annotations

import enum
import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np

from . import costmodel, transport, wire
from .tensor import EncodedTensor


class Boundary(enum.Enum):
    REQUEST = "request"
    PHASE = "phase"
    MID_SEQUENCE = "mid_sequence"


# Session-static fields the compatibility check compares. splice-core mirrors
# the same list Zig-side at engine register()/pick so an arm that cannot graft
# never registers; the Python gate re-checks the same fields at door admission.
# Keep in sync with compatible().
COMPAT_FIELDS = ("n_head_kv", "head_dim", "head_dim_v", "rope_style", "rope_theta", "n_tokens", "pos0")


def spec(desc: wire.Descriptor) -> dict:
    """The session-static field values compatible() compares, for mirroring
    into a non-Python arm spec (e.g. splice-core's register/pick check). A
    latent, looped or indexed cache adds its layout; an ordinary one hashes as before."""
    out = {k: getattr(desc, k) for k in COMPAT_FIELDS}
    if layout := _layout(desc):
        out["layout"] = layout
    return out


def _layout(desc: wire.Descriptor) -> dict:
    """What the cache holds beyond per-head K and V for every token of every layer."""
    fields = json.loads(desc.to_json())
    layout = {k: fields[k] for k in ("latent", "loop", "index") if k in fields}
    if "index" in layout:
        layout["index"].pop("fmt")  # encodings may differ, as for K and V
    return layout


def spec_hash(desc: wire.Descriptor) -> int:
    """u64 digest of spec() — the arm-spec comparison key.

    rope_style is a string and rope_theta a float, so a raw u64 tuple needs
    an encoding; a hash sidesteps it. Register/pick checks compare equality
    of this value — equal hash means compatible() would pass on the static
    fields. Canonical JSON (sorted keys, default separators) is the input.
    """
    canon = json.dumps(spec(desc), sort_keys=True).encode()
    return int.from_bytes(hashlib.sha256(canon).digest()[:8], "big")


def compatible(sender: wire.Descriptor, target: wire.Descriptor) -> bool:
    """Whether `target` can graft `sender`'s KV state at all.

    K arrives post-RoPE and token counts pin the slot layout, so the receiver
    must match on heads, head dims, RoPE, token count, and position base.
    Encodings may differ -- the wire carries the source format and the
    receiver decodes -- but a shape or RoPE mismatch means there is no KV to
    swap and the gate must deny, whatever the latency numbers say.
    """
    return spec(sender) == spec(target)


def slice_desc(desc: wire.Descriptor, layer_lo: int, layer_hi: int) -> wire.Descriptor:
    """The descriptor of a mid-flight slice: model layers [lo, hi) as KV layers 0..hi-lo."""
    if desc.loop is not None or desc.index is not None:
        # A later pass reads the first pass's cache, and a shared layer the selection of an indexed one.
        raise ValueError("a looped or indexed cache moves whole, not by layer slice")
    kv = desc.kv_layers or list(range(desc.n_layer))
    if not 0 <= layer_lo < layer_hi <= desc.n_layer:
        raise ValueError(f"layer slice [{layer_lo},{layer_hi}) outside n_layer {desc.n_layer}")
    return replace(
        desc,
        n_layer=layer_hi - layer_lo,
        kv_layers=kv[layer_lo:layer_hi],
        layer_formats=desc.layer_formats[layer_lo:layer_hi] if desc.layer_formats else [],
        state_layers=[],
        state_shapes={},
    )


def slice_wire_bytes(desc: wire.Descriptor, layer_lo: int, layer_hi: int, tokens_per_chunk: int) -> int:
    """Total stream bytes for a layer slice: frames + descriptor + tokens + chunks + END."""
    return costmodel.stream_bytes(slice_desc(desc, layer_lo, layer_hi), tokens_per_chunk)


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    boundary: Boundary
    transfer_s: float  # one-time cost of the slice stream, 0 at clean boundaries
    saving_s: float  # drift the swap removes over the remaining decode
    layers: tuple[int, int] | None  # model layer range carried, mid-sequence only
    reason: str


@dataclass(frozen=True)
class SwapGate:
    """Decides whether a KV-carrying swap pays for itself.

    link: the path the slice would take (costmodel.LINKS entries, or a
    measured Link). setup_s: the fixed cost of opening the stream (connect,
    descriptor, scheduling). tokens_per_chunk: the chunking the sender uses.
    """

    link: costmodel.Link
    setup_s: float = 2e-3
    tokens_per_chunk: int = 64

    def at_request_boundary(self) -> GateDecision:
        return GateDecision(True, Boundary.REQUEST, 0.0, 0.0, None, "no live KV")

    def at_phase_boundary(self, desc: wire.Descriptor, target: wire.Descriptor | None = None) -> GateDecision:
        if target is not None and not compatible(desc, target):
            return GateDecision(False, Boundary.PHASE, 0.0, 0.0, None, "target cannot hold this KV state")
        transfer = self.link.transfer_s(costmodel.stream_bytes(desc, self.tokens_per_chunk)) + self.setup_s
        return GateDecision(True, Boundary.PHASE, transfer, 0.0, (0, desc.n_layer), "full-KV prefill handoff")

    def slice_transfer_s(self, desc: wire.Descriptor, layer_lo: int, layer_hi: int) -> float:
        n = slice_wire_bytes(desc, layer_lo, layer_hi, self.tokens_per_chunk)
        return self.setup_s + self.link.transfer_s(n)

    def mid_sequence(
        self,
        desc: wire.Descriptor,
        layer_lo: int,
        layer_hi: int,
        drift_s_per_token: float,
        remaining_tokens: int,
        target: wire.Descriptor | None = None,
    ) -> GateDecision:
        """Whether a live swap of layers [lo,hi) is worth its one-time transfer.

        saving = drift_per_token x remaining_tokens must exceed the slice's
        transfer cost; the gate refuses otherwise (the swap would add latency,
        not remove it). Without a compatible target it refuses regardless of
        the latency numbers -- there is no KV state to carry.
        """
        if target is not None and not compatible(desc, target):
            return GateDecision(
                False,
                Boundary.MID_SEQUENCE,
                0.0,
                0.0,
                (layer_lo, layer_hi),
                "target cannot hold this KV state",
            )
        if drift_s_per_token < 0 or remaining_tokens < 1:
            raise ValueError("drift and remaining_tokens must be non-negative, tokens >= 1")
        transfer = self.slice_transfer_s(desc, layer_lo, layer_hi)
        saving = drift_s_per_token * remaining_tokens
        allowed = saving > transfer
        reason = (
            f"projected saving {saving * 1e3:.2f} ms > slice transfer {transfer * 1e3:.2f} ms"
            if allowed
            else f"projected saving {saving * 1e3:.2f} ms <= slice transfer {transfer * 1e3:.2f} ms"
        )
        return GateDecision(allowed, Boundary.MID_SEQUENCE, transfer, saving, (layer_lo, layer_hi), reason)


def send_slice(
    sock,
    desc: wire.Descriptor,
    tokens: Iterable,
    layers: list[tuple[EncodedTensor, EncodedTensor]],
    layer_lo: int,
    layer_hi: int,
    tokens_per_chunk: int = 64,
) -> int:
    """Stream model layers [lo, hi) of a live sequence, tagged via kv_layers."""
    sd = slice_desc(desc, layer_lo, layer_hi)
    return transport.send(sock, sd, tokens, iter(layers[layer_lo:layer_hi]), tokens_per_chunk)


def _tensor_bytes(t: EncodedTensor) -> bytes:
    return b"".join(t.data[k].tobytes() for k in sorted(t.data))


def _same_tensor(a: EncodedTensor, b: EncodedTensor) -> bool:
    return (
        a.encoding == b.encoding
        and a.shape == b.shape
        and a.dim_order == b.dim_order
        and a.hadamard == b.hadamard
        and a.params == b.params
        and _tensor_bytes(a) == _tensor_bytes(b)
    )


def verify_slice(
    seq: wire.Sequence,
    tokens: np.ndarray,
    layers: list[tuple[EncodedTensor, EncodedTensor]],
    layer_lo: int,
    layer_hi: int,
) -> None:
    """Bit-exact proof that `seq` (received) carries model layers [lo,hi) of `layers`."""
    want_kv = list(range(layer_lo, layer_hi))
    got_kv = seq.desc.kv_layers or list(range(seq.desc.n_layer))
    if got_kv != want_kv:
        raise ValueError(f"slice carried kv_layers {got_kv}, expected {want_kv}")
    if not np.array_equal(seq.tokens, np.asarray(tokens, "<u4")):
        raise ValueError("slice token ids differ from the source sequence")
    for i, model_layer in enumerate(want_kv):
        if not _same_tensor(seq.k[i], layers[model_layer][0]) or not _same_tensor(seq.v[i], layers[model_layer][1]):
            raise ValueError(f"KV bytes of model layer {model_layer} differ")


def main(argv=None) -> int:
    """Door-admission hook: print the arm spec hash for a wire Descriptor.

      python -m xkv.swapgate hash           # Descriptor JSON on stdin -> u64
      python -m xkv.swapgate hash FILE      # same, from a file
      python -m xkv.swapgate check A B      # exit 0 iff compatible(A, B)

    When `splice-door` admits an alternate engine, it pipes the descriptor
    through `hash` and passes the resulting u64 to the Zig door via
    `SPLICE_SPECHASH_*`; Zig stores and compares it but never invokes this
    module. A zero env hash means "no spec" and requires full replay;
    malformed descriptor JSON exits nonzero rather than printing 0.
    """
    import sys

    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] not in ("hash", "check"):
        print(__doc__, file=sys.stderr)
        return 2

    def read(p):
        with open(p, "rb") as f:
            return f.read()

    if args[0] == "hash":
        raw = read(args[1]) if len(args) > 1 else sys.stdin.buffer.read()
        print(f"0x{spec_hash(wire.Descriptor.from_json(raw)):016x}")
        return 0
    a, b = (wire.Descriptor.from_json(read(f)) for f in args[1:3])
    return 0 if compatible(a, b) else 1


if __name__ == "__main__":
    raise SystemExit(main())
