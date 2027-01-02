"""XKV descriptor contract: VERSION, the TensorFormat/Descriptor schema, and a stdlib-only CLI.

This module imports only the standard library so callers outside the xkv-bridge lane can run it as a plain
script: the repo lane boundary (tools/boundaries.py) forbids other lanes importing `xkv`, so the composer
router validates a wire descriptor by running `python xkv/desc.py describe` as a subprocess — the same
pattern layer-splice uses for xkv.wshare. wire.py re-exports everything defined here and adds the tensor
plumbing that needs numpy; the descriptor schema stays canonical in exactly one place.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

VERSION = 1
FRAME = struct.Struct("<4sBBHIIQ")  # magic, type, flags, reserved, seq, crc32, payload_len
STATE_HEAD = struct.Struct("<II")  # model layer, kind (index in STATE_KINDS)
STATE_KINDS = ("conv", "delta")
ENCODINGS = ("f32", "f16", "bf16", "f8e4m3", "q8_0", "mlx_affine")
SCALE_DTYPES = ("f16", "bf16", "f32")
MAX_DESCRIPTOR_BYTES = 1 << 20
MAX_LAYERS = 4096
MAX_KV_HEADS = 4096  # Each plane needs a receive buffer view per head, even for a single token.
MAX_TOKENS = 1 << 24
MAX_EXTRA_KEYS = 64
MAX_EXTRA_DEPTH = 4


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r} in XKV descriptor")
        out[key] = value
    return out


def _reject_nonfinite_constant(token: str):
    raise ValueError(f"non-finite JSON constant {token!r} in XKV descriptor")


def _validate_extra(value: object, *, depth: int = 0) -> None:
    if depth > MAX_EXTRA_DEPTH:
        raise ValueError(f"extra exceeds maximum nesting depth {MAX_EXTRA_DEPTH}")
    if isinstance(value, dict):
        if depth == 0 and len(value) > MAX_EXTRA_KEYS:
            raise ValueError(f"extra exceeds maximum of {MAX_EXTRA_KEYS} keys")
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("extra keys must be strings")
            _validate_extra(v, depth=depth + 1)
        return
    if isinstance(value, list):
        for item in value:
            _validate_extra(item, depth=depth + 1)
        return
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("extra floats must be finite")
        return
    raise ValueError(f"unsupported extra value type {type(value).__name__}")


@dataclass(frozen=True)
class TensorFormat:
    encoding: str
    dim_order: str = "hf"
    hadamard: int = 0
    group_size: int = 0  # mlx_affine
    bits: int = 0  # mlx_affine
    scale_dtype: str = ""  # mlx_affine scales and biases: f16 | bf16 | f32


@dataclass(frozen=True)
class LayerFormats:
    """Per-layer KV precision override: None inherits the descriptor's
    uniform format, so a stream can carry fp16/bf16 anchor layers and q8/q4
    middle layers without any uniform-format upcast. Indexed by KV layer i
    (the same index CHUNK frames name), not by model layer."""

    k: TensorFormat | None = None
    v: TensorFormat | None = None


@dataclass(frozen=True)
class LoopCache:
    """A looped trunk's cache (GLM-5.4). KV layer i is the i-th layer executed: layers
    [start, end) run `count` times, and every pass has its own KV layers. The first pass keeps
    every token. Later passes read the first pass's cache and keep only their last `window`."""

    start: int
    end: int
    count: int
    window: int


@dataclass(frozen=True)
class IndexKeys:
    """Sparse-attention indexer keys, one `dim`-wide row per token of each KV layer in `layers`.
    The receiver scores them to pick the tokens each later query attends to."""

    layers: tuple[int, ...]
    dim: int
    fmt: TensorFormat


@dataclass(frozen=True)
class Descriptor:
    model_id: str
    n_layer: int
    n_head_kv: int
    head_dim: int
    head_dim_v: int
    rope_style: str  # split_half | interleaved: the receiver model's RoPE, for later tokens
    rope_theta: float
    n_tokens: int
    pos0: int
    k: TensorFormat
    v: TensorFormat
    next_token: int = -1  # first token sampled by the prefill engine, -1 = none
    version: int = VERSION
    extra: dict = field(default_factory=dict)
    kv_layers: list = field(default_factory=list)  # model layer of KV layer i; empty: layer i itself
    state_layers: list = field(default_factory=list)  # model layers that carry a recurrent state, not KV
    state_shapes: dict = field(default_factory=dict)  # kind -> shape of that float32 array per state layer
    layer_formats: list = field(default_factory=list)  # per-KV-layer precision override; empty: uniform k/v
    prefix_hash: str = ""  # two-segment handoff: hash of the read-only shared prefix; empty: one segment
    tail_offset_tokens: int = 0  # tokens the shared prefix spans; chunks may start here when the receiver holds it
    latent: bool = False  # MLA: K is the compressed latent and V the rotary key, not per-head keys and values
    loop: LoopCache | None = None
    index: IndexKeys | None = None

    def first_token(self, layer: int) -> int:
        """The first token KV layer `layer` holds: 0, except in a later pass of a looped trunk."""
        lp = self.loop
        if lp is None or not lp.end <= layer < lp.end + (lp.count - 1) * (lp.end - lp.start):
            return 0
        return max(0, self.n_tokens - lp.window)

    @property
    def wire_start(self) -> int:
        # `extra["prefix_hit"]` is validated as a strict bool by Descriptor.from_json.
        return self.tail_offset_tokens if self.prefix_hash and self.extra.get("prefix_hit") is True else 0

    def layer_format(self, which: int, layer: int) -> TensorFormat:
        """The effective K or V format of KV layer `layer`: its override, else the descriptor's uniform format."""
        if not self.layer_formats:
            return self.k if which == 0 else self.v
        if layer < 0 or layer >= len(self.layer_formats):
            raise ValueError(f"layer {layer} outside layer_formats[{len(self.layer_formats)}]")
        lf = self.layer_formats[layer]
        fmt = lf.k if which == 0 else lf.v
        return fmt if fmt is not None else (self.k if which == 0 else self.v)

    def state_frame_bytes(self) -> int:
        """Bytes of all STATE frames, headers included."""
        per_layer = sum(FRAME.size + STATE_HEAD.size + 4 * int(math.prod(s)) for s in self.state_shapes.values())
        return len(self.state_layers) * per_layer

    def to_json(self) -> bytes:
        # Original v1 readers construct Descriptor(**json) and reject unknown keys.
        fields = asdict(self)
        for key in ("layer_formats", "prefix_hash", "tail_offset_tokens", "latent", "loop", "index"):
            if not fields[key]:
                del fields[key]
        return json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

    @staticmethod
    def from_json(b: bytes) -> Descriptor:
        if not isinstance(b, (bytes, bytearray, memoryview)):
            raise ValueError("XKV descriptor must be bytes")
        if len(b) > MAX_DESCRIPTOR_BYTES:
            raise ValueError(f"XKV descriptor exceeds {MAX_DESCRIPTOR_BYTES} bytes")
        try:
            text = bytes(b).decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError("XKV descriptor must be valid UTF-8") from e
        try:
            d = json.loads(
                text,
                object_pairs_hook=_no_duplicate_keys,
                parse_constant=_reject_nonfinite_constant,
            )
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid XKV descriptor JSON: {e.msg}") from e
        if not isinstance(d, dict):
            raise ValueError("XKV descriptor must be a JSON object")
        ver = d.get("version")
        if type(ver) is not int or ver != VERSION:
            raise ValueError(f"unsupported XKV version {ver!r}")
        for name in ("n_layer", "n_head_kv", "head_dim", "head_dim_v"):
            if type(d.get(name)) is not int or d[name] < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("n_tokens", "pos0"):
            if type(d.get(name)) is not int or d[name] < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        # Bound the layer set and token geometry before expanding either from untrusted JSON.
        if d["n_layer"] > MAX_LAYERS or d["n_head_kv"] > MAX_KV_HEADS or d["n_tokens"] > MAX_TOKENS:
            raise ValueError("XKV descriptor exceeds layer, head or token limit")
        if not isinstance(d.get("model_id"), str) or not isinstance(d.get("rope_style"), str):
            raise ValueError("model_id and rope_style must be strings")
        rt = d.get("rope_theta")
        if isinstance(rt, bool) or not isinstance(rt, (int, float)):
            raise ValueError("rope_theta must be a finite positive number")
        try:
            rt_f = float(rt)
        except OverflowError as e:
            raise ValueError("rope_theta must be a finite positive number") from e
        if not math.isfinite(rt_f) or rt_f <= 0:
            raise ValueError("rope_theta must be a finite positive number")
        d["k"] = _validate_tensor_format(d.get("k"), d["head_dim"])
        d["v"] = _validate_tensor_format(d.get("v"), d["head_dim_v"])
        nt = d.get("next_token", -1)
        if type(nt) is not int or not -1 <= nt < 2**32:
            raise ValueError("next_token must be -1 or a u32 token id")
        tail = d.get("tail_offset_tokens", 0)
        if type(tail) is not int or not 0 <= tail <= d["n_tokens"]:
            raise ValueError("tail_offset_tokens must be an integer within n_tokens")
        extra = d.get("extra", {})
        if not isinstance(extra, dict):
            raise ValueError("extra must be an object")
        _validate_extra(extra)
        if "prefix_hit" in extra and type(extra["prefix_hit"]) is not bool:
            raise ValueError("extra.prefix_hit must be a boolean")
        if not isinstance(d.get("prefix_hash", ""), str):
            raise ValueError("prefix_hash must be a string")
        kv = d.get("kv_layers", [])
        if (not isinstance(kv, list)
                or (kv and (len(kv) != d["n_layer"] or len(set(kv)) != len(kv)))
                or any(type(i) is not int or i < 0 for i in kv)):
            raise ValueError("kv_layers must be n_layer distinct non-negative model layer ids")
        sl = d.get("state_layers", [])
        if (not isinstance(sl, list) or len(set(sl)) != len(sl)
                or any(type(i) is not int or i < 0 for i in sl)):
            raise ValueError("state_layers must be distinct non-negative model layer ids")
        if set(sl) & set(kv or range(d["n_layer"])):
            raise ValueError("a model layer cannot carry both KV and a recurrent state")
        ss = d.get("state_shapes", {})
        if (not isinstance(ss, dict)
                or any(k not in STATE_KINDS or not isinstance(s, list) or not s
                       or any(type(x) is not int or x < 1 for x in s)
                       for k, s in ss.items())):
            raise ValueError("state_shapes must name STATE_KINDS with positive int shapes")
        lf = d.get("layer_formats", [])
        if not isinstance(lf, list) or len(lf) not in (0, d["n_layer"]):
            raise ValueError("layer_formats must be empty or cover n_layer")
        d["layer_formats"] = [_layer_formats(entry, d["head_dim"], d["head_dim_v"]) for entry in lf]
        if type(d.get("latent", False)) is not bool:
            raise ValueError("latent must be a boolean")
        d["loop"] = _loop_cache(d.get("loop"), d["n_layer"])
        d["index"] = _index_keys(d.get("index"), d["n_layer"])
        if d["loop"] is not None and kv:
            raise ValueError("a looped cache numbers its KV layers by execution, not by kv_layers")
        if (d["loop"] or d["index"]) and (d.get("prefix_hash") or tail):
            # A window ends with the sequence, so a shorter shared prefix holds other tokens.
            raise ValueError("a looped or indexed cache cannot use the two-segment prefix handoff")
        try:
            return Descriptor(**d)
        except TypeError as e:
            raise ValueError("invalid XKV descriptor fields") from e


def _loop_cache(raw, n_layer: int) -> LoopCache | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"start", "end", "count", "window"} or any(
            type(v) is not int for v in raw.values()):
        raise ValueError("loop must hold the integers start, end, count and window")
    lp = LoopCache(**raw)
    if not (0 <= lp.start < lp.end and lp.count >= 2 and lp.window >= 1
            and lp.end + (lp.count - 1) * (lp.end - lp.start) <= n_layer):
        raise ValueError("loop does not fit n_layer executed layers")
    return lp


def _index_keys(raw, n_layer: int) -> IndexKeys | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"layers", "dim", "fmt"}:
        raise ValueError("index must hold layers, dim and fmt")
    layers, dim = raw["layers"], raw["dim"]
    if type(dim) is not int or dim < 1:
        raise ValueError("index dim must be a positive integer")
    if (not isinstance(layers, list) or not layers or any(type(i) is not int or not 0 <= i < n_layer for i in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError("index layers must be distinct KV layers")
    return IndexKeys(tuple(layers), dim, _validate_tensor_format(raw["fmt"], dim))


def _validate_tensor_format(raw, head_dim: int) -> TensorFormat:
    if not isinstance(raw, dict):
        raise ValueError("tensor format must be an object")
    try:
        fmt = TensorFormat(**raw)
    except TypeError as e:
        raise ValueError("invalid tensor format") from e
    if fmt.encoding not in ENCODINGS:
        raise ValueError(f"unsupported tensor encoding {fmt.encoding!r}")
    if not isinstance(fmt.dim_order, str) or not fmt.dim_order:
        raise ValueError("dim_order must be a non-empty string")
    for name in ("hadamard", "group_size", "bits"):
        value = getattr(fmt, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if not isinstance(fmt.scale_dtype, str):
        raise ValueError("scale_dtype must be a string")
    _validate_layout(fmt, head_dim)
    return fmt


def _validate_layout(fmt: TensorFormat, head_dim: int) -> None:
    if fmt.hadamard and ((fmt.hadamard & (fmt.hadamard - 1)) != 0 or head_dim % fmt.hadamard != 0):
        raise ValueError("hadamard must be a power of two dividing head_dim")
    if fmt.encoding not in ("q8_0", "mlx_affine"):
        return
    if fmt.dim_order not in ("hf", "ggml_llama_permuted"):
        raise ValueError(f"unsupported quantized dim_order {fmt.dim_order!r}")
    if fmt.encoding == "q8_0":
        if head_dim % 32 != 0:
            raise ValueError("q8_0 requires head_dim divisible by 32")
        if fmt.bits or fmt.group_size or fmt.scale_dtype:
            raise ValueError("q8_0 cannot carry mlx_affine parameters")
    else:
        _validate_affine(fmt, head_dim)


def _validate_affine(fmt: TensorFormat, head_dim: int) -> None:
    if fmt.group_size < 1 or head_dim % fmt.group_size != 0:
        raise ValueError("mlx_affine group_size must be a positive integer dividing head_dim")
    if fmt.bits not in (2, 4, 8) or (head_dim * fmt.bits) % 32 != 0:
        raise ValueError("mlx_affine bits must be 2, 4, or 8 with head_dim*bits divisible by 32")
    if fmt.scale_dtype not in SCALE_DTYPES:
        raise ValueError(f"unsupported mlx_affine scale_dtype {fmt.scale_dtype!r}")


def _layer_formats(entry: dict | None, head_dim: int, head_dim_v: int) -> LayerFormats:
    if entry is None:
        return LayerFormats()
    if not isinstance(entry, dict) or entry.keys() - {"k", "v"}:
        raise ValueError("layer_formats entries must name K/V overrides or be null")
    dims = {"k": head_dim, "v": head_dim_v}
    return LayerFormats(**{
        key: _validate_tensor_format(fmt, dims[key]) for key, fmt in entry.items() if fmt is not None
    })


def _main(argv: Sequence[str]) -> int:
    """Argv surface for callers outside the xkv-bridge lane (see the module docstring).

    `describe` reads one descriptor JSON document on stdin, parses it with the canonical
    Descriptor.from_json, and prints the normalized descriptor as one JSON object on stdout;
    a bad descriptor exits nonzero with the reason on stderr.
    """
    if argv != ["describe"]:
        print("usage: desc.py describe", file=sys.stderr)
        return 2
    try:
        raw = sys.stdin.buffer.read(MAX_DESCRIPTOR_BYTES + 1)
        if len(raw) > MAX_DESCRIPTOR_BYTES:
            raise ValueError(f"XKV descriptor exceeds {MAX_DESCRIPTOR_BYTES} bytes")
        desc = Descriptor.from_json(raw)
    except Exception as e:
        print(f"desc describe: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(desc.to_json().decode() + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
