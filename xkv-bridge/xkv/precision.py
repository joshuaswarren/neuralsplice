"""Weight-precision records: the axis the KV wire does not carry.

A split pair whose two checkpoints differ in quantization computes its state
under different effective weights; token parity then holds only statistically,
at near-tie positions (receipts/2026-12-12-xkv-matched-precision/). Each side
carries its record in descriptor extra["weight_precision"] so a receipt can say
whether its parity claim was matched-precision.
"""

from __future__ import annotations

import io
import json
import os
import struct

# llama.cpp llama_ftype values for general.file_type (see llama.h).
GGUF_FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0",
    9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L",
    14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
    19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS",
    24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S",
    29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
    37: "TQ2_0", 38: "MXFP4_MOE", 39: "NVFP4",
}

_GGUF_SCALAR_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_SCALAR_FMTS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_GGUF_STRING, _GGUF_ARRAY = 8, 9

_HF_FLOAT_TYPES = {"bfloat16": "BF16", "float16": "F16", "float32": "F32", "float64": "F64"}


def _gguf_file_type(f: io.BufferedReader) -> int | None:
    """general.file_type from a GGUF v2/v3 header; metadata walks off the
    stream so tokenizer arrays of any size stay out of memory."""

    def take(fmt):
        b = f.read(struct.calcsize(fmt))
        if len(b) != struct.calcsize(fmt):
            raise ValueError("truncated GGUF metadata")
        return struct.unpack(fmt, b)[0]

    def skip(n):
        f.seek(n, os.SEEK_CUR) if f.seekable() else f.read(n)

    def take_str():
        n = take("<Q")
        b = f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF string")
        return b

    head = f.read(24)
    if len(head) < 24:
        raise ValueError("too short to be a GGUF file")
    magic, version, _n_tensors, n_kv = struct.unpack("<4sIQQ", head)
    if magic != b"GGUF" or version not in (2, 3):
        raise ValueError(f"not a GGUF v2/v3 file: {magic!r} v{version}")
    for _ in range(n_kv):
        key = take_str()
        vtype = take("<I")
        if key == b"general.file_type" and vtype == 4:
            return take("<I")
        if vtype == _GGUF_STRING:
            take_str()
        elif vtype == _GGUF_ARRAY:
            etype, count = take("<I"), take("<Q")
            if etype == _GGUF_STRING:
                for _ in range(count):
                    n = take("<Q")
                    skip(n)
            elif etype in _GGUF_SCALAR_BYTES:
                skip(_GGUF_SCALAR_BYTES[etype] * count)
            else:
                raise ValueError(f"unsupported GGUF array element type {etype}")
        else:
            fmt = _GGUF_SCALAR_FMTS.get(vtype)
            if fmt is None:
                raise ValueError(f"unsupported GGUF metadata value type {vtype}")
            take(fmt)
    return None


def from_gguf(path: str) -> dict:
    """The checkpoint precision of a GGUF model file."""
    with open(path, "rb") as f:
        ft = _gguf_file_type(f)
    if ft is None:
        raise ValueError(f"{path}: no general.file_type in GGUF metadata")
    return {"scheme": "ggml", "type": GGUF_FILE_TYPES.get(ft, f"FILE_TYPE_{ft}")}


def from_hf_dir(model_dir: str) -> dict:
    """The checkpoint precision of an HF/MLX model directory's config.json."""
    with open(f"{model_dir.rstrip('/')}/config.json") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{model_dir}/config.json: the config is not an object")
    # Composite configs (VLMs etc.) carry the language model under a sub-config.
    subs = [s for s in (cfg.get(k) for k in ("text_config", "llm_config", "language_config"))
            if isinstance(s, dict)]
    for c in (cfg, *subs):
        q = c.get("quantization")
        if isinstance(q, dict) and q:
            return {"scheme": "mlx", "type": f"affine-{q.get('bits')}bit-g{q.get('group_size')}-{q.get('mode', 'affine')}"}
        if q is not None:
            # A quantization field in a form we cannot read must not fall
            # through to the dtype: that reports a full-precision match
            # against an F32 GGUF and the parity output prints a false
            # "matched". Refuse loudly; mlx_decode records None.
            raise ValueError(
                f"{model_dir}/config.json: quantization must be an object, got {q!r}")
        dtype = c.get("dtype") or c.get("torch_dtype")
        if isinstance(dtype, str) and dtype:
            return {"scheme": "float", "type": _HF_FLOAT_TYPES.get(dtype, dtype)}
    return {"scheme": "float", "type": "unknown"}


_FLOAT_TYPES = set(_HF_FLOAT_TYPES.values())


def matches(a: dict | None, b: dict | None) -> bool | None:
    """True when both records name the same effective weights; None when either is unknown.

    Float records match on type alone across schemes — a BF16 GGUF and a
    bfloat16 HF dir store the same weight values (llama.cpp's f32 upcast of
    1d tensors is lossless). Quantized records need scheme equality too:
    ggml Q4_K_M and an mlx affine-4bit group do not hold the same values.
    """
    if not a or not b or "unknown" in (a.get("type"), b.get("type")):
        return None
    if a.get("type") != b.get("type"):
        return False
    if a["type"] in _FLOAT_TYPES:
        return True
    return a.get("scheme") == b.get("scheme")
