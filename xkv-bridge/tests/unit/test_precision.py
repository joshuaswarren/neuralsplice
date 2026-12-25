"""Weight-precision records: parsing, matching, wire carriage."""

from __future__ import annotations

import json
import struct

from xkv import precision, wire


def _gguf_header(file_type: int, big_array: bool = False) -> bytes:
    """A minimal GGUF v3 header whose only kv is general.file_type, optionally
    preceded by a multi-megabyte string array like a tokenizer's."""
    out = struct.pack("<4sIQQ", b"GGUF", 3, 0, 2 if big_array else 1)
    if big_array:
        key = b"tokenizer.ggml.tokens"
        blob = b"x" * (1 << 21)  # a single string past the old 1MB head read
        out += (
            struct.pack("<Q", len(key)) + key
            + struct.pack("<IIQ", 9, 8, 1)  # ARRAY of STRING, 1 element
            + struct.pack("<Q", len(blob)) + blob
        )
    key = b"general.file_type"
    return out + struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, file_type)


def test_from_gguf_reads_file_type(tmp_path):
    p = tmp_path / "m.gguf"
    p.write_bytes(_gguf_header(15))
    assert precision.from_gguf(str(p)) == {"scheme": "ggml", "type": "Q4_K_M"}
    p.write_bytes(_gguf_header(32))
    assert precision.from_gguf(str(p))["type"] == "BF16"


def test_from_gguf_file_type_past_a_big_array(tmp_path):
    """A real GGUF's tokenizer metadata exceeds any fixed head read — the
    file_type lookup must walk the stream, not a bounded buffer."""
    p = tmp_path / "m.gguf"
    p.write_bytes(_gguf_header(7, big_array=True))
    assert precision.from_gguf(str(p)) == {"scheme": "ggml", "type": "Q8_0"}


def test_from_gguf_rejects_non_gguf(tmp_path):
    p = tmp_path / "m.bin"
    p.write_bytes(b"not a gguf file at all")
    try:
        precision.from_gguf(str(p))
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_from_hf_dir_quantized_and_float(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}}))
    rec = precision.from_hf_dir(str(d))
    assert rec == {"scheme": "mlx", "type": "affine-4bit-g64-affine"}

    (d / "config.json").write_text(json.dumps({"torch_dtype": "bfloat16"}))
    assert precision.from_hf_dir(str(d)) == {"scheme": "float", "type": "BF16"}
    # Composite (VLM-style) configs carry the language model under text_config.
    (d / "config.json").write_text(json.dumps(
        {"model_type": "qwen3_5_vl", "text_config": {"dtype": "bfloat16"}}))
    assert precision.from_hf_dir(str(d)) == {"scheme": "float", "type": "BF16"}


def test_matches_same_effective_weights():
    bf16_gguf = {"scheme": "ggml", "type": "BF16"}
    bf16_hf = {"scheme": "float", "type": "BF16"}
    q4km = {"scheme": "ggml", "type": "Q4_K_M"}
    mlx4 = {"scheme": "mlx", "type": "affine-4bit-g64-affine"}

    assert precision.matches(q4km, dict(q4km)) is True
    # A bf16 GGUF and a bfloat16 HF dir store the same weight values —
    # float records match on type across container schemes.
    assert precision.matches(bf16_gguf, bf16_hf) is True
    assert precision.matches(bf16_gguf, {"scheme": "float", "type": "F16"}) is False
    assert precision.matches(q4km, mlx4) is False
    # Same quantized type string but a different scheme still cannot match.
    assert precision.matches(q4km, dict(q4km, scheme="mlx")) is False
    assert precision.matches(None, q4km) is None
    assert precision.matches({"scheme": "float", "type": "unknown"}, q4km) is None


def test_weight_precision_survives_descriptor_json():
    d = wire.Descriptor(
        model_id="m", n_layer=28, n_head_kv=4, head_dim=128, head_dim_v=128,
        rope_style="split_half", rope_theta=1e6, n_tokens=9, pos0=0,
        k=wire.TensorFormat(encoding="f16", dim_order="htd"),
        v=wire.TensorFormat(encoding="f16", dim_order="htd"),
        extra={"weight_precision": {"scheme": "ggml", "type": "BF16"}},
    )
    rt = wire.Descriptor.from_json(d.to_json())
    assert rt.extra["weight_precision"] == {"scheme": "ggml", "type": "BF16"}


def _gguf_kv(key: bytes, vtype: int, payload: bytes) -> bytes:
    """One metadata entry after the header: key, value type, raw value."""
    return struct.pack("<Q", len(key)) + key + struct.pack("<I", vtype) + payload


def test_from_gguf_unknown_array_element_type_refuses(tmp_path):
    """An out-of-spec array element type (a nested array, or any code the
    scalar table does not carry) used to die in a dict lookup — KeyError
    out of a function whose contract is ValueError on malformed input."""
    for etype in (9, 13, 255):
        head = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
        body = _gguf_kv(b"tokenizer.ggml.tokens", 9,
                        struct.pack("<IQ", etype, 0))  # ARRAY of <etype>, 0 elements
        p = tmp_path / f"a{etype}.gguf"
        p.write_bytes(head + body)
        try:
            precision.from_gguf(str(p))
            assert False, f"expected ValueError for etype {etype}"
        except ValueError:
            pass


def test_from_gguf_unknown_value_type_refuses(tmp_path):
    """vtype past the GGUF type enum hit fmt lookup the same way."""
    head = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
    body = _gguf_kv(b"some.key", 42, b"")
    p = tmp_path / "v.gguf"
    p.write_bytes(head + body)
    try:
        precision.from_gguf(str(p))
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_from_gguf_scalar_arrays_still_skip(tmp_path):
    """In-spec array element types keep walking the stream to file_type."""
    head = struct.pack("<4sIQQ", b"GGUF", 3, 0, 2)
    arr = _gguf_kv(b"m.floats", 9, struct.pack("<IQ", 6, 3) + struct.pack("<fff", 1.0, 2.0, 3.0))
    key = b"general.file_type"
    p = tmp_path / "ok.gguf"
    p.write_bytes(head + arr + struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, 15))
    assert precision.from_gguf(str(p)) == {"scheme": "ggml", "type": "Q4_K_M"}


def test_from_hf_dir_malformed_sub_configs(tmp_path):
    """A non-object config, a text_config that is not a dict, and a
    non-dict quantization used to die in attribute lookups; they are
    skipped or refused like every other malformed input."""
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(["not", "an", "object"]))
    try:
        precision.from_hf_dir(str(d))
        assert False, "expected ValueError"
    except ValueError:
        pass
    # text_config as a string is ignored; the top-level dtype still reads.
    (d / "config.json").write_text(json.dumps(
        {"text_config": "bogus", "torch_dtype": "float16"}))
    assert precision.from_hf_dir(str(d)) == {"scheme": "float", "type": "F16"}
    # quantization in a form we cannot read is refused, not reported as a
    # full-precision match: falling through to dtype printed a false
    # "matched" against an F32 GGUF (whs's fail-open finding).
    (d / "config.json").write_text(json.dumps(
        {"quantization": "q4", "dtype": "float32"}))
    try:
        precision.from_hf_dir(str(d))
        assert False, "expected ValueError"
    except ValueError as e:
        assert "quantization" in str(e)
