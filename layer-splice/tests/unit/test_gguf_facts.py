"""The model-facts probe the composer lane calls as a subprocess."""

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

from layersplice import auto_router, gguf_facts


def _text(value: str) -> bytes:
    return struct.pack("<Q", len(value)) + value.encode()


def _gguf(path: Path, **keys) -> Path:
    body = b"".join(
        _text(key) + (struct.pack("<I", 8) + _text(value) if isinstance(value, str)
                      else struct.pack("<II", 4, value))
        for key, value in keys.items())
    path.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 0, len(keys)) + body + bytes(1000))
    return path


LLAMA = {"general.architecture": "llama", "llama.block_count": 32, "llama.embedding_length": 4096,
         "llama.attention.head_count": 32, "llama.attention.head_count_kv": 8,
         "llama.feed_forward_length": 14336, "llama.context_length": 131072, "llama.vocab_size": 128256}


def test_mapped_metadata_preserves_the_exact_token_map_and_layout(tmp_path):
    def field(name, ty, value):
        return _text(name) + struct.pack("<I", ty) + value

    def strings(*values):
        return struct.pack("<IQ", 8, len(values)) + b"".join(
            struct.pack("<Q", len(v)) + v for v in values)

    token_array = strings(b"a", b"", b"\xff", "中".encode(), b"a")
    # The string array is deliberately surrounded by other, unaligned fields.
    fields = [
        field("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 4)),
        field("tokenizer.ggml.merges", 9, strings(b"a b", b"\xfe")),
        field("tokenizer.ggml.tokens", 9, token_array),
        field("tokenizer.ggml.scores", 9, struct.pack("<IQ3f", 6, 3, .5, -1, 2)),
        field("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 1)),
        field("qwen4exp.attention.head_count_kv", 9, struct.pack("<IQ3I", 4, 3, 8, 0, 8)),
        field("general.architecture", 8, _text("qwen4exp")),
        field("qwen4exp.rope.freq_base", 12, struct.pack("<d", 500000.0)),
        field("tokenizer.ggml.add_bos_token", 7, b"\x01"),
    ]
    model = tmp_path / "m.gguf"
    model.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 4, len(fields))
                      + b"".join(fields) + b"unread-descriptor-and-tensor-bytes")
    special = b'{"tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 4}'
    expected = {
        "tokenizer.ggml.eos_token_id": 4,
        "tokenizer.ggml.bos_token_id": 1,
        "qwen4exp.attention.head_count_kv": [8, 0, 8],
        "general.architecture": "qwen4exp",
        "qwen4exp.rope.freq_base": 500000.0,
        "tokenizer.ggml.add_bos_token": True,
        "_token_map": hashlib.sha256(token_array[12:] + special).hexdigest(),
        "_token_count": 5,
    }
    assert auto_router.read_gguf_meta(model) == expected
    assert auto_router.read_gguf_meta(model, want_arrays=True) == {
        **expected, "tokenizer.ggml.tokens": ["a", "", "\ufffd", "中", "a"],
        "tokenizer.ggml.merges": ["a b", "\ufffd"], "tokenizer.ggml.scores": [.5, -1.0, 2.0],
    }


def test_gguf_empty_token_array_is_distinct_from_absent(tmp_path):
    model = _gguf(tmp_path / "m.gguf", **LLAMA)
    assert auto_router.read_gguf_meta(model)["_token_map"] == ""
    field = _text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 0)
    model.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 0, 1) + field)
    assert auto_router.read_gguf_meta(model) == {
        "_token_count": 0, "_token_map": hashlib.sha256(b"{}").hexdigest(),
    }


def test_the_probe_prints_the_footprint_the_budget_computes(tmp_path, capsys):
    model = _gguf(tmp_path / "m.gguf", **LLAMA)
    assert gguf_facts.main([str(model)]) == 0
    facts = json.loads(capsys.readouterr().out)
    assert facts["n_layers"] == 32 and facts["weight_bytes"] == model.stat().st_size
    assert facts["kv_bytes_per_token"] == 2 * 32 * 8 * 128 * 2  # K and V, layers, KV heads, head size, f16
    assert facts["headroom_bytes"] == 2 << 30


def test_the_probe_refuses_a_non_gguf_and_a_missing_arg(tmp_path, capsys):
    bad = _gguf(tmp_path / "x.gguf")
    bad.write_bytes(bytes(100))
    assert gguf_facts.main([str(bad)]) == 2
    assert "not a GGUF" in capsys.readouterr().err
    assert gguf_facts.main([]) == 2


def test_the_module_runs_as_a_subprocess_the_way_composer_calls_it(tmp_path):
    model = _gguf(tmp_path / "m.gguf", **LLAMA)
    out = subprocess.run([sys.executable, "-m", "layersplice.gguf_facts", str(model)],
                         check=True, capture_output=True, text=True).stdout
    assert json.loads(out)["n_layers"] == 32
