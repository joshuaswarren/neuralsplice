"""The model-facts probe the composer lane calls as a subprocess."""

import json
import struct
import subprocess
import sys
from pathlib import Path

from layersplice import gguf_facts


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
