"""Issue #663 regression: a zero-flag default start plans a context the
240K-class coding follow-up can run in.

The external RTX 3090 retest (report revision 889b0affdff3, retested commit
b7d047b62428) drove three true zero-flag default starts of the retested
artifact -- qwen4exp, IQ4_XS, one embedded NextN block, recurrent mask,
1 Mi trained context, 32,036,540,704 bytes -- on an idle 24 GiB card, and
"Default native: three starts and coding follow-up parity" failed
incomplete: all three starts exec'd plain llama-server at --ctx-size 8192
and the 245,760-token coding follow-up was refused with
exceed_context_size_error before any coding completion ran.

Two planner facts compose into that:

- the zero-flag IQ4_XS context step never ran for this model: embedded MTP
  counted as a drafter even though a recurrent model's native arm is plain
  (native_commands emits the plain reference alone for recurrent GGUFs and
  skips speculation arms), so nothing ever loads a drafter beside it;
- the context budget was a full-offload budget, which floors at the 8192
  default for weights bigger than the card, while the arm's own
  --n-gpu-layers budget funds a partial offload that serves far more.

This test replays that start on the planner alone: the artifact's metadata
as a header-only GGUF, probes stubbed to the retest card's shape (24 GiB,
nothing else loaded). It fails while the zero-flag start plans 8192 and
passes once the start plans a context that serves gpu_budget.CONTEXT_240K.
"""

from __future__ import annotations

import io
import json
import os
import struct
from contextlib import redirect_stdout
from pathlib import Path

from layersplice import auto_router, gpu_budget, splice_cli

ARCH = "qwen4exp"
# The retested artifact's metadata (the report's read-only diagnostic).
RETEST_META = {
    "file_type": 30,               # IQ4_XS
    "blocks": 41,                  # 40 trunk layers + 1 NextN
    "nextn_predict_layers": 1,     # embedded MTP -> the old draft gate closed
    "recurrent_mask": [True, True, True, False] * 10 + [True],
    "context_length": 1_048_576,
    "model_bytes": 32_036_540_704,
}
RETEST_VRAM = 24 << 30           # RTX 3090: 24 GiB, retest ran on an idle card
MODEL_NAME = "Qwen4-35B-A3B-IQ4_XS.gguf"


def _kv_str(key: str, value: str) -> bytes:
    kb, vb = key.encode(), value.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) \
        + struct.pack("<Q", len(vb)) + vb


def _kv_u32(key: str, value: int) -> bytes:
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, value)


def _kv_bools(key: str, values: list[bool]) -> bytes:
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IIQ", 9, 7, len(values)) \
        + bytes(1 if v else 0 for v in values)


def _write_retest_gguf(path: Path) -> Path:
    """A header-only GGUF with the retested artifact's metadata: enough for
    the planner, which reads keys and sizes, never tensors."""
    kvs = [
        _kv_str("general.architecture", ARCH),
        _kv_u32(f"{ARCH}.block_count", RETEST_META["blocks"]),
        _kv_u32(f"{ARCH}.nextn_predict_layers", RETEST_META["nextn_predict_layers"]),
        _kv_bools(f"{ARCH}.attention.recurrent_layers", RETEST_META["recurrent_mask"]),
        _kv_u32(f"{ARCH}.context_length", RETEST_META["context_length"]),
        _kv_u32(f"{ARCH}.embedding_length", 2048),
        _kv_u32(f"{ARCH}.attention.head_count", 16),
        _kv_u32(f"{ARCH}.attention.head_count_kv", 2),
        _kv_u32(f"{ARCH}.attention.key_length", 256),
        _kv_u32(f"{ARCH}.feed_forward_length", 512),
        _kv_u32(f"{ARCH}.vocab_size", 248_320),
        _kv_u32("general.file_type", RETEST_META["file_type"]),
    ]
    header = struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs))
    path.write_bytes(header + b"".join(kvs))
    return path


def _stub_retest_card(tmp_path: Path, monkeypatch) -> None:
    """The retest card's shape: one idle 24 GiB card, one llama-server on
    PATH, no tokenizer, no draft packs, no explicit draft flags."""
    tool = tmp_path / "tool"
    tool.write_text("#!/bin/sh\nexit 0\n")
    tool.chmod(0o755)
    monkeypatch.setattr(splice_cli, "find_splice_core", lambda: str(tool))
    monkeypatch.setattr(splice_cli, "find_llama_server", lambda: str(tool))
    monkeypatch.setattr(splice_cli, "find_tokenizer", lambda: ("", ""))
    monkeypatch.setattr(splice_cli, "collect_draft_candidates", lambda *a, **k: [])
    real_which = splice_cli.shutil.which
    monkeypatch.setattr(
        splice_cli.shutil, "which",
        lambda name, *a, **k: None if name == "llama-server" else real_which(name, *a, **k),
    )
    monkeypatch.setattr(auto_router, "probe_engines", lambda: {
        "llamacpp": {"spawnable": True, "kind": "bin", "verify": True,
                     "kv_precisions": ("fp16", "int8")},
    })
    monkeypatch.setattr(splice_cli.gpu_budget, "probe_vram_bytes", lambda: RETEST_VRAM)
    monkeypatch.setattr(splice_cli.gpu_budget, "probe_free_vram_bytes", lambda: RETEST_VRAM)
    monkeypatch.setattr(splice_cli.gpu_budget, "probe_unified_memory", lambda *a, **k: None)
    real_getsize = os.path.getsize

    def fake_getsize(path, *a, **k):
        try:
            if os.path.samefile(path, tmp_path / MODEL_NAME):
                return RETEST_META["model_bytes"]
        except OSError:
            pass
        return real_getsize(path, *a, **k)

    monkeypatch.setattr(os.path, "getsize", fake_getsize)


def _argv_flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_zero_flag_default_start_serves_the_240k_coding_follow_up(
    tmp_path: Path, monkeypatch,
):
    model = _write_retest_gguf(tmp_path / MODEL_NAME)
    profile = auto_router.profile_gguf(str(model))
    # The retested artifact's shape: the recurrent detection b7d047b6 added,
    # the embedded MTP the old draft gate counted, the quant the context step
    # sizes for.
    assert profile.arch == ARCH and profile.nextn_layers == 1
    assert profile.recurrent_state and profile.is_recurrent
    assert auto_router.is_iq4_xs(profile)
    assert profile.context_length == RETEST_META["context_length"]

    _stub_retest_card(tmp_path, monkeypatch)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = splice_cli.main(["serve", "--model", str(model), "--dry-run",
                              "--no-persist-state"])
    assert rc == 0
    doc = json.loads(buf.getvalue())
    # The retest payload: q8_0 auto KV on the default start.
    assert doc["kv_cache"] == {"k": "q8_0", "v": "q8_0", "auto": True}

    stage_argv = doc["plan"]["stages"][0]["argv"]
    planned = int(_argv_flag(stage_argv, "--n-ctx"))
    native0 = doc["native_candidates"][0]
    served = int(_argv_flag(native0, "--ctx-size"))

    assert planned >= gpu_budget.CONTEXT_240K, (
        f"zero-flag default start plans n_ctx={planned}; the retest's "
        f"{gpu_budget.CONTEXT_240K}-token coding follow-up is refused with "
        "exceed_context_size_error before any coding completion runs (issue #663)")
    # Parity: what the plan stages serve is what the native reference serves.
    assert served == planned
    # The deterministic native handoff replays the same context on every
    # start -- all three of the retest's starts run this one argv.
    handoff = doc.get("fixed_native")
    assert handoff, "expected the deterministic plain native handoff for this model"
    assert int(_argv_flag(handoff, "--ctx-size")) == planned
    # The handoff's offload is budgeted for that context, not a blind full
    # offload of weights bigger than the card.
    ngl = int(_argv_flag(handoff, "--n-gpu-layers"))
    assert 0 < ngl <= profile.n_layers
