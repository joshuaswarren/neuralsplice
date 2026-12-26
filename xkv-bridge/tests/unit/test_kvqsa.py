"""xkv/kvqsa.py — KVQSA routing summaries and hybrid SWA/global layer masks
The module is the canonical cross-lane surface (stdlib-only, run
as a subprocess like desc.py); these tests need no numpy and drive both the
API and the CLI."""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from xkv import kvqsa

KVQSA_PY = Path(kvqsa.__file__)

HYBRID = {  # Gemma-3-style: 34 layers, every 6th global, 1024-token window
    "block_count": 34,
    "sliding_window": 1024,
    "sliding_window_pattern": 6,
}


def test_mask_from_pattern_expands_every_pth_layer():
    mask = kvqsa.mask_from_config(HYBRID)
    assert mask.n_layer == 34
    assert mask.swa_window_tokens == 1024
    assert mask.global_layers == (5, 11, 17, 23, 29)
    assert len(mask.swa_layers) == 29
    assert mask.is_hybrid


def test_mask_from_explicit_layer_types():
    mask = kvqsa.mask_from_config({
        "num_hidden_layers": 4,
        "sliding_window": 512,
        "layer_types": ["sliding_attention", "sliding_attention",
                        "full_attention", "sliding_attention"],
    })
    assert mask.global_layers == (2,)
    assert mask.swa_layers == (0, 1, 3)


def test_mask_dense_config_is_all_global():
    mask = kvqsa.mask_from_config({"n_layer": 8})
    assert mask.swa_window_tokens == 0
    assert mask.global_layers == tuple(range(8))
    assert mask.swa_layers == ()
    assert not mask.is_hybrid


def test_mask_disagreement_is_refused_not_resolved():
    # layer_types says layer 0 is global; pattern says only (i+1)%4==0 layers
    with pytest.raises(ValueError, match="disagrees"):
        kvqsa.mask_from_config({
            "n_layer": 4,
            "sliding_window": 256,
            "sliding_window_pattern": 4,  # global: {3}
            "layer_types": ["full_attention", "sliding_attention",
                            "sliding_attention", "sliding_attention"],
        })


def test_mask_bare_window_means_all_swa():
    mask = kvqsa.mask_from_config({"n_layer": 4, "sliding_window": 128})
    assert mask.global_layers == ()
    assert mask.swa_layers == tuple(range(4))
    assert mask.is_hybrid


def test_mask_rejects_missing_counts_and_bad_kinds():
    with pytest.raises(ValueError, match="layer count"):
        kvqsa.mask_from_config({"sliding_window": 128})
    with pytest.raises(ValueError, match="not a known kind"):
        kvqsa.mask_from_config({"n_layer": 2, "sliding_window": 8,
                                "layer_types": ["swa", "bogus"]})
    with pytest.raises(ValueError, match=">= 2"):
        kvqsa.mask_from_config({"n_layer": 4, "sliding_window": 8,
                                "sliding_window_pattern": 1})


def test_select_top_k_is_deterministic_with_tie_break():
    scores = [0.5, 0.9, 0.9, 0.1, 0.9, 0.0]
    # three 0.9 ties at pages 1,2,4 in a k=2 budget -> leftmost win
    assert kvqsa.select_top_k(scores, 2) == (1, 2)
    # a budget bigger than the population returns every page, sorted
    assert kvqsa.select_top_k(scores, 10) == (0, 1, 2, 3, 4, 5)
    assert kvqsa.select_top_k(scores, 2, min_score=0.95) == ()
    with pytest.raises(ValueError):
        kvqsa.select_top_k(scores, 0)


def test_summary_bitset_round_trip_is_byte_deterministic():
    summary = kvqsa.QsaSummary(page_tokens=16, n_pages=65536, top_k=64,
                               selected=(0, 3, 17, 255, 65535))
    wire = kvqsa.encode_summary(summary)
    # one bit per page: 65536 pages -> 8 KiB payload regardless of density
    assert len(wire) == kvqsa._HEAD.size + 8192
    assert kvqsa.encode_summary(summary) == wire
    assert kvqsa.decode_summary(wire) == summary


def test_summary_rejects_malformed_input():
    summary = kvqsa.QsaSummary(page_tokens=16, n_pages=10, top_k=4,
                               selected=(1, 9))
    wire = kvqsa.encode_summary(summary)
    with pytest.raises(ValueError, match="magic"):
        kvqsa.decode_summary(b"BAD!" + wire[4:])
    with pytest.raises(ValueError, match="bitset bytes"):
        kvqsa.decode_summary(wire + b"\x00")
    with pytest.raises(ValueError, match="too short"):
        kvqsa.decode_summary(wire[:8])
    # tail bits beyond n_pages set -> non-canonical
    dirty = bytearray(wire)
    dirty[-1] |= 0x03  # pages 10..15 do not exist
    with pytest.raises(ValueError, match="tail bits"):
        kvqsa.decode_summary(bytes(dirty))
    with pytest.raises(ValueError, match="exceed top_k"):
        kvqsa.QsaSummary(page_tokens=16, n_pages=8, top_k=1,
                         selected=(0, 1))


def test_tail_pages_covers_only_the_window():
    # 100 pages of 16 tokens (1600), window 128 tokens -> last 8 pages
    assert kvqsa.tail_pages(1600, 16, 128) == tuple(range(92, 100))
    # short context: every page is in the window
    assert kvqsa.tail_pages(100, 16, 128) == tuple(range(7))
    assert kvqsa.tail_pages(1600, 16, 0) == ()
    with pytest.raises(ValueError):
        kvqsa.tail_pages(0, 16, 128)


def test_transfer_plan_hybrid_moves_top_k_plus_tail_not_dense():
    mask = kvqsa.mask_from_config(HYBRID)
    scores = [float((i * 7) % 13) for i in range(4096)]
    summary = kvqsa.summarize_scores(scores, page_tokens=16, top_k=128)
    n_tokens = 4096 * 16  # 65536 tokens, window 1024 -> tail pages 64
    plan = kvqsa.transfer_plan(mask, summary)
    tail = kvqsa.tail_pages(n_tokens, 16, 1024)
    assert len(tail) == 64
    # global layers carry selected union tail; SWA layers only the tail
    assert len(plan["pages"]["global"]) == len(set(summary.selected) | set(tail))
    assert plan["pages"]["swa_tail"] == list(tail)
    c = plan["counts"]
    assert c["pages_transferred"] == (
        5 * len(plan["pages"]["global"]) + 29 * len(tail))
    assert c["pages_dense"] == 34 * 4096
    assert c["transfer_fraction"] < 0.10  # <10% of dense moved


def test_transfer_plan_dense_mask_moves_just_the_selection():
    mask = kvqsa.mask_from_config({"n_layer": 4})
    summary = kvqsa.QsaSummary(page_tokens=16, n_pages=100, top_k=8,
                               selected=(2, 5, 9, 40))
    plan = kvqsa.transfer_plan(mask, summary)
    assert plan["pages"]["global"] == [2, 5, 9, 40]
    assert plan["pages"]["swa_tail"] == []
    assert plan["counts"]["pages_transferred"] == 4 * 4
    assert plan["counts"]["pages_dense"] == 400


def test_cli_mask_and_plan(tmp_path):
    out = subprocess.run(
        [sys.executable, str(KVQSA_PY), "mask", json.dumps(HYBRID)],
        capture_output=True, text=True)
    assert out.returncode == 0
    mask = json.loads(out.stdout)
    assert mask["global_layers"] == [5, 11, 17, 23, 29]

    summ = {"page_tokens": 16, "n_pages": 128, "top_k": 4,
            "selected": [3, 40, 100]}
    out = subprocess.run(
        [sys.executable, str(KVQSA_PY), "plan",
         json.dumps(mask), json.dumps(summ)],
        capture_output=True, text=True)
    assert out.returncode == 0
    plan = json.loads(out.stdout)
    assert plan["counts"]["pages_transferred"] > 0

    bad = subprocess.run(
        [sys.executable, str(KVQSA_PY), "mask", '{"sliding_window": 1}'],
        capture_output=True, text=True)
    assert bad.returncode == 2 and "layer count" in bad.stderr


# --- cross-source verification: parked id lists vs wire bitsets -------

def test_summary_from_ids_canonicalizes_order_and_dupes():
    s = kvqsa.summary_from_ids([9, 2, 9, 5], page_tokens=16, n_pages=100,
                               top_k=8)
    assert s.selected == (2, 5, 9)


def test_summary_from_ids_refuses_out_of_range_and_overbudget():
    with pytest.raises(ValueError, match="out of range"):
        kvqsa.summary_from_ids([100], page_tokens=16, n_pages=100, top_k=8)
    with pytest.raises(ValueError, match="exceed top_k"):
        kvqsa.summary_from_ids([1, 2, 3], page_tokens=16, n_pages=100,
                               top_k=2)


def _blob(ids, n_pages=128, page_tokens=16, top_k=8):
    return kvqsa.encode_summary(
        kvqsa.QsaSummary(page_tokens=page_tokens, n_pages=n_pages,
                         top_k=top_k, selected=tuple(sorted(ids))))


def test_verify_summary_ok_on_id_list_round_trip():
    ids = [3, 40, 100]
    out = kvqsa.verify_summary(ids, _blob(ids))
    assert out["ok"] is True and out["canonical"] is True
    assert out["decoded_ids"] == ids
    assert out["missing_in_blob"] == [] and out["extra_in_blob"] == []


def test_verify_summary_catches_missing_and_extra_pages():
    out = kvqsa.verify_summary([3, 40, 100], _blob([3, 100, 111]))
    assert out["ok"] is False
    assert out["missing_in_blob"] == [40]
    assert out["extra_in_blob"] == [111]


def test_verify_summary_reports_malformed_blob_without_raising():
    out = kvqsa.verify_summary([3], b"\x00" * 4)
    assert out["ok"] is False and out["canonical"] is False
    assert "reason" in out


def test_verify_summary_reports_noncanonical_tail_bits():
    blob = bytearray(_blob([3], n_pages=100))
    blob[-1] |= 0x01  # n_pages=100 leaves 4 tail bits that must stay zero
    out = kvqsa.verify_summary([3], bytes(blob))
    assert out["ok"] is False and out["canonical"] is False


def test_masks_agree_across_config_vocabs():
    # Same model described once by GGUF-declared facts and once by an
    # HF-style config with explicit layer_types — the resolved masks
    # must agree bit-for-bit.
    gguf = {"block_count": 8, "sliding_window": 512,
            "sliding_window_pattern": 4}
    hf = {"num_hidden_layers": 8, "sliding_window": 512,
          "layer_types": ["sliding_attention"] * 3 + ["full_attention"]
          + ["sliding_attention"] * 3 + ["full_attention"]}
    out = kvqsa.masks_agree(gguf, hf)
    assert out["ok"] is True
    assert out["mask_a"]["global_layers"] == out["mask_b"]["global_layers"]


def test_masks_agree_reports_disagreement_not_merge():
    a = {"block_count": 8, "sliding_window": 512,
         "sliding_window_pattern": 4}
    b = {"block_count": 8, "sliding_window": 512,
         "sliding_window_pattern": 2}
    out = kvqsa.masks_agree(a, b)
    assert out["ok"] is False
    assert "different masks" in out["reason"]


def test_masks_agree_reports_refused_side():
    out = kvqsa.masks_agree({"sliding_window": 1}, HYBRID)
    assert out["ok"] is False and "config A refused" in out["reason"]
    out = kvqsa.masks_agree(HYBRID, {"n_layer": 0})
    assert out["ok"] is False and "config B refused" in out["reason"]


def test_cli_encode_then_verify_round_trip():
    summ = {"page_tokens": 16, "n_pages": 128, "top_k": 4,
            "selected": [3, 40, 100]}
    enc = subprocess.run(
        [sys.executable, str(KVQSA_PY), "encode", json.dumps(summ)],
        capture_output=True, text=True)
    assert enc.returncode == 0
    blob_hex = enc.stdout.strip()
    assert bytes.fromhex(blob_hex)[:4] == b"KQS1"

    ok = subprocess.run(
        [sys.executable, str(KVQSA_PY), "verify",
         json.dumps([3, 40, 100]), blob_hex],
        capture_output=True, text=True)
    assert ok.returncode == 0
    assert json.loads(ok.stdout)["ok"] is True

    mismatch = subprocess.run(
        [sys.executable, str(KVQSA_PY), "verify",
         json.dumps([3, 40]), blob_hex],
        capture_output=True, text=True)
    assert mismatch.returncode == 1
    assert json.loads(mismatch.stdout)["extra_in_blob"] == [100]

    bad = subprocess.run(
        [sys.executable, str(KVQSA_PY), "verify", "[3]", "deadbeef"],
        capture_output=True, text=True)
    assert bad.returncode == 2


def test_cli_verify_mask_exit_codes():
    same = subprocess.run(
        [sys.executable, str(KVQSA_PY), "verify-mask",
         json.dumps(HYBRID), json.dumps(dict(HYBRID))],
        capture_output=True, text=True)
    assert same.returncode == 0 and json.loads(same.stdout)["ok"] is True

    diff = dict(HYBRID, sliding_window_pattern=2)
    other = subprocess.run(
        [sys.executable, str(KVQSA_PY), "verify-mask",
         json.dumps(HYBRID), json.dumps(diff)],
        capture_output=True, text=True)
    assert other.returncode == 1

    refused = subprocess.run(
        [sys.executable, str(KVQSA_PY), "verify-mask",
         json.dumps(HYBRID), '{"sliding_window": 1}'],
        capture_output=True, text=True)
    assert refused.returncode == 2


def test_decode_summary_fast_path_matches_the_bit_walk():
    """The byte-table/unpackbits decode is bit-identical to the original per-page loop
    across sparse, dense, full and tail-bit boundary shapes."""
    rng = random.Random(13)
    for n_pages in (1, 7, 8, 9, 64, 255, 256, 257, 4095, 4096, 65537):
        for k in {0, 1, n_pages // 2, n_pages, min(n_pages, 40)} - {-1}:
            sel = tuple(sorted(rng.sample(range(n_pages), min(k, n_pages))))
            wire = kvqsa.encode_summary(kvqsa.QsaSummary(
                page_tokens=16, n_pages=n_pages, top_k=n_pages, selected=sel))
            assert kvqsa.decode_summary(wire) == kvqsa._decode_summary_ref(wire)


def test_decode_summary_without_numpy_matches():
    """The stdlib fallback produces the same summary as the numpy fast path."""
    rng = random.Random(29)
    saved = kvqsa._np
    try:
        for n_pages in (7, 8, 9, 300, 65537):
            for k in (0, 3, n_pages):
                sel = tuple(sorted(rng.sample(range(n_pages), k)))
                wire = kvqsa.encode_summary(kvqsa.QsaSummary(16, n_pages, n_pages, sel))
                with_numpy = kvqsa.decode_summary(wire)
                kvqsa._np = None
                without_numpy = kvqsa.decode_summary(wire)
                kvqsa._np = saved
                assert without_numpy == with_numpy
    finally:
        kvqsa._np = saved
