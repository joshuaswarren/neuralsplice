"""Accounting tolerance cannot turn a slower completed handoff into a win."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from xkv import admit, node

WALL_REFUSAL = "live client wall plus queue does not beat both endpoints"


def _proof(ta=1.0, tb=1.5):
    weight = {"scheme": "float", "type": "BF16", "content_hash": "a" * 64}
    return {
        "pair": {
            "prefill_model_id": "prefill", "decode_model_id": "decode",
            "prefill_weight": weight, "decode_weight": weight,
            "state_abi": {
                "n_layer": 2, "n_head_kv": 2, "head_dim": 8, "head_dim_v": 8,
                "rope_style": "split_half", "k_encoding": "f16", "v_encoding": "f16", "state_shapes": {},
            },
        },
        "verification": {
            "weight_identity": "content-hash", "requantized": False, "kl_tolerance": 0,
            "tokens_equal": True, "state_equal": True, "recurrent_equal": True,
            "continuation_equal": True, "layout": "identity",
        },
        "measured": {
            "source": "live-client", "prompt_lo": 1, "prompt_hi": 8,
            "pfast_s": 0.25, "export_s": 0, "wire_s": 0.125, "import_s": 0.0625,
            "dfast_s": 0.0625, "queue_s": 0, "overlap_s": 0, "ta_s": ta, "tb_s": tb,
        },
    }


def _live(**overrides):
    return {
        "pfast_s": 0.375, "export_s": 0.0625, "wire_s": 0.0625,
        "import_s": 0.3125, "dfast_s": 0.125, "overlap_s": 0.0625,
        "queue_s": 0.0625, "client_e2e_s": 0.9375, **overrides,
    }


@pytest.mark.parametrize("ta,tb", [(1.0, 1.5), (1.5, 1.0)])
@pytest.mark.parametrize("queue", [0.0625, 0.09375], ids=["tie", "slower"])
def test_complete_admission_rejects_wall_plus_queue_at_either_endpoint(ta, tb, queue):
    live = _live(queue_s=queue)
    proof = _proof(ta, tb)
    # The modeled component sum is below both bounds and the clock mismatch
    # fits the allowed accounting tolerance. The actual wall plus queue loses.
    assert admit.refusal(proof, prompt_tokens=3, live=live) is None
    assert admit.refusal(proof, prompt_tokens=3, live=live, complete=True) == WALL_REFUSAL


def test_wall_can_lose_with_no_claimed_overlap_or_queue():
    live = _live(overlap_s=0, queue_s=0, client_e2e_s=1.015625)
    assert admit.refusal(_proof(), prompt_tokens=3, live=live, complete=True) == WALL_REFUSAL


def test_a_complete_handoff_strictly_under_both_endpoints_stays_admitted():
    live = _live(queue_s=0.03125)
    assert admit.refusal(_proof(), prompt_tokens=3, live=live, complete=True) is None


def test_component_checks_still_apply_even_if_wall_is_fast():
    live = _live(overlap_s=0, queue_s=0.125, client_e2e_s=0.75)
    assert admit.refusal(_proof(), prompt_tokens=3, live=live, complete=True) == (
        "offload does not beat both endpoints alone"
    )
    live = _live(queue_s=0.03125, client_e2e_s=0.5)
    assert admit.refusal(_proof(), prompt_tokens=3, live=live, complete=True) == (
        "live components do not account for the client clock"
    )


def test_cli_reports_refusal_not_success_for_losing_live_wall():
    path = Path(__file__).resolve().parents[2] / "xkv" / "admit.py"
    proc = subprocess.run(
        [sys.executable, str(path), "check"],
        input=json.dumps({"proof": _proof(), "prompt_tokens": 3, "complete": True, "live": _live()}),
        capture_output=True, text=True, check=False, timeout=10,
    )
    assert proc.returncode == 1, proc.stderr
    assert json.loads(proc.stdout) == {"admitted": False, "reason": WALL_REFUSAL}


def test_remote_decode_withholds_buffered_tokens_after_measured_queue_loss(monkeypatch):
    clock = iter((0.0, 0.5, 0.9375))
    monkeypatch.setattr(node, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    desc = SimpleNamespace(state_shapes={}, state_layers=(), wire_start=0, extra={}, to_json=lambda: b"{}")
    seq = SimpleNamespace(desc=desc, client_timing={
        "pfast_s": 0.375, "export_s": 0.0625, "wire_s": 0.0625,
        "span_s": 0.5, "clocks_consistent": True,
    })
    monkeypatch.setattr(node, "fetch", lambda *args, **kwargs: (seq, 0.25))
    monkeypatch.setattr(node.costmodel, "stream_bytes", lambda *args: 256)
    engine = SimpleNamespace(remote=lambda *args: {"tokens": [7, 8], "margins": [None, 1.0], "step_ms": [125.0]})

    with pytest.raises(admit.AdmissionError, match=WALL_REFUSAL):
        node.run_remote(engine, ("fixture", 1), [1, 2, 3], 2,
                        proof=_proof(), queue_s=0.09375, overlap_s=0.0625)
