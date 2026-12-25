"""Client timing must be valid before combining it with the service clock."""

import json
from types import SimpleNamespace

import pytest

from xkv import admit, service

ADDR = ("127.0.0.1", 47200)


def _proof():
    weight = {"scheme": "float", "type": "BF16", "content_hash": "a" * 64}
    return {
        "pair": {
            "prefill_model_id": "prefill", "decode_model_id": "decode",
            "prefill_weight": weight, "decode_weight": weight,
            "state_abi": {
                "n_layer": 1, "n_head_kv": 1, "head_dim": 8, "head_dim_v": 8,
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
            "pfast_s": 0.0625, "export_s": 0, "wire_s": 0.0625, "import_s": 0.0625,
            "dfast_s": 0.0625, "queue_s": 0, "overlap_s": 0, "ta_s": 0.5, "tb_s": 1,
        },
    }


def _body(**clocks):
    return json.dumps({"prompt": [1, 2, 3], "n_gen": 1, "prefill": f"{ADDR[0]}:{ADDR[1]}", **clocks}).encode()


@pytest.fixture
def decode_fixture(monkeypatch):
    calls = []

    def run_remote(*args, **kwargs):
        calls.append((args, kwargs))
        return {"admission": {"admitted": True}, "tokens": [7]}

    monkeypatch.setattr(service.node, "run_remote", run_remote)
    monkeypatch.setattr(service, "time", SimpleNamespace(perf_counter=lambda: 2.0))
    engine = SimpleNamespace(model_id="decode")
    with service.Service(("127.0.0.1", 0), engine, "fixture", allow_prefill=[ADDR], proofs=[_proof()]) as srv:
        yield srv, calls


def test_negative_client_queue_cannot_erase_the_services_measured_wait(decode_fixture):
    srv, calls = decode_fixture
    # Even without client queueing, a half-second service wait loses. An
    # invalid negative client duration must not make the net wait look cheap.
    code, out = srv.decode(_body(queue_s=0, overlap_s=0), arrived=1.5)
    assert code == 409 and "does not beat" in out["error"]
    code, out = srv.decode(_body(queue_s=-0.375, overlap_s=0), arrived=1.5)
    assert (code, out) == (409, {
        "error": "bad live queue_s", "admission": {"admitted": False, "reason": "bad live queue_s"},
    })
    assert not calls


@pytest.mark.parametrize("field", ["queue_s", "overlap_s"])
@pytest.mark.parametrize("value", [-0.03125, False, None, "0", float("nan"), float("inf"), 10**400],
                         ids=["negative", "false", "null", "text", "nan", "infinity", "oversized-integer"])
def test_invalid_clock_fields_return_a_named_refusal(decode_fixture, field, value):
    srv, calls = decode_fixture
    body = _body(**({"queue_s": 0, "overlap_s": 0} | {field: value}))
    code, out = srv.decode(body, arrived=1.875)
    assert code == 409
    assert out["admission"] == {"admitted": False, "reason": f"bad live {field}"}
    assert "tokens" not in out
    assert not calls


def test_valid_client_queue_and_service_wait_are_both_charged_once(decode_fixture):
    srv, calls = decode_fixture
    code, out = srv.decode(_body(queue_s=0.0625, overlap_s=0.03125), arrived=1.875)
    assert code == 200 and out["tokens"] == [7]
    (_, kwargs), = calls
    assert kwargs["queue_s"] == 0.1875 and kwargs["overlap_s"] == 0.03125


def test_oversized_timing_integer_is_a_refusal_outside_http_too():
    assert admit.refusal(_proof(), prompt_tokens=3, live={"overlap_s": 10**400}) == "bad overlap_s"
    proof = _proof()
    proof["measured"]["ta_s"] = 10**400
    assert admit.refusal(proof, prompt_tokens=3) == "unverified pair: measured crossover does not win"
