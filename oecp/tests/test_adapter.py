import sys
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_engine import FP, VOCAB, FakeUpstream, http_json, make_stack


@pytest.fixture()
def stack():
    base, upstream, adapter = make_stack()
    yield base
    adapter.shutdown()
    upstream.shutdown()


def test_capabilities_l0(stack):
    status, caps = http_json(stack + "/.well-known/oecp")
    assert status == 200
    assert caps["oecp_version"] == "1.0"
    assert caps["supported_levels"] == [0]
    assert caps["engine"]["name"] == "fake-engine"
    model = caps["models"][0]
    assert model["model_id"] == "fake-model"
    assert model["tokenizer"]["vocab_fingerprint"] == FP
    assert model["tokenizer"]["vocab_size"] == VOCAB
    assert model["exactness"]["greedy_batched_exact_max_width"] == 1
    assert model["features"]["verify_batch"] == "absent"
    assert model["features"]["managed_round"] == "absent"


def test_capabilities_alias(stack):
    status, caps = http_json(stack + "/v1/oecp/capabilities")
    assert status == 200
    assert caps["oecp_version"] == "1.0"


def test_stats_endpoint(stack):
    status, stats = http_json(stack + "/v1/oecp/stats")
    assert status == 200
    assert stats["oecp_version"] == "1.0"
    assert stats["spec_decode_active"] is False
    assert stats["requests_total"] == 0


def test_telemetry_forwards_sandrunes_slot_snapshot(stack, monkeypatch):
    # Only the upstream Composer sees admissions. The L0 shim must not substitute its counters.
    snapshot = {
        "concurrent_agent_slots": 4,
        "slot_admissions_total": 8,
        "completion_tokens_total": 270,
        "per_slot_tokens_per_second": {"apple": [10, 20, 30, 40]},
        "avg_tokens_per_second_per_slot": 25,
    }

    def telemetry(self):
        assert self.path == "/v1/telemetry"
        self._json(snapshot)

    monkeypatch.setattr(FakeUpstream, "do_GET", telemetry)
    assert http_json(stack + "/v1/telemetry") == (200, snapshot)


def test_unadvertised_oecp_op_fails_closed(stack):
    status, data = http_json(stack + "/v1/oecp/session/open", {"model_id": "x"})
    assert status == 501
    assert data["error"]["code"] == 1
    assert data["error"]["name"] == "OECP_ERR_UNSUPPORTED"


def test_proxy_passthrough_and_stats(stack):
    status, data = http_json(stack + "/completion", {"prompt": "hi", "n_predict": 2})
    assert status == 200
    assert data["tokens"] == [5, 6, 7, 8]
    status, stats = http_json(stack + "/v1/oecp/stats")
    assert stats["requests_total"] == 1
    assert stats["shim"]["generation_requests"] == 1


def test_proxy_health(stack):
    with urllib.request.urlopen(stack + "/health", timeout=10) as resp:
        assert resp.status == 200


def test_state_topology_advertises_kvqsa_without_gguf(stack):
    status, caps = http_json(stack + "/v1/oecp/capabilities")
    assert status == 200
    kvqsa = caps["models"][0]["state_topology"]["kvqsa"]
    # no GGUF was declared: facts stay null, never guessed — only the wire
    # encoding the adapter speaks is named.
    assert kvqsa == {
        "summary_encoding": "xkv-kvqsa-bitset/1",
        "kv_layers_declared": None,
        "swa_window_tokens": None,
        "swa_global_pattern": None,
    }


def test_an_engine_that_dies_while_it_answers(stack, monkeypatch):
    def cut(self, obj, status=200):
        self.send_response(status)
        self.send_header("Content-Length", "500")
        self.end_headers()
        self.wfile.write(b'{"data"')

    monkeypatch.setattr(FakeUpstream, "_json", cut)
    status, error = http_json(stack + "/completion", {"prompt": "x"})
    assert status == 502 and "upstream unreachable" in str(error)
    status, caps = http_json(stack + "/.well-known/oecp")
    assert status == 200 and caps["models"] == []
