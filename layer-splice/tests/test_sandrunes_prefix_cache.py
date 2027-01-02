"""Protocol fixture only; live measurements need an existing SandRunes server."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from bench_sandrunes_prefix_cache import main


@pytest.fixture
def endpoint():
    calls = []
    faults = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/completion"
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = request["prompt"]
            count = request["n_predict"]
            cached = request["cache_prompt"]
            reused = 0
            if cached:
                for old, new in zip(calls[-1]["prompt"], prompt, strict=False):
                    if old != new:
                        break
                    reused += 1
            calls.append(request)
            reply = {
                "id_slot": 0,
                "tokens_evaluated": len(prompt),
                "truncated": False,
                "tokens": [42] * count,
                "timings": {"cache_n": reused, "prompt_n": len(prompt) - reused, "prompt_ms": 2.0 if cached else 22.0},
            }
            if count > 1 and cached:
                reply.update(faults.get("reply", {}))
                reply["timings"].update(faults.get("warm", {}))
            if count > 1 and not cached:
                reply["timings"].update(faults.get("cold", {}))
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", calls, faults
        finally:
            server.shutdown()
            thread.join()


def corpus(tmp_path, size):
    path = tmp_path / "tokens.json"
    path.write_text(json.dumps([5, 8, 13, 21] * ((size + 35) // 4)))
    return str(path)


def test_full_context_panel(endpoint, tmp_path, capsys):
    url, calls, _ = endpoint
    sizes = [32768, 65536, 131072, 196608, 245760]
    main([url, corpus(tmp_path, max(sizes))])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["prefix_tokens"] for row in rows] == sizes
    for row, n in zip(rows, sizes, strict=True):
        assert [leg["mode"] for leg in row["legs"]] == ["cold", "warm", "warm", "cold"]
        assert [leg["reused_tokens"] for leg in row["legs"]] == [0, n, n, 0]
        assert row["completion_token_ids"] == [42] * 16
        assert row["median_ms"]["cold"]["prefill_ms"] == 22.0
        assert row["median_ms"]["warm"]["prefill_ms"] == 2.0
    assert len(calls) == 6 * len(sizes)
    for request in calls:
        assert request["id_slot"] == 0
        assert request["return_tokens"] and request["temperature"] == 0
        assert request["ignore_eos"] and not request["stream"]


@pytest.mark.parametrize(("fault", "message"), [
    ({"warm": {"cache_n": 0, "prompt_n": 96}}, "warm reuse"),
    ({"warm": {"cache_n": 65, "prompt_n": 31}}, "warm reuse"),
    ({"cold": {"cache_n": 1, "prompt_n": 95}}, "cold reuse"),
    ({"warm": {"prompt_n": 31}}, "prompt accounting"),
    ({"warm": {"prompt_ms": -1}}, "invalid prompt_ms"),
    ({"reply": {"truncated": True}}, "truncated"),
    ({"reply": {"tokens_evaluated": 95}}, "input token count"),
    ({"reply": {"id_slot": 1}}, "slot"),
    ({"reply": {"tokens": [42]}}, "expected 16 output token IDs"),
    ({"reply": {"tokens": [43] * 16}}, "greedy token parity"),
])
def test_rejects_invalid_measurement(endpoint, tmp_path, capsys, fault, message):
    url, _, faults = endpoint
    faults.update(fault)
    with pytest.raises(SystemExit) as exit_info:
        main([url, corpus(tmp_path, 64), "--lengths", "64"])
    assert exit_info.value.code != 0
    captured = capsys.readouterr()
    assert message in captured.err
    assert not captured.out


def test_corpus_must_cover_the_requested_prefix(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["http://127.0.0.1:1", corpus(tmp_path, 64), "--lengths", "65"])
    assert "need a JSON array of at least 97 token IDs" in capsys.readouterr().err
