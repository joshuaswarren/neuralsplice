import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from abba_harness import abba

from benchmarks import aba_kv_reuse as kv


class Engine:
    """Stands in for the stock llama-server and the NeuralSplice door with the
    accounting a real pair reports: the stock arm evaluates every prompt token
    (cache_prompt=false), the door restores the leased root and evaluates the
    rest. Every evaluated or generated token costs one unit of wall time."""

    def __init__(self, *, reuse=True, lossy=False, baseline_warm=False, jitter=0.0, fail_call=None,
                 door_shape=False):
        self.reuse, self.lossy, self.baseline_warm, self.jitter = reuse, lossy, baseline_warm, jitter
        self.fail_call = fail_call
        self.door_shape = door_shape
        self.bodies = []
        self.calls = 0

    def __call__(self, url, body, timeout=3600):
        if url.endswith("/tokenize"):
            return 0.0, {"tokens": [b + 1 for b in body["content"].encode()]}
        self.calls += 1
        self.bodies.append((url, body))
        if self.calls == self.fail_call:
            raise OSError("connection refused")
        stock = url.endswith("/completion")
        if stock:
            cache_n = len(body["prompt"]) - 1 if self.baseline_warm else 0
        else:
            cache_n = body["root_prefix"] - 1 if self.reuse else 0
        out = [7] * (body["n_predict"] if stock else body["max_tokens"])
        if self.lossy and not stock:
            out[0] = 8
        wall = (len(body["prompt"]) - cache_n) + len(out)
        if self.jitter:
            # opposite jitter per arm, so the paired ratios spread instead of cancelling
            wall *= 1 + self.jitter * (1 if (self.calls + stock) % 2 else -1)
        if stock:
            timings = {"cache_n": cache_n, "prompt_n": len(body["prompt"]) - cache_n,
                       "fills": 0 if cache_n else 1}
            return wall, {"tokens": out, "stop_type": "limit", "timings": timings}
        if self.door_shape:
            # door.zig's timing shape: no cache_n, a restore flag, the boundary
            # it restored to (the requested boundary even without retention)
            # and the tail it actually evaluated.
            root_n = body["root_prefix"] - 1 if self.reuse else body["root_prefix"]
            timings = {"root_n": root_n, "restored": bool(self.reuse), "snapped": bool(self.reuse),
                       "root_status": 0, "prompt_n": len(body["prompt"]) - root_n}
        else:
            timings = {"cache_n": cache_n, "prompt_n": len(body["prompt"]) - cache_n,
                       "fills": 0 if cache_n else 1}
        return wall, {"choices": [{"text": "t", "finish_reason": "length", "token_ids": out}], "timings": timings}


def run(tmp_path, monkeypatch, engine, *flags):
    out = tmp_path / "report.json"
    monkeypatch.setattr(abba, "_post_json", engine)
    code = kv.main(["--prefix-len", "2000", "--requests", "2", "--superblocks", "2",
                    "--baseline", "http://stock", "--splice", "http://door", "--out", str(out), *flags])
    return code, json.loads(out.read_text()), engine.bodies


def test_full_prefix_reuse_passes_with_a_paired_interval(tmp_path, monkeypatch):
    code, report, bodies = run(tmp_path, monkeypatch, Engine())
    assert code == 0 and report["verdict"] == "PASS", report
    assert report["speedup"] > 2 and report["ci95"][0] > 1.8
    # No noise: every paired ratio is the same number, so the interval collapses on it.
    assert report["ci95"] == [report["speedup"]] * 2
    assert report["parity"] == {"identical": 8, "total": 8}
    assert report["workload"] == {"prefix_len": 2000, "sparsity": 0.0, "root_prefix": 2000, "suffix_len": kv.SUFFIX_LEN,
                                  "gen": kv.GEN, "requests": 2, "superblocks": 2, "seed": 0,
                                  "prompt_ids_sha256": report["workload"]["prompt_ids_sha256"]}
    stock = [b for url, b in bodies if url == "http://stock/completion"]
    door = [b for url, b in bodies if url == "http://door/v1/completions"]
    # one untimed warm-up each, then 2 superblocks x (A,B,B,A) x 2 requests
    assert len(stock) == len(door) == 9
    assert all(b["cache_prompt"] is False and "session" not in b for b in stock)
    assert all(b["cache_prompt"] is True and b["session"] == kv.SESSION and b["root_prefix"] == 2000 for b in door)
    assert all(len(b["prompt"]) == 2000 + kv.SUFFIX_LEN for _, b in bodies)
    # the suffixes differ from their first token, so an engine restores the root and nothing more
    firsts = {b["prompt"][2000] for _, b in bodies}
    assert len(firsts) == 2
    assert report["baseline"]["requests"] == 8 and report["splice"]["requests"] == 8


def test_sparsity_evicts_a_fraction_of_the_prefix(tmp_path, monkeypatch):
    code, report, bodies = run(tmp_path, monkeypatch, Engine(), "--sparsity", "0.5")
    assert report["workload"]["root_prefix"] == 1000
    assert {b["root_prefix"] for url, b in bodies if "door" in url} == {1000}
    # half the prefix is re-evaluated (1257 + 64 against 2256 + 64): under the 2x bar, and the report says so
    assert report["speedup"] == pytest.approx(2320 / 1321)
    assert code == 1 and report["verdict"] == "FAIL"
    assert any("speedup" in r for r in report["reasons"]), report
    assert not any("parity" in r or "reuse" in r for r in report["reasons"])


def test_jitter_widens_the_interval_around_the_point_estimate(tmp_path, monkeypatch):
    _, report, _ = run(tmp_path, monkeypatch, Engine(jitter=0.3))
    assert report["ci95"][0] < report["speedup"] < report["ci95"][1]
    assert kv.bootstrap_ci([0.0] * 8) == (1.0, 1.0)
    assert kv.bootstrap_ci([0.0, 1.0] * 8, seed=1) == kv.bootstrap_ci([0.0, 1.0] * 8, seed=1)


def test_different_outputs_never_pass(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine(lossy=True))
    assert code == 1 and report["verdict"] == "FAIL"
    assert report["parity"] == {"identical": 0, "total": 8}
    assert any("differ" in r for r in report["reasons"])


def test_unmeasured_reuse_is_not_a_reuse_result(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine(reuse=False))
    assert code == 1 and "reuse" in " ".join(report["reasons"])
    code, report, _ = run(tmp_path, monkeypatch, Engine(baseline_warm=True))
    assert code == 1 and "baseline" in " ".join(report["reasons"])


def test_door_timings_restore_without_cache_n_passes(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine(door_shape=True))
    assert code == 0 and report["verdict"] == "PASS", report
    # The door shape omits cache_n; the restore flag, root_n and prompt_n prove the lease.
    assert report["splice"]["cache_n"] == 0
    assert report["splice"]["prompt_n"] == 8 * (kv.SUFFIX_LEN + 1)


def test_door_root_n_without_restored_is_not_a_hit(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine(reuse=False, door_shape=True))
    assert code == 1 and report["verdict"] == "FAIL"
    assert "reuse" in " ".join(report["reasons"])
    assert "restored=False" in " ".join(report["reasons"])


def test_a_failed_request_fails_the_run(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine(fail_call=5))
    assert code == 1 and report["verdict"] == "FAIL"
    assert any("OSError: connection refused" in r for r in report["reasons"])


@pytest.mark.parametrize("text,expected", [("32k", 32768), ("1m", 1024 ** 2), ("4096", 4096), ("32K", 32768)])
def test_parse_len(text, expected):
    assert kv.parse_len(text) == expected


@pytest.mark.parametrize("text", ["0", "k", "-5", "3.5k", ""])
def test_parse_len_rejects(text):
    with pytest.raises(SystemExit):
        kv.parse_len(text)


def test_cli_rejects_a_full_eviction():
    with pytest.raises(SystemExit):
        kv._parse(["--prefix-len", "32k", "--sparsity", "1"])
    assert kv._parse(["--prefix-len", "32k", "--sparsity", "0.5"]).prefix_len == 32768
