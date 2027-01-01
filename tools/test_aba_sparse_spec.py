import copy
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from abba_harness import abba

from benchmarks import aba_sparse_spec as ss


def test_sparse_workflow_shell_blocks_parse():
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("requires Bash")
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/sparse-spec-bench.yaml"
    scripts = re.findall(r"^        run: \|\n((?:(?: {10}[^\n]*)?\n)+)", workflow.read_text(), re.MULTILINE)
    assert any("free -m" in script for script in scripts)
    for script in scripts:
        shell = re.sub(r"\$\{\{.*?\}\}", "ci_value", textwrap.dedent(script))
        result = subprocess.run([bash, "-n"], input=shell, text=True, capture_output=True, check=False)
        assert result.returncode == 0, f"{result.stderr}\n{shell}"


class Engine:
    """Stands in for a stock llama-server and a NeuralSplice door over a
    DFlash2-drafter worker, with the accounting a real pair reports: the stock
    arm evaluates every prompt token one token per step, the door restores the
    leased root, evaluates the tail and decodes in managed rounds that offer a
    draft per generated token and accept half of them. Every evaluated or
    generated token costs one unit of wall time; an accepted draft saves one."""

    def __init__(self, *, reuse=True, lossy=False, baseline_warm=False, jitter=0.0, fail_call=None,
                 spec=True, accept=0.5, spec_active=True, slow=False, cache_diverges=False, unstable=False):
        self.reuse, self.lossy, self.baseline_warm, self.jitter = reuse, lossy, baseline_warm, jitter
        self.fail_call, self.spec, self.accept, self.spec_active, self.slow = fail_call, spec, accept, spec_active, slow
        self.cache_diverges, self.unstable = cache_diverges, unstable
        self.bodies, self.gets, self.calls = [], 0, 0
        self.stats = {"mode": "managed-decode", "engine": "llama.cpp", "spec_decode_active": True, "requests": 0,
                      "spec": {"offered": 0, "accepted": 0},
                      "managed": {"rounds": 0, "drafted": 0, "verify_rows": 0, "draft_us": 0, "verify_us": 0,
                                  "commit_us": 0}}

    def get(self, url, timeout=30):
        assert url == "http://door/v1/splice/stats", url
        self.gets += 1
        stats = copy.deepcopy(self.stats)
        stats["spec_decode_active"] = self.spec_active
        stats["spec"]["accept_rate"] = (stats["spec"]["accepted"] / stats["spec"]["offered"]
                                        if stats["spec"]["offered"] else 0.0)
        return stats

    def __call__(self, url, body, timeout=3600):
        if url.endswith("/tokenize"):
            return 0.0, {"tokens": [b + 1 for b in body["content"].encode()]}
        self.calls += 1
        self.bodies.append((url, body))
        if self.calls == self.fail_call:
            raise OSError("connection refused")
        stock = url.endswith("/completion")
        n = body["n_predict"] if stock else body["max_tokens"]
        out = [7] * n
        if self.lossy and not stock:
            out[0] = 8
        # the stock server's own cache evaluates the tail in its own batch: on the
        # even requests that rounds to another token, for the door and for stock alike
        if self.cache_diverges and body["prompt"][2000] % 2 == 0 and not (stock and not body.get("cache_prompt")):
            out[0] = 9
        if stock:
            cached = bool(body.get("cache_prompt"))
            cache_n = (len(body["prompt"]) - 256) if cached else (len(body["prompt"]) - 1 if self.baseline_warm else 0)
            if self.unstable and not cached:
                out[0] = 10 + self.calls
            wall = (len(body["prompt"]) - cache_n) + len(out)
            if self.jitter:
                wall *= 1 + self.jitter * (1 if (self.calls + stock) % 2 else -1)
            timings = {"cache_n": cache_n, "prompt_n": len(body["prompt"]) - cache_n,
                       "prompt_ms": (len(body["prompt"]) - cache_n) * 1000, "predicted_n": len(out),
                       "predicted_ms": len(out) * 1000}
            return wall, {"tokens": out, "stop_type": "limit", "timings": timings}
        root_n = body["root_prefix"] - 1 if self.reuse else body["root_prefix"]
        drafts = n if self.spec else 0
        accepted = min(int(n * self.accept), drafts)
        decode_us = (n - accepted) * 1_000_000 if self.spec else n * 1_000_000
        self.stats["requests"] += 1
        self.stats["spec"]["offered"] += drafts
        self.stats["spec"]["accepted"] += accepted
        self.stats["managed"]["rounds"] += (n + 1) // 2
        self.stats["managed"]["verify_us"] += decode_us
        wall = len(body["prompt"]) if self.slow else (len(body["prompt"]) - root_n) + decode_us / 1e6
        if self.jitter:
            wall *= 1 + self.jitter * (1 if (self.calls + stock) % 2 else -1)
        timings = {"root_n": root_n, "restored": bool(self.reuse), "snapped": bool(self.reuse),
                   "root_status": 0, "prompt_n": len(body["prompt"]) - root_n, "root_restore_ms": 1}
        return wall, {"choices": [{"text": "t", "finish_reason": "length", "token_ids": out}], "timings": timings}


def _str(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def gguf(path, *, arch="dflash", tensors=("selector_hidden.weight",)):
    """A GGUF header with the keys a DFlash drafter carries, and a tensor directory."""
    entries = [("general.architecture", 8, _str(arch)), ("general.name", 8, _str("synthetic drafter")),
               ("general.base_model.0.name", 8, _str("synthetic/target")),
               ("dflash.block_size", 4, struct.pack("<I", 8)),
               ("dflash.target_layers", 9, struct.pack("<IQ", 4, 4) + struct.pack("<4I", 20, 24, 28, 32)),
               ("dflash.has_markov_context", 7, struct.pack("<?", False)),
               ("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 2) + _str("a b") + _str("c d")),
               ("split.no", 10, struct.pack("<Q", 0))]
    body = b"".join(_str(k) + struct.pack("<I", ty) + value for k, ty, value in entries)
    directory = b"".join(_str(name) + struct.pack("<I", 2) + struct.pack("<2Q", 4, 4) + struct.pack("<IQ", 0, 0)
                         for name in tensors)
    path.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(entries)) + body + directory + b"\0" * 32)


def run(tmp_path, monkeypatch, engine, *flags):
    out, draft = tmp_path / "report.json", tmp_path / "draft.gguf"
    gguf(draft)
    monkeypatch.setattr(abba, "_post_json", engine)
    monkeypatch.setattr(ss, "get_json", engine.get)
    code = ss.main(["--prefix-len", "2000", "--gen", "16", "--requests", "2", "--superblocks", "2",
                    "--draft", str(draft), "--baseline", "http://stock", "--splice", "http://door",
                    "--out", str(out), *flags])
    return code, json.loads(out.read_text()), engine.bodies


def test_combined_path_passes_with_paired_interval_and_spec_evidence(tmp_path, monkeypatch):
    engine = Engine()
    code, report, bodies = run(tmp_path, monkeypatch, engine)
    assert code == 0 and report["verdict"] == report["parity_verdict"] == "PASS", report
    assert report["speedup"] > 2 and report["ci95"][0] > 1.8
    assert report["parity"] == {"identical": 8, "total": 8, "differences": [],
                                "baseline_repeatable_requests": 2, "baseline_requests": 2}
    # every timed door request restored the root and offered drafts; half of them were accepted
    assert report["splice"] == {"requests": 8, "tok_s": report["splice"]["tok_s"], "prompt_n": 8 * 257,
                                "restored": 8, "mean_wall_s": report["splice"]["mean_wall_s"]}
    assert report["spec"]["offered"] == 8 * 16 and report["spec"]["accepted"] == 8 * 8
    assert report["spec"]["accept_rate"] == 0.5 and report["spec"]["rounds"] == 8 * 8
    # the decode-only split comes from each arm's own counters: a token a second
    # against two (every second draft accepted), never from the request wall
    assert report["decode"]["baseline"] == {"tokens": 128, "seconds": 128, "tok_s": 1}
    assert report["decode"]["splice"] == {"tokens": 128, "seconds": 64, "tok_s": 2}
    assert report["decode"]["ratio"] == pytest.approx(2)
    stock = [b for url, b in bodies if url == "http://stock/completion" and not b.get("cache_prompt")]
    door = [b for url, b in bodies if url == "http://door/v1/completions"]
    assert len(stock) == len(door) == 9
    assert all(b["cache_prompt"] is False and "session" not in b for b in stock)
    assert all(b["session"] == ss.SESSION and b["root_prefix"] == 2000 and b["max_tokens"] == 16
               and b["temperature"] == 0 and "cache_prompt" not in b for b in door)
    # one stats read before and one after every door request, the warm-up included,
    # and one before the run for the report's mode and engine
    assert engine.gets == 19
    # control arm C: stock with its own prompt cache, one warm-up and one request per prompt, not timed
    cached = [b for url, b in bodies if url == "http://stock/completion" and b.get("cache_prompt")]
    assert len(cached) == 3 and all(b["id_slot"] == 0 for b in cached)
    assert report["stock_cache_control"] == {"requests": 2, "errors": 0, "identical_to_baseline": 8,
                                             "splice_identical_to_it": 8, "total": 8, "mean_cache_n": 2000}
    assert report["parity"]["differences"] == []
    assert report["parity"]["baseline_repeatable_requests"] == report["parity"]["baseline_requests"] == 2
    assert report["arms"]["stock_cache_control"] == {"url": "http://stock", "request": (
        "stock /completion, cache_prompt=true, one slot, no drafter; not timed")}
    assert report["arms"]["splice"] == {"url": "http://door", "mode": "managed-decode", "engine": "llama.cpp",
                                        "spec_decode_active": True,
                                        "request": "door /v1/completions, session root lease, managed rounds"}
    assert report["drafter"]["variant"] == "dflash2" and report["drafter"]["block_size"] == 8
    assert report["drafter"]["target_layers"] == [20, 24, 28, 32]
    assert report["drafter"]["base_model"] == {"general.base_model.0.name": "synthetic/target"}
    assert report["drafter"]["tensors"] == 1 and len(report["drafter"]["sha256"]) == 64
    assert report["workload"]["gen"] == 16 and report["workload"]["root_prefix"] == 2000


def test_sparsity_evicts_a_fraction_of_the_prefix(tmp_path, monkeypatch):
    code, report, bodies = run(tmp_path, monkeypatch, Engine(), "--sparsity", "0.5")
    assert report["workload"]["root_prefix"] == 1000
    assert {b["root_prefix"] for url, b in bodies if "door" in url} == {1000}
    # the engine rounds the restored root to a block below the boundary: 1257 evaluated per request
    assert report["splice"]["prompt_n"] == 8 * 1257
    # half the prefix is re-evaluated (1265 against 2272): parity and both mechanisms hold, under the 2x bar
    assert report["parity_verdict"] == "PASS" and report["verdict"] == "FAIL" and code == 1
    assert any("speedup" in r for r in report["reasons"]), report


def test_different_outputs_never_pass(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine(lossy=True))
    assert code == 1 and report["verdict"] == "FAIL"
    assert report["parity"]["identical"] == 0 and report["parity"]["total"] == 8
    assert any("differ" in r for r in report["reasons"])
    # every differing pair names its first differing index and the three ids there
    assert [(d["request"], d["block"], d["half"], d["index"]) for d in report["parity"]["differences"]] == [
        (0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 1, 0), (1, 0, 1, 0), (0, 1, 0, 0), (1, 1, 0, 0), (0, 1, 1, 0), (1, 1, 1, 0)]
    assert all(d == {**d, "baseline_id": 7, "splice_id": 8, "stock_cache_id": 7,
                     "splice_offered": 16, "splice_accepted": 8} for d in report["parity"]["differences"])


def test_the_control_arm_attributes_a_difference(tmp_path, monkeypatch):
    # stock's own cache and the door agree against the stateless server on the even request
    code, report, _ = run(tmp_path, monkeypatch, Engine(cache_diverges=True))
    assert code == 1 and report["verdict"] == "FAIL"
    assert any("outputs differ on 4/8 paired requests; first at request 0 index 0" in r for r in report["reasons"])
    differences = report["parity"]["differences"]
    assert [(d["request"], d["index"]) for d in differences] == [(0, 0)] * 4
    assert all(d["baseline_id"] == 7 and d["splice_id"] == 9 == d["stock_cache_id"] for d in differences)
    assert report["stock_cache_control"]["identical_to_baseline"] == 4   # the odd request only
    assert report["stock_cache_control"]["splice_identical_to_it"] == 8  # the door and stock's cache agree everywhere
    assert report["parity"]["baseline_repeatable_requests"] == 2


def test_a_corpus_builds_the_prefix_and_suffixes_from_real_text(tmp_path, monkeypatch):
    corpus = tmp_path / "doc.md"
    corpus.write_text("abcdefghij" * 60)  # 600 bytes -> 600 ids under the fake tokenizer
    monkeypatch.setattr(abba, "_post_json", Engine())
    prompts = ss.corpus_workload(corpus, 300, 2, "http://stock")
    assert [len(p) for p in prompts] == [556, 556]
    # the prefix is the file's first 300 ids (a 10-id cycle); each suffix is the next run of the same file
    cycle = lambda start: [98 + (start + i) % 10 for i in range(256)]
    assert prompts[0][:300] == [98 + i % 10 for i in range(300)] and prompts[1][:300] == prompts[0][:300]
    assert prompts[0][300:] == cycle(300) and prompts[1][300:] == cycle(556)
    # a file too short for every request is repeated until it covers them
    short = tmp_path / "short.md"
    short.write_text("ab")
    repeated = ss.corpus_workload(short, 4, 2, "http://stock")[1]
    assert repeated[:4] == [98, 99, 98, 99] and len(repeated) == 4 + 256 and set(repeated[4:]) == {98, 99}
    (tmp_path / "empty.md").write_text("")
    with pytest.raises(SystemExit, match="nonempty token sequence"):
        ss.corpus_workload(tmp_path / "empty.md", 4, 2, "http://stock")


def test_no_control_skips_arm_c(tmp_path, monkeypatch):
    code, report, bodies = run(tmp_path, monkeypatch, Engine(), "--no-control")
    assert code == 0 and report["stock_cache_control"] is None
    assert report["arms"]["stock_cache_control"] is None
    assert not [b for url, b in bodies if url == "http://stock/completion" and b.get("cache_prompt")]


def test_an_unrepeatable_baseline_is_named(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine(unstable=True))
    assert code == 1 and any("stateless baseline is not repeatable on 2 requests" in r for r in report["reasons"])
    assert report["parity"]["baseline_repeatable_requests"] == 0


def test_unmeasured_reuse_is_not_a_combined_result(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine(reuse=False))
    assert code == 1 and "reuse" in " ".join(report["reasons"])
    assert report["splice"]["restored"] == 0
    code, report, _ = run(tmp_path, monkeypatch, Engine(baseline_warm=True))
    assert code == 1 and "baseline" in " ".join(report["reasons"])


@pytest.mark.parametrize("field,value", [("prompt_n", None), ("cache_n", 1)])
def test_baseline_must_show_full_prefill(tmp_path, monkeypatch, field, value):
    class MissingEvidence(Engine):
        def __call__(self, url, body, timeout=3600):
            wall, reply = super().__call__(url, body, timeout)
            if url.endswith("/completion"):
                reply["timings"][field] = value
            return wall, reply

    code, report, _ = run(tmp_path, monkeypatch, MissingEvidence())
    assert code == 1 and "stateless baseline not proven" in " ".join(report["reasons"])


@pytest.mark.parametrize("field,value,reason", [
    ("mode", "http-proxy", "managed-decode"),
    ("requests", 2, "isolate one door request"),
    ("accepted", -1, "accepted counter decreased"),
])
def test_stats_must_belong_to_the_managed_request(tmp_path, monkeypatch, field, value, reason):
    class BadStats(Engine):
        def get(self, url, timeout=30):
            stats = super().get(url, timeout)
            # Initial read, then before and after each door request.
            if self.gets > 1 and self.gets % 2:
                if field == "accepted":
                    stats["spec"][field] = value
                else:
                    stats[field] = stats[field] + value if field == "requests" else value
            return stats

    code, report, _ = run(tmp_path, monkeypatch, BadStats(), "--no-require-speed")
    assert code == 1 and reason in " ".join(report["reasons"])


def test_no_drafts_is_not_a_combined_result(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine(spec=False), "--no-require-speed")
    assert code == 1 and report["verdict"] == report["parity_verdict"] == "FAIL"
    assert any("drafts not in the managed rounds on 8 requests" in r and "no drafts offered" in r
               for r in report["reasons"]), report
    assert report["spec"]["offered"] == 0


def test_no_accepted_draft_fails(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine(accept=0))
    assert code == 1 and any("no draft accepted: 128 offered, 0 accepted" in r for r in report["reasons"])


def test_an_inactive_spec_flag_fails(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine(spec_active=False))
    assert code == 1 and any("spec_decode_active False" in r for r in report["reasons"]), report


def test_no_require_speed_keeps_the_verdict_but_exits_zero(tmp_path, monkeypatch):
    # the slow door evaluates its whole prompt: parity and both mechanisms hold, the speed does not
    code, report, _ = run(tmp_path, monkeypatch, Engine(slow=True))
    assert code == 1 and report["verdict"] == "FAIL" and report["parity_verdict"] == "PASS", report
    assert any("speedup" in r for r in report["reasons"])
    code, report, _ = run(tmp_path, monkeypatch, Engine(slow=True), "--no-require-speed")
    assert code == 0 and report["verdict"] == "FAIL" and report["parity_verdict"] == "PASS"


def test_jitter_widens_the_interval(tmp_path, monkeypatch):
    _, report, _ = run(tmp_path, monkeypatch, Engine(jitter=0.3))
    assert report["ci95"][0] < report["speedup"] < report["ci95"][1]


def test_a_failed_request_fails_the_run(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine(fail_call=5))
    assert code == 1 and report["verdict"] == "FAIL"
    assert any("OSError: connection refused" in r for r in report["reasons"])


def test_a_non_dflash2_drafter_fails_closed(tmp_path, monkeypatch):
    out, draft = tmp_path / "report.json", tmp_path / "draft.gguf"
    gguf(draft, tensors=("markov_w1.weight",))
    engine = Engine()
    monkeypatch.setattr(abba, "_post_json", engine)
    monkeypatch.setattr(ss, "get_json", engine.get)
    code = ss.main(["--prefix-len", "2000", "--gen", "16", "--requests", "2", "--superblocks", "1",
                    "--draft", str(draft), "--baseline", "http://stock", "--splice", "http://door",
                    "--out", str(out)])
    report = json.loads(out.read_text())
    assert code == 1 and any("--draft is dspark, not a DFlash2 drafter" in r for r in report["reasons"])


def test_a_missing_drafter_refuses_before_any_request(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(abba, "_post_json", lambda *a, **k: calls.append(a))
    with pytest.raises(SystemExit) as stop:
        ss.main(["--draft", str(tmp_path / "absent.gguf")])
    assert "absent.gguf" in str(stop.value) and not calls
    (tmp_path / "not-gguf.bin").write_bytes(b"not a gguf")
    with pytest.raises(SystemExit, match="not a GGUF file"):
        ss.main(["--draft", str(tmp_path / "not-gguf.bin")])


def ppl_log(path, ppl, *, chunks=4, lines=()):
    """A llama-perplexity log as the pinned tool writes it on a hosted run (CI run 52818355140,
    tools/perplexity at fb8774a7): no loader metadata, the seconds per pass, the chunks, the final
    estimate."""
    body = ["0.00.825.100 I perplexity: tokenizing the input ..",
            "0.00.833.581 I perplexity: calculating perplexity over 4 chunks, n_ctx=512, batch_size=2048, n_seq=4",
            "0.58.880.600 I perplexity: 58.05 seconds per pass - ETA 0.97 minutes",
            "".join(f"[{i}]{ppl + 0.01 * i:.4f}," for i in range(1, chunks + 1)),
            f"0.59.137.675 I Final estimate: PPL = {ppl:.4f} +/- {ppl * 0.003:.5f}", *lines]
    path.write_text("\n".join(body) + "\n")
    return path


def model_gguf(path, *, arch="qwen3", types=(30, 30, 30, 0), file_type=32, own_kv_blocks=(), blocks=(),
               shared_kv=None):
    """A GGUF header with general.architecture and, when it has one, general.file_type, over a
    tensor directory of the given ggml types (30 bf16, 8 q8_0, 0 f32), plus per-block attention
    K/V for the given blocks (the tensors a shared-KV graph's blocks do not carry)."""
    entries = [("general.architecture", 8, _str(arch)), ("general.name", 8, _str("M"))]
    if shared_kv is not None:
        entries.append((f"{arch}.attention.shared_kv_layers", 4, struct.pack("<I", shared_kv)))
    if file_type is not None:
        entries.append(("general.file_type", 4, struct.pack("<I", file_type)))
    body = b"".join(_str(k) + struct.pack("<I", ty) + value for k, ty, value in entries)
    names = [(f"t{i}.weight", ty) for i, ty in enumerate(types)]
    names += [(f"blk.{block}.attn_norm.weight", 30) for block in blocks]
    names += [(f"blk.{block}.attn_k.weight", 30) for block in own_kv_blocks]
    directory = b"".join(_str(name) + struct.pack("<I", 2) + struct.pack("<2Q", 4, 4)
                         + struct.pack("<I", ty) + struct.pack("<Q", 0) for name, ty in names)
    path.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, len(names), len(entries)) + body + directory + b"\0" * 32)


def quality(tmp_path, *, reference=9.8765, served=9.9902, reference_types=(30, 30, 30, 0), reference_type=32,
            corpus_line="", reference_chunks=4, served_chunks=4, reference_arch="qwen3",
            own_kv_blocks=(), target_kv_blocks=(), blocks=()):
    """An eval set disjoint from the speed corpus, a BF16 reference and a Q8_0 target GGUF, and the
    two perplexity logs over the eval set; the flags hand them to the harness. The target keeps
    98.86% of the reference by default."""
    eval_set, corpus = tmp_path / "heldout.txt", tmp_path / "corpus.md"
    heldout = ["The door holds itself to a floor before the managed path keeps the port.", "x" * 200]
    corpus.write_text("\n".join(["# Speed workload", "y" * 200, corpus_line]) + "\n")
    eval_set.write_text("\n".join(heldout + [corpus_line]) + "\n")
    model_gguf(tmp_path / "M-BF16.gguf", arch=reference_arch, types=reference_types, file_type=reference_type,
               own_kv_blocks=own_kv_blocks, blocks=blocks)
    model_gguf(tmp_path / "M-Q8_0.gguf", types=(8, 8, 8, 0), file_type=7, own_kv_blocks=target_kv_blocks,
               blocks=blocks)
    return ["--corpus", str(corpus), "--eval-set", str(eval_set), "--target", str(tmp_path / "M-Q8_0.gguf"),
            "--reference-model", str(tmp_path / "M-BF16.gguf"),
            "--ppl-reference", str(ppl_log(tmp_path / "ppl-reference.log", reference, chunks=reference_chunks)),
            "--ppl-target", str(ppl_log(tmp_path / "ppl-target.log", served, chunks=served_chunks))]


def test_quality_parity_passes_when_the_served_model_keeps_the_reference_perplexity(tmp_path, monkeypatch):
    flags = quality(tmp_path)
    code, report, _ = run(tmp_path, monkeypatch, Engine(), *flags)
    assert code == 0 and report["verdict"] == report["parity_verdict"] == "PASS" and report["quality"]["verdict"] == "PASS"
    q = report["quality"]
    assert q["parity"] == pytest.approx(9.8765 / 9.9902) and q["min_parity"] == 0.95
    # both models are read from their headers, both numbers from the logs
    ref, served = q["reference"], q["served"]
    assert ref["model"]["file"] == "M-BF16.gguf" and ref["model"]["kind"] == "BF16" and ref["model"]["architecture"] == "qwen3"
    assert ref["model"]["file_type"] == 32 and ref["model"]["tensor_types"] == {"BF16": 3, "F32": 1}
    assert ref["log"]["ppl"] == 9.8765 and ref["log"]["chunks"] == 4
    assert ref["log"]["chunk_ppl"] == [9.8865, 9.8965, 9.9065, 9.9165]  # one per 512-token chunk
    assert ref["log"]["uncertainty"] == pytest.approx(9.8765 * 0.003, abs=1e-5)  # the log carries 5 decimals
    assert ref["log"]["seconds_per_pass"] == 58.05
    assert served["model"]["file"] == "M-Q8_0.gguf" and served["model"]["kind"] == "Q8_0"
    assert served["model"]["file_type"] == 7 and served["log"]["ppl"] == 9.9902
    assert q["eval_set"]["file"] == "heldout.txt" and len(q["eval_set"]["sha256"]) == 64
    assert q["eval_set"]["bytes"] == (tmp_path / "heldout.txt").stat().st_size
    # no line of the eval set is in the speed corpus: that is what held-out means here
    assert q["held_out_from"] == {"shared_lines": 0, "min_line_chars": 40}
    assert q["reasons"] == [] and report["reasons"] == []
    # a Q8_0 target is within 1.2% of the reference; the gate would have failed under 98.9%
    code, report, _ = run(tmp_path, monkeypatch, Engine(), *flags, "--min-quality", "0.989")
    assert code == 1 and report["quality"]["verdict"] == "FAIL" and report["parity_verdict"] == "PASS"


def test_quality_parity_below_the_bar_fails_the_run(tmp_path, monkeypatch):
    # a Q4_0 target at 6% above the reference keeps 94.3%: below 95%, so the run fails
    code, report, _ = run(tmp_path, monkeypatch, Engine(), *quality(tmp_path, served=10.4691))
    assert code == 1 and report["verdict"] == "FAIL" and report["quality"]["verdict"] == "FAIL"
    assert report["parity_verdict"] == "PASS" and report["speedup"] > 2
    assert report["quality"]["parity"] == pytest.approx(9.8765 / 10.4691)
    assert report["reasons"] == [(f"quality parity {9.8765 / 10.4691:.4f} below 0.95: M-Q8_0.gguf has perplexity "
                                  "10.4691 against 9.8765 for the BF16 reference M-BF16.gguf on heldout.txt")]
    # the speed waiver does not waive quality
    code, report, _ = run(tmp_path, monkeypatch, Engine(), *quality(tmp_path, served=10.4691), "--no-require-speed")
    assert code == 1 and report["parity_verdict"] == "PASS" and report["quality"]["verdict"] == "FAIL"
    # a served perplexity a hair under the reference's (quantization noise on a finite set) is full parity
    code, report, _ = run(tmp_path, monkeypatch, Engine(), *quality(tmp_path, served=9.8))
    assert code == 0 and report["quality"]["verdict"] == "PASS" and report["quality"]["parity"] == 1.0


def test_a_quantized_reference_is_not_a_reference(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine(), *quality(tmp_path, reference_types=(8, 8, 8, 0),
                                                                     reference_type=7))
    assert code == 1 and report["quality"]["verdict"] == "FAIL"
    assert "--reference-model is Q8_0, not an F32/F16/BF16 reference" in report["reasons"]
    assert report["quality"]["reference"]["model"]["kind"] == "Q8_0"
    # F16 and F32 are full precision too, and a GGUF without general.file_type (LFM3's BF16) is
    # read by its tensors, as the loader reads it
    for ggml_type in (1, 0, 30):
        flags = quality(tmp_path, reference_types=(ggml_type,) * 4, reference_type=None)
        code, report, _ = run(tmp_path, monkeypatch, Engine(), *flags)
        assert code == 0 and report["quality"]["reference"]["model"]["kind"] == {1: "F16", 0: "F32", 30: "BF16"}[ggml_type]
        assert report["quality"]["reference"]["model"]["file_type"] is None


def test_an_eval_set_inside_the_corpus_is_not_held_out(tmp_path, monkeypatch):
    line = "Control is layered by timescale. Each tier works at the speed its decision needs, and no tier waits."
    code, report, _ = run(tmp_path, monkeypatch, Engine(), *quality(tmp_path, corpus_line=line))
    assert code == 1 and report["quality"]["verdict"] == "FAIL"
    assert report["quality"]["held_out_from"] == {"shared_lines": 1, "min_line_chars": 40}
    assert "the eval set is not held out: 1 lines of heldout.txt are in the speed corpus" in report["reasons"]
    # without a corpus there is nothing to be held out from, and the report says so
    flags = quality(tmp_path, corpus_line=line)
    at = flags.index("--corpus")
    code, report, _ = run(tmp_path, monkeypatch, Engine(), *(flags[:at] + flags[at + 2:]))
    assert code == 0 and report["quality"]["verdict"] == "PASS" and report["quality"]["held_out_from"] is None


def test_a_reference_of_another_architecture_does_not_compare(tmp_path, monkeypatch):
    # another family's tokenizer splits the eval set into other tokens: the two numbers are not over the same text
    code, report, _ = run(tmp_path, monkeypatch, Engine(), *quality(tmp_path, reference_arch="gemma4"))
    assert code == 1 and report["quality"]["verdict"] == "FAIL"
    assert ("--reference-model is gemma4, not the target's qwen3: the two perplexities are over different tokens"
            in report["reasons"])
    assert report["quality"]["reference"]["model"]["architecture"] == "gemma4"


def test_a_reference_of_another_attention_layout_is_not_the_targets_graph(tmp_path, monkeypatch):
    """CI run 52822460468 (gemma4): the pinned ggml-org BF16 materializes per-block attention
    K/V for every block against the target's 20 shared-KV blocks, and scores perplexity 217.7
    against the target's 84.8. The header alone names the graph; the gate refuses it."""
    flags = quality(tmp_path, own_kv_blocks=range(4), target_kv_blocks=(2, 3), blocks=range(4))
    code, report, _ = run(tmp_path, monkeypatch, Engine(), *flags)
    assert code == 1 and report["quality"]["verdict"] == "FAIL"
    assert ("the BF16 reference M-BF16.gguf carries its own K/V in 4 of 4 blocks against the target "
            "M-Q8_0.gguf's 2 of 4: it is not the target's graph, and its perplexity is another model's") \
        in report["reasons"]
    # the same layout on both sides is not a finding
    flags = quality(tmp_path, own_kv_blocks=(0, 1, 2), target_kv_blocks=(0, 1, 2))
    code, report, _ = run(tmp_path, monkeypatch, Engine(), *flags)
    assert code == 0 and report["quality"]["verdict"] == "PASS"
    assert not [r for r in report["quality"]["reasons"] if "K/V" in r]
    assert report["quality"]["reference"]["model"]["attention_layout"] == {"blocks": 3, "own_kv_blocks": [0, 1, 2]}


def test_gemma4_layout_uses_the_active_projections(tmp_path):
    reference, target = tmp_path / "bf16.gguf", tmp_path / "q4.gguf"
    model_gguf(reference, arch="gemma4", blocks=range(4), own_kv_blocks=range(4), shared_kv=2)
    model_gguf(target, arch="gemma4", blocks=range(4), own_kv_blocks=range(2), shared_kv=2)
    assert ss.model_identity(reference)["attention_layout"] == ss.model_identity(target)["attention_layout"]
    model_gguf(reference, arch="gemma4", blocks=range(4), own_kv_blocks=range(4))
    assert ss.model_identity(reference)["attention_layout"] != ss.model_identity(target)["attention_layout"]
    model_gguf(reference, arch="gemma4", blocks=range(4), own_kv_blocks=[0, 2, 3], shared_kv=2)
    with pytest.raises(ValueError, match="missing Gemma4 active KV projections"):
        ss.model_identity(reference)


def test_a_reference_worse_than_its_target_is_not_a_reference(tmp_path, monkeypatch):
    # CI run 52818355140, gemma-4-E2B-it: the BF16 GGUF (attention in all 35 layers) scored 217.7 against
    # the Q4_0 target's 84.8 (attention in the first 15). Two graphs, not two precisions: no ratio, no pass.
    code, report, _ = run(tmp_path, monkeypatch, Engine(), *quality(tmp_path, reference=217.7327, served=84.8018))
    assert code == 1 and report["quality"]["verdict"] == "FAIL" and report["parity_verdict"] == "PASS"
    assert report["quality"]["parity"] == 1.0
    assert report["reasons"] == [("the BF16 reference M-BF16.gguf scores perplexity 217.7327 against the target "
                                  "M-Q8_0.gguf's 84.8018: it is not the target's full-precision twin")]
    # a Q8_0 that lands a little under its reference (lfm3 in the same run: 56.91 against 57.12) is noise
    code, report, _ = run(tmp_path, monkeypatch, Engine(), *quality(tmp_path, reference=57.1186, served=56.91))
    assert code == 0 and report["quality"]["verdict"] == "PASS" and report["quality"]["parity"] == 1.0


def test_no_eval_set_runs_without_a_quality_gate(tmp_path, monkeypatch):
    code, report, _ = run(tmp_path, monkeypatch, Engine())
    assert code == 0 and report["quality"] is None and report["verdict"] == "PASS"


def test_an_incomplete_quality_input_refuses_before_any_request(tmp_path, monkeypatch):
    out = tmp_path / "report.json"
    engine = Engine()
    monkeypatch.setattr(abba, "_post_json", engine)
    monkeypatch.setattr(ss, "get_json", engine.get)
    gguf(tmp_path / "draft.gguf")
    base = ["--prefix-len", "2000", "--gen", "16", "--requests", "2", "--superblocks", "1", "--draft",
            str(tmp_path / "draft.gguf"), "--baseline", "http://stock", "--splice", "http://door", "--out", str(out)]
    flags = quality(tmp_path)
    # the models' headers and the logs are required with the eval set
    with pytest.raises(SystemExit, match="--eval-set needs --reference-model, --ppl-reference and --ppl-target"):
        ss.main(base + flags[:4])
    # too few chunks: the eval set is short for that tokenizer, or the run was cut
    with pytest.raises(SystemExit, match="ppl-target.log: 3 chunks scored, expected 4"):
        ss.main(base + quality(tmp_path, served_chunks=3))
    # no final estimate (a timeout, a load failure): not a measurement
    cut = ppl_log(tmp_path / "cut.log", 9.8765)
    cut.write_text("\n".join(l for l in cut.read_text().splitlines() if "Final estimate" not in l) + "\n")
    with pytest.raises(SystemExit, match=r"cut.log: not a llama-perplexity log \(no final estimate\)"):
        ss.main(base + [f for f in flags if "ppl-reference" not in f] + ["--ppl-reference", str(cut)])
    with pytest.raises(SystemExit, match="absent.log"):
        ss.main(base + [f for f in flags if "ppl-target" not in f] + ["--ppl-target", str(tmp_path / "absent.log")])
    # the reference must be a GGUF this harness can read, and so must the target
    at = flags.index("--reference-model")
    without_reference = flags[:at] + flags[at + 2:]
    with pytest.raises(SystemExit, match="No such file or directory: .*reference.gguf"):
        ss.main(base + without_reference + ["--reference-model", str(tmp_path / "reference.gguf")])
    (tmp_path / "reference.gguf").write_bytes(b"not a gguf")
    with pytest.raises(SystemExit, match="reference.gguf: not a GGUF file"):
        ss.main(base + without_reference + ["--reference-model", str(tmp_path / "reference.gguf")])
    at = flags.index("--target")
    with pytest.raises(SystemExit, match="Qwen3-1.7B-Q8_0.gguf"):
        ss.main(base + flags[:at] + flags[at + 2:] + ["--target", "Qwen3-1.7B-Q8_0.gguf"])
    assert not engine.calls and not out.exists()


def test_quality_flags_are_validated(tmp_path, monkeypatch):
    for bad in ("0", "1.5", "abc"):
        with pytest.raises(SystemExit, match=r"--min-quality must be in \(0, 1\]"):
            ss.main(["--draft", "x", "--min-quality", bad])
    with pytest.raises(SystemExit, match="expected a positive integer"):
        ss.main(["--draft", "x", "--eval-chunks", "0"])


@pytest.mark.parametrize("arch,tensors,variant", [
    ("dflash", ("selector_hidden.weight",), "dflash2"),
    ("dflash", ("markov_w1.weight", "selector_hidden.weight"), "dspark"),
    ("dflash", ("blk.0.attn_q.weight",), "dflash"),
    ("llama", ("selector_hidden.weight",), "not a dflash draft (general.architecture 'llama')"),
])
def test_drafter_identity_follows_the_loader(tmp_path, arch, tensors, variant):
    path = tmp_path / "draft.gguf"
    gguf(path, arch=arch, tensors=tensors)
    ident = ss.drafter_identity(path)
    assert ident["variant"] == variant and ident["architecture"] == arch
    assert ident["file"] == "draft.gguf" and ident["tensors"] == len(tensors)
    assert ident["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    # a split draft is read shard by shard by the worker; the identity is of this file
    assert ident["bytes"] == path.stat().st_size
