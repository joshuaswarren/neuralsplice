"""The RTX 3090 matrix end to end over real processes and HTTP, with a fake launcher, llama-server and GPU query."""
import fcntl
import json
import os
import shutil
import subprocess
import sys

import pytest
import verify_rtx3090_matrix as matrix

MIB = 1 << 20

# `splice`, `splice-door` and `llama-server` in one: plans like the launcher, then serves as the door or llama-server.
SERVER = """#!{python}
import hashlib, http.server, json, os, sys
argv = sys.argv[1:]
opt = dict(zip(argv, argv[1:]))
native = os.path.basename(sys.argv[0]) == "llama-server"
strata = any(a.endswith(".strata") for a in argv)
managed = strata and "--no-draft" not in argv or "--draft-spec" in argv
free = int(os.environ.get("LS_GPU_VRAM_BYTES", 24 << 30))
if "--draft-model" in opt:
    free -= os.path.getsize(opt["--draft-model"])
if "--dry-run" in argv:
    plain = [{llama!r}, "--ctx-size", os.environ.get("FAKE_CTX", "262144"), "--n-gpu-layers", "99", "--model", "m.gguf"]
    print("[splice] host profile: x")
    print(json.dumps({{"kv_cache": {{"k": "int8"}},
                      "native_candidates": [plain, [*plain, "--spec-type", "ngram-simple"]],
                      "plan": {{"stages": [{{"argv": ["worker", "--n-gpu-layers", str(free >> 20)]}}]}}}}))
    raise SystemExit
direct = native or not (managed or strata or "off" in argv)
print("started", *argv, flush=True)

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, body, code=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        spec = {{"offered": 9, "accepted": 4}} if managed else {{"offered": 0, "accepted": 0}}
        pages = {{"/health": {{"status": "ok"}}}} if direct else {{
            "/v1/splice/ready": {{"ready": True}}, "/v1/models": {{"data": [{{"id": "m"}}]}},
            "/v1/splice/stats": {{"mode": "managed-decode" if managed else "managed-plain", "spec": spec}}}}
        self.reply(pages.get(self.path, {{"error": "not found"}}), 200 if self.path in pages else 404)
    def do_POST(self):
        ask = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == ("/completion" if direct else "/v1/completions")
        ids = list(hashlib.sha256(json.dumps(ask.get("prompt_token_ids") or ask["prompt"]).encode()).digest()[:8])
        text = " ".join(map(str, ids))
        if direct:
            assert ask["return_tokens"]
            whole = {{"tokens": ids, "content": text, "stop_type": "limit"}}
            events = [{{"content": text, "stop": False}}, {{"content": "", "stop": True}}]
        else:
            whole = {{"choices": [{{"token_ids": ids, "text": text, "finish_reason": "length"}}]}}
            events = [{{"choices": [{{"text": text}}]}}, "[DONE]"]
        if ask.get("stream"):
            whole = "".join("data: %s\\n\\n" % (e if e == "[DONE]" else json.dumps(e)) for e in events).encode()
        self.reply(whole)

http.server.ThreadingHTTPServer(("127.0.0.1", int(opt["--port"])), Handler).serve_forever()
"""

SMI = """#!{python}
import sys
answers = {{"compute-apps=pid,used_memory,process_name": {apps!r}, "gpu=memory.total,memory.used": "24576, 0"}}
print(next(answers[a[8:]] for a in sys.argv if a.startswith("--query-")))
"""


def script(path, text, **values):
    path.write_text(text.format(python=sys.executable, **values))
    path.chmod(0o755)
    return path


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    """Every file and program `run` needs, and the argv that names them."""
    tmp = tmp_path_factory.mktemp("matrix")
    for name in ("splice", "splice-door", "llama-server"):
        script(tmp / name, SERVER, llama=str(tmp / "llama-server"))
    script(tmp / "nvidia-smi", SMI, apps="")
    for name in ("p.strata", "m.gguf", "tokenizer.json", "worker", "core"):
        (tmp / name).touch()
    (tmp / "d.gguf").write_bytes(b"GGUF" + bytes(96))  # the drafter this path loads is a GGUF, not a DF2P pack
    os.truncate(tmp / "d.gguf", 700 * MIB)
    ports = [matrix.splice_cli.probe_port() for _ in range(3)]

    def start_plain(a, out):
        assert a.worker_bin.read_text().endswith("--kv-int8\n")  # the precision `splice up` serves
        argv = [tmp / "splice-door", "serve", "p.strata", "--no-draft", "--port", str(a.plain_port)]
        with (out / "worker-plain.log").open("wb") as log:
            return [subprocess.Popen(argv, stdout=log, stderr=log, start_new_session=True)], None

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PATH", str(tmp), prepend=":")
        mp.delenv("LS_GPU_VRAM_BYTES", raising=False)
        mp.setattr(matrix.gate, "start_plain", start_plain)
        long = [(case, [i, 2, 3], 8) for i, case in enumerate(("parser", "retrieval", "tests"))]
        mp.setattr(matrix, "corpus", lambda a: (long, [(i, f"topic {i}", 8) for i in range(12)]))
        files = {"strata": "p.strata", "gguf": "m.gguf", "dflash2": "d.gguf", "tokenizer": "tokenizer.json",
                 "worker-bin": "worker", "splice-core": "core", "splice-bin": "splice", "lock": "lock"}
        yield tmp, ["run", *(word for flag, name in files.items() for word in (f"--{flag}", str(tmp / name))),
                    "--port", str(ports[0]), "--tok-port", str(ports[1]), "--plain-port", str(ports[2])]


@pytest.fixture(scope="module")
def finished(rig):
    tmp, argv = rig
    assert matrix.main([*argv, "--out", str(tmp / "done")]) == 0
    return tmp / "done"


@pytest.fixture
def out(finished, tmp_path):
    return shutil.copytree(finished, tmp_path / "out")


def edit(out, arm, change):
    path = out / arm / "result.json"
    row = json.loads(path.read_text())
    change(row)
    path.write_text(json.dumps(row))


def test_a_full_matrix_passes_and_prints_its_scores(out, capsys):
    assert matrix.main(["check", str(out)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Q4-B1 against Q4-A1, long: 9/9", "Q4-B1 against Q4-A1, short: 24/24",
        "Native-B1 against Native-A1, long: 9/9", "DFlash2-B1 against DFlash2-A1, long: 9/9", "passed: 0 warnings"]


def test_each_arm_is_started_the_way_it_is_served(out):
    log = {name: (out / name / f"server-{name}.log").read_text() for name in matrix.ARMS if name != "Q4-A1"}
    assert [log[name].split()[1] for name in ("Q4-B1", "Native-B1", "DFlash2-B1")] == ["up"] * 3
    assert "--spec-type" not in log["Native-A1"] and "--n-gpu-layers 99" in log["Native-A1"]
    assert "--metacontroller off" in log["DFlash2-A1"] and "--draft-spec" not in log["DFlash2-A1"]
    # The door's own 300 s default is shorter than one 245,760-token prefill on this card.
    budget = f"--timeout {matrix.LONG_PREFILL_BUDGET_S:g}"
    assert budget in log["DFlash2-A1"]
    assert f"--respawn-wait {matrix.READY_WAIT_S:g}" in log["DFlash2-A1"]
    assert "--draft-spec draft-dflash2" in log["DFlash2-B1"] and budget in log["DFlash2-B1"]
    assert f"--ready-wait {matrix.READY_WAIT_S:g}" in log["DFlash2-B1"]
    rows = {name: json.loads((out / name / "result.json").read_text()) for name in matrix.ARMS}
    assert [name for name, row in rows.items() if row["direct"]] == ["Native-A1", "Native-B1"]
    # Without the drafter's share taken off, the plain arm would be planned with 24,576.
    assert rows["DFlash2-A1"]["layers"] == rows["DFlash2-B1"]["layers"] == str(24576 - 700)


@pytest.mark.parametrize("arm, change, says", [
    ("Q4-B1", lambda r: r.update(requests=[q for q in r["requests"] if q["kind"] == "long"]), "0 of 24 short"),
    ("Q4-B1", lambda r: r.update(requests=[], streams=[]), "0 of 9 long"),
    ("Q4-B1", lambda r: r["stats"].update(spec={"offered": 0, "accepted": 0}), "no managed decode"),
    ("DFlash2-B1", lambda r: r.pop("stats"), "no managed decode"),
    ("DFlash2-B1", lambda r: r["stats"].update(mode="http-proxy"), "no managed decode"),
    ("DFlash2-B1", lambda r: r["stats"].update(
        spec={"offered": float("inf"), "accepted": float("inf")}), "no managed decode"),
    ("DFlash2-B1", lambda r: r["stats"].update(spec={"offered": 9.0, "accepted": 4.0}), "no managed decode"),
    ("DFlash2-B1", lambda r: r["stats"].update(spec={"offered": 9, "accepted": "4"}), "no managed decode"),
    ("DFlash2-B1", lambda r: r["stats"].update(spec="x"), "no managed decode"),
    ("DFlash2-A1", lambda r: r["stats"].update(spec={"offered": 3, "accepted": 0}), "the reference drafted 3"),
    ("Native-B1", lambda r: r["requests"][2]["ids"].__setitem__(3, -1), "first difference at token 3"),
    ("Native-B1", lambda r: r["requests"][2].update(finish="stop"), "first difference at token None"),
    ("Native-B1", lambda r: r["requests"][0].update(asked="x"), "another prompt"),
    ("Native-B1", lambda r: r["streams"][1].update(done=False), "stream retrieval: cut off"),
    ("Native-B1", lambda r: r["streams"][1].update(text="x"), "stream retrieval: differs"),
    ("Native-A1", lambda r: r["streams"].pop(), "2 of 3 streams"),
    ("DFlash2-A1", lambda r: r.update(layers="39"), "GPU layers against 39"),
    ("DFlash2-A1", lambda r: r.update(build="older"), "2 different builds"),
    ("DFlash2-A1", lambda r: r.update(error="RuntimeError: HTTP 504"), "HTTP 504"),
])
def test_each_failure_is_caught_and_named(out, capsys, arm, change, says):
    edit(out, arm, change)
    assert matrix.main(["check", str(out)]) == 1
    assert says in capsys.readouterr().out


def test_two_arms_that_both_answer_nothing_do_not_match(out, capsys):
    for arm in ("Native-A1", "Native-B1"):
        edit(out, arm, lambda r: [q.update(ids=[], text="") for q in r["requests"]])
    assert matrix.main(["check", str(out)]) == 1
    assert "no tokens" in capsys.readouterr().out


def test_a_missing_arm_or_log_fails(out, capsys):
    shutil.rmtree(out / "DFlash2-B1")
    (out / "Native-B1/server-Native-B1.log").unlink()
    assert matrix.main(["check", str(out)]) == 1
    said = capsys.readouterr().out
    assert "DFlash2-B1: not run" in said and "Native-B1: no server log" in said


FIT = ("0.00.608.785 W common_fit_params: failed to fit params to free device memory: "
       "n_gpu_layers already set by user to 99, abort")


def test_a_warning_in_any_log_fails_until_it_is_allowed(out, capsys):
    logs = out / "Native-B1/splice-s-x"
    logs.mkdir()
    (logs / "stage0.log").write_text(f"{FIT}\n{FIT}\n")
    assert matrix.main(["check", str(out)]) == 1
    assert "common_fit_params" in (said := capsys.readouterr().out) and "(x2)" in said
    assert matrix.main(["check", str(out), "--allow-warning", "failed to fit params"]) == 0


@pytest.mark.parametrize("line, is_warning", [
    (FIT, True),
    ("W llama_model_loader: tensor overrides to CPU are used with mmap enabled", True),
    ("ls-worker-strata-q4: warning: failed to load tokenizer t.json", True),
    ("[splice] skipping native candidate llama-server: standalone did not become ready", True),
    ("[splice] Neural Conductor: not recorded: an arm could not be measured", True),
    ("[splice] stage0 exited; respawning", True),
    ("0.00.608.785 I common_init: warmed up", False),
    ("[splice] rejecting ngram-simple: no verified gain over plain", False),
    ("[splice] no cached hardware profile; seed it with: splice-core profile", False),
    ("prefill pos=245760 reused=0 ms=69151.883", False),
])
def test_which_log_lines_count_as_warnings(line, is_warning):
    assert bool(matrix.WARNING.search(line)) == is_warning


@pytest.mark.parametrize("line, expected", [
    # Three unconditional benign llama.cpp fb8774a7 startup W lines (with and without timestamps/suffixes).
    (("0.00.141.755 W srv  server_setup: security: no API key is set and CORS allows all origins "
      "(see https://github.com/ggml-org/llama.cpp/pull/25655)"), False),
    ("W srv server_setup: security: no API key is set and CORS allows all origins", False),
    ("0.02.479.211 W model has unused tensor blk.40.hc_attn_norm.weight (size = 32768 bytes) -- ignoring", False),
    ("W model has unused tensor blk.40.nextn.eh_proj.weight -- ignoring", False),
    (("0.04.561.500 W resolve_fused_ops: layer 3 is assigned to device CPU "
      "but fused top-k mask is assigned to device CUDA0"), False),
    (("0.44.054.288 W resolve_fused_ops: layer 3 is assigned to device CPU "
      "but fused top-k mask is assigned to device CUDA0 (usually due to missing support)"), False),
    ("0.44.054.299 W resolve_fused_ops: fused top-k mask not supported, set to disabled", False),
    (("W resolve_fused_ops: layer 12 is assigned to device CPU "
      "but fused top-k mask is assigned to device CUDA0, disabling fused top-k mask"), False),
    # Real warnings and errors must remain strictly flagged.
    ("0.02.479.211 W model has unused tensor blk.0.attn_q.weight (size = 32768 bytes) -- ignoring", True),
    ("0.00.141.755 E srv  server_setup: security: no API key is set and CORS allows all origins", True),
    (("0.04.561.500 E resolve_fused_ops: layer 3 is assigned to device CPU "
      "but fused top-k mask is assigned to device CUDA0"), True),
    (("0.04.561.500 W resolve_fused_ops: layer 3 is assigned to device CPU "
      "but fused top-k mask is assigned to device CUDA0, out of memory"), True),
    (("0.58.183.826 W srv          init: chat template supports preserving reasoning, "
      "it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)"), False),
    ("0.58.183.826 E srv init: chat template supports preserving reasoning, it is enabled by default", True),
    (FIT, True),
    ("W llama_model_loader: tensor overrides to CPU are used with mmap enabled", True),
])
def test_benign_llamacpp_startup_warnings_filtered_while_real_warnings_stay_strict(line, expected):
    assert matrix.is_warning(line) is expected


def test_matrix_check_passes_with_benign_fb8774a7_startup_warnings(out, capsys):
    log = out / "Native-A1/server-Native-A1.log"
    benign = [
        ("0.00.141.755 W srv  server_setup: security: no API key is set and CORS allows all origins "
         "(see https://github.com/ggml-org/llama.cpp/pull/25655)"),
        *(f"0.02.479.{i:03d} W model has unused tensor blk.40.t{i}.weight (size = 1024 bytes) -- ignoring"
          for i in range(32)),
        ("0.04.561.500 W resolve_fused_ops: layer 3 is assigned to device CPU "
         "but fused top-k mask is assigned to device CUDA0 (usually due to missing support)"),
        "0.44.054.299 W resolve_fused_ops: fused top-k mask not supported, set to disabled",
        ("0.58.183.826 W srv          init: chat template supports preserving reasoning, "
         "it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)"),
    ]
    log.write_text(log.read_text() + "\n".join(benign) + "\n")
    assert matrix.main(["check", str(out)]) == 0
    assert "passed: 0 warnings" in capsys.readouterr().out

    # Adding a non-benign warning on top still fails strictly.
    log.write_text(log.read_text() + f"{FIT}\n")
    assert matrix.main(["check", str(out)]) == 1
    assert "common_fit_params" in capsys.readouterr().out


def test_run_does_not_start_on_a_card_or_folder_in_use(rig, finished, tmp_path, monkeypatch, capsys):
    tmp, argv = rig
    assert matrix.main([*argv, "--out", str(finished), "--arms", "Q4-A1"]) == 3
    assert "Q4-A1 exists" in capsys.readouterr().out
    with (tmp / "lock").open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        assert matrix.main([*argv, "--out", str(tmp_path / "o")]) == 3
    assert "held by another run" in capsys.readouterr().out
    script(tmp_path / "nvidia-smi", SMI, apps="77, 9000, someone")
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    assert matrix.main([*argv, "--out", str(tmp_path / "o")]) == 3
    assert "pid 77 holds 9000 MiB" in capsys.readouterr().out
    assert not (tmp_path / "o").exists()


def test_a_dflash2_pack_is_refused_before_the_model_loads(rig, tmp_path, capsys):
    """A DF2P Strata pack is the strata-q4 worker's drafter; llama.cpp cannot load it."""
    tmp, argv = rig
    pack = tmp / "d.pack"
    pack.write_bytes(b"DF2P" + bytes(96))
    assert matrix.main([*argv, "--out", str(tmp_path / "o"), "--arms", "DFlash2-B1", "--dflash2", str(pack)]) == 1
    said = capsys.readouterr().out
    assert "must be a GGUF drafter" in said and "'DF2P'" in said
    assert not list((tmp_path / "o").rglob("server-*.log"))


def test_a_context_too_small_for_the_long_prompts_fails_before_the_model_loads(rig, tmp_path, monkeypatch, capsys):
    _, argv = rig
    monkeypatch.setenv("FAKE_CTX", "131072")
    assert matrix.main([*argv, "--out", str(tmp_path / "o"), "--arms", "Native-B1"]) == 1
    assert "too little context for 245760 tokens" in capsys.readouterr().out
    assert not list((tmp_path / "o").rglob("*.log"))


def test_a_server_that_dies_is_recorded_and_the_next_arm_still_runs(rig, tmp_path, capsys):
    _, argv = rig
    script(tmp_path / "broken", "#!{python}\nraise SystemExit('no such model')\n")
    argv = [*argv, "--splice-bin", str(tmp_path / "broken"), "--out", str(tmp_path / "o"), "--arms", "Q4-B1,DFlash2-A1"]
    assert matrix.main(argv) == 1
    said = capsys.readouterr().out
    assert "Q4-B1: 0 requests answered; RuntimeError" in said and "DFlash2-A1: 9 requests answered\n" in said
