"""Unit tests for .strata managed-decode wiring (strata-q4 worker + tokenizer + CLI)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from layersplice import adapters, auto_router, splice_cli
from layersplice.checkout import LS_ROOT
from layersplice.strata_tokenizer_srv import StrataTokenizer, _ThreadingServer, make_handler


def _make_fake_strata(tmp_path: Path) -> Path:
    pack = tmp_path / "Qwen4-35B-A3B-Compact.strata"
    pack.write_bytes(b"STRATA\x00\x01" + b"\x00" * 64)
    return pack


def _make_fake_tokenizer(tmp_path: Path) -> Path:
    tok = tmp_path / "tokenizer.json"
    data = {
        "model": {
            "vocab": {
                "h": 0,
                "e": 1,
                "l": 2,
                "o": 3,
                "he": 4,
                "ll": 5,
                "hello": 6,
                "\u0120": 7,
                "w": 8,
                "r": 9,
                "d": 10,
                "\u0120w": 11,
                "\u0120world": 12,
                "or": 13,
                "ld": 14,
                "orld": 15,
                "_": 16,
                "k": 17,
                "_k": 18,
            },
            "merges": [
                ["h", "e"],
                ["l", "l"],
                ["he", "ll"],
                ["hell", "o"],
                ["o", "r"],
                ["l", "d"],
                ["or", "ld"],
                ["\u0120", "w"],
                ["\u0120w", "orld"],
                ["_", "k"],
            ],
        },
        "added_tokens": [
            {"id": 19, "content": "<|endoftext|>"},
            {"id": 20, "content": "<|im_start|>"},
            {"id": 21, "content": "<|im_end|>"},
            {"id": 22, "content": "<think>"},
        ],
    }
    data["model"]["vocab"]["hell"] = 23
    tok.write_text(json.dumps(data), encoding="utf-8")
    return tok


def test_profile_strata_and_route(tmp_path: Path):
    pack = _make_fake_strata(tmp_path)
    prof = auto_router.profile_model(str(pack))
    assert prof.fmt == "strata"
    assert prof.arch == "qwen4exp"
    assert prof.n_layers == 40
    assert prof.is_moe is True

    bad = tmp_path / "bad.strata"
    bad.write_bytes(b"NOTSTRATA")
    with pytest.raises(ValueError, match="not a .strata file"):
        auto_router.profile_strata(str(bad))

    avail = {
        "strata-q4": {
            "bin": "/fake/ls-worker-strata-q4",
            "verify": True,
            "strata": True,
            "spawnable": True,
            "gguf": False,
            "gpu": True,
            "split": False,
        }
    }
    route = auto_router.decide(prof, avail)
    assert route.engine == "strata-q4"
    assert route.mode == "monolith"
    assert "strata-q4" in adapters.SPECS
    for requested, expected in ((None, 262144), (8192, 8192), (65536, 65536)):
        plan = auto_router.emit_plan(prof, route, "q4", requested)
        assert plan["channels"][0]["shape"] == [1, expected]
        argv = plan["stages"][0]["argv"]
        assert argv[argv.index("--n-ctx") + 1] == str(expected)


def test_strata_door_cmd_defaults_managed_decode_zero_env(tmp_path: Path):
    pack = _make_fake_strata(tmp_path)
    prof = auto_router.profile_model(str(pack))
    route = auto_router.Route(
        mode="monolith",
        engine="strata-q4",
        serve={"in": "drv2a", "out": "b2drv"},
        verify=True,
    )
    plan = auto_router.emit_plan(prof, route, "s123")
    args = SimpleNamespace(
        model=str(pack),
        port=18192,
        metacontroller="online",
        timeout=300,
        respawn_wait=120.0,
        n_ctx=auto_router.default_context(prof),
        spec_k=0,
        draft_spec="",
        draft_model="",
        mc_state="",
        meta_trace="",
        component_profile="",
        router_state="",
        host_profile="",
        meta_weights="",
        tokenizer_url="",
        meta_max_k=None,
        tier2_shm="",
        no_tokenizer=False,
        splice_only=False,
        hot_experts=0,
        strata_vision_url="",
    )
    cmd = splice_cli.build_door_cmd("/fake/splice-core", plan, route, args, tok_port=18193)
    assert "--strata-chat" in cmd
    assert cmd[cmd.index("--n-ctx") + 1] == "262144"
    assert "drv2a:u32:1x262144" in cmd[cmd.index("--chans") + 1]
    assert "--managed-decode" in cmd
    assert cmd[cmd.index("--engine") + 1] == "strata"
    assert cmd[cmd.index("--spec-k") + 1] == "7"
    assert cmd[cmd.index("--metacontroller") + 1] == "off"
    assert cmd[cmd.index("--tokenize-url") + 1] == "http://127.0.0.1:18193/tokenize"
    assert splice_cli.native_commands(args) == []


def test_strata_managed_always_arms_strata_chat_without_vision_url(tmp_path: Path):
    pack = _make_fake_strata(tmp_path)
    prof = auto_router.profile_model(str(pack))
    route = auto_router.Route(
        mode="monolith",
        engine="strata-q4",
        serve={"in": "drv2a", "out": "b2drv"},
        verify=True,
    )
    plan = auto_router.emit_plan(prof, route, "s-vision")
    base = dict(
        model=str(pack),
        port=18192,
        metacontroller="online",
        timeout=300,
        respawn_wait=120.0,
        n_ctx=auto_router.default_context(prof),
        spec_k=0,
        draft_spec="",
        draft_model="",
        mc_state="",
        meta_trace="",
        component_profile="",
        router_state="",
        host_profile="",
        meta_weights="",
        tokenizer_url="",
        meta_max_k=None,
        tier2_shm="",
        no_tokenizer=False,
        splice_only=False,
        hot_experts=0,
        strata_vision_url="",
    )
    cmd = splice_cli.build_door_cmd("/fake/splice-core", plan, route, SimpleNamespace(**base), None)
    assert "--strata-chat" in cmd
    assert "--strata-vision-url" not in cmd


def test_strata_vision_url_only_on_strata_route(tmp_path: Path):
    pack = _make_fake_strata(tmp_path)
    prof = auto_router.profile_model(str(pack))
    llama = auto_router.Route(mode="monolith", engine="llamacpp", serve={"in": "drv2a", "out": "b2drv"}, verify=True)
    plan = auto_router.emit_plan(prof, llama, "s-gguf")
    args = SimpleNamespace(
        model=str(pack), port=8080, metacontroller="on", timeout=300, respawn_wait=120.0,
        n_ctx=8192, spec_k=0, draft_spec="", draft_model="", mc_state="", meta_trace="",
        component_profile="", router_state="", host_profile="", meta_weights="",
        models_root="", tokenizer_url="", meta_max_k=None, tier2_shm="", no_tokenizer=False,
        splice_only=False, hot_experts=0, strata_vision_url="http://127.0.0.1:1",
    )
    with pytest.raises(ValueError, match="strata-q4"):
        splice_cli.build_door_cmd("/fake/splice-core", plan, llama, args, None)


def test_strata_chat_door_passes_loopback_vision_url(tmp_path: Path):
    pack = _make_fake_strata(tmp_path)
    prof = auto_router.profile_model(str(pack))
    route = auto_router.Route(
        mode="monolith",
        engine="strata-q4",
        serve={"in": "drv2a", "out": "b2drv"},
        verify=True,
    )
    plan = auto_router.emit_plan(prof, route, "s-vision2")
    args = SimpleNamespace(
        model=str(pack),
        port=18192,
        metacontroller="online",
        timeout=300,
        respawn_wait=120.0,
        n_ctx=auto_router.default_context(prof),
        spec_k=0,
        draft_spec="",
        draft_model="",
        mc_state="",
        meta_trace="",
        component_profile="",
        router_state="",
        host_profile="",
        meta_weights="",
        tokenizer_url="",
        meta_max_k=None,
        tier2_shm="",
        no_tokenizer=False,
        splice_only=False,
        hot_experts=0,
        strata_vision_url="http://127.0.0.1:18092/",
    )
    cmd = splice_cli.build_door_cmd("/fake/splice-core", plan, route, args, None)
    assert "--strata-chat" in cmd
    i = cmd.index("--strata-vision-url")
    assert cmd[i + 1] == "http://127.0.0.1:18092"


def test_strata_tokenizer_bpe_and_http(tmp_path: Path):
    tok_path = _make_fake_tokenizer(tmp_path)
    tok = StrataTokenizer(tok_path)
    # Force pure-Python path for deterministic test coverage
    tok._hf = None
    assert tok.eog == [19, 21]
    ids = tok.tokenize("<|im_start|>hello world_k<|im_end|>")
    assert ids == [20, 6, 12, 18, 21]
    assert tok.detokenize(ids) == "<|im_start|>hello world_k<|im_end|>"
    prompt = tok.apply_template([{"role": "user", "content": "hi"}], add_generation_prompt=True, enable_thinking=True)
    assert prompt.endswith("<|im_start|>assistant\n<think>")
    assert "<|im_start|>user\nhi<|im_end|>\n" in prompt
    assert "Reasoning effort is set to high." in prompt

    srv = _ThreadingServer(("127.0.0.1", 0), make_handler(tok))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            assert json.loads(r.read()) == {"status": "ok"}
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/vocab") as r:
            v = json.loads(r.read())
            assert v["eog"] == [19, 21]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/tokenize",
            data=json.dumps({"content": "hello world"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            assert json.loads(r.read()) == {"tokens": [6, 12]}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/detokenize",
            data=json.dumps({"tokens": [6, 12]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            assert json.loads(r.read()) == {"content": "hello world"}
    finally:
        srv.shutdown()
        srv.server_close()


def test_find_strata_projector_adjacent(tmp_path: Path, monkeypatch):
    pack = _make_fake_strata(tmp_path)
    assert splice_cli.find_strata_projector(str(pack)) is None
    proj = tmp_path / "Qwen4-35B-A3B-mmproj-F16.gguf"
    proj.write_bytes(b"GGUF")
    assert splice_cli.find_strata_projector(str(pack)) == str(proj)
    # Grandparent-directory lookup also finds it (two levels max).
    nested = tmp_path / "models"
    nested.mkdir()
    pack2 = nested / "Other.strata"
    pack2.write_bytes(b"STRATA\x00\x01")
    assert splice_cli.find_strata_projector(str(pack2)) == str(proj)
    # Three levels up is out of scope.
    deep = nested / "deep"
    deep.mkdir()
    pack3 = deep / "Deep.strata"
    pack3.write_bytes(b"STRATA\x00\x01")
    assert splice_cli.find_strata_projector(str(pack3)) is None
    # Env override wins and must exist.
    monkeypatch.setenv("LS_STRATA_MMPROJ", str(proj))
    assert splice_cli.find_strata_projector(str(pack)) == str(proj)
    monkeypatch.setenv("LS_STRATA_MMPROJ", str(tmp_path / "missing.gguf"))
    assert splice_cli.find_strata_projector(str(pack)) is None
    monkeypatch.delenv("LS_STRATA_MMPROJ")


def test_proc_listen_ports_parses_listen_rows(tmp_path: Path):
    fake = tmp_path / "tcp"
    fake.write_text(
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
        "   0: 0100007F:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 1 1 100 0\n"
        "   1: 0100007F:4650 0100007F:1F90 01 00000000:00000000 00:00000000 00000000  1000        0 2 1 100 0\n",
        encoding="ascii",
    )
    # 0x1F90 = 8080 LISTEN; 0x4650 = 18000 ESTABLISHED (skipped).
    assert splice_cli._proc_listen_ports((str(fake),)) == {8080}
    assert splice_cli._proc_listen_ports((str(tmp_path / "nope"),)) == set()


def _serve_v1_models(model_id: str):
    import http.server
    payload = json.dumps({"object": "list", "data": [{"id": model_id, "object": "model"}]}).encode()

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/v1/models":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_discover_strata_vision_finds_matching_server(monkeypatch):
    srv = _serve_v1_models("Qwen4-35B-A3B-Compact")
    port = srv.server_address[1]
    try:
        monkeypatch.setattr(splice_cli, "_vision_candidate_ports",
                            lambda exclude: [port] if port not in exclude else [])
        assert splice_cli.discover_strata_vision("Qwen4-35B-A3B-Compact", set()) == \
            f"http://127.0.0.1:{port}"
        # Excluded ports and non-matching ids find nothing.
        assert splice_cli.discover_strata_vision("Qwen4-35B-A3B-Compact", {port}) is None
        assert splice_cli.discover_strata_vision("other-model", set()) is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_resolve_strata_vision_explicit_and_probe_off(tmp_path: Path, monkeypatch):
    pack = _make_fake_strata(tmp_path)
    args = SimpleNamespace(model=str(pack), strata_vision_url="http://127.0.0.1:9/")
    assert splice_cli.resolve_strata_vision(args, 18092, 18093) == "http://127.0.0.1:9"
    args.strata_vision_url = ""
    monkeypatch.setenv("LS_STRATA_VISION_PROBE", "0")
    assert splice_cli.resolve_strata_vision(args, 18092, 18093) == ""
    monkeypatch.delenv("LS_STRATA_VISION_PROBE")


def test_resolve_strata_vision_auto_wires_running_server(tmp_path: Path, monkeypatch):
    pack = _make_fake_strata(tmp_path)
    srv = _serve_v1_models("Qwen4-35B-A3B-Compact")
    port = srv.server_address[1]
    try:
        monkeypatch.setattr(splice_cli, "_vision_candidate_ports",
                            lambda exclude: [port] if port not in exclude else [])
        args = SimpleNamespace(model=str(pack), strata_vision_url="")
        assert splice_cli.resolve_strata_vision(args, 18092, None) == \
            f"http://127.0.0.1:{port}"
    finally:
        srv.shutdown()
        srv.server_close()


def _serve_recording(status: int = 200, payload: bytes = b"", location: str = ""):
    """A loopback server that records every request line and answers each the same way."""
    import http.server
    seen: list[str] = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            self.send_response(status)
            if location:
                self.send_header("Location", location)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


def test_vision_discovery_ignores_an_environment_proxy(monkeypatch):
    """With http_proxy set and no no_proxy, the probe still goes straight to the listener: the
    proxy sees nothing and its answer is never credited to the port."""
    vision = _serve_v1_models("pack-a")
    proxy, proxied = _serve_recording(
        payload=json.dumps({"data": [{"id": "pack-a"}, {"id": "pack-b"}]}).encode())
    port = vision.server_address[1]
    try:
        for name in ("http_proxy", "HTTP_PROXY"):
            monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.server_address[1]}")
        for name in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(splice_cli, "_vision_candidate_ports", lambda exclude: [port])
        assert splice_cli._v1_model_ids(port, 2.0) == ["pack-a"]
        assert splice_cli.discover_strata_vision("pack-b", set(), timeout=2.0) is None
        assert splice_cli.discover_strata_vision("pack-a", set(), timeout=2.0) == f"http://127.0.0.1:{port}"
        assert proxied == []
    finally:
        for srv in (vision, proxy):
            srv.shutdown()
            srv.server_close()


def test_vision_discovery_does_not_follow_a_redirect(monkeypatch):
    """A listener that redirects to another (excluded) port must not be credited with that
    port's ids, and the other port must not be reached."""
    target, reached = _serve_recording(payload=json.dumps({"data": [{"id": "pack-a"}]}).encode())
    target_port = target.server_address[1]
    hop, _ = _serve_recording(status=302, location=f"http://127.0.0.1:{target_port}/v1/models")
    hop_port = hop.server_address[1]
    try:
        monkeypatch.setattr(splice_cli, "_vision_candidate_ports",
                            lambda exclude: [p for p in (hop_port, target_port) if p not in exclude])
        assert splice_cli._v1_model_ids(hop_port, 2.0) == []
        assert splice_cli.discover_strata_vision("pack-a", {target_port}, timeout=2.0) is None
        assert reached == []
    finally:
        for srv in (target, hop):
            srv.shutdown()
            srv.server_close()


_MAC_NETSTAT = (
    "Active Internet connections (including servers)\n"
    "Proto Recv-Q Send-Q  Local Address          Foreign Address        (state)\n"
    "tcp4       0      0  127.0.0.1.19200        *.*                    LISTEN\n"
    "tcp46      0      0  *.7000                 *.*                    LISTEN\n")
_MAC_LSOF = (
    "COMMAND   PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME\n"
    "vision  4242 josh    5u  IPv4 0x1234      0t0  TCP 127.0.0.1:19200 (LISTEN)\n")
_WIN_NETSTAT = (
    "  Proto  Local Address          Foreign Address        State           PID\n"
    "  TCP    127.0.0.1:19200        0.0.0.0:0              LISTENING       4242\n")


@pytest.mark.parametrize(("platform", "outputs", "expected", "first"), [
    ("darwin", {"netstat": _MAC_NETSTAT, "lsof": _MAC_LSOF}, {19200}, "lsof"),
    ("win32", {"netstat": _WIN_NETSTAT, "lsof": ""}, {19200}, "netstat"),
    ("win32", {"netstat": "", "lsof": _MAC_LSOF}, {19200}, "netstat"),  # netstat found nothing: lsof
], ids=["macos-both-tools", "windows", "fallback"])
def test_tool_listen_ports_reads_each_platforms_tool(monkeypatch, platform, outputs, expected, first):
    calls: list[str] = []

    def run(argv, **kw):
        name = Path(argv[0]).name
        calls.append(name)
        return SimpleNamespace(stdout=outputs[name], returncode=0)

    monkeypatch.setattr(splice_cli.sys, "platform", platform)
    monkeypatch.setattr(splice_cli.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(splice_cli.subprocess, "run", run)
    assert splice_cli._tool_listen_ports() == expected
    assert calls[0] == first


def _compile_native_for_test(tmp_path: Path, src_name: str, out_name: str) -> Path:
    native_dir = LS_ROOT / "native"
    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cxx or not cc:
        pytest.skip("C/C++ compiler unavailable")
    lsp1_o = tmp_path / "lsp1.o"
    subprocess.run(
        [cc, "-O2", "-std=c99", "-fPIC", "-I", str(native_dir), "-c", str(native_dir / "lsp1.c"), "-o", str(lsp1_o)],
        check=True,
    )
    out_bin = tmp_path / out_name
    subprocess.run(
        [cxx, "-O2", "-std=c++17", "-I", str(native_dir), str(native_dir / src_name), str(lsp1_o), "-lpthread", "-o", str(out_bin)],
        check=True,
    )
    return out_bin


def test_probe_engines_rejects_actual_sdk_free_strata_q4_binary(tmp_path: Path, monkeypatch):
    """Discovery with the actual SDK-free ls-worker-strata-q4 binary must report
    spawnable=False and verify=False and refuse routing .strata packs."""
    sdk_free_bin = _compile_native_for_test(tmp_path, "ls_worker_strata_q4.cpp", "ls-worker-strata-q4")

    caps = subprocess.run([str(sdk_free_bin), "--capabilities"], capture_output=True, text=True, check=True)
    assert "engine_bind=none (protocol-only build)" in caps.stdout
    assert "cap=verify stub" in caps.stdout

    # Starting the SDK-free binary without --capabilities exits 1.
    run_rc = subprocess.run([str(sdk_free_bin), "--model", "dummy.strata"], capture_output=True, text=True)
    assert run_rc.returncode == 1

    # Point discovery at the actual SDK-free binary: must not be spawnable or verify-capable.
    monkeypatch.setenv("LS_STRATA_Q4_BIN", str(sdk_free_bin))
    probed = auto_router.probe_engines()
    assert probed["strata-q4"]["spawnable"] is False
    assert probed["strata-q4"]["verify"] is False

    pack = _make_fake_strata(tmp_path)
    prof = auto_router.profile_model(str(pack))
    route = auto_router.decide(prof, probed)
    assert route.engine == ""

    # Missing binary also reports spawnable=False and verify=False.
    monkeypatch.setenv("LS_STRATA_Q4_BIN", str(tmp_path / "does-not-exist"))
    probed_missing = auto_router.probe_engines()
    assert probed_missing["strata-q4"]["spawnable"] is False
    assert probed_missing["strata-q4"]["verify"] is False

    # A linked binary whose manifest advertises engine_bind=linked and cap=verify supported
    # is discovered as spawnable=True, verify=True and routes .strata packs.
    linked_bin = tmp_path / "ls-worker-strata-q4-linked"
    linked_bin.write_text(
        "#!/bin/sh\n"
        "echo 'engine=strata'\n"
        "echo 'engine_bind=linked (q4lite)'\n"
        "echo 'cap=verify supported (DFlash2 tree verify widths 2..8)'\n",
        encoding="utf-8",
    )
    linked_bin.chmod(0o755)
    monkeypatch.setenv("LS_STRATA_Q4_BIN", str(linked_bin))
    probed_linked = auto_router.probe_engines()
    assert probed_linked["strata-q4"]["spawnable"] is True
    assert probed_linked["strata-q4"]["verify"] is True
    route_linked = auto_router.decide(prof, probed_linked)
    assert route_linked.engine == "strata-q4"
    assert route_linked.verify is True


@pytest.mark.parametrize("name", [
    "test_q4_rejection", "test_q4_prefix", "test_q4_tiered_images", "test_q4_snapshot_disk",
])
def test_strata_q4_decode_algorithms(tmp_path: Path, name: str):
    binary = _compile_native_for_test(tmp_path, f"{name}.cpp", name)
    subprocess.run([str(binary)], check=True, timeout=30)


def test_strata_q4_worker_send_logits_and_managed_protocol(tmp_path: Path):
    """Compile and run the ls_strata_q4_loop.h protocol suite (managed rounds +
    SEND_LOGITS [1,1,V] fp16 with padded vocab truncation + RESET recovery)."""
    test_bin = _compile_native_for_test(tmp_path, "test_strata_q4_worker.cpp", "test_strata_q4_worker")
    res = subprocess.run([str(test_bin)], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "all tests passed" in res.stdout
