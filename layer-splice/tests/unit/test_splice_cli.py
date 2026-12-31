"""splice-door serve launcher: command assembly + supervision semantics."""
import argparse
import contextlib
import io
import json
import os
import shlex
import subprocess
import shutil
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from layersplice import splice_cli, auto_router


def _route(mode="monolith", engine="llamacpp", spec_k=0, drafter="", verify=True):
    r = auto_router.Route(mode=mode)
    r.mode = mode
    r.engine = engine
    r.verify = verify
    r.spec_k = spec_k
    r.serve = {"in": "drv2a", "out": "b2drv", "spec_k": spec_k,
               "drafter": drafter}
    return r


def _args(**kw):
    d = dict(model="/models/qwen.gguf", port=8080, session="s0",
             draft="", models_root="", budget_gb=0.0, n_ctx=8192,
             spec_k=0, metacontroller="on", meta_weights="", hot_experts=0,
             meta_trace="", component_profile="", mc_state="", alt_target="", timeout=300,
             respawn_wait=30, ready_wait=120, tokenizer_url="",
             tier2_shm="", tier2_pkg="", tier2_backend="auto",
             no_tokenizer=False, dry_run=True)
    d.update(kw)
    return argparse.Namespace(**d)


def _plan(session="s0"):
    return {"session": session,
            "channels": [{"name": "drv2a", "dtype": "u32",
                          "shape": [1, 8192]},
                         {"name": "b2drv", "dtype": "u32",
                          "shape": [1, 1, 151936]}],
            "stages": [{"argv": ["/bin/worker", "--model", "m",
                                 "--session", session, "--ready-file",
                                 "/tmp/w0.ready"],
                        "env": {}, "ready_file": "/tmp/w0.ready"}]}


class NativeFloor(unittest.TestCase):
    def test_only_strict_same_output_win_keeps_splice(self):
        native = {"us_per_token": 100, "ids": [1, 2], "holdout_us": 12800,
                  "samples": [{"text": "abc", "tokens": 2, "elapsed_us": 200}]}
        faster = {"us_per_token": 90, "ids": [1, 2], "holdout_us": 11520,
                  "samples": [{"text": "abc", "tokens": 2, "elapsed_us": 180}]}
        self.assertTrue(splice_cli.splice_wins(native, faster))
        self.assertFalse(splice_cli.splice_wins(native, native))
        self.assertFalse(splice_cli.splice_wins(faster, native))
        self.assertFalse(splice_cli.splice_wins(native, None))
        faster["samples"][0]["text"] = "xyz"
        self.assertFalse(splice_cli.splice_wins(native, faster))

    def test_same_text_with_different_or_absent_token_proof_is_not_a_win(self):
        def arm(cost, ids):
            return {"us_per_token": cost, "ids": ids,
                    "samples": [{"text": "abc", "tokens": 2, "elapsed_us": cost * 2}]}
        ref = arm(100, [1, 2])
        self.assertFalse(splice_cli.splice_wins(ref, arm(90, [3, 4])))
        self.assertFalse(splice_cli.splice_wins(ref, arm(90, None)))
        self.assertFalse(splice_cli.splice_wins(arm(100, None), arm(90, None)))

    def test_faster_short_requests_cannot_hide_slower_long_decode(self):
        def arm(cost, long_us):
            return {"us_per_token": cost, "ids": list(range(128)), "holdout_us": long_us,
                    "samples": [{"text": "same", "tokens": 16, "elapsed_us": 16 * cost}]}
        self.assertFalse(splice_cli.splice_wins(arm(100, 10000), arm(90, 12000)))
        self.assertFalse(splice_cli.splice_wins(arm(100, 10000), arm(90, 10000)))
        self.assertTrue(splice_cli.splice_wins(arm(100, 10000), arm(90, 9000)))

    def test_fast_median_cannot_hide_slower_total(self):
        def profile(costs):
            return {"us_per_token": sorted(costs)[1], "ids": [7], "holdout_us": min(costs),
                    "samples": [{"text": "a", "tokens": 1, "elapsed_us": cost} for cost in costs]}
        self.assertFalse(splice_cli.splice_wins(profile([100] * 3), profile([80, 80, 150])))
        self.assertFalse(splice_cli.splice_wins(profile([100] * 3), profile([80, 80, 140])))
        self.assertFalse(splice_cli.splice_wins(profile([100] * 3), profile([50, 100, 100])))

    def test_fastest_successful_native_gets_the_public_port_without_a_proxy(self):
        commands = [["one"], ["broken"], ["fast"]]
        with mock.patch.object(splice_cli, "Children") as children, \
             mock.patch.object(splice_cli, "http_ok", return_value=True), \
             mock.patch.object(splice_cli, "profile_http", side_effect=[
                 {"us_per_token": 33}, TimeoutError(), {"us_per_token": 19}]), \
             mock.patch.object(os, "execvpe") as execute:
            children.return_value.spawn.return_value.poll.return_value = None
            cost, cmd = splice_cli.fastest_native("core", commands, 10)
            self.assertEqual(cost["us_per_token"], 19)
            self.assertEqual(children.return_value.stop_all.call_count, 3)
            splice_cli.exec_native(cmd, 8123)
            self.assertEqual(execute.call_args.args[:2], ("fast", ["fast", "--port", "8123"]))
            # The trial and the served process both skip llama.cpp's fit: --n-gpu-layers is already sized,
            # so all it could do is warn "n_gpu_layers already set by user".
            self.assertEqual(execute.call_args.args[2]["LLAMA_ARG_FIT"], "off")
            self.assertEqual(execute.call_args.args[2]["PATH"], os.environ["PATH"])
            for spawned in children.return_value.spawn.call_args_list:
                self.assertEqual(spawned.args[2], {"LLAMA_ARG_FIT": "off"})

    def test_native_spec_cannot_win_without_a_matching_plain_control(self):
        base = ['server']
        commands = [base, [*base, '--spec-type', 'ngram-simple']]
        def sample(ids, us):
            return {'ids': ids, 'us_per_token': us, 'holdout_us': us * 128,
                    'samples': [{'text': 'same', 'tokens': 1, 'elapsed_us': us}]}
        with mock.patch.object(splice_cli, 'Children') as children, \
             mock.patch.object(splice_cli, 'http_ok', return_value=True), \
             mock.patch.object(splice_cli, 'profile_http') as probe:
            children.return_value.spawn.return_value.poll.return_value = None
            for ids, expected in (([1], commands[1]), ([2], base), (None, base)):
                probe.side_effect = [sample([1], 100), sample(ids, 80)]
                self.assertEqual(splice_cli.fastest_native('core', commands, 10)[1], expected)
            probe.side_effect = [TimeoutError(), sample([1], 80)]
            self.assertIsNone(splice_cli.fastest_native('core', commands, 10))

    def test_replayed_ids_must_describe_native_public_response(self):
        def reply(data):
            return io.StringIO(json.dumps(data))
        for text, ok in (("different", False), ("real", True)):
            with mock.patch.object(splice_cli.urllib.request, "urlopen", side_effect=[
                reply({"choices": [{"text": "warm"}]}),
                reply({"choices": [{"text": "real"}], "usage": {"completion_tokens": 128}}),
                reply({"tokens": list(range(128)), "content": text}),
            ]):
                result = splice_cli.parity_ids(8123, 2, native=True)
                self.assertEqual(result is not None, ok)

    def test_bad_holdout_never_qualifies_for_handoff_comparison(self):
        for ids in (None, [1] * 128, list(range(127)), list(range(127)) + [True]):
            body = json.dumps({"choices": [{"text": "a", "token_ids": ids}]})
            with mock.patch.object(splice_cli.urllib.request, "urlopen",
                                   side_effect=lambda *a, **k: io.StringIO(body)):
                self.assertIsNone(splice_cli.parity_ids(8123, 2, native=False))
        with mock.patch.object(splice_cli.urllib.request, "urlopen",
                               side_effect=lambda *a, **k: io.StringIO('{"choices": []}')):
            self.assertIsNone(splice_cli.parity_ids(8123, 2, native=False))

    def test_tokenizer_avoids_bound_non_listener_and_port_overflow(self):
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            busy = reserved.getsockname()[1]
            self.assertFalse(splice_cli.port_free(busy))
            for door in (busy - 1, 65535):
                port = splice_cli.tokenizer_port(door)
                self.assertNotIn(port, (busy, door))
                with socket.socket() as listener:
                    listener.bind(("127.0.0.1", port))

    def test_serve_port_must_be_a_real_bind_port(self):
        self.assertEqual(splice_cli._port("8080"), 8080)
        self.assertEqual(splice_cli._port("65535"), 65535)
        for bad in ("0", "-1", "65536", "99999", "abc", "80.5"):
            with self.assertRaises(argparse.ArgumentTypeError):
                splice_cli._port(bad)
        for bad in ("0", "65536", "abc"):
            with contextlib.redirect_stderr(io.StringIO()), \
                 self.assertRaises(SystemExit) as exit_info:
                splice_cli.main(["serve", "--model", "/x.gguf", "--port", bad])
            self.assertEqual(exit_info.exception.code, 2)

    def _closed_server_port(self, reuse):
        """A port whose listener accepted one connection, closed it first
        (server-side TIME_WAIT on the port), then closed itself — with or
        without SO_REUSEADDR on that listener."""
        listener = socket.socket()
        if reuse:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        client = socket.create_connection(("127.0.0.1", port))
        conn, _ = listener.accept()
        conn.close()  # the closer keeps the TIME_WAIT on this port
        client.close()
        listener.close()
        return port

    def test_port_free_rebinds_over_a_reuse_listener_timewait(self):
        # ls-tokenizer binds with SO_REUSEADDR so a restart never sits out
        # its own connections' ~60s TIME_WAIT — the contract port_free's
        # "already serving" check relies on between probe and launch.
        port = self._closed_server_port(reuse=True)
        self.assertTrue(splice_cli.port_free(port))

    @unittest.skipUnless(sys.platform == "linux",
                         "tw_reuse propagation is Linux socket semantics")
    def test_port_free_refuses_a_plain_listener_timewait(self):
        # Without SO_REUSEADDR on the closed listener, the TIME_WAIT it left
        # keeps the port refusing binds — the exact self-collision a restart
        # would hit.
        port = self._closed_server_port(reuse=False)
        self.assertFalse(splice_cli.port_free(port))

    def test_failed_tokenizer_does_not_expose_a_broken_text_api(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(splice_cli, "Children") as kids, \
             mock.patch.object(splice_cli, "port_free", return_value=True), \
             mock.patch.object(splice_cli, "http_ok", return_value=False):
            plan = dict(session=Path(tmp).name, stages=[])
            rc = splice_cli.run_plan(_args(), None, _route(), plan, ["core"], {},
                                     8123, "tok", "ls-tokenizer")
            self.assertEqual(rc, 1)
            self.assertEqual([c.args[0] for c in kids.return_value.spawn.call_args_list], ["tokenizer"])
            kids.return_value.stop_all.assert_called_once()

    def test_native_plan_is_local_and_does_not_override_explicit_door_contracts(self):
        with mock.patch.object(splice_cli, "find_llama_server", return_value="/path with space/llama-server"):
            cmds = splice_cli.native_commands(_args())
            cmd = cmds[0]
            self.assertIn("/path with space/llama-server", cmd)
            self.assertIn("127.0.0.1", cmd)
            self.assertIn("/models/qwen.gguf", cmd)
            for arm in cmds:
                self.assertIn("--n-gpu-layers", arm)
                self.assertEqual(arm[arm.index("--n-gpu-layers") + 1], "99")
            cpu_cmd = splice_cli.native_commands(_args(), n_gpu_layers=0)[0]
            self.assertEqual(cpu_cmd[cpu_cmd.index("--n-gpu-layers") + 1], "0")
            deep_cmd = splice_cli.native_commands(_args(), n_gpu_layers=129)[0]
            self.assertEqual(deep_cmd[deep_cmd.index("--n-gpu-layers") + 1], "129")
            for flags in (dict(no_tokenizer=True), dict(tokenizer_url="http://localhost:1"),
                          dict(splice_only=True), dict(metacontroller="shadow")):
                self.assertFalse(splice_cli.native_commands(_args(**flags)))

    def test_serve_passes_full_gpu_offload_to_native_candidates(self):
        p = auto_router.ModelProfile(
            "/models/qwen3-14b.gguf", "gguf", arch="qwen3",
            n_layers=40, hidden=5120, vocab=151936, params_total=14.8, params_active=14.8,
        )
        with mock.patch.object(splice_cli, "find_splice_core", return_value="core"), \
             mock.patch.object(splice_cli.auto_router, "profile_model", return_value=p), \
             mock.patch.object(splice_cli.auto_router, "probe_engines", return_value={}), \
             mock.patch.object(splice_cli.auto_router, "discover_draft", return_value=""), \
             mock.patch.object(splice_cli.auto_router, "decide", return_value=_route(engine="llamacpp")), \
             mock.patch.object(splice_cli.auto_router, "emit_plan",
                               return_value={"session": "s1", "stages": []}), \
             mock.patch.object(splice_cli, "find_llama_server", return_value="/bin/llama-server"), \
             mock.patch.object(splice_cli.shutil, "which", return_value=None), \
             mock.patch.object(splice_cli, "find_tokenizer", return_value=(None, None)), \
             mock.patch.object(splice_cli, "build_door_cmd", return_value=["core", "serve"]), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
            rc = splice_cli.serve(_args(model="/models/qwen3-14b.gguf", dry_run=True))
        self.assertEqual(rc, 0)
        doc = json.loads(stdout.getvalue())
        self.assertTrue(doc["native_candidates"])
        for arm in doc["native_candidates"]:
            self.assertIn("--n-gpu-layers", arm)
            self.assertEqual(arm[arm.index("--n-gpu-layers") + 1], "99")

    def test_serve_respects_cpu_route_and_deep_models_for_native_ngl(self):
        deep = auto_router.ModelProfile(
            "/models/deep.gguf", "gguf", arch="llama",
            n_layers=128, hidden=8192, vocab=128256, params_total=120.0, params_active=120.0,
        )
        for engine, expected_ngl in (("llamacpp", "129"), ("llamacpp-cpu", "0")):
            with mock.patch.object(splice_cli, "find_splice_core", return_value="core"), \
                 mock.patch.object(splice_cli.auto_router, "profile_model", return_value=deep), \
                 mock.patch.object(splice_cli.auto_router, "probe_engines", return_value={}), \
                 mock.patch.object(splice_cli.auto_router, "discover_draft", return_value=""), \
                 mock.patch.object(splice_cli.auto_router, "decide", return_value=_route(engine=engine)), \
                 mock.patch.object(splice_cli.auto_router, "emit_plan",
                                   return_value={"session": "s2", "stages": []}), \
                 mock.patch.object(splice_cli, "find_llama_server", return_value="/bin/llama-server"), \
                 mock.patch.object(splice_cli.shutil, "which", return_value=None), \
                 mock.patch.object(splice_cli, "find_tokenizer", return_value=(None, None)), \
                 mock.patch.object(splice_cli, "build_door_cmd", return_value=["core", "serve"]), \
                 mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
                rc = splice_cli.serve(_args(model="/models/deep.gguf", dry_run=True))
            self.assertEqual(rc, 0)
            doc = json.loads(stdout.getvalue())
            self.assertEqual(
                doc["native_candidates"][0][doc["native_candidates"][0].index("--n-gpu-layers") + 1],
                expected_ngl,
            )

    def test_emit_plan_bumps_ngl_for_100_plus_layer_models_only_on_gpu(self):
        deep = auto_router.ModelProfile(
            "/models/deep.gguf", "gguf", arch="llama",
            n_layers=128, hidden=8192, vocab=128256, params_total=120.0, params_active=120.0,
        )
        gpu_plan = auto_router.emit_plan(deep, _route(engine="llamacpp"), "s3", 2048)
        gpu_argv = gpu_plan["stages"][0]["argv"]
        self.assertEqual(gpu_argv[gpu_argv.index("--n-gpu-layers") + 1], "129")
        cpu_plan = auto_router.emit_plan(deep, _route(engine="llamacpp-cpu"), "s4", 2048)
        cpu_argv = cpu_plan["stages"][0]["argv"]
        self.assertEqual(cpu_argv[cpu_argv.index("--n-gpu-layers") + 1], "0")

    def test_dflash2_draft_discovery(self):
        from test_auto_router import _mk_gguf

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"LS_DFLASH2_DRAFT": ""}):
            model = Path(tmp, "qwen.gguf")
            _mk_gguf(model, arch="qwen4exp", n_layers=40)
            draft = Path(tmp, "explicit.gguf")
            for path in (Path(tmp, "dflash2-gufo-Q4_K_M.gguf"), Path(tmp, "dflash2-Q8_0.gguf"), draft):
                _mk_gguf(path, arch="dflash", n_layers=5, extra=[("dflash.target_layers", 4, [0, 30])])
            found = splice_cli.find_dflash2_draft(str(model), [])
            self.assertTrue(found.endswith("dflash2-Q8_0.gguf"))
            empty = Path(tmp, "empty", "qwen.gguf")
            empty.parent.mkdir()
            _mk_gguf(empty, arch="qwen4exp", n_layers=40)
            self.assertEqual(splice_cli.find_dflash2_draft(str(empty), []), "")
            with mock.patch.dict(os.environ, {"LS_DFLASH2_DRAFT": str(draft)}):
                self.assertEqual(splice_cli.find_dflash2_draft(str(model), []), str(draft))
            with mock.patch.dict(os.environ, {"LS_DFLASH2_DRAFT": "/nonexistent/x.gguf"}):
                self.assertEqual(splice_cli.find_dflash2_draft(str(model), []), "")

    def test_dflash2_native_candidate(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(splice_cli, "find_llama_server", return_value="/srv/llama-server"), \
             mock.patch.object(splice_cli.shutil, "which", return_value=None):
            model = Path(tmp, "qwen.gguf")
            model.touch()
            d2 = Path(tmp, "dflash2-Q8_0.gguf")
            d2.touch()
            cmds = splice_cli.native_commands(_args(model=str(model)), candidates=[("draft-dflash2", str(d2))])
            arms = [c for c in cmds if "draft-dflash2" in c]
            self.assertEqual(len(arms), 1)
            self.assertIn("--model-draft", arms[0])
            self.assertIn(str(d2), arms[0])
            self.assertIn("--spec-draft-n-max", arms[0])
            self.assertEqual(len([c for c in cmds if "draft-simple" in c]), 0)

    def test_dspark_native_candidate_drafts_its_trained_block(self):
        from test_auto_router import _mk_gguf

        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(splice_cli, "find_llama_server", return_value="/srv/llama-server"), \
             mock.patch.object(splice_cli.shutil, "which", return_value=None):
            model = Path(tmp, "qwen.gguf")
            model.touch()
            drafter = Path(tmp, "dspark.gguf")
            _mk_gguf(drafter, arch="dflash", n_layers=5, extra=[("dflash.block_size", 4, 7)])
            cmds = splice_cli.native_commands(_args(model=str(model)), candidates=[("draft-dspark", str(drafter))])
            (arm,) = [c for c in cmds if "draft-dspark" in c]
            self.assertEqual(arm[arm.index("--spec-draft-n-max") + 1], "7")

    def test_dflash2_probe_never_sets_verify_env(self):
        # agent on #97: pre-setting LS_Q4_SPLIT_VERIFY in fastest_native leaked
        # split VERIFY onto a plain winner when a non-dflash2 arm won. The
        # worker defaults it on when a drafter flag is attached (#94), so the
        # probe leaves the env untouched either way.
        commands = [["srv"], ["srv", "--spec-type", "draft-dflash2",
                               "--model-draft", "d.gguf"]]
        with mock.patch.dict(os.environ):
            os.environ.pop("LS_Q4_SPLIT_VERIFY", None)
            with mock.patch.object(splice_cli, "Children") as children, \
                 mock.patch.object(splice_cli, "http_ok", return_value=True), \
                 mock.patch.object(splice_cli, "profile_http", side_effect=TimeoutError):
                children.return_value.spawn.return_value.poll.return_value = None
                splice_cli.fastest_native("core", commands, 10)
            self.assertIsNone(os.environ.get("LS_Q4_SPLIT_VERIFY"))
        with mock.patch.dict(os.environ, {"LS_Q4_SPLIT_VERIFY": "0"}):
            with mock.patch.object(splice_cli, "Children"), \
                 mock.patch.object(splice_cli, "http_ok", return_value=True), \
                 mock.patch.object(splice_cli, "profile_http", side_effect=TimeoutError):
                splice_cli.fastest_native("core", commands, 10)
            self.assertEqual(os.environ["LS_Q4_SPLIT_VERIFY"], "0")


class ChansSpec(unittest.TestCase):
    def test_spec(self):
        self.assertEqual(splice_cli.chans_spec(_plan()),
                         "drv2a:u32:1x8192;b2drv:u32:1x1x151936")


class DoorCmd(unittest.TestCase):
    def test_respawn_preserves_model_path(self):
        plan = _plan()
        argv = plan["stages"][0]["argv"]
        argv[2] = "/model dir/qwen's model.gguf"
        cmd = splice_cli.build_door_cmd("/bin/splice-core", plan, _route(), _args(), None)
        self.assertEqual(shlex.split(cmd[cmd.index("--worker-cmd") + 1]), argv)

    def test_format_worker_cmd_matches_platform_dialect(self):
        posix_argv = ["/bin/worker", "/tmp/a\\b", "/model dir/qwen's model.gguf"]
        posix_str = splice_cli.format_worker_cmd(posix_argv, platform="linux")
        self.assertEqual(shlex.split(posix_str), posix_argv)

        win_argv = [
            "C:\\Program Files\\Python\\python.exe",
            "--dir",
            "C:\\Temp\\",
            "--model",
            "C:\\O'Brien\\foo.gguf",
            "--chan-in",
            "drv2a",
        ]
        win_str = splice_cli.format_worker_cmd(win_argv, platform="win32")
        self.assertEqual(win_str, subprocess.list2cmdline(win_argv))
        self.assertIn("C:\\Temp\\ --model", win_str)
        self.assertIn("C:\\O'Brien\\foo.gguf", win_str)

    def test_single_kv_head_and_nonzero_u64_descriptor_boundary(self):
        p = auto_router.ModelProfile("gemma.gguf", "gguf", arch="gemma3",
                                     n_layers=26, n_kv=1, head_dim=256,
                                     head_dim_v=256, rope_theta=1e6)
        # The spec hash is computed in-process now (parity with xkv.swapgate
        # is pinned by test_alternate_gguf_families's 0x68887bb7c9754469
        # golden); mock the digest source to exercise the u64 range guard.
        with mock.patch.object(splice_cli, "_xkv_spec_hash") as hashed:
            for value in (0, 2**64):
                hashed.return_value = hex(value)
                with self.assertRaises(ValueError):
                    splice_cli.alternate_env(p, _route(), True)
            hashed.return_value = "0x1"
            env = splice_cli.alternate_env(p, _route(), True)
            self.assertEqual(env["SPLICE_SPECHASH_ALT"], "0x1")

    def test_monolith_flags(self):
        cmd = splice_cli.build_door_cmd("/bin/splice-core", _plan(),
                                      _route(), _args(), None)
        s = " ".join(cmd)
        self.assertIn("serve", cmd)
        self.assertIn("--chans", cmd)
        self.assertIn("--watchdog", cmd)
        self.assertIn("--intervene", cmd)
        self.assertIn("--metacontroller on", s)
        self.assertIn("--worker-cmd", cmd)
        i = cmd.index("--worker-cmd")
        self.assertIn("--session s0", cmd[i + 1])
        self.assertIn("--ready-file", cmd[i + 1])
        self.assertIn("--listen 127.0.0.1:8080", s)
        self.assertNotIn("--spec-k", cmd)
        self.assertNotIn("--tokenize-url", cmd)

    def test_specsplit_flags(self):
        cmd = splice_cli.build_door_cmd(
            "/bin/splice-core", _plan(),
            _route(mode="specsplit", spec_k=4, drafter="d2w:w2d"),
            _args(), 8081)
        s = " ".join(cmd)
        self.assertIn("--spec-k 4", s)
        self.assertIn("--drafter d2w:w2d", s)
        for ep in ("tokenize", "detokenize", "apply-template"):
            self.assertIn(f"http://127.0.0.1:8081/{ep}", s)

    def test_native_draft_only_for_llama_worker(self):
        route = _route(mode="specsplit", spec_k=4, drafter="d2w:w2d")
        for engine in ("llamacpp-cpu", "llamacpp", "splash", "mlxserve"):
            route.draft_engine = engine
            cmd = splice_cli.build_door_cmd("core", _plan(), route, _args(), None)
            self.assertEqual("--draft-op" in cmd, engine in ("llamacpp", "llamacpp-cpu"))

    def test_explicit_draft_op_once(self):
        route = _route(mode="specsplit", spec_k=4, drafter="d2w:w2d")
        for engine in ("llamacpp-cpu", "custom"):
            route.draft_engine = engine
            cmd = splice_cli.build_door_cmd("core", _plan(), route, _args(draft_op=True), None)
            self.assertEqual(cmd.count("--draft-op"), 1)

    def test_external_tokenizer_url(self):
        cmd = splice_cli.build_door_cmd(
            "/bin/splice-core", _plan(), _route(),
            _args(tokenizer_url="http://192.0.2.2:9000/"), None)
        s = " ".join(cmd)
        self.assertIn("--tokenize-url http://192.0.2.2:9000/tokenize", s)
        # trailing slash stripped
        self.assertNotIn("9000//", s)

    def test_external_tokenizer_never_plans_sidecar(self):
        args = _args(tokenizer_url="http://127.0.0.1:9123")
        with mock.patch.object(splice_cli, "find_splice_core", return_value="/bin/core"), \
             mock.patch.object(splice_cli, "auto_router") as router, \
             mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
            router.profile_model.return_value = argparse.Namespace(
                arch="qwen3", is_moe=False, params_total=1., params_active=1.)
            router.decide.return_value = _route()
            router.emit_plan.return_value = _plan()
            self.assertEqual(splice_cli.serve(args), 0)
            plan = json.loads(stdout.getvalue())
        self.assertIsNone(plan["tokenizer"])
        self.assertIn(args.tokenizer_url + "/tokenize", plan["door"])

    def _serve_dry(self, route, **kw):
        args = _args(**kw)
        err = io.StringIO()
        with mock.patch.object(splice_cli, "find_splice_core", return_value="/bin/core"), \
             mock.patch.object(splice_cli, "auto_router") as router, \
             mock.patch("sys.stdout", new_callable=io.StringIO) as stdout, \
             contextlib.redirect_stderr(err):
            router.profile_model.return_value = argparse.Namespace(
                arch="qwen3", is_moe=False, params_total=1., params_active=1.)
            router.decide.return_value = route
            router.emit_plan.return_value = _plan()
            self.assertEqual(splice_cli.serve(args), 0)
        return json.loads(stdout.getvalue())["door"], err.getvalue()

    def test_door_names_the_engine_it_drives(self):
        door, _ = self._serve_dry(_route(engine="mlx-lm"), model="/models/qwen3")
        self.assertEqual(door[door.index("--engine") + 1], "mlx-lm")
        self.assertEqual(door[door.index("--metacontroller") + 1], "on")

    def test_an_engine_that_cannot_verify_decodes_plain_and_says_so(self):
        """A worker without VERIFY must never be sent drafts: the door runs plain
        (mode=managed-plain, spec_decode_active false) and the launch line says why."""
        door, err = self._serve_dry(_route(engine="phosphene", verify=False),
                                    model="/models/qwen3", metacontroller="online")
        self.assertEqual(door[door.index("--metacontroller") + 1], "off")
        self.assertNotIn("--spec-k", door)
        self.assertNotIn("--meta-weights", door)
        self.assertIn("phosphene", err)
        self.assertIn("not accelerated", err)

    def test_tier2_worker_argv_and_env(self):
        for backend in ("cpu", "hailo-usb"):
            args = _args(tier2_shm="/private/t2.shm", tier2_pkg="/pkg/h13",
                         tier2_backend=backend)
            cmd = splice_cli.tier2_argv(args)
            self.assertEqual(cmd[1:3], ["-m", "tier2_ane.worker"])
            s = " ".join(cmd)
            for flag in ("--shm /private/t2.shm", "--pkg /pkg/h13", f"--backend {backend}"):
                self.assertIn(flag, s)
        self.assertIn("tier2-ane", splice_cli.tier2_env()["PYTHONPATH"])

    def test_tier2_cli_accepts_hailo_usb_backend(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "weights.npz").write_bytes(b"")
            with mock.patch.object(splice_cli, "serve", return_value=0) as mocked_serve:
                rc = splice_cli.main([
                    "serve", "--model", "model.gguf",
                    "--tier2-shm", str(Path(td) / "t2.shm"),
                    "--tier2-pkg", td,
                    "--tier2-backend", "hailo-usb",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(mocked_serve.call_args.args[0].tier2_backend, "hailo-usb")

    def test_tier2_worker_requires_shm_and_package(self):
        self.assertIn("requires --tier2-shm",
                      splice_cli.check_tier2_args(_args(tier2_pkg="/nonexistent")))
        self.assertIn("needs --tier2-pkg",
                      splice_cli.check_tier2_args(_args(tier2_backend="cpu")))
        with tempfile.TemporaryDirectory() as td:
            args = _args(tier2_shm="/private/t2.shm", tier2_pkg=td)
            self.assertIn("tier2_package.json", splice_cli.check_tier2_args(args))
            (Path(td) / "weights.npz").write_bytes(b"")
            self.assertEqual(splice_cli.check_tier2_args(args), "")
            (Path(td) / "tier2_package.json").write_text("{}")
            self.assertEqual(splice_cli.check_tier2_args(args), "")

    def test_tier2_pkg_plans_worker(self):
        args = _args(tier2_shm="/private/t2.shm", tier2_backend="cpu")
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "tier2_package.json").write_text("{}")
            args.tier2_pkg = td
            with mock.patch.object(splice_cli, "find_splice_core", return_value="/bin/core"), \
                 mock.patch.object(splice_cli, "auto_router") as router, \
                 mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
                router.profile_model.return_value = argparse.Namespace(
                    arch="qwen3", is_moe=False, params_total=1., params_active=1.)
                router.decide.return_value = _route()
                router.emit_plan.return_value = _plan()
                self.assertEqual(splice_cli.serve(args), 0)
                plan = json.loads(stdout.getvalue())
            self.assertEqual(plan["tier2"], splice_cli.tier2_argv(args))


class Children(unittest.TestCase):
    # /bin/true and /bin/sleep are Linux paths; macOS ships them under
    # /usr/bin. Resolve once so the spawn tests run on both.
    TRUE = shutil.which("true") or "/bin/true"
    SLEEP = shutil.which("sleep") or "/bin/sleep"
    def test_worker_inherits_host_and_applies_plan_overrides(self):
        kids = splice_cli.Children()
        with mock.patch.dict(os.environ, SPLICE_TEST_PARENT="host", SPLICE_TEST_OVERRIDE="host"):
            proc = kids.spawn("worker", ["/bin/sh", "-c",
                'test "$SPLICE_TEST_PARENT:$SPLICE_TEST_OVERRIDE" = host:plan'],
                env={"SPLICE_TEST_OVERRIDE": "plan"})
            self.assertEqual(proc.wait(timeout=5), 0)

    def test_respawn_dead_and_stop(self):
        kids = splice_cli.Children()
        kids.spawn("fast", [self.TRUE])           # exits immediately
        kids.spawn("slow", [self.SLEEP, "60"])
        deadline = time.monotonic() + 5
        while kids.procs["fast"].poll() is None and \
                time.monotonic() < deadline:
            time.sleep(0.05)
        restarted = kids.respawn_dead()
        self.assertEqual(restarted, ["fast"])
        self.assertIsNone(kids.procs["slow"].poll())
        kids.stop_all()
        for p in kids.procs.values():
            self.assertIsNotNone(p.poll())

    def test_unsupervised_not_respawned(self):
        kids = splice_cli.Children()
        kids.spawn("sidecar", [self.TRUE], supervise=False)
        deadline = time.monotonic() + 5
        while kids.procs["sidecar"].poll() is None and \
                time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(kids.respawn_dead(), [])
        kids.stop_all()


class TokenizerDaemon(unittest.TestCase):
    def test_argv_ls_tokenizer(self):
        self.assertEqual(
            splice_cli.tokenizer_argv("ls-tokenizer", "/x/ls-tokenizer",
                                      "/m/q.gguf", 8081),
            ["/x/ls-tokenizer", "--model", "/m/q.gguf",
             "--port", "8081"])

    def test_argv_llama_server_fallback(self):
        argv = splice_cli.tokenizer_argv("llama-server", "/x/llama-server",
                                         "/m/q.gguf", 8081)
        self.assertEqual(argv[:4], ["/x/llama-server", "-m", "/m/q.gguf",
                                    "--port"])
        self.assertIn("--n-gpu-layers", argv)

    def test_find_prefers_env_bin(self):
        with tempfile.NamedTemporaryFile() as tf:
            with mock.patch.dict(os.environ, {"LS_TOKENIZER_BIN": tf.name}):
                self.assertEqual(splice_cli.find_tokenizer(),
                                 (tf.name, "ls-tokenizer"))

    def test_find_repo_native_binary(self):
        # no env — the in-repo native/ build wins over PATH
        native = splice_cli.LS_ROOT / "native" / "ls-tokenizer"
        if not native.is_file():
            self.skipTest("native/ls-tokenizer not built here")
        # keep the SPECS llamacpp bin dir from beating the repo build:
        # the assertion is about native/ outranking PATH
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LS_TOKENIZER_BIN", None)
            path, kind = splice_cli.find_tokenizer()
        if os.path.dirname(path) != str(native.parent):
            self.skipTest("SPECS llamacpp dir carries its own ls-tokenizer")
        self.assertEqual(kind, "ls-tokenizer")
        self.assertEqual(path, str(native))


class SplmSelection(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        d = Path(self.td.name)
        (d / "manifest.json").write_text(json.dumps({
            "version": 1,
            "policies": [
                {"id": "big", "weights": "big.bin", "min_b": 20.0},
                {"id": "small", "weights": "small.bin", "min_b": 0.0},
            ]}))
        (d / "big.bin").write_bytes(b"SPLM" + b"\x00" * 100)
        (d / "small.bin").write_bytes(b"SPLM" + b"\x00" * 100)
        self._patch = mock.patch.object(splice_cli, "SPLM_DIR", d)
        self._patch.start()

    def tearDown(self):
        self._patch.stop()
        self.td.cleanup()

    def test_scale_selects_nearest_policy(self):
        self.assertEqual(splice_cli.select_bundled_splm(32.0)[1], "big")
        self.assertEqual(splice_cli.select_bundled_splm(20.0)[1], "big")
        self.assertEqual(splice_cli.select_bundled_splm(14.0)[1], "small")
        self.assertEqual(splice_cli.select_bundled_splm(0.6)[1], "small")

    def test_corrupt_blob_skipped(self):
        (Path(self.td.name) / "big.bin").write_bytes(b"JUNK")
        self.assertEqual(splice_cli.select_bundled_splm(32.0)[1], "small")

    def test_string_min_b_row_dropped_not_fatal(self):
        # A quoted floor makes sorted() compare str to float -> TypeError;
        # one malformed row must not kill the valid rows or the fallback.
        (Path(self.td.name) / "manifest.json").write_text(json.dumps({
            "policies": [
                {"id": "big", "weights": "big.bin", "min_b": "20.0"},
                {"id": "small", "weights": "small.bin", "min_b": 0.0},
            ]}))
        self.assertEqual(splice_cli.select_bundled_splm(32.0)[1], "small")

    def test_huge_int_min_b_row_dropped_not_fatal(self):
        # 10**400 parses from JSON as an int but overflows float(); the
        # row must drop out, not kill selection with OverflowError.
        (Path(self.td.name) / "manifest.json").write_text(json.dumps({
            "policies": [
                {"id": "big", "weights": "big.bin", "min_b": 10**400},
                {"id": "small", "weights": "small.bin", "min_b": 0.0},
            ]}))
        self.assertEqual(splice_cli.select_bundled_splm(32.0)[1], "small")

    def test_bool_and_null_min_b_refused(self):
        (Path(self.td.name) / "manifest.json").write_text(json.dumps({
            "policies": [
                {"id": "bad1", "weights": "big.bin", "min_b": True},
                {"id": "bad2", "weights": "big.bin", "min_b": None},
                {"id": "small", "weights": "small.bin", "min_b": 0.0},
            ]}))
        self.assertEqual(splice_cli.select_bundled_splm(32.0)[1], "small")

    def test_policies_not_a_list_falls_back(self):
        d = Path(self.td.name)
        (d / "manifest.json").write_text(json.dumps({"policies": 7}))
        (d / "promoted.bin").write_bytes(b"SPLM" + b"\x00" * 4)
        self.assertEqual(splice_cli.select_bundled_splm(32.0)[1], "promoted")

    def test_manifest_not_an_object_falls_back(self):
        d = Path(self.td.name)
        (d / "manifest.json").write_text(json.dumps([{"min_b": 0.0}]))
        (d / "promoted.bin").write_bytes(b"SPLM" + b"\x00" * 4)
        self.assertEqual(splice_cli.select_bundled_splm(32.0)[1], "promoted")

    def test_non_dict_policy_row_dropped(self):
        (Path(self.td.name) / "manifest.json").write_text(json.dumps({
            "policies": [
                "small",
                {"id": "small", "weights": "small.bin", "min_b": 0.0},
            ]}))
        self.assertEqual(splice_cli.select_bundled_splm(32.0)[1], "small")

    def test_flag_beats_manifest(self):
        a = _args(meta_weights="/tmp/custom.bin")
        self.assertEqual(splice_cli.resolve_meta_weights(a, 32.0),
                         "/tmp/custom.bin")

    def test_env_beats_manifest(self):
        with mock.patch.dict(os.environ,
                             {"SPLM_WEIGHTS": "/tmp/env.bin"}):
            a = _args(model="/nonexistent/qwen.gguf")
            self.assertEqual(splice_cli.resolve_meta_weights(a, 32.0),
                             "/tmp/env.bin")

    def test_model_local_beats_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "m.gguf").write_text("x")
            Path(d, "splm-promoted.bin").write_bytes(b"SPLM")
            a = _args(model=str(Path(d, "m.gguf")))
            self.assertEqual(splice_cli.resolve_meta_weights(a, 32.0),
                             str(Path(d, "splm-promoted.bin")))

    def test_heuristic_is_default_no_bundled_autoload(self):
        # Interim default (kill-shot #3A live ABBA): bundled SPLM is
        # opt-in; --metacontroller on without weights runs the heuristic.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LS_SPLM_BUNDLED", None)
            a = _args(model="/nonexistent/qwen.gguf")
            self.assertEqual(splice_cli.resolve_meta_weights(a, 32.0), "")

    def test_bundled_opt_in_via_env(self):
        with mock.patch.dict(os.environ, {"LS_SPLM_BUNDLED": "1"}):
            a = _args(model="/nonexistent/qwen.gguf")
            self.assertEqual(
                splice_cli.resolve_meta_weights(a, 32.0),
                str(Path(self.td.name) / "big.bin"))


class SessionSafety(unittest.TestCase):
    def test_run_plan_refuses_a_traversal_session(self):
        for session in ("../victim", "a/b", "/abs", "..", ".", "a..b", ""):
            with self.subTest(session=session):
                plan = _plan(session=session)
                rc = splice_cli.run_plan(_args(), None, _route(), plan, ["core"], {},
                                         0, "", "")
                self.assertEqual(rc, 2)

    def test_run_plan_accepts_a_plain_session(self):
        for session in ("s0", "splice123", "a.b-c_d"):
            with self.subTest(session=session):
                self.assertTrue(splice_cli._valid_session(session))

    def test_spawn_refuses_a_symlinked_log_path(self):
        # a predictable /tmp/splice-<session>-*.log must not clobber through a
        # pre-planted symlink (S1 leftover): O_NOFOLLOW makes the open fail.
        with tempfile.TemporaryDirectory() as tmp:
            victim = Path(tmp) / "victim.txt"
            victim.write_text("keep me")
            link = Path(tmp) / "splice-evil.log"
            link.symlink_to(victim)
            kids = splice_cli.Children()
            with self.assertRaises(OSError):
                kids.spawn("x", ["/bin/true"], log=str(link))
            self.assertEqual(victim.read_text(), "keep me")

    def test_run_log_dir_is_private_and_unpredictable(self):
        # child logs must not land on a guessable /tmp/splice-<session>-*.log
        # name: another local user could pre-create it (a hardlink clobbers
        # even with O_NOFOLLOW). mkdtemp gives a fresh 0700 dir per run.
        dirs = [splice_cli._run_log_dir("s0") for _ in range(2)]
        try:
            for d in dirs:
                self.assertTrue(os.path.basename(d).startswith("splice-s0-"))
                self.assertEqual(os.stat(d).st_mode & 0o777, 0o700)
            self.assertNotEqual(dirs[0], dirs[1])
        finally:
            for d in dirs:
                shutil.rmtree(d, ignore_errors=True)


class Discovery(unittest.TestCase):
    def test_find_splice_core_env(self):
        with mock.patch.dict(os.environ, {"SPLICE_CORE_BIN": "/x/sc"}), \
             mock.patch("os.path.isfile", return_value=True):
            self.assertEqual(splice_cli.find_splice_core(), "/x/sc")

    def test_find_llama_server_env(self):
        with mock.patch.dict(os.environ,
                             {"LS_LLAMA_SERVER_BIN": "/x/ls"}), \
             mock.patch("os.path.isfile", return_value=True):
            self.assertEqual(splice_cli.find_llama_server(), "/x/ls")


if __name__ == "__main__":
    unittest.main()


class TestSessionAndSpawnSafety(unittest.TestCase):
    def _serve_mocks(self, session):
        p = mock.Mock(arch="qwen3", is_moe=False, params_total=7.0,
                      params_active=7.0, fmt="hf")
        return [
            mock.patch.object(splice_cli, "find_splice_core",
                              return_value="core"),
            # Session/spawn safety is what these tests exercise, not budgeting.
            # A GPU host's real probe would push a Mock profile into layers_for
            # and TypeError on `Mock <= 0` before serve() reaches the session
            # check, so the probe is pinned to None (budgeting does not apply).
            mock.patch.object(splice_cli.gpu_budget, "probe_vram_bytes",
                              return_value=None),
            mock.patch.object(splice_cli.auto_router, "profile_model",
                              return_value=p),
            mock.patch.object(splice_cli.auto_router, "probe_engines",
                              return_value={}),
            mock.patch.object(splice_cli.auto_router, "discover_draft",
                              return_value=""),
            mock.patch.object(splice_cli.auto_router, "decide",
                              return_value=_route()),
            mock.patch.object(splice_cli, "native_commands",
                              return_value=[]),
            mock.patch.object(splice_cli.auto_router, "emit_plan",
                              return_value={"session": session,
                                            "stages": []}),
            mock.patch.object(splice_cli, "find_tokenizer",
                              return_value=(None, None)),
            mock.patch.object(splice_cli, "build_door_cmd",
                              return_value=["core", "serve"]),
        ]

    def test_session_with_path_parts_is_refused(self):
        for bad in ("../victim", "a/b", "x/../y", ".."):
            args = _args(session=bad)
            with contextlib.ExitStack() as stack:
                for m in self._serve_mocks(bad):
                    stack.enter_context(m)
                self.assertEqual(splice_cli.serve(args), 2, bad)

    def test_clean_session_passes_the_check(self):
        args = _args(session="good-session_1")
        with contextlib.ExitStack() as stack:
            for m in self._serve_mocks("good-session_1"):
                stack.enter_context(m)
            self.assertEqual(splice_cli.serve(args), 0)

    def test_spawn_refuses_a_symlink_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            link = os.path.join(tmp, "kid.log")
            victim = os.path.join(tmp, "victim")
            os.symlink(victim, link)
            with self.assertRaises(OSError):
                splice_cli.Children(5).spawn("kid", ["true"], log=link)
            self.assertFalse(os.path.exists(victim))

    def test_spawn_writes_a_regular_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "kid.log")
            p = splice_cli.Children(5).spawn("kid", ["true"], log=log)
            p.wait()
            self.assertTrue(os.path.isfile(log))
            self.assertFalse(os.path.islink(log))

    @unittest.skipUnless(sys.platform.startswith("linux"),
                         "the shm dir lives under /dev/shm")
    def test_planted_shm_symlink_is_unlinked_not_traversed(self):
        session = f"s0planted-{os.getpid()}"  # another run on this host may be planting its own
        shm = f"/dev/shm/layersplice-{session}"
        target = tempfile.mkdtemp()
        os.symlink(target, shm)
        try:
            with mock.patch.object(splice_cli, "Children") as kids, \
                 mock.patch.object(splice_cli, "banner"), \
                 mock.patch.object(splice_cli, "port_free", return_value=True), \
                 mock.patch.object(splice_cli, "http_ok", return_value=True):
                door = kids.return_value.spawn.return_value
                door.poll.side_effect = [None, 0]
                door.returncode = 0
                plan = dict(session=session, stages=[])
                splice_cli.run_plan(_args(), None, _route(), plan,
                                    ["core"], {}, 0, "", "")
            self.assertFalse(os.path.lexists(shm))
            self.assertTrue(os.path.isdir(target))
        finally:
            if os.path.lexists(shm):
                os.unlink(shm)
            shutil.rmtree(target, ignore_errors=True)
