import argparse
import json
from pathlib import Path

import pytest
import verify_strata_3090 as gate

# -- first_divergence: the "idx 51"/"idx 131" reporting Wiktor's report used --


def test_first_divergence_identical():
    assert gate.first_divergence([1, 2, 3], [1, 2, 3]) is None


def test_first_divergence_mid_sequence():
    a = [10, 11, 12, 13]
    b = [10, 11, 99, 13]
    assert gate.first_divergence(a, b) == 2


def test_first_divergence_prefix():
    assert gate.first_divergence([1, 2], [1, 2, 3]) == 2
    assert gate.first_divergence([1, 2, 3], [1, 2]) == 2


def test_first_divergence_immediate():
    assert gate.first_divergence([9], [8]) == 0


# -- prefill_rows: the worker's `prefill pos=… reused=…` log contract ---------


def test_prefill_rows_parse():
    log = ("noise\nprefill pos=240000 reused=0 ms=83600.0\n"
           "prefill pos=240500 reused=240000 ms=210.5\n")
    assert gate.prefill_rows(log) == [(240000, 0, 83600.0), (240500, 240000, 210.5)]


def test_prefill_rows_empty():
    assert gate.prefill_rows("nothing here") == []


def test_zero_reuse_is_detectable():
    # The Dec-19 miss shape: every expected cache hit logged reused=0.
    rows = gate.prefill_rows("prefill pos=240200 reused=0 ms=73000.0\n")
    assert rows[0][1] == 0


def test_drain_returns_appended_row(tmp_path):
    # The dead-rows_since class: a file object's read() yields only
    # bytes appended since the last read — slicing that return with an
    # absolute mark yields "" forever. The gate drains then parses new bytes.
    f = tmp_path / "stage0.log"
    f.write_text("prefill pos=1 reused=0 ms=1.0\n")
    h = f.open()
    h.read()  # drain existing content, like the pre-request drain
    with f.open("a") as w:
        w.write("prefill pos=240000 reused=239000 ms=2.0\n")
    rows = gate.prefill_rows(h.read())
    assert rows == [(240000, 239000, 2.0)]
    h.close()


# -- fnv64_strata: the cross-binary hash formula -------------------------------


def test_fnv64_known_vector():
    # FNV-1a 64 over a single token id 0: h ^= 0 then h *= prime.
    h = (1469598103934665603 * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    assert gate.fnv64_strata([0]) == f"{h:016x}"


def test_fnv64_distinct_sequences():
    assert gate.fnv64_strata([1, 2, 3]) != gate.fnv64_strata([1, 2, 4])


# -- clean_env: no opt-in env may leak into the proof --------------------------


def test_clean_env_strips_opt_in(monkeypatch):
    overrides = (*gate.OPT_IN_VARS, "STRATA_NV_Q4", "STRATA_BW_Q4", "STRATA_BW_Q4_FAST",
                 "STRATA_NV_Q4_FAST", "STRATA_NV_Q4_EXACT", "STRATA_BW_Q4_WIN_TC_EXACT")
    for k in overrides:
        monkeypatch.setenv(k, "1")
    env = gate.clean_env()
    for k in overrides:
        assert k not in env
    assert "PATH" in env


# -- short-panel artifacts and watchdog probe --


def test_managed_uses_the_same_binaries_and_tokenizer_as_plain(tmp_path, monkeypatch):
    paths = {"SPLICE_CORE_BIN": "core", "LS_STRATA_Q4_BIN": "worker", "LS_STRATA_TOKENIZER": "tokenizer"}
    for key in paths:
        monkeypatch.setenv(key, "stale")
    args = argparse.Namespace(out=tmp_path, splice_bin="splice", port=8181, model="m",
                              splice_core=Path("core"), worker_bin=Path("worker"), tokenizer=Path("tokenizer"))
    monkeypatch.setattr(gate.subprocess, "Popen", lambda cmd, **kw: kw["env"])
    (env,), _ = gate.start_managed(args, tmp_path)
    assert {key: env[key] for key in paths} == {key: str(Path(p).resolve()) for key, p in paths.items()}


def test_plain_matches_managed_context_and_vram_reserve(tmp_path, monkeypatch):
    args = _ns(plain_port=28292, tok_port=28193, tokenizer="tok", repo=tmp_path,
               venv_python="python", splice_core="core", worker_bin="worker", out=tmp_path)
    monkeypatch.setattr(gate.subprocess, "Popen", lambda argv, **kwargs: argv)
    monkeypatch.setattr(gate, "http_get_json", lambda *a, **kw: (200, {}))
    monkeypatch.setattr(gate.time, "sleep", lambda _: None)
    (worker, door, _), _ = gate.start_plain(args, tmp_path)
    assert door[door.index("--n-ctx") + 1] == "262144"
    assert worker[worker.index("--n-ctx") + 1] == "262144"
    assert "drv2a:u32:1x262144;" in door[door.index("--chans") + 1]
    assert worker[worker.index("--vram-reserve-mib") + 1] == "4000"
    assert "--no-draft" in worker
    assert "--kv-int8" not in worker


def test_plain_matches_managed_int8_kv_from_dry_run_and_explicit_flag(tmp_path, monkeypatch):
    def fake_run(argv, **kw):
        assert argv == ["splice", "up", "m", "--dry-run"]
        return argparse.Namespace(returncode=0, stdout='[splice] plan\n{"kv_cache": {"k": "int8", "v": "int8"}}\n', stderr="")

    monkeypatch.setattr(gate.subprocess, "run", fake_run)
    monkeypatch.setattr(gate.subprocess, "Popen", lambda argv, **kwargs: argv)
    monkeypatch.setattr(gate, "http_get_json", lambda *a, **kw: (200, {}))
    monkeypatch.setattr(gate.time, "sleep", lambda _: None)

    args = _ns(plain_port=28292, tok_port=28193, tokenizer="tok", repo=tmp_path,
               venv_python="python", splice_core="core", worker_bin="worker",
               splice_bin="splice", kv="auto", out=tmp_path)
    (worker, _, _), _ = gate.start_plain(args, tmp_path)
    assert "--kv-int8" in worker

    # Explicit --kv fp16 skips dry-run and omits --kv-int8 on plain while forwarding --kv fp16 to managed.
    monkeypatch.setattr(gate.subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected dry-run")))
    args_fp16 = _ns(plain_port=28292, tok_port=28193, tokenizer="tok", repo=tmp_path,
                    venv_python="python", splice_core="core", worker_bin="worker",
                    splice_bin="splice", kv="fp16", out=tmp_path)
    (worker_fp16, _, _), _ = gate.start_plain(args_fp16, tmp_path)
    assert "--kv-int8" not in worker_fp16
    (managed_fp16,), _ = gate.start_managed(args_fp16, tmp_path)
    assert managed_fp16[-2:] == ["--kv", "fp16"]

    # Explicit --kv int8 passes --kv-int8 to plain and --kv int8 to managed.
    args_int8 = _ns(plain_port=28292, tok_port=28193, tokenizer="tok", repo=tmp_path,
                    venv_python="python", splice_core="core", worker_bin="worker",
                    splice_bin="splice", kv="int8", out=tmp_path)
    (worker_int8, _, _), _ = gate.start_plain(args_int8, tmp_path)
    assert "--kv-int8" in worker_int8
    (managed_int8,), _ = gate.start_managed(args_int8, tmp_path)
    assert managed_int8[-2:] == ["--kv", "int8"]


def test_compare_panel_int8_gates_matched_plain_parity_and_rejects_garbage_when_referenced():
    # Under matched INT8 KV without INT8 reference hashes yet, identical managed & plain tokens
    # have 0 arm-vs-arm diffs (the gate then runs an automatic --kv fp16 pass against PR198_FNV64).
    int8_ids = {f"p{i:02d}": [100 + i, 200 + i] for i in range(12)}
    int8_ids["watchdog-probe"] = [1, 2, 3]
    rows, differing = gate.compare_panel(int8_ids, int8_ids, kv_format="int8")
    assert differing == []
    assert all(row["first_divergence"] is None for row in rows)
    assert all(row["pr198_match"] is False for row in rows[:12])

    # Any real divergence between INT8 managed and INT8 plain still fails strictly.
    bad_managed = dict(int8_ids, p03=[103, 999])
    _, differing_bad = gate.compare_panel(bad_managed, int8_ids, kv_format="int8")
    assert differing_bad == [{"prompt": "p03", "first_divergence": 1, "plain_token": 203, "managed_token": 999}]

    # Identical garbage [0, 0, 0] on both sides fails all 12 prompts under FP16, under INT8 with
    # checked reference hashes, and under INT8 with no plain arm.
    garbage = {f"p{i:02d}": [0, 0, 0] for i in range(12)}
    garbage["watchdog-probe"] = [0, 0, 0]
    _, differing_fp16 = gate.compare_panel(garbage, garbage, kv_format="fp16")
    assert len(differing_fp16) == 12
    known_int8 = [gate.fnv64_strata(int8_ids[f"p{i:02d}"]) for i in range(12)]
    _, differing_int8_ref = gate.compare_panel(garbage, garbage, kv_format="int8", reference_hashes=known_int8)
    assert len(differing_int8_ref) == 12
    _, differing_no_plain = gate.compare_panel(garbage, None, kv_format="int8")
    assert len(differing_no_plain) == 12


def test_detect_log_kv_format_and_main_int8_requires_fp16_reference_pass(tmp_path, monkeypatch):
    log = tmp_path / "stage0.log"
    log.write_text("strata-q4: kv_format=int8 elastic_kv_full=2.6 GiB\n")
    assert gate.detect_log_kv_format(log) == "int8"
    assert gate.detect_log_kv_format(tmp_path / "missing.log") == "fp16"

    receipts = Path(__file__).resolve().parents[1] / "receipts"
    prompts = receipts / "2026-12-17-gb10-strata-mtp-panel/strata-prompts.txt"
    recorded_rows = json.loads((receipts / "2026-12-19-rtx3090-strata-e2e-managed/rows.json").read_text())
    recorded = {r["prompt"]: r["ids"] for r in recorded_rows if r["arm"] == "A"}
    names = {tuple(map(int, line.split(","))): f"p{i:02d}" for i, line in enumerate(prompts.read_text().splitlines())}

    # 1) Default auto -> INT8 run succeeds ONLY after stopping INT8 managed and passing the automatic
    #    --kv fp16 reference pass against all 12 PR198_FNV64 hashes.
    events = []
    active_kv = {"mode": "int8"}

    class FakeProc:
        def __init__(self, tag):
            self.pid = 4242
            self.tag = tag

        def poll(self):
            return None

    def start_managed(a, tmp, tag="warm"):
        kv = "fp16" if getattr(a, "kv", "auto") == "fp16" else "int8"
        active_kv["mode"] = kv
        events.append(("start_managed", tag, kv))
        d = Path(tmp) / f"splice-{tag}-x"
        d.mkdir(parents=True, exist_ok=True)
        (d / "stage0.log").write_text(f"strata-q4: kv_format={kv} elastic_kv_full=2.6 GiB\n")
        return [FakeProc(tag)], d

    def kill_group(proc):
        events.append(("kill", getattr(proc, "tag", "plain")))

    def post_valid(port, path, payload, **kw):
        if active_kv["mode"] == "fp16":
            ids = payload.get("prompt_token_ids")
            key = names[tuple(ids)] if ids is not None else "watchdog"
            tokens = list(recorded[key] if ids is not None else range(gate.GEN))
            return {"choices": [{"token_ids": tokens}]}, 0.0
        return {"choices": [{"token_ids": [77, 88, 99]}]}, 0.0

    monkeypatch.setattr(gate, "start_managed", start_managed)
    monkeypatch.setattr(gate, "wait_ready", lambda *a, **k: 0.1)
    monkeypatch.setattr(gate, "start_plain", lambda args, tmp: ([FakeProc("plain")], tmp / "plain.ready"))
    monkeypatch.setattr(gate, "kill_group", kill_group)
    monkeypatch.setattr(gate, "http_post_json", post_valid)

    out_ok = tmp_path / "ok"
    legs = _run_panel(out_ok, monkeypatch, prompts, "short_panel", 0)
    sp = legs["short_panel"]
    assert sp["ok"] is True
    assert sp["kv_format"] == "int8"
    assert sp["reference_checked"] is True
    assert sp["cross_binary_fnv64"] == "12/12"
    assert sp["fp16_reference"]["ok"] is True
    assert sp["fp16_reference"]["kv_format"] == "fp16"
    # Primary INT8 worker must be killed before the FP16 worker starts (never two copies on a 24 GB card).
    assert events.index(("kill", "warm")) < events.index(("start_managed", "fp16-ref", "fp16"))
    assert events[-1] == ("kill", "fp16-ref")

    # 2) Identical garbage [0, 0, 0] on BOTH INT8 plain/managed AND FP16 managed MUST FAIL the gate
    #    on all 12 prompts via the mandatory --kv fp16 reference pass.
    monkeypatch.setattr(gate, "http_post_json", lambda port, path, payload, **kw: (
        {"choices": [{"token_ids": [0, 0, 0]}]}, 0.0))
    out_garbage = tmp_path / "garbage"
    legs_bad = _run_panel(out_garbage, monkeypatch, prompts, "short_panel", 1)
    sp_bad = legs_bad["short_panel"]
    assert sp_bad["ok"] is False
    assert sp_bad["reference_checked"] is False
    assert sp_bad["cross_binary_fnv64"] == "0/12"
    assert sp_bad["fp16_reference"]["ok"] is False
    assert len(sp_bad["fp16_reference"]["differing"]) == 12

    # 3) If --kv fp16 is silently ignored and the worker still logs kv_format=int8, fail closed.
    def start_stuck_int8(a, tmp, tag="warm"):
        d = Path(tmp) / f"splice-{tag}-x"
        d.mkdir(parents=True, exist_ok=True)
        (d / "stage0.log").write_text("strata-q4: kv_format=int8 elastic_kv_full=2.6 GiB\n")
        return [FakeProc(tag)], d

    monkeypatch.setattr(gate, "start_managed", start_stuck_int8)
    out_stuck = tmp_path / "stuck"
    legs_stuck = _run_panel(out_stuck, monkeypatch, prompts, "short_panel", 1)
    assert legs_stuck["short_panel"]["ok"] is False
    assert "expected kv_format=fp16" in legs_stuck["short_panel"]["error"]


def test_watchdog_probe_is_text():
    assert "400" in gate.WATCHDOG_PROBE
    assert not gate.WATCHDOG_PROBE.strip().startswith("[")


# -- long_cache must refuse a vacuous run and a short receipt -----------------


def _ns(**kw):

    base = {"hits": 8, "model": Path("m"), "prompts": Path("p"), "port": 1,
                "model_name": "m", "out": Path("o")}
    base.update(kw)
    return argparse.Namespace(**base)


def test_long_cache_rejects_zero_hits():
    # The validation sits before the heavy imports — no GPU needed to hit it.

    with pytest.raises(AssertionError, match="vacuous"):
        gate.leg_long_cache(_ns(hits=0), None, [])
    with pytest.raises(AssertionError, match="vacuous"):
        gate.leg_long_cache(_ns(hits=-3), None, [])


def test_long_cache_rejects_zero_hits_at_parse():
    with pytest.raises(SystemExit):
        gate.main(["--legs", "long_cache", "--hits", "0",
                   "--model", "x", "--prompts", "x"])


# -- restart_managed proves coldness by a fresh worker, not eviction ----------


def _fake_launch(monkeypatch, row="prefill pos=240000 reused=0 ms=1.0\n"):
    """start_managed that actually materializes the per-launch TMPDIR contract:
    one splice-<session>-*/stage0.log inside the dir it is handed."""
    launched = []

    class FakeProc:
        pid = 4242
        def poll(self):
            return None

    def start(a, tmp, tag="warm"):
        d = Path(tmp) / f"splice-{tag}-x"
        d.mkdir(parents=True, exist_ok=True)
        (d / "stage0.log").write_text(row)
        p = FakeProc()
        launched.append((tmp, tag, p))
        return [p], d

    monkeypatch.setattr(gate, "start_managed", start)
    monkeypatch.setattr(gate, "wait_ready", lambda *a, **k: 0.1)
    return launched


def _run_panel(tmp_path, monkeypatch, prompts, legs, expected):
    def get(port, path, **kwargs):
        return 200, {"mode": "managed-decode", "engine": "strata", "data": [{"id": "m"}],
                     "spec": {"offered": 42, "accepted": 19}}

    monkeypatch.setattr(gate, "http_get_json", get)
    argv = ["--legs", legs, "--out", str(tmp_path), "--model-name", "m", "--prompts", str(prompts)]
    for arg in ("--model", "--splice-core", "--worker-bin", "--tokenizer"):
        argv.extend([arg, __file__])
    assert gate.main(argv) == expected
    return json.loads((tmp_path / "strata-3090-gate.json").read_text())["legs"]


@pytest.mark.parametrize("plain, managed", [([1], [1, 2]), ([1, 2], [1])])
def test_short_panel_reports_missing_token_on_either_arm(monkeypatch, plain, managed):
    key = "watchdog-probe"
    monkeypatch.setattr(gate, "collect_panel", lambda *args: {key: managed})
    monkeypatch.setattr(gate, "http_get_json", lambda *args: (200, {"spec": {"offered": 1, "accepted": 1}}))
    result = gate.leg_short_panel(_ns(), [], {key: plain})
    assert result["differing"] == [{"prompt": key, "first_divergence": 1,
                                   "plain_token": 2 if len(plain) == 2 else None,
                                   "managed_token": 2 if len(managed) == 2 else None}]


@pytest.mark.parametrize("spec, valid", [
    ({"offered": 1, "accepted": 1}, True),
    ({"offered": 2, "accepted": 0}, False),
    ({"offered": 2, "accepted": 3}, False),
    ({"offered": 1}, False),
    ({"accepted": 1}, False),
    # draft counts are whole counters: a poisoned or malformed spec block is
    # not a pass — Infinity <= Infinity used to read as accepted <= offered
    ({"offered": float("inf"), "accepted": float("inf")}, False),
    ({"offered": 9.0, "accepted": 4.0}, False),
    ({"offered": 9, "accepted": "4"}, False),
    ("not-a-dict", False),
])
def test_short_panel_needs_real_draft_acceptance(monkeypatch, spec, valid):
    ids = {"watchdog-probe": list(range(gate.GEN))}
    monkeypatch.setattr(gate, "collect_panel", lambda *args: ids)
    monkeypatch.setattr(gate, "http_get_json", lambda *args: (200, {"spec": spec}))
    result = gate.leg_short_panel(_ns(), [], ids)
    assert (result["error"] == "") is valid


def test_plain_failure_does_not_skip_long_cache(tmp_path, monkeypatch):
    _fake_launch(monkeypatch)
    prompts = tmp_path / "ids"
    prompts.write_text("1,2\n" * 12)

    def fail(*args):
        raise RuntimeError("plain failed")

    monkeypatch.setattr(gate, "plain_reference", fail)
    monkeypatch.setattr(gate, "leg_long_cache", lambda *args: {"hits": 8})
    monkeypatch.setattr(gate, "kill_group", lambda proc: None)
    legs = _run_panel(tmp_path, monkeypatch, prompts, "short_panel,long_cache", 1)
    assert "plain failed" in legs["short_panel"]["error"]
    assert legs["long_cache"]["ok"]


@pytest.mark.parametrize("diverge", [False, True])
def test_short_panel_releases_plain_before_managed_and_reports_mismatches(tmp_path, monkeypatch, diverge):
    receipts = Path(__file__).resolve().parents[1] / "receipts"
    prompts = receipts / "2026-12-17-gb10-strata-mtp-panel/strata-prompts.txt"
    rows = json.loads((receipts / "2026-12-19-rtx3090-strata-e2e-managed/rows.json").read_text())
    recorded = {r["prompt"]: r["ids"] for r in rows if r["arm"] == "A"}
    assert len(recorded) == 12
    arms = []
    plain = object()
    launched = _fake_launch(monkeypatch)

    def start_plain(args, tmp):
        assert tmp.is_dir() and not launched
        arms.append("plain")
        return [plain], tmp / "plain.ready"

    def stop(proc):
        if proc is plain:
            arms.append("released")

    def post(port, path, payload, **kwargs):
        assert payload["temperature"] == 0
        if port == 18192:
            assert arms == ["plain", "released"]
        ids = payload.get("prompt_token_ids")
        key = names[tuple(ids)] if ids is not None else "watchdog"
        tokens = list(recorded[key] if ids is not None else range(gate.GEN))
        if port == 18292 and key in differences:
            tokens[differences[key]] += 1
        return {"choices": [{"token_ids": tokens}]}, 0

    names = {tuple(map(int, line.split(","))): f"p{i:02d}" for i, line in enumerate(prompts.read_text().splitlines())}
    differences = {"p00": 51, "p01": 131, "watchdog": 36} if diverge else {}
    monkeypatch.setattr(gate, "start_plain", start_plain)
    monkeypatch.setattr(gate, "kill_group", stop)
    monkeypatch.setattr(gate, "http_post_json", post)
    result = _run_panel(tmp_path, monkeypatch, prompts, "short_panel", int(diverge))["short_panel"]
    assert result["cross_binary_fnv64"] == "12/12"
    assert [row["first_divergence"] for row in result["differing"]] == list(differences.values())
    assert all(row["plain_token"] == row["managed_token"] + 1 for row in result["differing"])


def test_restart_managed_kills_old_and_waits(monkeypatch, tmp_path):
    killed = []
    monkeypatch.setattr(gate, "kill_group", lambda p: killed.append(p))
    launched = _fake_launch(monkeypatch)
    old = object()
    procs = [old]
    fh = gate.restart_managed(_ns(out=tmp_path), procs)
    assert killed == [old]                    # old proc group killed
    assert procs == [launched[0][2]]          # replaced by the fresh proc
    assert fh.name.endswith("stage0.log")
    fh.close()


def test_restart_managed_requires_stage0_log(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "kill_group", lambda p: None)
    monkeypatch.setattr(gate, "start_managed", lambda a, d, tag="warm": ([], d))
    monkeypatch.setattr(gate, "wait_ready", lambda *a, **k: None)
    with pytest.raises(AssertionError, match="stage0"):
        gate.restart_managed(_ns(out=tmp_path), [])


def test_restart_managed_ignores_stale_logs_in_same_out(monkeypatch, tmp_path):
    """Two cold restarts in one --out dir: each must read ITS OWN fresh
    stage0.log — a stale splice-*/stage0.log from an earlier launch must
    never satisfy (or fail) the cold check."""
    stale = tmp_path / "splice-stale-9"
    stale.mkdir()
    (stale / "stage0.log").write_text("prefill pos=9 reused=9 ms=9.0\n")
    launched = _fake_launch(monkeypatch, row="prefill pos=1 reused=0 ms=1.0\n")
    procs = []
    monkeypatch.setattr(gate, "kill_group", lambda p: None)
    fh1 = gate.restart_managed(_ns(out=tmp_path), procs)
    fh2 = gate.restart_managed(_ns(out=tmp_path), procs)
    assert fh1.read() == fh2.read() == "prefill pos=1 reused=0 ms=1.0\n"
    # each launch got its own unique TMPDIR under --out, never the stale one
    dirs = {Path(t[0]).name for t in launched}
    assert len(dirs) == len(launched)
    assert all(d.startswith("splice-gate-cold-") for d in dirs)
    fh1.close()
    fh2.close()
