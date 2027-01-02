#!/usr/bin/env python3
"""RTX 3090 Strata launch gate — the legs our Dec-19 e2e proof missed.

Wiktor's launch-blocking report named three misses; each maps to a strict leg
here. Every leg fails closed: a missing input, a skipped test or a refusal
counts as a gate miss, never a pass.

Legs:
  identity_alias    composer auto-probe + route render against stubbed Strata
                    replies (llama-shaped /props plus Strata's own markers):
                    detect_family must return "strata" — the /props shape is
                    identical to llama.cpp's, so without the markers check a
                    Strata backend is labeled llamacpp; extra advertised model
                    ids must land in route.json "aliases" and resolve through
                    Router._serves (the short alias used to 404 "unknown model").
  chat_transport    pytest run of layer-splice/tests/unit/test_strata_chat_transport.py
                    scored from junitxml: tests>0, skipped==0, failures==0,
                    errors==0. A stale zig-out binary makes that file skip —
                    a skip is a launch miss, not a pass.
  short_panel       live managed door (`splice up`, no tuning overrides) plus an optional
                    plain arm (splice-core + ls-worker-strata-q4 --no-draft,
                    no watchdog/intervene -- a clean decode reference):
                    Compare raw IDs on the published 12-prompt panel and
                    the watchdog probe, require real draft acceptance, and
                    verify the 12 FP16 strata-q4-lite reference hashes
                    (`PR198_FNV64`). When `splice up` auto-selects INT8 KV on
                    the card, plain and managed arms both run INT8 for exact
                    parity, and the gate then runs an additional `--kv fp16`
                    managed pass so all 12 FP16 reference hashes stay gated.
  long_cache        240K-token resident-prefix leg on the same managed
                    instance: --hits follow-ups, each requiring the worker's
                    `prefill pos=… reused=…` log to report reused>0 — STRICT:
                    reused==0 on an expected cache hit is the exact miss
                    Wiktor hit 44 times — plus a fresh-request token parity
                    comparison for every hit.

Run under the repo venv (`pip install -e ./composer -e ./layer-splice`); the
identity and long-cache legs import hccomposer/layersplice in-process. On the
3090 host, run under `flock /tmp/opus-ns-3090.lock`.

usage:
  .venv/bin/python tools/verify_strata_3090.py \
      --repo . \
      --model /path/Qwen4-35B-A3B-Compact.strata \
      --prompts /path/prompts12.txt \
      --splice-core layer-splice/native/splice-core/zig-out/bin/splice-core \
      --worker-bin layer-splice/native/ls-worker-strata-q4 \
      --tokenizer /path/tokenizer.json \
      --out /path/strata-3090-gate
"""
import argparse
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import closing
from datetime import UTC
from pathlib import Path

GEN = 192
LONG_N = 240_000

# Ground-truth panel hashes from strata-q4-lite (PR #198 Round 5): the
# cross-binary truth that keeps arm-vs-arm parity honest when a bug lives in
# the shared door code.
PR198_FNV64 = [
    "3891037fff8d638c", "6be71a5b1735b70a", "2311e71cd3dd198f",
    "71efa5cca0eeeb53", "d76286650adac7de", "e46302adb3ef8115",
    "808691adc75b8df6", "fc6572aef748b273", "55ca1671a33dc189",
    "aee499a8aa7c0bd9", "776ceaf634d7f1fe", "9e24ab1def8de463",
]

PREFILL = re.compile(r"prefill pos=(\d+) reused=(\d+) ms=([\d.]+)")
KV_FORMAT_LINE = re.compile(r"\bkv_format=(fp16|int8)\b")
OPT_IN_VARS = ("STRATA_Q4_PANEL_HASH", "LS_MANAGED_REFLEX", "STRATA_SELECT_TC_V2",
               "STRATA_NV8211", "STRATA_SM86_PERF")

# Exercise repetition under the managed watchdog against an uninterrupted
# plain decode. A divergence alone does not establish a rollback.
WATCHDOG_PROBE = (
    "Enumerate every test fixture in a large repository, numbered, one per "
    "line, until you reach item 400."
)


def require(cond, msg):
    if not cond:
        raise AssertionError(msg)


def clean_env():
    return {k: v for k, v in os.environ.items()
            if k not in OPT_IN_VARS and not k.startswith(("STRATA_BW_Q4", "STRATA_NV_Q4"))}


def fnv64_strata(ids):
    """Exact FNV-1a 64 formula strata-q4-lite uses for STRATA_Q4_PANEL_HASH."""
    h = 1469598103934665603
    for t in ids:
        h ^= (int(t) & 0xFFFFFFFF)
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def first_divergence(a, b):
    """First index where two id lists differ; min(len) when one is a prefix."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def prefill_rows(log_text):
    """(pos, reused, ms) tuples from a worker stage0 log."""
    return [(int(p), int(r), float(m)) for p, r, m in PREFILL.findall(log_text)]


def http_get_json(port, path, timeout=30.0, conn=None):
    own = conn is None
    c = conn or http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        c.request("GET", path, headers={"Connection": "keep-alive"})
        resp = c.getresponse()
        return resp.status, json.loads(resp.read().decode())
    finally:
        if own:
            c.close()


def http_post_json(port, path, payload, timeout=600.0, conn=None):
    body = json.dumps(payload).encode()
    own = conn is None
    c = conn or http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        t0 = time.perf_counter()
        c.request("POST", path, body=body,
                  headers={"Content-Type": "application/json",
                           "Connection": "keep-alive"})
        resp = c.getresponse()
        raw = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"POST {path} HTTP {resp.status}: {raw[:200]!r}")
        return json.loads(raw.decode()), time.perf_counter() - t0
    finally:
        if own:
            c.close()


def complete(port, model, ids, count=GEN, conn=None):
    res, wall = http_post_json(port, "/v1/completions", {
        "model": model, "prompt_token_ids": ids,
        "max_tokens": count, "temperature": 0.0}, conn=conn)
    return [int(x) for x in res["choices"][0]["token_ids"]], wall


def wait_ready(port, procs, ready_file=None, timeout_s=240.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        for p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"server pid={p.pid} exited early rc={p.returncode}")
        if ready_file is not None and not ready_file.is_file():
            time.sleep(0.5)
            continue
        try:
            code, body = http_get_json(port, "/v1/splice/ready", timeout=2.0)
            if code == 200 and body.get("ready") is True:
                return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"server on :{port} not ready within {timeout_s}s")


def kill_group(p):
    if p is None:
        return
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def managed_env(a, tmp):
    env = dict(clean_env(), TMPDIR=str(tmp))
    for key, path in (("SPLICE_CORE_BIN", getattr(a, "splice_core", None)),
                      ("LS_STRATA_Q4_BIN", getattr(a, "worker_bin", None)),
                      ("LS_STRATA_TOKENIZER", getattr(a, "tokenizer", None))):
        if path:
            env[key] = str(Path(path).resolve())
    return env


def resolve_kv_format(a, tmp) -> str:
    """Return 'fp16' or 'int8' so plain and managed arms share identical KV precision."""
    explicit = getattr(a, "kv", None)
    if explicit in ("fp16", "int8"):
        return explicit
    splice_bin = getattr(a, "splice_bin", None)
    if not splice_bin:
        return "fp16"
    done = subprocess.run(
        [str(splice_bin), "up", str(a.model), "--dry-run"],
        env=managed_env(a, tmp), capture_output=True, text=True, check=False, timeout=600)
    if done.returncode or "{" not in done.stdout:
        raise RuntimeError(f"{splice_bin} up --dry-run exited {done.returncode}: {done.stderr[-400:]}")
    plan = json.loads(done.stdout[done.stdout.index("{"):])
    return "int8" if plan.get("kv_cache", {}).get("k") == "int8" else "fp16"


def detect_log_kv_format(log_path: Path, default: str = "fp16") -> str:
    """Read `kv_format=fp16|int8` from a worker startup log, falling back to `default`."""
    try:
        m = KV_FORMAT_LINE.search(log_path.read_text(errors="replace"))
    except OSError:
        return default
    return m.group(1) if m else default


def start_managed(a, tmp, tag="warm"):
    """Run `splice up` with the same explicit artifacts as the plain reference."""
    env = managed_env(a, tmp)
    argv = [str(a.splice_bin), "up", str(a.model), "--port", str(a.port)]
    if getattr(a, "kv", "auto") in ("fp16", "int8"):
        argv.extend(["--kv", a.kv])
    srv_log = Path(a.out) / f"server-{tag}.log"
    with srv_log.open("wb") as f:
        p = subprocess.Popen(
            argv,
            env=env,
            stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    return [p], srv_log


def start_plain(a, tmp):
    """Arm A: the same worker through the same door shape, --no-draft serial."""
    from layersplice.adapters import STRATA_CONTEXT

    session = f"gate{os.getpid()}"
    ready_file = tmp / "plain.ready"
    for ch in ("drv2a", "b2drv"):
        Path(f"/dev/shm/layersplice_{session}_{ch}").unlink(missing_ok=True)
        Path(f"/tmp/layersplice_{session}_{ch}.shm").unlink(missing_ok=True)

    p_tok = subprocess.Popen(
        [str(a.venv_python), "-m", "layersplice.strata_tokenizer_srv",
         "--tokenizer", str(a.tokenizer), "--port", str(a.tok_port)],
        env=dict(clean_env(), PYTHONPATH=str(a.repo / "layer-splice")),
        stdout=(Path(a.out) / "tok-plain.log").open("wb"),
        stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(80):
        try:
            if http_get_json(a.tok_port, "/health", timeout=1.0)[0] == 200:
                break
        except Exception:
            time.sleep(0.25)

    door_argv = [str(a.splice_core), "serve",
                 "--session", session, "--in", "drv2a", "--out", "b2drv",
                 "--chans", f"drv2a:u32:1x{STRATA_CONTEXT};b2drv:u32:1x1x248320",
                 "--listen", f"127.0.0.1:{a.plain_port}",
                 "--model", a.model_name, "--engine", "strata",
                 "--metacontroller", "off",
                 "--timeout", "300", "--respawn-wait", "120.0", "--n-ctx", str(STRATA_CONTEXT),
                 "--tokenize-url", f"http://127.0.0.1:{a.tok_port}/tokenize",
                 "--detokenize-url", f"http://127.0.0.1:{a.tok_port}/detokenize",
                 "--template-url", f"http://127.0.0.1:{a.tok_port}/apply-template"]
    p_door = subprocess.Popen(door_argv, env=clean_env(),
                            stdout=(Path(a.out) / "door-plain.log").open("wb"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(0.5)
    worker_argv = [str(a.worker_bin),
                   "--model", str(a.model), "--layers", "0:40",
                   "--session", session, "--chan-in", "drv2a", "--chan-out", "b2drv",
                   "--parts", "all", "--first", "--last", "--no-draft",
                   "--n-ctx", str(STRATA_CONTEXT), "--vram-reserve-mib", "4000",
                   "--ready-file", str(ready_file), "--tokenizer", str(a.tokenizer)]
    if resolve_kv_format(a, tmp) == "int8":
        worker_argv.append("--kv-int8")
    p_worker = subprocess.Popen(worker_argv, env=clean_env(),
                              stdout=(Path(a.out) / "worker-plain.log").open("wb"),
                              stderr=subprocess.STDOUT, start_new_session=True)
    return [p_worker, p_door, p_tok], ready_file


def leg_identity_alias(a):
    """Composer-side proof of the (c) fix: detect + route + serve the alias."""
    from datetime import datetime

    from hccomposer import discovery, router, service
    from hccomposer.hardware import HostInventory

    replies = {
        "/props": {"default_generation_settings": {"n_predict": 128}},
        "/health": {"status": "ok", "service": "strata"},
        "/v1/models": {"data": [
            {"id": "qwen4-35b-a3b-ud-iq4-xs", "object": "model", "owned_by": "strata"},
            {"id": "qwen4-35b-a3b", "object": "model", "owned_by": "strata"}]},
    }

    def get(url, timeout_s):
        path = urllib.parse.urlparse(url).path
        if path in replies:
            return replies[path]
        raise urllib.error.URLError(f"no stub for {path}")

    eng = discovery.probe_endpoint(
        "http://127.0.0.1:8200", get=get, get_text=lambda u, t: "",
        clock=time.perf_counter, now=lambda: datetime.now(UTC))
    require(eng.healthy and eng.models, f"stub Strata endpoint not healthy: {eng.error}")
    require(eng.family == "strata",
            f"auto-probe labeled a Strata endpoint {eng.family!r} — llama-shaped "
            "/props must not beat the owned_by/service markers")

    host = HostInventory("gate", "linux", "", "x86_64", None, 1, None, (), (),
                         eng.probed_at)
    snap = discovery.TopologySnapshot(eng.probed_at, host, (eng,), ())
    route = service.render_route(snap)
    name = service.engine_name(eng)
    spec = route["engines"][name]
    require(spec.get("aliases") == ["qwen4-35b-a3b"],
            f"render_route dropped the backend's short alias: {spec}")
    canon = spec["model"]

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "plan.json").write_text(json.dumps({
            "engines": {name: {"prefill_s": [0, 0, 0], "decode_s": [0, 0],
                               "basis": "probe"}},
            "modes": [{"type": "single", "engine": name}]}))
        (td / "ledger").mkdir()
        route_path = td / "route.json"
        route_path.write_text(json.dumps(route))
        r = router.load_router(route_path)
    mode = next(iter(r.modes.values()))[0]
    require(r._serves(mode, canon), "canonical model id not served")
    require(r._serves(mode, "qwen4-35b-a3b"),
            "short alias qwen4-35b-a3b routes to no engine — requests would 404 "
            '"unknown model"')
    return {"family": eng.family, "canonical": canon,
            "aliases": list(spec["aliases"]), "engine_key": name}


def leg_chat_transport(a):
    """test_strata_chat_transport must RUN and pass — a skip hides the bug."""
    xml = Path(a.out) / "chat-transport-junit.xml"
    cmd = [sys.executable, "-m", "pytest",
           str(a.repo / "layer-splice/tests/unit/test_strata_chat_transport.py"),
           "-q", "-p", "no:cacheprovider", f"--junitxml={xml}"]
    p = subprocess.run(cmd, cwd=a.repo, capture_output=True, text=True,
                       check=False,
                       env=dict(os.environ,
                                PYTHONPATH=str(a.repo / "layer-splice")),
                       timeout=1200)
    counts = {"tests": 0, "skipped": 0, "failures": 0, "errors": 0}
    if xml.is_file():
        suite = ET.parse(xml).getroot().find("testsuite")
        if suite is not None:
            counts = {k: int(suite.get(k, 0)) for k in counts}
    ok = (p.returncode == 0 and counts["tests"] > 0 and counts["skipped"] == 0
          and counts["failures"] == 0 and counts["errors"] == 0)
    return {"tests": counts["tests"], "skipped": counts["skipped"],
            "failures": counts["failures"], "errors": counts["errors"],
            "tail": (p.stdout + p.stderr)[-300:],
            "error": "" if ok else
            "chat-transport gate failed (must run, not skip — a skipped run "
            "means a stale splice-core binary)"}


def collect_panel(port, model, prompts):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=600)) as conn:
        ids = {f"p{i:02d}": complete(port, model, prompt, conn=conn)[0]
               for i, prompt in enumerate(prompts)}
        wd, _ = http_post_json(port, "/v1/completions", {
            "model": model, "prompt": WATCHDOG_PROBE,
            "max_tokens": GEN, "temperature": 0.0}, conn=conn)
        ids["watchdog-probe"] = [int(x) for x in wd["choices"][0]["token_ids"]]
        return ids


def plain_reference(a, prompts):
    # Never keep two model copies on the same 24 GB card, or reuse a stale ready file.
    with tempfile.TemporaryDirectory(prefix="splice-gate-plain-", dir=a.out) as tmp:
        procs, ready_file = start_plain(a, Path(tmp))
        try:
            wait_ready(a.plain_port, procs, ready_file=ready_file)
            return collect_panel(a.plain_port, a.model_name, prompts)
        finally:
            for p in procs:
                kill_group(p)


def compare_panel(managed, plain_ids, *, kv_format="fp16", reference_hashes=None):
    """Compare raw IDs and cross-binary reference hashes independently.

    PR198_FNV64 hashes were captured under FP16 KV. Under FP16 (or whenever
    explicit `reference_hashes` are supplied), every prompt p00..p11 must match
    its reference hash — so identical wrong output on both arms still fails.
    Under INT8 with no INT8 reference hashes yet, exact raw-ID parity against a
    matched INT8 plain arm is strictly gated here while `main()` runs a
    mandatory `--kv fp16` pass against PR198_FNV64 so ground-truth hashes are
    still checked before the gate can pass.
    """
    if reference_hashes is not None:
        refs = reference_hashes
        gate_refs = True
    elif kv_format == "fp16" or plain_ids is None:
        refs = PR198_FNV64
        gate_refs = True
    else:
        refs = PR198_FNV64
        gate_refs = False
    rows, differing = [], []
    for pi, (name, ids) in enumerate(managed.items()):
        row = {"prompt": name, "n": len(ids), "fnv64": fnv64_strata(ids)}
        if plain_ids is not None:
            plain = plain_ids[name]
            row["plain_fnv64"] = fnv64_strata(plain)
            idx = first_divergence(ids, plain)
            row["first_divergence"] = idx
            if idx is not None:
                differing.append({"prompt": name, "first_divergence": idx,
                                  "plain_token": plain[idx] if idx < len(plain) else None,
                                  "managed_token": ids[idx] if idx < len(ids) else None})
        if name != "watchdog-probe":
            row["pr198_match"] = row["fnv64"] == refs[pi]
            if not row["pr198_match"] and gate_refs:
                differing.append({"prompt": name, "fnv64": row["fnv64"],
                                  "note": "managed output != strata-q4-lite reference"})
        rows.append(row)
    return rows, differing


def leg_short_panel(a, prompts, plain_ids, *, kv_format="fp16", reference_hashes=None):
    rows, differing = compare_panel(collect_panel(a.port, a.model_name, prompts),
                                    plain_ids, kv_format=kv_format,
                                    reference_hashes=reference_hashes)
    _, stats = http_get_json(a.port, "/v1/splice/stats")
    spec = stats.get("spec", {}) if isinstance(stats, dict) else {}
    if not isinstance(spec, dict):
        spec = {}
    offered, accepted = spec.get("offered", 0), spec.get("accepted", 0)
    error = f"raw-ID divergence on {len(differing)} prompt(s): {differing[:4]}" if differing else ""
    # Whole counts only: accepted=Infinity <= offered=Infinity reads as a pass,
    # a fractional or string counter is not a draft count at all.
    if not error and not (type(accepted) is int and type(offered) is int and 0 < accepted <= offered):
        error = f"invalid draft counts: accepted={accepted}, offered={offered}"

    fnv_hits = sum(1 for r in rows[:12] if r.get("pr198_match"))
    ref_checked = reference_hashes is not None or kv_format == "fp16" or plain_ids is None
    return {"panel": rows, "differing": differing,
            "kv_format": kv_format,
            "reference_checked": ref_checked,
            "cross_binary_fnv64": f"{fnv_hits}/12",
            "spec_offered": offered, "spec_accepted": accepted, "error": error}


def run_fp16_reference(a, prompts):
    """Run a dedicated `--kv fp16` managed short-panel pass against PR198_FNV64.

    Called after the primary managed worker has stopped when `short_panel` ran
    under INT8 KV (where FP16 hashes cannot match directly), so the gate never
    passes without verifying output against known cross-binary ground truth.
    """
    fp16_args = argparse.Namespace(**vars(a) | {"kv": "fp16"})
    fp16_tmp = Path(tempfile.mkdtemp(prefix="splice-gate-fp16-", dir=a.out))
    procs = []
    try:
        procs, _ = start_managed(fp16_args, fp16_tmp, tag="fp16-ref")
        ready = wait_ready(fp16_args.port, procs)
        _, health = http_get_json(fp16_args.port, "/health")
        require(health.get("mode") == "managed-decode"
                and health.get("engine") == "strata",
                f"the fp16 reference door is not managed Strata: {health}")
        _, models = http_get_json(fp16_args.port, "/v1/models")
        ids = [m.get("id") for m in models.get("data", [])]
        if not fp16_args.model_name:
            require(ids, f"no model ids advertised on fp16 reference: {models}")
            fp16_args.model_name = ids[0]
        elif fp16_args.model_name not in ids:
            require(ids, f"--model-name {fp16_args.model_name!r} not served on fp16 reference: {ids}")
        logs = sorted(fp16_tmp.glob("splice-*/stage0.log"))
        require(logs, "no worker stage0.log under the fp16 reference TMPDIR")
        actual_kv = detect_log_kv_format(logs[0], default="fp16")
        require(actual_kv == "fp16",
                f"fp16 reference pass expected kv_format=fp16, worker logged kv_format={actual_kv!r}")
        res = leg_short_panel(fp16_args, prompts, None, kv_format="fp16")
        res["ready_s"] = round(ready, 2)
        res["ok"] = not res.get("error")
        return res
    finally:
        for p_ in procs:
            kill_group(p_)


def restart_managed(a, procs):
    """Kill the managed arm and relaunch it cold: a fresh worker process has
    empty prefix stores, which cache eviction by tiny prompts cannot prove
    once oversized snapshots park on the pinned host tier. A unique TMPDIR
    per launch keeps a stale worker log from an earlier run inside --out
    out of the cold check."""
    for p_ in procs:
        kill_group(p_)
    cold_dir = Path(tempfile.mkdtemp(prefix="splice-gate-cold-", dir=a.out))
    procs[:] = start_managed(a, cold_dir, tag=cold_dir.name)[0]
    wait_ready(a.port, procs)
    logs = sorted(cold_dir.glob("splice-*/stage0.log"))
    require(logs, "no stage0.log under the cold managed TMPDIR")
    return logs[0].open()


def leg_long_cache(a, stage0, procs):
    """The STRICT reused>0 leg Wiktor's 44-miss run needed."""
    require(a.hits >= 1,
            f"--hits must be >= 1, got {a.hits} — zero hits is a vacuous pass")
    from layersplice.splice_cli import find_strata_tokenizer
    from layersplice.strata_tokenizer_srv import StrataTokenizer

    tok_path = a.tokenizer or find_strata_tokenizer(str(a.model))
    require(tok_path, "tokenizer.json next to the model is required")
    tokenizer = StrataTokenizer(Path(tok_path))
    prompts = [[int(x) for x in line.split(",")]
               for line in Path(a.prompts).read_text().splitlines() if line.strip()]
    filler = [t for row in prompts for t in row if t < 248044]
    require(filler, "no text tokens in the prompts file")

    header = tokenizer.tokenize("<|im_start|>user\nReference material:\n")
    question = tokenizer.tokenize(
        "\nWrite a detailed 100-item checklist for testing this material. "
        "Give two sentences per item.<|im_end|>\n<|im_start|>assistant\n<think>\n")
    pad = LONG_N - len(header) - len(question)
    require(pad > 0, "question exceeds the 240K seed")
    seed = header + (filler * (pad // len(filler) + 1))[:pad] + question

    # A file object's read() returns only bytes appended since the last read;
    # slicing its return with an absolute offset yields "" forever — the
    # dead rows_since class. Drain before each request, parse the new bytes.
    def drain_rows():
        return prefill_rows(stage0.read())

    conn = http.client.HTTPConnection("127.0.0.1", a.port, timeout=600)
    stage0.read()
    seed_ids, _ = complete(a.port, a.model_name, seed, GEN, conn=conn)
    rows = drain_rows()
    require(rows and rows[-1][0] == len(seed), f"no 240K prefill row: {rows}")
    require(rows[-1][1] == 0, f"the cold seed must not reuse: reused={rows[-1][1]}")
    cold_s = rows[-1][2] / 1000

    hits, failures = [], []
    for k in range(a.hits):
        stage0.read()
        follow = seed + seed_ids + tokenizer.tokenize(
            f"<|im_end|>\n<|im_start|>user\nContinue: write {10 + k} more cases."
            f"<|im_end|>\n<|im_start|>assistant\n<think>\n")
        cached, _ = complete(a.port, a.model_name, follow, GEN, conn=conn)
        new = drain_rows()
        reused = new[-1][1] if new and new[-1][0] == len(follow) else 0
        hits.append({"hit": k, "prompt_tokens": len(follow), "reused": reused})
        if reused == 0:
            failures.append({"hit": k, "reused": 0,
                             "note": "expected long-cache hit replayed the "
                                     "full prompt — Wiktor's 44x reused=0 miss"})
    conn.close()
    require(len(hits) == a.hits,
            f"receipt must hold {a.hits} measured hits, got {len(hits)}")

    # Cold reference for the last follow-up: restart the managed arm cold —
    # under the host-tier fix (#230) tiny unrelated prompts need not evict a
    # pinned 240K snapshot, so eviction cannot prove coldness. The fresh row
    # must itself be a full-length reused=0 replay before ids are compared.
    cold_log = restart_managed(a, procs)
    conn = http.client.HTTPConnection("127.0.0.1", a.port, timeout=600)
    fresh, _ = complete(a.port, a.model_name, follow, GEN, conn=conn)
    cold_rows = prefill_rows(cold_log.read())
    conn.close()
    require(cold_rows and cold_rows[-1][0] == len(follow)
            and cold_rows[-1][1] == 0,
            f"the cold reference must be a full-length reused=0 replay of "
            f"{len(follow)} tokens: {cold_rows[-1:]}")
    idx = first_divergence(cached, fresh)
    if idx is not None:
        failures.append({"hit": "cold-parity", "first_divergence": idx})

    return {"hits": hits, "expected_hits": a.hits, "zero_reuse": len(failures),
            "cold_prefill_s": cold_s, "cold_reference_reused": 0,
            "error": "" if not failures else
            f"{len(failures)} expected cache hit(s) replayed with reused==0 or "
            f"diverged: {failures[:4]}"}


LEGS = ("identity_alias", "chat_transport", "short_panel", "long_cache")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path,
                   default=Path(__file__).resolve().parents[1])
    p.add_argument("--venv-python", type=Path, default=Path(sys.executable),
                   help="python carrying layersplice (for the plain arm's "
                        "tokenizer service); the gate itself must already run "
                        "under a venv with hccomposer + layersplice installed")
    p.add_argument("--splice-bin", default="splice")
    p.add_argument("--model", type=Path)
    p.add_argument("--model-name", default="")
    p.add_argument("--prompts", type=Path)
    p.add_argument("--splice-core", type=Path)
    p.add_argument("--worker-bin", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--port", type=int, default=18192)
    p.add_argument("--tok-port", type=int, default=18193)
    p.add_argument("--plain-port", type=int, default=18292)
    p.add_argument("--plain", action=argparse.BooleanOptionalAction, default=True,
                   help="run the plain-door arm for per-position divergence")
    p.add_argument("--kv", choices=("auto", "fp16", "int8"), default="auto",
                   help="KV cache precision for both plain and managed arms "
                        "(default: auto, matching `splice up --dry-run`)")
    p.add_argument("--hits", type=int, default=8,
                   help="expected long-cache hits at 240K (Wiktor's run: 44)")
    p.add_argument("--legs", default=",".join(LEGS))
    p.add_argument("--out", type=Path, default=Path("receipts/rtx3090-strata-gate"))
    a = p.parse_args(argv)
    a.model_name = a.model_name or (Path(a.model).stem if a.model else "")

    selected = [s.strip() for s in a.legs.split(",") if s.strip()]
    bad = [s for s in selected if s not in LEGS]
    if bad or not selected:
        p.error(f"unknown --legs {bad or ['<empty>']}; choices: {LEGS}")
    live = {"short_panel", "long_cache"} & set(selected)
    if "long_cache" in selected and a.hits < 1:
        p.error(f"--hits must be >= 1, got {a.hits} — zero hits is a vacuous pass")
    if live:
        for f, what in ((a.model, "--model"), (a.prompts, "--prompts")):
            if not f or not Path(f).exists():
                p.error(f"{what} is required for the live legs")
        if a.plain and "short_panel" in selected:
            for f, what in ((a.splice_core, "--splice-core"),
                            (a.worker_bin, "--worker-bin"),
                            (a.tokenizer, "--tokenizer")):
                if not f or not Path(f).exists():
                    p.error(f"{what} is required for the plain arm")

    a.out.mkdir(parents=True, exist_ok=True)
    result = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "legs": {}}

    procs = []
    stage0 = None
    managed_kv = a.kv if a.kv in ("fp16", "int8") else "fp16"

    def run_leg(name):
        try:
            r = runners[name]()
        except Exception as e:
            r = {"error": str(e) or repr(e)}
        r["ok"] = not r.get("error")
        result["legs"][name] = r
        print(f"[gate] {name}: {'OK' if r['ok'] else 'FAIL'} "
              f"{r.get('error', '')}", flush=True)

    runners = {
        "identity_alias": lambda: leg_identity_alias(a),
        "chat_transport": lambda: leg_chat_transport(a),
        "short_panel": lambda: leg_short_panel(a, prompts, plain_ids, kv_format=managed_kv),
        "long_cache": lambda: leg_long_cache(a, stage0, procs),
    }
    # Door-independent legs first: a managed-launch failure still records them.
    for name in selected:
        if name not in live:
            run_leg(name)
    if "short_panel" in live:
        try:
            prompts = [[int(x) for x in line.split(",")]
                       for line in a.prompts.read_text().splitlines() if line.strip()]
            require(len(prompts) == 12, f"the panel is exactly 12 prompts, got {len(prompts)}")
            plain_ids = plain_reference(a, prompts) if a.plain else None
        except (OSError, ValueError, AssertionError, RuntimeError, http.client.HTTPException, KeyError) as e:
            live.remove("short_panel")
            result["legs"]["short_panel"] = {"ok": False, "error": f"reference setup: {e}"}
            print(f"[gate] short_panel: FAIL reference setup: {e}", flush=True)
    try:
        if live:
            managed_tmp = Path(tempfile.mkdtemp(prefix="splice-gate-warm-",
                                                dir=a.out))
            procs, _ = start_managed(a, managed_tmp)
            ready = wait_ready(a.port, procs)
            _, health = http_get_json(a.port, "/health")
            require(health.get("mode") == "managed-decode"
                    and health.get("engine") == "strata",
                    f"the door is not managed Strata: {health}")
            _, models = http_get_json(a.port, "/v1/models")
            ids = [m.get("id") for m in models.get("data", [])]
            if not a.model_name:
                require(ids, f"no model ids advertised: {models}")
                a.model_name = ids[0]
            elif a.model_name not in ids:
                require(ids, f"--model-name {a.model_name!r} not served: {ids}")
            result["managed"] = {"ready_s": round(ready, 2), "health": health,
                                 "models": ids}
            logs = sorted(managed_tmp.glob("splice-*/stage0.log"))
            require(logs, "no worker stage0.log under the managed TMPDIR")
            if a.kv == "auto":
                managed_kv = detect_log_kv_format(logs[0], default="fp16")
            result["managed"]["kv_format"] = managed_kv
            stage0 = logs[0].open()
        for name in selected:
            if name in live:
                run_leg(name)
    except Exception as e:
        for name in selected:
            if name in live and name not in result["legs"]:
                result["legs"][name] = {"ok": False,
                                        "error": f"live setup: {e}"}
                print(f"[gate] {name}: FAIL live setup: {e}", flush=True)
    finally:
        if stage0 is not None:
            stage0.close()
        for p_ in procs:
            kill_group(p_)

    sp = result["legs"].get("short_panel")
    if ("short_panel" in live and sp and sp.get("ok")
            and not sp.get("reference_checked")):
        try:
            fp16_ref = run_fp16_reference(a, prompts)
        except (OSError, ValueError, AssertionError, RuntimeError, TimeoutError,
                http.client.HTTPException, KeyError) as e:
            fp16_ref = {"ok": False, "kv_format": "fp16",
                        "cross_binary_fnv64": "0/12",
                        "error": str(e) or repr(e)}
        sp["fp16_reference"] = fp16_ref
        sp["cross_binary_fnv64"] = fp16_ref.get("cross_binary_fnv64", "0/12")
        sp["reference_checked"] = bool(fp16_ref.get("ok"))
        if not fp16_ref.get("ok"):
            sp["ok"] = False
            sp["error"] = f"fp16 reference check failed: {fp16_ref.get('error', 'unknown error')}"
            print(f"[gate] short_panel (fp16 reference): FAIL {sp['error']}", flush=True)
        else:
            print(f"[gate] short_panel (fp16 reference): OK {sp['cross_binary_fnv64']}", flush=True)

    result["ok"] = bool(result["legs"]) and all(
        v.get("ok") for v in result["legs"].values())
    (a.out / "strata-3090-gate.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
