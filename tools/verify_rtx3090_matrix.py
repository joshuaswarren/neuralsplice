#!/usr/bin/env python3
"""The RTX 3090 regression matrix: every served path against its own plain reference.

    verify_rtx3090_matrix.py run --out DIR --strata PACK.strata --gguf IQ4_XS.gguf --dflash2 DRAFT.gguf \\
        --tokenizer tokenizer.json --worker-bin ls-worker-strata-q4 --splice-core splice-core [--arms Q4-A1,Q4-B1]
    verify_rtx3090_matrix.py check DIR [--allow-warning REGEX]

    Q4-A1       strata worker, --no-draft            reference
    Q4-B1       splice up PACK.strata                9 long + 24 short requests match Q4-A1, drafts accepted
    Native-A1   llama-server without speculation     reference
    Native-B1   splice up IQ4_XS.gguf                9 long requests match Native-A1
    DFlash2-A1  managed worker without a drafter     reference
    DFlash2-B1  splice up IQ4_XS.gguf --draft-model  9 long requests match DFlash2-A1, drafts accepted

A long request has 245,760 prompt tokens or more. A match is the same token IDs, text and finish reason. Every arm
also streams the three long prompts once, which must give its own buffered text.

`run` needs the card: it takes --lock itself and does not start while another process uses the GPU. It writes one
folder per arm and never overwrites one, so the arms can be run in several sessions. `check` needs no GPU. It passes
only when all six arms are there, came from one build, and logged no warnings. It sees warnings that name themselves:
llama-server's W and E lines, "warning", and the launcher's own fallbacks. ls-worker-llamacpp prints llama.cpp's
messages without a level, so an untagged one is missed.

Exit: 0 passed, 1 failed, 3 not started.
"""
import argparse
import contextlib
import hashlib
import http.client
import json
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
# The prompts are the recorded ones, so a new run stays comparable with that receipt.
sys.path[:0] = [str(ROOT / "layer-splice"), str(ROOT / "receipts/2026-12-23-rtx3090-q4-short-panel")]
import panel
import verify_strata_3090 as gate
from layersplice import gpu_budget, splice_cli
from verify_strata_int8_kv import card_lock, smi

N_CTX = 262_144
# A 245,760-token prompt takes ~2,000 s to read on this card; the door's own default is 300 s.
LONG_PREFILL_BUDGET_S = 3600.0
# A cold 19 GB IQ4_XS load outlives the 120 s worker-ready default, and the arm then fails as
# "stage0 never became ready" with the model still loading.
READY_WAIT_S = 900.0
LONG, SHORT, STREAMS = 9, 24, 3


class Arm(NamedTuple):
    reference: str  # the arm it must match; empty for a reference
    short: int      # short requests, besides the long ones
    drafts: bool    # must have drafted; the others are checked for not drafting, except Native-B1, which may


ARMS = {
    "Q4-A1": Arm("", SHORT, False),
    "Q4-B1": Arm("Q4-A1", SHORT, True),
    "Native-A1": Arm("", 0, False),
    "Native-B1": Arm("Native-A1", 0, False),
    "DFlash2-A1": Arm("", 0, False),
    "DFlash2-B1": Arm("DFlash2-A1", 0, True),
}

WARNING = re.compile(
    r"^(?:\d+(?:\.\d+)+ )?[WE] \S"  # llama-server: "0.00.608.785 W common_fit_params: ..."
    r"|(?i:\bwarning\b)"
    r"|^\[splice\] (?:skipping native candidate|.* token parity unavailable|.* exited; respawning"
    r"|launch or worker recovery failed|Neural Conductor: (?:not recorded|rolled back))")

# Unconditional benign startup W lines emitted by pinned llama.cpp (fb8774a7)
# on local loopback partial-offload runs with embedded NextN/MTP tensors (blk.40.*).
BENIGN_STARTUP_WARNINGS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:\d+(?:\.\d+)+ )?W srv\s+server_setup: security: "
        r"no API key is set and CORS allows all origins(?:\s+\(see https://\S+\))?$"
    ),
    re.compile(
        r"^(?:\d+(?:\.\d+)+ )?W model has unused tensor blk\.40\.\S+ "
        r"(?:\(size = \d+ bytes\) )?-- ignoring$"
    ),
    re.compile(
        r"^(?:\d+(?:\.\d+)+ )?W resolve_fused_ops: layer \d+ is assigned to device CPU "
        r"but fused top-k mask is assigned to device CUDA\d+"
        r"(?: \(usually due to missing support\)|, disabling fused top-k mask)?$"
    ),
    re.compile(
        r"^(?:\d+(?:\.\d+)+ )?W resolve_fused_ops: fused top-k mask not supported, "
        r"set to disabled$"
    ),
    re.compile(
        r"^(?:\d+(?:\.\d+)+ )?W srv\s+init: chat template supports preserving reasoning, "
        r"it is enabled by default \(may use more tokens, disable via --no-reasoning-preserve\)$"
    ),
)


# ---------------------------------------------------------------- run ------

def plan(env: dict, argv: list[str]) -> dict:
    """What the launcher would start, without starting it."""
    done = subprocess.run([*argv, "--dry-run"], env=env, capture_output=True, text=True, check=False, timeout=600)
    if done.returncode or "{" not in done.stdout:
        raise RuntimeError(f"{argv[0]} --dry-run exited {done.returncode}: {done.stderr[-400:]}")
    return json.loads(done.stdout[done.stdout.index("{"):])


def flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1] if name in argv else ""


def drafter_magic(path: Path) -> str:
    """The four magic bytes of a drafter file: b"GGUF" here, b"DF2P" for a Strata pack."""
    with path.open("rb") as f:
        return f.read(4).decode("latin-1")


def launch(a, name: str, out: Path):
    """(processes, port, GPU layers, ready file) of one arm."""
    env = gate.clean_env() | {"TMPDIR": str(out), "SPLICE_CORE_BIN": str(a.splice_core.resolve())}
    log = out / f"server-{name}.log"
    if name.startswith("Q4"):
        b = argparse.Namespace(**vars(a) | {"out": out, "repo": ROOT, "model": a.strata, "model_name": a.strata.stem,
                                            "venv_python": Path(sys.executable)})
        if name == "Q4-B1":
            return gate.start_managed(b, out, tag=name)[0], a.port, "", None
        b.kv = "fp16"  # matrix wraps worker_bin with --kv-int8 directly below
        env["LS_STRATA_Q4_BIN"] = str(a.worker_bin.resolve())
        if plan(env, [a.splice_bin, "up", str(a.strata)])["kv_cache"]["k"] == "int8":
            b.worker_bin = out / "worker-int8"
            b.worker_bin.write_text(f'#!/bin/sh\nexec "{a.worker_bin.resolve()}" "$@" --kv-int8\n')
            b.worker_bin.chmod(0o755)
        procs, ready = gate.start_plain(b, out)
        return procs, a.plain_port, "", ready

    port = ["--port", str(a.port), "--no-persist-state"]
    if name.startswith("Native"):
        argv = [a.splice_bin, "up", str(a.gguf), *port]
        native = plan(env, argv)["native_candidates"]
        if not native or "--spec-type" in native[0]:
            raise RuntimeError(f"the launcher offers no plain llama-server: {native}")
        if int(flag(native[0], "--ctx-size") or 0) <= panel.LONG_N:
            raise RuntimeError(f"the launcher plans too little context for {panel.LONG_N} tokens: {native[0]}")
        ngl = flag(native[0], "--n-gpu-layers")
        if name == "Native-A1":
            argv = [*native[0], "--port", str(a.port)]
            env |= getattr(splice_cli, "NATIVE_ENV", {})
    else:
        # The drafter takes room from the target's layers, and a layer moved to the CPU can change greedy IDs.
        # So both arms are planned for one card size, and the plain one gives up the drafter's share as well.
        fixed = [str(a.gguf), *port, "--n-ctx", str(N_CTX)]
        # Both DFlash2 arms read 245,760-token prompts through the door, and the door fails a buffered request that
        # outlives --timeout. Its default 300 s is shorter than that prefill (~2,000 s in the passing Native arms);
        # the lease only renews on prefill progress reports, so a 300 s budget expires mid-prompt and the arm dies
        # with HTTP 504 "deadline" and no server-log warning. The Native arms answer the same prompts directly, which
        # is why they pass at the same default.
        budget = ["--timeout", str(LONG_PREFILL_BUDGET_S), "--ready-wait", str(READY_WAIT_S)]
        if name == "DFlash2-A1":
            env["LS_GPU_VRAM_BYTES"] = str(a.vram - a.dflash2.stat().st_size)
            # The door spawns stage0 itself and measures readiness with --respawn-wait, so a cold 19 GB load
            # outlives its 120 s default here too.
            argv = [a.door_bin, "serve", "--model", *fixed, "--metacontroller", "off", *budget,
                    "--respawn-wait", str(READY_WAIT_S)]
        else:
            # --draft-model reaches ls-worker-llamacpp, which loads it through llama.cpp: GGUF only. The DF2P pack is
            # the strata-q4 worker's drafter and fails here with "invalid magic characters: 'DF2P'".
            magic = drafter_magic(a.dflash2)
            if magic != "GGUF":
                raise RuntimeError(f"--dflash2 must be a GGUF drafter for this arm; {a.dflash2} starts with {magic!r}")
            env["LS_GPU_VRAM_BYTES"] = str(a.vram)
            argv = [a.splice_bin, "up", *fixed, *budget,
                    "--draft-spec", "draft-dflash2", "--draft-model", str(a.dflash2)]
        ngl = flag(plan(env, argv)["plan"]["stages"][0]["argv"], "--n-gpu-layers")
    with log.open("wb") as f:
        proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
    return [proc], a.port, ngl, None


def wait_ready(port: int, procs: list, ready: Path | None, timeout: float) -> bool:
    """True when llama-server answers the port itself, False when the door does."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"server pid {p.pid} exited {p.returncode} before it was ready")
        if ready is None or ready.is_file():
            with contextlib.suppress(OSError, ValueError, http.client.HTTPException):
                code, body = gate.http_get_json(port, "/v1/splice/ready", timeout=5)
                if code == 200 and body.get("ready") is True:
                    return False
                if code == 404 and gate.http_get_json(port, "/health", timeout=5)[0] == 200:
                    return True
        time.sleep(0.5)
    raise TimeoutError(f"nothing ready on :{port} within {timeout:.0f} s")


def request(direct: bool, model: str, prompt, cap: int) -> tuple[str, dict]:
    if direct:  # llama-server's OpenAI route leaves out token IDs
        return "/completion", {"prompt": prompt, "n_predict": cap, "temperature": 0, "return_tokens": True}
    key = "prompt" if isinstance(prompt, str) else "prompt_token_ids"
    return "/v1/completions", {"model": model, key: prompt, "max_tokens": cap, "temperature": 0}


def buffered(port: int, timeout: float, direct: bool, *ask) -> dict:
    reply, wall = gate.http_post_json(port, *request(direct, *ask), timeout=timeout)
    if direct:
        got = {"ids": reply["tokens"], "text": reply["content"],
               "finish": "length" if reply["stop_type"] == "limit" else "stop"}
    else:
        choice = reply["choices"][0]
        got = {"ids": choice["token_ids"], "text": choice["text"], "finish": choice["finish_reason"]}
    return got | {"wall_s": round(wall, 3)}


def streamed(port: int, timeout: float, direct: bool, *ask) -> dict:
    path, body = request(direct, *ask)
    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as conn:
        conn.request("POST", path, json.dumps(body | {"stream": True}), {"Content-Type": "application/json"})
        lines = conn.getresponse().read().split(b"\n")
    events = [line[5:].strip() for line in lines if line.startswith(b"data:")]
    rows = [json.loads(e) for e in events if e != b"[DONE]"]
    if direct:
        return {"text": "".join(r.get("content") or "" for r in rows),
                "done": bool(rows) and rows[-1].get("stop") is True}
    return {"text": "".join(r["choices"][0].get("text") or "" for r in rows if r.get("choices")),
            "done": events.count(b"[DONE]") == 1 and events[-1] == b"[DONE]"}


def corpus(a) -> tuple[list, list]:
    """(case, prompt, max tokens) of the long and the short requests."""
    from layersplice.strata_tokenizer_srv import StrataTokenizer

    return (panel.long_requests(StrataTokenizer(a.tokenizer)),
            [(case, panel.SHORT.format(topic), panel.SHORT_GEN) for case, topic in enumerate(panel.TOPICS)])


def build(a) -> str:
    """Names the code an arm ran, so results from two builds are never compared."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

    dirty = "+changes" if git("status", "--porcelain", "--untracked-files=no") else ""
    core = hashlib.sha256(a.splice_core.read_bytes()).hexdigest()[:12]
    return f"{git('rev-parse', 'HEAD')}{dirty} splice-core {core}"


def stop(procs: list) -> None:
    """The launcher stops its workers on SIGTERM. Killing it early would leave them on the card."""
    for p in procs:
        p.terminate()
    for p in procs:
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(timeout=120)
        gate.kill_group(p)


def run_arm(a, name: str, long: list, short: list) -> dict:
    out = a.out / name
    out.mkdir(parents=True)
    row = {"arm": name, "requests": [], "streams": []}
    procs: list = []
    try:
        row["build"] = build(a)
        procs, port, row["layers"], ready = launch(a, name, out)
        direct = row["direct"] = wait_ready(port, procs, ready, a.ready_timeout)
        model = "" if direct else gate.http_get_json(port, "/v1/models")[1]["data"][0]["id"]
        to = (port, a.request_timeout, direct, model)

        def panel_of(kind, cases, repeats):
            for repeat in range(repeats):
                for case, prompt, cap in cases:
                    asked = hashlib.sha256(json.dumps([prompt, cap]).encode()).hexdigest()
                    row["requests"].append({"kind": kind, "case": case, "repeat": repeat, "asked": asked,
                                            **buffered(*to, prompt, cap)})

        panel_of("long", long, 3)
        row["streams"] = [{"case": case, **streamed(*to, prompt, cap)} for case, prompt, cap in long]
        if ARMS[name].short:
            panel_of("short", short, 2)
        if not direct:
            row["stats"] = gate.http_get_json(port, "/v1/splice/stats")[1]
    except Exception as exc:  # one broken arm must not cost the others their time on the card
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        stop(procs)
        (out / "result.json").write_text(json.dumps(row) + "\n")
    return row


def others_on_card(a) -> list[str]:
    apps = [line.split(", ") for line in smi("--query-compute-apps=pid,used_memory,process_name")]
    busy = sum(int(used) for _, used, _ in apps) > a.others_mib
    return [f"pid {pid} holds {used} MiB: {name}" for pid, used, name in apps] if busy else []


def run(a) -> int:
    names = [n.strip() for n in a.arms.split(",") if n.strip()]
    with card_lock(a.lock) as held:
        problems = [] if held else [f"{a.lock} is held by another run"]
        problems += [f"unknown arm {n!r}; choose from {', '.join(ARMS)}" for n in names if n not in ARMS]
        problems += [] if names else ["--arms is empty"]
        need = {"splice_core": True, "tokenizer": True, "strata": any(n.startswith("Q4") for n in names),
                "worker_bin": any(n.startswith("Q4") for n in names),
                "gguf": any(not n.startswith("Q4") for n in names),
                "dflash2": any(n.startswith("DFlash2") for n in names)}
        problems += [f"--{key.replace('_', '-')} is not a file: {getattr(a, key)}" for key, wanted in need.items()
                     if wanted and not (getattr(a, key) and getattr(a, key).is_file())]
        problems += [f"{a.out / n} exists; give a new --out or move it" for n in names if (a.out / n).exists()]
        a.door_bin = shutil.which("splice-door")
        problems += [] if a.door_bin else ["splice-door is not on PATH"]
        try:
            problems += others_on_card(a)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            problems.append(f"nvidia-smi: {exc}")
        a.vram = gpu_budget.probe_vram_bytes()
        problems += [] if a.vram else ["the card's memory cannot be read"]
        if problems:
            print("\n".join(f"not started: {p}" for p in problems))
            return 3
        long, short = corpus(a)
        failed = False
        for name in names:
            row = run_arm(a, name, long, short)
            failed |= "error" in row
            print(f"{name}: {len(row['requests'])} requests answered{'; ' + row['error'] if 'error' in row else ''}",
                  flush=True)
            deadline = time.monotonic() + a.release_timeout
            while left := others_on_card(a):
                if time.monotonic() > deadline:
                    print(f"stopped: {name} is over but {'; '.join(left)}")
                    return 1
                time.sleep(1)
    return int(failed)


# -------------------------------------------------------------- check ------

def is_warning(line: str, allow: list[str] | tuple[str, ...] = ()) -> bool:
    """True when a log line is a non-benign warning not covered by --allow-warning."""
    if not WARNING.search(line):
        return False
    if any(p.search(line) for p in BENIGN_STARTUP_WARNINGS):
        return False
    return not any(re.search(p, line) for p in allow)


def warnings(folder: Path, allow: list[str]) -> tuple[int, list[str]]:
    """(log lines read, warnings among them that no benign or --allow-warning pattern covers)."""
    read, found = 0, []
    for log in sorted(folder.rglob("*.log")):
        for line in log.read_text(errors="replace").splitlines():
            read += 1
            if is_warning(line, allow):
                found.append(f"{log.name}: {line[:200]}")
    return read, found


def compare(ref: dict, row: dict, kind: str) -> tuple[int, list[str]]:
    """(requests that match, the ones that do not) in the order both arms sent them."""
    mine, theirs = ([r for r in arm["requests"] if r["kind"] == kind] for arm in (row, ref))
    good, bad = 0, []
    for m, t in zip(mine, theirs, strict=False):  # a short arm already fails its request count
        where = f"{kind} {m['case']} repeat {m['repeat']}"
        if any(m[k] != t[k] for k in ("case", "repeat", "asked")):
            bad.append(f"{where}: the reference answered another prompt")
        elif any(m[k] != t[k] for k in ("ids", "text", "finish")):
            bad.append(f"{where}: first difference at token {gate.first_divergence(t['ids'], m['ids'])}")
        else:
            good += 1
    return good, bad


def check_arm(name: str, row: dict, folder: Path, allow: list[str]) -> list[str]:
    arm, bad = ARMS[name], []
    if "error" in row:
        bad.append(row["error"])
    counts = Counter(r["kind"] for r in row["requests"])
    bad += [f"{counts[kind]} of {want} {kind} requests answered"
            for kind, want in (("long", LONG), ("short", arm.short)) if counts[kind] != want]
    bad += [f"{r['kind']} {r['case']} repeat {r['repeat']}: no tokens" for r in row["requests"] if not r["ids"]]
    text = {r["case"]: r["text"] for r in reversed(row["requests"]) if r["kind"] == "long"}
    if len(row["streams"]) != STREAMS:
        bad.append(f"{len(row['streams'])} of {STREAMS} streams answered")
    bad += [f"stream {s['case']}: {'differs from the buffered text' if s['done'] else 'cut off'}"
            for s in row["streams"] if not s["done"] or s["text"] != text.get(s["case"])]

    stats = row.get("stats") or {}
    if not isinstance(stats, dict):
        stats = {}
    spec = stats.get("spec") or {}
    if not isinstance(spec, dict):
        spec = {}
    offered, accepted = spec.get("offered", 0), spec.get("accepted", 0)
    # Whole counts only: accepted=Infinity <= offered=Infinity reads as a pass,
    # a fractional or string counter is not a draft count at all.
    if arm.drafts and not (stats.get("mode") == "managed-decode"
                           and type(accepted) is int and type(offered) is int and 0 < accepted <= offered):
        bad.append(f"no managed decode: mode {stats.get('mode')}, {accepted} of {offered} draft tokens accepted")
    if not arm.reference and offered:
        bad.append(f"the reference drafted {offered} tokens")

    read, found = warnings(folder, allow)
    bad += [] if read else ["no server log, so warnings cannot be ruled out"]
    return bad + [f"warning in {line} (x{n})" for line, n in Counter(found).items()]


def check(out: Path, allow: list[str]) -> int:
    rows, problems = {}, []
    for name in ARMS:
        path = out / name / "result.json"
        try:
            rows[name] = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            problems.append(f"{name}: not run ({type(exc).__name__})")
            continue
        problems += [f"{name}: {p}" for p in check_arm(name, rows[name], out / name, allow)]
    if len(builds := sorted({str(r.get("build")) for r in rows.values()})) > 1:
        problems.append(f"the arms ran {len(builds)} different builds: {'; '.join(builds)}")
    for name, arm in ARMS.items():
        if name not in rows or arm.reference not in rows:
            continue
        row, ref = rows[name], rows[arm.reference]
        if row.get("layers") != ref.get("layers"):
            problems.append(f"{name}: {row.get('layers')} GPU layers against {ref.get('layers')} in {arm.reference}")
        for kind, want in (("long", LONG), ("short", arm.short)):
            if want:
                good, bad = compare(ref, row, kind)
                print(f"{name} against {arm.reference}, {kind}: {good}/{want}")
                problems += [f"{name}: {b}" for b in bad]
    print("\n".join([*(f"FAIL {p}" for p in problems), "failed" if problems else "passed: 0 warnings"]))
    return int(bool(problems))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run arms on the card")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--arms", default=",".join(ARMS))
    for flag in ("--strata", "--gguf", "--dflash2", "--tokenizer", "--worker-bin", "--splice-core"):
        r.add_argument(flag, type=Path)
    r.add_argument("--splice-bin", default="splice")
    r.add_argument("--port", type=int, default=18192)
    r.add_argument("--tok-port", type=int, default=18193)
    r.add_argument("--plain-port", type=int, default=18292)
    r.add_argument("--lock", default="/tmp/opus-ns-3090.lock")
    r.add_argument("--others-mib", type=int, default=1024, help="GPU memory other processes may hold")
    r.add_argument("--ready-timeout", type=float, default=3600, help="a zero-flag start loads the model several times")
    r.add_argument("--request-timeout", type=float, default=3600)
    r.add_argument("--release-timeout", type=float, default=120, help="wait for an arm to leave the card")
    c = sub.add_parser("check", help="judge a finished matrix; no GPU")
    c.add_argument("out", type=Path)
    c.add_argument("--allow-warning", action="append", default=[], metavar="REGEX")
    a = p.parse_args(argv)
    if a.cmd == "check":
        return check(a.out, a.allow_warning)
    a.out = a.out.resolve()
    return run(a)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # unwind, so no server outlives this script
    sys.exit(main())
