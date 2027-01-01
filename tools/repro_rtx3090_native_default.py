#!/usr/bin/env python3
"""Minimal reproducer for the RTX 3090 retest regression in the native
default start (issue #663, "Default native: three starts and coding
follow-up parity", retested commit b7d047b6).

The external retest starts `splice up <Qwen4-35B IQ4_XS .gguf>` with zero
flags three times and then replays a 245,760-token history whose follow-up
asks for code. Every start must serve that history on the arm the default
start picks, with the plain reference's tokens. On the retested build all
three starts deterministically exec plain llama-server with the planner's
8192 default context, so the first 245,760-token request is refused:
HTTP 400, exceed_context_size_error, n_ctx=8192. No coding completion ever
runs, so the parity gate fails incomplete.

Two modes:

plan  (default; no GPU and no model files needed) rebuild the retested
      model's metadata as a header-only GGUF, present the planner with the
      retest card's shape (24 GiB VRAM, nothing else loaded), and run the
      launcher's own `--dry-run` the way zero flags plan it. Fails while
      the default start cannot size a context for the 240K class, naming
      the commit and the code sites; passes once a default start serves
      the 240K class again. Run it at b7d047b6^ and at b7d047b6 to see the
      behavior flip: the parent offers the managed door in an admission
      race; b7d047b6 makes the plain 8192 server the only default arm.

live  (on the RTX 3090, with the real GGUF)
      python3 tools/repro_rtx3090_native_default.py live \
          --model /path/Qwen4-35B-A3B-IQ4_XS.gguf [--starts 3]
      Zero-flag starts, exactly as `splice up` plans them, then one
      completion whose prompt exceeds any context the plan could name.
      A start that answers with HTTP 400 exceed_context_size_error and
      n_ctx=8192 reproduces the issue; a start that serves it refutes it.
      --starts 3 replays the retest's three starts.

Exit codes: 0 the default start can serve the 240K class (regression
absent/fixed); 1 it cannot (the issue reproduces); 2 the reproducer could
not run (bad input, launcher never became ready).

Receipt (schema rtx3090-native-default/1) goes to stdout and --out.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "layer-splice")]
from layersplice import auto_router, splice_cli
from layersplice.auto_router import is_iq4_xs

SCHEMA = "rtx3090-native-default/1"
ISSUE = "joshuaswarren/neuralsplice#663"
CASE = "Default native: three starts and coding follow-up parity"
BREAK_REPORT = "https://gist.github.com/wjarka/2b59912554fb0513dc6a6a2a01677413/889b0affdff3cd031129028f626c735fc268eb69"
RETEST_COMMIT = "b7d047b624281971c2bc7dd6629eb21ea2e9bc8f"

# The retested artifact's metadata (the 12-27 report's read-only diagnostic)
# and the card it ran on.
RETEST_META = {
    "arch": "qwen4exp",
    "file_type": 30,                # IQ4_XS
    "blocks": 41,                   # 40 trunk layers + 1 NextN
    "nextn_predict_layers": 1,      # embedded MTP -> the context gate closes
    "recurrent_mask": [True, True, True, False] * 10 + [True],
    "context_length": 1_048_576,
    "model_bytes": 32_036_540_704,
}
RETEST_VRAM = 24 << 30           # RTX 3090: 24 GiB, retest ran on an idle card
RETEST_CTX = 245_760             # the coding follow-up's history (gpu_budget.CONTEXT_240K)
KV_PRECISIONS = ("fp16", "int8")  # q8_0 KV is what the plan auto-selects


# ------------------------------------------------------------- fixture ----

def _kv_str(key: str, value: str) -> bytes:
    kb, vb = key.encode(), value.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) \
        + struct.pack("<Q", len(vb)) + vb


def _kv_u32(key: str, value: int) -> bytes:
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, value)


def _kv_bools(key: str, values: list[bool]) -> bytes:
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IIQ", 9, 7, len(values)) \
        + bytes(1 if v else 0 for v in values)


def write_retest_gguf(path: Path) -> Path:
    """A header-only GGUF with the retested model's metadata: enough for the
    planner, which reads keys and sizes, never tensors."""
    arch = RETEST_META["arch"]
    kvs = [
        _kv_str("general.architecture", arch),
        _kv_u32(f"{arch}.block_count", RETEST_META["blocks"]),
        _kv_u32(f"{arch}.nextn_predict_layers", RETEST_META["nextn_predict_layers"]),
        _kv_bools(f"{arch}.attention.recurrent_layers", RETEST_META["recurrent_mask"]),
        _kv_u32(f"{arch}.context_length", RETEST_META["context_length"]),
        _kv_u32(f"{arch}.embedding_length", 2048),
        _kv_u32(f"{arch}.attention.head_count", 16),
        _kv_u32(f"{arch}.attention.head_count_kv", 2),
        _kv_u32(f"{arch}.attention.key_length", 256),
        _kv_u32(f"{arch}.feed_forward_length", 512),
        _kv_u32(f"{arch}.vocab_size", 248_320),
        _kv_u32("general.file_type", RETEST_META["file_type"]),
    ]
    header = struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs))
    path.write_bytes(header + b"".join(kvs))
    return path


# --------------------------------------------------------------- plan -----

def git(*args: str) -> str:
    done = subprocess.run(["git", "-C", str(ROOT), *args],
                          capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else ""


def breaker_commit() -> str | None:
    """The commit that made the plain llama-server the default start's only
    arm for recurrent GGUFs. Empty on trees older than that change."""
    found = git("log", "--format=%H %s", "-S", "recurrent chat: using plain llama-server",
                "--", "layer-splice/layersplice/splice_cli.py")
    return found.splitlines()[-1] if found else None


def code_sites() -> dict:
    """Line numbers of the two sites whose interaction is the regression, in
    the tree this reproducer runs against."""
    sites = {}
    src = (ROOT / "layer-splice/layersplice/splice_cli.py").read_text().splitlines()
    for n, line in enumerate(src, 1):
        if "has_draft = managed or candidates or draft" in line:
            sites["draft_gate"] = f"layer-splice/layersplice/splice_cli.py:{n}"
        elif "fixed_native = commands[0]" in line:
            sites["plain_handoff"] = f"layer-splice/layersplice/splice_cli.py:{n}"
        elif "if zero_flag_ctx and" in line and "not has_draft" in line:
            sites["context_gate"] = f"layer-splice/layersplice/splice_cli.py:{n}"
    return sites


class Card3090:
    """Stub the probes to the retest card's shape and the retest artifact's
    size for the duration of one planner run."""

    def __init__(self, tmp: Path, model: Path):
        self._saved: list = []
        self.tool = tmp / "tool"
        self.tool.write_text("#!/bin/sh\nexit 0\n")
        self.tool.chmod(0o755)
        self._model = model
        self._real_getsize = os.path.getsize
        self._real_which = splice_cli.shutil.which

    def __enter__(self):
        def fake_getsize(path, *a, **k):
            try:
                if os.path.samefile(path, self._model):
                    return RETEST_META["model_bytes"]
            except OSError:
                pass
            return self._real_getsize(path, *a, **k)

        def fake_which(name, *a, **k):
            if name == "llama-server":
                return None  # find_llama_server already names the one arm
            return self._real_which(name, *a, **k)

        def fake_engines():
            return {"llamacpp": {"spawnable": True, "kind": "bin", "verify": True,
                                 "kv_precisions": KV_PRECISIONS}}

        self._saved = [
            (splice_cli, "find_splice_core", splice_cli.find_splice_core,
             lambda: str(self.tool)),
            (splice_cli, "find_llama_server", splice_cli.find_llama_server,
             lambda: str(self.tool)),
            (splice_cli, "find_tokenizer", splice_cli.find_tokenizer,
             lambda: ("", "")),
            (splice_cli, "collect_draft_candidates", splice_cli.collect_draft_candidates,
             lambda *a: []),
            (splice_cli.shutil, "which", splice_cli.shutil.which, fake_which),
            (auto_router, "probe_engines", auto_router.probe_engines, fake_engines),
            (splice_cli.gpu_budget, "probe_vram_bytes", splice_cli.gpu_budget.probe_vram_bytes,
             lambda: RETEST_VRAM),
            (splice_cli.gpu_budget, "probe_free_vram_bytes",
             splice_cli.gpu_budget.probe_free_vram_bytes, lambda: RETEST_VRAM),
            (splice_cli.gpu_budget, "probe_unified_memory",
             splice_cli.gpu_budget.probe_unified_memory, lambda: None),
            (os.path, "getsize", os.path.getsize, fake_getsize),
        ]
        for obj, name, _, repl in self._saved:
            setattr(obj, name, repl)
        return self

    def __exit__(self, *exc):
        for obj, name, real, _ in reversed(self._saved):
            setattr(obj, name, real)
        return False


def planned_start(model: Path, tmp: Path) -> tuple[dict, str]:
    """What zero flags plan for the retest artifact on the retest card:
    (the dry-run document, the launcher's stderr)."""
    err, out = io.StringIO(), io.StringIO()
    with Card3090(tmp, model):
        old_path = os.environ.get("PATH")
        os.environ["PATH"] = str(tmp)  # no second llama-server from PATH
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = splice_cli.main(["serve", "--model", str(model), "--dry-run",
                                      "--no-persist-state"])
        finally:
            if old_path is not None:
                os.environ["PATH"] = old_path
    if rc != 0:
        raise RuntimeError(f"planner exited {rc}: {err.getvalue()[-400:]}")
    return json.loads(out.getvalue()), err.getvalue()


def argv_flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1] if name in argv else ""


def receipt(name: str, a, **rows) -> dict:
    body = {
        "schema": SCHEMA, "mode": name, "issue": ISSUE, "case": CASE,
        "report": BREAK_REPORT, "retested_commit": RETEST_COMMIT,
        "tree_head": git("rev-parse", "HEAD") or None,
        "breaker_commit": breaker_commit(),
        "code_sites": code_sites(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    body.update(rows)
    text = json.dumps(body, indent=2) + "\n"
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    sys.stdout.write(text)
    return body


def cmd_plan(a) -> int:
    with tempfile.TemporaryDirectory(prefix="repro-3090-native-") as tmp:
        tmp = Path(tmp)
        model = write_retest_gguf(tmp / "Qwen4-35B-A3B-IQ4_XS.gguf")
        p = auto_router.profile_gguf(str(model))
        doc, _ = planned_start(model, tmp)

        stage = doc["plan"]["stages"][0]["argv"]
        context = int(argv_flag(stage, "--n-ctx"))
        native0 = doc["native_candidates"][0]
        native_ctx = int(argv_flag(native0, "--ctx-size"))
        fixed = doc.get("fixed_native")

        rows = {
            "profile": {
                "arch": p.arch, "quant": p.quant_name, "file_type": p.file_type,
                "nextn_layers": p.nextn_layers,
                "recurrent_state": getattr(p, "recurrent_state", None),
                "is_recurrent": p.is_recurrent, "is_iq4_xs": is_iq4_xs(p),
            },
            "planned_context": context,
            "native_reference_context": native_ctx,
            "handoff": ("deterministic plain llama-server (fixed_native)"
                        if fixed else "admission race: the door may win"),
            "door_offered": bool(doc.get("door")),
            "serves_240k": context >= RETEST_CTX and native_ctx >= RETEST_CTX,
        }
        body = receipt("plan", a, **rows)

        if rows["serves_240k"]:
            print(f"PASS: a zero-flag default start plans {context} tokens; "
                  f"the 240K coding follow-up can run.", file=sys.stderr)
            return 0

        print(
            f"FAIL: the zero-flag default start plans {context} tokens "
            f"(native reference {native_ctx}); the retest's {RETEST_CTX}-token "
            f"coding follow-up cannot run. {rows['handoff']}.\n"
            f"This is {ISSUE} as retested at {RETEST_COMMIT[:12]}.\n"
            f"Mechanics: {body['code_sites'].get('draft_gate', 'the draft gate')} "
            f"counts this model's embedded MTP (qwen4exp, nextn_predict_layers="
            f"{p.nextn_layers}) as a drafter, so the zero-flag IQ4_XS context step "
            f"({body['code_sites'].get('context_gate', 'the context gate')}) never "
            f"promotes the {context}-token default; the recurrent plain handoff "
            f"({body['code_sites'].get('plain_handoff', 'the handoff')}) then execs "
            f"llama-server --ctx-size {native_ctx} directly.\n"
            f"Commit that flipped the default start to the plain handoff: "
            f"{body['breaker_commit'] or '(older than this tree)'}",
            file=sys.stderr)
        return 1


# --------------------------------------------------------------- live -----

def wait_ready(port: int, timeout: float) -> str | None:
    """Something answers the port, or the reason the wait gave up. The plain
    handoff serves /health itself; a door may name another path, so any
    stable HTTP answer counts as ready and the completion request judges."""
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return None
        except urllib.error.HTTPError as exc:
            if exc.code < 500:
                return None  # a server is on the port; ask it directly
        except OSError:
            pass
        time.sleep(2.0)
    return f"no ready server on {port} within {timeout:.0f}s"


def ask(port: int, prompt: str) -> tuple[int, str]:
    """(HTTP status, body) of one greedy completion."""
    body = json.dumps({"prompt": prompt, "n_predict": 16, "temperature": 0}).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion", data=body,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=1200) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace")


def launcher(model: str, port: int, log: Path) -> subprocess.Popen:
    """One zero-flag default start, exactly what `splice up MODEL` runs."""
    code = ("import sys; from layersplice.splice_cli import main; "
            "sys.exit(main(sys.argv[1:]))")
    env = os.environ | {"PYTHONPATH": str(ROOT / "layer-splice")
                        + (os.pathsep + os.environ["PYTHONPATH"]
                           if os.environ.get("PYTHONPATH") else "")}
    return subprocess.Popen(
        [sys.executable, "-c", code, "serve", "--model", model, "--port", str(port)],
        cwd=str(ROOT), env=env, stdout=log.open("ab"), stderr=subprocess.STDOUT,
        start_new_session=True)


def cmd_live(a) -> int:
    model = a.model
    if not Path(model).is_file():
        print(f"no such model: {model}", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="repro-3090-native-live-") as tmp:
        tmp = Path(tmp)
        doc, _ = planned_start(Path(model), tmp)
        stage = doc["plan"]["stages"][0]["argv"]
        planned = int(argv_flag(stage, "--n-ctx"))
        native0 = doc["native_candidates"][0]
        native_ctx = int(argv_flag(native0, "--ctx-size"))
        fixed = doc.get("fixed_native")

        # A prompt the plan cannot name a context for on the retested build.
        prompt = "parse_records " * a.request_words
        starts = []
        for start in range(a.starts):
            log = tmp / f"start-{start}.log"
            port = a.port + start
            proc = launcher(model, port, log)
            try:
                problem = wait_ready(port, a.ready_timeout)
                if problem:
                    raise RuntimeError(f"start {start}: {problem}")
                status, body = ask(port, prompt)
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=60)
            rejected = status == 400 and "exceed_context_size_error" in body
            starts.append({"start": start, "http_status": status,
                           "rejected_context": rejected,
                           "error": body[:400] if rejected else body[:120],
                           "log": str(log)})
            print(f"start {start}: HTTP {status}"
                  + (" exceed_context_size_error" if rejected else ""), file=sys.stderr)

        every_rejected = bool(starts) and all(s["rejected_context"] for s in starts)
        rows = {
            "model": model, "planned_context": planned,
            "native_reference_context": native_ctx,
            "handoff": ("deterministic plain llama-server (fixed_native)"
                        if fixed else "admission race: the door may win"),
            "request_words": a.request_words, "starts": starts,
            "reproduced": every_rejected,
        }
        receipt("live", a, **rows)
        if every_rejected:
            print(f"FAIL reproduced: all {len(starts)} zero-flag start(s) rejected the "
                  f"request with exceed_context_size_error (planned n_ctx={planned}). "
                  f"This is {ISSUE} at {RETEST_COMMIT[:12]}.", file=sys.stderr)
            return 1
        print("PASS: a zero-flag default start served the request; the regression "
              "is not present on this build.", file=sys.stderr)
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    plan = sub.add_parser("plan", help="planner-level repro (no GPU or model needed)")
    plan.add_argument("--out", type=Path)
    live = sub.add_parser("live", help="zero-flag starts + one over-context request, on the card")
    live.add_argument("--model", required=True)
    live.add_argument("--port", type=int, default=8190)
    live.add_argument("--starts", type=int, default=1,
                      help="how many zero-flag starts to replay (the retest used 3)")
    live.add_argument("--request-words", type=int, default=30_000,
                      help="prompt size in words; ~40k tokens, above the 8192 default "
                           "and far below the 245,760-token history")
    live.add_argument("--ready-timeout", type=float, default=900.0)
    live.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    try:
        return cmd_plan(a) if a.mode == "plan" else cmd_live(a)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"reproducer could not run: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
