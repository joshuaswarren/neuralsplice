#!/usr/bin/env python3
"""Does a rooted 8K request on the native llama.cpp worker match an ordinary one? One checkout per run.

    native_root.py arm NAME --repo CHECKOUT --threads N ...   run one checkout's door and worker, write NAME.json
    native_root.py report FILE...                             rooted against ordinary, per run
    native_root.py release FILE...                            drop model files from the file cache
    native_root.py self-test

Run it for a checkout without the batching fix and one with it. Each needs its own built worker and splice-core: the fix
is in both. Needs panel.py from receipts/2026-12-23-rtx3090-q4-short-panel (#333) beside this checkout's receipts.
Run each arm under `flock /tmp/opus-ns-3090.lock` on an otherwise idle card, and `release` the model files afterwards.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT / "tools"), str(ROOT / "layer-splice"),
                str(ROOT / "receipts/2026-12-23-rtx3090-q4-short-panel")]


def requests(tok, panel):
    """An 8,192-token request and its follow-up: a cold prompt, then one that can restore the root."""
    import carry

    _, small, root, cap = carry.targets(tok, panel, long=False)[0]
    longs = panel.long_requests(tok)
    return root, [("turn0", small, cap), ("follow-up", small + longs[1][1][panel.LONG_N:], cap)]


def arm(a):
    import panel
    import verify_strata_3090 as gate
    from layersplice.strata_tokenizer_srv import StrataTokenizer

    a.out.mkdir(parents=True, exist_ok=True)
    native = a.repo.resolve() / "layer-splice/native"
    worker, core = native / "ls-worker-llamacpp", native / "splice-core/zig-out/bin/splice-core"
    root, cases = requests(StrataTokenizer(a.tokenizer), panel)
    result = {"arm": a.name, "rows": [], "n_ctx": a.n_ctx, "threads": a.threads, "vram_bytes": a.vram_bytes,
              "commit": subprocess.check_output(["git", "-C", str(a.repo), "rev-parse", "HEAD"], text=True).strip(),
              "worker_sha256": hashlib.sha256(worker.read_bytes()).hexdigest(),
              "splice_core_sha256": hashlib.sha256(core.read_bytes()).hexdigest()}
    path = a.out / f"{a.name}.json"
    with tempfile.TemporaryDirectory(prefix=f"root-{a.name}-", dir=a.out) as td:
        shim = Path(td, "worker")
        # Without --threads the worker starts one thread per core as soon as a layer stays on the CPU.
        shim.write_text(f'#!/bin/sh\nexec "{worker}" "$@" --threads {a.threads}\n')
        shim.chmod(0o755)
        env = dict(gate.clean_env(), TMPDIR=td, PYTHONPATH=str(a.repo.resolve() / "layer-splice"),
                   LS_LLAMACPP_BIN=str(shim), SPLICE_CORE_BIN=str(core), LS_GPU_VRAM_BYTES=str(a.vram_bytes))
        with (a.out / f"server-{a.name}.log").open("wb") as log:
            proc = subprocess.Popen([sys.executable, "-m", "layersplice.splice_cli", "serve", "--model", str(a.model),
                                     "--splice-only", "--no-persist-state", "--n-ctx", str(a.n_ctx),
                                     "--port", str(a.port)],
                                    env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            result["ready_s"] = round(gate.wait_ready(a.port, [proc], None, timeout_s=900), 1)
            base = {"model": a.model.stem, "temperature": 0}
            for epoch in (1, 2):
                for rooted in (False, True):
                    lease = {"session": "native-root", "root_prefix": root, "root_epoch": epoch} if rooted else {}
                    for case, ids, cap in cases:
                        got = panel.buffered(a.port, {**base, "prompt_token_ids": ids, "max_tokens": cap, **lease})
                        result["rows"].append({"case": case, "rooted": rooted, "epoch": epoch, **got})
                        path.write_text(json.dumps(result))
                        print(a.name, case, "rooted" if rooted else "ordinary", epoch, got["timings"], flush=True)
            result["stats"] = gate.http_get_json(a.port, "/v1/splice/stats")[1]
        finally:
            gate.kill_group(proc)
            path.write_text(json.dumps(result))


def verdicts(rows):
    """Every rooted row against the ordinary answer to the same prompt, and whether it restored the root."""
    ordinary = {}
    for r in rows:
        if not r["rooted"]:
            ordinary.setdefault(r["case"], r["ids"])
    out = []
    for r in rows:
        ref, ids = ordinary[r["case"]], r["ids"]
        at = next((i for i, (x, y) in enumerate(zip(ref, ids)) if x != y), None)
        if at is None and len(ref) != len(ids):
            at = min(len(ref), len(ids))
        out.append({"case": r["case"], "rooted": r["rooted"], "epoch": r["epoch"],
                    "restored": (r.get("timings") or {}).get("restored"), "first_difference": at})
    return out


def report(files):
    for path in files:
        result = json.loads(path.read_text())
        print(f"{result['arm']} at {result['commit'][:8]}")
        for v in verdicts(result["rows"]):
            print("   ", json.dumps(v))


def release(files):
    """Drop clean pages of these files, so they do not push another service's files out of memory."""
    for path in files:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        print("released", path)


def self_test():
    def row(rooted, ids, restored=None):
        return {"case": "turn0", "rooted": rooted, "epoch": 1, "ids": ids, "timings": {"restored": restored}}

    got = verdicts([row(False, [1, 2, 3, 4]), row(False, [1, 2, 3, 4]), row(True, [1, 2, 3, 9], False),
                    row(True, [1, 2], True)])
    assert [v["first_difference"] for v in got] == [None, None, 3, 2]
    assert [v["restored"] for v in got] == [None, None, False, True]
    with tempfile.NamedTemporaryFile() as f:
        f.write(b"x" * 4096)
        f.flush()
        release([f.name])
        assert Path(f.name).read_bytes() == b"x" * 4096
    print("PASS native root self-test")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("arm")
    r.add_argument("name")
    for flag in ("--repo", "--model", "--tokenizer", "--out"):
        r.add_argument(flag, type=Path, required=True)
    r.add_argument("--threads", type=int, required=True)
    r.add_argument("--vram-bytes", type=int, required=True,
                   help="memory the layer budget may use; give every arm the same, because #337 also changes the budget")
    r.add_argument("--n-ctx", type=int, default=262144, help="the retest used 262144")
    r.add_argument("--port", type=int, default=18192)
    for name in ("report", "release"):
        sub.add_parser(name).add_argument("files", type=Path, nargs="+")
    sub.add_parser("self-test")
    a = p.parse_args()
    if a.cmd == "arm":
        arm(a)
    elif a.cmd == "self-test":
        self_test()
    else:
        {"report": report, "release": release}[a.cmd](a.files)


if __name__ == "__main__":
    main()
