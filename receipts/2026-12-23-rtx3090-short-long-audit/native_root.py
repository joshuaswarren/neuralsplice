#!/usr/bin/env python3
"""Does a rooted 8K request on the native llama.cpp worker match an ordinary one? One checkout per run.

    native_root.py arm NAME --repo CHECKOUT --threads N ...   run one checkout's door and worker, write NAME.json
    native_root.py report FILE...                             rooted against ordinary, per run
    native_root.py release FILE...                            drop model files from the file cache
    native_root.py self-test

A follow-up has two ordinary answers. Resumed from the cache, it is cut where the first prompt ended; read fresh, it is
cut like a rooted one. So a rooted row is judged against the fresh read, and the cached one is reported beside it.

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


def requests(tok, panel, long=False):
    """An 8,192-token request, or the 240K one, and its follow-up: a cold prompt, then one that can restore the root."""
    import carry

    _, prompt, root, cap = carry.targets(tok, panel, long)[-1]
    longs = panel.long_requests(tok)
    return root, [("turn0", prompt, cap), ("follow-up", prompt + longs[1][1][panel.LONG_N:], cap)]


def arm(a):
    import panel
    import verify_strata_3090 as gate
    from layersplice.strata_tokenizer_srv import StrataTokenizer

    a.out.mkdir(parents=True, exist_ok=True)
    native = a.repo.resolve() / "layer-splice/native"
    worker, core = native / "ls-worker-llamacpp", native / "splice-core/zig-out/bin/splice-core"
    root, cases = requests(StrataTokenizer(a.tokenizer), panel, a.long)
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
            turn0, follow_up = cases
            for epoch in (1,) if a.long else (1, 2):  # a fresh 240K read takes 6 to 8 minutes, and a pass needs three
                for how, (case, ids, cap) in (("fresh", turn0), ("cached", follow_up), ("fresh", follow_up),
                                              ("rooted", turn0), ("rooted", follow_up)):
                    if how == "fresh":  # a prompt with another first token leaves nothing to resume from
                        panel.buffered(a.port, {**base, "prompt_token_ids": ids[1:65], "max_tokens": 1})
                    lease = ({"session": "native-root", "root_prefix": root, "root_epoch": epoch}
                             if how == "rooted" else {})
                    got = panel.buffered(a.port, {**base, "prompt_token_ids": ids, "max_tokens": cap, **lease})
                    result["rows"].append({"case": case, "how": how, "epoch": epoch, **got})
                    path.write_text(json.dumps(result))
                    print(a.name, case, how, epoch, got.get("timings"), flush=True)
            result["stats"] = gate.http_get_json(a.port, "/v1/splice/stats")[1]
        finally:
            gate.kill_group(proc)
            path.write_text(json.dumps(result))


def first_difference(ref, ids):
    at = next((i for i, (x, y) in enumerate(zip(ref, ids)) if x != y), None)
    return min(len(ref), len(ids)) if at is None and len(ref) != len(ids) else at


def verdicts(rows):
    """Where each answer first differs from the first fresh read of its prompt, and from the first cached one."""
    refs = {}
    for r in rows:
        refs.setdefault((r["case"], r["how"]), r["ids"])
    out = []
    for r in rows:
        fresh, cached = refs.get((r["case"], "fresh")), refs.get((r["case"], "cached"))
        v = {"case": r["case"], "how": r["how"], "epoch": r["epoch"],
             "restored": (r.get("timings") or {}).get("restored"),
             "from_fresh": first_difference(fresh, r["ids"]) if fresh is not None else "no reference"}
        if cached is not None:
            v["from_cached"] = first_difference(cached, r["ids"])
        out.append(v)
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
    def row(case, how, ids, restored=None):
        return {"case": case, "how": how, "epoch": 1, "ids": ids, "timings": {"restored": restored}}

    got = verdicts([row("turn0", "fresh", [1, 2, 3, 4]), row("follow-up", "cached", [5, 6, 7]),
                    row("follow-up", "fresh", [5, 6, 8]), row("turn0", "rooted", [1, 2, 3, 9], False),
                    row("follow-up", "rooted", [5, 6, 8], True), row("turn0", "rooted", [1, 2], False)])
    assert [v["from_fresh"] for v in got] == [None, 2, None, 3, None, 2]
    assert [v.get("from_cached", "none sent") for v in got] == ["none sent", None, 2, "none sent", 2, "none sent"]
    assert [v["restored"] for v in got] == [None, None, None, False, True, False]
    assert verdicts([row("follow-up", "cached", [5])])[0]["from_fresh"] == "no reference"  # an arm that stopped early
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
    r.add_argument("--long", action="store_true", help="the 240K request with a 241,664-token root, one pass")
    r.add_argument("--threads", type=int, required=True)
    r.add_argument("--vram-bytes", type=int, required=True,
                   help="memory the layer budget may use; give every arm the same, as #337 also changes the budget")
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
