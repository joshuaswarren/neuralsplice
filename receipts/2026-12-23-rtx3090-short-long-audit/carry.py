#!/usr/bin/env python3
"""Does a carry of undrafted rounds explain the Q4 explicit-root mismatch? One arm per run.

    carry.py arm NAME --kind plain|managed [--long] ...   run one arm, write NAME.json
    carry.py report PLAIN MANAGED...                      first differing token against the carry
    carry.py self-test

A managed arm sends short requests until the door's log says the next request starts with the wanted number of
undrafted rounds (0 to 4), then sends the target request, with and without a root. The carry reported is the one the
target request really had: the undrafted rounds at the start of its own logged widths.

Needs panel.py from receipts/2026-12-23-rtx3090-q4-short-panel (#333) in the same checkout, and a splice-core built with
reflex-log.patch. Never ship that build. Run each arm under `flock /tmp/opus-ns-3090.lock` on an otherwise idle card.
"""
import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "layer-splice"),
                str(ROOT / "receipts/2026-12-23-rtx3090-q4-short-panel")]

LOG = re.compile(r"^reflex-log next=(\d+) widths=(\d*)$", re.M)
SMALL_N, SMALL_ROOT = 8192, 4096  # roots on the worker's 4096-token prompt batches
TRIES = 200


def carry_of(widths):
    return len(widths) - len(widths.lstrip("0"))


def rounds(files):
    """(next, widths) of every request logged so far."""
    return [(int(n), w) for f in files() for n, w in LOG.findall(f.read_text(errors="replace"))]


def targets(tok, panel, long):
    """The panel's parser request, whole, and cut down to 8K with the same opening and question."""
    _, ids, cap = panel.long_requests(tok)[0]
    ask = 256  # tokens kept from the end: the question
    small = ids[:SMALL_N - ask] + ids[-ask:]
    out = [("8k", small, SMALL_ROOT, cap)]
    return [*out, ("240k", ids, panel.ROOT_N, cap)] if long else out


def arm(a):
    import panel
    import verify_strata_3090 as gate
    from layersplice.strata_tokenizer_srv import StrataTokenizer

    a.repo, a.model_name, a.venv_python = ROOT, a.model.stem, Path(sys.executable)
    a.out.mkdir(parents=True, exist_ok=True)
    tok = StrataTokenizer(a.tokenizer)
    result = {"arm": a.name, "kind": a.kind, "rows": [], "skipped": [],
              "worker_sha256": hashlib.sha256(a.worker_bin.read_bytes()).hexdigest()}
    path = a.out / f"{a.name}.json"
    base = {"model": a.model_name, "temperature": 0}
    with tempfile.TemporaryDirectory(prefix=f"carry-{a.name}-", dir=a.out) as td:
        tmp, ready = Path(td), None
        if a.kind == "managed":
            port = a.port
            procs, server_log = gate.start_managed(a, tmp, tag=a.name)
        else:
            port, server_log = a.plain_port, None
            shim = tmp / "worker-int8"
            shim.write_text(f'#!/bin/sh\nexec "{a.worker_bin.resolve()}" "$@" --kv-int8\n')
            shim.chmod(0o755)
            a.worker_bin = shim
            procs, ready = gate.start_plain(a, tmp)

        def logs():
            return sorted(tmp.glob("splice-*/*.log")) + [server_log]

        def send(label, ids, cap, root):
            extra = {"session": "carry", "root_prefix": root, "root_epoch": len(result["rows"]) + 1} if root else {}
            got = panel.buffered(port, {**base, "prompt_token_ids": ids, "max_tokens": cap, **extra})
            row = {"case": label, "rooted": bool(root), **got}
            if a.kind == "managed":
                row["next"], row["widths"] = rounds(logs)[-1]
                row["carry"] = carry_of(row["widths"])
            result["rows"].append(row)
            path.write_text(json.dumps(result))
            print(a.name, label, "rooted" if root else "ordinary", "carry", row.get("carry"), flush=True)

        try:
            result["ready_s"] = round(gate.wait_ready(port, procs, ready, timeout_s=900), 1)
            for label, ids, root, cap in targets(tok, panel, a.long):
                if a.kind == "plain":
                    send(label, ids, cap, None)
                    continue
                for want in (0, 2) if label == "240k" else range(5):
                    for use_root in (None, root):
                        for i in range(TRIES):
                            # A cooldown gives one token a round, so where a short answer stops sets what is left of it.
                            panel.buffered(port, {**base, "prompt": panel.SHORT.format(panel.TOPICS[i % 12]),
                                                  "max_tokens": 24 + i % 61})
                            if rounds(logs)[-1][0] == want:
                                send(label, ids, cap, use_root)
                                break
                        else:
                            result["skipped"].append([label, want, bool(use_root)])
                            print(a.name, label, "no request left a carry of", want, flush=True)
        finally:
            for p in procs:
                gate.kill_group(p)
            for log in tmp.glob("splice-*/*.log"):
                (a.out / f"{a.name}-{log.name}").write_bytes(log.read_bytes())
            path.write_text(json.dumps(result))


def verdicts(plain, managed):
    """One row per target request: its carry and where it first differs from plain decode."""
    want = {r["case"]: r["ids"] for r in plain["rows"]}
    out = []
    for r in managed["rows"]:
        ref = want[r["case"]]
        at = next((i for i, (x, y) in enumerate(zip(ref, r["ids"])) if x != y), None)
        if at is None and len(ref) != len(r["ids"]):
            at = min(len(ref), len(r["ids"]))
        out.append({"case": r["case"], "rooted": r["rooted"], "carry": r["carry"], "first_difference": at})
    return out


def report(a):
    plain = json.loads(a.plain.read_text())
    for path in a.managed:
        managed = json.loads(path.read_text())
        print(f"{managed['arm']} against {plain['arm']}")
        for v in verdicts(plain, managed):
            print("   ", json.dumps(v))
        for label, want, rooted in managed["skipped"]:
            print(f"    not run: {label} carry {want} {'rooted' if rooted else 'ordinary'}")
    return 0


def self_test():
    assert [carry_of(w) for w in ("", "7", "007070", "0000")] == [0, 0, 2, 4]
    with tempfile.TemporaryDirectory() as td:
        log = Path(td, "door.log")
        log.write_text("noise\nreflex-log next=0 widths=777\ndoor: x\nreflex-log next=2 widths=0077000\n")
        assert rounds(lambda: [log]) == [(0, "777"), (2, "0077000")]
    row = {"case": "8k", "rooted": True, "carry": 2}
    plain = {"rows": [{"case": "8k", "ids": [1, 2, 3, 4]}]}
    for ids, at in (([1, 2, 3, 4], None), ([1, 2, 3, 9], 3), ([1, 2, 3], 3)):
        assert verdicts(plain, {"rows": [{**row, "ids": ids}]})[0]["first_difference"] == at
    print("PASS carry self-test")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("arm")
    r.add_argument("name")
    r.add_argument("--kind", choices=("managed", "plain"), required=True)
    r.add_argument("--long", action="store_true", help="also run the 240K request, at carries 0 and 2")
    for flag in ("--model", "--tokenizer", "--worker-bin", "--splice-core", "--out"):
        r.add_argument(flag, type=Path, required=True)
    r.add_argument("--splice-bin", default="splice")
    r.add_argument("--port", type=int, default=18192)
    r.add_argument("--tok-port", type=int, default=18193)
    r.add_argument("--plain-port", type=int, default=18292)
    c = sub.add_parser("report")
    c.add_argument("plain", type=Path)
    c.add_argument("managed", type=Path, nargs="+")
    sub.add_parser("self-test")
    a = p.parse_args()
    if a.cmd == "self-test":
        return self_test()
    return report(a) if a.cmd == "report" else arm(a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
