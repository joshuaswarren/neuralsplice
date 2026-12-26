#!/usr/bin/env python3
"""Strata INT8 KV on a real GPU: exact tokens within the format, and the KV memory it saves.

    python3 tools/verify_strata_int8_kv.py --check --model PACK.strata --worker ls-worker-strata-q4   # is the card free?
    python3 tools/verify_strata_int8_kv.py --model PACK.strata --worker ls-worker-strata-q4 --out DIR

Runs the worker four times, one at a time: fp16 and int8, each plain (--no-draft) and managed (DFlash2). Every run answers
two questions about the same 245,760-token root, and one of them twice. Plain asks 0, 1, 0 and managed asks 1, 0, 1, so
each question is answered once on a cold prefix and at least once on a reused one.

Must hold, separately for each format: every answer to a question is identical, the first prefill reuses nothing and the
later ones reuse the whole root, drafts are accepted, and the worker's KV pool is the size the launcher predicts.

Reported, never gated: how fp16 and int8 differ. Their KV rounds differently, so their tokens may. "forced" feeds the fp16
answer to the int8 model and counts the positions where it would have chosen the same token.

Strata fills free VRAM with experts, so a smaller KV pool can leave the card's total unchanged. Read kv_pool_gib,
experts_on_card and root_snapshot_bytes, not only peak_mib.

The worker parks a root in host RAM only while 10 GiB stays free, on top of a locked PLE table. A host that cannot spare
both should use --ple-io mmap, which leaves the table unlocked: slower if it is paged out, but the same data.

The script takes --lock itself (do not wrap it in flock), starts only when other processes hold less than --others-mib of
the card, and never stops them. Exit: 0 all checks hold, 1 a check failed, 3 not started.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "layer-splice"))
from layersplice import auto_router, llama_kv, mailbox
from verify_strata_3090 import first_divergence, prefill_rows

RESET, MANAGED = 16 | 128, 0x100000  # COMMIT | RESET
CHUNK = 4096  # the worker's largest prefill chunk; a root on this boundary is reused whole
WIDTH = 7
GIB = 1 << 30
KV_LINE = re.compile(r"kv_format=(\w+) elastic_kv_full=([\d.]+) GiB")
EXPERTS = re.compile(r"experts (\d+) VRAM \(([\d.]+) GiB\), (\d+) host")
SNAP = re.compile(r"snap n=(\d+) bytes=(\d+) tier=(device|host|disk)")
REFUSED = re.compile(r"snap n=\d+ .*(?:rejected=\w+|tier=miss)")
HEADER = "<|im_start|>user\nReference material:\n"
QUESTIONS = ("Write a detailed 100-item checklist for testing this material.",
             "Explain, step by step and at length, how the parts of this material work together.")


def smi(*query: str) -> list[str]:
    out = subprocess.run(["nvidia-smi", *query, "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def host_memory() -> tuple[int, int]:
    """MemAvailable and MemTotal in bytes."""
    text = Path("/proc/meminfo").read_text()
    return tuple(int(re.search(rf"{key}:\s+(\d+)", text)[1]) << 10 for key in ("MemAvailable", "MemTotal"))


def ram_needed(a, total: int) -> int:
    """Host RAM for the PLE table and one parked fp16 root (ls_q4_host_snap_limit in native/ls_q4_images.h)."""
    root = llama_kv.strata_kv_pool_bytes(auto_router.profile_strata(a.model), a.root_tokens, "fp16")
    root += GIB // 2  # recurrent and drafter state
    parked = max(2 * root, root + min(10 * GIB, total // 4))
    return parked + (Path(a.ple).stat().st_size if a.ple_io == "ram" else 0)


def preflight(a) -> list[str]:
    """Everything that would make a run fail or disturb someone else, as readable problems."""
    problems = [f"{name} not found: {path}" for name, path in
                (("model", a.model), ("worker", a.worker), ("ple", a.ple), ("draft", a.draft), ("tokenizer", a.tokenizer))
                if not path or not Path(path).is_file()]
    if a.root_tokens % CHUNK or not 0 < a.root_tokens <= a.n_ctx - 2048:
        problems.append(f"--root-tokens must be a multiple of {CHUNK} and leave 2048 tokens of --n-ctx")
    if Path(a.worker).is_file():
        caps = subprocess.run([a.worker, "--capabilities"], capture_output=True, text=True, check=False).stdout
        if "cap=kv_precision supported (fp16, int8)" not in caps:
            problems.append("the worker was built before int8 KV; rebuild ls-worker-strata-q4")
    try:
        apps = [row.split(", ") for row in smi("-i", str(a.gpu), "--query-compute-apps=pid,used_memory,process_name")]
        if sum(int(used) for _, used, _ in apps) > a.others_mib:
            problems.append("the card is in use: " + "; ".join(f"pid {pid} {used} MiB {name}" for pid, used, name in apps))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        problems.append(f"nvidia-smi: {exc}")
    if a.ple and Path(a.ple).is_file() and Path(a.model).is_file():
        avail, total = host_memory()
        need = ram_needed(a, total)
        if avail < need:
            hint = "; --ple-io mmap needs less" if a.ple_io == "ram" else ""
            problems.append(f"host RAM: {avail / GIB:.1f} GiB available, {need / GIB:.1f} needed{hint}")
    return problems


@contextlib.contextmanager
def card_lock(path: str):
    with open(path, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


class CardMemory:
    """The card's used MiB, sampled five times a second."""

    def __init__(self, gpu: int):
        self.now = self.peak = 0
        self.proc = subprocess.Popen(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=subprocess.PIPE, text=True)
        self.first = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()
        if not self.first.wait(10):
            raise RuntimeError("nvidia-smi gave no memory reading")

    def _read(self):
        for line in self.proc.stdout:
            self.now = int(line)
            self.peak = max(self.peak, self.now)
            self.first.set()

    def close(self):
        self.proc.terminate()
        self.proc.wait()


class Worker:
    def __init__(self, a, kv: str, arm: str):
        self.session = f"int8kv-{kv}-{arm}-{os.getpid()}"
        self.log = Path(a.out) / f"worker-{kv}-{arm}.log"
        ready = Path(a.out) / f"ready-{kv}-{arm}"
        ready.unlink(missing_ok=True)
        self.w = mailbox.ChannelWriter.create(self.session, "in", (1, a.n_ctx), "u32")
        mailbox.ChannelWriter.create(self.session, "out", (1, 512), "u32")
        draft = ["--no-draft"] if arm == "plain" else ["--draft-model", a.draft]
        with self.log.open("wb") as f:
            self.proc = subprocess.Popen(
                [a.worker, "--model", a.model, "--ple-gguf", a.ple, "--ple-io", a.ple_io,
                 "--tokenizer", a.tokenizer, *draft, "--kv", kv,
                 "--n-ctx", str(a.n_ctx), "--device", str(a.gpu), "--vram-reserve-mib", str(a.vram_reserve_mib),
                 "--session", self.session, "--chan-in", "in", "--chan-out", "out", "--ready-file", str(ready)],
                stdout=f, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + a.load_timeout
            while not ready.exists():
                if self.proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"worker did not start, see {self.log}: {self.log.read_text()[-400:]}")
                time.sleep(0.2)
            ready.unlink()
            self.r = mailbox.ChannelReader.open(self.session, "out", timeout_s=60)
        except BaseException:
            self.close()
            raise

    def send(self, ids: list[int], flags: int = 0) -> None:
        self.w.send_frame(struct.pack(f"<{len(ids)}I", *ids), (1, len(ids)), flags, 600 * 10**9)

    def recv(self) -> list[int]:
        frame = self.r.recv_frame(deadline_ns=1800 * 10**9)[0]
        return list(struct.unpack(f"<{len(frame) // 4}I", frame))

    def prefill(self, prompt: list[int]) -> tuple[int, dict]:
        """The first token, and what the worker says it reused."""
        self.send([0], RESET)
        self.send(prompt)
        first = self.recv()[0]
        pos, reused, ms = prefill_rows(self.log.read_text(errors="replace"))[-1]
        if pos != len(prompt):
            raise RuntimeError(f"worker prefilled {pos} of {len(prompt)} tokens")
        return first, {"reused": reused, "prefill_ms": ms}

    def answer(self, prompt: list[int], count: int, managed: bool) -> dict:
        first, row = self.prefill(prompt)
        ids, offered, accepted = [first], 0, 0
        start = time.monotonic()
        while len(ids) < count:
            if managed:
                self.send([ids[-1], WIDTH], MANAGED)
                ids += self.recv()
                stats = self.recv()
                offered, accepted = offered + stats[0], accepted + stats[1]
            else:
                self.send([ids[-1]])
                ids += self.recv()
        return row | {"ids": ids[:count], "offered": offered, "accepted": accepted, "decode_s": round(time.monotonic() - start, 3)}

    def forced(self, prompt: list[int], given: list[int]) -> list[int]:
        """This model's own choice at each position of someone else's answer."""
        chosen = [self.prefill(prompt)[0]]
        for token in given[:-1]:
            self.send([token])
            chosen += self.recv()
        return chosen

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        mailbox.destroy(self.session)


def run_arm(a, kv: str, arm: str, prompts: list[list[int]], reference: dict | None) -> dict:
    card = CardMemory(a.gpu)
    res: dict = {"idle_mib": card.now}
    try:
        worker = Worker(a, kv, arm)
        try:
            res["ready_mib"] = card.now
            res["requests"] = [{"question": q} | worker.answer(prompts[q], a.gen, arm == "managed")
                               for q in ((0, 1, 0) if arm == "plain" else (1, 0, 1))]
            if reference:
                given = {r["question"]: r["ids"] for r in reference["requests"]}
                res["forced"] = [sum(x == y for x, y in zip(worker.forced(prompts[q], given[q]), given[q], strict=True))
                                 for q in (0, 1)]
            res["peak_mib"] = card.peak
        finally:
            worker.close()
        deadline = time.monotonic() + 60
        while card.now > res["idle_mib"] + 256:
            if time.monotonic() > deadline:
                raise RuntimeError(f"the card still holds {card.now} MiB, {res['idle_mib']} before this run")
            time.sleep(0.5)
    finally:
        card.close()
    text = worker.log.read_text(errors="replace")
    # A unified-memory GPU has no elastic KV and logs no pool; that fails the pool check instead of the run.
    fmt, pool = m.groups() if (m := KV_LINE.search(text)) else ("", 0)
    on_card, card_gib, on_host = EXPERTS.search(text).groups()
    size, tier = next((row[1:] for row in SNAP.findall(text) if int(row[0]) == a.root_tokens), (0, "none"))
    return res | {
        "kv_format": fmt, "kv_pool_gib": float(pool), "root_snapshot_bytes": int(size), "root_snapshot_tier": tier,
        "snapshots_refused": len(REFUSED.findall(text)), "experts_on_card": int(on_card),
        "experts_on_host": int(on_host), "experts_card_gib": float(card_gib),
    }


def evaluate(arms: dict, predicted_gib: dict, root_tokens: int) -> tuple[dict, dict]:
    """Checks that must hold, and the comparison between formats that is only reported."""
    checks, notes = {}, {}
    for kv in ("fp16", "int8"):
        plain, managed = arms[f"{kv}-plain"], arms[f"{kv}-managed"]
        differ = []
        for q in (0, 1):
            rows = [(arm, i, r["ids"]) for arm, res in (("plain", plain), ("managed", managed))
                    for i, r in enumerate(res["requests"]) if r["question"] == q]
            differ += [{"question": q, "arm": arm, "request": i, "first_divergence": at} for arm, i, ids in rows[1:]
                       if (at := first_divergence(rows[0][2], ids)) is not None]
        checks[f"{kv}_exact"] = not differ
        checks[f"{kv}_reuse"] = all([r["reused"] for r in res["requests"]] == [0, root_tokens, root_tokens]
                                    for res in (plain, managed))
        checks[f"{kv}_drafted"] = all(0 < r["accepted"] <= r["offered"] for r in managed["requests"])
        # The pool is mapped in 2 MiB pages, 4 tensors for each of 10 layers, and logged to 0.01 GiB.
        checks[f"{kv}_pool"] = all(res["kv_format"] == kv and abs(res["kv_pool_gib"] - predicted_gib[kv]) <= 0.1
                                   for res in (plain, managed))
        if differ:
            notes[f"{kv}_differences"] = differ
    fp16, int8 = arms["fp16-plain"], arms["int8-plain"]
    answer = {kv: {r["question"]: r["ids"] for r in res["requests"]} for kv, res in (("fp16", fp16), ("int8", int8))}
    notes |= {
        "predicted_pool_gib": {kv: round(v, 3) for kv, v in predicted_gib.items()},
        "pool_saved_gib": round(fp16["kv_pool_gib"] - int8["kv_pool_gib"], 2),
        "experts_gained_on_card": int8["experts_on_card"] - fp16["experts_on_card"],
        "fp16_vs_int8_first_divergence": [first_divergence(answer["fp16"][q], answer["int8"][q]) for q in (0, 1)],
        "int8_agrees_when_forced": f"{sum(int8['forced'])}/{sum(len(answer['fp16'][q]) for q in (0, 1))}",
    }
    return checks, notes


def build_prompts(a) -> list[list[int]]:
    """A root of exactly --root-tokens from this checkout's tracked text, then each question."""
    from layersplice.strata_tokenizer_srv import StrataTokenizer

    tok = StrataTokenizer(Path(a.tokenizer))
    root = tok.tokenize(HEADER)
    names = subprocess.run(["git", "ls-files", "*.md", "*.py", "*.zig", "*.cpp", "*.h"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.splitlines()
    for name in sorted(n for n in names if "receipts/" not in n):
        if len(root) >= a.root_tokens:
            break
        root += tok.tokenize((ROOT / name).read_text(errors="replace"), parse_special=False)
    if len(root) < a.root_tokens:
        raise SystemExit(f"tracked text gives only {len(root)} tokens")
    return [root[: a.root_tokens] + tok.tokenize(f"\n\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n") for q in QUESTIONS]


def sibling(model: str, *patterns: str) -> str:
    """The same neighbours the worker would pick for itself, made explicit so the result names them."""
    files = sorted(p for p in Path(model).parent.glob("*") if p.is_file())
    return next((str(p) for pattern in patterns for p in files if pattern in p.name.lower()), "")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--worker", required=True)
    p.add_argument("--ple", default="", help="default: beside the model")
    p.add_argument("--draft", default="", help="default: beside the model")
    p.add_argument("--tokenizer", default="", help="default: beside the model")
    p.add_argument("--out", default="strata-int8-kv")
    p.add_argument("--check", action="store_true", help="report whether a run could start, and stop")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--lock", default="/tmp/opus-ns-3090.lock")
    p.add_argument("--others-mib", type=int, default=1024)
    p.add_argument("--ple-io", choices=("ram", "mmap"), default="ram", help="ram locks the PLE table, as serving does")
    p.add_argument("--root-tokens", type=int, default=245_760)
    p.add_argument("--n-ctx", type=int, default=262_144)
    p.add_argument("--gen", type=int, default=128)
    p.add_argument("--vram-reserve-mib", type=int, default=4000)
    p.add_argument("--load-timeout", type=float, default=900)
    a = p.parse_args(argv)
    a.ple = a.ple or sibling(a.model, "ple-q8_0.gguf", "ple-q8.gguf", "ple-q4.gguf", "ple")
    a.draft = a.draft or sibling(a.model, "dflash2-q8", "dflash2_q8", "dflash2")
    a.tokenizer = a.tokenizer or sibling(a.model, "tokenizer.json")

    with card_lock(a.lock) as held:
        problems = ([] if held else [f"{a.lock} is held by another run"]) + preflight(a)
        for problem in problems:
            print(f"not ready: {problem}")
        if problems or a.check:
            print("ready" if not problems else "not started")
            return 3 if problems else 0

        Path(a.out).mkdir(parents=True, exist_ok=True)
        a.worker = str(Path(a.worker).resolve())
        profile = auto_router.profile_strata(a.model)
        predicted = {kv: llama_kv.strata_kv_pool_bytes(profile, a.n_ctx, kv) / GIB for kv in ("fp16", "int8")}
        prompts = build_prompts(a)
        arms: dict = {}
        for kv in ("fp16", "int8"):
            for arm in ("plain", "managed"):
                print(f"{kv} {arm} ...", flush=True)
                reference = arms["fp16-plain"] if (kv, arm) == ("int8", "plain") else None
                arms[f"{kv}-{arm}"] = run_arm(a, kv, arm, prompts, reference)
                (Path(a.out) / "arms.json").write_text(json.dumps(arms, indent=1) + "\n")  # survives a later crash
        checks, notes = evaluate(arms, predicted, a.root_tokens)
        result = {
            "ok": all(checks.values()), "checks": checks, "notes": notes, "arms": arms,
            "settings": {k: getattr(a, k) for k in ("root_tokens", "n_ctx", "gen", "vram_reserve_mib", "ple_io")},
            "card": smi("-i", str(a.gpu), "--query-gpu=name,driver_version,memory.total")[0],
            "files": {Path(f).name: Path(f).stat().st_size for f in (a.model, a.ple, a.draft)},
            "worker_sha256": hashlib.sha256(Path(a.worker).read_bytes()).hexdigest(),
            "prompt_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        }
    (Path(a.out) / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"ok": result["ok"], "checks": checks, "notes": notes}, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # unwind, so the worker never outlives this script
    sys.exit(main())
