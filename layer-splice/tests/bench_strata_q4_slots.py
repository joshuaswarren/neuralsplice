"""Greedy token IDs and decode rate of ls-worker-strata-q4 at --slots 1, 2, 4 and 8.

Every prompt first runs alone on a --slots 1 worker, over the same records
splice-core sends. Then each --slots N worker runs N prompts of different
lengths together: a slot joins three steps after the one before it, rows go out
in reverse slot order, and a second pass puts other prompts in the used slots.
Every slot must return the IDs of the lone run.

--planted takes a worker built with -DLS_Q4_PLANT_SLOT_MIXUP, which runs one
batched step with two slots' KV exchanged. That worker must fail the comparison
at every N > 1, or the comparison proves nothing.

    make -C layer-splice/native ls-worker-strata-q4 STRATA_SRC=... STRATA_Q4_BUILD=...
    python layer-splice/tests/bench_strata_q4_slots.py --worker layer-splice/native/ls-worker-strata-q4 \
        --planted PLANTED_WORKER --tokenizer tokenizer.json --text README.md --out receipt.json \
        -- --model PACK.strata --no-draft --n-ctx 16384
"""

from __future__ import annotations

import argparse
import json
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layersplice import mailbox as mb

SLOT_COUNTS = (1, 2, 4, 8)
# 1024 is the worker's prompt chunk on Blackwell: three prompts cross it.
PROMPT_TOKENS = (23, 1500, 130, 511, 64, 1025, 257, 2100)
RESET = mb.FLAG_COMMIT | mb.FLAG_RESET
NO_SLOT = 0xFFFFFFFF


class Worker:
    """One worker process and its two LSP1 channels."""

    def __init__(self, binary: str, slots: int, args: list[str], timeout_s: float = 600.0):
        self.slots = slots
        self.session = f"q4slots-{uuid.uuid4().hex[:12]}"
        self.tx = None
        self.out = None
        self.rx = None
        self.dir = None
        self.log = None
        self.proc = None
        try:
            self.tx = mb.ChannelWriter.create(self.session, "in", (1, 65536), "u32")
            self.out = mb.ChannelWriter.create(self.session, "out", (1, 65536), "u32")
            self.rx = mb.ChannelReader.open(self.session, "out")
            self.dir = tempfile.TemporaryDirectory()
            ready = Path(self.dir.name) / "ready"
            self.log = (Path(self.dir.name) / "log").open("w+")
            cmd = [binary, "--session", self.session, "--chan-in", "in", "--chan-out", "out",
                   "--ready-file", str(ready), *args]
            if slots > 1:
                cmd += ["--slots", str(slots)]
            self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
            end = time.monotonic() + timeout_s
            while not ready.exists():
                if self.proc.poll() is not None or time.monotonic() > end:
                    tail = self.tail()
                    raise RuntimeError(f"worker --slots {slots} did not become ready:\n{tail}")
                time.sleep(0.05)
        except BaseException:
            self.close()
            raise

    def tail(self) -> str:
        self.log.flush()
        return Path(self.log.name).read_text()[-4000:]

    def send(self, words: list[int], shape: tuple[int, ...], flags: int) -> None:
        self.tx.send_frame(struct.pack(f"={len(words)}I", *words), shape, flags, 60_000_000_000)

    def recv(self) -> list[int]:
        for _ in range(300):
            try:
                body = self.rx.recv_frame(1_000_000_000)[0]
                return list(struct.unpack(f"={len(body) // 4}I", body))
            except TimeoutError:
                if self.proc.poll() is not None:
                    break
        raise RuntimeError(f"worker --slots {self.slots} sent no reply:\n{self.tail()}")

    def reset(self, slot: int) -> None:
        if self.slots == 1:
            self.send([NO_SLOT], (1, 1, 0), RESET)
        else:
            self.send([NO_SLOT, slot], (1, 2, 0), RESET | mb.FLAG_SLOTS)

    def prefill(self, slot: int, ids: list[int]) -> int:
        if self.slots == 1:
            self.send(ids, (1, len(ids), 0), 0)
            return self.recv()[0]
        self.send([slot, *ids], (1, len(ids) + 1, 0), mb.FLAG_SLOTS)
        return self.rows([slot])[0]

    def step(self, slots: list[int], ids: list[int]) -> list[int]:
        if self.slots == 1:
            self.send(ids, (1, 1, 0), 0)
            return [self.recv()[0]]
        self.send([w for row in zip(slots, ids, strict=True) for w in row], (len(slots), 2, 0), mb.FLAG_SLOTS)
        return self.rows(slots)

    def rows(self, slots: list[int]) -> list[int]:
        got = self.recv()
        if got[0::3] != slots:
            raise RuntimeError(f"reply names slots {got[0::3]}, asked for {slots}")
        return got[1::3]

    def gpu_mib(self) -> int | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return None
        apps = dict(line.split(",") for line in out.splitlines() if "," in line)
        return int(apps[str(self.proc.pid)]) if str(self.proc.pid) in apps else None

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        for ch in (self.tx, self.out, self.rx):
            if ch is not None:
                ch.close()
        self.tx = self.out = self.rx = None
        if self.log is not None:
            self.log.close()
            self.log = None
        for name in ("in", "out"):
            mb.destroy(self.session, name)
        mb.destroy(self.session)
        if self.dir is not None:
            root = Path(self.dir.name)
            for fname in ("log", "ready"):
                try:
                    (root / fname).unlink()
                except FileNotFoundError:
                    pass
            try:
                root.rmdir()
                self.dir._finalizer.detach()
            except OSError:
                self.dir.cleanup()
            self.dir = None

    def __enter__(self) -> Worker:
        return self

    def __exit__(self, *_) -> None:
        self.close()


def generate(worker: Worker, prompts: list[list[int]], gen: int,
             stagger: int = 0) -> tuple[list[list[int]], list[float]]:
    """Prompt i runs in slot i and joins at step i * stagger. Returns the IDs and the time of each step
    that had every slot in it."""
    out: list[list[int]] = [[] for _ in prompts]
    full: list[float] = []
    step = 0
    while any(len(o) < gen for o in out):
        for i, ids in enumerate(prompts):
            if step == i * stagger:
                worker.reset(i)
                out[i].append(worker.prefill(i, ids))
        live = [i for i in reversed(range(len(prompts))) if 0 < len(out[i]) < gen]
        if live:
            t0 = time.perf_counter()
            got = worker.step(live, [out[i][-1] for i in live])
            if len(live) == len(prompts):
                full.append(time.perf_counter() - t0)
            for i, tok in zip(live, got, strict=True):
                out[i].append(tok)
        step += 1
    return out, full


def lone_runs(binary: str, args: list[str], prompts: list[list[int]], gen: int) -> list[list[int]]:
    with Worker(binary, 1, args) as w:
        return [generate(w, [p], gen)[0][0] for p in prompts]


def min_gen_for_slots(n: int) -> int:
    """Minimum generated tokens so stagger=3 reaches batched_steps==2 in pass 1 (out of phase
    by 3 tokens, past shared leading chat tokens) and runs >= 2 full n-slot steps per pass."""
    return 2 if n == 1 else max(7, (n - 1) * 3 + 3)


MIN_GEN = min_gen_for_slots(max(SLOT_COUNTS))


def mismatches(worker: Worker, prompts: list[list[int]], lone: list[list[int]], gen: int) -> list[dict]:
    """Two staggered passes over the slots; the second gives every slot another prompt."""
    n = worker.slots
    need = min_gen_for_slots(n)
    if gen < need:
        raise ValueError(f"gen must be at least {need} for slots={n} (got {gen})")
    first = list(range(n))
    bad = []
    for name, pick in (("fresh", first), ("reused", [len(prompts) - 1 - i for i in first])):
        got, full = generate(worker, [prompts[i] for i in pick], gen, stagger=3)
        if not full:
            raise RuntimeError(f"pass {name!r} at slots={n} ran no full-batch decode step (gen={gen})")
        for slot, i in enumerate(pick):
            if got[slot] != lone[i]:
                at = next(t for t, (a, b) in enumerate(zip(got[slot], lone[i], strict=True)) if a != b)
                bad.append({"pass": name, "slot": slot, "prompt": i, "prompt_tokens": len(prompts[i]),
                            "token": at, "got": got[slot][at], "alone": lone[i][at]})
    return bad


def text_prompts(tokenizer: str, text: str) -> list[list[int]]:
    from layersplice.strata_tokenizer_srv import StrataTokenizer

    encode = StrataTokenizer(Path(tokenizer)).tokenize
    body = encode(Path(text).read_text())
    head, tail = encode("<|im_start|>user\n"), encode("\nExplain the text above.<|im_end|>\n<|im_start|>assistant\n")
    prompts, at = [], 0
    for n in PROMPT_TOKENS:
        take = n - len(head) - len(tail)
        if at + take > len(body):
            raise SystemExit(f"{text} is too short for the prompts")
        prompts.append(head + body[at:at + take] + tail)
        at += take
    return prompts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", required=True)
    ap.add_argument("--planted")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--out")
    ap.add_argument("args", nargs="*", help="worker arguments, after --")
    a = ap.parse_args()
    if a.gen < MIN_GEN:
        ap.error(f"--gen must be at least {MIN_GEN} so staggered multi-slot parity and the planted fault are exercised")
    prompts = text_prompts(a.tokenizer, a.text)
    lone = lone_runs(a.worker, a.args, prompts, a.gen)
    report: dict = {"prompt_tokens": [len(p) for p in prompts], "generated": a.gen, "worker_args": a.args,
                    "lone_ids": lone, "slots": {}, "planted": {}}
    ok = True
    for n in SLOT_COUNTS:
        with Worker(a.worker, n, a.args) as w:
            bad = mismatches(w, prompts, lone, a.gen)
            rates = []
            for trial in range(5):
                got, full = generate(w, prompts[:n], a.gen)
                if not full:
                    raise RuntimeError(f"timing run at slots={n} ran no full-batch decode step (gen={a.gen})")
                for slot in range(n):
                    if got[slot] != lone[slot]:
                        at = next(t for t, (x, y) in enumerate(zip(got[slot], lone[slot], strict=True)) if x != y)
                        bad.append({"pass": f"timed-{trial}", "slot": slot, "prompt": slot,
                                    "prompt_tokens": len(prompts[slot]), "token": at,
                                    "got": got[slot][at], "alone": lone[slot][at]})
                rates.append(n / statistics.median(full))
            row = {"mismatches": bad, "decode_tok_s": [round(r, 2) for r in rates],
                   "decode_tok_s_median": round(statistics.median(rates), 2), "gpu_mib": w.gpu_mib()}
        ok &= not bad
        report["slots"][n] = row
        checked = 7 * n
        print(f"slots={n}: {checked - len(bad)}/{checked} identical, {row['decode_tok_s_median']} tok/s in all, "
              f"{row['gpu_mib']} MiB", flush=True)
        for m in bad:
            print(f"  {m}", flush=True)
    for n in SLOT_COUNTS[1:] if a.planted else ():
        with Worker(a.planted, n, a.args) as w:
            bad = mismatches(w, prompts, lone, a.gen)
        ok &= bool(bad)
        report["planted"][n] = bad
        print(f"planted slots={n}: {'caught' if bad else 'NOT CAUGHT'}, {len(bad)} slot runs differ", flush=True)
    report["pass"] = ok
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
