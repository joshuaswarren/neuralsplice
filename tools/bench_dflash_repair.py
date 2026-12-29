#!/usr/bin/env python3
"""ABBA for an already built ls-worker-strata-q4 and its real DFlash2 assets.

Example (prompt file is a JSON array of nonempty token-ID arrays):
  python tools/bench_dflash_repair.py --worker ./ls-worker-strata-q4 \
      --model model.strata --draft-model draft.gguf --prompts prompts.json \
      -- --tokenizer tokenizer.json --ple-gguf ple.gguf
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "layer-splice"))
from layersplice import mailbox as mb

SAMPLE_MANAGED = 1 << 21  # lsp1.h
CAN_SAMPLE_MANAGED = 1 << 15
TIMEOUT_NS = 120_000_000_000


def words(raw):
    return struct.unpack(f"<{len(raw) // 4}I", raw)


def run_arm(args, prompts, extra, repair, top_p):
    session = f"df2-repair-{uuid.uuid4().hex[:12]}"
    writer = mb.ChannelWriter.create(session, "in", (1, max(map(len, prompts)) + 16), "u32")
    mb.ChannelWriter.create(session, "out", (1, 1, 524288), "u32").close()
    reader = mb.ChannelReader.open(session, "out", timeout_s=5)

    def send(ids, flags=0):
        writer.send_frame(struct.pack(f"<{len(ids)}I", *ids), (1, len(ids)), flags, TIMEOUT_NS)

    def recv():
        return reader.recv_frame(TIMEOUT_NS)

    def generate(ids):
        send([0xFFFFFFFF], mb.FLAG_COMMIT | mb.FLAG_RESET)
        send(ids, mb.FLAG_SEND_LOGITS if top_p else 0)
        data, _, flags, _ = recv()
        out = list(words(data))
        vocab = 0
        if top_p:
            if not flags & CAN_SAMPLE_MANAGED:
                raise RuntimeError("worker did not admit sampled DFlash2")
            _, shape, _, _ = recv()
            # Use the same target argmax as the fixed first anchor in both
            # arms; sampling and timing start at the following token.
            vocab = shape[2]
        offered = accepted = repairs = rounds = verify_us = 0
        rng = random.Random(args.seed)
        t0 = time.perf_counter()
        for _ in range(args.tokens - 1):
            remaining = args.tokens - len(out)
            if remaining <= 0 or flags >> 16:
                break
            k = min(args.depth, remaining - 1)
            request = [out[-1], k]
            if top_p:
                request.extend(words(struct.pack("<ddQI", 1.0, top_p, rng.getrandbits(64), vocab)))
            send(request, mb.FLAG_MANAGED | (SAMPLE_MANAGED if top_p else 0))
            data, _, flags, _ = recv()
            if flags & mb.FLAG_MANAGED_DONE != mb.FLAG_MANAGED_DONE:
                raise RuntimeError("missing managed acknowledgement")
            chunk = words(data)
            stats = words(recv()[0])
            at = stats[6] if len(stats) == 7 else 0
            if len(chunk) != stats[1] + 1 + bool(at):
                raise RuntimeError("managed stats do not describe the reply")
            offered += stats[0]
            accepted += stats[1]
            verify_us += stats[4]
            repairs += bool(at)
            rounds += 1
            eog = flags >> 16
            out.extend(chunk if not eog else chunk[:eog])
        return out, (offered, accepted, repairs, rounds, verify_us, len(out) - 1, time.perf_counter() - t0)

    try:
        with tempfile.TemporaryFile() as log:
            argv = [args.worker, "--model", args.model, "--draft-model", args.draft_model,
                    "--session", session, "--chan-in", "in", "--chan-out", "out", *extra,
                    "--dflash-repair", "on" if repair else "off"]
            proc = subprocess.Popen(argv, stdout=log, stderr=log)
            try:
                generate(prompts[0])  # identical warmup, outside timing
                returns = [generate(p) for p in prompts]
                send([0], mb.FLAG_COMMIT | mb.FLAG_END_OF_SESSION)
                if proc.wait(timeout=30):
                    raise RuntimeError("worker exited unsuccessfully")
            except Exception:
                proc.terminate()
                log.seek(0)
                sys.stderr.write(log.read().decode(errors="replace")[-6000:])
                raise
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=10)
    finally:
        reader.close()
        writer.close()
        mb.destroy(session)
    ids, runs = zip(*returns, strict=True)
    o, a, r, n, v, tokens, wall = map(sum, zip(*runs, strict=True))
    if not o or not n:
        raise RuntimeError("no DFlash proposals recorded")
    return ids, {"accept": a / n, "repairs": r, "verify_ms": v / n / 1000, "tok_s": tokens / wall}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--draft-model", required=True)
    cli.add_argument("--prompts", type=Path, required=True)
    cli.add_argument("--blocks", type=int, default=3)
    cli.add_argument("--tokens", type=int, default=128)
    cli.add_argument("--depth", type=int, choices=range(3, 8), default=7)
    cli.add_argument("--seed", type=int, default=17)
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    args = cli.parse_args(argv[:cut])
    prompts = json.loads(args.prompts.read_text())
    if not prompts or not all(prompts) or args.tokens < 4 or args.blocks < 1:
        cli.error("nonempty prompts and positive ABBA work are required")
    for p in (0.0, 0.6):
        refs, pairs = {}, []
        for block in range(args.blocks):
            sample = []
            for repair in (False, True, True, False):
                ids, data = run_arm(args, prompts, argv[cut + 1:], repair, p)
                key = repair if p else False  # greedy parity is across both arms
                if refs.setdefault(key, ids) != ids:
                    raise RuntimeError("token parity or sampled within-arm reproducibility failed")
                sample.append(data)
                print(json.dumps(dict(top_p=p, block=block, repair=repair, **data)), flush=True)
            pairs.append(sample)
        for field in ("accept", "verify_ms", "tok_s"):
            a = statistics.median((r[0][field] + r[3][field]) / 2 for r in pairs)
            b = statistics.median((r[1][field] + r[2][field]) / 2 for r in pairs)
            print(f"top_p={p:g} {field}: {a:.4f} -> {b:.4f} (paired arm medians)")
        if not sum(r[1]["repairs"] + r[2]["repairs"] for r in pairs):
            print(f"top_p={p:g}: no repair opportunities observed in this panel")


if __name__ == "__main__":
    main()
