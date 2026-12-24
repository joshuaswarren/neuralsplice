"""Exercise the serve ABI with small deterministic arithmetic workers, not hardware benchmarks."""
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layersplice import mailbox as mb


def run(binary):
    session = f"arms{os.getpid()}"
    calls = Counter()
    stop = threading.Event()
    errors = []
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        address = f'127.0.0.1:{sock.getsockname()[1]}'
    args = [binary, 'serve', '--listen', address, '--session', session, '--in', 'in0',
            '--out', 'out0', '--timeout', '4', '--metacontroller', 'online', '--spec-k', '2',
            '--meta-max-k', '2', '--draft-op', '--model', 'test"model']
    stages = ['source'] + ['draft', 'moe_shared', 'moe_routed', 'sampler'] * 2
    channels = []
    for i, role in enumerate(stages):
        a = 'u32:1x128' if role in ('source', 'draft') else 'fp32:1x128x1'
        b = 'u32:1x128' if role in ('sampler', 'draft') else 'fp32:1x128x1'
        channels.extend([f'in{i}:{a}', f'out{i}:{b}'])
        if i:
            args += ['--component-arm', f'{role}:in{i}:out{i}']
    args += ['--chans', ';'.join(channels)]

    def worker(i, role):
        reader = mb.ChannelReader.open(session, f'in{i}', timeout_s=3)
        writer = mb.ChannelWriter.attach(session, f'out{i}', timeout_s=3)
        def send(data, shape, flags=0):
            writer.send_frame(data.tobytes(), shape, flags, 2_000_000_000)
        try:
            while not stop.is_set():
                try:
                    data, shape, flags, _ = reader.recv_frame(100_000_000)
                except TimeoutError:
                    continue
                if flags & mb.FLAG_COMMIT:
                    continue
                calls[i] += 1
                ids = np.frombuffer(data, np.uint32)
                h = np.frombuffer(data, np.float32)
                if role == 'draft':
                    anchor, k = map(int, ids) if flags & mb.FLAG_DRAFT else (int(ids[-1]), 1)
                    out = np.arange(anchor+1, anchor+k+1, dtype=np.uint32)
                    send(out, (1, k))
                elif role == 'source':
                    send(ids.astype(np.float32), (1, ids.size, 1), flags)
                elif role == 'moe_shared':
                    send(h * 2, shape, flags)
                elif role == 'moe_routed':
                    assert flags & 64
                    original, _, _, _ = reader.recv_frame(1_000_000_000)
                    x = np.frombuffer(original, np.float32)
                    assert np.array_equal(h, x * 2)
                    send(h - x + 1, shape, flags & ~64)
                else:
                    out = h if flags & mb.FLAG_VERIFY else h[-1:]
                    send(out.astype(np.uint32), (1, len(out)), flags)
                    if flags & mb.FLAG_SEND_LOGITS:
                        send(np.ones(len(out), np.float16), (1, len(out)))
        except Exception as exc:
            errors.append(exc)
        finally:
            reader.close()
            writer.close()

    threads = [threading.Thread(target=worker, args=(i, r)) for i, r in enumerate(stages)]
    try:
        with subprocess.Popen(args) as door:
            try:
                mb.ChannelReader.open(session, 'out8', timeout_s=3).close()
                # The door creates its channels before it listens.
                for attempt in range(100):
                    try:
                        socket.create_connection(tuple(address.split(':')), timeout=3).close()
                        break
                    except ConnectionRefusedError:
                        if attempt == 99:
                            raise
                        time.sleep(0.05)
                for thread in threads:
                    thread.start()
                # This sampler supplies IDs, not pieces. The request must fail without poisoning KV.
                url = f"http://{address}/v1/completions"
                try:
                    urllib.request.urlopen(url, json.dumps(dict(prompt_token_ids=[7, 3], max_tokens=4,
                                                             temperature=0, stop="x")).encode(), timeout=8)
                except urllib.error.HTTPError as exc:
                    assert exc.code == 502 and json.load(exc)["error"] == "detokenize"
                else:
                    raise AssertionError("stop without pieces must not be silently ignored")
                with urllib.request.urlopen(f'http://{address}/v1/models', timeout=3) as models:
                    assert json.load(models)['data'][0]['id'] == 'test"model'
                for seed in range(6):
                    body = dict(prompt_token_ids=[7, seed], max_tokens=24, temperature=0)
                    url = f'http://{address}/v1/completions'
                    with urllib.request.urlopen(url, json.dumps(body).encode(), timeout=8) as r:
                        assert json.load(r)['choices'][0]['token_ids'] == list(range(seed+1, seed+25))
                # Stages 0-4 are the primary chain (source + arm-A
                # draft/moe_shared/moe_routed/sampler); stage 5 is the
                # alternate draft arm the router alternates rounds onto.
                # Stages 6-8 register a second moe/sampler arm set but are
                # hotswap standbys — no round is routed to them here.
                assert not errors and all(calls[i] for i in range(6)), (errors, calls)
                print('PASS component routing:', calls)
            finally:
                door.terminate()
    finally:
        stop.set()
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=2)
                assert not thread.is_alive(), calls
        mb.destroy(session)
        if errors:
            raise errors[0]


if __name__ == '__main__':
    run(sys.argv[1])
