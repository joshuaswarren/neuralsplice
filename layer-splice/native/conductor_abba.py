"""Matched resident HTTP benchmark. Run under the GPU lock, from native/.

LLAMA_BUILD=... python3 conductor_abba.py TARGET.gguf DFLASH.gguf --output panel.json --negative-control
"""
import argparse
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from test_managed_live import CHAT, mb, tokenize, worker_argv

LIMIT = 128
STATIC = [f'k{k}' for k in range(1, 8)]
ARMS = ['plain', *STATIC, 'reflex', 'conductor']
ORDER = ARMS + ARMS[::-1]
CORE = 'splice-core/zig-out/bin/splice-core'


def panel():
    source = Path('econ_gate.h').read_text()
    manual = Path('lsp1.h').read_text() + '\\nImplementation:\\n' + '\\n'.join(Path('lsp1.c').read_text().splitlines()[:180])
    return {
        'code-edit': 'Return this complete header with WINDOW changed to 32. Preserve comments and formatting.\n' + source,
        'code-new': 'Implement a Python LRU cache with a TTL per key, a monotonic clock, and pytest tests for eviction.',
        'json-schema': 'Produce a JSON schema for a train ticket with origin, destination, date, passengers, and fares. '
                       'Require the applicable fields and reject additional properties. Output only JSON.',
        'json-tools': 'Emit only a JSON array of calls to {"name":"route","arguments":{"from":"city","to":"city",'
                      '"day":"YYYY-MM-DD"}}. Plan consecutive daily legs from Lisbon to Madrid to Lyon to Paris '
                      'to Brussels to Amsterdam starting 2027-03-04.',
        'prose-explain': 'Explain how a set differs from a multiset to a high school student in two paragraphs.',
        'prose-creative': 'Write the first page of a mystery set in a lighthouse. The first clue is a torn opera ticket.',
        'math-proof': 'Prove that the sum of the first n odd numbers is n squared by induction and by a geometric argument.',
        'math-count': 'A bag holds 7 red, 5 blue and 4 white balls. Find the probability of exactly two colors '
                      'when drawing six balls without replacement. Explain the count.',
        'long-extract': manual + '\nQuote the first 30 nonempty lines of the header above verbatim, including comments.',
        'long-reason': manual + '\nExplain the producer and consumer obligations for a safe handoff, with two mistakes '
                                'a new client might make. Refer to the actual protocol names.',
    }


def require(ok, why):
    if not ok:
        raise ValueError(why)


def score(rows, prompts):
    names = list(panel())
    require(list(prompts) == names and all(prompts.values()), 'prompt inventory')
    require(all(len(prompts[n]) >= 2048 for n in names if n.startswith('long-')), 'short long-context case')
    expected = [(i, a, name) for i, a in enumerate(ORDER) for name in names]
    require([(r['leg'], r['arm'], r['name']) for r in rows] == expected, 'unmatched or incomplete legs')
    ref = {r['name']: r for r in rows[:len(names)]}
    totals = {}
    for arm in ARMS:
        group = [r for r in rows if r['arm'] == arm]
        for r in group:
            baseline = ref[r['name']]
            require(r['ids'] == baseline['ids'] and r['finish'] == baseline['finish'], 'token mismatch')
            require(1 < len(r['ids']) <= LIMIT and (len(r['ids']) == LIMIT or r['finish'] == 'stop'), 'truncated')
            require(all(math.isfinite(r[k]) and r[k] > 0 for k in ('decode_us', 'wall_us')), 'invalid time')
            require(0 <= r['accepted'] <= r['offered'], 'invalid counters')
        accepted = sum(r['accepted'] for r in group)
        require(accepted > 0 if arm != 'plain' else not any(r['offered'] for r in group), 'inactive or wrong arm')
        total = sum(len(r['ids']) for r in group)
        totals[arm] = dict(tokens=total, accepted=accepted, offered=sum(r['offered'] for r in group),
                           decode_tps=(total-len(group))*1e6/sum(r['decode_us'] for r in group),
                           end_to_end_tps=total*1e6/sum(r['wall_us'] for r in group))
    def compare(metric):
        best = max(STATIC, key=lambda a: totals[a][metric])
        ratios = {a: totals['conductor'][metric]/totals[a][metric] for a in ('plain', best, 'reflex')}
        return dict(best_static=best, ratios=ratios, double_digit=min(ratios.values()) >= 1.10)

    return dict(arms=totals, decode=compare('decode_tps'), end_to_end=compare('end_to_end_tps'))


def negative_control(rows, prompts):
    score(rows, prompts)
    bad = dict(rows[-1], ids=[rows[-1]['ids'][0] ^ 1, *rows[-1]['ids'][1:]])
    try:
        score([*rows[:-1], bad], prompts)
    except ValueError as e:
        if str(e) == 'token mismatch':
            return True
        raise
    raise ValueError('corrupt token passed')


def leg(args, i, arm, prompts):
    managed = arm != 'plain'
    k = int(arm[1:]) if arm in STATIC else 2 if arm == 'reflex' else 7
    session = f'conductor-{os.getpid()}-{i}'
    env = {k: v for k, v in os.environ.items() if not k.startswith('LS_')}
    env.update(LS_WORKER_RESIDENT='1', LS_MANAGED_REFLEX=str(int(arm not in STATIC)),
               LS_CONDUCTOR=str(int(arm == 'conductor')), LS_CONDUCTOR_TRACE='1')
    if arm in STATIC:
        env['LS_ECON_OFF'] = '1'
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        address = f'127.0.0.1:{sock.getsockname()[1]}'

    def request(path, body=None):
        with urllib.request.urlopen(f'http://{address}/v1/{path}', body, timeout=180) as response:
            return json.load(response)

    def complete(ids, count=LIMIT):
        body = json.dumps(dict(prompt_token_ids=ids, max_tokens=count)).encode()
        start = time.monotonic_ns()
        choice = request('completions', body)['choices'][0]
        return choice, (time.monotonic_ns()-start)/1000

    def counters():
        stats = request('splice/stats')
        return dict(decode_us=stats['savings']['splice_decode_us'], accepted=stats['spec']['accepted'],
                    offered=stats['spec']['offered'], **stats.get('managed', {}))

    results = []
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as log:
        ready = Path(tmp, 'ready')
        door = [CORE, 'serve', '--session', session, '--listen', address, '--in', 'drv2a', '--out', 'b2drv',
                '--timeout', '600', '--n-ctx', str(args.n_ctx), '--chans', 'drv2a:u32:1x8192;b2drv:u32:1x262144']
        extra = ['--ready-file', str(ready)]
        if managed:
            door += ['--managed-decode', '--spec-k', str(k)]
            extra += ['--draft-spec', 'draft-dflash2', '--draft-model', args.draft, '--draft-n-max', str(k)]
        processes = []
        try:
            for command in (door, worker_argv(args, session, 'drv2a', 'b2drv', extra)):
                processes.append(subprocess.Popen(command, env=env, stderr=log, stdout=log))
            end = time.monotonic() + 600
            while not ready.exists():
                require(all(p.poll() is None for p in processes), f'{arm}: startup failed')
                require(time.monotonic() < end, f'{arm}: startup exceeded 600 s')
                time.sleep(0.1)
            for ids in prompts.values():
                complete(ids)
            complete(prompts['code-new'], 64)
            prev = counters()
            for name, ids in prompts.items():
                choice, elapsed = complete(ids)
                now = counters()
                diff = {k: now[k]-prev[k] for k in now}
                results.append(dict(leg=i, arm=arm, name=name, ids=choice['token_ids'],
                                    finish=choice['finish_reason'], wall_us=elapsed, **diff))
                prev = now
            complete(prompts['code-new'], 2)
            text = os.pread(log.fileno(), log.tell(), 0).decode(errors='replace')
            require('verify_limit=8' in text and 'in-worker drafter admitted' in text and
                    'rows=0 rollbacks=0 (0 = exact) -> on' in text if managed else 'verify_limit=1' in text,
                    'wrong verify calibration')
            require(('conductor active' in text) == (arm == 'conductor'), 'wrong controller')
            if arm == 'conductor':
                trace = re.findall(r'conductor: advised=(\d+) prompt=(\d+) ngram=(\d+) skip=(\d+) model=(\d+)', text)
                require(len(trace) >= len(results), 'missing telemetry')
                for row, values in zip(results, trace[-len(results):]):
                    row['control'] = dict(zip(('advised', 'prompt', 'ngram', 'skip', 'model'), map(int, values)))
                require(sum(r['control']['advised'] for r in results) > 0, 'no fresh advice')
        except Exception:
            print(os.pread(log.fileno(), log.tell(), 0).decode(errors='replace')[-2500:], flush=True)
            raise
        finally:
            for p in processes:
                p.terminate()
            for p in processes:
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            mb.destroy(session)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('target')
    parser.add_argument('draft')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--negative-control', action='store_true')
    args = parser.parse_args()
    args.n_ctx, args.n_gpu_layers, args.worker = 8192, 99, []
    prompts = {name: tokenize(args.target, CHAT.format(text)) for name, text in panel().items()}
    run_panel(args, prompts)


def run_panel(args, prompts):
    require(list(prompts) == list(panel()), 'prompt inventory')
    print('prompt lengths', {k: len(v) for k, v in prompts.items()}, flush=True)
    require(all(0 < len(v) <= args.n_ctx-LIMIT for v in prompts.values()), 'context limit')
    require(min(len(prompts[k]) for k in prompts if k.startswith('long-')) >= 2048, 'long context')
    rows = []
    run = dict(target=Path(args.target).name, draft=Path(args.draft).name, limit=LIMIT, prompts=prompts, rows=rows,
               sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                       (CORE, 'ls-worker-llamacpp', 'conductor.h', 'conductor_abba.py')})
    for i, arm in enumerate(ORDER):
        case = leg(args, i, arm, prompts)
        rows.extend(case)
        args.output.write_text(json.dumps(run, separators=(',', ':')) + '\n')
        print(i, arm, 'decode tok/s', round(sum(len(r['ids'])-1 for r in case)*1e6/sum(r['decode_us'] for r in case), 3),
              'id differences', [r['name'] for r, gold in zip(case, rows) if r['ids'] != gold['ids']], flush=True)
    run['score'] = score(rows, prompts)
    if args.negative_control:
        run['gate_caught'] = negative_control(rows, prompts)
    args.output.write_text(json.dumps(run, separators=(',', ':')) + '\n')
    print(json.dumps(run['score']), 'gate_caught:', run.get('gate_caught'), flush=True)


if __name__ == '__main__':
    main()
