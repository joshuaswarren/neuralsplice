"""Run a late-bound bank on real prompt IDs. No automatic device fallback.

    python horizon_bench.py --replay ../../receipts/2026-12-16-m1-max-ngram-managed/reference.json
    python horizon_bench.py --emit H18G --out pack --compiler /path/to/mil-hwxc --ids prompt.json
    python horizon_bench.py --backend macos --model /path/to/local/model --text 'Repeat the following ...'

Build horizon.dylib per horizon_macos.m. Linux takes --backend H17 or H18G and --compiler,
or --pack pointing to the output of --emit for the same prompt. Use --dual on dual H18G only.
For sparse layer replay add --coda 32768 65536 131072 --tokens 16 (see coda_bench.py).
On macOS add --mlp for prompt-trained branch MLP vs batched and late CPU, lookup and plain.
Rebuild horizon.dylib first. Training and compilation are reported separately from warm decode.
Add --then TEXT for a second turn: prompt, reply and TEXT. Its setup line says whether the loaded
drafter was reused ("hit") and what the lookup cost. Every arm must still match plain greedy.
A reply longer than --max-stale tokens needs a larger bound to hit.
--conductor times one verify batch per row count first, and drafts past 4 only while that pays at
the share of draft tokens the model has been accepting.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import tempfile
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
from tier2_ane.ane_compiler import DEFAULT_MIL_HWXC
from tier2_ane.ane_runtime import DEFAULT_LOCK_PATH, _held_lock_fd
from tier2_ane.backend import bind_banks
from tier2_ane.branch_cache import MAX_STALE, BranchCache
from tier2_ane.branch_mlp import BranchWorker, emit_mlp
from tier2_ane.conductor import MAX_WIDTH, WIDTHS, Conductor, Policy, paying_widths
from tier2_ane.horizon import BANDS, Bank, Horizon, verified
from tier2_ane.horizon_device import AppleConductorBackend, emit, mac_mlp
from tier2_ane.parity import cache_digest, check_rows, restore, time_rows


def percentiles(samples):
    return dict(zip(('p50', 'p95', 'p99'), np.percentile(samples, [50, 95, 99]).tolist(), strict=True))


def projection_bench(bank, project, n=64):
    timings = []
    for i in range(n):
        end = 1 + i * (len(bank.tokens) - 1) // (n - 1)
        x = bank.query(bank.tokens[max(0, end - BANDS):end])
        start = clock()
        result = project(x)
        timings.append((clock() - start) / 1000)
        # All nonnegative integer sums fit exactly in fp16. Check every output, including unused columns.
        np.testing.assert_array_equal(result, bank.weights[x != 0].sum(axis=0))
    return {'checked_vectors': n, 'projection_us': percentiles(timings[1:]), 'first_us': timings[0]}


def replay(path, width):
    """Oracle deadline: count possible savings, never turn trace rounds into live tokens/s."""
    totals = dict(tokens=0, offered=0, accepted=0, rounds=0)
    times = []
    for record in json.loads(path.read_text()).values():
        history = list(record['prompt_ids'])
        target = record['ids']
        bank = Bank(history)
        weights = bank.weights.astype(np.float32)
        offset, draft = 0, ()
        while offset < len(target):
            start = clock()
            scores = bank.query(history).astype(np.float32) @ weights
            times.append((clock() - start) / 1000)
            # Read the trace only after proposing. Stop at the first mismatch, not a counterfactual row.
            count = 0
            while count < len(draft) and draft[count] == target[offset + count]:
                count += 1
            committed = tuple(target[offset:offset + count + 1])
            totals['offered'] += len(draft)
            totals['accepted'] += count
            totals['rounds'] += 1
            offset += len(committed)
            pick = bank.pick(history[-1], committed, scores, min(width, len(target) - offset - 1))
            draft = pick[1] if pick else ()
            history.extend(committed)
        totals['tokens'] += offset
    return {'mode': 'cpu-trace-perfect-deadline', **totals, 'projection_us': percentiles(times),
            'tokens_per_round': totals['tokens'] / totals['rounds']}


def cpu_lookup(bank, history, limit):
    """Hash-free CPU baseline: extend the longest matching two-or-more-token suffix."""
    best = ()
    longest = 1
    for _, pos in bank.candidates.get(tuple(history[-2:]), ()):
        n = 2
        while n < min(len(history), pos + 2) and history[-1 - n] == bank.tokens[pos + 1 - n]:
            n += 1
        if n > longest:
            longest = n
            best = bank.tokens[pos + 2:pos + 2 + limit]
    return best


def decode(model, prompt, eos, count, width, banks, arm, worker, audit=False):
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache
    from tier2_ane.exact_rows import exact_rows

    cache = make_prompt_cache(model)
    if any(type(c) not in (ArraysCache, KVCache) for c in cache):
        raise ValueError('this benchmark requires append-only KVCache or single-stream ArraysCache')
    recurrent = [c for c in cache if isinstance(c, ArraysCache)]
    use_device = arm in ('ane', 'shadow', 'serial')
    neural = isinstance(worker, BranchWorker)
    # Keep the last prompt ID as the first verify anchor. Exclude prefill equally in all arms.
    prefill = clock()
    model(mx.array([prompt[:-1]], dtype=mx.uint32), cache=cache)
    mx.eval([c.state for c in cache])
    start = clock()
    history, draft = list(prompt), ()
    offered = accepted = rounds = repairs = checked = 0
    polls = []
    if audit:
        oracle = make_prompt_cache(model)
        model(mx.array([prompt[:-1]], dtype=mx.uint32), cache=oracle)
    while len(history) - len(prompt) < count:
        if use_device:
            ticket = worker.start(history)
        inputs = (history[-1], *draft)
        if draft and arm == 'serial':
            queued, checkpoints = [], []
            for token in inputs:
                prediction = mx.argmax(model(mx.array([[token]], dtype=mx.uint32), cache=cache))
                mx.async_eval(prediction)
                queued.append(prediction)
                checkpoints.append([c.cache.copy() for c in recurrent])
            rows = [int(row.item()) for row in queued]
        else:
            if draft:
                logits, checkpoints = exact_rows(model, inputs, cache)
            else:
                logits = model(mx.array([inputs], dtype=mx.uint32), cache=cache)
            predictions = mx.argmax(logits[0], axis=-1)
            if neural:
                mx.async_eval(predictions)
                ticket = worker.start(history)
            rows = predictions.tolist()
            if neural:
                ready = clock()
        if not rounds:
            first = clock()
        committed = verified(draft, rows, eos)
        offered += len(draft)
        accepted += sum(a == b for a, b in zip(draft, committed, strict=False))
        rounds += 1
        ended = committed[-1] in eos
        keep = len(committed)
        if keep < len(inputs):
            restore(cache, checkpoints, keep)
            repairs += 1
        if audit:
            serial_states = []
            for i, token in enumerate(inputs):
                row = model(mx.array([[token]], dtype=mx.uint32), cache=oracle)
                mx.eval(row)
                actual = np.asarray(mx.contiguous(logits[:, i:i + 1]).view(mx.uint8))
                if not np.array_equal(actual, np.asarray(row.view(mx.uint8))):
                    raise RuntimeError(f'{arm}: raw logits differ at round {rounds}, row {i}')
                serial_states.append([c.cache.copy() for c in oracle if isinstance(c, ArraysCache)])
                checked += 1
            if keep < len(inputs):
                restore(oracle, serial_states, keep)
            if cache_digest(mx, cache) != cache_digest(mx, oracle):
                raise RuntimeError(f'{arm}: cache differs at round {rounds}, cut {keep}')
        history.extend(committed)
        limit = min(width, count - (len(history) - len(prompt)) - 1)
        draft = ()
        if neural:
            draft = worker.finish(ticket, committed, limit, ready)
            worker.spans.append(draft)
        elif use_device:
            t = clock()
            span = worker.finish(ticket, committed, limit)
            polls.append((clock() - t) / 1000)
            if arm != 'shadow':
                draft = span
        elif arm == 'cpu' and limit > 0:
            draft = max((cpu_lookup(b, history, limit) for b in banks), key=len)
        if ended:
            break
    elapsed = clock() - start
    ids = history[len(prompt):]
    result = dict(arm=arm, tokens=len(ids), rounds=rounds, offered=offered, accepted=accepted, repairs=repairs,
                  prefill_ms=(start - prefill) / 1e6, decode_ms=elapsed / 1e6, tok_s=len(ids) * 1e9 / elapsed,
                  ttft_ms=(first - prefill) / 1e6, request_ms=(start - prefill + elapsed) / 1e6)
    if audit:
        print(json.dumps(dict(arm=arm, raw_rows_checked=checked, cache_cuts_checked=rounds, max_ulp=0)), flush=True)
    if neural:
        result['scored_rounds'] = len(worker.times)
        if worker.times:
            result['score_us'] = percentiles(worker.times)
        if worker.intersections:
            result['score_inside_host_verify_window_us'] = percentiles(worker.intersections)
    if polls:
        result.update(poll_us=percentiles(polls), submitted=worker.submitted, missed=worker.missed)
    result['cache_sha256'] = cache_digest(mx, cache)
    return ids, result


class _BankSource:
    """Conductor source adapter over Horizon: start returns a ticket, finish a draft."""

    def __init__(self, horizon):
        self.horizon = horizon

    def start(self, history):
        return self.horizon.start(history)

    def finish(self, ticket, committed, limit):
        return self.horizon.finish(ticket, committed, limit)


class _MlpSource:
    """Conductor source adapter over BranchWorker; ready is the verify-window end."""

    def __init__(self, worker):
        self.worker = worker
        self.ready = 0

    def start(self, history):
        return self.worker.start(history)

    def finish(self, job, committed, limit):
        return self.worker.finish(job, committed, limit, self.ready)


def decode_conducted(model, prompt, eos, count, conductor, audit=False):
    """Same decode as `decode`; the draft and every scheduling choice come from the conductor."""
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache
    from tier2_ane.exact_rows import exact_rows, row_entropies

    cache = make_prompt_cache(model)
    if any(type(c) not in (ArraysCache, KVCache) for c in cache):
        raise ValueError('this benchmark requires append-only KVCache or single-stream ArraysCache')
    recurrent = [c for c in cache if isinstance(c, ArraysCache)]
    prefill = clock()
    model(mx.array([prompt[:-1]], dtype=mx.uint32), cache=cache)
    mx.eval([c.state for c in cache])
    start = clock()
    history, draft = list(prompt), ()
    offered = accepted = rounds = repairs = checked = 0
    first = start
    if audit:
        oracle = make_prompt_cache(model)
        model(mx.array([prompt[:-1]], dtype=mx.uint32), cache=oracle)
    while len(history) - len(prompt) < count:
        t_batch = clock()
        inputs = (history[-1], *draft)
        if draft:
            logits, checkpoints = exact_rows(model, inputs, cache)
        else:
            logits = model(mx.array([inputs], dtype=mx.uint32), cache=cache)
        predictions = mx.argmax(logits[0], axis=-1)
        entropies = row_entropies(logits[0])
        mx.async_eval(predictions, entropies)
        conductor.begin(history)  # policy + source scoring run inside the verify window
        rows = predictions.tolist()
        # Feed the verify batch's real wall time into the width-cost term.
        conductor.observe_round((clock() - t_batch) / 1e6, len(inputs) - 1)
        for src in conductor.sources.values():
            if hasattr(src.worker, 'ready'):
                src.worker.ready = clock()
        committed = verified(draft, rows, eos)
        if not rounds:
            first = clock()
        # The last committed row. Rows past it condition on rejected proposals.
        ent = entropies.tolist()[len(committed) - 1]
        conductor.settle(committed, ent)
        offered += len(draft)
        accepted += sum(a == b for a, b in zip(draft, committed, strict=False))
        rounds += 1
        ended = committed[-1] in eos
        keep = len(committed)
        if keep < len(inputs):
            restore(cache, checkpoints, keep)
            repairs += 1
        if audit:
            serial_states = []
            for i, token in enumerate(inputs):
                row = model(mx.array([[token]], dtype=mx.uint32), cache=oracle)
                mx.eval(row)
                actual = np.asarray(mx.contiguous(logits[:, i:i + 1]).view(mx.uint8))
                if not np.array_equal(actual, np.asarray(row.view(mx.uint8))):
                    raise RuntimeError(f'conductor: raw logits differ at round {rounds}, row {i}')
                serial_states.append([c.cache.copy() for c in oracle if isinstance(c, ArraysCache)])
                checked += 1
            if keep < len(inputs):
                restore(oracle, serial_states, keep)
            if cache_digest(mx, cache) != cache_digest(mx, oracle):
                raise RuntimeError(f'conductor: cache differs at round {rounds}, cut {keep}')
        history.extend(committed)
        remaining = count - (len(history) - len(prompt)) - 1
        draft = ()
        if remaining > 0 and not ended:
            draft, _ = conductor.commit(committed, ent)
            draft = tuple(draft[:remaining])
        if ended:
            break
    elapsed = clock() - start
    ids = history[len(prompt):]
    result = dict(arm='conductor', tokens=len(ids), rounds=rounds, offered=offered, accepted=accepted,
                  repairs=repairs, prefill_ms=(start - prefill) / 1e6, decode_ms=elapsed / 1e6,
                  tok_s=len(ids) * 1e9 / elapsed, ttft_ms=(first - prefill) / 1e6,
                  request_ms=(start - prefill + elapsed) / 1e6)
    if audit:
        print(json.dumps(dict(arm='conductor', raw_rows_checked=checked, cache_cuts_checked=rounds,
                              max_ulp=0)), flush=True)
    from collections import Counter
    histogram = Counter((d.source, d.width, d.probe) for d in conductor.decisions)
    result['decisions'] = {f'{s}@{w}{"-probe" if p else ""}': n
                           for (s, w, p), n in sorted(histogram.items())}
    result['sources'] = {n: dict(offered=s.offered, accepted=s.accepted, missed=s.missed,
                                 asleep_until=s.asleep_until) for n, s in conductor.sources.items()}
    result['policy_missed'] = conductor.missed
    result['width_cost_learned'] = conductor.policy._width_cost
    if conductor.policy_us:
        result['policy_us'] = percentiles(conductor.policy_us)
    result['cache_sha256'] = cache_digest(mx, cache)
    return ids, result


def compare_conductor(model, prompt, eos, backend, args, mlp, verify_ms):
    """plain vs fixed-width ane vs conducted arms, same greedy stream, mirrored schedule."""
    net, mlp_project = mlp
    widths = paying_widths(verify_ms)
    policy = Policy(prompt, widths=widths)
    banks = [Bank(prompt, engine) for engine in range(backend.engines)]
    arms = ('plain', 'fixed', 'conductor')
    reference = None
    results = []
    print(json.dumps({'verifier': 'affine-rows', 'width': args.width, 'warmup': list(arms),
                      'gate': check_rows(model, prompt, max(args.width, widths[-1]))}), flush=True)
    order = arms + (*arms, *reversed(arms)) * args.pairs
    with ExitStack() as stack:
        engines = stack.enter_context(bind_banks(backend, banks))
        policy_project = stack.enter_context(backend.resident(policy.weights, 0, 1))
        for i, arm in enumerate(order):
            audit = i < len(arms)
            if arm == 'plain':
                with nullcontext() as worker:
                    ids, result = decode(model, prompt, eos, args.tokens, args.width,
                                         [b for b, _ in engines], 'plain', worker, audit)
            elif arm == 'fixed':
                with Horizon(engines) as worker:
                    ids, result = decode(model, prompt, eos, args.tokens, args.width,
                                         [b for b, _ in engines], 'ane', worker, audit)
            else:
                with Horizon(engines) as horizon, \
                     BranchWorker(net, 'mlp_ane', mlp_project, audit) as mlp_worker:
                    conductor = Conductor(policy, policy_project,
                                          {'bank': _BankSource(horizon), 'mlp': _MlpSource(mlp_worker)},
                                          verify_ms=verify_ms)
                    with conductor:
                        ids, result = decode_conducted(model, prompt, eos, args.tokens, conductor, audit)
            result['arm'] = arm
            if reference is None:
                reference, state = ids, result['cache_sha256']
            if ids != reference:
                mismatch = next((i for i, pair in enumerate(zip(ids, reference, strict=False)) if pair[0] != pair[1]),
                                min(len(ids), len(reference)))
                raise RuntimeError(f'{arm}: greedy divergence at {mismatch}: {ids[mismatch:mismatch+1]} '
                                   f'vs {reference[mismatch:mismatch+1]}; reject this verifier')
            if result['cache_sha256'] != state:
                raise RuntimeError(f'{arm}: final cache differs from plain; reject this verifier')
            if i >= len(arms):
                results.append(result)
                print(json.dumps(result), flush=True)
    medians = {arm: float(np.median([r['tok_s'] for r in results if r['arm'] == arm])) for arm in arms}
    print(json.dumps(dict(greedy_ids=reference, median_tok_s=medians,
                          conductor_vs_plain=medians['conductor'] / medians['plain'],
                          conductor_vs_fixed=medians['conductor'] / medians['fixed'])))
    return reference


def schedule(arms, pairs):
    """Five-arm Williams design: balance positions and preceding workloads across five mirrors."""
    yield from arms
    for i in range(pairs):
        order = [arms[(i + j) % 5] for j in (0, 1, 4, 2, 3)]
        yield from order
        yield from reversed(order)


def compare(model, prompt, eos, engines, args, mlp=None):
    banks = [Bank(prompt)] if mlp else [b for b, _ in engines]
    arms = ('plain', 'cpu', 'mlp_late', 'mlp_cpu', 'mlp_ane') if mlp else ('plain', 'shadow', 'serial', 'cpu', 'ane')
    reference = None
    results = []
    print(json.dumps({'verifier': 'affine-rows', 'width': args.width, 'warmup': list(arms),
                      'gate': check_rows(model, prompt, args.width)}), flush=True)
    proposals = None
    order = schedule(arms, args.pairs) if mlp else arms + (*arms, *reversed(arms)) * args.pairs
    for i, arm in enumerate(order):
        audit = i < len(arms) and (arm in ('cpu', 'ane') or arm.startswith('mlp_'))
        if arm.startswith('mlp_'):
            net, project = mlp
            context = BranchWorker(net, arm, project, audit)
        else:
            context = nullcontext() if mlp else Horizon(engines)
        with context as worker:
            ids, result = decode(model, prompt, eos, args.tokens, args.width, banks, arm, worker, audit)
        if isinstance(worker, BranchWorker):
            if proposals is None:
                proposals = worker.spans
            elif worker.spans != proposals:
                raise RuntimeError(f'{arm}: neural drafts differ from late CPU')
        if reference is None:
            reference, state = ids, result['cache_sha256']
        if ids != reference:
            mismatch = next((i for i, pair in enumerate(zip(ids, reference, strict=False)) if pair[0] != pair[1]),
                            min(len(ids), len(reference)))
            raise RuntimeError(f'{arm}: greedy divergence at {mismatch}: {ids[mismatch:mismatch+1]} '
                               f'vs {reference[mismatch:mismatch+1]}; reject this verifier')
        if result['cache_sha256'] != state:
            raise RuntimeError(f'{arm}: final cache differs from plain; reject this verifier')
        if i >= len(arms):
            results.append(result)
            print(json.dumps(result), flush=True)
    medians = {arm: float(np.median([r['tok_s'] for r in results if r['arm'] == arm]))
               for arm in arms}
    if mlp:
        ratios = {arm: medians['mlp_ane'] / medians[arm] for arm in arms[:-1]}
        print(json.dumps(dict(greedy_ids=reference, median_tok_s=medians, mlp_ane_vs=ratios)))
        return reference
    print(json.dumps(dict(greedy_ids=reference, median_tok_s=medians, ane_vs_plain=medians['ane']/medians['plain'],
                          ane_vs_serial=medians['ane']/medians['serial'], ane_vs_cpu=medians['ane']/medians['cpu'])))


@contextmanager
def load_mlp(net, dylib):
    with tempfile.TemporaryDirectory() as root, mac_mlp(emit_mlp(Path(root), net), dylib, net) as project:
        yield project


def turns(prompt, tokenizer, args, drafters, decode_turn):
    """Run decode_turn on the prompt, then on prompt + reply + --then, through one drafter cache."""
    for text in (args.then, None):
        start = clock()
        drafter = drafters.get(prompt)
        net = drafter.net
        print(json.dumps(dict(branches=len(net.ids), input=net.shape, weights=[w.shape for w in net.weights],
                              hit=drafter.hit, stale=drafter.stale, setup_us=(clock() - start) / 1000,
                              train_ms=drafter.train_ms, load_ms=drafter.load_ms)), flush=True)
        reply = decode_turn(prompt, (net, drafter.project))
        if text is None:
            return
        prompt = [*prompt, *reply, *tokenizer.encode(text, add_special_tokens=False)]


def run(args):
    if args.replay:
        print(json.dumps(replay(args.replay, args.width)))
        return
    target = args.emit or args.backend
    with ExitStack() as stack:
        if not args.emit and _held_lock_fd() is None:
            fd = os.open(DEFAULT_LOCK_PATH, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.model:
            import mlx.core as mx
            from mlx_lm import load

            mx.set_default_device(mx.gpu)
            model, tokenizer = load(args.model.resolve())
            prompt = tokenizer.encode(args.text)
            eos = tokenizer.eos_token_ids
        else:
            prompt = json.loads(args.ids.read_text())
        if not isinstance(prompt, list) or len(prompt) < 3 or not all(type(i) is int and i >= 0 for i in prompt):
            raise ValueError('expected a JSON array of at least three nonnegative token IDs')
        if args.mlp:
            drafters = stack.enter_context(
                BranchCache(partial(load_mlp, dylib=args.dylib), args.width, max_stale=args.max_stale))
            turns(prompt, tokenizer, args, drafters,
                  lambda ids, mlp: compare(model, ids, eos, (), args, mlp))
            return
        root = args.out or Path(stack.enter_context(tempfile.TemporaryDirectory()))
        backend = AppleConductorBackend(target, root, args.compiler, args.dylib, dual=args.dual, pack=args.pack)
        if args.coda:
            from coda_bench import benchmark

            benchmark(model, prompt, backend, args)
            return
        if args.conductor:
            verify_ms = time_rows(model, prompt, MAX_WIDTH)
            widths = paying_widths(verify_ms)
            print(json.dumps(dict(verify_ms=verify_ms, widths=widths)), flush=True)
            # The net must be able to fill the deepest draft the policy may ask for.
            deepest = max((args.width, *widths[len(WIDTHS):]))
            drafters = stack.enter_context(
                BranchCache(partial(load_mlp, dylib=args.dylib), deepest, max_stale=args.max_stale))
            turns(prompt, tokenizer, args, drafters,
                  lambda ids, mlp: compare_conductor(model, ids, eos, backend, args, mlp, verify_ms))
            return
        banks = [Bank(prompt, engine) for engine in range(backend.engines)]
        if any(not b.candidates for b in banks):
            raise ValueError('not enough prompt positions for two banks')
        if args.emit:
            for device, bank in enumerate(banks):
                print(emit(root / str(device), bank.weights, target, args.compiler))
            return
        t = clock()
        engines = stack.enter_context(bind_banks(backend, banks))
        setup_ms = (clock() - t) / 1e6
        for device, (bank, project) in enumerate(engines):
            print(json.dumps(dict(backend=target, device=device, setup_ms=setup_ms,
                                  **projection_bench(bank, project))), flush=True)
        if args.model:
            compare(model, prompt, eos, engines, args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--replay', type=Path)
    mode.add_argument('--emit', choices=['H17', 'H18G'])
    mode.add_argument('--backend', choices=['macos', 'H17', 'H18G'])
    parser.add_argument('--width', type=int, choices=range(1, 8), default=3)
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--pairs', type=int, default=1, help='counterbalanced pairs after the parity gate')
    parser.add_argument('--coda', type=int, nargs='+', choices=[4096, 32768, 65536, 131072])
    parser.add_argument('--model', type=Path)
    parser.add_argument('--text')
    parser.add_argument('--then', help='second turn, appended to the prompt and its reply')
    parser.add_argument('--max-stale', type=int, default=MAX_STALE,
                        help='reuse a loaded drafter for up to this many new prompt tokens')
    parser.add_argument('--ids', type=Path)
    parser.add_argument('--compiler', type=Path, default=DEFAULT_MIL_HWXC)
    parser.add_argument('--dylib', type=Path, default=Path('horizon.dylib'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--pack', type=Path)
    parser.add_argument('--dual', action='store_true')
    parser.add_argument('--mlp', action='store_true')
    parser.add_argument('--conductor', action='store_true')
    args = parser.parse_args()
    if args.mlp and (args.backend != 'macos' or not args.model or args.coda or args.out):
        parser.error('--mlp requires macos and a live local model, without --coda or --out')
    if args.conductor and (args.backend != 'macos' or not args.model or args.coda or args.out or args.mlp):
        parser.error('--conductor requires macos and a live local model, without --coda, --mlp or --out')
    if args.then is not None and not (args.mlp or args.conductor):
        parser.error('--then requires --mlp or --conductor')
    if args.coda and (not args.model or args.pack):
        parser.error('--coda requires live model keys, not a prompt pack')
    if args.pairs < 1:
        parser.error('pairs must be positive')
    if args.dual and (args.emit or args.backend) != 'H18G':
        parser.error('dual requires H18G')
    if args.emit and (not args.out or not args.ids):
        parser.error('emit requires --out and --ids')
    if args.pack and args.backend not in ('H17', 'H18G'):
        parser.error('--pack requires a Linux backend')
    if args.backend and bool(args.ids) == bool(args.model):
        parser.error('choose --ids for a projection test or --model for decode')
    if args.model and (not args.backend or not args.model.is_dir() or not args.text or args.tokens <= 0):
        parser.error('decode requires a local model directory, backend, text and positive token count')
    run(args)
