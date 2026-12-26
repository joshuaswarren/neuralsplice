"""Train a lookup-only SPLM on aligned development sweeps, never on evaluation rows."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from metacontroller_splm import save

DEPTHS = range(9)


def lookup(history, k):
    # Mirror driver.ngramDraft, including the shorter-pattern fallbacks.
    for n in range(min(3, len(history) - 2), 0, -1):
        suffix = history[-n:]
        for j in range(len(history) - n - 1, -1, -1):
            if history[j:j+n] == suffix:
                return history[j+n:j+n+k]
    return []


def check_step(ep, position):
    # A malformed step refuses by name: a missing field (KeyError), a
    # non-numeric feature or ms (TypeError from len/np.isfinite), or a
    # finite-but-out-of-range f[0] that makes round() overflow all die as
    # the named ValueError, not a traceback.
    try:
        f, ms = ep['f'], ep['step_ms']
        ok = (len(f) == 8 and np.isfinite(f).all() and round(f[0]*8192) == position
              and np.isfinite(ms) and ms > 0
              and not ep.get('dropped') and ep['parity_ok'] == 1)
    except (KeyError, TypeError, OverflowError):
        ok = False
    if not ok:
        raise ValueError('invalid or misaligned trace')


def checked_ids(row):
    try:
        prompt, ids = row['input_ids'], row['token_ids']
    except (KeyError, TypeError):
        raise ValueError('invalid token IDs') from None
    if (not isinstance(prompt, list) or not isinstance(ids, list)
            or not prompt or len(ids) < 2
            or any(type(x) is not int or not 0 <= x < 2**32 for x in prompt + ids)):
        raise ValueError('invalid token IDs')
    return prompt, ids


def examples(row):
    k = row.get('arm')
    prompt, ids = checked_ids(row)
    episodes = row.get('episodes')
    if (not isinstance(episodes, list) or any(not isinstance(ep, dict) for ep in episodes)
            or len({ep.get('request') for ep in episodes}) != 1):
        raise ValueError('missing or crossed request episodes')
    t = 1  # prefill already emitted the first token
    for ep in episodes:
        check_step(ep, len(prompt)+t-1)
        history = prompt + ids[:t]
        action = ep.get('action_id')
        if action not in (0, k) or t >= len(ids):
            raise ValueError('unexpected action or extra episode')
        draft = lookup(history, min(action, len(ids)-t-1)) if action else []
        matched = next((i for i, x in enumerate(draft) if ids[t+i] != x), len(draft))
        if (ep.get('offered'), ep.get('matched'), ep.get('accepted')) != (len(draft), matched, matched+1):
            raise ValueError('not a lossless lookup trajectory')
        tail = history[-8192:]
        hit = any(tail[i:i+3] == tail[-3:] for i in range(len(tail)-3))
        yield t, matched+1, [*ep['f'], int(hit)], ep['step_ms'], action == k and ep.get('coherence_ok') == 1
        t += matched+1
    if t != len(ids):
        raise ValueError('truncated trajectory')


def panels(rows):
    groups = defaultdict(dict)
    for row in rows:
        key, k = row.get('request_id'), row.get('arm')
        if row.get('split') != 'dev' or not key or type(k) is not int or k not in DEPTHS or k in groups[key]:
            raise ValueError('expected unique development arms K0..8')
        groups[key][k] = row
    for key, panel in groups.items():
        if panel.keys() != set(DEPTHS):
            raise ValueError(f'{key}: incomplete sweep')
        yield panel


def train(rows, path):
    observations = [[] for _ in DEPTHS]
    for panel in panels(rows):
        ref = panel[0]
        baseline = list(examples(ref))
        for k in DEPTHS[1:]:
            row = panel[k]
            if any(row.get(field) != ref.get(field) for field in ('input_ids', 'token_ids')):
                raise ValueError(f"{row['request_id']}: token mismatch")
            for t, n, x, ms, valid in examples(row):
                # Charge K0 for exactly the tokens this decision retained, not one round.
                control = baseline[t-1:t-1+n]
                if valid and all(step[4] for step in control):
                    observations[k].append((x, np.log(sum(step[3] for step in control)/ms)))
    if not all(observations[1:]):
        raise ValueError('no usable observations for one or more depths')
    fit(observations, path)
    return {k: len(observations[k]) for k in DEPTHS[1:]}


def fit(observations, path):
    data = np.asarray([x for arm in observations for x, _ in arm])
    mean, std = data.mean(axis=0), data.std(axis=0)
    std[std < 1e-5] = 1
    # Signed ReLU hinges with a ridge-fitted readout. K0 has zero log speedup.
    dim = data.shape[1]
    w1 = np.vstack((np.eye(dim), -np.eye(dim)))
    w2, b2 = np.zeros((len(observations), 2*dim)), np.zeros(len(observations))
    for k in range(1, len(observations)):
        x, y = map(np.asarray, zip(*observations[k], strict=True))
        h = np.maximum(0, ((x-mean)/std) @ w1.T)
        centered = h - h.mean(axis=0)
        w2[k] = np.linalg.solve(centered.T @ centered + np.eye(2*dim), centered.T @ (y-y.mean()))
        b2[k] = y.mean() - h.mean(axis=0) @ w2[k]
    save(path, w1, np.zeros(2*dim), w2, b2, raw_feat_dim=dim, mean=mean, std=std)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dev', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with args.dev.open() as source:
        print(json.dumps(train(map(json.loads, source), args.out)))
