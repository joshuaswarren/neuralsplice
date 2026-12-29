"""Pace audio HEF calls between the first and last streamed llama.cpp tokens."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from functools import lru_cache
from hashlib import sha256
from http.client import HTTPConnection
import json
import math
from threading import Event
from time import perf_counter
from urllib.parse import urlsplit
import wave

import numpy as np

from . import paired_ratio

SR = 16000
SAMPLES = {'vad': 480, 'whisper': 30 * SR}
PROMPT = 'Describe the operation of a four-stroke engine, with one example for each stroke.'
SEED = 300


def load_wav(path):
    with wave.open(str(path), 'rb') as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, SR):
            raise ValueError('need mono 16-bit 16 kHz PCM WAV')
        count = source.getnframes()
        data = source.readframes(count)
    if not count or len(data) != count * 2:
        raise ValueError('empty or truncated WAV')
    return np.frombuffer(data, '<i2').astype(np.float32) / 32768


def chunks(samples, size):
    tail = -len(samples) % size
    if tail:
        samples = np.pad(samples, (0, tail))
    return samples.reshape(-1, size)


@lru_cache(maxsize=1)
def _mel_bank():
    """Slaney scale: linear through 1 kHz, then 27 bins per factor of 6.4 in frequency."""
    step = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log(8) / step, 82)
    hz = np.where(mel < 15, mel * (200 / 3), 1000 * np.exp((mel - 15) * step))
    f = np.fft.rfftfreq(400, 1 / SR)[:, None]
    up = (f - hz[:-2]) / (hz[1:-1] - hz[:-2])
    down = (hz[2:] - f) / (hz[2:] - hz[1:-1])
    weights = np.maximum(0, np.minimum(up, down)) * 2 / (hz[2:] - hz[:-2])
    return weights.T.astype(np.float32), np.hanning(401)[:-1].astype(np.float32)


def logmel_features(samples):
    """Whisper 80-bin input: centered periodic Hann STFT, with the final column removed."""
    bank, hann = _mel_bank()
    padded = np.pad(samples, 200, mode='reflect')
    frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[:-1:160]
    power = (np.abs(np.fft.rfft(frames * hann)) ** 2).astype(np.float32, copy=False)
    mel = np.einsum('mf,tf->mt', bank, power)
    log = np.log10(np.maximum(mel, 1e-10))
    return (np.maximum(log, log.max() - 8) + 4) / 4


def synthetic_infer(features):
    if features.ndim == 1:
        return np.array([np.sqrt(np.mean(features ** 2))])
    return features.reshape(80, 1500, 2).mean(axis=2).T


def summarize_output(kind, output):
    if kind == 'vad':
        if output.size != 1 or not 0 <= output.item() <= 1:
            raise ValueError('VAD HEF must return one speech probability')
        return float(output.item())
    embedding = output.squeeze()
    if embedding.ndim != 2 or 1500 not in embedding.shape or not np.isfinite(embedding).all():
        raise ValueError('expected finite Whisper encoder embeddings with 1500 time steps')
    return float(embedding.sum(dtype=np.float64))


def local_server(endpoint):
    url = urlsplit(endpoint)
    if (url.scheme != 'http' or url.hostname not in ('localhost', '127.0.0.1', '::1') or url.username is not None
            or url.path not in ('', '/') or url.query or url.fragment):
        raise ValueError('need a local llama-server HTTP origin without /v1')
    return HTTPConnection(url.hostname, url.port or 80, timeout=60)


@contextmanager
def _request(endpoint, path, body=None):
    with closing(local_server(endpoint)) as connection:
        connection.request('POST' if body else 'GET', path, body, {'Content-Type': 'application/json'})
        with connection.getresponse() as response:
            if response.status != 200:
                raise ValueError(f'llama-server {path}: HTTP {response.status}')
            yield response


def _stream(endpoint, model, tokens):
    payload = dict(model=model, prompt=PROMPT, seed=SEED, n_predict=tokens, temperature=0,
                   stream=True, cache_prompt=False, ignore_eos=True)
    with _request(endpoint, '/completion', json.dumps(payload)) as response:
        for line in response:
            if line.startswith(b'data:'):
                event = json.loads(line[5:])
                yield event
                if event.get('stop'):
                    return
        raise ValueError('incomplete llama.cpp stream')


def check_decode(timing, tokens, text, reference):
    rate = timing.get('predicted_per_second')
    if (not text or timing.get('predicted_n') != tokens or type(rate) not in (float, int)
            or not math.isfinite(rate) or rate <= 0):
        raise ValueError('missing text, token count mismatch or invalid llama.cpp timings')
    digest = sha256(text.encode()).hexdigest()
    if reference is not None and digest != reference:
        raise ValueError('greedy output changed between runs')
    return rate, digest


def _pace(kind, inputs, infer, start, stop, dry_run):
    period = SAMPLES[kind] / SR
    rows = []
    while not stop.is_set():
        i = len(rows)
        if dry_run:
            if i == len(inputs):
                break
        elif stop.wait(max(0., start + i * period - perf_counter())):
            break
        raw = inputs[i % len(inputs)]
        features = raw if kind == 'vad' else logmel_features(raw)
        before = perf_counter() - start
        output = infer(features)
        after = perf_counter() - start
        value = summarize_output(kind, output)
        rows.append((before, after, perf_counter() - start, value))
    return rows


def audio_stats(rows, period, duration) -> dict:
    overlap = sum(max(0., min(after, duration) - before) for before, after, _, _ in rows)
    missed = sum(end > (i + 1) * period for i, (_, _, end, _) in enumerate(rows))
    expected = math.ceil(duration / period)
    return dict(chunks=len(rows), expected_chunks=expected, missed_deadlines=missed, infer_overlap_s=overlap,
                valid=overlap > 0 and not missed and len(rows) >= expected, samples=rows)


def _trial(stream, pool, workload, dry_run):
    stop = Event()
    future = None
    text = []
    start = end = 0.
    try:
        for event in stream:
            if event.get('stop'):
                timing = event['timings']
                break
            if not text:
                start = perf_counter()
                if workload:
                    future = pool.submit(_pace, *workload, start, stop, dry_run)
                    if dry_run:
                        future.result()
            text.append(event['content'])
            end = perf_counter()
        else:
            raise ValueError('missing final decode event')
    finally:
        stop.set()
    stats = None
    if future is not None and workload is not None:
        rows = future.result()
        stats = dict(chunks=len(rows), values=[r[3] for r in rows]) if dry_run else audio_stats(
            rows, SAMPLES[workload[0]] / SR, end - start)
    return ''.join(text), timing, stats, end - start


def verdict(ratios, margin, valid) -> dict:
    mean, interval = paired_ratio(ratios)
    result = 'inconclusive'
    if valid and interval is not None:
        if interval[0] >= 1 - margin:
            result = 'non-inferior'
        elif interval[1] < 1 - margin:
            result = 'slower'
    return dict(verdict=result, ratio_geomean=mean, ratio_ci95=interval)


def run_audio(infer, *, kind, wav, endpoint, model, tokens, pairs, margin, dry_run) -> dict:
    if dry_run:
        infer = synthetic_infer
        samples = np.zeros(16 * 480, np.float32)
        samples[:8 * 480] = .8 * np.sin(2 * np.pi * 440 * np.arange(8 * 480) / SR)
    else:
        samples = load_wav(wav)
        with _request(endpoint, '/v1/models') as response:
            if model not in {entry['id'] for entry in json.load(response)['data']}:
                raise ValueError('requested model is not loaded on the local server')
    inputs = chunks(samples, SAMPLES[kind])
    workload = kind, inputs, infer
    runs, ratios = [], []
    reference = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        if not dry_run:
            features = inputs[0] if kind == 'vad' else logmel_features(inputs[0])
            summarize_output(kind, infer(features))
            warmup = min(tokens, 16)
            text, timing, _, _ = _trial(_stream(endpoint, model, warmup), pool, None, False)
            check_decode(timing, warmup, text, None)
        for i in range(pairs):
            rates = {}
            for arm in ('AB' if i % 2 == 0 else 'BA'):
                stream = ([{'content': 'mock'}, {'content': ' decode'}, {'stop': True, 'timings': {}}]
                          if dry_run else _stream(endpoint, model, tokens))
                text, timing, stats, duration = _trial(stream, pool, workload if arm == 'B' else None, dry_run)
                rate = None
                if not dry_run:
                    rate, reference = check_decode(timing, tokens, text, reference)
                    rates[arm] = rate
                    if stats is not None:
                        stats['stream_coverage'] = duration * rate / (tokens - 1)
                        stats['valid'] = stats['valid'] and stats['stream_coverage'] >= .9
                runs.append(dict(arm=arm, tok_s=rate, decode_window_s=None if dry_run else duration, audio=stats))
            if not dry_run:
                ratios.append(rates['B'] / rates['A'])
    decision = (dict(verdict='not-measured', ratio_ci95=None, ratio_geomean=None) if dry_run else
                verdict(ratios, margin, all(row['audio']['valid'] for row in runs if row['arm'] == 'B')))
    return dict(kind=kind, prompt=PROMPT, seed=SEED, sample_rate=SR, period_s=SAMPLES[kind] / SR,
                source_samples=len(samples), text_sha256=reference, margin=margin, ratios=ratios, runs=runs, **decision)
