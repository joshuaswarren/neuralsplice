"""Paired vision workloads. Keep scoring, model setup and warmup outside the timed region."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace

import numpy as np

from . import paired_ratio, tiles, yolo
from .usb import monitor


def load_clip(rgb, labels, width, height, count):
    stride = width * height * 3
    size = rgb.stat().st_size
    if size % stride or size < stride * count:
        raise ValueError('incomplete RGB24 frame or too few frames for the selected resolution')
    frames = np.memmap(rgb, mode='r', dtype=np.uint8, shape=(count, height, width, 3))
    if labels is None:
        return frames, None
    rows = json.loads(labels.read_text())
    if not isinstance(rows, list) or len(rows) != size // stride:
        raise ValueError('provide one label array per source frame, including empty frames')
    truth = []
    for row in rows[:count]:
        if not isinstance(row, list):
            raise ValueError('each frame needs an array of boxes')
        boxes = []
        for x1, y1, x2, y2, cls in row:
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height and type(cls) is int and cls >= 0):
                raise ValueError('invalid pixel bounds or class ID in truth')
            boxes.append((x1, y1, x2, y2, 1., cls))
        truth.append(boxes)
    if not any(truth):
        raise ValueError('no labeled objects in the measured frames')
    return frames, truth


def synthetic_clip(width, height, count):
    frames, truth = [], []
    for i in range(0, min(count, 8), 2):
        x = 160 + 72 * (i // 2)
        frame = np.zeros((height, width, 3), np.uint8)
        frame[160:184, x:x + 24, 0] = 255
        frames.extend([frame] * 2)
        truth.extend([[(x, 160, x + 24, 184, 1., 0)]] * 2)
    return [frames[i % 8] for i in range(count)], [truth[i % 8] for i in range(count)]


class SyntheticSlot:
    def __init__(self, pool, fused):
        self.input = np.empty((640, 640, 3), np.uint8)
        self.pool = pool
        self.fused = fused
        self.completed_ns = 0

    def submit(self):
        def execute():
            outputs = yolo.mock_outputs(self.input, self.fused)
            self.completed_ns = perf_counter_ns()
            return outputs

        return self.pool.submit(execute).result


@contextmanager
def synthetic_model(kind):
    with ThreadPoolExecutor(max_workers=1) as pool:
        slots = [SyntheticSlot(pool, kind == 'fused') for _ in range(2 if kind == 'fused' else 1)]
        yield SimpleNamespace(slots=slots, outputs={}, kind=kind)


@contextmanager
def energy(path):
    result: dict[str, float | None] = {'joules': None}
    if path is None:
        yield result
        return
    start = int(path.read_text())
    yield result
    delta = int(path.read_text()) - start
    if start < 0 or delta <= 0:
        raise ValueError('energy counter did not advance or wrapped')
    result['joules'] = delta / 1e6


def pipeline(frames, model, args, depth):
    pending = deque()
    fused = model.kind == 'fused'

    def finish():
        slot, transform, start, submit, complete = pending.popleft()
        outputs = complete()
        post = perf_counter_ns()
        boxes = yolo.decode(outputs, transform, fused=fused, confidence=args.confidence, iou=args.iou)
        return boxes, start, dict(inferences=1, preprocess_ms=(submit - start) / 1e6,
                                  submit_to_callback_ms=(slot.completed_ns - submit) / 1e6,
                                  postprocess_ms=(perf_counter_ns() - post) / 1e6)

    for i, frame in enumerate(frames):
        slot = model.slots[i % depth]
        start = perf_counter_ns()
        if fused:
            transform = yolo.letterbox(frame, slot.input)
        else:
            staged = np.empty_like(slot.input)
            transform = yolo.letterbox(np.array(frame, copy=True), staged)
            np.copyto(slot.input, staged)
        pending.append((slot, transform, start, perf_counter_ns(), slot.submit()))
        if len(pending) == depth:
            yield finish()
    while pending:
        yield finish()


def tiled(frames, model, args, runner, head):
    slot = model.slots[0]

    def detect(crop):
        transform = yolo.letterbox(crop, slot.input)
        if head is not None:
            return model.infer(slot.input), transform
        return yolo.decode(slot.submit()(), transform, fused=True, confidence=args.confidence, iou=args.iou)

    def decode(item):
        features, transform = item
        return yolo.decode(head.infer(features), transform, fused=False, confidence=args.confidence, iou=args.iou)

    for frame in frames:
        start = perf_counter_ns()
        boxes, count = runner.run(frame, detect, decode if head is not None else None)
        yield boxes, start, dict(inferences=count)


def workload(name, candidate, frames, model, args, head):
    if name == 'pipeline' or (name == 'spatial' and not candidate):
        depth = len(model.slots) if name == 'pipeline' else 1
        return pipeline(frames, model, args, depth), 1, depth
    height, width = frames[0].shape[:2]
    if args.tile > min(model.slots[0].input.shape[:2]):
        raise ValueError('--tile exceeds the HEF input; choose a native-pixel tile that fits')
    grid = tiles.plan(width, height, args.tile, args.overlap)
    interval = args.key_interval if name == 'temporal' and candidate else 1
    runner = tiles.TileRunner(grid, key_interval=interval, threshold=args.threshold, iou=args.iou)
    return tiled(frames, model, args, runner, head), len(grid), 1


def measure(name, candidate, frames, truth, model, args, usb_id, head=None) -> dict:
    warmup, _, _ = workload(name, candidate, frames[:args.warmup], model, args, head)
    for _ in warmup:
        pass
    results, per_frame, depth = workload(name, candidate, frames, model, args, head)
    samples, predictions = [], []
    with monitor(usb_id) as trace, energy(args.energy_uj) as power:
        cpu = process_time_ns()
        start = previous = perf_counter_ns()
        for boxes, sent, row in results:
            end = perf_counter_ns()
            samples.append(dict(row, latency_ms=(end - sent) / 1e6, interval_ms=(end - previous) / 1e6,
                                detections=len(boxes)))
            predictions.append(boxes)
            previous = end
        elapsed = previous - start
        used = process_time_ns() - cpu
    if len(samples) != len(frames):
        raise RuntimeError('incomplete frame set')
    latencies = [s['latency_ms'] for s in samples]
    p50, p95 = np.percentile(latencies, [50, 95])
    fps50, fps95 = np.percentile([1e3 / s['interval_ms'] for s in samples], [50, 95])
    calls = sum(s['inferences'] for s in samples)
    return dict(arm='B' if candidate else 'A', network=model.kind, seconds=elapsed / 1e9,
                mean_fps=len(samples) * 1e9 / elapsed, fps=dict(p50=float(fps50), p95=float(fps95)),
                latency_ms=dict(p50=float(p50), p95=float(p95)), cpu_percent=100 * used / elapsed,
                peak_pending=min(depth, len(samples)), inferences=calls, tiles_per_frame=per_frame,
                head_inferences=per_frame * len(frames) if head else 0,
                input_shape=list(model.slots[0].input.shape), outputs=model.outputs,
                usb=trace.summary() if trace else None, joules=power['joules'],
                mean_watts=power['joules'] * 1e9 / elapsed if power['joules'] is not None else None,
                quality=tiles.quality(predictions, truth) if truth is not None else None, samples=samples)


def compare(a, b) -> dict:
    quality = None
    if a['quality'] is not None:
        quality = {k: b['quality'][k] - v if v is not None and b['quality'][k] is not None else None
                   for k, v in a['quality'].items()}
    return dict(fps_ratio=b['mean_fps'] / a['mean_fps'], quality_delta=quality,
                inference_fraction_saved=1 - b['inferences'] / a['inferences'],
                energy_fraction_saved=None if a['joules'] is None else 1 - b['joules'] / a['joules'])


def paired(pairs, run_arm) -> dict:
    runs, deltas = [], []
    for pair in range(pairs):
        order = (True, False) if pair % 2 else (False, True)
        results = {arm: run_arm(arm) for arm in order}
        a, b = results[False], results[True]
        if a['input_shape'] != b['input_shape']:
            raise ValueError('paired HEFs require the same input resolution')
        runs.extend(results.values())
        deltas.append(compare(a, b))
    mean, interval = paired_ratio([row['fps_ratio'] for row in deltas])
    return dict(runs=runs, pairs=deltas, fps_ratio_geomean=mean, fps_ratio_ci95=interval)
