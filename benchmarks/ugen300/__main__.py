"""Run paired UGen300 experiments and write one complete JSON document to stdout."""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from . import audio, device, vision


EXPERIMENTS = ('pipeline', 'temporal', 'spatial', 'audio')
RESOLUTIONS = {'1080p': (1920, 1080), '4k': (3840, 2160)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true', help='synthetic inputs and devices, never hardware evidence')
    mode.add_argument('--hardware', action='store_true', help='require the Spark USB preflight and supplied HEFs')
    parser.add_argument('experiment', choices=('all', *EXPERIMENTS), default='all', nargs='?')
    parser.add_argument('--pairs', type=int, help='alternating AB and BA pairs (hardware: 10, dry run: 1)')
    parser.add_argument('--video', type=Path, help='uncompressed packed RGB24 file')
    parser.add_argument('--labels', type=Path, help='JSON truth in source pixels')
    parser.add_argument('--resolution', choices=RESOLUTIONS, default='1080p')
    parser.add_argument('--frames', type=int, help='frames per arm (hardware: 120, dry run: 6)')
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--raw-hef', type=Path)
    parser.add_argument('--fused-hef', type=Path)
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--iou', type=float, default=.5)
    parser.add_argument('--usbmon', action='store_true', help='record bulk URB timing in the pipeline experiment')
    parser.add_argument('--energy-uj', type=Path, help='cumulative microjoule counter for the vision arms')
    parser.add_argument('--tile', type=int, default=640)
    parser.add_argument('--overlap', type=int, default=64)
    parser.add_argument('--sram-report', type=Path, help='spatial: HEF-specific peak and budget in bytes')
    parser.add_argument('--threshold', type=float, default=.1, help='mean absolute difference in RGB levels')
    parser.add_argument('--key-interval', type=int, default=30)
    parser.add_argument('--backbone-hef', type=Path, help='temporal: cache feature tensors instead of boxes')
    parser.add_argument('--head-hef', type=Path)
    parser.add_argument('--audio-hef', type=Path)
    parser.add_argument('--kind', choices=('vad', 'whisper'), default='vad')
    parser.add_argument('--wav', type=Path)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8080', help='local llama-server origin')
    parser.add_argument('--model', help='approved local model ID')
    parser.add_argument('--tokens', type=int, default=256)
    parser.add_argument('--margin', type=float, default=.03, help='maximum allowed fractional decode loss')
    args = parser.parse_args(argv)
    if args.pairs is None:
        args.pairs = 1 if args.dry_run else 10
    if args.frames is None:
        args.frames = 6 if args.dry_run else 120
    return args


def validate(args, names):
    if not (args.frames >= args.warmup > 0 and args.pairs > 0 and args.key_interval > 0 and args.tokens > 1):
        raise ValueError('require frames >= warmup > 0, positive pairs/key interval and at least two tokens')
    if not (0 <= args.threshold <= 255 and 0 <= args.overlap < args.tile and 0 < args.margin < 1
            and 0 < args.confidence <= 1 and 0 < args.iou < 1):
        raise ValueError('invalid tile, threshold, confidence, IoU or margin')
    if args.sram_report and 'spatial' not in names:
        raise ValueError('--sram-report applies to spatial inference')
    if args.usbmon and 'pipeline' not in names:
        raise ValueError('--usbmon applies to the pipeline comparison')
    if bool(args.backbone_hef) != bool(args.head_hef) or (args.head_hef and 'temporal' not in names):
        raise ValueError('temporal feature caching requires both --backbone-hef and --head-hef')
    if args.dry_run:
        if args.usbmon or any(isinstance(v, Path) for v in vars(args).values()):
            raise ValueError('dry runs use only synthetic inputs')
        return
    required = []
    if 'pipeline' in names:
        required.extend(['raw_hef', 'fused_hef'])
    if 'spatial' in names or ('temporal' in names and not args.head_hef):
        required.append('fused_hef')
    if 'temporal' in names or 'spatial' in names:
        required.append('labels')
    if any(name != 'audio' for name in names):
        required.append('video')
    if 'audio' in names:
        required.extend(['audio_hef', 'wav', 'model'])
    for field in required:
        if not getattr(args, field):
            raise ValueError(f"hardware run requires --{field.replace('_', '-')}")


def manifest(args) -> dict:
    hashes = {}
    for key, value in vars(args).items():
        if isinstance(value, Path) and key != 'energy_uj':
            with value.open('rb') as source:
                hashes[key] = hashlib.file_digest(source, 'sha256').hexdigest()
    return dict(mode='synthetic' if args.dry_run else 'hardware', schema='ugen300-edge/v1',
                utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(), numpy=np.__version__,
                kernel=platform.release(), arch=platform.machine(), sha256=hashes,
                config={k: v.name if isinstance(v, Path) else v for k, v in vars(args).items()}, experiments={})


def sram_fit(path, fused_digest):
    data = json.loads(path.read_text())
    peak, budget = data['peak_sram_bytes'], data['budget_bytes']
    if data['hef_sha256'] != fused_digest or type(peak) is not int or type(budget) is not int or not 0 < peak <= budget:
        raise ValueError('the compiler report must match the fused HEF and fit the SRAM budget')
    return dict(peak_sram_bytes=peak, budget_bytes=budget, spare_bytes=budget - peak)


@contextmanager
def accelerator(args, names, report):
    if args.dry_run:
        yield vision.synthetic_model, None
        return
    rt, hardware = device.preflight()
    report['hardware'] = hardware
    usb_id, = hardware['ugen300']
    if 'audio' in names:
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
                                      text=True, timeout=10).strip()
        if 'GB10' not in gpu:
            raise RuntimeError('nvidia-smi did not identify a GB10')
        hardware['gpu'] = gpu
    with rt.VDevice(device_ids=[usb_id]) as target:
        def network(kind):
            return device.open_hef(rt, target, getattr(args, kind + '_hef'), kind, args.confidence, args.iou)

        yield network, usb_id


def compare_vision(name, args, network, usb_id, frames, truth):
    split = name == 'temporal' and args.backbone_hef is not None
    trace = usb_id if name == 'pipeline' and args.usbmon else None

    def arm(candidate):
        kind = 'raw' if name == 'pipeline' and not candidate else 'fused'
        with ExitStack() as models:
            model = models.enter_context(network('backbone' if split else kind))
            head = models.enter_context(network('head')) if split else None
            return vision.measure(name, candidate, frames, truth, model, args, trace, head)

    return vision.paired(args.pairs, arm)


def run(args) -> dict:
    names = EXPERIMENTS if args.experiment == 'all' else (args.experiment,)
    validate(args, names)
    report = manifest(args)
    results = report['experiments']
    if args.sram_report:
        report['compiler_sram'] = sram_fit(args.sram_report, report['sha256']['fused_hef'])
    with accelerator(args, names, report) as (network, usb_id):
        if args.experiment != 'audio':
            width, height = RESOLUTIONS[args.resolution]
            if args.dry_run:
                frames, truth = vision.synthetic_clip(width, height, args.frames)
            else:
                frames, truth = vision.load_clip(args.video, args.labels, width, height, args.frames)
            for name in names:
                if name != 'audio':
                    results[name] = compare_vision(name, args, network, usb_id, frames, truth)
        if 'audio' in names:
            with ExitStack() as models:
                infer = None if args.dry_run else models.enter_context(network('audio')).infer
                results['audio'] = audio.run_audio(infer, kind=args.kind, wav=args.wav, endpoint=args.endpoint,
                                                   model=args.model, tokens=args.tokens, pairs=args.pairs,
                                                   margin=args.margin, dry_run=args.dry_run)
    return report


def main():
    args = parse_args()
    try:
        print(json.dumps(run(args), allow_nan=False))
    except Exception as exc:  # Include runtime and transport errors, never a partial benchmark.
        print(f'ugen300: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
