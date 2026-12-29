"""Device-free contract and paired experiment checks for the UGen300 suite."""

from contextlib import redirect_stdout
from io import StringIO
import json
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from benchmarks.ugen300 import device, vision
from benchmarks.ugen300.__main__ import RESOLUTIONS, main, parse_args, run, sram_fit
from benchmarks.ugen300.usb import Transfers


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.sdk = MagicMock()
        self.device = MagicMock()
        self.model = self.device.create_infer_model.return_value
        self.input = MagicMock(name='image', shape=(32, 32, 3))
        self.input.name = 'image'
        self.output = MagicMock(shape=(1, 6), is_nms=False)
        self.output.name = 'scores'
        self.model.inputs, self.model.outputs = [self.input], [self.output]
        self.config = self.model.configure.return_value.__enter__.return_value
        self.pending = []
        self.error = None

        def submit(bindings, callback):
            slot, = bindings
            self.pending.append(slot)
            self.assertEqual(len(set(self.pending)), len(self.pending), 'overwrote a live buffer')
            job = MagicMock()

            def wait(timeout_ms):
                self.pending.remove(slot)
                callback(completion_info=SimpleNamespace(exception=self.error))

            job.wait.side_effect = wait
            return job

        self.config.run_async.side_effect = submit
        self.config.create_bindings.side_effect = lambda x, y: MagicMock()

    def open(self, kind):
        return device.open_hef(self.sdk, self.device, Path(__file__), kind, .25, .5)

    def test_reusable_buffers_preserve_order_and_surface_callback_failure(self):
        self.output.is_nms = True
        self.output.format.order = self.sdk.FormatOrder.HAILO_NMS_BY_CLASS
        with self.open('fused') as model:
            first, second = model.slots
            first.binding.output.return_value.get_buffer.return_value = [np.empty((0, 5))]
            self.assertFalse(np.shares_memory(first.input, second.input))
            done1, done2 = first.submit(), second.submit()
            self.assertEqual(len(self.pending), 2)
            self.assertEqual(done1()['scores'][0].shape, (0, 5))
            self.error = RuntimeError('USB fault')
            with self.assertRaisesRegex(RuntimeError, 'USB fault'):
                done2()
        self.model.configure.return_value.__exit__.assert_called_once()
        self.assertEqual(self.pending, [])

    def test_wrong_hef_and_nonfinite_audio_are_fatal(self):
        with self.assertRaisesRegex(ValueError, 'NMS'), self.open('fused'):
            self.fail('raw HEF accepted as fused')
        self.input.shape = (1, 1, 512)
        with self.open('audio') as model:
            slot, = model.slots
            slot.binding.output.return_value.get_buffer.return_value = np.array([np.nan])
            with self.assertRaisesRegex(ValueError, 'finite'):
                model.infer(np.zeros(512, dtype=np.float32))
            with self.assertRaises(ValueError):
                model.infer(np.zeros(511, dtype=np.float32))

    def test_split_features_survive_reuse_of_the_output_buffer(self):
        with self.open('backbone') as model:
            slot, = model.slots
            buffer = np.ones((1, 6), np.float32)
            slot.binding.output.return_value.get_buffer.return_value = buffer
            features = model.infer(np.zeros(self.input.shape, np.uint8))
            buffer.fill(0)
            np.testing.assert_array_equal(features, np.ones((1, 6)))

    def test_hardware_path_pins_usb_and_keeps_balanced_frame_counts(self):
        self.input.shape = (8, 8, 3)
        self.output.format.order = self.sdk.FormatOrder.HAILO_NMS_BY_CLASS
        self.sdk.VDevice.return_value.__enter__.return_value = self.device

        def create(path):
            self.output.is_nms = path.endswith('fused.hef')
            return self.model

        def bind(inputs, outputs):
            binding = MagicMock()
            detections = [np.array([[.25, .25, .75, .75, .9]])] if self.output.is_nms else np.array(
                [[.25, .25, .75, .75, .9, 0]])
            binding.output.return_value.get_buffer.return_value = detections
            return binding

        self.device.create_infer_model.side_effect = create
        self.config.create_bindings.side_effect = bind
        info = {'ugen300': {'usb/002:003': {'mbps': 10000}}}
        with tempfile.TemporaryDirectory() as directory, patch.object(device, 'preflight', return_value=(self.sdk, info)), \
                patch.dict(RESOLUTIONS, {'1080p': (8, 8)}):
            root = Path(directory)
            for file in ['raw.hef', 'fused.hef']:
                (root / file).write_text(file)
            (root / 'clip').write_bytes(bytes(8 * 8 * 3 * 3))
            (root / 'labels').write_text(json.dumps([[[2, 2, 6, 6, 0]]] * 3))
            args = parse_args(['--hardware', 'pipeline', '--pairs', '2', '--frames', '3',
                               '--raw-hef', str(root / 'raw.hef'), '--fused-hef', str(root / 'fused.hef'),
                               '--video', str(root / 'clip'), '--labels', str(root / 'labels')])
            report = run(args)
            runs = report['experiments']['pipeline']['runs']
            self.assertEqual([r['arm'] for r in runs], list('ABBA'))
            self.assertTrue(all(r['inferences'] == 3 and r['quality']['map50'] == 1 for r in runs))
            self.sdk.VDevice.assert_called_once_with(device_ids=['usb/002:003'])
            self.error = RuntimeError('USB fault')
            with self.assertRaisesRegex(RuntimeError, 'USB fault'):
                run(args)


class TransferTests(unittest.TestCase):
    def test_bulk_pairs_filter_by_address_and_handle_timestamp_wrap(self):
        trace = Transfers('usb/002:003')
        for line in ['a 4095999995 S Bo:2:003:1 -115 1024', 'a 7 C Bo:2:003:1 0 1024',
                     'b 20 S Bi:2:003:2 -115 4096', 'b 55 C Bi:2:003:2 0 23',
                     'c 0 S Bo:2:004:1 -115 33', 'c 3 C Bo:2:004:1 0 33']:
            trace.add(line)
        stats = trace.summary()
        self.assertEqual(stats['out']['bytes'], 1024)
        self.assertEqual(stats['out']['p50_us'], 12)
        self.assertEqual(stats['in']['bytes'], 23)
        self.assertEqual(stats['in']['p95_us'], 35)

    def test_capture_reassembles_split_and_coalesced_records(self):
        trace = Transfers('usb/002:003')
        stop = Event()
        stop.set()
        chunks = [b'a 10 S Bo:2:003:1 -11', b'5 1024\nb 11 S Bi:2:003:2 -115 512\n',
                  b'b 20 C Bi:2:003:2 0 512\na 30 C Bo:2:003:1 0 1024\n', BlockingIOError()]
        with patch('os.read', side_effect=chunks):
            trace.capture(0, stop)
        summary = trace.summary()
        self.assertEqual(summary['unpaired'], 0)
        self.assertEqual(summary['in']['p50_us'], 9)
        self.assertEqual(summary['out']['p50_us'], 20)

    def test_absent_data_and_failed_transfer_rejected(self):
        trace = Transfers('usb/002:003')
        with self.assertRaises(ValueError):
            trace.summary()
        with self.assertRaises(ValueError):
            trace.add('b 31 C Bi:2:003:2 -32 0')


class ExperimentTests(unittest.TestCase):
    def test_all_four_from_public_entrypoint(self):
        output = StringIO()
        with patch.object(sys, 'argv', ['ugen300', '--dry-run', '--frames', '5']), redirect_stdout(output):
            self.assertEqual(main(), 0)
        data = json.loads(output.getvalue())
        self.assertEqual(data['mode'], 'synthetic')
        self.assertEqual(set(data['experiments']), {'pipeline', 'temporal', 'spatial', 'audio'})
        for name in ('temporal', 'pipeline', 'spatial'):
            a, b = data['experiments'][name]['runs']
            self.assertEqual(len(a['samples']), 5)
            self.assertEqual(len(b['samples']), 5)
            self.assertIsNone(b['usb'])
            self.assertIsNone(b['joules'])
            self.assertGreater(b['fps']['p50'], 0)
            self.assertGreaterEqual(b['fps']['p95'], b['fps']['p50'])
            self.assertGreater(b['quality']['map50'], .5)
            if name == 'temporal':
                self.assertLess(b['inferences'], a['inferences'])
            if name == 'spatial':
                self.assertGreater(b['inferences'], a['inferences'])
            if name == 'pipeline':
                self.assertEqual(a['peak_pending'], 1)
                self.assertEqual(b['peak_pending'], 2)
                self.assertEqual(a['quality'], b['quality'])

    def test_split_cache_skips_only_the_backbone_and_scores_a_stale_prediction(self):
        frames = np.zeros((3, 8, 8, 3), np.uint8)
        frames[1:, :, :, 0] = 1
        truth = [[(x, 0, x + 2, 2, 1., 0)] for x in (0, 4, 4)]
        args = parse_args(['--dry-run', 'temporal', '--tile', '8', '--overlap', '0', '--key-interval', '2',
                           '--threshold', '1', '--warmup', '1', '--frames', '3'])
        slot = SimpleNamespace(input=np.empty_like(frames[0]))
        model = SimpleNamespace(kind='backbone', outputs={}, slots=[slot], infer=lambda x: x[0, 0, :1].copy())

        def decode(features):
            x = float(features[0]) / 2
            return {'rows': np.array([[x, 0., x + .25, .25, .9, 0.]])}

        head = MagicMock()
        head.infer.side_effect = decode
        a, b = [vision.measure('temporal', arm, frames, truth, model, args, None, head) for arm in (False, True)]
        self.assertEqual(head.infer.call_count, 8)
        self.assertEqual([s['inferences'] for s in b['samples']], [1, 0, 1])
        self.assertEqual(a['quality']['small_recall50'], 1.)
        self.assertAlmostEqual(b['quality']['small_recall50'], 2 / 3)
        self.assertLess(b['quality']['map50_95'], a['quality']['map50_95'])

    def test_paired_interval_resamples_pairs_not_frames(self):
        def arm(candidate):
            return dict(input_shape=[8, 8, 3], inferences=1, joules=None, quality=None, mean_fps=10 if candidate else 5)

        self.assertIsNone(vision.paired(1, arm)['fps_ratio_ci95'])
        np.testing.assert_allclose(vision.paired(6, arm)['fps_ratio_ci95'], [2., 2.])

    def test_no_fallback_and_no_hardware_inputs_in_dry_mode(self):
        for flags in [['--hardware', 'pipeline'], ['--dry-run', '--fused-hef', 'fake.hef'],
                      ['--dry-run', '--frames', '0'], ['--dry-run', '--threshold', 'nan']]:
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                run(parse_args(flags))

    def test_video_and_truth_must_match(self):
        with tempfile.TemporaryDirectory() as root:
            rgb = Path(root) / 'tiny.rgb'
            rgb.write_bytes(b'1' * 24)
            labels = Path(root) / 'truth.json'
            labels.write_text('[[[0,0,2,2,0]], []]')
            frames, truth = vision.load_clip(rgb, labels, 2, 2, 2)
            self.assertEqual(frames.shape, (2, 2, 2, 3))
            self.assertEqual(truth, [[(0, 0, 2, 2, 1., 0)], []])
            for invalid in ['[]', '[[], [[0, 0, 3, 2, 0]]]', '[[], [[0,0,1,1,-1]]]']:
                labels.write_text(invalid)
                with self.assertRaises(ValueError):
                    vision.load_clip(rgb, labels, 2, 2, 2)
            with self.assertRaises(ValueError):
                vision.load_clip(rgb, None, 2, 2, 3)

    def test_negative_control_rejects_stale_or_oversize_compiler_report(self):
        with tempfile.TemporaryDirectory() as root:
            report = Path(root) / 'peak.json'
            report.write_text(json.dumps(dict(hef_sha256='same', peak_sram_bytes=4096, budget_bytes=8192)))
            self.assertEqual(sram_fit(report, 'same')['spare_bytes'], 4096)
            with self.assertRaises(ValueError):
                sram_fit(report, 'other')
            report.write_text(json.dumps(dict(hef_sha256='same', peak_sram_bytes=8193, budget_bytes=8192)))
            with self.assertRaises(ValueError):
                sram_fit(report, 'same')

    def test_measured_energy_and_pairs(self):
        a = dict(inferences=10, joules=4, quality=dict(map50=.9), mean_fps=10)
        b = dict(inferences=6, joules=3, quality=dict(map50=.8), mean_fps=12)
        delta = vision.compare(a, b)
        self.assertAlmostEqual(delta['inference_fraction_saved'], .4)
        self.assertAlmostEqual(delta['energy_fraction_saved'], .25)
        self.assertAlmostEqual(delta['quality_delta']['map50'], -.1)
        self.assertAlmostEqual(delta['fps_ratio'], 1.2)
        with patch.object(Path, 'read_text', side_effect=['1000000', '2000000', '3000000', '2000000']):
            with vision.energy(Path('meter')) as sample:
                pass
            self.assertEqual(sample['joules'], 1)
            with self.assertRaises(ValueError), vision.energy(Path('meter')):
                pass
