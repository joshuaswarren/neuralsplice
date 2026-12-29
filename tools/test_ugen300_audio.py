"""Mock an audio HEF and stream llama.cpp events over a local socket, without hardware."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import tempfile
from threading import Event, Thread
import unittest
from unittest.mock import patch
import wave

import numpy as np

from benchmarks.ugen300 import audio


class AudioTests(unittest.TestCase):
    def setUp(self):
        self.wav = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'speech.wav'
        self.write_audio()

    def write_audio(self, rate=16000, width=2, channels=1):
        with wave.open(str(self.wav), 'wb') as source:
            source.setparams((channels, width, rate, 0, 'NONE', ''))
            source.writeframes(np.full(530, 16384, '<i2').tobytes())

    def test_vad_tail_is_padded_not_discarded(self):
        chunks = audio.chunks(audio.load_wav(self.wav), 480)
        self.assertEqual(chunks.shape, (2, 480))
        self.assertEqual(chunks.dtype, np.float32)
        np.testing.assert_array_equal(chunks[0], .5)
        np.testing.assert_array_equal(chunks[1, :50], .5)
        np.testing.assert_array_equal(chunks[1, 50:], 0.)

    def test_rejects_malformed_or_truncated_wav(self):
        self.wav.write_bytes(self.wav.read_bytes()[:-2])
        with self.assertRaises(ValueError):
            audio.load_wav(self.wav)
        for options in [{'rate': 8000}, {'width': 1}, {'channels': 2}]:
            self.write_audio(**options)
            with self.assertRaises(ValueError):
                audio.load_wav(self.wav)

    def test_whisper_slaney_1khz_and_silence(self):
        tone = .5 * np.sin(2 * np.pi * np.arange(480000) / 16)
        features = audio.logmel_features(tone.astype(np.float32))
        self.assertEqual(features.shape, (80, 3000))
        self.assertEqual(features.dtype, np.float32)
        self.assertEqual(int(features[:, 100].argmax()), 26)
        np.testing.assert_allclose(features[:, -2], features[:, 100], atol=1e-4)
        self.assertEqual(int(features[:, -1].argmax()), 26)
        np.testing.assert_allclose(audio.logmel_features(np.zeros(480000, np.float32)), -1.5)

    def test_dry_runs_both_audio_paths_without_a_socket_or_a_speed_claim(self):
        for kind in ('vad', 'whisper'):
            with patch.object(audio, 'HTTPConnection', side_effect=AssertionError('socket in dry run')):
                result = audio.run_audio(None, kind=kind, wav=None, endpoint=None, model=None, tokens=8,
                                         pairs=2, margin=.03, dry_run=True)
            self.assertEqual(result['verdict'], 'not-measured')
            self.assertEqual([r['arm'] for r in result['runs']], list('ABBA'))
            self.assertIsNone(result['ratio_ci95'])
            self.assertTrue(result['runs'][1]['audio']['chunks'])
            json.dumps(result, allow_nan=False)

    def test_invalid_hef_output_is_not_silence(self):
        for output in ([], [1.1], [-.1], [np.nan], [.25, .75]):
            with self.assertRaises(ValueError):
                audio.summarize_output('vad', np.array(output))
        with self.assertRaises(ValueError):
            audio.summarize_output('whisper', np.array([.5]))

    def test_only_local_server_origins(self):
        for origin in ('https://example.org', 'http://other', 'http://127.0.0.1/v1', 'http://a@localhost'):
            with self.assertRaises(ValueError):
                audio.local_server(origin)

    def test_negative_control_slowdown_insufficient_pairs_and_no_overlap(self):
        self.assertEqual(audio.verdict([1.] * 6, .03, True)['verdict'], 'non-inferior')
        self.assertEqual(audio.verdict([.8] * 6, .03, True)['verdict'], 'slower')
        self.assertEqual(audio.verdict([1.] * 5, .03, True)['verdict'], 'inconclusive')
        self.assertEqual(audio.verdict([1.] * 6, .03, False)['verdict'], 'inconclusive')
        late = audio.audio_stats([(.02, .04, .041, .9)], .03, .05)
        self.assertEqual(late['missed_deadlines'], 1)
        self.assertFalse(late['valid'])
        outside = audio.audio_stats([(.01, .02, .021, .9)], .03, .009)
        self.assertEqual(outside['infer_overlap_s'], 0)
        self.assertFalse(outside['valid'])
        self.assertFalse(audio.audio_stats([(.01, .02, .021, .9)], .03, .31)['valid'])

    def test_paced_inference_runs_during_decode_and_measures_server_rates(self):
        requested, submitted = [], Event()
        phases = iter('W' + 'ABBA' * 3)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                self.send_response(200 if self.path == '/v1/models' else 404)
                self.end_headers()
                self.wfile.write(b'{"data":[{"id":"tiny"}]}')

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requested.append(request)
                phase = next(phases)
                submitted.clear()
                self.send_response(200 if self.path == '/completion' else 404)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                self.wfile.write(b'data: {"content":"first","stop":false}\n\n')
                if phase == 'B' and not submitted.wait(10):
                    return
                self.wfile.write(b'data: {"content":" last","stop":false}\n\n')
                timing = dict(predicted_n=request['n_predict'], predicted_per_second=.08 if phase == 'B' else .1)
                self.wfile.write(b'data: ' + json.dumps(dict(stop=True, timings=timing)).encode() + b'\n\n')

        def vad(x):
            self.assertEqual(x.shape, (480,))
            submitted.set()
            return np.array([.9], np.float32)

        with HTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = Thread(target=server.serve_forever, args=(.01,))
            thread.start()
            try:
                report = audio.run_audio(vad, kind='vad', wav=self.wav, endpoint=f'http://127.0.0.1:{server.server_port}',
                                         model='tiny', tokens=8, pairs=6, margin=.03, dry_run=False)
            finally:
                server.shutdown()
                thread.join()
        self.assertTrue(all(q['stream'] and q['ignore_eos'] and q['model'] == 'tiny' for q in requested))
        self.assertEqual([r['arm'] for r in report['runs']], list('ABBA' * 3))
        np.testing.assert_allclose(report['ratios'], [.8] * 6)
        self.assertLess(report['ratio_ci95'][1], .97)
        self.assertFalse(report['runs'][1]['audio']['valid'])
        self.assertEqual(report['verdict'], 'inconclusive')
        self.assertGreater(report['runs'][1]['audio']['infer_overlap_s'], 0.)
        self.assertIsNone(report['runs'][0]['audio'])

    def test_incomplete_or_divergent_generation_fails(self):
        for timing in ({}, {'predicted_n': 3, 'predicted_per_second': 4},
                       {'predicted_n': 4, 'predicted_per_second': float('nan')}):
            with self.assertRaises(ValueError):
                audio.check_decode(timing, 4, 'hello', None)
        with self.assertRaises(ValueError):
            audio.check_decode(dict(predicted_n=4, predicted_per_second=4), 4, 'other', 'original')

    def test_worker_error_fails_the_run(self):
        with patch.object(audio, 'synthetic_infer', side_effect=RuntimeError('USB reset')):
            with self.assertRaisesRegex(RuntimeError, 'USB reset'):
                audio.run_audio(None, kind='vad', wav=None, endpoint=None, model=None,
                                tokens=8, pairs=1, margin=.03, dry_run=True)
