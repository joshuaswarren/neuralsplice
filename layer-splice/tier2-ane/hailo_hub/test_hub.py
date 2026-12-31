#!/usr/bin/env python3
"""Offline & live verification tests for hailo-hub."""
import base64
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hailo_hub_api import ClipBPETokenizer, decode_audio_to_16k_f32, parse_hailo_nms_by_class
from hailo_hub_client import HailoHubClient, HailoHubError


def test_tokenizer_parity():
    tok_path = os.environ.get(
        "HAILO_HUB_TOK_JSON",
        os.path.expanduser("~/.local/share/hailo-hub/models/tokenizers/tinyclip/tokenizer.json"),
    )
    if not os.path.isfile(tok_path):
        print(f"SKIP: tokenizer parity ({tok_path} not present)")
        return
    ours = ClipBPETokenizer(tok_path, max_length=77)
    samples = [
        "a photo of a cat",
        "Write a C++20 lock-free ring buffer",
        "Hello, world! 123",
        "Analyze the trade-offs of distributed consensus protocols",
        "What's the weather in Austin, TX? It's 72F!",
        "a cute golden retriever puppy playing on grass",
    ]
    ref_py = os.environ.get("HAILO_HUB_TOK_REF_PY", sys.executable)
    ref_code = (
        "import json, sys; from tokenizers import Tokenizer; "
        f"t = Tokenizer.from_file({tok_path!r}); "
        "print(json.dumps([t.encode(s).ids for s in json.loads(sys.argv[1])]))"
    )
    proc = subprocess.run([ref_py, "-c", ref_code, json.dumps(samples)], text=True, capture_output=True)
    if proc.returncode != 0:
        print("SKIP: tokenizer parity (reference tokenizers package not installed)")
        return
    refs = json.loads(proc.stdout)
    for s, ref_ids in zip(samples, refs):
        got_ids, last_tok = ours.encode(s)
        assert got_ids.shape == (77,), f"bad shape {got_ids.shape}"
        assert list(got_ids[: len(ref_ids)]) == ref_ids, f"mismatch on {s!r}: {list(got_ids[:len(ref_ids)])} != {ref_ids}"
        assert last_tok == len(ref_ids) - 1, f"bad last_tok {last_tok} != {len(ref_ids) - 1}"
        assert all(int(x) == 49407 for x in got_ids[len(ref_ids) :]), "padding must be EOS(49407)"
    print(f"PASS: tokenizer parity ({len(samples)} prompts exact match with HF tokenizers)")


def test_audio_and_nms():
    # Generate 0.5s 48kHz stereo 16-bit WAV -> verify resample to 16kHz mono f32.
    buf = io.BytesIO()
    sr = 48000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    sig = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    stereo = np.stack([sig, sig], axis=1).reshape(-1)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    pcm_bytes, dur = decode_audio_to_16k_f32(buf.getvalue())
    assert abs(dur - 0.5) < 0.01, f"bad resampled dur={dur}"
    assert len(pcm_bytes) == 8000 * 4, f"bad pcm len={len(pcm_bytes)}"

    # Synthetic HAILO_NMS_BY_CLASS payload: class 0 has 1 box, class 16 (dog) has 1 box.
    arr = []
    for c in range(80):
        if c == 0:
            arr.extend([1.0, 0.1, 0.2, 0.8, 0.9, 0.92])
        elif c == 16:
            arr.extend([1.0, 0.3, 0.4, 0.7, 0.8, 0.65])
        else:
            arr.append(0.0)
    raw = np.asarray(arr, dtype="<f4").tobytes()
    dets = parse_hailo_nms_by_class(
        raw, 80, 0.25, {"orig_w": 640, "orig_h": 640, "scale": 1.0, "pad_x": 0, "pad_y": 0, "size": 640}
    )
    assert len(dets) == 2 and dets[0]["label"] == "person" and dets[1]["label"] == "dog", dets
    print("PASS: WAV 48kHz->16kHz resample & HAILO_NMS_BY_CLASS parser")


def test_mock_end_to_end():
    hub_dir = os.path.dirname(os.path.abspath(__file__))
    core_bin = os.environ.get("HAILO_HUB_CORE_BIN", os.path.join(hub_dir, "hailo_hub_core"))
    if not os.path.isfile(core_bin):
        print(f"SKIP: mock end-to-end ({core_bin} not built)")
        return
    with tempfile.TemporaryDirectory() as td:
        sock = os.path.join(td, "mock.sock")
        cfg = os.path.join(td, "slots.conf")
        with open(cfg, "w") as f:
            f.write(
                "whisper /tmp/Whisper-Base.hef\n"
                "tinyclip_text /tmp/tinyclip.hef float32 float32\n"
                "clip_image /tmp/clip_image.hef uint8 float32\n"
                "yolov8s /tmp/yolov8s.hef uint8 auto\n"
                "resnet50 /tmp/resnet50.hef uint8 float32\n"
                "mobilenet_v2 /tmp/mobilenet_v2.hef auto auto\n"
            )
        port = 18895
        core = subprocess.Popen(
            [core_bin, "--sock", sock, "--config", cfg, "--mock"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        api = None
        try:
            for _ in range(50):
                if os.path.exists(sock):
                    break
                time.sleep(0.05)
            assert os.path.exists(sock), "mock core failed to create socket"

            cli = HailoHubClient(sock)
            info = cli.list_slots()
            assert set(info["slots"].keys()) >= {"tinyclip_text", "clip_image", "yolov8s", "resnet50", "mobilenet_v2"}

            # Concurrent CMD_INFER + CMD_WHISPER + CMD_LOAD stress check.
            errs = []
            def worker(idx):
                try:
                    c = HailoHubClient(sock)
                    out, _ = c.infer("mobilenet_v2", bytes(224 * 224 * 3))
                    assert len(out) == 1001
                    txt, _ = c.whisper(bytes(16000 * 4))
                    assert "mock transcription" in txt
                except Exception as e:
                    errs.append(e)
            ts = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
            for t in ts: t.start()
            for t in ts: t.join()
            assert not errs, f"concurrent mock errors: {errs}"

            # Hot-load check.
            loaded = cli.load_slot("tile_slot", "/tmp/fake_tile.hef")
            assert loaded["in_bytes"] > 0

            # Error path check.
            try:
                cli.infer("nonexistent_slot", b"123")
                raise AssertionError("expected error on nonexistent slot")
            except HailoHubError as e:
                assert e.status == 2

            api = subprocess.Popen(
                [sys.executable, os.path.join(hub_dir, "hailo_hub_api.py"), "--port", str(port), "--sock", sock],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            base = f"http://127.0.0.1:{port}"
            for _ in range(50):
                try:
                    with urllib.request.urlopen(f"{base}/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.05)

            def req_json(path, payload=None):
                data = None if payload is None else json.dumps(payload).encode()
                hdrs = {} if payload is None else {"Content-Type": "application/json"}
                r = urllib.request.Request(f"{base}{path}", data=data, headers=hdrs)
                with urllib.request.urlopen(r, timeout=10) as resp:
                    return json.loads(resp.read().decode())

            assert req_json("/health")["status"] == "ok"
            status_doc = req_json("/v1/status")
            assert "slots" in status_doc
            if status_doc.get("text_embedder", {}).get("loaded", True):
                emb = req_json("/v1/embeddings", {"input": ["hello world", "write rust code"]})
                assert len(emb["data"]) == 2 and len(emb["data"][0]["embedding"]) == 512
                rt = req_json("/v1/route", {"prompt": "Write a C++17 lock-free ring buffer"})
                assert rt["route"] in ("Qwen4-35B-A3B", "Inkling-2-Mini", "selfforge-35b")

            # Test image endpoints with a synthetic PNG.
            ibuf = io.BytesIO()
            Image.new("RGB", (320, 240), (80, 120, 200)).save(ibuf, format="PNG")
            b64_img = base64.b64encode(ibuf.getvalue()).decode()
            assert req_json("/v1/vision/detect", {"image_b64": b64_img})["model"] == "yolov8s"
            cls = req_json("/v1/vision/classify", {"image_b64": b64_img})
            assert cls["predictions"][0]["class_id"] == 281
            vemb = req_json("/v1/vision/embed", {"image_b64": b64_img})
            assert vemb["dim"] == 512

            # Test audio endpoint with synthetic f32 PCM.
            ab64 = base64.b64encode(np.zeros(16000, dtype="<f4").tobytes()).decode()
            aud = req_json("/v1/audio/transcriptions", {"audio_b64": ab64, "format": "f32"})
            assert "mock transcription" in aud["text"]
            print("PASS: full mock C++ core + Python API end-to-end suite")
        finally:
            if api: api.terminate(); api.wait(timeout=5)
            core.terminate(); core.wait(timeout=5)


if __name__ == "__main__":
    test_tokenizer_parity()
    test_audio_and_nms()
    test_mock_end_to_end()
