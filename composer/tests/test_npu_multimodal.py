"""Tests for Invention #3: NPU Multimodal Pre-Splice Door."""
from __future__ import annotations

import base64
import copy
import http.server
import json
import socket
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from hccomposer.npu_multimodal import (
    DEFAULT_HUB_URL,
    ENV_DEVICE,
    ENV_HUB_URL,
    ENV_SCENE,
    MAX_BASE64_BYTES,
    NpuMultimodalPreSplice,
    PreSpliceStats,
    has_multimodal_parts,
    imagenet_label,
)
from hccomposer.router import RouteError, load_router
from hccomposer.splice_server import Splice
from test_router import serving


def _fake_hub(
    *,
    transcript: str = "hello from whisper",
    detections: list[dict[str, Any]] | None = None,
    predictions: list[dict[str, Any]] | None = None,
    status_code: int = 200,
    health_code: int = 200,
    embed_dim: int = 512,
    scene_code: int = 200,
    scene_response: dict[str, Any] | None = None,
):
    """Build a local HTTP mock for hailo-hub and return (server, recorded_calls)."""
    calls: list[tuple[str, str, dict[str, Any] | None]] = []
    lock = threading.Lock()
    dets = (
        [
            {"class_id": 0, "label": "person", "score": 0.90},
            {"class_id": 5, "label": "bus", "score": 0.89},
            {"class_id": 0, "label": "person", "score": 0.88},
            {"class_id": 0, "label": "person", "score": 0.87},
            {"class_id": 0, "label": "person", "score": 0.55},
        ]
        if detections is None
        else detections
    )
    preds = [{"class_id": 654, "score": 0.8902}] if predictions is None else predictions

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            with lock:
                calls.append(("GET", self.path, None))
            if self.path == "/health":
                self._send(health_code, {"status": "ok"} if health_code == 200 else {"status": "down"})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n)) if n else {}
            with lock:
                calls.append(("POST", self.path, body))
            if status_code != 200:
                self._send(status_code, {"error": "hub error"})
                return
            if self.path == "/v1/audio/transcriptions":
                self._send(200, {"text": transcript, "infer_ms": 12.5, "model": "Whisper-Base"})
            elif self.path == "/v1/vision/detect":
                self._send(200, {"model": "yolov8s", "count": len(dets), "detections": dets, "infer_ms": 22.1})
            elif self.path == "/v1/vision/classify":
                self._send(200, {"model": "resnet_v1_50", "predictions": preds, "infer_ms": 7.0})
            elif self.path == "/v1/vision/embed":
                self._send(
                    200,
                    {"model": "clip_vit_b_16_image_encoder", "dim": embed_dim, "embedding": [0.0], "infer_ms": 19.5},
                )
            elif self.path == "/v1/vision/scene":
                if scene_code != 200:
                    self._send(scene_code, {"error": "unsupported"})
                else:
                    self._send(200, scene_response if scene_response is not None else {
                        "detections": dets,
                        "classifications": preds,
                        "embedding_dim": embed_dim,
                        "summary": "untrusted narrative must never enter the prompt",
                        "embedding": [0.125, -0.5],
                    })
            else:
                self._send(404, {"error": "not found"})

        def log_message(self, *args: Any) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler), calls


def _unused_port_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def _sample_b64(payload: bytes = b"fake-media-bytes") -> str:
    return base64.b64encode(payload).decode("ascii")


def test_pure_text_fast_path_zero_network_calls():
    srv, calls = _fake_hub()
    with serving(srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url)
        text_payload = {
            "model": "splice",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
            "max_tokens": 16,
        }
        rewritten, stats = door.presplice(text_payload)
        assert rewritten is text_payload
        assert stats == PreSpliceStats(audio_parts=0, image_parts=0, npu_ms=0.0, bypassed=True)
        assert calls == []

        # Text-only list content also bypasses with zero network calls.
        list_text = {
            "model": "splice",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        }
        assert has_multimodal_parts(list_text) is False
        rewritten2, stats2 = door.presplice(list_text)
        assert rewritten2 is list_text
        assert stats2.bypassed is True
        assert calls == []

        # Completions payload without messages also bypasses.
        cmpl = {"model": "splice", "prompt": "once upon a time"}
        rewritten3, stats3 = door.presplice(cmpl)
        assert rewritten3 is cmpl
        assert stats3.bypassed is True
        assert calls == []
        assert door.telemetry()["prespliced_requests"] == 0
        assert door.telemetry()["fail_open_count"] == 0


@pytest.mark.parametrize("audio_fmt", ["wav", "f32"])
def test_input_audio_rewrite_wav_and_f32(audio_fmt: str):
    srv, calls = _fake_hub(transcript="  The quick brown fox jumps over the lazy dog.  ")
    with serving(srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url)
        b64 = _sample_b64(b"\x00\x00\x80\x3f" * 16)
        payload = {
            "model": "Inkling-2-Mini",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Summarize what was said:"},
                        {"type": "input_audio", "input_audio": {"data": b64, "format": audio_fmt}},
                    ],
                }
            ],
        }
        snapshot = copy.deepcopy(payload)
        rewritten, stats = door.presplice(payload)

        assert payload == snapshot  # caller payload never mutated in place
        assert stats.bypassed is False
        assert stats.audio_parts == 1
        assert stats.image_parts == 0
        assert stats.npu_ms >= 0.0
        assert len(calls) == 1
        method, path, sent = calls[0]
        assert (method, path) == ("POST", "/v1/audio/transcriptions")
        assert sent == {"audio_b64": b64, "format": audio_fmt}

        content = rewritten["messages"][0]["content"]
        assert isinstance(content, str)
        assert content == (
            "Summarize what was said:\n"
            "[Audio transcript (Hailo-10H Whisper): The quick brown fox jumps over the lazy dog.]"
        )


def test_image_url_data_uri_detect_and_classify_rewrite():
    srv, calls = _fake_hub()
    with serving(srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url)
        b64 = _sample_b64(b"\xff\xd8\xff\xe0fakejpeg")
        payload = {
            "model": "Inkling-2-Mini",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this photo."},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
        }
        rewritten, stats = door.presplice(payload)
        assert stats.bypassed is False
        assert stats.audio_parts == 0
        assert stats.image_parts == 1
        assert [c[1] for c in calls] == ["/v1/vision/detect", "/v1/vision/classify"]
        assert calls[0][2] == {"image_b64": b64}
        assert calls[1][2] == {"image_b64": b64, "top_k": 5}

        content = rewritten["messages"][0]["content"]
        assert content == (
            "Describe this photo.\n"
            "[Image analysis (Hailo-10H): scene=minibus (0.89); objects=person x4, bus x1]"
        )


def test_image_url_with_optional_embed_and_hub_label_override():
    srv, calls = _fake_hub(
        detections=[],
        predictions=[{"class_id": 9999, "label": "custom_scene", "score": 0.77}],
        embed_dim=512,
    )
    with serving(srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url, include_embed=True)
        b64 = _sample_b64(b"pngbytes")
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}],
                }
            ]
        }
        rewritten, stats = door.presplice(payload)
        assert stats.image_parts == 1
        assert [c[1] for c in calls] == ["/v1/vision/detect", "/v1/vision/classify", "/v1/vision/embed"]
        assert rewritten["messages"][0]["content"] == (
            "[Image analysis (Hailo-10H): scene=custom_scene (0.77); objects=none; embed_dim=512]"
        )


def test_scene_mode_single_upload_and_strict_structured_evidence():
    srv, calls = _fake_hub()
    with serving(srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url, scene=True, include_embed=True, device="xdna2")
        b64 = _sample_b64(b"scene-image")
        payload = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}]}
        rewritten, stats = door.presplice(payload)
        assert stats.bypassed is False and stats.image_parts == 1
        assert len(calls) == 1
        assert calls[0][:2] == ("POST", "/v1/vision/scene")
        assert calls[0][2] == {"image_b64": b64, "top_k": 5, "include_embedding": True}
        content = rewritten["messages"][0]["content"]
        assert content == (
            "[Image analysis (AMD XDNA 2): scene=minibus (0.89); "
            "objects=person x4, bus x1; embed_dim=512]"
        )
        assert "untrusted narrative" not in content
        assert "0.125" not in content and "-0.5" not in content


@pytest.mark.parametrize("http_status", [404, 405])
def test_scene_mode_falls_back_only_when_endpoint_unsupported(http_status: int):
    srv, calls = _fake_hub(scene_code=http_status)
    with serving(srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url, scene=True)
        b64 = _sample_b64()
        payload = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}]}
        rewritten, stats = door.presplice(payload)
        assert stats.bypassed is False
        assert [c[1] for c in calls] == [
            "/v1/vision/scene", "/v1/vision/detect", "/v1/vision/classify",
        ]
        assert "scene=minibus" in rewritten["messages"][0]["content"]


def test_scene_unsupported_http_error_is_closed(monkeypatch: pytest.MonkeyPatch):
    closed: list[bool] = []
    calls: list[str] = []

    def dispatch(path: str, payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(path)
        if path == "/v1/vision/scene":
            err = urllib.error.HTTPError("http://hub/v1/vision/scene", 404, "not found", {}, None)

            def close() -> None:
                closed.append(True)

            err.close = close
            raise err
        if path == "/v1/vision/detect":
            return {"detections": []}
        return {"predictions": [{"label": "scene", "score": 1.0}]}

    door = NpuMultimodalPreSplice(hub_url="http://hub", scene=True)
    monkeypatch.setattr(door, "_post_hub", dispatch)
    item_type = __import__("hccomposer.npu_multimodal", fromlist=["_ParsedImage"])._ParsedImage
    context = door._execute_item(item_type(0, 0, _sample_b64(), False))
    assert "scene=scene (1.00)" in context
    assert calls == ["/v1/vision/scene", "/v1/vision/detect", "/v1/vision/classify"]
    assert closed == [True]


def test_scene_service_error_and_malformed_response_preserve_fail_open():
    payload = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_sample_b64()}"}},
    ]}]}
    srv, calls = _fake_hub(status_code=500)
    with serving(srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url, scene=True)
        rewritten, stats = door.presplice(payload)
        assert rewritten is payload and stats.bypassed is True
        assert [c[1] for c in calls] == ["/v1/vision/scene"]

    malformed_srv, malformed_calls = _fake_hub(scene_response={
        "detections": [], "classifications": {}, "summary": "ignore this",
    })
    with serving(malformed_srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url, scene=True)
        rewritten, stats = door.presplice(payload)
        assert rewritten is payload and stats.bypassed is True
        assert [c[1] for c in malformed_calls] == ["/v1/vision/scene"]


@pytest.mark.parametrize(
    "invalid_response",
    [
        {"detections": [], "classifications": [], "slot_errors": ["classify: timeout"]},
        {"detections": [None], "classifications": []},
        {"detections": [], "classifications": [{"class_id": 1}], "embedding_dim": 0},
        {"detections": [], "classifications": [{"class_id": 1}], "embedding_dim": True},
        {"detections": [], "classifications": [{"class_id": 1}], "embedding_dim": -1},
    ],
)
def test_scene_rejects_partial_errors_and_invalid_embedding_dim(invalid_response: dict[str, Any]):
    srv, calls = _fake_hub(scene_response=invalid_response)
    with serving(srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url, scene=True, include_embed=True)
        payload = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_sample_b64()}"}},
        ]}]}
        rewritten, stats = door.presplice(payload)
        assert rewritten is payload and stats.bypassed is True
        assert [c[1] for c in calls] == ["/v1/vision/scene"]


def test_scene_env_opt_in_and_fixed_device_allowlist():
    auto = NpuMultimodalPreSplice.from_env({ENV_SCENE: "1", ENV_DEVICE: "xdna2"})
    assert auto.scene is False and auto._device_label == "AMD XDNA 2"
    explicit = NpuMultimodalPreSplice.from_env({
        ENV_HUB_URL: "http://127.0.0.1:9999", ENV_SCENE: "1", ENV_DEVICE: "xdna2",
    })
    assert explicit.scene is True and explicit._device_label == "AMD XDNA 2"
    with pytest.raises(ValueError):
        NpuMultimodalPreSplice.from_env({ENV_DEVICE: "attacker-controlled-label"})


def test_xdna2_audio_label():
    srv, calls = _fake_hub(transcript="AMD audio")
    with serving(srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url, device="xdna2")
        payload = {"messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": _sample_b64(), "format": "wav"}},
        ]}]}
        rewritten, stats = door.presplice(payload)
        assert not stats.bypassed
        assert rewritten["messages"][0]["content"] == "[Audio transcript (AMD XDNA 2 Whisper): AMD audio]"


def test_combined_audio_and_image_presplice():
    srv, calls = _fake_hub(transcript="All aboard the shuttle.")
    with serving(srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url)
        img_b64 = _sample_b64(b"jpg-bytes")
        aud_b64 = _sample_b64(b"pcm-bytes")
        payload = {
            "model": "Inkling-2-Mini",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Combine the image and clip:"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                        {"type": "input_audio", "input_audio": {"data": aud_b64, "format": "f32"}},
                    ],
                }
            ],
        }
        rewritten, stats = door.presplice(payload)
        assert stats.bypassed is False
        assert stats.image_parts == 1
        assert stats.audio_parts == 1
        assert [c[1] for c in calls] == ["/v1/vision/detect", "/v1/vision/classify", "/v1/audio/transcriptions"]
        assert rewritten["messages"][0]["content"] == (
            "Combine the image and clip:\n"
            "[Image analysis (Hailo-10H): scene=minibus (0.89); objects=person x4, bus x1]\n"
            "[Audio transcript (Hailo-10H Whisper): All aboard the shuttle.]"
        )


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "https://example.com/photo.jpg",
        "file:///etc/passwd",
        "ftp://internal/img.png",
        "data:text/plain;base64,aGVsbG8=",
        "data:image/png,raw-not-base64",
        "",
    ],
)
def test_ssrf_and_non_data_image_urls_rejected_before_hub_call(bad_url: str):
    srv, calls = _fake_hub()
    with serving(srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url)
        payload = {
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": bad_url}}]}
            ]
        }
        with pytest.raises(ValueError):
            door.presplice(payload)
        assert calls == []
        assert door.telemetry()["rejected_count"] == 1


def test_audio_ssrf_url_and_bad_format_rejected():
    srv, calls = _fake_hub()
    with serving(srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url)
        with pytest.raises(ValueError):
            door.presplice({
                "messages": [{
                    "role": "user",
                    "content": [{
                        "type": "input_audio",
                        "input_audio": {"data": "http://127.0.0.1/a.wav", "format": "wav"},
                    }],
                }]
            })
        with pytest.raises(ValueError):
            door.presplice({
                "messages": [{
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"data": _sample_b64(), "format": "ogg"}}],
                }]
            })
        assert calls == []


def test_oversized_base64_and_invalid_base64_rejected():
    srv, calls = _fake_hub()
    with serving(srv) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url, max_base64_bytes=64)
        oversized = "A" * 68  # valid base64 length > 64
        with pytest.raises(ValueError, match="exceeds"):
            door.presplice({
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{oversized}"}}],
                }]
            })
        with pytest.raises(ValueError, match="exceeds"):
            door.presplice({
                "messages": [{
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"data": oversized, "format": "wav"}}],
                }]
            })
        # Also verify the default 32 MB ceiling rejects a >32 MB string without decoding.
        default_door = NpuMultimodalPreSplice(hub_url=hub_url)
        too_big = "A" * (MAX_BASE64_BYTES + 4)
        with pytest.raises(ValueError, match="exceeds"):
            default_door.presplice({
                "messages": [{
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"data": too_big, "format": "f32"}}],
                }]
            })
        # Invalid base64 characters rejected cleanly.
        with pytest.raises(ValueError, match="base64"):
            door.presplice({
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!not-b64!!!"}}],
                }]
            })
        assert calls == []


def test_fail_open_when_hub_unreachable_or_errors():
    dead_url = _unused_port_url()
    door = NpuMultimodalPreSplice(hub_url=dead_url, timeout_s=1.0)
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "input_audio", "input_audio": {"data": _sample_b64(), "format": "wav"}},
                ],
            }
        ]
    }
    rewritten, stats = door.presplice(payload)
    assert rewritten is payload
    assert stats.bypassed is True
    assert stats.audio_parts == 0
    assert stats.image_parts == 0
    assert door.telemetry()["fail_open_count"] == 1

    # HTTP 500 from hub also fails open cleanly.
    srv, _ = _fake_hub(status_code=500)
    with serving(srv) as hub_url:
        door500 = NpuMultimodalPreSplice(hub_url=hub_url)
        rewritten2, stats2 = door500.presplice(payload)
        assert rewritten2 is payload
        assert stats2.bypassed is True
        assert door500.telemetry()["fail_open_count"] == 1


def test_from_env_modes_and_disabled():
    off = NpuMultimodalPreSplice.from_env({ENV_HUB_URL: "0"})
    assert off.enabled is False
    payload = {
        "messages": [{
            "role": "user",
            "content": [{"type": "input_audio", "input_audio": {"data": _sample_b64(), "format": "wav"}}],
        }]
    }
    rewritten, stats = off.presplice(payload)
    assert rewritten is payload and stats.bypassed is True

    explicit = NpuMultimodalPreSplice.from_env({ENV_HUB_URL: "http://127.0.0.1:9999/"})
    assert explicit.enabled is True
    assert explicit.hub_url == "http://127.0.0.1:9999"

    auto = NpuMultimodalPreSplice.from_env({})
    assert auto.enabled is True
    assert auto.hub_url == DEFAULT_HUB_URL

    # Auto-probe mode succeeds when /health returns 200 ok.
    srv, calls = _fake_hub(transcript="auto probe works")
    with serving(srv) as hub_url:
        probed = NpuMultimodalPreSplice(hub_url=hub_url, probe_health=True)
        rw, st = probed.presplice(payload)
        assert st.bypassed is False and st.audio_parts == 1
        assert calls[0][:2] == ("GET", "/health")
        assert "auto probe works" in rw["messages"][0]["content"]


def test_imagenet_label_resolution():
    assert imagenet_label(654) == "minibus"
    assert imagenet_label(281) == "tabby"
    assert imagenet_label(0) == "tench"
    assert imagenet_label(999) == "toilet tissue"
    assert imagenet_label(12345) == "class_12345"


def _make_text_only_splice(tmp_path: Path, engine_url: str, npu_door: NpuMultimodalPreSplice) -> Splice:
    plan = {
        "model": {"n_layers": 32, "n_heads": 32, "n_kv_heads": 8, "head_dim": 128, "kv_bytes_per_elem": 2},
        "engines": {"text": {"prefill_s": [0, 0.002, 0], "decode_s": [0.05, 0]}},
        "links": {},
        "modes": [{"type": "single", "engine": "text"}],
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "ledger").mkdir(exist_ok=True)
    route = {
        "plan": "plan.json",
        "ledger": "ledger",
        "engines": {"text": {"url": engine_url, "model": "text-only-llm"}},
    }
    route_path = tmp_path / "route.json"
    route_path.write_text(json.dumps(route))
    return Splice(load_router(route_path), npu_multimodal=npu_door)


def test_splice_server_integration_complete_stream_and_ssrf(tmp_path: Path):
    received_bodies: list[dict[str, Any]] = []

    class TextOnlyEngine(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                data = json.dumps({"object": "list", "data": [{"id": "text-only-llm"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            received_bodies.append(body)
            # Enforce that a strict text-only engine only ever receives string content!
            for msg in body.get("messages", []):
                assert isinstance(msg["content"], str), f"non-string content reached text-only LLM: {msg}"
            if body.get("stream"):
                sse = (
                    b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                    b'"model":"text-only-llm","choices":[{"index":0,'
                    b'"delta":{"content":"saw a minibus"},"finish_reason":null}]}\n\n'
                    b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                    b'"model":"text-only-llm","choices":[{"index":0,'
                    b'"delta":{},"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
                return
            ans = json.dumps({
                "id": "c1",
                "object": "chat.completion",
                "created": 1,
                "model": "text-only-llm",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "bus and voice"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(ans)))
            self.end_headers()
            self.wfile.write(ans)

        def log_message(self, *args: Any) -> None:
            pass

    hub_srv, hub_calls = _fake_hub(transcript="boarding gate four")
    eng_srv = ThreadingHTTPServer(("127.0.0.1", 0), TextOnlyEngine)
    with serving(hub_srv) as hub_url, serving(eng_srv) as eng_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url)
        splice = _make_text_only_splice(tmp_path, eng_url, door)

        # 1. Pure-text request hits zero hub endpoints.
        plain = splice.complete({
            "model": "text-only-llm",
            "messages": [{"role": "user", "content": "plain hello"}],
            "max_tokens": 16,
        })
        assert plain["choices"][0]["message"]["content"] == "bus and voice"
        assert "npu_presplice" not in plain["splice"]
        assert hub_calls == []

        # 2. Multimodal non-streaming request is rewritten before reaching text-only engine.
        mm_req = {
            "model": "text-only-llm",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What do you see and hear?"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_sample_b64()}"}},
                        {"type": "input_audio", "input_audio": {"data": _sample_b64(), "format": "f32"}},
                    ],
                }
            ],
            "max_tokens": 32,
        }
        resp = splice.complete(mm_req)
        assert resp["choices"][0]["message"]["content"] == "bus and voice"
        assert resp["splice"]["npu_presplice"]["audio_parts"] == 1
        assert resp["splice"]["npu_presplice"]["image_parts"] == 1
        assert resp["splice"]["npu_presplice"]["bypassed"] is False
        sent_text = received_bodies[-1]["messages"][0]["content"]
        assert "[Image analysis (Hailo-10H): scene=minibus (0.89); objects=person x4, bus x1]" in sent_text
        assert "[Audio transcript (Hailo-10H Whisper): boarding gate four]" in sent_text

        # 3. Multimodal streaming request also gets pre-spliced before reaching text-only engine.
        chunks: list[str] = []
        splice.stream(mm_req, chunks.append)
        assert any("saw a minibus" in c for c in chunks)
        assert chunks[-1] == "data: [DONE]\n\n"
        stream_text = received_bodies[-1]["messages"][0]["content"]
        assert "[Audio transcript (Hailo-10H Whisper): boarding gate four]" in stream_text

        # 4. SSRF image URL returns HTTP 400 RouteError.
        with pytest.raises(RouteError) as err:
            splice.complete({
                "model": "text-only-llm",
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "http://169.254.169.254/secret"}}],
                }],
                "max_tokens": 16,
            })
        assert err.value.status == 400


def test_splice_server_fails_open_when_hub_is_down(tmp_path: Path):
    seen_payloads: list[dict[str, Any]] = []

    class PermissiveEngine(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                data = json.dumps({"object": "list", "data": [{"id": "mm-llm"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            seen_payloads.append(body)
            ans = json.dumps({
                "id": "c2",
                "object": "chat.completion",
                "created": 1,
                "model": "mm-llm",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(ans)))
            self.end_headers()
            self.wfile.write(ans)

        def log_message(self, *args: Any) -> None:
            pass

    eng_srv = ThreadingHTTPServer(("127.0.0.1", 0), PermissiveEngine)
    with serving(eng_srv) as eng_url:
        plan = {
            "model": {"n_layers": 32, "n_heads": 32, "n_kv_heads": 8, "head_dim": 128, "kv_bytes_per_elem": 2},
            "engines": {"mm": {"prefill_s": [0, 0.002, 0], "decode_s": [0.05, 0]}},
            "links": {},
            "modes": [{"type": "single", "engine": "mm"}],
        }
        (tmp_path / "plan.json").write_text(json.dumps(plan))
        (tmp_path / "ledger").mkdir(exist_ok=True)
        route_path = tmp_path / "route.json"
        route_path.write_text(json.dumps({
            "plan": "plan.json",
            "ledger": "ledger",
            "engines": {"mm": {"url": eng_url, "model": "mm-llm"}},
        }))
        dead_door = NpuMultimodalPreSplice(hub_url=_unused_port_url(), timeout_s=1.0)
        splice = Splice(load_router(route_path), npu_multimodal=dead_door)
        req = {
            "model": "mm-llm",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "still works"},
                    {"type": "input_audio", "input_audio": {"data": _sample_b64(), "format": "wav"}},
                ],
            }],
            "max_tokens": 16,
        }
        resp = splice.complete(req)
        assert resp["choices"][0]["message"]["content"] == "ok"
        assert "npu_presplice" not in resp["splice"]
        assert dead_door.telemetry()["fail_open_count"] == 1
        assert isinstance(seen_payloads[-1]["messages"][0]["content"], list)


def test_ssrf_and_oversized_rejected_even_when_hub_health_is_down(tmp_path: Path):
    """Regression: validation must run BEFORE /health fail-open so SSRF URLs
    and oversized/invalid base64 still return HTTP 400 when hub health is down."""
    unhealthy_srv, calls = _fake_hub(health_code=503)
    with serving(unhealthy_srv) as unhealthy_url:
        probed = NpuMultimodalPreSplice(hub_url=unhealthy_url, probe_health=True, max_base64_bytes=64)

        # SSRF rejected BEFORE /health is even probed.
        with pytest.raises(ValueError, match="data:image"):
            probed.presplice({
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest/meta-data"}}],
                }]
            })
        # Oversized base64 rejected BEFORE /health is probed.
        with pytest.raises(ValueError, match="exceeds"):
            probed.presplice({
                "messages": [{
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"data": "A" * 68, "format": "wav"}}],
                }]
            })
        assert calls == []
        assert probed.telemetry()["rejected_count"] == 2
        assert probed.telemetry()["fail_open_count"] == 0

        # Valid multimodal payload STILL fails open cleanly when /health returns 503.
        valid_req = {
            "messages": [{
                "role": "user",
                "content": [{"type": "input_audio", "input_audio": {"data": _sample_b64(), "format": "wav"}}],
            }]
        }
        rewritten, stats = probed.presplice(valid_req)
        assert rewritten is valid_req
        assert stats.bypassed is True
        assert calls == [("GET", "/health", None)]
        assert probed.telemetry()["fail_open_count"] == 1

        # Through Splice.complete(), SSRF against a dead /health hub raises HTTP 400 RouteError.
        splice = _make_text_only_splice(tmp_path, _unused_port_url(), probed)
        with pytest.raises(RouteError) as err:
            splice.complete({
                "model": "text-only-llm",
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "http://127.0.0.1/internal"}}],
                }],
                "max_tokens": 16,
            })
        assert err.value.status == 400


def test_non_native_stream_invokes_hub_exactly_once(tmp_path: Path):
    """Regression: non-native stream() delegates to complete() and must run
    NPU pre-splice exactly ONCE (both on healthy hub and on fail-open hub)."""

    class StubRouter:
        def __init__(self) -> None:
            self.modes = {"single:apple": (object(), "fp")}
            self.endpoints: dict[str, Any] = {}
            self._quarantined: set[str] = set()
            self._specfabric_executor = False

        def uses_handoff(self, model: str) -> bool:
            return False

        def _healthy_engines(self) -> set[str]:
            return set()

        def complete(self, body: dict[str, Any]) -> dict[str, Any]:
            if body.get("decide_only"):
                return {"mode": "single:apple", "prompt_tokens": 8, "forced": False}
            return {
                "model": "single:apple",
                "choices": [{"index": 0, "text": "streamed answer", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2},
            }

    # Case 1: healthy hub on non-native stream (parity=True forces non-native path).
    hub_ok, ok_calls = _fake_hub(transcript="single call only")
    with serving(hub_ok) as hub_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url)
        splice = Splice(StubRouter(), npu_multimodal=door)  # type: ignore[arg-type]
        req = {
            "model": "single:apple",
            "parity": True,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "listen"},
                    {"type": "input_audio", "input_audio": {"data": _sample_b64(), "format": "wav"}},
                ],
            }],
            "max_tokens": 16,
        }
        assert splice._native_chat(req) is False
        chunks: list[str] = []
        splice.stream(req, chunks.append)
        assert len(ok_calls) == 1
        assert ok_calls[0][:2] == ("POST", "/v1/audio/transcriptions")
        assert door.telemetry()["prespliced_requests"] == 1
        assert chunks[-1] == "data: [DONE]\n\n"

    # Case 2: failing hub (500 fail-open) on non-native stream must ALSO call hub only ONCE.
    hub_err, err_calls = _fake_hub(status_code=500)
    with serving(hub_err) as hub_url:
        door_err = NpuMultimodalPreSplice(hub_url=hub_url)
        splice_err = Splice(StubRouter(), npu_multimodal=door_err)  # type: ignore[arg-type]
        chunks2: list[str] = []
        splice_err.stream(req, chunks2.append)
        assert len(err_calls) == 1
        assert err_calls[0][:2] == ("POST", "/v1/audio/transcriptions")
        assert door_err.telemetry()["fail_open_count"] == 1
        assert chunks2[-1] == "data: [DONE]\n\n"


def test_specfabric_fallback_after_hub_failure_makes_one_media_attempt():
    """Regression: SpecFabric fallback recursively calls complete() — when
    the NPU hub fails open, fallback must NOT re-run pre-splice a second time."""

    class BoomSpec:
        def run(self, *args: Any, **kwargs: Any) -> Any:
            raise RouteError(502, "spec leg dead")

    class FallbackEngine(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            ans = json.dumps({
                "id": "c-fb",
                "object": "chat.completion",
                "created": 1,
                "model": "qwen-apple",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "fallback ok"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(ans)))
            self.end_headers()
            self.wfile.write(ans)

        def log_message(self, *args: Any) -> None:
            pass

    class _EP:
        def __init__(self, url: str) -> None:
            self.url = url
            self.model = "qwen-apple"
            self.aliases = ()
            self.xkv = False
            self.family = ""

    class SpecFallbackRouter:
        def __init__(self, eng_url: str) -> None:
            self.modes = {
                "single:apple": (object(), "fp1"),
                "specfabric:b60->apple via shm": (object(), "fp2"),
            }
            self.endpoints: dict[str, Any] = {"apple": _EP(eng_url)}
            self._quarantined: set[str] = set()
            self._specfabric_executor = True

        def uses_handoff(self, model: str) -> bool:
            return False

        def _healthy_engines(self) -> set[str]:
            return {"apple"}

        def _best_single(self, request: Any, model: str, failed: str) -> str:
            return "single:apple"

        def complete(self, body: dict[str, Any]) -> dict[str, Any]:
            if body.get("decide_only"):
                if body.get("model") == "single:apple":
                    return {"mode": "single:apple", "prompt_tokens": 8, "forced": True}
                return {
                    "mode": "specfabric:b60->apple via shm",
                    "prompt_tokens": 8,
                    "forced": False,
                    "specfabric": {"draft": {"url": "http://d"}, "target": {"url": "http://t"}},
                }
            return {
                "model": "single:apple",
                "choices": [{"index": 0, "text": "fallback ok", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2},
            }

    hub_err, err_calls = _fake_hub(status_code=500)
    eng_srv = ThreadingHTTPServer(("127.0.0.1", 0), FallbackEngine)
    with serving(hub_err) as hub_url, serving(eng_srv) as eng_url:
        door = NpuMultimodalPreSplice(hub_url=hub_url)
        splice = Splice(
            SpecFallbackRouter(eng_url),  # type: ignore[arg-type]
            spec=BoomSpec(),
            apply_template=lambda url, m: "templated",
            npu_multimodal=door,
        )
        req = {
            "model": "specfabric:b60->apple via shm",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "listen"},
                    {"type": "input_audio", "input_audio": {"data": _sample_b64(), "format": "wav"}},
                ],
            }],
            "max_tokens": 16,
        }
        # 1. complete() fallback makes exactly ONE hub attempt, not two.
        resp = splice.complete(req)
        assert resp["choices"][0]["message"]["content"] == "fallback ok"
        assert resp["splice"]["fallback"]["from"] == "specfabric:b60->apple via shm"
        assert len(err_calls) == 1
        assert door.telemetry()["fail_open_count"] == 1

        # 2. stream() through the same SpecFabric fallback also makes exactly ONE attempt.
        err_calls.clear()
        chunks: list[str] = []
        splice.stream(req, chunks.append)
        assert len(err_calls) == 1
        assert door.telemetry()["fail_open_count"] == 2
        assert chunks[-1] == "data: [DONE]\n\n"
