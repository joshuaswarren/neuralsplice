#!/usr/bin/env python3
"""OpenAI/multimodal HTTP gateway on 127.0.0.1:8895 backed by hailo_hub_core."""
import argparse
import base64
import email.parser
import email.policy
import io
import json
import math
import os
import re
import threading
import unicodedata
import urllib.parse
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from hailo_hub_client import HailoHubClient, HailoHubError

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

ROUTE_CONFIG = {
    "Qwen4-35B-A3B": {
        "endpoint": "http://127.0.0.1:8097",
        "role": "deep reasoning, architecture, math, and Remnic synthesis",
        "dflash2_prefill": True,
        "exemplars": [
            "Analyze the trade-offs of distributed consensus protocols and prove liveness under partial synchrony",
            "Synthesize our recent engineering decisions and explain the architectural root cause in depth",
            "Derive the mathematical proof and explain step by step why this optimization converges",
            "Design a multi-stage system architecture comparing memory bandwidth, latency, and fault tolerance",
            "Reflect on project history from memory and plan the strategic roadmap for next quarter",
        ],
    },
    "Inkling-2-Mini": {
        "endpoint": "http://127.0.0.1:8172",
        "role": "fast compact chat, quick summaries, and simple Q&A",
        "dflash2_prefill": False,
        "exemplars": [
            "Hi there, give me a one sentence summary of what a Unix socket is",
            "What is the capital of France and what time zone is it in",
            "Rewrite this short email to sound polite and concise",
            "Quick question: convert 72 degrees Fahrenheit to Celsius",
            "List three quick dinner ideas with chicken and rice",
        ],
    },
    "selfforge-35b": {
        "endpoint": "http://127.0.0.1:18092",
        "role": "coding, debugging, refactoring, shell tooling, and PR patches",
        "dflash2_prefill": True,
        "exemplars": [
            "Write a C++17 lock-free ring buffer and fix the race condition in this unit test",
            "Debug this Python traceback, inspect the git diff, and patch the failing CI check",
            "Implement a Rust CLI tool that parses binary frames over a Unix domain socket",
            "Refactor this SQL migration and write pytest coverage for edge cases",
            "Fix the segmentation fault in the CUDA kernel and benchmark throughput with curl",
        ],
    },
}


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class ClipBPETokenizer:
    """Zero-dependency exact CLIP BPE tokenizer matching HF tokenizer.json."""

    _PAT = re.compile(
        r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|"
        r"[a-zA-Z]+|[0-9]|[^\s a-zA-Z0-9]+",
        re.IGNORECASE,
    )

    def __init__(self, tokenizer_json_path: str, max_length: int = 77):
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab: dict[str, int] = data["model"]["vocab"]
        merges_raw = data["model"]["merges"]
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges_raw):
            pair = tuple(m.split(" ")) if isinstance(m, str) else tuple(m)
            self.bpe_ranks[pair] = i
        self.byte_encoder = _bytes_to_unicode()
        self.bos_id = self.vocab.get("<|startoftext|>", 49406)
        self.eos_id = self.vocab.get("<|endoftext|>", 49407)
        self.max_length = max_length
        self._cache: dict[str, list[str]] = {
            "<|startoftext|>": ["<|startoftext|>"],
            "<|endoftext|>": ["<|endoftext|>"],
        }

    def _bpe(self, token: str) -> list[str]:
        if token in self._cache:
            return self._cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        while len(word) > 1:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**9))
            if best not in self.bpe_ranks:
                break
            first, second = best
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        res = list(word)
        if len(self._cache) < 65536:
            self._cache[token] = res
        return res

    def encode(self, text: str) -> tuple[np.ndarray, int]:
        norm = unicodedata.normalize("NFC", text)
        norm = re.sub(r"\s+", " ", norm).strip().lower()
        ids = [self.bos_id]
        for tok in self._PAT.findall(norm):
            encoded = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
            for piece in self._bpe(encoded):
                tid = self.vocab.get(piece)
                if tid is not None:
                    ids.append(tid)
        if len(ids) > self.max_length - 1:
            ids = ids[: self.max_length - 1]
        ids.append(self.eos_id)
        last_token = len(ids) - 1
        if len(ids) < self.max_length:
            ids.extend([self.eos_id] * (self.max_length - len(ids)))
        return np.asarray(ids, dtype=np.int64), last_token


class TinyClipEmbedder:
    """CPU token embedding lookup + Hailo-10H transformer + projection + L2 norm."""

    def __init__(self, tok_dir: str, hub: HailoHubClient, slot: str = "tinyclip_text", use_final_ln: bool = True):
        self.hub = hub
        self.slot = slot
        self.use_final_ln = use_final_ln
        self.tokenizer = ClipBPETokenizer(os.path.join(tok_dir, "tokenizer.json"), max_length=77)
        w = np.load(os.path.join(tok_dir, "weights.npz"))
        self.token_embedding = w["token_embedding"]  # float16 [49408, 512]
        self.ln_w = w["final_ln_weight"].astype(np.float32)
        self.ln_b = w["final_ln_bias"].astype(np.float32)
        self.text_projection = w["text_projection"].astype(np.float32)  # [512, 512]

    def embed(self, text: str) -> tuple[np.ndarray, int, int]:
        ids, last_token = self.tokenizer.encode(text)
        # Lookup [77, 512] float32; HEF adds position_embedding at /embeddings/Add.
        in_emb = self.token_embedding[ids].astype(np.float32, copy=False)
        raw_in = np.ascontiguousarray(in_emb).tobytes()
        raw_out, infer_us = self.hub.infer(self.slot, raw_in)
        hidden = np.frombuffer(raw_out, dtype=np.float32).reshape(77, 512)
        vec = hidden[last_token].copy()
        if self.use_final_ln:
            mean = vec.mean()
            var = ((vec - mean) ** 2).mean()
            vec = (vec - mean) / np.sqrt(var + 1e-5) * self.ln_w + self.ln_b
        proj = vec @ self.text_projection.T
        norm = float(np.linalg.norm(proj))
        if norm > 1e-12:
            proj = proj / norm
        return proj.astype(np.float32), last_token + 1, infer_us


class SemanticRouter:
    """Lazy Hailo-10H centroid router for Spark's live LLM endpoints."""

    def __init__(self, embedder: TinyClipEmbedder):
        self.embedder = embedder
        self._lock = threading.Lock()
        self._centroids: dict[str, np.ndarray] | None = None

    def _ensure_centroids(self) -> dict[str, np.ndarray]:
        if self._centroids is not None:
            return self._centroids
        with self._lock:
            if self._centroids is not None:
                return self._centroids
            centroids = {}
            for name, cfg in ROUTE_CONFIG.items():
                vecs = [self.embedder.embed(ex)[0] for ex in cfg["exemplars"]]
                c = np.mean(vecs, axis=0)
                n = float(np.linalg.norm(c))
                centroids[name] = (c / n) if n > 1e-12 else c
            self._centroids = centroids
            return centroids

    def route(self, prompt: str) -> dict:
        centroids = self._ensure_centroids()
        vec, n_toks, infer_us = self.embedder.embed(prompt)
        scores = {name: float(np.dot(vec, c)) for name, c in centroids.items()}
        temp = 0.07
        max_s = max(scores.values())
        exps = {k: math.exp((v - max_s) / temp) for k, v in scores.items()}
        denom = sum(exps.values())
        probs = {k: round(v / denom, 4) for k, v in exps.items()}
        best = max(scores, key=scores.get)
        cfg = ROUTE_CONFIG[best]
        word_count = len(prompt.split())
        dflash2 = bool(cfg["dflash2_prefill"] or word_count >= 40)
        return {
            "route": best,
            "endpoint": cfg["endpoint"],
            "role": cfg["role"],
            "confidence": probs[best],
            "probabilities": probs,
            "scores": {k: round(v, 5) for k, v in scores.items()},
            "dflash2_prefill": dflash2,
            "prompt_tokens": n_toks,
            "infer_ms": round(infer_us / 1000.0, 3),
        }


def decode_audio_to_16k_f32(raw: bytes, fmt: str = "auto", sample_rate: int = 16000) -> tuple[bytes, float]:
    """Decode WAV or raw f32 into 16 kHz mono float32 PCM in [-1.0, 1.0)."""
    is_wav = (fmt == "wav") or (fmt == "auto" and len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE")
    if is_wav:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sw == 1:
            pcm = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 2:
            pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 3:
            b = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
            v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
            v = np.where(v >= 0x800000, v - 0x1000000, v)
            pcm = v.astype(np.float32) / 8388608.0
        elif sw == 4:
            pcm = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
        if n_ch > 1:
            pcm = pcm.reshape(-1, n_ch).mean(axis=1)
        sample_rate = sr
    else:
        if len(raw) == 0 or (len(raw) % 4) != 0:
            raise ValueError("Raw audio must be non-empty little-endian float32 (multiple of 4 bytes)")
        pcm = np.frombuffer(raw, dtype=np.float32).copy()

    if sample_rate != 16000 and pcm.size > 1:
        target_len = max(1, int(round(pcm.size * 16000.0 / float(sample_rate))))
        x_old = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm).astype(np.float32)

    pcm = np.clip(pcm, -1.0, 1.0).astype("<f4", copy=False)
    return pcm.tobytes(), float(pcm.size) / 16000.0


def letterbox_rgb(img: Image.Image, size: int = 640) -> tuple[bytes, dict]:
    img = img.convert("RGB")
    orig_w, orig_h = img.size
    scale = min(size / orig_w, size / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    arr = np.asarray(canvas, dtype=np.uint8)
    meta = {"orig_w": orig_w, "orig_h": orig_h, "scale": scale, "pad_x": pad_x, "pad_y": pad_y, "size": size}
    return np.ascontiguousarray(arr).tobytes(), meta


def center_crop_rgb(img: Image.Image, size: int = 224) -> bytes:
    img = img.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    nw, nh = max(size, int(round(w * scale))), max(size, int(round(h * scale)))
    img = img.resize((nw, nh), Image.BICUBIC)
    left = (nw - size) // 2
    top = (nh - size) // 2
    img = img.crop((left, top, left + size, top + size))
    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8)).tobytes()


def parse_hailo_nms_by_class(raw: bytes, num_classes: int, score_thresh: float, lb: dict) -> list[dict]:
    """Parse packed HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS float32 output."""
    floats = np.frombuffer(raw, dtype="<f4")
    n_floats = floats.size
    idx = 0
    dets = []
    size = lb["size"]
    pad_x, pad_y, scale = lb["pad_x"], lb["pad_y"], lb["scale"]
    orig_w, orig_h = lb["orig_w"], lb["orig_h"]
    for cls_id in range(num_classes):
        if idx >= n_floats:
            break
        cnt = int(round(float(floats[idx])))
        idx += 1
        if cnt < 0 or idx + cnt * 5 > n_floats:
            break
        for _ in range(cnt):
            y_min, x_min, y_max, x_max, score = (
                float(floats[idx]),
                float(floats[idx + 1]),
                float(floats[idx + 2]),
                float(floats[idx + 3]),
                float(floats[idx + 4]),
            )
            idx += 5
            if score < score_thresh:
                continue
            px1 = max(0.0, min(float(orig_w), (x_min * size - pad_x) / scale))
            py1 = max(0.0, min(float(orig_h), (y_min * size - pad_y) / scale))
            px2 = max(0.0, min(float(orig_w), (x_max * size - pad_x) / scale))
            py2 = max(0.0, min(float(orig_h), (y_max * size - pad_y) / scale))
            dets.append({
                "class_id": cls_id,
                "label": COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id),
                "score": round(score, 4),
                "bbox_xyxy": [round(px1, 1), round(py1, 1), round(px2, 1), round(py2, 1)],
                "bbox_norm_yxyx": [round(y_min, 4), round(x_min, 4), round(y_max, 4), round(x_max, 4)],
            })
    dets.sort(key=lambda d: d["score"], reverse=True)
    return dets


def parse_multipart(content_type: str, body: bytes) -> dict[str, bytes]:
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw_msg)
    fields: dict[str, bytes] = {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if name:
                fields[name] = part.get_payload(decode=True) or b""
    return fields


class HubGatewayState:
    def __init__(self, sock_path: str, tok_dir: str, use_final_ln: bool = True):
        self.hub = HailoHubClient(sock_path)
        self.embedder: TinyClipEmbedder | None = None
        self.router: SemanticRouter | None = None
        if os.path.isfile(os.path.join(tok_dir, "tokenizer.json")) and os.path.isfile(os.path.join(tok_dir, "weights.npz")):
            self.embedder = TinyClipEmbedder(tok_dir, self.hub, slot="tinyclip_text", use_final_ln=use_final_ln)
            self.router = SemanticRouter(self.embedder)


def make_handler(state: HubGatewayState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print(f"[hailo-hub-api] {self.address_string()} {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> bytes:
            n = int(self.headers.get("Content-Length", "0"))
            if n < 0 or n > 64 * 1024 * 1024:
                raise ValueError("Content-Length out of bounds")
            return self.rfile.read(n) if n > 0 else b""

        def _extract_image(self, body: bytes) -> tuple[Image.Image, dict]:
            ct = (self.headers.get("Content-Type") or "").lower()
            opts: dict = {}
            if ct.startswith("multipart/form-data"):
                fields = parse_multipart(self.headers.get("Content-Type", ""), body)
                img_bytes = fields.get("image") or fields.get("file")
                if not img_bytes:
                    raise ValueError("multipart body missing 'image' or 'file' field")
                for k in ("threshold", "top_k"):
                    if k in fields:
                        opts[k] = fields[k].decode("utf-8").strip()
            elif ct.startswith("application/json"):
                j = json.loads(body.decode("utf-8"))
                b64 = j.get("image_b64") or j.get("image")
                if not b64:
                    raise ValueError("JSON body missing 'image_b64'")
                if "," in b64 and b64.startswith("data:"):
                    b64 = b64.split(",", 1)[1]
                img_bytes = base64.b64decode(b64)
                opts = j
            else:
                img_bytes = body
            if not img_bytes:
                raise ValueError("empty image payload")
            return Image.open(io.BytesIO(img_bytes)), opts

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            try:
                if parsed.path == "/health":
                    st = state.hub.list_slots()
                    self._send_json(200, {
                        "status": "ok",
                        "device_id": st.get("device_id"),
                        "scheduler": st.get("scheduler"),
                        "whisper_loaded": st.get("whisper", {}).get("loaded", False),
                        "slots": sorted(st.get("slots", {}).keys()),
                        "temp_c": st.get("temp_c"),
                    })
                elif parsed.path == "/v1/status":
                    st = state.hub.list_slots()
                    st["routes"] = {k: {"endpoint": v["endpoint"], "role": v["role"]} for k, v in ROUTE_CONFIG.items()}
                    st["text_embedder"] = (
                        {
                            "slot": state.embedder.slot,
                            "model": "tinyclip_vit_40m_32_text_19m_laion400m_text_encoder",
                            "dim": 512,
                            "use_final_ln": state.embedder.use_final_ln,
                        }
                        if state.embedder is not None
                        else {"loaded": False}
                    )
                    self._send_json(200, st)
                else:
                    self._send_json(404, {"error": f"not found: {parsed.path}"})
            except Exception as exc:
                self._send_json(503, {"error": str(exc)})

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                body = self._read_body()
                if parsed.path == "/v1/audio/transcriptions":
                    self._handle_audio(body, qs)
                elif parsed.path == "/v1/vision/detect":
                    self._handle_detect(body, qs)
                elif parsed.path == "/v1/vision/classify":
                    self._handle_classify(body, qs)
                elif parsed.path == "/v1/vision/embed":
                    self._handle_vision_embed(body)
                elif parsed.path == "/v1/embeddings":
                    self._handle_embeddings(body)
                elif parsed.path == "/v1/route":
                    self._handle_route(body)
                else:
                    self._send_json(404, {"error": f"not found: {parsed.path}"})
            except (ValueError, wave.Error) as exc:
                self._send_json(400, {"error": str(exc)})
            except HailoHubError as exc:
                self._send_json(502, {"error": str(exc), "hub_status": exc.status})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def _handle_audio(self, body: bytes, qs: dict):
            ct = (self.headers.get("Content-Type") or "").lower()
            fmt = (qs.get("format", ["auto"])[0]).lower()
            lang = (qs.get("language", ["en"])[0]).strip()
            sr = int(qs.get("sample_rate", ["16000"])[0])
            if ct.startswith("multipart/form-data"):
                fields = parse_multipart(self.headers.get("Content-Type", ""), body)
                raw = fields.get("file") or fields.get("audio")
                if not raw:
                    raise ValueError("multipart body missing 'file'")
                if "language" in fields:
                    lang = fields["language"].decode("utf-8").strip() or "en"
                if "format" in fields:
                    fmt = fields["format"].decode("utf-8").strip().lower() or "auto"
            elif ct.startswith("application/json"):
                j = json.loads(body.decode("utf-8"))
                b64 = j.get("audio_b64") or j.get("audio")
                if not b64:
                    raise ValueError("JSON body missing 'audio_b64'")
                raw = base64.b64decode(b64)
                fmt = str(j.get("format", fmt)).lower()
                lang = str(j.get("language", lang)).strip() or "en"
                sr = int(j.get("sample_rate", sr))
            else:
                raw = body
            pcm_f32, audio_sec = decode_audio_to_16k_f32(raw, fmt=fmt, sample_rate=sr)
            text, infer_us = state.hub.whisper(pcm_f32, language=lang)
            infer_ms = infer_us / 1000.0
            rtf = (infer_ms / 1000.0) / audio_sec if audio_sec > 0 else 0.0
            self._send_json(200, {
                "text": text,
                "language": lang,
                "audio_sec": round(audio_sec, 3),
                "infer_ms": round(infer_ms, 3),
                "rtf": round(rtf, 4),
                "model": "Whisper-Base",
            })

        def _handle_detect(self, body: bytes, qs: dict):
            img, opts = self._extract_image(body)
            thresh = float(opts.get("threshold", qs.get("threshold", ["0.25"])[0]))
            raw_in, lb = letterbox_rgb(img, size=640)
            raw_out, infer_us = state.hub.infer("yolov8s", raw_in)
            dets = parse_hailo_nms_by_class(raw_out, 80, thresh, lb)
            self._send_json(200, {
                "model": "yolov8s",
                "image_size": [lb["orig_w"], lb["orig_h"]],
                "count": len(dets),
                "detections": dets,
                "infer_ms": round(infer_us / 1000.0, 3),
            })

        def _handle_classify(self, body: bytes, qs: dict):
            img, opts = self._extract_image(body)
            top_k = max(1, min(20, int(opts.get("top_k", qs.get("top_k", ["5"])[0]))))
            raw_in = center_crop_rgb(img, size=224)
            raw_out, infer_us = state.hub.infer("resnet50", raw_in)
            probs = np.frombuffer(raw_out, dtype="<f4")
            top_idx = np.argsort(probs)[::-1][:top_k]
            preds = [{"class_id": int(i), "score": round(float(probs[i]), 5)} for i in top_idx]
            self._send_json(200, {
                "model": "resnet_v1_50",
                "predictions": preds,
                "infer_ms": round(infer_us / 1000.0, 3),
            })

        def _handle_vision_embed(self, body: bytes):
            img, _ = self._extract_image(body)
            raw_in = center_crop_rgb(img, size=224)
            raw_out, infer_us = state.hub.infer("clip_image", raw_in)
            vec = np.frombuffer(raw_out, dtype="<f4").copy()
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec = vec / norm
            self._send_json(200, {
                "model": "clip_vit_b_16_image_encoder",
                "dim": int(vec.size),
                "embedding": [round(float(x), 6) for x in vec],
                "infer_ms": round(infer_us / 1000.0, 3),
            })

        def _handle_embeddings(self, body: bytes):
            if state.embedder is None:
                self._send_json(503, {"error": "text embedder tokenizer/weights not configured (--tok-dir)"})
                return
            j = json.loads(body.decode("utf-8"))
            inp = j.get("input")
            if isinstance(inp, str):
                texts = [inp]
            elif isinstance(inp, list) and all(isinstance(x, str) for x in inp) and len(inp) > 0:
                texts = inp
            else:
                raise ValueError("'input' must be a string or non-empty list of strings")
            data = []
            total_toks = 0
            total_us = 0
            for idx, txt in enumerate(texts):
                vec, n_toks, infer_us = state.embedder.embed(txt)
                total_toks += n_toks
                total_us += infer_us
                data.append({
                    "object": "embedding",
                    "index": idx,
                    "embedding": [round(float(x), 6) for x in vec],
                })
            self._send_json(200, {
                "object": "list",
                "model": "tinyclip_vit_40m_32_text_19m_laion400m_text_encoder",
                "data": data,
                "usage": {"prompt_tokens": total_toks, "total_tokens": total_toks},
                "infer_ms": round(total_us / 1000.0, 3),
            })

        def _handle_route(self, body: bytes):
            if state.router is None:
                self._send_json(503, {"error": "semantic router tokenizer/weights not configured (--tok-dir)"})
                return
            j = json.loads(body.decode("utf-8"))
            prompt = j.get("prompt")
            if not prompt and isinstance(j.get("messages"), list):
                parts = []
                for m in j["messages"]:
                    c = m.get("content", "")
                    if isinstance(c, str):
                        parts.append(c)
                prompt = "\n".join(parts).strip()
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("'prompt' (or non-empty 'messages') is required")
            res = state.router.route(prompt)
            self._send_json(200, res)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="hailo-hub HTTP/OpenAI API gateway")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8895)
    ap.add_argument("--sock", default="/tmp/hailo-hub.sock")
    ap.add_argument("--tok-dir", default=os.environ.get("HAILO_HUB_TOK_DIR", os.path.expanduser("~/.local/share/hailo-hub/models/tokenizers/tinyclip")))
    ap.add_argument("--no-final-ln", action="store_true")
    args = ap.parse_args()

    state = HubGatewayState(args.sock, args.tok_dir, use_final_ln=not args.no_final_ln)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    srv.daemon_threads = True
    print(f"[hailo-hub-api] Listening on http://{args.host}:{args.port} -> {args.sock}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
