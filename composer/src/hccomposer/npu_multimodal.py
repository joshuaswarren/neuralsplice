"""NPU Multimodal Pre-Splice Door (Invention #3).

Intercepts OpenAI ``/v1/chat/completions`` payloads containing ``input_audio``
or ``image_url`` (``data:image/...;base64,...``) parts and offloads Whisper
transcription plus YOLOv8s detection / ResNet-50 scene classification (and
optional CLIP embedding) to a local ``hailo-hub`` NPU gateway. The rewritten
payload carries concise structured text context so any fast text-only LLM
engine serves multimodal prompts with zero GPU vision/audio tax and zero
added host RAM.

Pure-text requests bypass immediately with zero network calls. Hub outages
fail open and leave the original payload untouched while recording telemetry.
"""

from __future__ import annotations

import base64
import binascii
import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

DEFAULT_HUB_URL = "http://127.0.0.1:8895"
ENV_HUB_URL = "SPLICE_NPU_MULTIMODAL_HUB"
ENV_SCENE = "SPLICE_NPU_MULTIMODAL_SCENE"
ENV_DEVICE = "SPLICE_NPU_MULTIMODAL_DEVICE"
MAX_BASE64_BYTES = 32 * 1024 * 1024  # 32 MB ceiling before base64 decoding

_ALLOWED_AUDIO_FORMATS = frozenset({"wav", "f32", "auto"})
_DISABLED_VALUES = frozenset({"0", "false", "off", "no", "disabled", "none"})
_DATA_IMAGE_RE = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,", re.IGNORECASE)
_DATA_AUDIO_RE = re.compile(r"^data:audio/[a-zA-Z0-9.+-]+;base64,", re.IGNORECASE)
_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_ASCII_WS_TABLE = str.maketrans("", "", " \t\r\n")


@dataclass(frozen=True)
class PreSpliceStats:
    """Per-request NPU pre-splice execution metrics."""

    audio_parts: int = 0
    image_parts: int = 0
    npu_ms: float = 0.0
    bypassed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "audio_parts": self.audio_parts,
            "image_parts": self.image_parts,
            "npu_ms": round(self.npu_ms, 3),
            "bypassed": self.bypassed,
        }


_BYPASS_STATS = PreSpliceStats(audio_parts=0, image_parts=0, npu_ms=0.0, bypassed=True)


def has_multimodal_parts(body: Mapping[str, Any]) -> bool:
    """O(N) zero-allocation fast-path check for OpenAI multimodal message parts."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, Mapping) and part.get("type") in ("image_url", "input_audio"):
                return True
    return False


def _validate_base64(raw_b64: str, *, label: str, max_base64_bytes: int) -> str:
    if len(raw_b64) > max_base64_bytes:
        raise ValueError(f"{label} base64 payload exceeds {max_base64_bytes} byte limit")
    clean = raw_b64.translate(_ASCII_WS_TABLE)
    if not clean:
        raise ValueError(f"{label} base64 payload is empty")
    if len(clean) > max_base64_bytes:
        raise ValueError(f"{label} base64 payload exceeds {max_base64_bytes} byte limit")
    try:
        base64.b64decode(clean, validate=True)
    except (binascii.Error, ValueError) as err:
        raise ValueError(f"invalid base64 {label} payload: {err}") from None
    return clean


def parse_image_data_uri(url: Any, *, max_base64_bytes: int = MAX_BASE64_BYTES) -> str:
    """Validate an ``image_url`` value and return its clean base64 payload.

    Only ``data:image/<subtype>;base64,<data>`` URIs are permitted; external
    URLs (http/https/file/ftp) are rejected to prevent SSRF.
    """
    if not isinstance(url, str) or not url:
        raise ValueError("image_url.url must be a non-empty data:image/...;base64, URI")
    match = _DATA_IMAGE_RE.match(url)
    if match is None:
        raise ValueError("only data:image/...;base64, URIs are allowed for image_url")
    return _validate_base64(url[match.end():], label="image", max_base64_bytes=max_base64_bytes)


def parse_audio_part(
    part: Mapping[str, Any], *, max_base64_bytes: int = MAX_BASE64_BYTES
) -> tuple[str, str, str | None]:
    """Validate an OpenAI ``input_audio`` part and return ``(b64, format, language)``."""
    info = part.get("input_audio")
    if not isinstance(info, Mapping):
        raise ValueError("input_audio part must contain an input_audio object")
    data = info.get("data")
    if not isinstance(data, str) or not data:
        raise ValueError("input_audio.data must be a non-empty base64 string")
    if _URL_SCHEME_RE.match(data):
        raise ValueError("input_audio.data must be base64, not an external URL")
    match = _DATA_AUDIO_RE.match(data)
    raw_b64 = data[match.end():] if match is not None else data
    if raw_b64.lower().startswith("data:"):
        raise ValueError("unsupported data URI for input_audio.data")
    clean_b64 = _validate_base64(raw_b64, label="audio", max_base64_bytes=max_base64_bytes)

    fmt = str(info.get("format", "wav")).strip().lower()
    if fmt not in _ALLOWED_AUDIO_FORMATS:
        raise ValueError(f"unsupported input_audio format {fmt!r}; expected wav, f32, or auto")
    lang_raw = info.get("language")
    language = lang_raw.strip() if isinstance(lang_raw, str) and lang_raw.strip() else None
    return clean_b64, fmt, language


def imagenet_label(class_id: Any) -> str:
    """Resolve a 0-indexed ImageNet-1k class id to its canonical English name."""
    if isinstance(class_id, int) and not isinstance(class_id, bool) and 0 <= class_id < len(_IMAGENET_1K_LABELS):
        return _IMAGENET_1K_LABELS[class_id]
    return f"class_{class_id}"


def _device_label(device: str | None) -> str:
    if device is None:
        return "Hailo-10H"
    normalized = device.strip().lower()
    if normalized == "xdna2":
        return "AMD XDNA 2"
    if normalized in ("", "hailo", "hailo10h", "hailo-10h"):
        return "Hailo-10H"
    raise ValueError("SPLICE_NPU_MULTIMODAL_DEVICE must be xdna2 or hailo-10h")


def format_audio_context(text: str, *, device: str = "Hailo-10H") -> str:
    clean = " ".join(text.split())
    return f"[Audio transcript ({device} Whisper): {clean}]"


def format_image_context(
    classify_resp: Mapping[str, Any],
    detect_resp: Mapping[str, Any],
    embed_resp: Mapping[str, Any] | None = None,
    *,
    device: str = "Hailo-10H",
) -> str:
    preds = classify_resp.get("predictions")
    scene = "unknown (0.00)"
    if isinstance(preds, list) and preds and isinstance(preds[0], Mapping):
        top = preds[0]
        label = top.get("label") or top.get("class_name")
        if not isinstance(label, str) or not label.strip():
            label = imagenet_label(top.get("class_id"))
        score = float(top.get("score", 0.0))
        scene = f"{label.strip()} ({score:.2f})"

    dets = detect_resp.get("detections")
    counts: dict[str, int] = {}
    if isinstance(dets, list):
        for det in dets:
            if not isinstance(det, Mapping):
                continue
            lbl = str(det.get("label") or det.get("class_id") or "object").strip()
            counts[lbl] = counts.get(lbl, 0) + 1
    objects = ", ".join(f"{lbl} x{cnt}" for lbl, cnt in counts.items()) if counts else "none"

    if isinstance(embed_resp, Mapping) and isinstance(embed_resp.get("dim"), int):
        return f"[Image analysis ({device}): scene={scene}; objects={objects}; embed_dim={embed_resp['dim']}]"
    return f"[Image analysis ({device}): scene={scene}; objects={objects}]"


@dataclass(frozen=True)
class _ParsedAudio:
    msg_idx: int
    part_idx: int
    b64: str
    fmt: str
    language: str | None


@dataclass(frozen=True)
class _ParsedImage:
    msg_idx: int
    part_idx: int
    b64: str
    include_embed: bool


class NpuMultimodalPreSplice:
    """Pre-splice door that converts multimodal chat parts on a local NPU hub."""

    def __init__(
        self,
        hub_url: str = DEFAULT_HUB_URL,
        timeout_s: float = 15.0,
        enabled: bool = True,
        *,
        include_embed: bool = False,
        max_base64_bytes: int = MAX_BASE64_BYTES,
        probe_health: bool = False,
        health_ttl_s: float = 30.0,
        scene: bool = False,
        device: str | None = None,
    ) -> None:
        cleaned = hub_url.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError(f"hub_url must use http:// or https://, got {hub_url!r}")
        self.hub_url = cleaned
        self.timeout_s = float(timeout_s)
        self.enabled = bool(enabled)
        self._include_embed = bool(include_embed)
        self._max_base64_bytes = int(max_base64_bytes)
        self._probe_health = bool(probe_health)
        self._health_ttl_s = float(health_ttl_s)
        self.scene = bool(scene)
        self._device_label = _device_label(device)
        self._lock = threading.Lock()
        self._health_cache: tuple[float, bool] | None = None
        self._prespliced_requests = 0
        self._audio_parts_total = 0
        self._image_parts_total = 0
        self._fail_open_count = 0
        self._rejected_count = 0
        self._total_npu_ms = 0.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NpuMultimodalPreSplice:
        """Build from ``SPLICE_NPU_MULTIMODAL_HUB``.

        Unset env enables lazy auto-probing of ``http://127.0.0.1:8895/health``
        on the first multimodal payload (zero calls for plain text). Setting
        ``0``/``off``/``false`` disables pre-splicing completely.
        """
        source = os.environ if env is None else env
        raw = str(source.get(ENV_HUB_URL, "") or "").strip()
        device_raw = str(source.get(ENV_DEVICE, "") or "").strip()
        device = device_raw or None
        scene = bool(raw) and raw.lower() not in _DISABLED_VALUES and str(
            source.get(ENV_SCENE, "") or ""
        ).strip().lower() in ("1", "true", "on", "yes")
        if not raw:
            return cls(hub_url=DEFAULT_HUB_URL, enabled=True, probe_health=True, device=device)
        if raw.lower() in _DISABLED_VALUES:
            return cls(hub_url=DEFAULT_HUB_URL, enabled=False, device=device)
        return cls(hub_url=raw, enabled=True, probe_health=False, scene=scene, device=device)

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "hub_url": self.hub_url,
                "prespliced_requests": self._prespliced_requests,
                "audio_parts_total": self._audio_parts_total,
                "image_parts_total": self._image_parts_total,
                "fail_open_count": self._fail_open_count,
                "rejected_count": self._rejected_count,
                "total_npu_ms": round(self._total_npu_ms, 3),
            }

    def _is_hub_healthy(self) -> bool:
        now = time.monotonic()
        with self._lock:
            cached = self._health_cache
            if cached is not None and now - cached[0] <= self._health_ttl_s:
                return cached[1]
        ok = False
        req = urllib.request.Request(f"{self.hub_url}/health", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=min(self.timeout_s, 1.5)) as resp:
                data = json.loads(resp.read())
                ok = isinstance(data, Mapping) and data.get("status") == "ok"
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, http.client.HTTPException, ValueError):
            ok = False
        with self._lock:
            self._health_cache = (time.monotonic(), ok)
        return ok

    def _post_hub(self, path: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        req = urllib.request.Request(
            f"{self.hub_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read())
        if not isinstance(data, Mapping):
            raise ValueError(f"hailo-hub {path} returned non-object JSON")
        return data

    def _validate_parts(self, messages: list[Any]) -> list[_ParsedAudio | _ParsedImage]:
        items: list[_ParsedAudio | _ParsedImage] = []
        for msg_idx, msg in enumerate(messages):
            if not isinstance(msg, Mapping):
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for part_idx, part in enumerate(content):
                if not isinstance(part, Mapping):
                    continue
                ptype = part.get("type")
                if ptype == "input_audio":
                    b64, fmt, lang = parse_audio_part(part, max_base64_bytes=self._max_base64_bytes)
                    items.append(_ParsedAudio(msg_idx, part_idx, b64, fmt, lang))
                elif ptype == "image_url":
                    img_obj = part.get("image_url")
                    url = img_obj.get("url") if isinstance(img_obj, Mapping) else None
                    b64 = parse_image_data_uri(url, max_base64_bytes=self._max_base64_bytes)
                    want_embed = self._include_embed or bool(part.get("include_embed"))
                    items.append(_ParsedImage(msg_idx, part_idx, b64, want_embed))
        return items

    def _execute_item(self, item: _ParsedAudio | _ParsedImage) -> str:
        if isinstance(item, _ParsedAudio):
            req_body: dict[str, Any] = {"audio_b64": item.b64, "format": item.fmt}
            if item.language is not None:
                req_body["language"] = item.language
            resp = self._post_hub("/v1/audio/transcriptions", req_body)
            text = resp.get("text")
            if not isinstance(text, str):
                raise ValueError("hailo-hub audio transcription missing text")
            return format_audio_context(text, device=self._device_label)

        if self.scene:
            try:
                scene_resp = self._post_hub(
                    "/v1/vision/scene",
                    {
                        "image_b64": item.b64,
                        "top_k": 5,
                        "include_embedding": item.include_embed,
                    },
                )
            except urllib.error.HTTPError as err:
                if err.code not in (404, 405):
                    raise
                err.close()
            else:
                detections = scene_resp.get("detections")
                classifications = scene_resp.get("classifications")
                if not isinstance(detections, list) or not isinstance(classifications, list):
                    raise ValueError("hailo-hub scene response missing detections or classifications")
                if not all(isinstance(entry, Mapping) for entry in detections + classifications):
                    raise ValueError("hailo-hub scene response contains malformed evidence")
                if scene_resp.get("slot_errors") is not None:
                    raise ValueError("hailo-hub scene response contains slot errors")
                embed_resp = None
                if item.include_embed:
                    embed_dim = scene_resp.get("embedding_dim")
                    if (
                        not isinstance(embed_dim, int)
                        or isinstance(embed_dim, bool)
                        or embed_dim <= 0
                    ):
                        raise ValueError("hailo-hub scene response missing valid embedding_dim")
                    embed_resp = {"dim": embed_dim}
                return format_image_context(
                    {"predictions": classifications},
                    {"detections": detections},
                    embed_resp,
                    device=self._device_label,
                )

        detect_resp = self._post_hub("/v1/vision/detect", {"image_b64": item.b64})
        classify_resp = self._post_hub("/v1/vision/classify", {"image_b64": item.b64, "top_k": 5})
        embed_resp = self._post_hub("/v1/vision/embed", {"image_b64": item.b64}) if item.include_embed else None
        return format_image_context(classify_resp, detect_resp, embed_resp, device=self._device_label)

    def _rewrite_messages(
        self, messages: list[Any], replacements: Mapping[tuple[int, int], str]
    ) -> list[Any]:
        new_messages: list[Any] = []
        for msg_idx, msg in enumerate(messages):
            if not isinstance(msg, Mapping) or not isinstance(msg.get("content"), list):
                new_messages.append(msg)
                continue
            content = msg["content"]
            if not any((msg_idx, i) in replacements for i in range(len(content))):
                new_messages.append(msg)
                continue
            text_segments: list[str] = []
            rebuilt_parts: list[Any] = []
            all_text = True
            for part_idx, part in enumerate(content):
                key = (msg_idx, part_idx)
                if key in replacements:
                    ctx = replacements[key]
                    text_segments.append(ctx)
                    rebuilt_parts.append({"type": "text", "text": ctx})
                elif isinstance(part, Mapping) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    if part["text"]:
                        text_segments.append(part["text"])
                    rebuilt_parts.append(part)
                else:
                    all_text = False
                    rebuilt_parts.append(part)
            updated = dict(msg)
            updated["content"] = "\n".join(text_segments) if all_text else rebuilt_parts
            new_messages.append(updated)
        return new_messages

    def presplice(self, body: Mapping[str, Any]) -> tuple[Mapping[str, Any], PreSpliceStats]:
        """Rewrite multimodal chat parts on the NPU hub, or bypass cleanly."""
        if not self.enabled or not has_multimodal_parts(body):
            return body, _BYPASS_STATS

        messages = body["messages"]
        try:
            items = self._validate_parts(messages)
        except ValueError:
            with self._lock:
                self._rejected_count += 1
            raise

        if self._probe_health and not self._is_hub_healthy():
            with self._lock:
                self._fail_open_count += 1
            return body, _BYPASS_STATS

        t0 = time.monotonic()
        replacements: dict[tuple[int, int], str] = {}
        audio_count = 0
        image_count = 0
        try:
            for item in items:
                replacements[(item.msg_idx, item.part_idx)] = self._execute_item(item)
                if isinstance(item, _ParsedAudio):
                    audio_count += 1
                else:
                    image_count += 1
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            OSError,
            http.client.HTTPException,
            ValueError,
            KeyError,
            TypeError,
        ):
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            with self._lock:
                if self._probe_health:
                    self._health_cache = (time.monotonic(), False)
                self._fail_open_count += 1
            return body, PreSpliceStats(audio_parts=0, image_parts=0, npu_ms=elapsed_ms, bypassed=True)

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        rewritten = dict(body)
        rewritten["messages"] = self._rewrite_messages(messages, replacements)
        with self._lock:
            self._prespliced_requests += 1
            self._audio_parts_total += audio_count
            self._image_parts_total += image_count
            self._total_npu_ms += elapsed_ms
        return rewritten, PreSpliceStats(
            audio_parts=audio_count,
            image_parts=image_count,
            npu_ms=elapsed_ms,
            bypassed=False,
        )


_IMAGENET_1K_LABELS: tuple[str, ...] = (
    'tench', 'goldfish', 'great white shark', 'tiger shark', 'hammerhead', 'electric ray', 'stingray', 'cock',
    'hen', 'ostrich', 'brambling', 'goldfinch', 'house finch', 'junco', 'indigo bunting', 'robin', 'bulbul', 'jay',
    'magpie', 'chickadee', 'water ouzel', 'kite', 'bald eagle', 'vulture', 'great grey owl',
    'European fire salamander', 'common newt', 'eft', 'spotted salamander', 'axolotl', 'bullfrog', 'tree frog',
    'tailed frog', 'loggerhead', 'leatherback turtle', 'mud turtle', 'terrapin', 'box turtle', 'banded gecko',
    'common iguana', 'American chameleon', 'whiptail', 'agama', 'frilled lizard', 'alligator lizard',
    'Gila monster', 'green lizard', 'African chameleon', 'Komodo dragon', 'African crocodile',
    'American alligator', 'triceratops', 'thunder snake', 'ringneck snake', 'hognose snake', 'green snake',
    'king snake', 'garter snake', 'water snake', 'vine snake', 'night snake', 'boa constrictor', 'rock python',
    'Indian cobra', 'green mamba', 'sea snake', 'horned viper', 'diamondback', 'sidewinder', 'trilobite',
    'harvestman', 'scorpion', 'black and gold garden spider', 'barn spider', 'garden spider', 'black widow',
    'tarantula', 'wolf spider', 'tick', 'centipede', 'black grouse', 'ptarmigan', 'ruffed grouse',
    'prairie chicken', 'peacock', 'quail', 'partridge', 'African grey', 'macaw', 'sulphur-crested cockatoo',
    'lorikeet', 'coucal', 'bee eater', 'hornbill', 'hummingbird', 'jacamar', 'toucan', 'drake',
    'red-breasted merganser', 'goose', 'black swan', 'tusker', 'echidna', 'platypus', 'wallaby', 'koala', 'wombat',
    'jellyfish', 'sea anemone', 'brain coral', 'flatworm', 'nematode', 'conch', 'snail', 'slug', 'sea slug',
    'chiton', 'chambered nautilus', 'Dungeness crab', 'rock crab', 'fiddler crab', 'king crab', 'American lobster',
    'spiny lobster', 'crayfish', 'hermit crab', 'isopod', 'white stork', 'black stork', 'spoonbill', 'flamingo',
    'little blue heron', 'American egret', 'bittern', 'crane', 'limpkin', 'European gallinule', 'American coot',
    'bustard', 'ruddy turnstone', 'red-backed sandpiper', 'redshank', 'dowitcher', 'oystercatcher', 'pelican',
    'king penguin', 'albatross', 'grey whale', 'killer whale', 'dugong', 'sea lion', 'Chihuahua',
    'Japanese spaniel', 'Maltese dog', 'Pekinese', 'Shih-Tzu', 'Blenheim spaniel', 'papillon', 'toy terrier',
    'Rhodesian ridgeback', 'Afghan hound', 'basset', 'beagle', 'bloodhound', 'bluetick', 'black-and-tan coonhound',
    'Walker hound', 'English foxhound', 'redbone', 'borzoi', 'Irish wolfhound', 'Italian greyhound', 'whippet',
    'Ibizan hound', 'Norwegian elkhound', 'otterhound', 'Saluki', 'Scottish deerhound', 'Weimaraner',
    'Staffordshire bullterrier', 'American Staffordshire terrier', 'Bedlington terrier', 'Border terrier',
    'Kerry blue terrier', 'Irish terrier', 'Norfolk terrier', 'Norwich terrier', 'Yorkshire terrier',
    'wire-haired fox terrier', 'Lakeland terrier', 'Sealyham terrier', 'Airedale', 'cairn', 'Australian terrier',
    'Dandie Dinmont', 'Boston bull', 'miniature schnauzer', 'giant schnauzer', 'standard schnauzer',
    'Scotch terrier', 'Tibetan terrier', 'silky terrier', 'soft-coated wheaten terrier',
    'West Highland white terrier', 'Lhasa', 'flat-coated retriever', 'curly-coated retriever', 'golden retriever',
    'Labrador retriever', 'Chesapeake Bay retriever', 'German short-haired pointer', 'vizsla', 'English setter',
    'Irish setter', 'Gordon setter', 'Brittany spaniel', 'clumber', 'English springer', 'Welsh springer spaniel',
    'cocker spaniel', 'Sussex spaniel', 'Irish water spaniel', 'kuvasz', 'schipperke', 'groenendael', 'malinois',
    'briard', 'kelpie', 'komondor', 'Old English sheepdog', 'Shetland sheepdog', 'collie', 'Border collie',
    'Bouvier des Flandres', 'Rottweiler', 'German shepherd', 'Doberman', 'miniature pinscher',
    'Greater Swiss Mountain dog', 'Bernese mountain dog', 'Appenzeller', 'EntleBucher', 'boxer', 'bull mastiff',
    'Tibetan mastiff', 'French bulldog', 'Great Dane', 'Saint Bernard', 'Eskimo dog', 'malamute', 'Siberian husky',
    'dalmatian', 'affenpinscher', 'basenji', 'pug', 'Leonberg', 'Newfoundland', 'Great Pyrenees', 'Samoyed',
    'Pomeranian', 'chow', 'keeshond', 'Brabancon griffon', 'Pembroke', 'Cardigan', 'toy poodle',
    'miniature poodle', 'standard poodle', 'Mexican hairless', 'timber wolf', 'white wolf', 'red wolf', 'coyote',
    'dingo', 'dhole', 'African hunting dog', 'hyena', 'red fox', 'kit fox', 'Arctic fox', 'grey fox', 'tabby',
    'tiger cat', 'Persian cat', 'Siamese cat', 'Egyptian cat', 'cougar', 'lynx', 'leopard', 'snow leopard',
    'jaguar', 'lion', 'tiger', 'cheetah', 'brown bear', 'American black bear', 'ice bear', 'sloth bear',
    'mongoose', 'meerkat', 'tiger beetle', 'ladybug', 'ground beetle', 'long-horned beetle', 'leaf beetle',
    'dung beetle', 'rhinoceros beetle', 'weevil', 'fly', 'bee', 'ant', 'grasshopper', 'cricket', 'walking stick',
    'cockroach', 'mantis', 'cicada', 'leafhopper', 'lacewing', 'dragonfly', 'damselfly', 'admiral', 'ringlet',
    'monarch', 'cabbage butterfly', 'sulphur butterfly', 'lycaenid', 'starfish', 'sea urchin', 'sea cucumber',
    'wood rabbit', 'hare', 'Angora', 'hamster', 'porcupine', 'fox squirrel', 'marmot', 'beaver', 'guinea pig',
    'sorrel', 'zebra', 'hog', 'wild boar', 'warthog', 'hippopotamus', 'ox', 'water buffalo', 'bison', 'ram',
    'bighorn', 'ibex', 'hartebeest', 'impala', 'gazelle', 'Arabian camel', 'llama', 'weasel', 'mink', 'polecat',
    'black-footed ferret', 'otter', 'skunk', 'badger', 'armadillo', 'three-toed sloth', 'orangutan', 'gorilla',
    'chimpanzee', 'gibbon', 'siamang', 'guenon', 'patas', 'baboon', 'macaque', 'langur', 'colobus',
    'proboscis monkey', 'marmoset', 'capuchin', 'howler monkey', 'titi', 'spider monkey', 'squirrel monkey',
    'Madagascar cat', 'indri', 'Indian elephant', 'African elephant', 'lesser panda', 'giant panda', 'barracouta',
    'eel', 'coho', 'rock beauty', 'anemone fish', 'sturgeon', 'gar', 'lionfish', 'puffer', 'abacus', 'abaya',
    'academic gown', 'accordion', 'acoustic guitar', 'aircraft carrier', 'airliner', 'airship', 'altar',
    'ambulance', 'amphibian', 'analog clock', 'apiary', 'apron', 'ashcan', 'assault rifle', 'backpack', 'bakery',
    'balance beam', 'balloon', 'ballpoint', 'Band Aid', 'banjo', 'bannister', 'barbell', 'barber chair',
    'barbershop', 'barn', 'barometer', 'barrel', 'barrow', 'baseball', 'basketball', 'bassinet', 'bassoon',
    'bathing cap', 'bath towel', 'bathtub', 'beach wagon', 'beacon', 'beaker', 'bearskin', 'beer bottle',
    'beer glass', 'bell cote', 'bib', 'bicycle-built-for-two', 'bikini', 'binder', 'binoculars', 'birdhouse',
    'boathouse', 'bobsled', 'bolo tie', 'bonnet', 'bookcase', 'bookshop', 'bottlecap', 'bow', 'bow tie', 'brass',
    'brassiere', 'breakwater', 'breastplate', 'broom', 'bucket', 'buckle', 'bulletproof vest', 'bullet train',
    'butcher shop', 'cab', 'caldron', 'candle', 'cannon', 'canoe', 'can opener', 'cardigan', 'car mirror',
    'carousel', "carpenter's kit", 'carton', 'car wheel', 'cash machine', 'cassette', 'cassette player', 'castle',
    'catamaran', 'CD player', 'cello', 'cellular telephone', 'chain', 'chainlink fence', 'chain mail', 'chain saw',
    'chest', 'chiffonier', 'chime', 'china cabinet', 'Christmas stocking', 'church', 'cinema', 'cleaver',
    'cliff dwelling', 'cloak', 'clog', 'cocktail shaker', 'coffee mug', 'coffeepot', 'coil', 'combination lock',
    'computer keyboard', 'confectionery', 'container ship', 'convertible', 'corkscrew', 'cornet', 'cowboy boot',
    'cowboy hat', 'cradle', 'crane', 'crash helmet', 'crate', 'crib', 'Crock Pot', 'croquet ball', 'crutch',
    'cuirass', 'dam', 'desk', 'desktop computer', 'dial telephone', 'diaper', 'digital clock', 'digital watch',
    'dining table', 'dishrag', 'dishwasher', 'disk brake', 'dock', 'dogsled', 'dome', 'doormat',
    'drilling platform', 'drum', 'drumstick', 'dumbbell', 'Dutch oven', 'electric fan', 'electric guitar',
    'electric locomotive', 'entertainment center', 'envelope', 'espresso maker', 'face powder', 'feather boa',
    'file', 'fireboat', 'fire engine', 'fire screen', 'flagpole', 'flute', 'folding chair', 'football helmet',
    'forklift', 'fountain', 'fountain pen', 'four-poster', 'freight car', 'French horn', 'frying pan', 'fur coat',
    'garbage truck', 'gasmask', 'gas pump', 'goblet', 'go-kart', 'golf ball', 'golfcart', 'gondola', 'gong',
    'gown', 'grand piano', 'greenhouse', 'grille', 'grocery store', 'guillotine', 'hair slide', 'hair spray',
    'half track', 'hammer', 'hamper', 'hand blower', 'hand-held computer', 'handkerchief', 'hard disc',
    'harmonica', 'harp', 'harvester', 'hatchet', 'holster', 'home theater', 'honeycomb', 'hook', 'hoopskirt',
    'horizontal bar', 'horse cart', 'hourglass', 'iPod', 'iron', "jack-o'-lantern", 'jean', 'jeep', 'jersey',
    'jigsaw puzzle', 'jinrikisha', 'joystick', 'kimono', 'knee pad', 'knot', 'lab coat', 'ladle', 'lampshade',
    'laptop', 'lawn mower', 'lens cap', 'letter opener', 'library', 'lifeboat', 'lighter', 'limousine', 'liner',
    'lipstick', 'Loafer', 'lotion', 'loudspeaker', 'loupe', 'lumbermill', 'magnetic compass', 'mailbag', 'mailbox',
    'maillot', 'maillot', 'manhole cover', 'maraca', 'marimba', 'mask', 'matchstick', 'maypole', 'maze',
    'measuring cup', 'medicine chest', 'megalith', 'microphone', 'microwave', 'military uniform', 'milk can',
    'minibus', 'miniskirt', 'minivan', 'missile', 'mitten', 'mixing bowl', 'mobile home', 'Model T', 'modem',
    'monastery', 'monitor', 'moped', 'mortar', 'mortarboard', 'mosque', 'mosquito net', 'motor scooter',
    'mountain bike', 'mountain tent', 'mouse', 'mousetrap', 'moving van', 'muzzle', 'nail', 'neck brace',
    'necklace', 'nipple', 'notebook', 'obelisk', 'oboe', 'ocarina', 'odometer', 'oil filter', 'organ',
    'oscilloscope', 'overskirt', 'oxcart', 'oxygen mask', 'packet', 'paddle', 'paddlewheel', 'padlock',
    'paintbrush', 'pajama', 'palace', 'panpipe', 'paper towel', 'parachute', 'parallel bars', 'park bench',
    'parking meter', 'passenger car', 'patio', 'pay-phone', 'pedestal', 'pencil box', 'pencil sharpener',
    'perfume', 'Petri dish', 'photocopier', 'pick', 'pickelhaube', 'picket fence', 'pickup', 'pier', 'piggy bank',
    'pill bottle', 'pillow', 'ping-pong ball', 'pinwheel', 'pirate', 'pitcher', 'plane', 'planetarium',
    'plastic bag', 'plate rack', 'plow', 'plunger', 'Polaroid camera', 'pole', 'police van', 'poncho',
    'pool table', 'pop bottle', 'pot', "potter's wheel", 'power drill', 'prayer rug', 'printer', 'prison',
    'projectile', 'projector', 'puck', 'punching bag', 'purse', 'quill', 'quilt', 'racer', 'racket', 'radiator',
    'radio', 'radio telescope', 'rain barrel', 'recreational vehicle', 'reel', 'reflex camera', 'refrigerator',
    'remote control', 'restaurant', 'revolver', 'rifle', 'rocking chair', 'rotisserie', 'rubber eraser',
    'rugby ball', 'rule', 'running shoe', 'safe', 'safety pin', 'saltshaker', 'sandal', 'sarong', 'sax',
    'scabbard', 'scale', 'school bus', 'schooner', 'scoreboard', 'screen', 'screw', 'screwdriver', 'seat belt',
    'sewing machine', 'shield', 'shoe shop', 'shoji', 'shopping basket', 'shopping cart', 'shovel', 'shower cap',
    'shower curtain', 'ski', 'ski mask', 'sleeping bag', 'slide rule', 'sliding door', 'slot', 'snorkel',
    'snowmobile', 'snowplow', 'soap dispenser', 'soccer ball', 'sock', 'solar dish', 'sombrero', 'soup bowl',
    'space bar', 'space heater', 'space shuttle', 'spatula', 'speedboat', 'spider web', 'spindle', 'sports car',
    'spotlight', 'stage', 'steam locomotive', 'steel arch bridge', 'steel drum', 'stethoscope', 'stole',
    'stone wall', 'stopwatch', 'stove', 'strainer', 'streetcar', 'stretcher', 'studio couch', 'stupa', 'submarine',
    'suit', 'sundial', 'sunglass', 'sunglasses', 'sunscreen', 'suspension bridge', 'swab', 'sweatshirt',
    'swimming trunks', 'swing', 'switch', 'syringe', 'table lamp', 'tank', 'tape player', 'teapot', 'teddy',
    'television', 'tennis ball', 'thatch', 'theater curtain', 'thimble', 'thresher', 'throne', 'tile roof',
    'toaster', 'tobacco shop', 'toilet seat', 'torch', 'totem pole', 'tow truck', 'toyshop', 'tractor',
    'trailer truck', 'tray', 'trench coat', 'tricycle', 'trimaran', 'tripod', 'triumphal arch', 'trolleybus',
    'trombone', 'tub', 'turnstile', 'typewriter keyboard', 'umbrella', 'unicycle', 'upright', 'vacuum', 'vase',
    'vault', 'velvet', 'vending machine', 'vestment', 'viaduct', 'violin', 'volleyball', 'waffle iron',
    'wall clock', 'wallet', 'wardrobe', 'warplane', 'washbasin', 'washer', 'water bottle', 'water jug',
    'water tower', 'whiskey jug', 'whistle', 'wig', 'window screen', 'window shade', 'Windsor tie', 'wine bottle',
    'wing', 'wok', 'wooden spoon', 'wool', 'worm fence', 'wreck', 'yawl', 'yurt', 'web site', 'comic book',
    'crossword puzzle', 'street sign', 'traffic light', 'book jacket', 'menu', 'plate', 'guacamole', 'consomme',
    'hot pot', 'trifle', 'ice cream', 'ice lolly', 'French loaf', 'bagel', 'pretzel', 'cheeseburger', 'hotdog',
    'mashed potato', 'head cabbage', 'broccoli', 'cauliflower', 'zucchini', 'spaghetti squash', 'acorn squash',
    'butternut squash', 'cucumber', 'artichoke', 'bell pepper', 'cardoon', 'mushroom', 'Granny Smith',
    'strawberry', 'orange', 'lemon', 'fig', 'pineapple', 'banana', 'jackfruit', 'custard apple', 'pomegranate',
    'hay', 'carbonara', 'chocolate sauce', 'dough', 'meat loaf', 'pizza', 'potpie', 'burrito', 'red wine',
    'espresso', 'cup', 'eggnog', 'alp', 'bubble', 'cliff', 'coral reef', 'geyser', 'lakeside', 'promontory',
    'sandbar', 'seashore', 'valley', 'volcano', 'ballplayer', 'groom', 'scuba diver', 'rapeseed', 'daisy',
    "yellow lady's slipper", 'corn', 'acorn', 'hip', 'buckeye', 'coral fungus', 'agaric', 'gyromitra', 'stinkhorn',
    'earthstar', 'hen-of-the-woods', 'bolete', 'ear', 'toilet tissue',
)
