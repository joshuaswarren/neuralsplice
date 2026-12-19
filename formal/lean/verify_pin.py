#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "xkv-bridge/xkv/wire.py": "4e4b03bb45eea834ec90e2bb56990367ef4f7bd469b5f10e77146bd8535eccb7",
    "layer-splice/layersplice/spec_verify_batch.py": "77269b06a0eb7c80a4e5ea39a41f5e419de454b740d17b76788976fe0b0db7ff",
    "layer-splice/native/splice-core/src/driver.zig": "d127a17666aa6302794f8987e35b21f11e4cf92082d8dcf29c98e600f1cdc288",
    "layer-splice/layersplice/ls_bench.py": "9253dea0f2e8ac726cda138402f74b3abec49a40432c5efa4b31ac08eed12d1b",
    "layer-splice/native/ls_worker_llamacpp.cpp": "4c5598e0b210b46ce1830cb3ec696ec74aec8995debb4e65457d53a8a24f7626",
    "layer-splice/native/ls_managed.h": "7d0e3a8be76f78cbae09235ace7cf18ae65791b9918bc1bffc852a57bc8938ee",
    "layer-splice/native/conductor.h": "2d9cc726381cdbe6153fc17e36e02f0e27f0011d8642169f35b4d28538f65aec",
    "layer-splice/native/econ_gate.h": "110368b4f8a1e77c75cfc7203e6e301395e52e8175727bf586d4d836a1b9d4a2",
    "layer-splice/native/cuda_verify.h": "8e2fe9ea7982cd218452a55cd5282bdf346ce469ffaa7fa23a8152120b021f8a",
    "layer-splice/native/llama-cuda-verify.patch": "21f2a3ae1df843e488a28eb81fa660d859177e51bad44f4ced8d81e8c18c8861",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
