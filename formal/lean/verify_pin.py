#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    # XkvWire.recognize models descriptors without `loop` and `index`: K and V planes from one start
    # token on. Those two fields add per-layer starts and a third plane, each still exact by
    # Chunks.exact_plane, but the recognizer does not model them (tests/unit/test_loop_cache.py does).
    "xkv-bridge/xkv/wire.py": "dce00438f5326e2e7e5e2c5392cb7fc4a4b231623e09431c020393d39079684a",
    "layer-splice/layersplice/spec_verify_batch.py": "77269b06a0eb7c80a4e5ea39a41f5e419de454b740d17b76788976fe0b0db7ff",
    "layer-splice/native/splice-core/src/driver.zig": "50b47a0ae07e3161ab51fe65ec4d4ce25010e8a0d29c814dceae72963f544703",
    "layer-splice/native/ls_q4_rejection.h": "1526bc5ff1accede9b7be9154f4cd58c80172f6245aa97564779d2e19a4f00c0",
    "layer-splice/native/ls_q4_sample_window.h": "10df7e7fe1db08985574ae1c05dd4dacaf1e6f8d122d803bf902edb8e14d14c2",
    "layer-splice/layersplice/ls_bench.py": "9253dea0f2e8ac726cda138402f74b3abec49a40432c5efa4b31ac08eed12d1b",
    "layer-splice/native/ls_worker_llamacpp.cpp": "36d77f144b9c7318496d92776914b61c9a15ca879230c37640afba9ec4900a5e",
    "layer-splice/native/econ_gate.h": "110368b4f8a1e77c75cfc7203e6e301395e52e8175727bf586d4d836a1b9d4a2",
    "layer-splice/native/cuda_verify.h": "65eedea495154a07c1f62859b17287eb62b3588c00b8a12ee10030fb196fabcc",
    "layer-splice/native/verify_rows.h": "ce35a82e6fa1a2878de35970790cf7f15557a561163fa17ae2dad5422228378e",
    "layer-splice/native/llama-cuda-verify.patch": "7587b28f83b4c1d859b845979dee6988abbc1eca93c8e81d4d27a2d9b4b771ce",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
