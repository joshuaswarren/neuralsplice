"""`python -m layersplice.gguf_facts MODEL.gguf`: a model's footprint as JSON.

The composer lane's auto-plan needs the layer budget's own numbers, and lanes
never import each other — this module is the boundary. Everything printed
here is computed by the same code the layer budget uses."""

import json
import struct
import sys

from . import auto_router, gpu_budget


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m layersplice.gguf_facts MODEL.gguf", file=sys.stderr)
        return 2
    try:
        profile = auto_router.profile_gguf(argv[0])
        kv = gpu_budget.kv_ctx_bytes(profile, 1)
    except (OSError, ValueError, struct.error) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2
    if kv <= 0 or (profile.is_looped and not profile.latent_kv):
        print(f"{argv[0]}: the size of this model's KV cache is not known, so no plan can say what fits",
              file=sys.stderr)
        return 2
    print(json.dumps({
        "n_layers": profile.n_layers,
        "weight_bytes": profile.size_bytes,
        "kv_bytes_per_token": kv,
        "headroom_bytes": gpu_budget.HEADROOM_BYTES,
        "recurrent_bytes": profile.recurrent_bytes,
        "architecture": profile.arch,
        "quant_name": profile.quant_name,
        "quant_bits": profile.quant_bits,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
