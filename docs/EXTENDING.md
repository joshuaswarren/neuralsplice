# Extending NeuralSplice — the four seams

NeuralSplice grows through four isolated-package seams. Each seam owns a fixed set
of paths, a frozen contract, and a verification recipe. A contribution that
touches only its seam's paths verifies with one command:

```sh
make -C layer-splice/native liblsp1.so
git diff origin/main...HEAD > /tmp/pr.diff
# Install composer editable from this trusted checkout or use python3 tools/splice_verify_pr.py.
splice verify-pr --diff /tmp/pr.diff --seam engine --engine myengine \
    --model "$MODEL" --layers "$LAYERS" --prompt-ids 3,5,7 --steps 8 --receipt /tmp/verify.json
```

Run only in a trusted checkout: this executes the **checked-out** implementation and tests;
the diff selects files, it is not applied. Engine verification refuses a missing or unrelated
worker, and checks actual split vs uncut output in both orders. This is not independent
model validation or a speed measurement. Non-engine seams run their own tests plus
smoke-engine protocol checks. A packaged install outside the checkout never executes
scripts from the current directory.

| Seam | Paths | Contract | Unit tests |
|------|-------|----------|------------|
| `engine` | `layer-splice/layersplice/engines/`, `layer-splice/native/backends/` | frozen lsp1 worker CLI (below) | `layer-splice/tests/unit` |
| `kv` | `xkv-bridge/xkv/` | xkv wire frames + `Descriptor` | `xkv-bridge/tests/unit` |
| `steering` | `layer-splice/native/splice-core/src/rules.zig` | `nextDepth` | `zig build test` |
| `tier2` | `layer-splice/tier2-ane/`, `native/splice-core/src/tier2_*` | 4 KiB `tier2_shm.h` ABI | `layer-splice/tests/unit/test_tier2_ane.py` |

Core files are not seam territory: `layer-splice/layersplice/{adapters,
auto_router,planner,mailbox}.py`, `splice_cli.py`, `xkv-bridge/xkv/{wire,
transport,node}.py`, `splice-core/src/{driver,door,component_router}.zig`.
Changing those is a design discussion first (open a proposal PR that only
edits `docs/SPLICE-REQUIREMENTS.md`), because every seam depends on them
staying frozen.

---

## Seam 1 — a new engine over the lsp1 SHM ABI

Every engine speaks the same frozen worker CLI (see
`layersplice/adapters.py`):

```
<worker> --model <path> --layers lo:hi --session <sid>
         --chan-in <name> --chan-out <name>
         [--first] [--last] [--hop --parts attn|mlp
          --chan-hop-in <n>|--chan-hop-out <n> --chan-out2 <n>]
         [--chan-kv <n> | --chan-kv-in <n>]
         [--ready-file <path>] [--report <path>]
```

Register `layer-splice/layersplice/engines/myengine.engine.json` containing
`{"worker":"myengine_backend.py"}`. The script must be adjacent and implement
the CLI above. Here is a runnable **protocol fixture** delegating to the existing
CPU smoke backend; replace the backend before claiming model support.

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from layersplice import lsp1py as lp
from layersplice.ls_worker_gpu import main

if __name__ == "__main__":
    sys.argv.extend(["--engine", "smoke"])
    main()
```

For this fixture set `LAYERS=4` and `MODEL` to a file containing
`{"n_layer":4,"n_embd":8,"n_vocab":16,"seed":7}`. For a C backend implement
`ls_engine.h` in `native/backends/ls_myengine.c`, declare `{"bin":"ls-worker-myengine"}`
instead, and use the same command. The verifier rebuilds that target with make.
Use a real model, layer count and prompt IDs for actual engines. Unset worker path
overrides; one engine per change. New dependency-specific build recipes need a core review.

### Managed decode: a drafter inside the worker

A drafter that needs the target's internals (DFlash2 hidden-state taps, an
in-engine MTP head) cannot sit behind a second mailbox. It runs in the target
worker, behind `LSP1_MANAGED` (`layer-splice/ABI.md` §3): one `{anchor, K}`
record in, the verified tokens plus an `offered, accepted, ...` record out.

- llama.cpp: `ls-worker-llamacpp --draft-spec TYPES [--draft-model GGUF]` puts
  any llama.cpp speculator behind `LsDrafter` (`native/ls_managed.h`); implement
  the same four calls for a new drafter. The round reuses the worker's VERIFY
  and COMMIT, so a drafter can change acceptance and nothing else. On a Qwen4 or
  Qwen3.5 / 3.8 hybrid CUDA target a drafter turns the calibrated 8-row split
  VERIFY on by default (`LS_Q4_SPLIT_VERIFY=0` opts out).
- Another engine: answer `LSP1_MANAGED` in the record loop with your own
  draft, verify and trim, set `MANAGED_DONE` and send the counts record.
- Door: `splice-core serve --managed-decode [--spec-k K]`.
- Gate: `python3 layer-splice/native/test_managed_live.py TARGET.gguf --draft-spec ...`
  requires raw IDs identical to a drafter-free serial worker, or it fails.

## Seam 2 — a new KV / recurrent-state translator in xkv-bridge

Translators move one engine's recurrent state to and from `EncodedTensor`s
(`xkv/tensor.py`), the canonical unit the wire layer carries. Wire emission
and receive go through `xkv/wire.py` `Writer`/`Reader`; the descriptor
(`xkv/desc.py` `Descriptor`) declares the layouts your tensors must match.

Copy-paste template — `xkv-bridge/xkv/engines/mytranslator.py`:

```python
"""myengine KV <-> canonical EncodedTensor pairs."""
import numpy as np

from .. import rope
from ..desc import Descriptor
from ..tensor import F16, EncodedTensor

def from_myengine(caches, desc: Descriptor):
    """Engine state -> (k, v) lists of EncodedTensor, one per layer.

    Re-encode only through codecs.py, never ad-hoc: the tensors'
    encoding/shape/dim_order/rotation must satisfy desc.layer_format()
    or Writer.chunk() refuses them. Emit rope.HF or rope.GGML_LLAMA_PERMUTED
    honestly — a wrong flag silently corrupts the remote side."""
    ...

def to_myengine(k: list[EncodedTensor], v: list[EncodedTensor], st):
    """EncodedTensor -> engine state. Validate before unpacking:
    a tensor that does not match the descriptor must raise ValueError,
    not misread."""
    ...
```

Serve it through `xkv/service.py`, started as
`python -m xkv.service <port> <kind> [args ...]`; there is no `xkv`
console script. Adding an engine takes two edits in that file: add the
`kind` to the `choices` tuple in `main()`, or argparse rejects it before
`_engine()` runs, and add its branch to `_engine()`, which maps the kind
to an engine class. That class needs a `model_id` attribute and the
`local` and `remote` methods that `node.run_local` and `node.run_remote`
call (`prefill` as well if it serves prefill). The existing ones are
`MlxDecoder` in `engines/mlx_decode.py` and `LlamaServe` in
`engines/llama_serve.py`. See `engines/ggml_state.py`
(`parse`/`emit_parts`) and `engines/mlx_cache.py`
(`from_mlx`/`to_mlx`) for working translators.

Rules: declare the descriptor you emit (peers check `kv_layers` lengths,
per-layer formats and the state-layer map before trusting a frame — see
`desc.py` consistency checks); keep layouts in `engines/`, never in
`wire.py`/`codecs.py`; if the engine's own dtype is not one the wire can
encode exactly, dequantize on export and say so (see `_wire_rounding` in
`engines/mlx_cache.py` — a quantized format whose arithmetic the wire
cannot reproduce is dequantized on export, never approximated).

## Seam 3 — a new Neural Reflex steering rule in splice-core

The live heuristic calls `nextDepth` in `layer-splice/native/splice-core/src/rules.zig`
after coherence and pressure checks. Edit that function directly. It receives
`*const MetaFeatures`, current depth, positive maximum depth, low/high margin
flags and blended acceptance. Return a depth in `1..max_k`; do not allocate or
perform I/O. No build registration is required. Add a `test "depth rule ..."`
exercising the change. `--seam steering` requires a passing matching test and
runs `zig build test` including integrated policy tests.

`nextDepth` is the `on`-mode heuristic (with or without SPLM weights). The
other `--metacontroller` modes treat it differently: `shadow` still runs the
full policy and traces its decision but returns the static baseline, so a
rules change shows up in shadow traces without steering; `online` replaces
the heuristic with the learned bandit (`--mc-state` persists its tables);
`off` disables the metacontroller. A `nextDepth` change therefore steers `on`
deployments and shadows `shadow` ones; the bandit is out of scope for this
seam.

## Seam 4 — a new Neural Conductor advisory model over `tier2_shm.h`

Neural Conductor NPU/ANE workers publish advisories through the 4 KiB seqlock region
(`tier2_shm.h`, mirrored byte-for-byte by `tier2_ane/shm_bridge.py` and
translate-c'd into `tier2_bridge.zig`). The ABI is frozen
(`_Static_assert` sizes); a new model changes the weights/decision policy,
not the layout.

Plug in a model with the worker's `--model-module` hook — a Python file that
defines `create_engine(backend=...)` returning an object with the
`Tier2NeuralEngine` surface (`infer_snapshot`, `backend_kind`,
`jobs_per_inference`, `close`). Run it in place of a compiled package:

```sh
python -m tier2_ane.worker --shm /dev/shm/layersplice-NAME.t2 \
    --model-module /path/to/my_model.py --backend cpu
```

Copy-paste template — `my_model.py` (loadable anywhere; it imports the
installed `tier2_ane` package, not by relative path):

```python
"""A Neural Conductor advisory model: telemetry snapshot -> Advisory."""
from tier2_ane.shm_bridge import TIER2_BACKEND_CPU_REF, Tier2Advisory

class Engine:
    backend_kind = TIER2_BACKEND_CPU_REF   # honest: name your real backend
    jobs_per_inference = 0                 # ANE jobs charged per inference

    def infer_snapshot(self, snap, *, ttl_steps, epoch) -> Tier2Advisory:
        # snap is the telemetry window the reflex just published; return a
        # Tier2Advisory with valid_until_step <= snap.latest_step + ttl_steps
        # and worker_alive_epoch = epoch
        ...

    def close(self) -> None: ...

def create_engine(*, backend: str) -> Engine:
    return Engine()
```

`backend` is the worker's `--backend` choice (`auto`/`ane`/`cpu`); honor it or
ignore it, but keep `backend_kind` truthful — consumers gate on it. The worker
refuses a module without `create_engine` or an engine missing a member.

Fail-open TTL rules you must keep (enforced by the Neural Reflex reader):
odd/zero seqlock -> discard; `current_step > valid_until_step` -> discard;
the reader never blocks or allocates; torn and stale fallbacks are counted.

## Batched rotary + quantized KV research path

`layer-splice/native/rope-kv/` exposes an in-process CUDA/Metal write planner,
not a production engine switch. A caller supplies token-major FP16 K and V,
precomputed per-token FP32 cosine/sine pairs, and one unique cache slot per
token. All heads of the token use that slot. Rotary applies only to the K
prefix (interleaved or split-half); V and the K tail are not rotated. Both
paths round rotated keys to FP16 before producing packed Q8_0 records, or
E4M3FN bytes with out-of-band per-head reciprocal scale multipliers.

`plan.hpp` selects the existing engine for unsupported geometry, the
two-dispatch reference for an unqualified compatible tuple, and the fused
write only for a qualified tuple. The research harness can force either path
without changing the default. Its `--test` checks raw K and V cache bytes,
including untouched slots, against an independent CPU oracle. `--baseline`
times just the two-dispatch control for profiling; `--benchmark` measures
staged/fused/fused/staged device time with the same resident inputs and cache
layout. Metal takes the compiled `.metallib` as the first argument. The `RoPE
KV kernels` workflow contains the compile commands and uploads timing CSVs
only when a compatible GPU actually runs the comparison.

The fused path removes the FP16 key scratch store and read (four logical
bytes per K scalar). That is not a DRAM counter or a serving speedup.
Before a serving integration, capture a Coreglass baseline on the intended
device/engine, check the engine's own rotary and quantization numerics, and
require exact parity and a paired win on that tuple.

## Verification recipe (non-engine seams)

```sh
git diff origin/main...HEAD > /tmp/pr.diff
python3 tools/splice_verify_pr.py --diff /tmp/pr.diff --seam steering \
    --receipt /tmp/verify.json && echo OK
```

Stages: `boundary` -> `unit` -> `parity` -> `abba`. The receipt records each
stage; CI and reviewers read the same file. A stage that cannot run on your
machine (zig toolchain missing) fails honestly with the command to install —
it is never silently skipped.
