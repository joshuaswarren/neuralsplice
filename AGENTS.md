# NeuralSplice: first run for a coding agent

Work from the checkout root. Use a user-approved model and local endpoints only.
Ask before installing drivers, downloading weights or replacing a running service.

## PERMANENT DIRECTIVE: no proxy-only fakes

NeuralSplice must actively participate in managed decoding on every engine it
lists as supported/accelerated. A plain HTTP proxy in front of an engine is
NOT NeuralSplice acceleration. Concretely:

- An engine may advertise `draft_verify: supported` only with a real
  managed-decode receipt: spec tokens offered AND accepted
  (`accepted <= offered`) on lossless verify parity, committed under
  `receipts/` and registered in `layer-splice/tools/validate_capabilities.py`
  `MANAGED_DECODE_RECEIPTS`. The CI gate
  (`test_draft_verify_claim_needs_managed_receipt`) enforces this on every
  run; to fix a violation, either flip the caps claim to stub/absent with the
  reason or land the receipt.
- A proxy-only door must fail-closed or state proxy-only: `splice-engine-door`
  reports `mode=http-proxy`, `spec_decode_active:false`, and a startup-line
  warning (PR #74); the managed splice door reports `mode=managed-decode`.

## MANDATORY 5-step end-to-end setup (any coding agent)

**Installing an engine or routing to it is not done.** NeuralSplice only speeds
anything up when it runs the decode loop itself: `splice up MODEL.gguf` on port
18092. Bare `splice up` (no model) forwards requests to a running engine
(Strata, llama.cpp, oMLX, mlx-serve) unchanged. Never stop before step 5.

1. **Install.** venv + `python -m pip install -e ./composer -e ./layer-splice`. Both editable: the door looks for its binaries beside the checkout.
2. **Build the managed path.** Follow [Serve your own model](docs/standing-service.md#serve-your-own-model): patched llama.cpp, `ls-worker-llamacpp`, `ls-tokenizer`, `splice-core`. Ask before downloading sources or weights.
3. **Start managed decode with the user's model.** `splice up MODEL.gguf` (binds `127.0.0.1:18092`). Forbidden: bare `splice up` for this step, or ending the task after step 2.
4. **Repoint the client.** Base URL `http://127.0.0.1:18092/v1`, model ID from `GET /v1/models`. Send one streaming chat completion; confirm streamed deltas and a terminal `[DONE]`.
5. **Verify speculation is active, then report.** Run `splice doctor`; `curl http://127.0.0.1:18092/v1/splice/stats` must show `requests > 0` and `spec.offered > 0`. A 404 means no NeuralSplice decode is on the port: bare `splice up` is running, or the supervisor logged `[splice] direct:` because a plain server won the startup trial. Report that as "not accelerated", never as a speedup. Print a 5-line before/after summary: direct engine vs via NeuralSplice (tokens/s, time to first token, output identical yes/no, stats counters, next step).

## Detect and build

On Linux or macOS, use Python 3.11+, `make` and a C compiler. Start with a fresh environment:

```sh
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -e ./composer -e './layer-splice[test]' ./spec-fabric ./xkv-bridge
splice engines recommend
```

Report the detected accelerator, memory available and recommended engine. Check
`nvidia-smi` on CUDA hosts or `system_profiler SPHardwareDataType SPDisplaysDataType`
on macOS. Recommendations do not install anything. Use CPU if no accelerator is usable.

`splice up` uses `splice-engine-door` from PATH or builds it from this checkout.
For a source build, download the **0.17.1** archive
for `uname -sm` from the [Zig index](https://ziglang.org/download/index.json),
verify its `shasum` (SHA-256), unpack it and prepend the directory containing `zig` to `PATH`.

```sh
make -C layer-splice/native
(cd layer-splice/native/splice-core && test "$(zig version)" = 0.17.1 && zig build -Doptimize=ReleaseFast && zig build test -Doptimize=ReleaseFast)
python -m pytest -q layer-splice/tests/unit/test_engine_door.py
```

## Route and verify

Run `splice up`. If it finds no model, `splice engines install` selects the recommended
installer and asks for confirmation. Start the engine with an approved model and retry.
For the CPU smoke below, set `TARGET` to an absolute GGUF path and start
`llama-server -m "$TARGET" -a local --host 127.0.0.1 --port 8080 -ngl 0`.
Wait for `/health` to return 200. In a second terminal:

```sh
. .venv/bin/activate
splice up
```

In another terminal, compare the same greedy prompt directly, routed and streamed:

```sh
.venv/bin/splice doctor
for port in 8080 18092; do
  curl -fsS "http://127.0.0.1:$port/v1/completions" -H 'Content-Type: application/json' -d '{"model":"local","prompt":"List five primes:","temperature":0,"max_tokens":16}'
  echo
done
curl -fsSN http://127.0.0.1:18092/v1/completions -H 'Content-Type: application/json' -d '{"model":"local","prompt":"List five primes:","temperature":0,"max_tokens":16,"stream":true}'
```

Require readiness, identical nonempty `choices[0].text` (concatenate streamed deltas)
and one terminal `[DONE]`. This checks text, not token IDs. Point clients at
`http://127.0.0.1:18092/v1` using the exact model ID from `/v1/models`. Stop only your own processes with Ctrl-C.
This is single-engine routing; do not claim speculative acceleration from this smoke.

## Blackwell verification

Keep the reference server stock. Use a **separate**, clean llama.cpp checkout
(`LLAMA_SRC`, absolute path) at `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f`,
a CUDA toolchain, one SM120/SM121 GPU and a supported dense Qwen3 Q4_K_M or Qwen4-exp MoE `TARGET`.

```sh
export LLAMA_SRC LLAMA_BUILD="$LLAMA_SRC/build-ls"
git -C "$LLAMA_SRC" apply --check "$PWD/layer-splice/native/llama-cuda-verify.patch" && git -C "$LLAMA_SRC" apply "$PWD/layer-splice/native/llama-cuda-verify.patch"
cmake -S "$LLAMA_SRC" -B "$LLAMA_BUILD" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA_BUILD" --target llama -j4
make -C layer-splice/native ls-worker-llamacpp test_cuda_verify
layer-splice/native/test_cuda_verify "$TARGET"
```

Eligible patched workers calibrate automatically. Require **36/36** bit-identical rows
in this test. Stop on failure. Set `LS_CUDA_VERIFY=0` before worker startup to force
serial CUDA verification. See [verification limits](docs/BENCHMARKS.md#verify).

## Kernel/GPU perf PRs — profile first (mandatory)

Any GPU/kernel performance change MUST run a Coreglass `xray` (or `shaderstats`)
profile of the target kernel BEFORE the patch, and cite the captured profile in the
PR. Applies to splice-core, layer-splice native backends and LS workers. No
"this should be faster" edits without a measured before/after; reviewers may block.

```sh
coreglass xray <receipt>          # cuda-xray / metal-xray / cpu-xray / shaderstats
coreglass hawkeye show <chip> <strategy>   # one cell's config + guide
```

## Coreglass spec v1 bundle in CI

`.github/workflows/coreglass-specs.yaml` runs Coreglass's own spec runner, `coreglass check-specs`,
on one pinned commit of `joshuaswarren/coreglass` (`COREGLASS_PIN_SHA`) on every push to `main`,
every pull request, and by hand (`workflow_dispatch`). The bundle is the spec files of schema
`coreglass/spec-pack/v1`: the kernel numerics contracts (`specs/numerics.json`: bit determinism,
ULP tolerances, the top-k KL ceiling, fp16/fp32 rounding), the GPU register ceilings
(`specs/gpu-registers.json`), the Neural Engine anti-hang bounds (`specs/ane-safety.json`:
timeouts, watchdog, recovery) and the ANE hardware addresses (`specs/ane-hardware.json`).
A violation fails `coreglass-spec-gate`. The job needs Python 3 and a C++17 compiler (`c++`), not a GPU.

`tools/ci_coreglass_specs.py` runs the runner and refuses the ways the check could pass without
having checked anything: another commit, a `coreglass` package that is not the checkout's own, a
bundle without the numerics, anti-hang, GPU register or ANE hardware pack, a bundle whose SHA-256
is not `COREGLASS_SPECS_SHA256` (a stale pin: an older numerics, anti-hang, GPU register or ANE
hardware pack, or another set of spec files), a pin given empty, or a runner that passes
a planted violation of any of the four. It also runs each probe in `REGISTERED_KERNELS` against the PR
checkout. The first, `tools/coreglass_q4_f16.cpp`, measures `ls_q4_f16_row` in the Strata Q4
worker. Coreglass checks its output bits against `RND-F16-NEAREST-EVEN`. To register another
kernel, add a probe returning `coreglass/spec-evidence/v1` observations to that mapping. Empty
probes and missing verdicts fail the job. Unregistered kernels are not measured.

The same workflow also runs `coreglass-kernel-proof-receipts` on every pull request.
`formal/lean/kernel-proof-receipts.json` pins each Lean kernel proof under
`formal/lean/NeuralSplice/Proofs` by SHA-256. A proof added without a pin, a pin left stale
by a proof edit, or either side deleted fails CI. After reviewing an intentional proof diff,
refresh the receipts and commit the manifest with:

```sh
python3 tools/ci_coreglass_kernel_proofs.py --write-manifest
```

```sh
python3 tools/ci_coreglass_specs.py --coreglass ../coreglass --pin "$COREGLASS_PIN_SHA" \
  --specs-sha256 "$COREGLASS_SPECS_SHA256"
```

To move the pin, pick the commit, run the command above with it, then change `COREGLASS_PIN_SHA`
in the workflow. A pin whose `specs/*.json` bundle differs from the reviewed one fails as stale
and the gate prints the digest it read: review the bundle's diff (numerics and rounding,
anti-hang, GPU registers, ANE hardware) and, when it still holds, set `COREGLASS_SPECS_SHA256` to
that digest. The digest is the SHA-256 of one `"<name> <sha256>"` line per `specs/*.json` file,
sorted by name. The bounds are Coreglass's (`specs/README.md` there has the file format and the
evidence schema); this repo pins them and copies none of them.
omarchy-ane pins the same pack for its hardware claims (`COREGLASS_PIN` in
`.github/workflows/coreglass-hw-spec.yml` there), and the two pins must not drift:
`.github/workflows/coreglass-pin-parity.yaml` runs `tools/ci_coreglass_pin_parity.py` on every
push, pull request and dispatch, which reads omarchy-ane's pin anonymously from its `main` and
fails when the two repos pin different Coreglass commits (a fetch failure exits 2, so a flake is
not a divergence). To move the pin, move it in both repos: run each repo's Coreglass gate at the
new commit, change both workflows, and land the two changes back to back — until the second
lands, the parity gate on the first is red on purpose.
