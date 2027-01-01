# NeuralSplice as a standing service

Use `splice up MODEL.gguf` or `splice up MODEL.strata` to select a model.
Without a model, `splice up` discovers engines. It can select an eligible
local llama.cpp GGUF if the supervisor is built and another copy fits in
memory. Otherwise it prints the reason
and starts the native Zig OpenAI endpoint, which forwards requests by model ID,
not by split plan. `splice up --dry-run` reports which under `managed_decode`.
`splice serve` always starts the endpoint, from a saved route. Use the model ID
shown at startup.

## Serve your own model

From the NeuralSplice checkout root, use a Python 3.11+ virtual environment,
C/C++ compilers, CMake, make and Zig 0.17.1. Build the shared server once,
then choose **one** worker below. The launch command stays in the foreground.

```sh
python -m pip install -e ./composer -e ./layer-splice
(cd layer-splice/native/splice-core && test "$(zig version)" = 0.17.1 && zig build -Doptimize=ReleaseFast)
```

### GGUF with llama.cpp

Set `LLAMA_SRC` to the absolute path of a separate clean llama.cpp checkout
at `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f`. `splice install llamacpp`
does the patch + build below with zero manual steps (it also builds
`llama-server`); the manual equivalent is:

```sh
splice install llamacpp    # or: --llamacpp-src "$LLAMA_SRC" --llama-build "$LLAMA_BUILD"
```

This builds the default backend; for the Blackwell results see the
[CUDA verification build](../AGENTS.md#blackwell-verification).

```sh
git -C "$LLAMA_SRC" apply "$PWD/layer-splice/native/llama-ls-partial.patch"
export LLAMA_BUILD="$LLAMA_SRC/build-ls"
cmake -S "$LLAMA_SRC" -B "$LLAMA_BUILD" -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA_BUILD" --target llama-common llama-server -j4
make -C layer-splice/native LLAMA_SRC="$LLAMA_SRC" LLAMA_BUILD="$LLAMA_BUILD" ls-worker-llamacpp ls-tokenizer
splice up MODEL.gguf
```

Replace `MODEL.gguf` with your model path. Neural Reflex adapts online.

The context is 8,192 tokens unless you pass `--n-ctx N`. An IQ4_XS model on a
GPU starts with more: as much of its trained length, up to 262,144, as the free
VRAM holds beside the weights and 2 GiB of headroom, halving from the top with
one extra step at 245,760 (240K). On Apple Silicon Linux, where GPU and host
share memory, the context must also leave room for a parked copy of its KV cache
that the worker will admit (8 GiB at most unless `LS_ROOT_MAX_BYTES` says
otherwise). The startup log prints the context it chose. It stays at 8,192 with
a draft model or when free VRAM is unknown, as on macOS.

For a recurrent IQ4_XS GGUF, or another recurrent GGUF with a context of
245,760 tokens or more, `splice up` defaults to plain `llama-server` when
available (`LS_LLAMA_SERVER_BIN` before `PATH`). This is **not accelerated**.
A short, cold probe cannot establish that the next turn of a long chat will
match. Neither startup timings nor an old trial winner can change this
default. `--dry-run` shows the command in `fixed_native`. With no standalone
server, the door remains available.

Other models, and explicit `--retune` trials, compare the door and managed
arms against the standalone server. A challenger must match the measured
tokens, win the held-out request, and have at least 5% lower median decode
latency. A saved choice must still meet that margin on replay.
To require the managed path, use `--splice-only`, `--meta-weights FILE` for an explicit SPLM
policy or `--tier2-shm PATH` for a fresh advisory page. Start the optional
[Neural Conductor worker](../layer-splice/tier2-ane/README.md) separately on
that page. Missing or stale advice never blocks decoding. On the managed
path, check `splice doctor` and `GET /v1/splice/stats` on port 18092.

### Serve Ternary-Bonsai

Set `LLAMA_SRC` to the `prism` branch of [PrismML's llama.cpp](https://github.com/PrismML-Eng/llama.cpp).
Set `LLAMA_BUILD` to its shared build directory. Use that same build for the tokenizer and the worker.

```sh
cmake --build "$LLAMA_BUILD" --target llama-common llama-tokenize -j4
make -C layer-splice/native LLAMA_SRC="$LLAMA_SRC" LLAMA_BUILD="$LLAMA_BUILD" ls-worker-prismml ls-tokenizer
splice up MODEL.gguf --draft-spec draft-mtp
```

Use `draft-mtp` with a PTQ1_0 model that includes a NextN head.
For a model without that head, supply a matching `--draft-model HEAD.gguf` or use `--draft-spec ngram-simple`.
The worker checks every logit against serial decode, including the token after each test batch.
`verify_limit=1` means serial verification. A larger limit allows batching but does not guarantee a speedup.
On recurrent/hybrid GGUFs (such as Qwen3.5/Qwen3.8 GDN with embedded `draft-mtp`),
`ls-worker-llamacpp` forces `n_rs_seq=0`, routes COMMITs through `snap_state`, and keeps
`verify_limit=1` by default because multi-row `M>1` GEMM accumulation on recurrent layers
diverges from single-row `M=1` GEMV logits under strict bitwise parity. That guard stays on
by default so greedy outputs never drift silently; native `n_rs_seq` rollback or an explicit
opt-in relaxed-parity mode is tracked separately. A PTQ1_0 Bonsai whole-model worker with a
drafter is the exception: startup calibration may admit a wider batch, and it probes a deep
KV-pad prefix as well as the shallow ones, so a divergence that only shows deep in the cache
still keeps `verify_limit=1`.
To check parity without downloading weights, export both paths and run
`python test_bonsai_live.py` from `layer-splice/native` with the fork's `gguf-py` dependencies installed.

### Find a compatible drafter

Run `splice init --model thinkingmachines/Inkling-2-Mini` to see candidate
drafters. A Hugging Face card must name the target in `base_model` and set
`base_model_relation: drafter`. A `dflash2`, `dspark` or `eagle3` tag alone does not
establish that relationship.

Keep the GGUF and its model card together in the Hugging Face cache.
`splice up MODEL.gguf --dry-run` lists the local candidates without loading
them. NeuralSplice does not download weights or run code from a model card.
If the target snapshot lacks a model card, NeuralSplice checks the pinned
Hub revision for a quantization link. Set `HF_HUB_OFFLINE=1` to use only
local metadata. For a loose GGUF or a missing offline card, add
`--hf-repo OWNER/MODEL` to specify the base. Use `--no-auto-draft` to skip
Hugging Face discovery.

On Linux, `python tools/airgap_smoke.py` checks the offline path: it runs
`splice init` and both doors in a network namespace and exits non-zero if any
process tries to open an outbound connection. Add `-- CMD ...` to check a
command of your own. `--json FILE` writes a receipt with the checked-out commit,
the `HF_HUB_OFFLINE` value used and every outbound attempt; CI does this in the
`airgap_audit_neuralsplice` step. When that audit and the counter tests both
pass, the `g16_egress_receipt` step records the G16 receipt — zero outbound
cloud network calls plus the run SHA — prints it in the job log and attaches
it to the workflow run as the `g16-egress-receipt` artifact. The cross-stack
`airgap-stack-smoke` workflow also runs NeuralSplice in the 5-component
air-gapped integration test alongside pinned SelfForge, Remnic, Coreglass and
Darkhorse's recorded receipt, and gates the run with
`tools/ci_g16_stack_egress_assert.py` (0 outbound cloud calls logged).

`splice up MODEL.gguf` compares the local DFlash2, DSpark and EAGLE3 candidates
against the native server. A candidate must match the reference output,
including all 128 token IDs on the holdout, and beat the reference timings.
A DSpark drafter is measured at 2, 4 and 7 tokens per round, or only at
`--spec-k`. Use `--retune` to repeat the comparison. To choose a specific drafter
instead, pass `--draft-spec draft-dflash2 --draft-model DRAFT.gguf`.

On recurrent models such as Qwen4, the native server runs without speculation.
llama-server checks a whole draft in one pass, and that pass rounds differently
from plain one-token decode. The comparison is too short to catch this: an IQ4_XS
Qwen4 that passed it on an RTX 3090 later gave different answers at 240K tokens.

A request may take up to 300 seconds. While the llama.cpp worker is still reading
a long prompt on a recurrent model, that limit restarts with each batch it finishes,
so a 240K-token prompt does not end in a 504. A worker that stops making progress
is still cut off, within 600 seconds.

### Serve Qwen4 Compact on an RTX 3090

Set `STRATA` to a clean Strata checkout at `5a08db6123e230a898198923ce5bdb55b9fc3b84`.
`splice install strata` detects whether each patch is already applied,
applies the missing ones, and rebuilds the SDK and worker — no manual
`git apply` or `cmake` steps. Older SDK archives lack the prefix interface.

```sh
splice install strata            # patches + q4lite + ls-worker-strata-q4 + splice-core
splice install strata --dry-run  # report patch state and build commands only
splice install strata --no-build # apply the patches only
splice up Qwen4-35B-A3B-Compact.strata
```

The worker loads the expert pack and may also page in a PLE sidecar before
signalling readiness. Initial startup and respawn allow 300–1,800 seconds
based on their combined size. An early exit still fails immediately.
`splice-door serve --ready-wait` overrides the startup budget; `--respawn-wait`
overrides the replacement budget. Neither changes the request timeout.

The command resolves the checkout from `--strata-src` or `$STRATA`, verifies
the pinned revision, and sets `Q4LITE_CUDA_ARCH` to the architectures of the
GPUs `nvidia-smi` lists. Pass `--cuda-arch` to choose them, or to build on a
machine without the GPU. On an RTX 3090 it expands to exactly these steps:

```sh
git -C "$STRATA" apply "$PWD/receipts/2026-12-19-rtx3090-strata-e2e-managed/strata-rtx3090-e2e-defaults.diff"
git -C "$STRATA" apply "$PWD/layer-splice/native/strata-q4-prefix.patch"
git -C "$STRATA" apply "$PWD/layer-splice/native/strata-q4-prefill.patch"
git -C "$STRATA" apply "$PWD/layer-splice/native/strata-q4-parity.patch"
git -C "$STRATA" apply "$PWD/layer-splice/native/strata-q4-sm86-win-exact.patch"
git -C "$STRATA" apply "$PWD/layer-splice/native/strata-q4-prefix-int8.patch"
git -C "$STRATA" apply "$PWD/layer-splice/native/strata-q4-greedy-plain-step.patch"
git -C "$STRATA" apply "$PWD/layer-splice/native/strata-q4-qualia-gdn.patch"
cmake -S "$STRATA/engine/src/q4lite" -B "$STRATA/build" -DCMAKE_BUILD_TYPE=Release -DQ4LITE_BW_Q4=ON -DQ4LITE_CUDA_ARCH=86
cmake --build "$STRATA/build" --target q4lite_gpu q4lite_core strata_zstd_dec -j8
make -B -C layer-splice/native ls-worker-strata-q4 STRATA_SRC="$STRATA/engine" STRATA_Q4_BUILD="$STRATA/build"
(cd layer-splice/native/splice-core && zig build -Doptimize=ReleaseFast)
```

For A100 prefill experiments, build the worker with `splice install strata --cuda-arch 80`
and start it with `STRATA_Q4_GDN_QUALIA=1`. The port is off by default and only
selects SM80 FP32 GDN prefill calls of at least 64 tokens. It honors
`STRATA_Q4_NO_CHUNK` and does not replace decode or verification kernels.
The split reduction changes FP32 summation order; do not assume bit parity
with Strata's default prefill.

If you already applied the earlier patches, apply only the missing ones,
then rebuild the SDK and relink the worker. Without the plain-step patch, a
greedy request that opens with undrafted rounds can repeat its first tokens;
`LS_MANAGED_REFLEX=0` avoids that on an older build. Tree8 still drafts and verifies
multiple tokens. Exact mode now matches the serial GDN activation and
shared-expert reduction order. Leave `STRATA_BW_Q4_WIN_TC_EXACT` unset:
forcing tensor-core verification can change greedy tokens on the 3090.
This trades some verification throughput for parity.

The SM86 exact-window patch reclaims most of that throughput: exact verify
windows take the grouped MoE kernels (each expert slab read once per tile,
bit-identical to the per-pair kernels — `q4_win_grouped_test` proves 0 ULP
at N = 1..64 on an RTX 3090) instead of re-decoding every expert per token
pair, and re-enable the Wide-32/64 linear-suffix verify path that exact mode
had collateral-disabled (all its ops are the same per-row kernels at any N).
The tensor-core expert path stays off in exact windows — it is lossy off
Blackwell.

Keep the PLE GGUF, DFlash2 pack and `tokenizer.json` beside the model.
The 3090 build uses the optimized cold prefill path by default. It keeps FP16 KV
and the 4,096-token chunk size. Set `STRATA_SELECT_TC_V2=0` to use the original
TF32 scorer without changing the attention kernel.
The HTTP endpoint and worker default to 262,144 tokens. Use `--n-ctx` to change both.
Send the full conversation on each turn. For greedy requests the worker
keeps up to 16 prefix snapshots per tier. At startup it budgets half the
free VRAM for GPU snapshots. Larger snapshots go to pinned host RAM.
On Linux the host budget is half of `MemAvailable` in `/proc/meminfo`,
which accounts for reclaimable page cache. If that field is unavailable,
the worker uses half the free RAM reported by `sysinfo()` (`freeram` in
`mem_unit` units). If neither reading is available, the budget is 16 GiB.
Each tier evicts its least recently used snapshots first. If a snapshot
fits neither tier, the worker recomputes the prompt. A hit requires matching token
IDs. To isolate branches, send `session`,
`root_prefix` (token count) and `root_epoch`. Change the epoch to start a new
root. A worker restart clears the cache.

At positive temperature, the door samples the first token. A compatible
DFlash2 worker uses rejection sampling for subsequent tokens, with the
same temperature and `top_p`. Older workers return target logits each step.
A seed replays draws on the same path. It does not match seeds across paths.

The managed chat endpoint accepts OpenAI `tools`. Keep the returned assistant
message, including `tool_calls`, in the next request and append a `role: "tool"`
message with the matching `tool_call_id`. Function arguments are a JSON string;
the client, not the server, decides whether to execute the call. Read the answer
from `content` and thinking output from `reasoning_content` (the same fields on
SSE `delta`). To disable thinking, send `chat_template_kwargs: {"enable_thinking":
false}` or `reasoning_effort: "none"`. The Qwen4 template renders the reasoning
effort into the leading system turn, so the effort lands at token 9 of the
prompt: changing `reasoning_effort` mid-session on a warm root invalidates the
whole retained radix KV prefix. The prefix router warns, drops the session's
warm leases so the next admission is a cold re-fill, and pins the new effort.

For images, configure a separate, already-running **local GPU vision server**:

```sh
splice up Qwen4-35B-A3B-Compact.strata --strata-vision-url http://127.0.0.1:18100
```

The server must implement `/v1/chat/completions`, accept the model ID returned
by `splice up`, and handle the image formats you send. A conversation containing
an image is sent there intact, including tools and history. This is a handoff,
not speculative acceleration of vision. Without the handoff, image requests
fail rather than run as text. Text-only conversations still use the managed
worker. On an isolated instance, check both paths with
`STRATA_CHAT_PORT=18092 python -m pytest -q layer-splice/tests/test_strata_chat_live.py`.

## What a host runs

Install `splice` with `pip install -e ./composer` and Zig 0.17.1 for a local
build. With a wheel or pipx, put `splice-engine-door` on PATH first. Build
before enabling a read-only service.

```
splice install     # discover + measure + render + install & start the platform service
```

or to run the door in the foreground without a service:

```
splice up          # discover + measure + render, then serve the door
```

If `splice up` finds no loaded model, `splice engines install` selects an
installer for the detected hardware. Start the engine with your model and
retry `splice up`. The first foreground probe uses 32, 64 and 128 prompt
tokens with eight decode tokens. Use `--rediscover` to refresh measurements.

`up`/`install` share the same prepare: engines and links are probed,
costs measured on first run and carried across snapshots after (a re-run
is cheap), and `route.json`/`plan.json` land under
`~/.local/state/splice/`. `install` picks the platform (systemd user
units on Linux, launchd agents on macOS, unprivileged Task Scheduler
entries on Windows), copies the files into place and
enables the door plus the readiness watchdog. `--dry-run` on either
command stops after the render report; `--no-bench` never measures
(unmeasured engines are reported, not guessed); `--endpoints`/`--peers`
bound what gets probed.

The longhand equivalent:

```
splice discover --bench            # probe engines + links, measure costs -> ~/.local/state/splice/topology.json
splice render                      # snapshot -> ~/.local/state/splice/{route.json,plan.json,parity/}
systemctl --user enable --now splice-frontdoor.service
systemctl --user enable --now splice-frontdoor-healthcheck.timer
```

- **Front door**: `splice-frontdoor.service` runs
  `splice serve $STATE/route.json --bind 127.0.0.1 --port 18092`
  with `Restart=on-failure`, a 300 s / 5-restart burst limit, and
  `NoNewPrivileges`/`ProtectSystem=strict`/`ProtectHome=read-only`
  hardening (state dir carved out writable via `ReadWritePaths`).
- **Healthcheck**: `/health` is a liveness ping.
  `GET /v1/splice/ready` returns 200 when a model ID is configured, 503
  otherwise. It is not a live upstream probe. `splice doctor` also asks
  `GET /v1/splice/engines`, which probes each served engine's `/v1/models`,
  and exits 1 when none answers. `splice-frontdoor-healthcheck.timer`
  probes `/v1/splice/ready` every 60 s; three consecutive failures restart the door via
  `splice-frontdoor-restart.service` (`try-restart`: a deliberately
  stopped door stays stopped — an active eval is never hijacked).
- **Discovery refresh** (`splice-discover.timer`): OPTIONAL, off by
  default. Re-probes engines/links and re-renders the route file. The
  running door only reads config at startup, so a refresh is invisible
  to it; the new topology lands on the next restart. Do not enable on a
  host mid-eval — the render rewrites route.json under the service.
- **`splice doctor --url …`** is the same readiness check by hand (exit
  1 when not ready) — useful in scripts and pre-flight.
- **Windows**: no services manager is needed. `install` registers two
  unprivileged tasks (`/RL LIMITED`, no elevation): `NeuralSpliceFrontdoor`
  runs `splice-frontdoor.cmd` at logon (`/SC ONLOGON`), and
  `NeuralSpliceWatchdog` runs `splice-healthcheck.ps1` every minute
  (`/SC MINUTE /MO 1`) and restarts the frontdoor task after three
  failed readiness probes. Both scripts live under
  `%USERPROFILE%\.local\share\splice\deploy\`; delete the tasks with
  `schtasks /Delete /TN <name>` to uninstall. The bundled
  `splice-windows-smoke.ps1` verifies this exact registration shape
  before you install.

## Files

| File | Role |
|---|---|
| `composer/src/hccomposer/deploy/splice-frontdoor.service` | the door, hardened, auto-restart |
| `composer/src/hccomposer/deploy/splice-frontdoor-healthcheck.{service,timer}` | readiness probe every 60 s |
| `composer/src/hccomposer/deploy/splice-frontdoor-restart.service` | restart on probe failure |
| `composer/src/hccomposer/deploy/splice-discover.{service,timer}` | optional periodic topology refresh |
| `composer/src/hccomposer/deploy/splice-healthcheck.sh` | the probe itself (also standalone; the launchd watchdog runs it too) |
| `deploy/litellm.splice.yaml` | LiteLLM model_list entries |
| `composer/src/hccomposer/deploy/local.splice.frontdoor.plist` | the door under launchd: RunAtLoad + KeepAlive on crash, logs to the state dir |
| `composer/src/hccomposer/deploy/local.splice.watchdog.plist` | 60 s readiness probe; `launchctl kickstart -k` on failure |
| `composer/src/hccomposer/deploy/splice-healthcheck.ps1` | the Windows readiness probe; restarts the frontdoor Scheduled Task after three failures |
| `packaging/windows/splice-windows-smoke.ps1` | release-payload self-check: hashes, PE headers, LIMITED task registration (shipped inside the zip) |
| `tools/dogfood.py` | dogfooding harness: agent-shaped traffic vs the strongest single baseline, receipts speedup + parity |

`splice install` does the copying and enabling by platform — it finds the
templates inside the installed package (`hccomposer/deploy/`), so it works
from a bare `pip install`; `--deploy` points at another template dir. By hand
on Linux: copy `composer/src/hccomposer/deploy/*.service`/`*.timer` to
`~/.config/systemd/user/`, the script to `~/.local/share/splice/deploy/`,
`systemctl --user daemon-reload`. On macOS: copy
`composer/src/hccomposer/deploy/local.splice.*.plist` to `~/Library/LaunchAgents/`,
the script to `~/.local/share/splice/deploy/`, `launchctl bootstrap gui/$(id -u)`
each plist. `splice` must be on `~/.local/bin` (pipx/`pip install
--user` of the `composer/` package installs it there); the launchd jobs
also check `/opt/homebrew/bin` and `/usr/local/bin`.

## What `splice render` does and does not do

`splice render` reads the stored snapshot and writes:

- `plan.json` — one `single:<engine>` mode per **healthy, measured**
  engine, plus whatever hand-authored modes `--modes FILE` merges
  (xkv/specfabric modes keep their parity identity requirements; the
  ledger decides whether they run).
- `route.json` — every probed engine as an endpoint (down engines stay
  listed so the failover surface survives), `specfabric_executor` when
  `--specfabric-executor` is passed.

It does **not** guess: a healthy-but-unmeasured engine is reported as
skipped and gets no mode (run `splice discover --bench`), and it exits
1 when no mode survives — the unit would otherwise start a door that
can only ever answer 503.

## LiteLLM

In `deploy/litellm.splice.yaml`, replace `openai/splice` with `openai/<served-id>`
using an ID from `/v1/models`. Keep `api_base: http://127.0.0.1:18092/v1`.
The door forwards the caller's Authorization header to the selected engine.

## OpenAI clients

Point a client that normally uses `llama-server` at the door:

```
base_url: http://<splice-host>:18092/v1
model:    <served-id>     # exact ID printed by splice up
```

The door is loopback-bound by default; when the client runs on another
host, put LiteLLM in front (`litellm.splice.yaml`) rather than
re-binding the door — one authenticated hop instead of a raw LAN port.

## Readiness plan / rollout

1. Render + start on one host; `splice doctor` green.
2. `curl http://127.0.0.1:18092/v1/splice/ready` returns `ready: true`;
   `/v1/models` lists the configured IDs.
3. LiteLLM picks up the config; `litellm --test splice` returns a real
   completion.
4. Client repointed; one chat round-trip.
5. Enable the healthcheck timer last — after the first green probe —
   so a bootstrap hiccup does not look like a crash loop.

Do not enable `splice-discover.timer` during a benchmark: refreshing
the snapshot is read-only, but the render rewrites the files the door
started on.

## Planner benchmarks

The following harness targets the planner API, not the model-ID-only native
door started by `splice up`. It requires AUTO, mode labels and `/v1/splice/status`:

```
python tools/dogfood.py --door http://127.0.0.1:18092 --repeats 3
```

Each workload item runs once through `model: "splice"` (AUTO; a
specfabric leg carries the token-level parity check) and once through
the planner's strongest runnable `single:*` baseline. The receipt under
`receipts/` records per-request decode tok/s both ways, the speedup
(geomean + median), any composer fallback, and the parity verdict —
token-level when the mode ran specfabric, text equality otherwise. Exit
1 on any corruption, 2 when the door is unreachable or not ready. A
`--prompts` jsonl of `{"prompt"|"messages", "max_tokens"}` swaps in real
capture; `--baseline` pins the comparison mode.

For traffic volume, point an OpenAI client (or LiteLLM via `deploy/litellm.splice.yaml`) at the door and let it run;
`/v1/splice/status` shows the route each request took and every
quarantine/fallback the router logged.

## Engine surface notes (first dogfooding pass, 2026-12-11)

- **llama.cpp (`llama-server`)**: full surface — `/tokenize`, `/v1/completions`, `logprobs`, `n_probs`. Speculative legs and the parity gate's token-ids path need these.
- **Ollama**: OpenAI-compatible chat/completions but no `/tokenize` and no llama.cpp extras. The planner falls back to a `max(1, chars/4)` prompt-token estimate when no engine answers `/tokenize`, so Ollama-only fabrics route fine.
- **oMLX / MLX-only servers**: some builds serve only `/v1/chat/completions` — `/v1/completions` 404s, so the bench marks them unmeasured and they get no mode. They are discovered and reported as skipped; run chat-shaped traffic or pin them a hand-authored mode once a completions shim exists.
- The native door returns 502 if the selected engine cannot be reached. It does not substitute another model.
