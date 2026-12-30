# NeuralSplice composer

The `neuralsplice` distribution provides `splice` and its `neuralsplice`
alias. Existing scripts can still call `hc-composer`.

Picks how to run one request across several machines: a single engine, SpecFabric (draft on one host, verify
on another) or XKV-Bridge (prefill on one host, decode on another). It measures the hosts and the links, models
each mode's cost, and lets a split mode run only after it produced the same tokens as its single-engine
reference. Python 3.11+, standard library only.

```
PYTHONPATH=src python3 -m hccomposer.cli <command>
```

| command | result |
|---|---|
| `probe-host` | GPUs and NPUs as JSON: vendor, driver and version, dedicated memory, unified memory, bus, PCI id |
| `devices` | What llama.cpp can run on here, one entry per backend and GPU: free memory, PCIe link, eGPU or not |
| `auto-plan MODEL.gguf` | measures the model on each of those devices and plans prefill and decode across them ([below](#automatic-plan)) |
| `probe-serve --bind LOCAL_IP --allow PEER_IP` | answers link probes; loopback only by default |
| `probe-link HOST` | RTT min/p50/p99 and goodput in both directions to a peer running `probe-serve`, with the route's interface, speed and link class |
| `bench URL MODEL --name N [--kv-file F]` | fits prefill (quadratic in prompt length) and decode (linear in context) from an OpenAI-compatible endpoint; every request starts with a fresh tag so no prefix cache applies. Decode comes from llama.cpp's own generation timings when the server reports them (`decode_clock: server`), otherwise from two requests' wall clocks (`client`), which carries their prefill noise. `--kv-file` also times the engine's KV export and import through llama.cpp slot save and restore of a `--kv-tokens` prompt; the server needs `--slot-save-path` and must serve only this bench. A failed or refused slot action records `kv_error` beside the curve |
| `plan PLAN.json [--ledger DIR] [--prompt N]` | the winning mode per prompt-length segment, with exact boundaries; a split mode counts only when its latest parity receipt passed (`--assume-active` ignores the ledger) |
| `parity ...` | runs the same-tokens-first gate between a reference and a candidate endpoint and records the receipt in the ledger; exits 1 when it fails |
| `route ROUTE.json [--bind H] [--port P]` | serves OpenAI `/v1/completions` and runs each request in the mode the plan picks for its prompt length and `max_tokens`; a mode label as `model` forces that mode. `/v1/chat/completions` skips the plan and forwards to the engine that serves `model`; with `"stream": true` it relays that engine's events unchanged as they arrive |
| `serve ROUTE.json` | starts the OpenAI port from a saved route. A plain engine-only route runs the native `splice-engine-door`: `/v1/models`, `/v1/completions`, `/v1/chat/completions` (streaming included) and `/v1/splice/ready`, routed by model ID, with no planner. A route with a stateful key (`slot_dir`, `relay`, `xkv`, `prefill_node`, `prefix_tokens`, `offload_proof`) or `"specfabric_executor": true` runs the Router, the same surface as `route`. `--spec-url` is refused |

## Plan file

```json
{
  "model": {"n_layers": 80, "n_heads": 64, "n_kv_heads": 8, "head_dim": 128, "kv_bytes_per_elem": 2},
  "engines": {
    "studio": {"prefill_s": [0.02, 2e-4, 1e-9], "decode_s": [0.03, 1e-7]},
    "prefiller": {"prefill_s": [0.02, 4e-5, 1e-9], "decode_s": [0.08, 1e-7]}
  },
  "links": {"lan": {"rtt_s": 0.00057, "Bps": 1.16e9}},
  "modes": [
    {"type": "single", "engine": "studio"},
    {"type": "xkv", "prefill": "prefiller", "decode": "studio", "link": "lan",
     "layer_pipelined": true, "handoff_s": 0.01, "identity": "identities/xkv-prefiller-studio.json"}
  ]
}
```

An `engines` or `links` entry is either inline numbers, as above, or the path of the JSON that `bench` or
`probe-link` printed, relative to the plan file; the plan then reads the receipt's `engine` or `link` object, so
measured numbers are never copied by hand. A split mode's `identity` file names what its parity receipt covers
(engine builds, model files, wire version); its fingerprint keys the ledger, so a changed identity needs a new
passing receipt before the mode can win again.

An `xkv` mode moves the prompt's KV state in three stages: export from the prefill engine, the link, and import
into the decode engine. An engine's `kv_export_Bps` and `kv_import_Bps` come from `bench --kv-file`, which
prefills slot 0 (`id_slot`) and saves and restores that slot. llama.cpp's slot replies carry counters, not
prompts, so the probe checks sizes only: a saved state of another size stops it before the restore, a reply
without counters records `kv_error` instead of rates, and another prompt of the same length would pass, which is
why the server must be dedicated to the bench. Slot save and restore include a host file copy,
so they understate the engine's own rates. A stage with no measured rate counts as free, and the estimate's
detail says so. llama.cpp exports a sequence only after its prefill ends, so set `layer_pipelined` to false for a
llama.cpp prefill engine.

A `specfabric` mode names `draft`, `target`, `link`, `acceptance` and `scoring`. Use `batched` when the target
scores every drafted token in one forward pass, and `sequential` when it can score only one token per pass, as
llama.cpp does over HTTP without prompt logprobs. With `sequential` scoring SpecFabric never beats the target
alone; spec-fabric's M2 run (08a0549) measured 0.18 times the target's own speed in that setup. Any other
`scoring` value is refused when the plan loads.

### Apple GPU crossover candidates

Add a top-level `apple_gpu` map to constrain **measured local engine variants** before costs or split parity are
compared. For example, keep an untagged fallback and declare two separately measured variants:

```json
"apple_gpu": {
  "nax-narrow": {"regime": "apple10+-narrow"},
  "nax-wide-resident": {"regime": "apple10+-wide", "wired_residency": true}
}
```

The keys must name engines in the same plan. Regimes are `apple7-8-static` (M1/M2 occupancy step-cliffs),
`apple9-dynamic` (M3/M4 register pressure competes with L1 and threadgroup SRAM), `apple10+-narrow`
(10–12-core M5/M6 occupancy tuning), and `apple10+-wide` (40–80-core M5/M6 dispatch and barrier tuning).
Apple10+ core count comes from the GPU inventory; a missing count or a part outside either band uses the
untagged fallback. `wired_residency: true` requires at least 36 GiB of reported unified RAM; it is a host
capacity gate, not a reservation. Each engine still needs its own measured costs and runtime support.

`splice plan` reports the classification and why candidates were excluded. `splice route` and `splice serve`
admit tagged engines only on loopback; remote endpoints need their own host-specific plans. A split can use
only admitted engines, and `--assume-active` skips only parity, not hardware admission. Keep engine and link
names declared for every mode, but only ship the cost and identity receipts used by modes eligible on that
host. A missing receipt for an eligible mode is still an error.

## Automatic plan

`auto-plan MODEL.gguf --plan-out plan.json` writes a plan file without a hand-kept list of GPUs:

1. It takes the devices from `splice devices`.
2. On each one with room for the model and `--context` tokens, it runs `llama-bench`: three prompt lengths, and
   writing at two depths. This loads the model twice on each device, so run it on an idle machine.
3. It compares every device alone with every pair, where one GPU reads the prompt, the KV state crosses the bus and
   the other GPU writes. A pair must be at least 1.1 times as fast as the best single device at some prompt length.

`serve_now` is the best single device by prompt length. `after_parity` is the plan with the splits. The splits in the
file have no `identity`, so they stay gated until you add one and its [parity receipt](#parity-gate) passes.

`left_out` gives a reason for each device and pair that is not in the plan. Common ones:

- **The bus rate is not known.** The OS does not report one for a GPU behind USB4 or Thunderbolt. Measure the copy
  rate and pass `--bus-bps Vulkan1=2.5e9`.
- **Two entries may be one GPU.** CUDA and Vulkan can both list a card, and with two identical cards the names do not
  say which is which.

Two numbers in a split are not measured on your machine, so check a planned split with `bench` before you rely on it:

- A bus rate from the OS is the line rate. Real copies are slower.
- One handoff counts as 0.2 s besides the bytes. That is the figure measured here for an engine saving and restoring
  its state through the door, not for two servers. Pass `--handoff-s` if you measured yours.

Prompts past `measured_to_tokens` are extrapolated.

## Parity gate

Each prompt runs at least twice on both engines. The gate fails when either engine is not deterministic, when
the candidate's tokens differ from the reference's (the receipt names the first differing token), or when a
logprob differs by more than `--max-logprob-delta`. Receipts are stored under the sha256 of their bytes, so an
edited receipt is detected and ignored.

## Router

```json
{
  "plan": "plan-local.json",
  "ledger": "ledger",
  "engines": {
    "b60": {"url": "http://127.0.0.1:18081", "model": "qwen3-4b", "slot_dir": "/dev/shm/composer-slots"},
    "apple": {"url": "http://127.0.0.1:18082", "model": "qwen3-4b", "slot_dir": "/dev/shm/composer-slots"},
    "gb10": {
      "url": "http://192.0.2.10:18079", "model": "qwen3-4b",
      "relay": "http://192.0.2.10:18091", "roles": ["prefill"]
    }
  }
}
```

`plan` and `ledger` are relative to the route file, and every engine that the plan names needs a server entry.
`model` is the id that the router sends to that server. `roles` lists what an engine may do, `prefill` and
`decode` (default: both). A mode that needs a role its engine lacks never routes, so an engine with only `prefill`
serves only as the prefill half of a split. A request has one string `prompt` and `max_tokens` (default 16); the
router refuses `stream` and `n_predict` on `/v1/completions`. `GET /v1/models` lists `composer` and every mode label.

A chat stream holds its engine until it ends or the client disconnects. An engine that fails before its first event
is an HTTP error; one that breaks off later ends the stream with an `error` event and no `[DONE]`. Usage comes only
when the request sets `"stream_options": {"include_usage": true}`.

For each request, the router probes each server's `/v1/models` (or `/v1/health` for XKV), counts the prompt's tokens with `/tokenize` (on a
forced mode's own engine first, then on the next healthy engine when one cannot answer), and removes the modes
that have an unhealthy or quarantined engine or no executor. A split mode wins only while its latest parity
receipt passed. The router reads the ledger on each request, so a new receipt takes effect at once. To open a
split, run `parity` with a server of the decode engine as `--reference`, the router as `--candidate` and the
split's label as `--candidate-model`.

The ledger keeps the latest receipt of every fingerprint, pass or fail, by the receipt's own `created_at`. Superseded
receipts are deleted after 30 days, or oldest first once the ledger passes 256 MiB.

A split runs as a slot handoff. The prefill server prefills slot 0 with one output token and
saves the slot to a file in `slot_dir`. The router checks the file's size against the save reply. The decode
server restores the file and generates from the restored prompt cache (`id_slot` 0, `cache_prompt`). Then the
router deletes the file and erases the decode server's slot 0, so no later request reuses KV state that another
engine computed.

A greedy request (`temperature` 0) keeps the prefill server's first token, and the decode server resumes after it.
Asked for the bare prompt, llama-server would recompute the last prompt token in a batch of its own. That rounds
differently from the prompt's batch, so even two identical servers could diverge from one. A recurrent model cannot
drop a single token at all, so there the split failed. A greedy request with a field that carries state between
tokens (`stop`, a grammar, a penalty), and any sampled request, still sends the bare prompt and has those limits. A
one-token answer is the prefill server's token, so a parity run with `--max-new-tokens 1` does not test the decode
server.

Start both servers of a sliding-window model (Gemma 3) with `--swa-full`, on llama.cpp b13791 or newer. Without
`--swa-full`, llama-server goes back to an earlier checkpoint when the prompt fits in the window, so the router
refuses the split and one engine answers. b13001 also skipped cells behind the window when it saved a slot, even
with `--swa-full`: the rest restored at new indices, and its CPU attention splits a one-token f16 sum by index, so
1 of 4 prompts longer than the 512-token window differed. b13791 keeps every cell in a full-size SWA cache, so
those cells restore at the same indices. Greedy relay decode then matches the decode server, including f16 KV past
the window. CI pins that build and requires the match for every family.

The split counts only when the decode server reports that it reused the restored slot, all but at most one token of
what it was sent (`timings.cache_n`): a decode server that recomputed the
prompt would pass parity without testing the handoff. When the erase fails or takes longer than 5 s, the router
quarantines the decode engine: no mode uses it until a later erase succeeds. The router retries that erase in the
background, one retry at a time, when a request finds the engine healthy, so a stuck engine never delays a request
for another engine.

`slot_dir` is the decode server's `--slot-save-path` as the router's host sees it. When the prefill server saves
to the same directory, the file does not move. When the prefill server runs on another host, give it a `relay`:
`splice slot-relay SLOT_DIR --bind 0.0.0.0 --allow ROUTER_ADDRESS --port 18091` on that host, with its
server's `--slot-save-path` as `SLOT_DIR` and the router host's address as `ROUTER_ADDRESS`. The router then
downloads the file from the relay into `slot_dir` (stage `transfer`) and refuses a file that is longer or shorter
than the slot the prefill server saved; it stops writing one byte past that size. The relay serves only the router's
slot files (`composer-<32 hex digits>.bin`), sends each file once (of two requests for one file, the one that
deletes it sends it; the other gets 404), and deletes router files older than 10 minutes. Slot files hold
prompt-derived state, so the relay binds to loopback unless told otherwise, answers only loopback and the `--allow`
addresses (403 for any other peer), and refuses to start on another address without an `--allow`. A split whose
engines share no `slot_dir` and have no relay never routes. SpecFabric modes route only when the route file sets
`"specfabric_executor": true` — that declares a spec-fabric front door (spec-fabric `front_door.py`) runs them;
without it they stay gated as "no executor". The reply lists each mode that cannot route under `unavailable`,
with the reason.

A request with `"decide_only": true` reports the decision without running any engine: the chosen mode label,
whether it was forced, the prompt token count, the estimate, the gated and unavailable lists, and the endpoint
URLs the chosen mode needs (`specfabric` decisions also name the draft and target engine). The front door uses
this to ask the planner where a request belongs, then executes `specfabric:` modes itself and proxies the rest
back to the router.

When a planned split fails, the router probes health again and runs the request on the best healthy single
engine, and `composer.fallback` names the error. A forced mode that fails, and a single engine that fails, return
502 without a retry, so a parity run through the router measures the split itself.

Each reply carries `composer`: the mode used and the planned mode, the planner's estimate, `routing_s` (health,
tokenize and plan), `elapsed_s`, seconds per stage, and for a split `kv_tokens`, `kv_bytes` and
`kv_reused_tokens`, the prompt tokens that the decode server took from the restored cache (llama.cpp's
`timings.cache_n`). The servers must serve only the router: the router holds each engine's lock for the whole
request and checks slot sizes, not prompts.

## NeuralSplice front door

**No command starts this door today.** `splice serve` runs the engine door or the Router (see the
command table): `model` "splice"/"auto", `/v1/splice/status`, `/v1/splice/plan` and `--spec-url` are
not served. What follows describes `splice_server.py`, which only its tests load.

`splice serve ROUTE.json` puts one drop-in OpenAI port in front of the whole fabric. `model`
"splice", "composer" or "auto" runs the same decision the `route` service makes — short prompts land on the
best single engine, long prompts cross over to the live xkv handoff, and specfabric modes run when an
executor is configured. A mode label forces that mode. Single and xkv executions reuse `Router.complete`
with parity gating. For the canonical wire, add `prefill_node: "host:port"` to the tokenizer endpoint
and `xkv: true` to the `xkv.service` decode endpoint. The router checks `/v1/health` and sends IDs to
`/v1/decode`; the paired single baseline omits the remote prefill. Other splits use the slot path.
Set `"prefix_tokens": 512` alongside `prefill_node` to negotiate reuse of up to the first
512 tokens with a supporting node. `xkv_prefix_hit` reports whether those KV bytes were
omitted from the wire. The prefill engine still computes the full prompt.

Specfabric modes run through a pluggable `SpecExecutor` seam (`splice_server.py`). `--spec-url` points the
door at a spec-fabric front-door service (spec-fabric `front_door.py`), which runs the SF1 speculative
session; configuring an executor ungates specfabric modes, exactly as `"specfabric_executor": true` in the
route file does. The spec door enforces its own engine allowlist: the draft/verify URLs the plan names must
appear in that service's `"engines"` config list (or pinned `spec` legs) or the legs are refused. `"parity":
true` in a request also runs the verify engine's single mode and compares token ids — same tokens first.

Introspection: `GET /v1/splice/status` reports engine health, quarantine, mode runnability and the active
parity fingerprints; `GET /v1/splice/plan?prompt_tokens=N&max_tokens=M` reports every mode's estimate and
what AUTO would pick.
