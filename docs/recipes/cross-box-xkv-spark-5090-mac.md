# Recipe: cross-box xkv bridge and splice slot-relay for a DGX Spark, RTX 5090, and Mac mini fleet

This recipe runs NeuralSplice across three boxes on one LAN: a DGX Spark
(GB10) and an RTX 5090 as CUDA prefill hosts, and a Mac mini as the MLX
decode host. Prefill runs on the CUDA boxes and decodes on the Mac; the
router in front of the fleet only routes requests that pass the parity
gate, and everything else forwards. I wrote the commands below from the
code in this repository, so I can check each flag against its parser.

## What I am claiming, and what I am not

- **Live xkv.service pairs.** The decode service in `xkv-bridge` (`python
  -m xkv.service`) runs today for llama.cpp-to-llama.cpp dense handoffs
  and for llama.cpp-to-MLX dense and hybrid handoffs, including q8_0 KV.
  The hybrid q8_0 row is measured: Qwen3.5-9B, 16,383 tokens, GB10 CUDA
  prefill to MLX decode on a 16-inch M1 Max over 2.5GbE, 6.77 s to
  first token against 223.95 s for the Mac's own prefill, all 27 runs
  decoding the same 32 tokens (see `xkv-bridge/README.md` and
  `docs/xkv-bridge-long-context.md`). I do not claim a DGX Spark to
  Mac mini run of my own here.
- **Non-xkv pairs.** vLLM is layout-tested: its paged-cache KV layout is
  checked against vLLM's own view and slot arithmetic in torch for f16,
  bf16, and fp8; no vLLM process ran end to end in those checks.
  TensorFold has live capability discovery and speculation delegation
  through `hccomposer`, with no xkv KV handoff. SGLang is OECP-1 L2: a
  state export and import round trip against its own reference. None of
  these three has a live `xkv.service` pair in this repository. The
  matrix below keeps the xkv handoff pairs apart from the others.

## Engine matrix

| Group | Pair | Status | What is verified |
|---|---|---|---|
| Live xkv.service | llama.cpp to llama.cpp, dense | Live | Loopback and two-host receipts in `xkv-bridge/receipts/`; the decode service runs both directions |
| Live xkv.service | llama.cpp to MLX, dense | Live | Milestone 1: both directions keep greedy parity for f32, f16, and q8_0 llama.cpp caches |
| Live xkv.service | llama.cpp to MLX, hybrid | Live | Qwen3.5-9B gated delta-net state travels in `STATE` frames beside the KV; 16,383 tokens, q8_0 KV, 27 of 27 runs match the local control |
| Live xkv.service | llama.cpp to MLX, hybrid q8_0 | Live | Same hybrid row, q8_0 KV: 6.77 s decode-node ready against 223.95 s own prefill |
| Layout-tested | vLLM | Layout-tested | Paged-cache adapter checked against vLLM's own view and slot arithmetic in torch for f16, bf16, and fp8; no vLLM process ran |
| Discovery/delegation | TensorFold | Live discovery | Live discovery and speculation delegation through the capability probe; no xkv KV handoff runs through it |
| OECP-1 L2 | SGLang | OECP-1 L2 | Layer-range split with bitwise-equal hidden records; state export and import round trip against its own reference |

Only the first four rows can carry an xkv handoff today. A vLLM, TensorFold,
or SGLang endpoint still serves requests behind the front door; it just
does not take part in a split.

## 1. Build the matched GGUF on the prefill host

I build one GGUF per model with `tools/matched_gguf.py` so the prefill and
decode weights are the same effective model. `make` converts an HF
directory through llama.cpp's converter, and `check` dequantizes the
GGUF and compares every tensor with the HF safetensors; a worst error of
0.0 means the weights are the same model. `make` needs torch and gguf-py,
so I run it in an environment that has both, with
`PYTHONPATH=<llama.cpp>/gguf-py`.

```sh
# on the DGX Spark (GB10) or the RTX 5090 host
python xkv-bridge/tools/matched_gguf.py make HF_DIR /path/to/llama.cpp OUT.gguf bf16
python xkv-bridge/tools/matched_gguf.py check HF_DIR OUT.gguf
```

I keep the same file on both CUDA hosts and serve the MLX checkpoint of
the same model on the Mac mini. A prefill GGUF and a decode checkpoint at
different quantizations are different effective weights, so I do not mix
them on a parity-gated route.

## 2. Build the xkv llama tool

The prefill node needs the `xkv_llama_tool` binary built from
`xkv-bridge/tools/xkv_llama_tool.cpp` against the same llama.cpp checkout
I used for `matched_gguf.py`. I build it once per prefill host and keep
the binary beside the GGUF it serves.

```sh
# on each prefill host, with the llama.cpp checkout you built the GGUF with
# (follow the build instructions in xkv-bridge/SPEC.md)
```

## 3. Start the prefill node (DGX Spark and RTX 5090)

I bind the prefill node to the host's numeric LAN address, not loopback,
and allow only the decode host. `KV_TYPE` is `f16` by default; `q8_0`
sends llama.cpp's Q8_0 blocks unchanged.

```sh
# on the DGX Spark (GB10), PREFILL_IP is this host's LAN address and
# DECODE_IP is the Mac mini's LAN address
python xkv-bridge/tools/xkv_disagg.py prefill-node ./xkv_llama_tool MODEL.gguf config.json 47620 --bind PREFILL_IP --allow DECODE_IP

# same on the RTX 5090 host, on a second port
python xkv-bridge/tools/xkv_disagg.py prefill-node ./xkv_llama_tool MODEL.gguf config.json 47621 q8_0 --bind PREFILL_IP --allow DECODE_IP
```

I check that the prefill node answers from the Mac before wiring it into
the route file. I stop prefill nodes locally; there is no network
shutdown command.

## 4. Start the decode service (Mac mini)

The decode service holds one decode engine and serves one request at a
time. `--allow` gates inbound HTTP clients that may call `/v1/decode`
(the front host's `ROUTER_IP` or a test `CLIENT_IP`); it does not
authorize prefill endpoints. I pin every permitted prefill destination
with `--allow-prefill`, bind to the Mac's numeric LAN address, and pass
`--offload-proof PROOF.json` because the service always requires
admission: a remote request without an admitting exact-pair record
returns 409 `unverified pair`. For MLX, the last positional argument is
the local prefill chunk size in tokens.

```sh
# on the Mac mini, PREFILL_IP is one of the CUDA hosts, DECODE_IP is this host,
# and CLIENT_IP is the router front host or another client allowed to call /v1/decode
python -m xkv.service 47630 mlx MODEL_DIR float16 512 \
  --bind DECODE_IP \
  --allow CLIENT_IP \
  --offload-proof /path/to/offload-proof.json \
  --allow-prefill PREFILL_IP:47620 \
  --allow-prefill PREFILL_IP:47621
```

`offload-proof.json` is the exact-pair record checked by
`xkv-bridge/xkv/admit.py`; it must carry both model ids and weight content
hashes, the exact verification flags, and live-client timings that beat
both endpoints. The `_pair()` fixture in
`xkv-bridge/tests/unit/test_service.py` lists every required field.

For a llama.cpp decode on a CUDA host instead, I run the same service
with the `llama` kind:

```sh
python -m xkv.service 47630 llama ./xkv_llama_tool MODEL.gguf \
  --bind DECODE_IP \
  --allow CLIENT_IP \
  --offload-proof /path/to/offload-proof.json \
  --allow-prefill PREFILL_IP:47620
```

I keep the shared prefix on disk instead of in memory when the prefix
grows past RAM, with `--prefix-spill DIR`. The spill file is an unnamed
`O_DIRECT` file in `DIR`, so `DIR` must be a local directory on the
decode host, not a network mount.

```sh
python -m xkv.service 47630 mlx MODEL_DIR float16 512 \
  --bind DECODE_IP --allow CLIENT_IP \
  --offload-proof /path/to/offload-proof.json \
  --allow-prefill PREFILL_IP:47620 --allow-prefill PREFILL_IP:47621 \
  --prefix-spill /path/to/prefix-spill
```

## 5. Verify one handoff

I post token IDs directly to the decode service. With `prefill` set, the
prefill node computes the KV and the first token and streams the KV
over XKV; with `null`, the service prefills the prompt itself.

```sh
# from an allowed client host (CLIENT_IP), not any host on the LAN
curl -X POST http://DECODE_IP:47630/v1/decode \
  -H 'Content-Type: application/json' \
  -d '{"prompt": [1, 2, 3], "n_gen": 24, "prefill": "PREFILL_IP:47620", "queue_s": 0, "overlap_s": 0}'
```

Remote requests require finite, non-negative numeric `queue_s` and `overlap_s`
fields for live admission; use `0` when the client has no queue or overlap
to report. The service validates both fields before adding its own wait
since arrival to `queue_s` and checking the proof.

The reply carries `path`, `engine`, `model`, `tokens`, `margins`,
`kv_bytes`, and `timings`. I compare the tokens against a local run on
the decode host before I trust the route: a first difference at a
verified near-tie is a greedy tie flip, not a transport error, and the
`timings` block reports it.

## 6. Splice slot-relay for containerized multi-box fleets

A split that hands a `llama-server` slot file from a prefill host to a
router on another host goes through `splice slot-relay`, not through
xkv. The relay serves the server's `--slot-save-path` directory: a
request that renames a slot file sends it once, and a request that finds
it gone gets a 404. Slot files hold prompt-derived state, so the relay
answers only loopback peers and the addresses I allow, and a relay
bound to a non-loopback address refuses to start without an allowed
peer.

```sh
# on the prefill host, beside the llama-server that writes the slots
splice slot-relay /path/to/slot-save-dir --bind PREFILL_IP --allow ROUTER_IP --port 18091

# same, loopback only, when the router shares the host
splice slot-relay /path/to/slot-save-dir
```

In the route file, the decode endpoint names `slot_dir` and the relay
URL, and the prefill endpoint names the same `slot_dir`; the router
copies the slot file into the decode host's slot directory before the
fallback starts. I keep the relay allow list to the router's address
only, and I stop the relay when the fleet stops.

## 7. Route through the front door

`xkv.service` and the xkv prefill node do not serve `GET /v1/models`, so
`splice discover` and `splice up` cannot discover them directly: both
probe OpenAI-compatible engine endpoints. Start `splice probe-serve` on
every host listed in `--peers` (a non-loopback bind needs `--allow`),
then point discovery and `up` at the OpenAI-compatible engine endpoints
on the fleet. A cross-engine xkv route is added through a hand-authored
`--engines` entry (`"xkv": true` on the decode service and
`"prefill_node": "PREFILL_IP:47620"` on the prefill endpoint) plus its
`--modes` entry and `offload_proof`; discovery alone does not synthesize
that split.

```sh
# on the prefill and decode hosts; FRONT_IP is the host running discover/up
splice probe-serve --bind PREFILL_IP --allow FRONT_IP
splice probe-serve --bind DECODE_IP --allow FRONT_IP

# on the front host: OpenAI-compatible endpoints, not xkv.service
splice discover \
  --endpoints http://PREFILL_IP:8080@llamacpp,http://DECODE_IP:8080@llamacpp \
  --peers DECODE_IP,PREFILL_IP
splice up --endpoints http://PREFILL_IP:8080@llamacpp,http://DECODE_IP:8080@llamacpp
```

The door listens on `http://<front>:18092/v1`. I check
`curl http://<front>:18092/v1/splice/stats` before I call a route
accelerated: a proxy route shows `spec_decode_active:false`, and an xkv
route only engages on a route that passed the parity gate.

## Safety notes

- I bind every cross-box listener to a numeric LAN address and allow
  only the named peers. Loopback stays the default for anything that
  does not need a LAN address.
- I do not mix quantizations across a parity-gated route. `matched_gguf.py
  check` is the gate I use before a route goes live.
- I keep one model ID per engine. Serving the same model from two
  engines makes the door pin the route, so I use distinct model IDs
  when I want both reachable.
- I measure the link before I trust it. `splice probe-link` and the
  `timings` block tell me whether the handoff is faster than the decode
  host's own prefill; the planner routes to a single engine when that
  is faster.

## Receipts

- [Milestone 1 llama to MLX parity](../../xkv-bridge/receipts/2026-12-07-smollm2-llama-mlx/)
- [Hybrid Qwen3.5-9B, GB10 to M1 Max](../../xkv-bridge/receipts/2026-12-09-gb10-m1-max-qwen35-9b-hybrid/)
- [Matched precision](../../xkv-bridge/receipts/2026-12-12-xkv-matched-precision/README.md)
- [Two-host Qwen3-32B](../../xkv-bridge/receipts/2026-12-13-public-32b-vulkan.json)
- [Long context and prefix residency](../xkv-bridge-long-context.md)
