# xkv-bridge

A KV cache prefilled by one engine, decoded by another. XKV is a wire format for one sequence's KV cache, plus translators for each engine's layout, RoPE order, rotation, and quantization blocks. A fast prefill machine streams KV layer by layer to the machine that decodes.

Milestone 1 measures llama.cpp ↔ MLX on one model. Both directions keep greedy parity for f32, f16, and q8_0 llama.cpp caches (`receipts/2026-12-07-smollm2-llama-mlx/`). Each direction decodes the same 24 tokens as the receiving engine's own prefill.

Milestone 2 adds three things:

- **Lossless Q8_0 passthrough** on Qwen2.5-0.5B-Instruct (`receipts/2026-12-08-qwen25-q8_0-passthrough/`). llama.cpp's Q8_0 blocks become an MLX `QuantizedKVCache` with every value bit-identical, and convert back to the same state bytes. MLX decodes the f32 reference tokens from them. llama.cpp's own Q8_0 decode leaves that path at a near-tie token (logit margin 0.05 in f32).
- **A vLLM paged-cache adapter** (`xkv/engines/vllm_paged.py`), checked against vLLM's own view and slot arithmetic in torch for f16, bf16, and fp8.
- **A layer-pipelined TCP transport** (`xkv/transport.py`) with in-place receive (`receipts/2026-12-08-xkv-tcp-loopback/`). On loopback it moves 0.80 GiB/s, 0.70× the 10GbE wire ceiling, and pipelining matches the cost model within 2%.

Milestone 3 runs real engines on two machines (2026-12-08, disagg). A GB10 host prefills with llama.cpp CUDA and streams the KV over XKV across a 2.5GbE LAN to a 16-inch M1 Max that decodes with llama.cpp on its CPU. The remote path beats the Mac's own prefill at every length from 63 to 16,383 tokens: the first token arrives in 21 ms instead of 163 ms at 63 tokens, and the Mac's first own token is ready in 5.0 s instead of 140.7 s at 16,383. 18 of 27 runs decode the same 32 tokens as the local prefill; every mismatch is at a near-tie of at most 0.22 logits. A separate check (`receipts/2026-12-08-q8_0-cache-drift/`) shows that the large q8_0 KV error against MLX comes from llama.cpp's quantized forward pass, not from XKV's Hadamard un-rotation.

Milestone 4 serves decode per request over HTTP (`xkv/service.py`, 2026-12-08, mlx-service). The service runs MLX on a 16-inch M1 Max GPU; a request either names a prefill node, which prefills with llama.cpp CUDA on a GB10 host and streams the KV over XKV across the 2.5GbE LAN, or lets MLX prefill on the Mac. On Qwen3-4B-Instruct-2507 in f16, the remote path wins at every length from 62 to 16,382 tokens: MLX's first own token is ready in 1.1 s instead of 2.4 s at 1,022 tokens, and in 16.2 s instead of 72.3 s at 16,382. All 27 runs decode the same 32 tokens from llama.cpp's KV as from MLX's own prefill.

Milestone 5 takes CRC-32 off the socket path (`receipts/2026-12-08-xkv-crc-overlap/`). The sender computes frame CRCs on a thread pool while a separate thread writes finished frames, and the receiver checks chunk CRCs on a pool while the next chunks arrive. On loopback, XKV moves 4.42 GiB/s instead of 2.42 on a GB10 host and 2.67 GiB/s instead of 1.64 on a 16-inch M1 Max (Linux), medians of three runs. Both are now above the 10GbE TCP ceiling of 1.15 GiB/s.

Milestone 6 sends llama.cpp's `q8_0` KV cache blocks unchanged (2026-12-08, q8_0-kv). The decode service turns them into its float16 MLX cache on the GPU, exactly `d·q` rounded once. At 16,382 tokens the 2.5GbE stream carries 1.28 GB instead of 2.42 GB, and the decode node is ready in 10.99 s instead of 15.99 s with the f16 cache (71.16 s with its own prefill). The tokens match the Mac's own prefill at 1,022 and 4,094 tokens. At 16,382 tokens they leave it at token 11, because llama.cpp's prefill against a quantized cache drifts from the f16 one.

**Parity claims are precision-calibrated** (`receipts/2026-12-12-xkv-matched-precision/`). A prefill GGUF and a decode checkpoint at *different* quantizations are different effective weights: no margin bound follows. Recorded disagreements include 0.8290, 1.5108 and 1.9388 logits. `tools/matched_gguf.py` makes a GGUF whose effective weights are bit-identical to the decode side's and verifies it; `tests/cross_engine/{parity,hybrid_parity}.py --strict` gate token-exact on f32/f16 and transport-faithful on q8_0 (llama.cpp's own q8_0 forward drift is internal to it — the wire reproduces it exactly). The descriptor carries each side's checkpoint precision in `extra["weight_precision"]` (`xkv/precision.py`), and the HTTP service answers `weight_precision: {prefill, decode, matched}` so a receipt can state whether its claim was matched-precision.

Milestone 7 un-rotates llama.cpp's default rotated `q8_0` cache on the decode node's GPU, so a prefill node needs no `LLAMA_ATTN_ROT_DISABLE=1`.

Milestone 8 carries hybrid models (2026-12-09, qwen35-9b-hybrid). Qwen3.5-9B keeps KV in 8 of its 32 layers; the other 24 are gated delta-net layers with a fixed-size recurrent state, which XKV sends in `STATE` frames next to the KV. With llama.cpp CUDA prefill on a GB10 host and MLX decode on a 16-inch M1 Max over 2.5GbE, the Mac has its own first token at 16,383 tokens after 6.77 s with q8_0 KV and 8.00 s with f16 KV, against 223.95 s with its own prefill. The stream is 338 MB, of which 52.7 MB is the recurrent state. All 27 remote runs give the same 32 tokens as the Mac's own prefill.

Milestone 10 keeps a shared prefix resident on the decode node (delta-only handoffs; the wire's two-segment form). The agentic case - one conversation prefix, a new turn per request - is CoRE's single shared KV object ([arXiv:2612.16206](https://arxiv.org/abs/2612.16206)); the service retains only read-only prefix snapshots and never a per-request tail. The cache is a multi-slot LRU (`PREFIX_CACHE_SLOTS`, 4 by default): a request advertises the longest block-aligned prefix (`PREFIX_BLOCK_TOKENS`, 256) it shares with any stored snapshot, so a divergent prompt still salvages the whole blocks it has in common instead of falling back to a full handoff, and a partial hit re-publishes the reassembled prefix at its claimed length so later turns start deeper. Disk-spilled snapshots only reuse their full length; slicing one would read back what the spill was meant to avoid. `tests/unit/test_prefix_residency_e2e.py` runs real loopback sockets at 16,384, 32,768 and 65,536 tokens and `tests/unit/test_prefix_lcp.py` covers partial salvage, longest-match selection and LRU eviction: a digest hit streams only the tail - received bytes equal `costmodel.stream_bytes` of the hit descriptor exactly - and the assembled layers are byte-identical to a fresh full handoff of the same prompt (strict 1.0 parity, no margin or tolerance). `tools/residency_win.py` prices both arms on every link: at 65,536 tokens a 256-token tail is 0.4% of a q8_0 stream (34.3 MiB of 8,704.6 for Qwen3-32B), 0.12 s instead of 31.0 s at the 2.5GbE ceiling ([receipt](receipts/2026-12-14-prefix-residency-16k-64k.json)). The mainstream pairing the fleet already measured - a consumer NVIDIA prefill host (RTX 5060 Ti 16 GB, [receipt](receipts/2026-12-13-5060ti-m2-q8.json)) streaming to an Apple M2 Max over wired 2.5GbE - is priced on Qwen4-35B-A3B's real config (`--config`, a hybrid: 10 full-attention layers at 2×256 KV plus 30 linear-attention state layers, [config](receipts/qwen4-35b-a3b.json)): 65,536 tokens in q8_0 streams 743.1 MiB cold and 65.7 MiB on a resident hit - 2.65 s → 0.23 s at the 2.5GbE ceiling - because the recurrent state always crosses. `tools/xkv_disagg.py service-sweep` takes an optional `prefix_tokens` argument so a two-host lane can run the resident arm against real engines. The sender still prefills the whole prompt; residency removes transfer and import, not prefill compute.


**27B parity failure.** Qwen3.8-27B hybrid runs had **0/12** exact remote sequences: neither f16 nor q8_0 matched the local control. These timings are not lossless speedups. The Apple prefill comparisons above are receiver-only, not comparisons against standalone CUDA. The [32B dual-host crossover test](receipts/2026-12-13-p15-32b-gb10-studio-crossover-negative.json) did not beat both standalone hosts.

| Path | Contents |
|---|---|
| `SPEC.md` | XKV v1: canonical tensor, encodings, framing, transport, descriptor, lossless-translation table |
| `docs/engine-kv-audit.md` | how llama.cpp, MLX, vLLM, and Strata store KV, cited to source lines |
| `xkv/codecs.py` | bf16, E4M3FN, ggml Q8_0, MLX affine (with `mx.dequantize` arithmetic), Q8_0 ↔ affine-8 |
| `xkv/rope.py` | head-dim orders: `hf` and llama.cpp's permuted Llama order |
| `xkv/tensor.py` | `EncodedTensor`: source bytes plus order and Hadamard rotation; exact `decode`, `encode` |
| `xkv/wire.py` | `Descriptor`, `Writer` (frames as buffer lists), `Reader` (incremental, in place), `read` |
| `xkv/transport.py` | `send` (layer-pipelined, `sendmsg`) and `receive` (per-layer callback) over a socket |
| `xkv/costmodel.py` | exact stream bytes, link wire ceilings, virtual-clock prefill/transfer overlap |
| `xkv/node.py` | prefill node and its client over TCP, and remote/local run timing on the decode node |
| `xkv/service.py` | decode-node HTTP service: `POST /v1/decode`, `GET /v1/health` (contract below) |
| `xkv/ssd_kv.py` | the resident prefix on NVMe: aligned O_DIRECT pages, CRC-32 per layer, read-ahead on a hit |
| `xkv/engines/ggml_state.py` | `llama_state_seq_get_data` bytes ↔ `EncodedTensor`, and a gated delta-net's recurrent state |
| `xkv/engines/mlx_cache.py` | mlx-lm `KVCache` / `QuantizedKVCache` ↔ `EncodedTensor`; `ArraysCache` from a hybrid's state |
| `xkv/engines/vllm_paged.py` | vLLM FlashAttention/FlashInfer paged layer ↔ `EncodedTensor` through a block table |
| `xkv/engines/llama_serve.py` | llama.cpp through `xkv_llama_tool serve`: prefill, decode from a received sequence, local |
| `xkv/engines/mlx_decode.py` | MLX as a decode engine: received sequence → mlx-lm cache, greedy decode with logit margins |
| `tools/xkv_llama_tool.cpp` | export or import one sequence's state through `libllama`, or `serve` a loaded model over stdin |
| `tools/xkv_disagg.py` | prefill node, decode-node and decode-service sweeps, prompts, and 10GbE/100GbE projection |
| `tools/transport_bench.py` | loopback or two-host TCP benchmark against the link ceilings |
| `tests/cross_engine/parity.py` | the two-engine, two-direction parity run |
| `tests/cross_engine/q8_passthrough.py` | the Q8_0 → MLX affine passthrough run |
| `tests/cross_engine/q8_drift.py` | where llama.cpp's q8_0 KV error comes from |
| `tests/cross_engine/hybrid_parity.py` | llama.cpp → XKV → MLX on a hybrid model: states and tokens |

## Run

```sh
cd xkv-bridge
python -m pytest                        # seeded, loopback sockets only, no GPU; MLX and torch tests skip without them
python tools/cost_table.py              # stream sizes and transfer times below
python tools/transport_bench.py loopback
```

## Decode service

One process holds one decode engine and serves one request at a time. Both listeners default to loopback. On a trusted network, bind the prefill node to its numeric interface address and allow only the decode peer. Pin every permitted destination on the service. Stop processes on their own hosts; there is no network shutdown command.


```sh
python -m xkv.service 47630 mlx MODEL_DIR float16 512 --allow-prefill PREFILL_IP:47620 --allow-prefill PREFILL_IP:47621  # MLX; the last argument is the local prefill chunk
python -m xkv.service 47630 llama ./xkv_llama_tool MODEL.gguf --allow-prefill PREFILL_IP:47620
python tools/xkv_disagg.py prefill-node ./xkv_llama_tool MODEL.gguf config.json 47620 --bind PREFILL_IP --allow DECODE_IP   # on the prefill machine
python tools/xkv_disagg.py prefill-node ./xkv_llama_tool MODEL.gguf config.json 47621 q8_0 --bind PREFILL_IP --allow DECODE_IP
```

The second prefill node sends llama.cpp's `q8_0` blocks with its default Hadamard rotation; the MLX decode node un-rotates them on the GPU.

`POST /v1/decode` takes `{"prompt": [token ids], "n_gen": N, "prefill": "host:port" | null}`. With `prefill` set, that prefill node computes the KV and the first token, and the KV streams to the service over XKV; with `null`, the service prefills the prompt itself. The reply is `{"path": "remote" | "local", "engine", "model", "tokens", "margins", "kv_bytes", "timings"}`:

| `timings` key | Meaning (seconds on the service's clock from the request, unless named ms) |
|---|---|
| `ttft_s` | the first token is known: the XKV descriptor arrives, or the local prefill ends |
| `kv_s` | the last KV byte arrives (remote) |
| `load_s` | from the last KV byte until the engine holds the cache (remote) |
| `ready_s` | the engine's own first token, the second of the reply; `null` when `n_gen` is 1 |
| `total_s`, `step_ms` | the whole request, and each decode step after the first token |
| `prefill_node`, `engine` | the prefill node's prefill, export, and parse ms; the engine's load detail |
| `prefill_ms` | the local prefill (local) |
| `prefix_hit` | remote: true only if the sender skipped the cached KV segment |

Optional `prefix_tokens` on remote requests selects a shared prefix (0 through prompt length;
default 0 keeps the original wire protocol). Both peers must support the extension. The
service retains up to `PREFIX_CACHE_SLOTS` (4) snapshots per node; use only for a trusted,
single-tenant service. The sender still prefills and hashes the prefix layout, IDs and
encoded KV. Only a digest match skips KV transfer: the receiver advertises the longest
block-aligned prefix it can prove, so a shorter shared stem still skips those blocks. Tokens, recurrent state and the tail always cross the wire.
`kv_bytes` counts the response stream including frame headers, not the request or cache size.

`--prefix-spill DIR` keeps that snapshot on disk instead: an unnamed O_DIRECT file in DIR,
one CRC-checked record per layer. A hit reads the layers ahead while the tail arrives, and
the digest check above covers the restored bytes. On a GB10 host's ext4 NVMe, a 448 MiB
prefix restored byte-identically in 0.55 s with read-ahead (0.32 s from memory) and left
0 pages in the page cache ([receipt](receipts/2026-12-16-pocketkv-ssd-tier/README.md)).

`margins[i]` is the top-1 minus top-2 logit behind `tokens[i]` (`null` for the prefill node's token). Errors: 400 bad request, 502 prefill node unreachable or its reply cut short, 500 engine failure, each with `{"error"}`. `GET /v1/health` returns the engine and model.

`xkv.node.parity_audit` compares two greedy runs (`{"tokens", "margins"}`) and
reports `tokens_equal` literally plus `first_difference`, `tie_flip`,
`min_margin` and `resync_at`. A first difference whose smallest available
margin is below 0.25 logits is a verified greedy tie flip — cross-engine
numerics choosing between effectively equal logits — not a transport error;
`xkv_disagg.py` records these fields per remote run and counts
`{kind}_tie_flip_runs` in its summary. At 48K tokens on the same-host RTX 5060 Ti
pair the remote path flipped once at an exact 0.0-margin tie and resynchronized
on the next token ([receipt](receipts/2026-12-14-agent-48k-parity-audit.md)).

For Q8_0 handoffs to MLX, a measured gap of 0.125 logits or less triggers
a full local retry before the buffered response is sent. `path` records
the attempted transport. `timings.local_replay_at` (composer stage
`xkv_local_replay_at`) identifies the first suspect index. The returned
IDs and margins are local; total and first-token times include discarded
work. Do not count retries as remote wins. This empirical guard cannot
check an absent margin or certify larger gaps.

## Transfer cost

[Apple CPU import, Qwen3-0.6B](receipts/2026-12-13-apple-cpu-import.json):
with the same 503,060,404-byte Q8_0 state from an 8,255-token prompt,
bulk reads cut mean import time on an M1 Max from 1,246 to 174 ms (7.17×).
Wall time including 127 decode steps after the supplied first token fell
from 16.44 to 15.16 s. All four runs matched the 128 reference IDs.
One uninterrupted CPU run took 309.31 s; a second exceeded the command
budget. That leaves 294.15 s for source prefill, export, transport and
serving overhead to beat **that receiver alone**. The state was already
local for this test. No GPU or two-host speedup was measured here.

Stream bytes include all framing, with 1024-token chunks. Times are wire ceilings: payload rate = line rate × payload / (payload + per-packet overhead). Measured links are slower, and the composer's prober measures them. With layer streaming, the decoder waits only for the part of the transfer that prefill does not cover (`costmodel.simulate`).

| Model | Tokens | Encoding | Stream MiB | 1GbE TCP | 2.5GbE TCP | 10GbE TCP jumbo | 100GbE TCP jumbo | 100GbE RoCEv2 |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 16384 | bf16 | 2048.1 | 18.249 s | 7.299 s | 1.735 s | 0.174 s | 0.175 s |
| Llama-3.1-8B | 16384 | f8e4m3 | 1024.1 | 9.125 s | 3.650 s | 0.868 s | 0.087 s | 0.088 s |
| Llama-3.1-8B | 16384 | q8_0 | 1088.1 | 9.695 s | 3.878 s | 0.922 s | 0.092 s | 0.093 s |
| Qwen3-32B | 16384 | bf16 | 4096.1 | 36.497 s | 14.599 s | 3.471 s | 0.347 s | 0.350 s |
| Qwen3-32B | 65536 | f8e4m3 | 8192.8 | 72.998 s | 29.199 s | 6.942 s | 0.694 s | 0.701 s |
| Llama-3.3-70B | 16384 | bf16 | 5120.2 | 45.621 s | 18.248 s | 4.338 s | 0.434 s | 0.438 s |
| Llama-3.3-70B | 65536 | q8_0 | 10880.6 | 96.947 s | 38.779 s | 9.219 s | 0.922 s | 0.931 s |

`tools/cost_table.py` prints all 27 rows (3 models × 4K/16K/64K tokens × 3 encodings).

## Experimental sparse KV

`xkv.kv_cheese.SparsePrefix` is an opt-in adapter hook for
[KV-Cheese](https://arxiv.org/abs/2612.22802). Supply trained group projections
and a retention scorer from the adapter. The hook keeps the original token
sequence and RoPE positions after it drops KV slots. Resume submits only the
new suffix. The adapter synchronizes readers before it recycles retired slots.

Sparse eviction can change model output. The hook does not bundle a checkpoint
or enable eviction in an existing GPU worker. The default path is unchanged.

## Experimental receiver-aware handoff

`xkv.attune` plans an [AttuneKV](https://arxiv.org/abs/2612.37607)-style handoff
between two agents that run the same model. The receiver reuses the KV of the
sender's message inside a different prompt, scores each reused token with one
pass over the text after the message, and recomputes only the top 10%.

```python
from xkv import attune

why = attune.refusal(sender, receiver, sender_weights=h1, receiver_weights=h2, allow_approximate=True)
why = why or attune.cost_refusal(measured, dense_s)  # measured seconds for every attune.TERMS entry
if why is None:
    moved = attune.relocate(k, new_pos - old_pos, inv_freq, "split_half")  # V does not move
    # the engine runs the text after the message, then gives each layer's (attention, values) of one of its tokens
    plan = attune.plan(*attune.score(layers, message_indices))
```

**The output is approximate**, so nothing calls this by default and an exact
parity receipt cannot cover it. `refusal` also denies hybrid (recurrent) models,
different weights or KV formats, and any engine that does not declare
`extra["attention"] = "full"`; latent and sliding-window attention look like
plain KV in a descriptor.

Measured on Qwen2.5-0.5B with 60 GSM8K handoffs
([receipt](receipts/2026-12-23-attune-handoff/README.md)):

- Put the receiver's question **before** the message. Recomputing 10% then changed
  1 of 60 replies and lost no right answer. With the question after the message
  it changed 19, and right answers fell from 19 to 15.
- `plan(..., retain=0.5)` also drops half of the message. Leave it off: it chose
  tokens no better than chance. It lowers what stays in memory but raises the
  peak, because recompute needs the whole message first (`attune.message_bytes`).

No engine in this repo runs a plan yet, and no speed was measured.

## Not in milestone 10

- A two-host resident-prefix run on real engines at 16K-64K. The e2e test is loopback against a positional fake engine; the table's times are wire ceilings, not measured runs. `service-sweep`'s optional `prefix_tokens` is the hook for a hardware lane.
- Standalone-prefill timing past 16,383 tokens. No receiver prefill baseline is measured at 32K or 64K; only stream bytes are exact.
- A multi-prefix APP eviction policy or CoRE's global dedup across several instances. The service holds one snapshot.

## Not in milestone 9

- A vLLM KV connector. The adapter works on a numpy view of a layer; no vLLM process ran here.
- A Strata adapter. Its KV layout is not in the public headers.
- A two-machine decode run on 10GbE or 100GbE. This test used a 2.5GbE decode host. Faster links were projected from measured stages, not measured end to end.
- A transport at the 100GbE wire rate. Over the cable, TCP carries 21 Gbit/s with one stream or four (iperf3), and XKV fills it; RDMA was not used.
- An MLX decode node on an M1 Ultra. This configuration requires enough free memory for the decode model and its KV cache.
- Streaming each layer from inside llama.cpp's prefill. The prefill node exports the whole state after prefill, then streams it layer by layer.
- Decoding while the KV arrives. The service builds its cache after the last KV byte (0.12 to 0.28 s for Qwen3.5-9B at 16,383 tokens; 0.54 to 1.19 s for the dense Qwen3-4B at 16,382).
- A quantized MLX KV cache on the omarchy GPU. Its Vulkan backend has no `QuantizedMatmul` for mlx-lm's `QuantizedKVCache` attention, so Q8_0 KV is expanded to float16 on the GPU: the stream is half the size, the cache is not.
- A hybrid model decoded by llama.cpp from XKV. `LlamaServe` refuses a sequence with recurrent states; only the MLX decode node loads them.
- Other hybrids (Mamba, looped models such as Inkling-2-Mini) and Qwen3.5 MoE. Only the qwen3_5 gated delta-net state is parsed and placed.
- Concurrent requests. One service runs one request at a time on its serving thread; MLX streams are thread-local.
