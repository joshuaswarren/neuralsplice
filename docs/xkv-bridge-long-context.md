# xkv-bridge long context

[Documentation home](README.md) · Previous: [Engine compatibility matrix](engine-compatibility.md) · Next: [Neural Conductor](neural-conductor.md)

Long prompts are a prefill problem. The engine that decodes well is often not the engine that prefills fast, and prefill cost grows with the prompt. xkv-bridge lets one engine prefill and another decode: it carries a sequence's KV cache from the engine that built it to the engine that will use it, translated exactly.

See [SandRunes](sandrunes.md#xkv1-state-exchange) for its XKV1 capabilities. Same-worker SandRunes prefix reuse is separate: no KV crosses the wire.

## The result

One 16-inch M1 Max laptop running Linux, with a 16 GB RTX 5060 Ti attached as an eGPU. llama.cpp prefills on the CUDA card and the KV cache streams over loopback. The decode device differs per row: the 16K and 48K rows decode with mlx-omarchy on the RTX 5060 Ti (CUDA), while the 64K row decodes with mlx-omarchy on the Apple iGPU (Vulkan), its local legs chunked with `LOCAL_STEP=512` because of the Asahi ~4 GiB window. The baseline is MLX doing its own prefill and decode on the same device as that row's bridge leg. Model: Qwen3-0.6B in bf16, a matched pair with identical effective weights on both sides.

| Prompt | Decode device | Bridge | MLX alone | Speedup | Token parity |
|---|---|---:|---:|---:|---|
| 16K | RTX 5060 Ti, mlx-omarchy CUDA | 10.26 s | 45.23 s | 4.4x | Exact, 24 of 24 |
| 48K | RTX 5060 Ti, mlx-omarchy CUDA | 41.60 s | 251.13 s | 6.0x | One greedy tie-flip, resynchronized on the next token |
| 64K | Apple iGPU, mlx-omarchy Vulkan (`LOCAL_STEP=512`) | 47.48 s | 339.90 s | 7.16x | Exact in all 4 ABBA pairs, zero ties |

Times are total wall seconds for the prompt plus 24 greedy tokens. The 16K and 48K rows are single-run qualification measurements on the RTX 5060 Ti (one card, one model, one prompt family); only the 64K row is a paired ABBA measurement.

The 64K row is the strongest. It ran as an ABBA sequence (bridge, local, local, bridge) with the top five logits captured on every generated token. Both bridge legs matched both local legs token for token, and the smallest top-1 to top-2 margin on either path was 0.32 logits. The prefill node held 9,298 MiB of VRAM on the 16 GB card, and each handoff carried about 7.5 GB of KV.

The speedup widens with length, but note the baselines are on different decode devices: on the RTX 5060 Ti, MLX's own prefill grew roughly quadratically, from 41 seconds at 16K to 241 seconds at 48K, while the bridge's cost is dominated by the CUDA prefill and the export. The 64K baseline (339.90 s) is MLX on the Apple iGPU, so the 7.16x there is not directly comparable to the two CUDA-card rows.

At 48K the two paths disagreed on one token. The local run sat on an exact 0.0 logit tie between its top two candidates, the bridge run preferred the same top candidate by 0.039 logits, and the streams matched again on the next step. The KV payload itself verified lossless. Under a strict bit-exact reading that row is not exact, and the table says so.

Receipts: [16K and 48K](../xkv-bridge/receipts/2026-12-14-agent-real-pair-qualification.md), [48K parity audit](../xkv-bridge/receipts/2026-12-14-agent-48k-parity-audit.md), [64K ABBA](../xkv-bridge/receipts/2026-12-14-agent-64k-abba-samehost/README.md).

## Two machines

The same handoff works across a LAN. These runs used llama.cpp CUDA prefill on a GB10 host and MLX decode on a 16-inch M1 Max over 2.5GbE.

| Model | Prompt | Decode node ready, bridge | Decode node ready, own prefill | Parity |
|---|---:|---:|---:|---|
| Qwen3-4B, f16 KV | 16,382 tokens | 16.2 s | 72.3 s | All 27 runs decode the same 32 tokens |
| Qwen3.5-9B hybrid, q8_0 KV | 16,383 tokens | 6.77 s | 223.95 s | All 27 runs decode the same 32 tokens |
| Qwen3.5-9B hybrid, f16 KV | 16,383 tokens | 8.00 s | 223.95 s | All 27 runs decode the same 32 tokens |

The hybrid stream at 16,383 tokens is 338 MB, of which 52.7 MB is recurrent state.

## What crosses the wire

XKV is a wire format for one sequence's cache. A descriptor names the model and layout, then frames carry the tensors layer by layer.

- **KV tensors**, in the source engine's own encoding where that is lossless: f32, f16, bf16, fp8, or llama.cpp's `q8_0` blocks sent unchanged.
- **Recurrent state** for hybrid models. Qwen3.5 keeps KV in 8 of its 32 layers; the other 24 are gated delta-net layers with fixed-size state, sent in `STATE` frames beside the KV.
- **Layout facts** the receiver needs to translate: head-dimension order, RoPE order, and whether the cache is Hadamard-rotated.

Translation is exact. llama.cpp's `q8_0` blocks become an MLX quantized cache with every value bit-identical, and convert back to the same bytes. The receiving node un-rotates llama.cpp's default rotated cache on its own GPU, so the prefill node needs no special flag.

The transport is pipelined by layer with CRC-32 computed off the socket path. On loopback it moves 4.42 GiB/s on a GB10 host and 2.67 GiB/s on a 16-inch M1 Max, both above the 10GbE TCP ceiling of 1.15 GiB/s. [The xkv-bridge reference](../xkv-bridge/README.md) has the full format, the cost model and the transfer table.

## Run it

Start a decode service on the machine that will generate, and a prefill node on the machine that prefills. Both default to loopback. On a trusted network, bind the prefill node to its interface address, allow only the decode peer, and pin every permitted prefill address on the service.

```sh
# decode machine: MLX, float16 cache, 512-token local prefill chunks
python -m xkv.service 47630 mlx MODEL_DIR float16 512 --allow-prefill PREFILL_IP:47620

# prefill machine: llama.cpp through the xkv tool
python tools/xkv_disagg.py prefill-node ./xkv_llama_tool MODEL.gguf config.json 47620 --bind PREFILL_IP --allow DECODE_IP
```

Then send a request to the decode service:

```sh
curl -fsS http://127.0.0.1:47630/v1/decode \
  -H 'Content-Type: application/json' \
  -d '{"prompt": [1, 2, 3], "n_gen": 24, "prefill": "PREFILL_IP:47620"}'
```

With `prefill` set, that node computes the KV and the first token and streams the cache over. With `prefill` null, the service prefills the prompt itself, which is the baseline for the same request. The reply carries `path`, `tokens`, per-token `margins`, `kv_bytes` and a `timings` object that splits the request into first token, last KV byte, cache load and ready.

Through the front door none of this is manual. `splice up` discovers the engines and the link, and the planner emits a bridge mode only for prompt lengths where the measured costs say it wins.

## Match the weights

Parity is a claim about identical weights. A prefill GGUF and a decode checkpoint at different quantizations are different models, and no margin bound follows from comparing them.

`tools/matched_gguf.py` builds a GGUF whose effective weights are bit-identical to the decode side's and verifies it. The strict parity tests then gate token-exact on f32 and f16 and transport-faithful on `q8_0`:

```sh
cd xkv-bridge
python tests/cross_engine/parity.py --strict
python tests/cross_engine/hybrid_parity.py --strict
```

## Read a parity audit

Every remote run records its tokens and the top-1 to top-2 margin behind each one. `xkv.node.parity_audit` compares two runs and reports:

| Field | Meaning |
|---|---|
| `tokens_equal` | Literal equality of the two token sequences |
| `first_difference` | The first index where they differ |
| `tie_flip` | True when the smallest margin at that index is under 0.25 logits |
| `min_margin` | The smallest margin seen anywhere |
| `resync_at` | Where the sequences match again |

A tie flip is two backends choosing between effectively equal logits. It is reported, counted and never hidden inside a pass.

For `q8_0` handoffs into MLX, a measured margin of 0.125 logits or less triggers a full local retry before the response is sent. The reply then carries local tokens, and its timings include the discarded work.

## Keep a shared prefix resident

Agent traffic repeats itself: one long conversation prefix, a new turn per request. With `prefix_tokens` set on a request, the decode service keeps one read-only snapshot of the prefix. On an exact digest match the sender skips the cached KV and streams only the tail. Tokens, recurrent state and the tail always cross the wire.

The service holds one snapshot in memory. Use it on a trusted, single-tenant service.
To free that memory, start the service with `--prefix-spill DIR`. The snapshot then lives in an
unnamed `O_DIRECT` file in `DIR`, and a hit reads it back while the tail arrives. The digest check
covers the restored bytes, so the decode sees the same KV as before. Spilled records verify their
CRC-32 in 16 MiB windows and name the corrupt window; a write refuses to leave the filesystem below
2 GiB free, and a failed layer read rolls the whole restore back (read-ahead drained, pages freed).

Sparse prefix eviction is a separate, opt-in adapter hook. It can change model output, it ships no checkpoint, and no existing serving path enables it.

## Where the bridge wins

The bridge pays for export, transfer and import. It wins when that total is less than the decode node's own prefill, which the planner checks per prompt length before it routes anything.

- **Long prompts on a slow prefill engine.** This is the regime in the table above, and the gain grows with length.
- **A fast prefill machine near a good decode machine.** Over 2.5GbE the bridge won at every length from 62 to 16,382 tokens on Qwen3-4B.
- **Short prompts on a small model.** Transfer can cost more than local prefill. The planner refuses the bridge there and serves locally.

Two model classes are not supported pairs today: the Qwen3.8-27B hybrid, which did not reproduce the local token sequence over the bridge, and a 32B dual-host split, which did not beat both standalone hosts. The planner does not route them.
