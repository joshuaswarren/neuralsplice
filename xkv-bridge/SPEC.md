# XKV v1 wire format

XKV carries one sequence's KV cache from a prefill engine to a decode engine running the same model. The sender streams each layer as soon as its prefill computes it, so transfer overlaps prefill.

## Canonical tensor

Per layer and per tensor (K or V), XKV carries `[H_kv, T, D]` for a token range: KV heads in checkpoint order, tokens in position order, and the head dimension last.

- **K is post-RoPE.** Every audited engine caches rotated K (`docs/engine-kv-audit.md`). The receiver's RoPE (`rope_style`, `rope_theta`) must equal the sender's, because the receiver rotates later tokens itself.
- **Head-dim order** is named per tensor (`dim_order`):
  - `hf` is the row order of the checkpoint's `k_proj`. MLX and vLLM cache K in this order.
  - `ggml_llama_permuted` is llama.cpp's order for converters that apply `LlamaModel.permute`: `k_ggml[2j+h] = k_hf[h*D/2 + j]`. The permutation commutes with RoPE, so moving between the two orders is lossless.
- **`hadamard = n`** says the sender multiplied each contiguous chunk of `n` head-dim values by the orthonormal Walsh–Hadamard matrix (`H·H = I`). llama.cpp does this for quantized caches (`n_rot_k`, `n_rot_v`). The rotation is applied after the head-dim permutation.

A tensor keeps its source order and rotation on the wire whenever the encoding is blockwise. A Q8_0 block of 32 contiguous values cannot be reordered without requantizing, so the format names the order instead of forcing it.

## Encodings

| `encoding` | Bytes per value | Layout of one chunk |
|---|---|---|
| `f32`, `f16` | 4, 2 | IEEE little-endian `[H, T, D]` |
| `bf16` | 2 | upper 16 bits of float32, little-endian `[H, T, D]` |
| `f8e4m3` | 1 | `H` float32 scales, then E4M3FN codes `[H, T, D]`; value = `decode(code) * scale[h]`. Every chunk of one (layer, tensor) repeats the same scales (per-tensor or per-head, as vLLM fp8); a receiver rejects a mismatch. Per-token scales need a future encoding. XKV's encoder saturates finite values above 448 to ±448 and keeps NaN, as vLLM's cache write does (`__NV_SATFINITE`). |
| `int8_per_token_head` | `1 + 4/D` | `[H, T]` rows of `D` signed bytes followed by one little-endian f32 scale |
| `int4_per_token_head` | `1/2 + 4/D` | `[H, T]` rows of `D/2` bytes (even lane low, odd lane high), then one little-endian f32 scale with a 4-bit zero point |
| `q8_0` | 34/32 | ggml `block_q8_0` (`f16 d`, `i8 qs[32]`) for `[H, T, D/32]` blocks |
| `mlx_affine` | `bits/8 + 2·s/group` | `wq u32 [H, T, D·bits/32]`, `scales [H, T, D/group]`, `biases [H, T, D/group]`; `s` = bytes of `scale_dtype` |

An `mlx_affine` value is `round(round(scale·q) + bias)`, each step rounded to `scale_dtype`. This matched MLX 0.32.3 for f32, f16, and bf16 scales. On M1 Max Vulkan MLX 0.32.4 the f32 kernel instead fuses multiply-add. `from_mlx` probes rounding per format and exports native dequantized floats when the kernel differs. That preserves values but costs extra bytes and does not preserve packed cache layout. `to_mlx` independently probes the receiving backend and falls back to decoding with the wire codec before casting to the model dtype if the packed format cannot preserve the wire arithmetic.

For mixed K8/V4, select the two per-token-head encodings independently on K and V.
Use `hf` order, no `hadamard` and default (empty/zero) affine fields. Each CHUNK
contains one plane, with no row padding. INT4 requires even `D`. For its scale
word `w`, the value is `(unsigned_nibble - (w & 15)) * as_f32(w & 0xfffffff0)`.
INT8 uses `signed_byte * scale` with all scale bits intact.

These are vLLM Triton **cache rows**, not TurboQuant K8V4, ggml blocks or an
assertion that vLLM runs both modes in one kernel. To preserve bits, pass
`EncodedTensor(encoding, (H, T, D), data={"rows": rows})` with `uint8` rows
including the scale bytes. Float `encode` is lossy; `decode` returns values in
the quantizer's coordinate system. Any engine-specific randomized rotation
must be shared by the endpoints; XKV does not apply or undo it. SandRunes 1.0
transports the CHUNKs as opaque bytes. Older XKV readers that validate
encodings will reject these names; use them only between compatible peers.

## Framing

All integers are little-endian. A stream is `DESCRIPTOR`, then optionally `TOKENS`, then any number of `STATE` and `CHUNK` frames in any order, then `END`.

```text
frame header (24 B): magic "XKV1" | u8 type | u8 flags=0 | u16 0 | u32 seq | u32 crc32(payload) | u64 payload_len
  type 1 DESCRIPTOR  payload: canonical JSON (sorted keys) of the Descriptor
  type 2 TOKENS      payload: u32 token ids of the sequence
  type 3 CHUNK       payload: chunk header (16 B) + tensor bytes
  type 4 END         payload: empty
  type 5 STATE       payload: state header (8 B) + float32 array
chunk header (16 B): u32 layer | u8 tensor (0 K, 1 V) | u8 0 | u16 0 | u32 token_start | u32 token_count
state header (8 B): u32 model layer | u32 kind (0 conv, 1 delta)
```

`seq` starts at 0 and increases by 1 per frame. The CRC is zlib CRC-32. A receiver rejects:

- a bad magic, `seq`, length, or CRC;
- a payload length above the largest frame the descriptor allows (1 MiB before the descriptor), a `CHUNK` payload shorter than its 16-byte chunk header, a `STATE` payload shorter than its 8-byte state header, or a non-empty `END`, all checked before the payload is read;
- a second `DESCRIPTOR`, any byte after `END`, and a stream without `END`;
- a `TOKENS` frame with a count other than `n_tokens`;
- a chunk that names a layer `>= n_layer` or a tensor other than 0 and 1;
- any (layer, tensor) whose chunks do not tile `[0, n_tokens)` exactly;
- a `STATE` frame for a layer outside `state_layers`, an unknown kind, a repeat, or a length other than its shape; and a stream that ends without every kind of every state layer.

## Transport

On a stream socket (TCP), frames follow each other with no other bytes.
`xkv.transport.send` cuts layers into frames on a second thread while
the iterator produces the next layer. `CRC_THREADS` workers compute
the checksums. Finished frames are batched in `seq` order (up to 16
frames and 1 MiB; larger frames go alone). On sockets with `sendmsg`,
the batch retains the original frame buffers and writes them as a
vector up to the system's iovec limit, with no userspace gather copy.
Short writes resume at the exact byte offset across the buffers.
On sockets with only `sendall`, the sender joins the same frame
parts into a contiguous batch. The wire format is identical.

Two bounded rings hold framed frames and staged batches. At most
`depth` produced layers wait for the framer, and a partial batch
flushes when production stalls. A split send halves the batch's
byte capacity toward 64 KiB; a clean one-call send doubles it back.
If the iterator raises, the sender writes no `END`. A writer failure
stops iteration and is propagated to the caller. A zero-byte send
with bytes pending is a connection failure.

`xkv.transport.receive` reads each 24-byte header and checks the payload length. A chunk's bytes go from the socket straight into the layer's final arrays. A pool of `CRC_THREADS` threads verifies the CRC over them there while later chunks arrive. A corrupt chunk fails the receive, which names the earliest bad `seq`. It calls `on_descriptor(desc)` once the descriptor arrives: `next_token` lets a server emit the first token before any KV lands. When the chunks of a layer's K and V both tile `[0, n_tokens)`, it calls `on_layer(l, K, V)`, after every CRC up to that chunk has passed. A decoder can load layer `l` while later layers are still on the wire. The receiver stops reading at `END`.

## Descriptor

```json
{"version": 1, "model_id": "...", "n_layer": 30, "n_head_kv": 3, "head_dim": 64, "head_dim_v": 64,
 "rope_style": "split_half", "rope_theta": 100000.0, "n_tokens": 47, "pos0": 0, "next_token": 6307,
 "k": {"encoding": "f16", "dim_order": "ggml_llama_permuted", "hadamard": 0, "group_size": 0, "bits": 0, "scale_dtype": ""},
 "v": {"encoding": "f16", "dim_order": "hf", "hadamard": 0, "group_size": 0, "bits": 0, "scale_dtype": ""},
 "extra": {}, "kv_layers": [], "state_layers": [], "state_shapes": {}}
```

## Per-layer precision, mixed formats, and the two-segment prefix handoff

`layer_formats[i]` optionally overrides KV layer i's K and V `TensorFormat` (`null` inherits the descriptor's uniform format), so one stream can carry fp16/bf16 anchor layers and q8/q4 middle layers with **no uniform-format upcast**: a CHUNK names its layer, and writer, reader, and slot allocation all resolve the effective format through `Descriptor.layer_format(which, layer)`. When `layer_formats` is empty the stream is exactly the uniform v1 stream.

`wire.read` and `Reader` accept a caller-owned `prefix_cache`. The sender names a
shared prefix with `prefix_hash` and its length with `tail_offset_tokens`. A cache
miss requires full coverage. Only a successfully finished stream publishes the
prefix under `(model_id, prefix_hash)`. On a hit, chunks must tile exactly
`[tail_offset_tokens, n_tokens)` (no chunks for an empty tail). Positions, RoPE,
layer mapping, shapes, formats, FP8 scales and optional prefix token IDs must
agree. The sender is responsible for the hash; the receiver does not compute it.
Socket transport does not negotiate cache hits. Unused extension fields are
omitted for original v1 readers.

The advertised `(prefix_hash, tail_offset_tokens)` pair needs no prior full match
in the cache: the client may advertise any prefix length it can prove, in
practice the longest block-aligned stem it shares with a stored snapshot,
since the digest covers only the layout, the first `tail_offset_tokens`
IDs and their encoded KV. The producer digests its own first `shared` tokens
the same way, so a partially shared prompt hits at the aligned boundary and a
digest that does not match falls back to a full stream. `node.fetch` keeps the
cache as a `PREFIX_CACHE_SLOTS`-deep LRU per node; a hit at a shorter stem
also re-publishes the reassembled prefix at the request's claimed length.

A digest is 32 bytes in one of two forms (`xkv/prefix_digest.py`):

- one SHA-256 over the layout JSON, the token IDs, then the encoded K and V of
  every layer in order;
- the 4 bytes `XKt1`, then the first 28 bytes of a SHA-256 over the layout JSON,
  the token IDs, and one SHA-256 per tensor (K, then V, of every layer in order).
  A node hashes the tensors of this form in parallel.

The requester picks the form. It sends the second when the digest it advertises
starts with `XKt1`; with no prefix to advertise it sends `XKt1` and 28 zero bytes.
The producer answers in the form it was asked in. A producer that knows only the
first form finds no match and answers in that one, and the requester checks the
digest in the form it arrives in.

`next_token` is the first token the prefill engine sampled, and the decode engine feeds it at position `pos0 + n_tokens`. This follows the disaggregated-serving convention: the receiver does not recompute the last prompt token.

A hybrid model keeps KV only in some layers. For a gated delta-net hybrid (`qwen3_5`), `n_layer` counts the full-attention layers and `kv_layers[i]` is the model layer of KV layer `i`. Every linear-attention layer in `state_layers` sends one `STATE` frame per kind in `state_shapes`, a float32 array in MLX's layout: `conv` `[kernel − 1, channels]`, the last inputs of the short convolution with channels Q, K, V in HF order, and `delta` `[H_v, D_v, D_k]`, the delta-rule state. Their size does not grow with `n_tokens`. llama.cpp stores V heads tiled by K head; XKV regroups them in HF order when it parses the state.

## Latent, looped and indexed caches

Three optional fields describe the cache of GLM-5.4 (`glm_loop`). They are omitted when unused, and a v1 reader without them refuses the stream.

- `latent: true`: MLA. K holds the compressed latent (`head_dim` = `kv_lora_rank`) and V the rotary key (`head_dim_v` = `qk_rope_head_dim`), with `n_head_kv` 1.
- `loop: {"start", "end", "count", "window"}`: KV layer `i` is the `i`-th layer *executed*, so layers `[start, end)` appear once per pass and `kv_layers` stays empty. The first pass sends every token. Later passes send only their last `window` tokens, and their CHUNK frames tile `[n_tokens − window, n_tokens)`.
- `index: {"layers", "dim", "fmt"}`: each listed KV layer also sends tensor 2, the keys its sparse-attention indexer has cached: one head, `dim` wide, every token. A later query scores these keys to pick the tokens it attends to, so they cannot be left out.

Engines number the slots differently: Transformers uses the order of execution, as here, while llama.cpp puts the later passes' windows after all stored layers. An adapter maps them. Such a cache moves whole: layer slices and the two-segment prefix handoff are refused.

## Lossless translations

| From → to | Exact? | Why |
|---|---|---|
| any element type, `ggml_llama_permuted` ↔ `hf` | bytes moved, values identical | a fixed per-head permutation |
| `q8_0` (`hf`, no rotation) → `mlx_affine` 8-bit, group 32, f32 scales | values identical | `s = d`, `b = −128d`, `q_u = q + 128`; `d·q_u` fits float32. Measured on all 48 KV tensors of Qwen2.5-0.5B (`receipts/2026-12-08-qwen25-q8_0-passthrough/`) |
| the same with f16 scales | blocks identical, values rounded by MLX | MLX evaluates `s·q_u` in float16 |
| `mlx_affine` 8-bit with `b = −128s`, f16-representable `s` → `q8_0` | blocks identical | inverse of the row above |
| `q8_0` (no rotation) → `f32`, or `f16` | `f32` values identical; `f16` rounded once | `d·q` fits float32; a float16 product of an int8 code and an f16 scale rounds that exact value once. The MLX decode node builds its cache this way on the GPU (`xkv/engines/mlx_cache.py`) |
| `f8e4m3` → `f16`/`f32` | values identical when `scale = 1` | every E4M3 value is an f16 value |
| vLLM paged layer (`f16`, `bf16`, `fp8`) ↔ same encoding | bytes identical | `gather` and `scatter` copy elements; fp8 keeps the layer's `k_scale` / `v_scale` |
| `q8_0` with `hadamard` or `ggml_llama_permuted` → `mlx_affine` | no | blocks span permuted or rotated values: decode, then requantize |
| any → narrower type (`f32→f16`, `→bf16`, `→q8_0`, `→f8e4m3`) | no | rounding; the receiver chooses it |

## Cost

Wire bytes per chunk are `24 + 16 + payload` (`xkv.wire.chunk_frame_bytes`). `xkv.costmodel` gives exact stream sizes and a virtual-clock schedule: layer `l` leaves once prefill has computed it and the link is free. The decoder waits `exposed_s` after prefill ends.
