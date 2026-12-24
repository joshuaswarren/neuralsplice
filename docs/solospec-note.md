# Engineering note: SoloSpec in-engine self-speculation for our draft-worker problem

[NVIDIA SoloSpec](https://github.com/NVlabs/SoloSpec) (MIT; model weights under
per-adapter terms on their HF cards) turns a target LLM into its own draft
engine: a LoRA draft adapter proposes tokens in parallel while the frozen
target verifies them. Two modes: sequential (draft-then-verify passes) and
one-pass (verify the current chunk while drafting the next inside the same
forward pass). A LiteTree head selects which proposed branches survive
verification. No separate draft model, no extra KV cache — the draft rides
the target's own weights and cache throughout.

## The transferable design (3 pieces)

### 1. In-engine drafting — proposals ride the SAME cache
Classical speculative decoding pairs a small drafter with the target and
ships KV between them (our xkv-bridge exists for exactly this). SoloSpec
deletes the pair: the drafter is a LoRA on the target, so draft and verify
share weights and KV by construction. Our in-engine rows (MTPLX native-MTP
is the same shape) need no KV trim seam and no cross-engine handoff.

### 2. LiteTree branch selection —_verify keeps whole branches, not tokens
Drafts form a tree; verification accepts/rejects at branch granularity.
This is the lever our n-gram fallback lacks: n-grams propose linear
chains, so one bad token kills the whole draft. Branch-level acceptance
is why the reported acceptance rates hold at useful draft depths.

### 3. One-pass overlap — verification and drafting share one forward pass
The one-pass mode hides draft latency inside the verify pass. Our door's
metacontroller treats draft cost as additive (draft worker time + target
verify time); for a self-drafting engine that model double-counts. The
door-side correction is to stand down its own draft orchestration and let
the engine's internal overlap do the work (see Routing below).

## Routing (what this PR wires)

- **Discovery**: `solospec` engine family on SGLang's default `:30000`,
  detected per-URL via the served_by stamp or a `solospec` model id —
  never by port alone.
- **Capability**: `draft_verify` is in-engine; `kv_export`/`kv_import`
  are absent by design (same weights throughout — nothing to hand off).
  No external draft hook exists or is needed.
- **LSP1 draft/verify routing**: the door's metacontroller gains a
  `has_self_draft` capability. When the served engine self-drafts, the
  door runs monolith_direct (no n-gram fallback, no draft-worker
  pairing, no KV export) and the engine's internal speculation carries
  the speedup. The door arms the flag from the served model identity
  (`servesSelfDraft`: `solospec` or `fusespec` substring on
  `--model`/`--model-id`, mirroring the discovery rule). Door-side verification stays the
  authority for acceptance; the engine's internal accept is its own
  business.

## FuseSpec

[FuseSpec](https://arxiv.org/abs/2612.37709) is the same team's next step: one
forward pass verifies the current proposal and drafts up to M next ones, each
from a different guess of where the proposal will be accepted. NVIDIA plans to
serve it with a SGLang patch and to publish `nvidia/FuseSpec-*` checkpoints.

- **Discovery and routing** match SoloSpec: family `fusespec` on `:30000`, told
  apart by the served_by stamp or a `fusespec` model id. The door stands its own
  drafting down, so a FuseSpec engine is never drafted for twice.
- **Draft budget**: the paper's rule for choosing M and the proposal length from
  acceptance and measured latency (Eq. 9, 21-24) is ported in `draft_budget.zig`.
  [What it means on consumer cards](moe-verify-cost-model.md#how-many-next-round-drafts-pay)
  covers the numbers and the `--draft-budget` flag.

## Honest scoping (what this PR does NOT do)

- No GB200-class hardware exists on this fleet (the NVIDIA hosts are an RTX 3090
  and an ARM/Blackwell DGX Spark); the reference numbers (Qwen3.8-27B class)
  are NVIDIA's, not ours. Nothing here is benchmarked on our iron.
- No weights vendored: the LoRA adapters live upstream under their own
  terms; the code dependency is MIT (THIRD-PARTY.txt in-repo covers the
  patch files; none are imported here).
- No n-gram interplay tuning: a self-drafting engine behind door-side
  n-gram speculation would double-speculate. The `has_self_draft` gate
  exists precisely to prevent that; the bandit re-probe path may still
  trial n-gram arms during exploration (bounded, harmless, documented).
- The metacontroller action space is untouched (route monolith_direct
  already exists as action 0; trainer and bandit unchanged).

## Bottom line for our lanes
SoloSpec is the second in-engine-spec family on the bus (after MTPLX
native-MTP) and the first whose draft mechanism (diffusion-style parallel
propose + tree verify) maps cleanly onto our speculative-serving shape
without new KV plumbing. Discovery + capability + routing are live;
hardware proof waits on GB200-class iron.
