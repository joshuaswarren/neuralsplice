"""Ling-3.3-flash checkpoint geometry and RePAC preflight.

Sources: inclusionAI/Ling-3.3-flash revision dc830a57 (config/weight inventory),
vLLM #77379 (CSA), and the vLLM Ling-3.3-flash serving recipe. This module
plans the published Block-FP8 pack with BF16 MLA and FP32 KDA state, no
speculation. It does not register a managed decoder or move engine caches.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

FAMILY = "ling_3_3_flash"
ARCH = "BailingMoeV3VLForConditionalGeneration"
WEIGHT_BYTES = 566_702_211_967  # complete checkpoint, including BF16 and FP8 scales
LAYER_GROUP = (1, 1, 1, 1, 1, 1, 1, 0) * 9  # producer: 1 = KDA, 0 = CSA
PROFILE_ONLY = "Ling-3.3-flash: RePAC/VRAM planning only; no qualified managed worker (use CUDA vLLM for execution)"


def matches(config: dict) -> bool:
    return (ARCH in config.get("architectures", ())
            and (config.get("model_type") == "bailing_moe_v3_vl" or config.get("model_type") == "bailing_hybrid")
            and config.get("num_hidden_layers") == len(LAYER_GROUP)
            and "index_compress_ratio" in config)


@dataclass(frozen=True)
class Layout:
    kda_layers: tuple[int, ...]
    csa_layers: tuple[int, ...]
    heads: int
    head_dim: int
    conv_kernel: int
    index_heads: int
    index_dim: int
    ratio: int
    topk_tokens: int
    safe_gate_lower_bound: float
    mla_width: int
    mrope: bool
    context_limit: int
    weight_block: tuple[int, int]

    @classmethod
    def from_config(cls, config: dict) -> Layout:
        flags = tuple(config["layer_group_size"])
        if flags != LAYER_GROUP:
            raise ValueError("Ling-3.3-flash requires 72 layers in nine groups of 7 KDA + 1 CSA")
        quant = config["quantization_config"]
        if (quant.get("quant_method"), quant.get("fmt"), tuple(quant.get("weight_block_size", ()))) != (
            "fp8", "e4m3", (128, 128)
        ):
            raise ValueError("Ling-3.3-flash planner requires the 128x128 E4M3 Block-FP8 checkpoint")
        if (config.get("index_n_heads"), config.get("index_compress_ratio"), config.get("index_topk")) != (32, 4, 2048):
            raise ValueError("Ling-3.3-flash requires the 32-head, ratio-4, top-2048 CSA indexer")
        if config.get("kda_safe_gate") is not True or config.get("kda_lower_bound") != -5.0:
            raise ValueError("Ling-3.3-flash requires the KDA safe gate with lower bound -5.0")
        return cls(tuple(i for i, flag in enumerate(flags) if flag),
                   tuple(i for i, flag in enumerate(flags) if not flag),
                   config["num_attention_heads"], config["head_dim"], config["short_conv_kernel_size"],
                   config["index_n_heads"], config["index_head_dim"], config["index_compress_ratio"],
                   config["index_topk"], config["kda_lower_bound"], config["kv_lora_rank"] + config["qk_rope_head_dim"],
                   bool(config.get("mrope_section")), config["max_position_embeddings"], (128, 128))

    @property
    def index_topk_groups(self) -> int:
        return self.topk_tokens // self.ratio

    @property
    def state_bytes_per_slot(self) -> int:
        # vLLM defaults: FP32 [heads, K, V] and BF16 short-conv history
        # for Q/K/V (kernel-1 rows, no lookahead).
        channels = self.heads * self.head_dim
        return len(self.kda_layers) * (4 * channels * self.head_dim + 2 * 3 * channels * (self.conv_kernel - 1))

    @property
    def ring_bytes_per_sequence(self) -> int:
        # Raw key + gate, BF16; three optional int64 MRoPE positions.
        row_bytes = 2 * (2 * self.index_dim) + (3 * 8 if self.mrope else 0)
        return len(self.csa_layers) * self.ratio * row_bytes


def profile_fields(config: dict, layout: Layout) -> dict:
    """Estimate language-trunk parameters; weight admission uses disk bytes, not this estimate."""
    hidden, vocab = config["hidden_size"], config["vocab_size"]
    inter, experts = config["intermediate_size"], config["num_experts"]
    top_k, moe_width = config["num_experts_per_tok"], config["moe_intermediate_size"]
    shared = config["num_shared_experts"] * config["moe_shared_expert_intermediate_size"]
    depth, dense = len(LAYER_GROUP), config["first_k_dense_replace"]
    q_rank, kv_rank = config["q_lora_rank"], config["kv_lora_rank"]
    nope, rope, v_dim = (config[k] for k in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"))
    heads, width = layout.heads, layout.heads * layout.head_dim
    kda = 6 * hidden * width + hidden * heads + 3 * width * layout.conv_kernel
    csa = hidden * q_rank + q_rank * heads * (nope + rope) + hidden * layout.mla_width
    csa += heads * kv_rank * (nope + v_dim) + hidden * heads * (v_dim + 1)
    csa += q_rank * layout.index_heads * layout.index_dim + hidden * (2 * layout.index_dim + layout.index_heads)
    common = hidden * vocab * (1 if config.get("tie_word_embeddings") else 2)
    common += len(layout.kda_layers) * kda + len(layout.csa_layers) * csa
    common += 3 * hidden * (dense * inter + (depth - dense) * shared)
    routed = (depth - dense) * 3 * hidden * moe_width
    return dict(n_layers=depth, attention_layers=len(layout.csa_layers), kv_layers=len(layout.csa_layers),
                recurrent_layers=len(layout.kda_layers), recurrent_state=True, context_length=layout.context_limit,
                hidden=hidden, vocab=vocab, n_kv=1, head_dim=layout.head_dim, head_dim_v=v_dim,
                intermediate=inter, is_moe=True, moe_layers=depth - dense, num_experts=experts, top_k=top_k,
                dense_prefix_layers=dense, moe_intermediate=moe_width, shared_intermediate=shared,
                dsa_top_k=layout.topk_tokens, quant_name="block-fp8-e4m3", quant_bits=8,
                params_total=(common + routed * experts) / 1e9, params_active=(common + routed * top_k) / 1e9)


@dataclass(frozen=True)
class PrefixRoute:
    reuse_tokens: int
    replay_tokens: int
    csa_kv_layers: tuple[int, ...]
    kda_state_layers: tuple[int, ...]


def route_prefix(layout: Layout, shared_tokens: int, *, kv_tokens: Mapping[int, int],
                 index_groups: Mapping[int, int], state_checkpoints: Mapping[int, Collection[int]],
                 alignment: int = 4) -> PrefixRoute:
    """Pick one common, aligned prefix on the same model/token stream.

    The caller supplies the exact common-token prefix and contiguous cache
    coverage per physical layer. A CSA layer needs both latent KV and closed
    index groups; every KDA layer needs a conv+delta snapshot at the exact same
    position. Never reuse KV beyond the state checkpoint or restore the nearest
    *later* state. The request-private raw ring starts empty at a group boundary.
    Use the engine's resolved hit alignment if it exceeds the CSA ratio.
    """
    if shared_tokens < 0 or alignment <= 0 or alignment % layout.ratio:
        raise ValueError("RePAC requires a nonnegative prefix and alignment divisible by the CSA ratio")
    ceiling = min(shared_tokens, *(kv_tokens.get(i, 0) for i in layout.csa_layers),
                  *(layout.ratio * index_groups.get(i, 0) for i in layout.csa_layers))
    ready = set.intersection(*(set(state_checkpoints.get(i, ())) for i in layout.kda_layers))
    hit = max((p for p in ready if 0 < p <= ceiling and p % alignment == 0), default=0)
    return PrefixRoute(hit, shared_tokens - hit, layout.csa_layers, layout.kda_layers)


@dataclass(frozen=True)
class Budget:
    context_tokens: int
    allocated_tokens_per_sequence: int
    live_sequences: int
    retained_checkpoints: int
    cached_pages: int
    weights_bytes: int
    weights_source: str
    headroom_bytes: int
    csa_kv_bytes: int
    csa_index_bytes: int
    csa_raw_ring_bytes: int
    kda_live_bytes: int
    kda_checkpoint_bytes: int
    total_bytes: int
    budget_bytes: int | None
    fits_budget: bool | None
    max_context_tokens: int | None


def plan_memory(layout: Layout, local_weight_bytes: int, *, context_tokens: int, live_sequences: int = 1,
                retained_checkpoints: int = 0, cached_pages: int = 0, page_tokens: int = 64,
                budget_bytes: int | None = None) -> Budget:
    """Aggregate preflight, not a per-rank fit guarantee.

    Logical BF16 MLA pages cover *every* token, not just index-selected
    tokens. Each completed index group has one FP8 key plus an FP32 scale.
    Raw rings are request-private. `cached_pages` counts additional resident
    pages across the prefix tree, once each (excluding live pages).
    Use the full pack's recorded size even with only metadata or partial
    shards. Reserve 20% of weights for loading/runtime slack, as in the vLLM
    recipe. Rank replication, packing, CUDA graphs and activation/vision
    peaks still require an engine-side memory profile.
    """
    if not 1 <= context_tokens <= layout.context_limit:
        raise ValueError(f"Ling-3.3-flash context must be 1..{layout.context_limit}")
    if page_tokens <= 0 or page_tokens % layout.ratio:
        raise ValueError("page tokens must be a positive multiple of the CSA ratio")
    if live_sequences < 1 or min(retained_checkpoints, cached_pages) < 0:
        raise ValueError("need at least one live sequence and nonnegative checkpoint/page counts")
    weights = max(WEIGHT_BYTES, local_weight_bytes)
    source = "local-shards" if local_weight_bytes >= WEIGHT_BYTES else "published-checkpoint"
    headroom = (weights + 4) // 5
    pages_each = (context_tokens + page_tokens - 1) // page_tokens
    pages = pages_each * live_sequences + cached_pages
    kv_per_page = len(layout.csa_layers) * page_tokens * layout.mla_width * 2
    index_per_page = len(layout.csa_layers) * (page_tokens // layout.ratio) * (layout.index_dim + 4)
    kv_bytes, index_bytes = pages * kv_per_page, pages * index_per_page
    ring_bytes = live_sequences * layout.ring_bytes_per_sequence
    live_bytes = live_sequences * layout.state_bytes_per_slot
    checkpoint_bytes = retained_checkpoints * layout.state_bytes_per_slot
    fixed = weights + headroom + ring_bytes + live_bytes + checkpoint_bytes
    total = fixed + kv_bytes + index_bytes
    max_tokens = None
    if budget_bytes is not None:
        per_page = kv_per_page + index_per_page
        budget_for_live_pages = budget_bytes - fixed - cached_pages * per_page
        pages_per_sequence = max(0, budget_for_live_pages // (live_sequences * per_page))
        max_tokens = min(layout.context_limit, pages_per_sequence * page_tokens)
    return Budget(context_tokens, pages_each * page_tokens, live_sequences, retained_checkpoints, cached_pages,
                  weights, source, headroom, kv_bytes, index_bytes, ring_bytes, live_bytes, checkpoint_bytes, total,
                  budget_bytes, None if budget_bytes is None else total <= budget_bytes, max_tokens)
