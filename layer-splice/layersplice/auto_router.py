"""Zero-flag dense-vs-MoE auto-router for LayerSplice.

Reads the model config (HF config.json or GGUF metadata) plus the live
worker/capability surface (adapters.SPECS spawnability + the canonical
manifests from tools/validate_capabilities.py) and picks one of:

  monolith    — one worker owns embed..lm_head on one engine
  specsplit   — verify-capable target worker + same-vocab draft worker
  split       — two workers over a layer-range boundary (memory-forced)

Default heuristic: try specsplit on dense ~14B+; --spec-k
allows a measured comparison below that threshold or on MoEs with a
compatible draft. Memory limits still take precedence.

Output is a splice-core plan.json ({session, channels, stages.argv})
validated against the canonical capability manifests via
stage_plan.validate_stage_plan, plus the matching `splice-core serve`
flags.

  python3 -m layersplice.auto_router --model /path/to/model \
      [--draft D] [--models-root DIR] [--budget-gb N] [--n-ctx N] \
      [--session S] [--emit-plan plan.json] [--json]

Ling-3.3-flash returns a preflight receipt instead of managed stages. Pass
--budget-gb for aggregate device bytes (decimal GB), --n-ctx for tokens per
sequence, and --ling-sequences/--ling-checkpoints for cache-pool sizing.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from . import adapters, checkout, gpu_budget, ling_flash, release_models, stage_plan

HERE = os.path.dirname(os.path.abspath(__file__))
SPECIAL_GGUF_FILE_TYPES = adapters.SPECIAL_GGUF_FILE_TYPES
LS_ROOT = str(checkout.LS_ROOT)
REPO_ROOT = os.path.dirname(LS_ROOT)

# ---------------------------------------------------------------- model ----

EXPERT_KEYS = ("num_experts", "n_routed_experts", "num_local_experts")
TOPK_KEYS = ("num_experts_per_tok", "num_experts_per_token", "moe_top_k",
             "num_selected_experts")
DENSE_PREFIX_KEYS = ("first_k_dense_replace", "first_k_dense")


@dataclass
class ModelProfile:
    path: str
    fmt: str                       # hf | gguf
    arch: str = ""
    model_type: str = ""
    n_layers: int = 0
    hidden: int = 0
    vocab: int = 0
    n_kv: int = 0
    head_dim: int = 0
    intermediate: int = 0
    is_moe: bool = False
    num_experts: int = 0
    top_k: int = 0
    moe_intermediate: int = 0
    shared_intermediate: int = 0
    dense_prefix_layers: int = 0
    params_total: float = 0.0      # billions
    params_active: float = 0.0     # billions per token
    quant_bits: float = 0.0
    quant_name: str = ""
    size_bytes: int = 0
    layer_bytes: tuple[int, ...] = ()  # measured blk.N tensor extents, in physical order
    tokenizer_fp: str = ""         # hash for same-vocab draft matching
    head_dim_v: int = 0
    rope_theta: float = 0.0
    nextn_layers: int = 0
    attention_layers: int = 0
    attention_mask: tuple[bool, ...] = ()  # physical trunk, True for full attention, False for GDP
    kv_layers: int = 0            # strata: layers that hold a K/V pool (QSA is_full); 0 = use attention_layers/n_layers
    kv_head_dim: int = 0          # strata: K/V element width (QSA 256); 0 = use head_dim
    sliding_layers: int = 0
    recurrent_layers: int = 0
    recurrent_state: bool = False  # GGUF recurrent mask or SSM, RWKV or short-convolution state
    recurrent_bytes: int = 0       # fixed state per sequence, independent of KV precision/context
    moe_layers: int = 0
    dsa_top_k: int = 0
    profile_only: str = ""
    # looped trunk (inkling2_loop, GLM-5.4): physical layers
    # [loop_start, loop_end) run loop_count passes; n_layers is the
    # EXPANDED logical count (llama.cpp expands cache slots, not weights)
    loop_start: int = 0
    loop_end: int = 0
    loop_count: int = 0
    loop_window: int = 0           # tokens each later pass caches of its own (GLM-5.4); 0 = every token
    # MLA latent cache: elements per token per layer (latent + rotary key), and the DSA
    # indexer keys per token over the whole model. Zero: per-head K/V, no indexer cache.
    latent_kv: int = 0
    indexer_kv: int = 0
    # Embedded DFly2.1 draft head (hy_v4_flash packs): its layer count and the
    # speculative tokens per verify step. Zero: no loadable head declared.
    dfly_layers: int = 0
    dfly_tokens: int = 0
    file_type: int = -1            # GGUF general.file_type; zero means F32
    context_length: int = 0        # tokens a GGUF was trained for; 0 = unknown
    ling: ling_flash.Layout | None = None

    @property
    def is_recurrent(self) -> bool:
        """Some layers keep a running state instead of a K/V cache (Qwen4-exp, Qwen3-Next, Nemotron-style hybrids)."""
        cached = self.attention_layers + self.sliding_layers
        return (self.recurrent_state or self.recurrent_layers > 0
                or (not self.is_looped and 0 < cached < self.n_layers))

    @property
    def is_looped(self) -> bool:
        return self.loop_count > 1 and self.loop_end > self.loop_start

    @property
    def physical_layers(self) -> int:
        if not self.is_looped:
            return self.n_layers
        return self.n_layers - (self.loop_count - 1) * (self.loop_end - self.loop_start)

    @property
    def loop_span(self) -> tuple[int, int] | None:
        """Expanded layer range [lo, hi) the loop block occupies; every
        physical layer's passes live inside it."""
        if not self.is_looped:
            return None
        return (self.loop_start,
                self.loop_end + (self.loop_count - 1) * (self.loop_end - self.loop_start))

    def to_json(self):
        d = asdict(self)
        if self.ling is None:
            d.pop("ling")
        else:
            d["ling"]["index_topk_groups"] = self.ling.index_topk_groups
        d["params_total"] = round(self.params_total, 3)
        d["params_active"] = round(self.params_active, 3)
        return d


def _first(d: dict, keys, default=0):
    for k in keys:
        if isinstance(d.get(k), (int, float)) and d[k]:
            return d[k]
    return default


def _finite_float(text: str) -> float:
    """json.load parse_float hook: a literal that overflows to inf is refused
    here — int(inf) raises OverflowError, which no caller's except names."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite number {text!r}")
    return value


def _reject_constant(name: str):
    """json.load parse_constant hook: NaN/Infinity literals are refused."""
    raise ValueError(f"non-finite number {name!r}")


def estimate_params(cfg: dict) -> dict:
    """Dense/MoE param arithmetic from HF-style config fields. Returns the
    populated fields of ModelProfile (not path/fmt)."""
    if cfg.get("model_type") in release_models.FAMILIES:
        return release_models.estimate(cfg)
    L = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0)
    H = int(cfg.get("hidden_size") or cfg.get("n_embd") or 0)
    V = int(cfg.get("vocab_size") or 0)
    n_kv = int(cfg.get("num_key_value_heads") or
               cfg.get("num_attention_heads") or 0)
    heads = int(cfg.get("num_attention_heads") or 0)
    hd = int(cfg.get("head_dim") or (H // heads if heads else 0))
    inter = int(cfg.get("intermediate_size") or 0)

    n_exp = int(_first(cfg, EXPERT_KEYS))
    top_k = int(_first(cfg, TOPK_KEYS))
    moe_i = int(cfg.get("moe_intermediate_size") or
                (inter if n_exp else 0))
    # shared experts: either an explicit size or a count x moe width
    shr_i = int(cfg.get("shared_expert_intermediate_size") or 0)
    if not shr_i and cfg.get("n_shared_experts"):
        shr_i = int(cfg["n_shared_experts"]) * moe_i
    dense_pre = int(_first(cfg, DENSE_PREFIX_KEYS))
    mlp_types = cfg.get("mlp_layer_types")
    if not dense_pre and isinstance(mlp_types, list):
        # Per-layer dense/sparse FFN tags (hy_v4_flash) rather than a named
        # prefix count.
        dense_pre = sum(1 for t in mlp_types[:L] if t == "dense")

    is_moe = n_exp > 0
    if cfg.get("kv_source_layer_ids") or cfg.get("compress_ratios"):
        # Shared-latent MLA (deepseek_v41): low-rank q, one kv_proj to
        # the shared latent, block-diagonal o. Not per-head KV: the
        # dense fallback below prices ~2.7x too much attention here.
        qlr = int(cfg.get("q_lora_rank") or 0)
        olr = int(cfg.get("o_lora_rank") or 0)
        ngroups = int(cfg.get("o_groups") or 1)
        attn = H * qlr + qlr * heads * hd  # q_a + q_b
        attn += H * hd  # kv_proj to the shared latent
        attn += heads * hd * olr + ngroups * olr * H  # block-diag o_a + o_b
    elif cfg.get("kv_lora_rank"):
        # MLA (deepseek_v2/v3): low-rank q/kv projections, not per-head KV
        qlr = int(cfg.get("q_lora_rank") or 0)
        klr = int(cfg["kv_lora_rank"])
        qk_nope = int(cfg.get("qk_nope_head_dim") or hd)
        qk_rope = int(cfg.get("qk_rope_head_dim") or 0)
        v_hd = int(cfg.get("v_head_dim") or hd)
        attn = ((H * qlr + qlr * heads * (qk_nope + qk_rope)) if qlr
                else H * heads * (qk_nope + qk_rope))
        attn += H * (klr + qk_rope)          # compressed kv down-proj
        attn += klr * heads * (qk_nope + v_hd)  # kv up-proj
        attn += heads * v_hd * H             # o-proj
    else:
        attn = H * (heads * hd) + 2 * H * (n_kv * hd) + (heads * hd) * H
    mlp_dense = 3 * H * inter
    mlp_moe_full = 3 * H * (n_exp * moe_i + shr_i)
    mlp_moe_act = 3 * H * (top_k * moe_i + shr_i)

    moe_layers = max(0, L - dense_pre) if is_moe else 0
    dense_layers = L - moe_layers
    embed = V * H * (1 if cfg.get("tie_word_embeddings", True) else 2)

    total = embed + L * attn + dense_layers * mlp_dense \
        + moe_layers * mlp_moe_full
    active = embed + L * attn + dense_layers * mlp_dense \
        + moe_layers * mlp_moe_act
    if cfg.get("model_type") == "glm_loop":
        # Later passes re-run the same weights: no new parameters, but more work per token.
        active += (int(cfg["loop_cycles"]) - 1) * int(cfg["loop_layers"]) * (attn + mlp_moe_act)

    return {
        "n_layers": L, "hidden": H, "vocab": V, "n_kv": n_kv,
        "head_dim": hd, "intermediate": inter, "is_moe": is_moe,
        "num_experts": n_exp, "top_k": top_k,
        "moe_intermediate": moe_i, "shared_intermediate": shr_i,
        "dense_prefix_layers": dense_pre,
        "params_total": total / 1e9, "params_active": active / 1e9,
    }


def _tok_fp(path: str) -> str:
    """Tokenizer fingerprint for draft-vocab matching."""
    for name in ("tokenizer.json", "tokenizer.model", "tekken.json"):
        p = os.path.join(path, name)
        if os.path.isfile(p):
            h = hashlib.sha1()
            with open(p, "rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    h.update(blk)
            return h.hexdigest()
    return ""


def profile_hf(path: str) -> ModelProfile:
    cfg_p = os.path.join(path, "config.json")
    params_only = not os.path.isfile(cfg_p)
    if params_only:
        cfg_p = os.path.join(path, "params.json")
    with open(cfg_p) as f:
        cfg = json.load(f, parse_float=_finite_float, parse_constant=_reject_constant)
    if not isinstance(cfg, dict):
        raise ValueError("expected a model config object")
    # composite configs (VLM wrappers etc.) carry the LM under text_config
    if isinstance(cfg.get("text_config"), dict):
        cfg = {**cfg, **cfg["text_config"]}
    cfg = release_models.normalize_hf(cfg, path)
    if params_only and cfg.get("model_type") not in release_models.NANO:
        raise ValueError("unsupported params.json layout")
    p = ModelProfile(path=path, fmt="hf",
                     arch=(cfg.get("architectures") or [cfg.get("model_type", "")])[0],
                     profile_only="native params.json needs a compatible conversion" if params_only else "",
                     model_type=cfg.get("model_type", ""),
                     size_bytes=sum(os.path.getsize(g)
                                    for g in glob.glob(
                                        os.path.join(path, "**", "*.safetensors"),
                                        recursive=True)),
                     tokenizer_fp=_tok_fp(path))
    if ling_flash.matches(cfg):
        p.ling = ling_flash.Layout.from_config(cfg)
        p.model_type = ling_flash.FAMILY
        p.profile_only = ling_flash.PROFILE_ONLY
        for k, v in ling_flash.profile_fields(cfg, p.ling).items():
            setattr(p, k, v)
        return p
    for k, v in estimate_params(cfg).items():
        setattr(p, k, v)
    qc = cfg.get("quantization_config") or {}
    if p.model_type == "glm_loop":
        for k, v in release_models.glm_loop(cfg).items():
            setattr(p, k, v)
        p.quant_name, p.quant_bits = release_models.hf_quant(qc)
    if p.model_type in release_models.NANO:
        qc = qc or cfg.get("quantization") or {}
        if not isinstance(qc, dict):
            raise ValueError("invalid Nano quantization config")
        if (cfg.get("moe", {}).get("experts_fake_quant") == "mxfp4"
                or qc.get("quant_method") == "mxfp4"):
            p.quant_bits = 4
    if p.model_type == "hy_v4_flash":
        types = cfg.get("layer_types")
        if isinstance(types, list) and len(types) == p.n_layers:
            # Every layer holds an MLA latent cache (TensorFold's
            # hy4_flash/deepseek_v41 "kv_cmpr + k_pe" state); sliding
            # layers window-cap it — the latent price path then
            # over-reserves, the safe direction.
            p.attention_layers = p.n_layers
            p.sliding_layers = types.count("sliding_attention")
        klr, rope = int(cfg.get("kv_lora_rank") or 0), int(cfg.get("qk_rope_head_dim") or 0)
        if klr and rope:
            p.latent_kv = klr + rope
        if topk := int(cfg.get("compressed_indexer_candidate_topk") or 0):
            p.dsa_top_k = topk
        if head := release_models.dfly_head(cfg):
            p.dfly_layers, p.dfly_tokens = head["layers"], head["tokens"]
    p.quant_bits = float(qc.get("bits") or qc.get("w_bit") or p.quant_bits)
    return p


# --- minimal GGUF metadata reader ---------------------------------------

_GGUF_CODES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
               6: "f", 7: "?", 10: "q", 11: "Q", 12: "d"}
_GGUF_SCALARS = {k: struct.Struct("<" + code) for k, code in _GGUF_CODES.items()}
_GGUF_HEADER = struct.Struct("<IIQQ")
_GGUF_ARRAY = struct.Struct("<IQ")
_GGUF_U64 = _GGUF_SCALARS[11]
_GGUF_U32 = _GGUF_SCALARS[4]
_GGUF_LAYOUT_SUFFIXES = (
    ".attention.head_count", ".attention.head_count_kv",
    ".attention.sliding_window_pattern", ".feed_forward_length",
    ".expert_feed_forward_length", ".target_layers",
    ".attention.recurrent_layers", ".attention.indexer.types",
)


def _gguf_str(data: mmap.mmap, off: int) -> tuple[str, int]:
    (n,) = _GGUF_U64.unpack_from(data, off)
    start = off + _GGUF_U64.size
    end = start + n
    if end > len(data):
        raise ValueError("truncated GGUF string")
    return data[start:end].decode("utf-8", "replace"), end


def read_gguf_meta(path: str, want_arrays: bool = False, *, directory: bool = False) -> dict:
    """Map the local GGUF read-only; touch metadata pages, not tensor data."""
    out = {}
    token_map = None
    token_count = 0
    read_length = _GGUF_U64.unpack_from
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        magic, _ver, _nt, n_kv = _GGUF_HEADER.unpack_from(data)
        if magic != 0x46554747:  # 'GGUF'
            raise ValueError(f"{path}: not a GGUF file")
        off = _GGUF_HEADER.size
        for _ in range(n_kv):
            key, off = _gguf_str(data, off)
            (ty,) = _GGUF_U32.unpack_from(data, off)
            off += _GGUF_U32.size
            if ty == 9:  # array
                ety, cnt = _GGUF_ARRAY.unpack_from(data, off)
                off += _GGUF_ARRAY.size
                if ety == 8:
                    start = off
                    if want_arrays:
                        values = []
                        for _ in range(cnt):
                            value, off = _gguf_str(data, off)
                            values.append(value)
                        out[key] = values
                    else:
                        # Walk the length fields; skip text (including merges)
                        # without allocating bytes or decoding UTF-8 per entry.
                        for _ in range(cnt):
                            off += _GGUF_U64.size + read_length(data, off)[0]
                        if off > len(data):
                            raise ValueError("truncated GGUF string")
                    if key == "tokenizer.ggml.tokens":
                        token_count = cnt
                        # The wire bytes are exactly the old sequence of length
                        # and token updates, including empty/non-UTF-8 tokens.
                        with memoryview(data)[start:off] as span:
                            token_map = hashlib.sha256(span)
                elif scalar := _GGUF_SCALARS.get(ety):
                    if want_arrays or key.endswith(_GGUF_LAYOUT_SUFFIXES):
                        values = struct.unpack_from(f"<{cnt}{_GGUF_CODES[ety]}", data, off)
                        if ety in (6, 12) and not all(map(math.isfinite, values)):
                            raise ValueError(f"{key}: non-finite GGUF metadata")
                        out[key] = list(values)
                    off += cnt * scalar.size
                else:
                    raise ValueError(f"gguf array elem type {ety}")
            elif ty == 8:
                out[key], off = _gguf_str(data, off)
            elif scalar := _GGUF_SCALARS.get(ty):
                (value,) = scalar.unpack_from(data, off)
                off += scalar.size
                if ty in (6, 12) and not math.isfinite(value):
                    raise ValueError(f"{key}: non-finite GGUF metadata")
                out[key] = value
            else:
                raise ValueError(f"unknown GGUF metadata type {ty}")
        if directory:
            out["_directory"] = off, _nt
    if token_map is not None:
        special = {k: v for k, v in out.items() if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        token_map.update(json.dumps(special, sort_keys=True).encode())
    out["_token_map"] = token_map.hexdigest() if token_map is not None else ""
    out["_token_count"] = token_count
    return out


def _nano_weights(files, meta, layers):
    """Read only GGUF tensor directories. A partial offload takes the *last*
    blocks, whose expert counts and quant mixes differ from the average.
    Consecutive tensor offsets include ggml block overhead and alignment,
    including when one layer's tensors span multiple files.
    """
    sizes = [0] * layers
    params = 0
    for i, path in enumerate(files):
        shard = meta if not i else read_gguf_meta(path, directory=True)
        if shard.get("split.no", i) != i or shard.get("split.count", len(files)) != len(files):
            raise ValueError(f"{path}: inconsistent GGUF split metadata")
        off, count = shard["_directory"]
        alignment = shard.get("general.alignment", 32)
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"{path}: invalid tensor alignment")
        entries = []
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for _ in range(count):
                name, off = _gguf_str(data, off)
                ndim, = _GGUF_U32.unpack_from(data, off)
                if not 1 <= ndim <= 4:
                    raise ValueError(f"{path}: invalid tensor rank")
                dims = struct.unpack_from(f"<{ndim}Q", data, off + 4)
                params += math.prod(dims)
                off += 4 + 8 * ndim + 4  # rank, dimensions, ggml_type
                start, = _GGUF_U64.unpack_from(data, off)
                off += 8
                entries.append((start, name))
            end = len(data) - (off + alignment - 1) // alignment * alignment
            for start, name in sorted(entries, reverse=True):
                if start >= end:
                    raise ValueError(f"{path}: invalid tensor offsets")
                match = re.match(r"blk\.(\d+)\.", name)
                if match and (layer := int(match[1])) < layers:
                    sizes[layer] += end - start
                end = start
    # Metadata-only profiles have no placement evidence. Never count a
    # missing block as free; fall back to the file-based estimate.
    return (tuple(sizes) if all(sizes) else ()), params


# Match llama.cpp's hybrid loaders when the GGUF omits the mask and
# full_attention_interval. MiniMax-01's converter also omits state sizes.
_DEFAULT_FULL_ATTN_INTERVAL = {"qwen4exp": 4, "qwen3next": 4, "minimax-01": 8}


def profile_gguf(path: str) -> ModelProfile:
    meta = read_gguf_meta(path, directory=True)
    files = [path]
    if (count := int(meta.get("split.count") or 0)) > 1:
        # The worker loads every file, so every file counts against a memory budget.
        files = gpu_budget.split_files(path)
        if len(files) != count:
            raise ValueError(f"{path}: one of {count} files of a split GGUF; "
                             f"open the first, NAME-00001-of-{count:05d}.gguf")
    raw_arch = meta.get("general.architecture", "")
    arch = release_models.canonical(raw_arch, f"{meta.get('general.name', '')} {path}")
    pfx = f"{raw_arch}." if raw_arch else ""
    fields = {k[len(pfx):]: v for k, v in meta.items() if k.startswith(pfx)}

    def g(k, default=0):
        value = fields.get(k, meta.get(k))
        if isinstance(value, list):
            # Unrecognized heterogeneous layouts have no scalar geometry.
            return value[0] if value and len(set(value)) == 1 else default
        return int(value or default)

    # llama_model_n_layer excludes auxiliary prediction blocks.
    nextn = g("nextn_predict_layers")
    if not 0 <= nextn <= g("block_count"):
        raise ValueError("invalid NextN layer count")
    extra = {}
    if arch in release_models.FAMILIES:
        extra = release_models.gguf_fields(arch, fields, g("block_count"), nextn)
    cfg = {
        **extra,
        "num_hidden_layers": g("block_count") - (0 if extra.get("dwarfstar") else nextn),
        "hidden_size": g("embedding_length"),
        "num_attention_heads": g("attention.head_count"),
        "num_key_value_heads": g("attention.head_count_kv"),
        "head_dim": g("attention.key_length"),
        "intermediate_size": g("feed_forward_length"),
        "num_experts": g("expert_count"),
        "num_experts_per_tok": g("expert_used_count"),
        "moe_intermediate_size": g("expert_feed_forward_length"),
        "n_shared_experts": g("expert_shared_count"),
        "first_k_dense_replace": g("leading_dense_block_count"),
        "vocab_size": meta["_token_count"] or g("vocab_size_unpadded") or g("vocab_size"),
    }
    if arch == "glm_loop":
        cfg.update(release_models.glm_loop_gguf(fields), model_type=arch, tie_word_embeddings=False)
        looped = release_models.glm_loop(cfg)
    p = ModelProfile(path=path, fmt="gguf", arch=arch, model_type=arch,
                     size_bytes=sum(map(os.path.getsize, files)), tokenizer_fp=meta["_token_map"], nextn_layers=nextn)
    if extra.get("dwarfstar"):
        if meta.get("tokenizer.ggml.pre", "tekken") != "tekken":
            raise ValueError("Mistral 5 Nano requires Tekken pre-tokenization")
        p.profile_only = "DwarfStar mistral5 layout needs a DwarfStar worker"
    for k, v in estimate_params(cfg).items():
        setattr(p, k, v)
    # Looped trunks (inkling2_loop, GLM-5.4) carry loop.start/end/count:
    # physical layers [start, end) re-run `count` passes. Any arch may ship
    # the keys; llama.cpp expands cache slots, not physical weights.
    start, end, passes = g("loop.start"), g("loop.end"), g("loop.count")
    if start or end or passes:
        if not (0 < start < end <= p.n_layers and passes >= 1):
            raise ValueError(f"invalid {arch} loop geometry")
        p.loop_start, p.loop_end, p.loop_count = start, end, passes
        if passes > 1:
            p.n_layers += (passes - 1) * (end - start)
        if arch == "glm_loop":
            for k, v in looped.items():
                setattr(p, k, v)
    # Masks describe physical trunk blocks, not loop passes or trailing NextN
    # blocks. llama.cpp may encode a uniform mask as a single bool.
    rec = fields.get("attention.recurrent_layers")
    mask = rec[:p.physical_layers] if isinstance(rec, list) else []
    # Even a short mask or an all-recurrent trunk (zero attention layers)
    # is positive evidence against unchecked native speculation.
    p.recurrent_state = (rec is True or any(mask)
                         or any(k.startswith(("ssm.", "wkv.", "shortconv.")) for k in fields))
    if not p.is_looped:
        if isinstance(rec, bool):
            p.attention_layers = 0 if rec else p.n_layers
        elif mask and len(mask) == p.n_layers:
            p.attention_layers = mask.count(False)
        elif not p.attention_layers:
            interval = int(g("full_attention_interval")
                           or _DEFAULT_FULL_ATTN_INTERVAL.get(arch, 0))
            if interval > 1:
                p.attention_layers = sum(
                    1 for i in range(p.n_layers) if (i + 1) % interval == 0)
    p.context_length = g("context_length")
    if arch == "hy_v4_flash":
        # kv_cmpr + k_pe per token per layer; DeepSeek-style GGUF keys.
        lat = g("attention.kv_lora_rank") + g("rope.dimension_count")
        if lat:
            p.latent_kv = lat
        if topk := g("attention.indexer.top_k") or g("compressed_indexer.candidate_topk"):
            p.dsa_top_k = topk
    p.head_dim_v = g("attention.value_length", p.head_dim)
    p.rope_theta = float(meta.get(pfx + "rope.freq_base", 0))
    if p.params_total <= 0 and p.size_bytes and cfg["num_hidden_layers"]:
        # last resort: infer weights size at ~2 bits slack-free lower bound
        pass
    p.file_type = int(meta.get("general.file_type", -1))
    _ftype_names = {
        0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
        10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
        15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS",
        20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S",
        25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M",
        30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 38: "MXFP4",
    }
    _ftype_bits = {
        0: 32, 1: 16, 7: 8, 10: 4.5, 12: 5, 14: 6, 15: 4, 18: 8,
        19: 6, 20: 4, 24: 4.5, 25: 4.5, 30: 4.25, 32: 16, 38: 4, 143: 1.75,
    }
    if p.file_type >= 0:
        p.quant_name = _ftype_names.get(p.file_type, "")
        p.quant_bits = _ftype_bits.get(p.file_type, 0)
    else:
        low_name = os.path.basename(path).lower()
        if "iq4_xs" in low_name or "iq4-xs" in low_name:
            p.quant_name = "IQ4_XS"
            p.quant_bits = 4.25
    if arch in release_models.NANO and not p.profile_only:
        p.layer_bytes, params = _nano_weights(files, meta, p.n_layers)
        # Unsloth Dynamic is a mix, not the uniform four bits implied by
        # general.file_type. Preserve that numeric type for loader gates.
        labels = (os.path.basename(path), meta.get("general.name"), meta.get("general.quantization"))
        if any(isinstance(s, str) and re.search(r"(?<![a-z0-9])ud[-_]q4_k_xl(?![a-z0-9])", s, re.I)
               for s in labels):
            p.quant_name = "UD-Q4_K_XL"
            p.quant_bits = 8 * p.size_bytes / (params or p.params_total * 1e9)
    return p


def is_iq4_xs(p: ModelProfile) -> bool:
    """True when a GGUF profile carries IQ4_XS weights (general.file_type 30 or filename)."""
    if p.fmt != "gguf":
        return False
    if p.file_type == 30 or p.quant_name.upper() == "IQ4_XS":
        return True
    low = os.path.basename(p.path).lower()
    return p.file_type == -1 and ("iq4_xs" in low or "iq4-xs" in low)


def profile_strata(path: str) -> ModelProfile:
    """Profile a .strata v1.x container (Qwen4-35B-A3B Q4Lite pack)."""
    with open(path, "rb") as f:
        magic = f.read(7)
    if magic != b"STRATA\x00":
        raise ValueError(f"{path}: not a .strata file")
    size = os.path.getsize(path)
    return ModelProfile(
        path=path, fmt="strata", arch="qwen4exp", model_type="qwen4_moe",
        n_layers=40, hidden=2048, vocab=248320, n_kv=2, head_dim=128,
        # Qwen4-35B Q4Lite KV cache geometry (pinned SDK q4_manifest.hpp:
        # 2 KV heads x 256; only is_full QSA layers hold a K/V pool —
        # 10 QSA + 30 GDN, native/test_q4_prefix.cpp).
        kv_layers=10, kv_head_dim=256,
        intermediate=512, is_moe=True, num_experts=256, top_k=8,
        moe_intermediate=512, shared_intermediate=512,
        params_total=35.0, params_active=3.0, quant_bits=2.5,
        size_bytes=size,
    )


def profile_model(path: str) -> ModelProfile:
    if os.path.isdir(path):
        return profile_hf(path)
    if path.endswith(".gguf"):
        return profile_gguf(path)
    if path.endswith(".strata"):
        return profile_strata(path)
    try:
        with open(path, "rb") as f:
            head = f.read(7)
        if head[:4] == b"GGUF":
            return profile_gguf(path)
        if head == b"STRATA\x00":
            return profile_strata(path)
    except OSError:
        pass
    raise ValueError(f"{path}: not an HF dir, .gguf or .strata")


# ---------------------------------------------------------- draft probe ----

def _family(arch: str) -> str:
    a = (arch or "").lower()
    for fam in ("qwen3moe", "qwen3", "qwen2", "llama", "mistral", "mixtral",
                "deepseek", "gptoss", "phi", "gemma"):
        if fam in a.replace("_", ""):
            return fam
    return a.split("_")[0]


def compatible_draft(target: ModelProfile, draft: ModelProfile) -> bool:
    release = target.model_type in release_models.FAMILIES or draft.model_type in release_models.FAMILIES
    return (not draft.profile_only and draft.fmt == target.fmt and draft.n_layers > 0
            and draft.vocab > 0 and draft.vocab == target.vocab
            and (draft.model_type == target.model_type if release else _family(draft.arch) == _family(target.arch))
            and (bool(target.tokenizer_fp) or (not release and target.fmt != "gguf"))
            and target.tokenizer_fp == draft.tokenizer_fp)


def discover_draft(target: ModelProfile, roots: list, explicit: str = "") -> str:
    """Find a same-family, same-vocab, smaller dense model for spec draft.
    Draft must share the target tokenizer: vocab_size equal + tokenizer
    fingerprint equal. GGUF requires an actual token map."""
    if explicit:
        draft = profile_model(explicit)
        if not compatible_draft(target, draft):
            raise ValueError("incompatible draft format, architecture or tokenizer")
        return explicit
    cands = []
    seen = set()
    for root in roots:
        for e in sorted(glob.glob(os.path.join(root, "*"))):
            if e in seen or e == target.path:
                continue
            seen.add(e)
            try:
                p = profile_model(e)
            except Exception:
                continue
            if not compatible_draft(target, p):
                continue
            if p.is_moe or p.params_active <= 0:
                continue
            if p.params_active >= target.params_active * 0.5:
                continue  # a draft must be much smaller
            cands.append(p)
    if not cands:
        return ""
    cands.sort(key=lambda p: p.params_active)
    return cands[0].path  # cheapest draft first


# --------------------------------------------------------- engines ---------

# python workers that require mlx in their interpreter
_MLX_WORKER_NAMES = {"worker_mlx.py", "worker_phosphene.py"}


def _py_imports(py: str, module: str, path: str = "", timeout: float = 30) -> bool:
    env = None
    if path:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            p for p in (path, os.environ.get("PYTHONPATH", "")) if p))
    try:
        return subprocess.run(
            [py, "-c", f"import {module}"], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env=env, timeout=timeout).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _probe_bin_capability_details(binp: str, timeout: float = 5.0) -> tuple[bool, bool, tuple[str, ...]]:
    """Query a native worker binary's --capabilities manifest.

    Returns (linked_engine, verify_supported, kv_precisions). A protocol-only build built
    without its engine SDK reports `engine_bind=none ...` and `cap=verify stub`
    and exits 1 on start, so it must never be treated as spawnable or
    verify-capable.
    """
    exe = binp if os.path.isfile(binp) else shutil.which(binp)
    if not exe or not os.access(exe, os.X_OK):
        return False, False, ()
    try:
        proc = subprocess.run(
            [exe, "--capabilities"], stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return False, False, ()
    if proc.returncode != 0:
        return False, False, ()
    engine_bind = ""
    verify_cap = ""
    kv_cap = ""
    for line in proc.stdout.splitlines():
        s = line.strip()
        if s.startswith("engine_bind="):
            engine_bind = s.split("=", 1)[1].strip()
        elif s.startswith("cap=verify"):
            parts = s.split(None, 1)
            verify_cap = parts[1].strip() if len(parts) > 1 else ""
        elif s.startswith("cap=kv_precision"):
            parts = s.split(None, 1)
            kv_cap = parts[1].strip() if len(parts) > 1 else ""
    linked = engine_bind.startswith("linked")
    verify_ok = linked and verify_cap.startswith("supported")
    kv_precisions: list[str] = []
    if linked and kv_cap.startswith("supported"):
        low = kv_cap.lower()
        for prec in ("fp16", "int8"):
            if prec in low:
                kv_precisions.append(prec)
    elif linked:
        kv_precisions.append("fp16")
    return linked, verify_ok, tuple(kv_precisions)


def _probe_bin_capabilities(binp: str, timeout: float = 5.0) -> tuple[bool, bool]:
    linked, verify_ok, _kv = _probe_bin_capability_details(binp, timeout=timeout)
    return linked, verify_ok


def _probe_llama_kv(binp: str, timeout: float = 5.0) -> tuple[str, ...]:
    """KV precisions ls-worker-llamacpp accepts. Builds from before the
    --cache-type flags exit with "unknown arg" on them; current builds parse
    the flag and stop at the required-argument check, before any model load."""
    exe = binp if os.path.isfile(binp) else shutil.which(binp)
    try:
        proc = subprocess.run(
            [exe or binp, "--cache-type-k", "q8_0"], stdin=subprocess.DEVNULL,
            capture_output=True, text=True, errors="replace", timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return ("fp16", "int8")  # unrunnable binaries fail at spawn, as before
    return ("fp16",) if "unknown arg" in proc.stderr else ("fp16", "int8")


def _probe_sandrunes_abi(binp: str) -> bool:
    try:
        exe = binp if os.path.isfile(binp) else shutil.which(binp)
        result = subprocess.run([exe or binp, "--sandrunes-abi"], stdin=subprocess.DEVNULL,
                                capture_output=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and result.stdout.strip() == b"1"


def probe_engines() -> dict:
    """{engine: {'spawnable': bool, 'kind': 'bin'|'py', 'verify': bool}}.
    Spawnable = the binary (or python + worker script) actually exists here
    or via its LS_* override (and, for binaries that ship protocol-only
    SDK-free builds, reports a linked engine binding via --capabilities).
    `verify` = the adapter spec's fact that the worker answers FLAG_VERIFY
    with one argmax per row and rolls back on COMMIT, so the door may draft
    against it (n-gram or a draft worker) and every emitted token is still
    the target's argmax. It is not a manifest draft_verify claim: that still
    needs a managed receipt."""
    out = {}
    for eng, spec in adapters.SPECS.items():
        eu = eng.upper().replace("-", "_")
        binp = os.environ.get(f"LS_{eu}_BIN") or spec.get("bin")
        if binp:
            binp = adapters._resolve_bin(binp)
        bin_ok = bool(binp) and (os.path.isfile(binp)
                                 or shutil.which(binp) is not None)
        py = os.path.expanduser(
            os.environ.get(f"LS_{eu}_PY") or spec.get("py")
            or sys.executable)
        worker = os.environ.get(f"LS_{eu}_WORKER") or spec.get("worker")
        ok = bin_ok or \
            bool(py and worker and os.path.isfile(py)
                 and os.path.isfile(worker))
        verify = bool(spec.get("verify"))
        kv_precisions: tuple[str, ...] = ("fp16", "int8") if eng in ("llamacpp", "llamacpp-cpu") else ("fp16",)
        if bin_ok and spec.get("bin") in ("ls-worker-llamacpp", "ls-worker-sandrune"):
            kv_precisions = _probe_llama_kv(binp)
        if spec.get("probe_capabilities"):
            if bin_ok and binp:
                ok, verify, kv_precisions = _probe_bin_capability_details(binp)
            else:
                ok, verify, kv_precisions = False, False, ()
        # An mlx-family worker spawns on the spec's interpreter; off macOS
        # mlx cannot exist there unless a venv carrying it is given, so a
        # spawn would die on ImportError. Probe the interpreter itself.
        if (ok and sys.platform != "darwin" and worker
                and os.path.basename(worker) in _MLX_WORKER_NAMES):
            ok = _py_imports(py, "mlx")
        # An engine package (oMLX) is missing on any platform unless installed.
        if ok and worker and spec.get("imports"):
            # An engine package pulls in its whole stack: 46s on a loaded x86 box.
            ok = _py_imports(py, spec["imports"],
                             os.environ.get(spec.get("path_env", ""), ""), timeout=180)
        out[eng] = {"spawnable": ok and not spec.get("manifest_only", False),
                    "kind": "bin" if binp else "py",
                    "verify": verify,
                    "kv_precisions": kv_precisions}
        if eng == "sandrune":
            abi_ok = bin_ok and _probe_sandrunes_abi(binp)
            out[eng].update(sandrunes_abi=abi_ok, verify=abi_ok)
    return out


def manifests(root: str, engines: list) -> dict:
    """Canonical capability manifests for the engines we might spawn, via
    tools/validate_capabilities.py (static extraction — no engine SDK or
    model needed)."""
    import importlib.util
    vc_path = os.path.join(root, "layer-splice", "tools",
                           "validate_capabilities.py")
    spec = importlib.util.spec_from_file_location("validate_capabilities",
                                                  vc_path)
    vc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vc)
    name2eng = {"llama.cpp": "llamacpp", "sandrune": "sandrune",
                "omarchy-mlx": "omarchy-mlx", "mlx / mlx-lm": "mlx-lm",
                "mlx-serve": "mlxserve-native",
                "oMLX": "omlx", "vLLM": "vllm", "SGLang": "sglang",
                "emmy": "emmy", "Phosphene": "phosphene",
                "TensorFold": "tensorfold", "Strata": "strata",
                "splash": "splash", "nanoattention": "nanoattention",
                "yasakani": "yasakani"}
    mans = {}
    for _row, eng_key, _rel, probe in vc.adapters(root):
        canon = name2eng.get(eng_key)
        if canon not in engines:
            continue
        raw, _kind, _err = probe()
        if raw:
            mans[canon] = vc.canonicalize(canon, raw)
    return mans


# ------------------------------------------------------------ decision -----

# A looped MoE layer routes top_k afresh on every pass over the same physical
# expert bank, so the unique experts one token touches on a physical layer is
# more than top_k but far less than count*top_k — the measured footprint is
# ~1.75x k per layer per token (Inkling-2-Mini / GLM-5.4 receipts). The hot
# expert working set must cover it or later passes thrash cold experts.
LOOPED_UNIQUE_FACTOR = 1.75


def expert_working_set(p: ModelProfile) -> int:
    """Unique experts a token touches per physical layer -> hot slots needed
    for full residency across all of that layer's looped passes."""
    if not (p.is_moe and p.top_k > 0 and p.num_experts > 0):
        return 0
    need = p.top_k * LOOPED_UNIQUE_FACTOR if p.is_looped else p.top_k
    return min(p.num_experts, math.ceil(need))


def legal_split_cut(p: ModelProfile, want: int) -> int:
    """Nearest layer cut to `want` that keeps every physical layer's looped
    passes on one node.

    Expanded layer j's pass p lives at j + p*(loop_end-loop_start), so a cut
    strictly inside (loop_start, expanded_end) always strands at least one
    physical layer's passes across nodes — its expert bank would need to be
    resident (and hot) on both, which is the cross-node thrash the
    co-location rule exists to prevent. A `want` already outside that span
    is legal as-is and passes through unchanged.
    """
    want = max(1, min(want, p.n_layers - 1))
    if not p.is_looped:
        return want
    lo, hi = p.loop_span
    if want <= lo or want >= hi:
        return want
    cands = [c for c in (lo, hi) if 0 < c < p.n_layers]
    if not cands:
        raise ValueError(
            f"{p.model_type}: the looped trunk spans the whole model — no "
            "interior cut keeps every physical layer's passes on one node")
    return min(cands, key=lambda c: (abs(c - want), c))


DENSE_SPEC_MIN_B = 14.0     # measured boundary: spec pays at dense 14B+
# params_total is an estimate — marketed 14B models compute to ~13.9;
# compare with slack so the boundary includes the models it was
# measured on rather than rejecting them on rounding
DENSE_SPEC_MIN_B_ACTUAL = 13.5
MOE_SPEC_MAX_ACTIVE_B = 6.0  # fast-active MoEs stay in-process


@dataclass
class Route:
    mode: str                       # monolith | specsplit | split
    engine: str = ""
    draft_model: str = ""
    draft_engine: str = ""
    spec_k: int = 0
    cut: int = 0
    stages: list = field(default_factory=list)
    reasons: list = field(default_factory=list)
    serve: dict = field(default_factory=dict)
    verify: bool = False            # the target worker can verify door drafts


def _weight_gb(p: ModelProfile) -> float:
    if p.size_bytes:
        return p.size_bytes / 1e9
    bits = p.quant_bits or 4.5
    return p.params_total * bits / 8.0


def decide(p: ModelProfile, engines: dict, draft_path: str = "",
           budget_gb: float = 0.0, spec_k: int = 0) -> Route:
    """Pick monolith / specsplit / split from the model profile plus which
    engines can actually spawn here."""
    spawn = [e for e, i in engines.items() if i["spawnable"]]
    r = Route(mode="monolith")
    if p.profile_only:
        r.reasons.append(p.profile_only)
        return r
    nano = p.fmt == "gguf" and p.model_type in release_models.NANO
    whole_only = (p.model_type in release_models.FAMILIES
                  or p.model_type in release_models.ROUTED_WHOLE
                  or p.file_type in SPECIAL_GGUF_FILE_TYPES)
    # drop engines whose spec pins a model_types set the pack fails — the
    # worker would spawn, die on parse, and leave requests hanging
    keep = []
    for e in spawn:
        spec = adapters.SPECS.get(e, {})
        fts = spec.get("file_types", ())
        if p.fmt == "gguf" and p.file_type in SPECIAL_GGUF_FILE_TYPES:
            if p.file_type not in fts:
                r.reasons.append(
                    f"{e} skipped: general.file_type={p.file_type} needs its "
                    "dedicated fork worker")
                continue
        elif fts:
            r.reasons.append(
                f"{e} skipped: its worker only loads general.file_type "
                f"{sorted(fts)}, this pack is {p.file_type}")
            continue
        # SandRunes has the folded Nano loader, not blanket support for
        # every whole-model family. Its worker's VERIFY capability is separate.
        if (whole_only and e not in adapters.WHOLE_MODEL_WORKERS.get(p.fmt, ())
                and not (nano and e == "sandrune")):
            r.reasons.append(f"{e} skipped: no whole-model adapter for {p.model_type} ({p.fmt})")
            continue
        mts = spec.get("model_types")
        if mts and p.model_type and p.model_type not in mts:
            r.reasons.append(
                f"{e} skipped: model_type {p.model_type} not in "
                f"{sorted(mts)}")
            continue
        if p.fmt == "gguf" and spec.get("worker"):
            r.reasons.append(
                f"{e} skipped: gguf packs need a native llamacpp-family "
                f"worker, not an mlx python worker")
            continue
        if p.fmt != "gguf" and spec.get("gguf"):
            r.reasons.append(f"{e} skipped: its worker loads GGUF only, this pack is {p.fmt}")
            continue
        if p.fmt == "strata" and not spec.get("strata"):
            r.reasons.append(f"{e} skipped: .strata packs need a strata-q4 worker")
            continue
        if p.fmt != "strata" and spec.get("strata"):
            r.reasons.append(f"{e} skipped: its worker loads .strata only, this pack is {p.fmt}")
            continue
        keep.append(e)
    spawn = keep
    if not spawn:
        if p.fmt == "gguf" and p.file_type in SPECIAL_GGUF_FILE_TYPES:
            r.reasons.append(
                f"no spawnable worker decodes general.file_type={p.file_type} "
                "(PTQ1_0 and PQ2_0 need the PrismML worker ls-worker-prismml; build it "
                "or set LS_PRISMML_BIN)")
        else:
            r.reasons.append("no spawnable engines (adapters.SPECS paths or "
                             "LS_*_BIN/_PY env missing)")
        return r

    # prefer a verify-capable engine for the target; llamacpp family first
    # (native worker, FLAG_VERIFY proven), then mlx workers, then the rest
    def rank(e):
        if nano:
            return ({"llamacpp": 0, "sandrune": 1, "llamacpp-cpu": 2}.get(e, 3), e)
        if e.startswith("llamacpp"):
            return (0, e)
        if engines[e]["verify"]:
            return (1, e)
        return (2, e)

    eng = sorted(spawn, key=rank)[0]
    r.engine = eng
    r.verify = engines[eng]["verify"]
    w_gb = _weight_gb(p)

    if budget_gb and w_gb > budget_gb:
        if whole_only:
            raise ValueError(f"{p.model_type}: over budget and no qualified layer-range split")
        r.mode = "split"
        want = max(1, p.n_layers // 2)
        r.cut = legal_split_cut(p, want)
        if r.cut != want:
            r.reasons.append(
                f"cut {want}->{r.cut}: looped passes of a physical layer "
                f"stay resident on one node (no cross-node expert thrash)")
        r.reasons.append(
            f"weights ~{w_gb:.1f}GB exceed budget {budget_gb}GB "
            f"-> layer-range split at {r.cut}/{p.n_layers}")
        return r

    if p.is_moe and not (spec_k and draft_path):
        if p.params_active <= MOE_SPEC_MAX_ACTIVE_B:
            r.reasons.append(
                f"MoE, ~{p.params_active:.1f}B active/token: in-process "
                f"decode beats draft+verify overhead (measured boundary)")
        else:
            r.reasons.append(
                f"MoE, ~{p.params_active:.1f}B active/token: above the "
                f"fast-MoE band; staying monolith (no MoE draft candidate "
                f"at this size either)")
        return r

    if not spec_k and p.params_total < DENSE_SPEC_MIN_B_ACTUAL:
        r.reasons.append(
            f"dense ~{p.params_total:.1f}B < {DENSE_SPEC_MIN_B}B: decode "
            f"too cheap for spec to pay the verify round-trip")
        return r

    if not draft_path:
        r.reasons.append(
            f"dense ~{p.params_total:.1f}B but no same-family same-vocab "
            f"draft found -> monolith")
        return r

    if not engines[eng]["verify"]:
        r.reasons.append(
            f"dense ~{p.params_total:.1f}B: {eng} lacks FLAG_VERIFY -> "
            f"monolith")
        return r

    r.mode = "specsplit"
    r.draft_model = draft_path
    # A GGUF draft runs on the CPU llama.cpp worker; any other draft shares the target's engine.
    r.draft_engine = ("llamacpp-cpu" if eng.startswith("llamacpp") and "llamacpp-cpu" in spawn
                      else eng)
    r.spec_k = spec_k or 4
    r.reasons.append(
        f"{'MoE' if p.is_moe else 'dense'} ~{p.params_total:.1f}B + draft "
        f"{os.path.basename(draft_path)} -> specsplit k={r.spec_k}")
    return r


def handoff_executor(
    profile: ModelProfile,
    engines: dict,
    run: Callable[[ModelProfile, Route, dict], dict],
    *,
    draft_path: str = "",
    budget_gb: float = 0.0,
    spec_k: int = 0,
) -> Callable[[dict], dict]:
    """Bind one model tier as a handoff Node's buffered chat callable.

    Bind each tier independently: a worker is NOT a speculative draft of the
    planner and need not share its vocabulary. Only this tier's own draft must
    match. The managed executor owns its usual Reflex/Conductor state and
    capability checks. Neither a classifier nor the request sets decode flags.
    """
    draft = discover_draft(profile, [], draft_path) if draft_path else ""

    def complete(body: dict) -> dict:
        route = decide(profile, engines, draft, budget_gb, spec_k)
        if not route.engine:
            raise RuntimeError("no spawnable engine for handoff tier")
        return run(profile, route, body)

    return complete


# ------------------------------------------------------------ plan emit ----

def default_context(p: ModelProfile) -> int:
    return adapters.STRATA_CONTEXT if p.fmt == "strata" else 8192


def emit_plan(p: ModelProfile, r: Route, session: str,
              n_ctx: int | None = None, alt_engine: str = "",
              gpu: dict | None = None,
              draft_profile: ModelProfile | None = None) -> dict:
    """splice-core plan.json: channels + stage argvs.

    `gpu` optionally carries VRAM budgeting inputs
    (``{"vram_bytes", "kv_k", "kv_v", "headroom", "draft_bytes", "n_ctx"}``)
    so llama.cpp-family stages get a --n-gpu-layers that fits the card
    instead of a blind full offload; None keeps the legacy value."""
    if gpu and gpu.get("vram_bytes") is not None and gpu.get("n_ctx") is None and n_ctx is None:
        raise ValueError(
            "gpu budgeting needs a context: pass n_ctx (or gpu['n_ctx']) "
            "or drop the gpu budget — silently budgeting without the KV "
            "cache would overpromise VRAM headroom")
    if n_ctx is None:
        n_ctx = default_context(p)
    vocab = max(p.vocab, 1)
    chans = [
        {"name": "drv2a", "dtype": "u32", "shape": [1, n_ctx]},
        # sized for a VERIFY argmax record or a SEND_LOGITS fp16 record
        {"name": "b2drv", "dtype": "u32", "shape": [1, 1, vocab]},
    ]
    stages = []
    gpu_left = None
    kv_k = kv_v = "f16"
    n_ctx_b = n_ctx
    draft_bytes = 0
    if gpu and gpu.get("vram_bytes") is not None:
        # gpu["headroom"] is extra slack on top of the module default; the
        # budgeted value already nets it out of vram_bytes here.
        gpu_left = int(gpu["vram_bytes"]) - int(
            gpu.get("headroom", gpu_budget.HEADROOM_BYTES) or 0)
        kv_k = gpu.get("kv_k") or "f16"
        kv_v = gpu.get("kv_v") or "f16"
        n_ctx_b = int(gpu.get("n_ctx") or n_ctx)
        draft_bytes = int(gpu.get("draft_bytes") or 0)

    def budgeted_ngl(prof, draft: int = 0, reserve: int = 0,
                     kv: tuple[str, str] | None = None):
        """--n-gpu-layers for one stage, or None to keep the spec default."""
        if gpu_left is None or prof is None:
            return None
        kk, vv = kv or (kv_k, kv_v)
        return gpu_budget.layers_for(
            prof, n_ctx=n_ctx_b, kv_k=kk, kv_v=vv, draft_bytes=draft,
            vram_bytes=gpu_left - reserve, headroom_bytes=0)

    def worker(engine, model, layers, first, last, cin, cout, idx, extra=None,
               prof=None, ngl=None):
        # ready file: splice-core respawn + the `splice-door serve` supervisor
        # poll it instead of guessing model-load time
        ready = f"/tmp/layersplice-{session}-w{idx}.ready"
        argv, env = adapters.foreign_cmd(
            engine, model=model, layers=layers, session=session,
            chan_in=cin, chan_out=cout, first=first, last=last,
            ready=ready, extra_flags=extra or [], inherit_env=False)
        extra_spec = adapters.SPECS[engine].get("extra", ())
        if "--n-ctx" in extra_spec:
            argv[argv.index("--n-ctx") + 1] = str(n_ctx)
        if "--n-gpu-layers" in extra_spec:
            ngl_idx = argv.index("--n-gpu-layers") + 1
            if argv[ngl_idx] != "0":
                val = ngl
                if val is None and prof is not None \
                        and isinstance(prof.n_layers, int) and prof.n_layers >= 99:
                    val = prof.n_layers + 1
                if val is not None:
                    argv[ngl_idx] = str(val)
        return {"argv": argv, "env": env, "ready_file": ready,
                "engine": engine, "model": model}

    if r.mode == "split":
        chans.append({"name": "a2b", "dtype": "fp32",
                      "shape": [1, n_ctx, p.hidden]})
        # Split stages share the card, so per-stage budgeting cannot see the
        # other half; keep the legacy value and let llama.cpp's own guard
        # decide. Monolith/specsplit below budget against real VRAM.
        stages.append(worker(r.engine, p.path, f"0:{r.cut}", True, False,
                             "drv2a", "a2b", 0, prof=p))
        stages.append(worker(r.engine, p.path, f"{r.cut}:{p.n_layers}",
                             False, True, "a2b", "b2drv", 1, prof=p))
    else:
        # The drafter (in-worker --draft-model or a specsplit stage) shares
        # the card with the target, so its weights come out of the same
        # budget. A specsplit draft is a separate stage below and is
        # accounted there against what the target stage reserved.
        ngl_main = budgeted_ngl(p, draft=draft_bytes)
        main_bytes = 0
        if ngl_main is not None:
            main_bytes = gpu_budget.gpu_bytes_for(p, ngl_main, n_ctx_b, kv_k, kv_v)
        stages.append(worker(r.engine, p.path, f"0:{p.n_layers}",
                             True, True, "drv2a", "b2drv", 0,
                             prof=p, ngl=ngl_main))
        if r.mode == "specsplit":
            # draft channels live in the same session dir so splice-core
            # --drafter d2w:w2d attaches without a second --session
            for n in ("d2w", "w2d"):
                chans.append({"name": n, "dtype": "u32",
                              "shape": [1, n_ctx]})
            # main() profiles the draft once up front and refuses the plan when
            # that fails; direct callers keep the inline profile.
            dprof = draft_profile if draft_profile is not None else profile_model(r.draft_model)
            # The draft stage gets what the target stage left on the card;
            # its KV runs f16 (no kv flags are appended to the draft model).
            ngl_draft = budgeted_ngl(dprof, reserve=main_bytes,
                                     kv=("f16", "f16"))
            stages.append(worker(r.draft_engine, r.draft_model,
                                 f"0:{dprof.n_layers}", True, True,
                                 "d2w", "w2d", 1, prof=dprof, ngl=ngl_draft))
    r.serve = {"in": "drv2a", "out": "b2drv", "spec_k": r.spec_k,
               "drafter": "d2w:w2d" if r.mode == "specsplit" else ""}
    if alt_engine:
        chans.extend([dict(chans[0], name="alt_in"), dict(chans[1], name="alt_out")])
        stages.append(worker(alt_engine, p.path, f"0:{p.n_layers}", True, True,
                             "alt_in", "alt_out", len(stages)))
        r.serve["alt_target"] = "alt_in:alt_out"
    return {"session": session, "channels": chans, "stages": stages}


# ----------------------------------------------------------------- main ----

def _ling_preflight(p: ModelProfile, args, ap) -> int:
    if args.emit_plan:
        ap.error("Ling-3.3-flash has no managed stage plan; use --emit-receipt for RePAC preflight")
    try:
        memory = ling_flash.plan_memory(
            p.ling, p.size_bytes,
            context_tokens=default_context(p) if args.n_ctx is None else args.n_ctx,
            live_sequences=args.ling_sequences, retained_checkpoints=args.ling_checkpoints,
            cached_pages=args.ling_cached_pages, page_tokens=args.ling_page_tokens,
            budget_bytes=int(args.budget_gb * 1e9) if args.budget_gb else None,
        )
        prefix = None
        if args.ling_prefix_inventory:
            with open(args.ling_prefix_inventory) as source:
                raw = json.load(source)
            prefix = ling_flash.route_prefix(
                p.ling, raw["shared_tokens"],
                kv_tokens={int(k): v for k, v in raw["kv_tokens"].items()},
                index_groups={int(k): v for k, v in raw["index_groups"].items()},
                state_checkpoints={int(k): v for k, v in raw["state_checkpoints"].items()},
                alignment=args.ling_hit_alignment if args.ling_hit_alignment is not None else args.ling_page_tokens,
            )
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        ap.error(f"Ling RePAC preflight: {exc}")
    out = {
        "schema": "neuralsplice/ling-repac-preflight/1",
        "model": p.to_json(),
        "route": {"mode": "profile-only", "managed_decode": False, "reason": p.profile_only},
        "memory": asdict(memory),
        "prefix": asdict(prefix) if prefix else None,
        "plan": None,
    }
    if args.emit_receipt:
        with open(args.emit_receipt, "w") as f:
            json.dump(out, f, indent=2)
            f.write("\n")
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(p.profile_only)
        print(f"aggregate estimate: {memory.total_bytes / 1e9:.2f} GB "
              f"({memory.context_tokens:,} tokens x {memory.live_sequences} live sequences)")
        if memory.fits_budget is not None:
            print(f"budget: {'within aggregate estimate' if memory.fits_budget else 'over budget'}; "
                  f"max context by estimate: {memory.max_context_tokens:,} tokens/sequence")
        if prefix is not None:
            print(f"RePAC: reuse {prefix.reuse_tokens:,}, replay {prefix.replay_tokens:,} shared tokens")
    return int(memory.fits_budget is False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="layersplice.auto_router")
    ap.add_argument("--model", required=True,
                    help="HF model dir or .gguf file")
    ap.add_argument("--draft", default="",
                    help="explicit draft model (else auto-discovered)")
    ap.add_argument("--models-root", default="",
                    help="dir to scan for draft candidates; default is the "
                    "model's parent dir + $LS_MODELS_ROOT")
    ap.add_argument("--budget-gb", type=float, default=0.0,
                    help="single-worker budget; exceeding it forces a layer-range split (Ling: aggregate preflight)")
    ap.add_argument("--n-ctx", type=int)
    ap.add_argument("--ling-sequences", type=int, default=1, help="Ling: concurrently resident live sequences")
    ap.add_argument("--ling-checkpoints", type=int, default=0, help="Ling: additional resident KDA checkpoints")
    ap.add_argument("--ling-cached-pages", type=int, default=0, help="Ling: prefix pages not counted as live")
    ap.add_argument("--ling-page-tokens", type=int, default=64, help="Ling: engine page size in tokens")
    ap.add_argument("--ling-hit-alignment", type=int, help="Ling: resolved prefix hit alignment (default: page size)")
    ap.add_argument("--ling-prefix-inventory", help="Ling: shared_tokens, kv_tokens, index_groups, state_checkpoints")
    ap.add_argument("--spec-k", type=int, default=0, choices=range(13),
                    help="override the router's draft depth")
    ap.add_argument("--session", default="auto")
    ap.add_argument("--emit-plan", default="",
                    help="write the admitted splice-core plan.json here")
    ap.add_argument("--emit-receipt", default="",
                    help="write the full decision receipt here")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        p = profile_model(args.model)
    except (ValueError, OSError, KeyError, struct.error) as exc:
        ap.error(str(exc))
    if p.ling is not None:
        return _ling_preflight(p, args, ap)
    engines = probe_engines()

    roots = []
    if args.models_root:
        roots.append(args.models_root)
    if os.environ.get("LS_MODELS_ROOT"):
        roots.append(os.environ["LS_MODELS_ROOT"])
    parent = os.path.dirname(os.path.abspath(args.model))
    roots += [parent, os.path.dirname(parent)]

    try:
        draft = discover_draft(p, roots, args.draft)
        r = decide(p, engines, draft, args.budget_gb, args.spec_k)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))

    # Profile the draft once, up front: discover_draft accepted it moments ago,
    # so a failure now means the file changed under us or the read went bad.
    # Refuse loudly instead of emitting a fabricated zero-layer stage - a plan
    # whose draft half is nonsense must not ship with a clean face.
    plan_ok, plan_err = bool(r.engine), ""
    draft_profile = None
    if plan_ok and r.mode == "specsplit":
        try:
            draft_profile = profile_model(r.draft_model)
        except (ValueError, OSError, struct.error) as exc:
            plan_ok, plan_err = False, str(exc)
            r.reasons.append(f"draft profile: {exc}")

    # Check capabilities before constructing any runnable stage argv.
    if plan_ok:
        mans = manifests(REPO_ROOT, list({r.engine, r.draft_engine} - {""}))
        cuts = {"monolith": ["embed", "layer_range", "lm_head"],
                "specsplit": ["embed", "layer_range", "lm_head",
                              "draft_verify"],
                "split": ["embed", "layer_range", "lm_head"]}[r.mode]
        stages_for_check = [
            {"engine": r.engine, "layers": f"0:{p.n_layers}",
             "cuts": cuts}]
        if r.mode == "split":
            stages_for_check = [
                {"engine": r.engine, "layers": f"0:{r.cut}",
                 "cuts": ["embed", "layer_range"]},
                {"engine": r.engine, "layers": f"{r.cut}:{p.n_layers}",
                 "cuts": ["layer_range", "lm_head"]}]
        # the draft worker is a spec sidecar, not a pipeline stage — it
        # owns its own model's embed+lm_head and validates as a solo plan
        draft_stage = None
        if r.mode == "specsplit" and draft_profile is not None:
            draft_stage = {"engine": r.draft_engine,
                           "layers": f"0:{draft_profile.n_layers}",
                           "cuts": ["embed", "layer_range", "lm_head"]}

        # patch-required cuts compose only when the stage names the patch;
        # lift the patch names from the manifest notes into the stage
        for st in stages_for_check + ([draft_stage] if draft_stage else []):
            declared = (mans.get(st["engine"]) or {}).get(
                "cut_points", {}) or {}
            for cut in st["cuts"]:
                c = declared.get(cut)
                note = c.get("note", "") if isinstance(c, dict) else ""
                if "requires-" in note:
                    st.setdefault("patches", []).append(
                        note.split("requires-", 1)[1].split()[0])
        try:
            stage_plan.validate_stage_plan(stages_for_check, mans)
            if draft_stage:
                stage_plan.validate_stage_plan([draft_stage], mans)
        except stage_plan.PlanError as e:
            plan_ok, plan_err = False, str(e)
            r.reasons.append(f"manifest check: {e}")

    plan = (emit_plan(p, r, args.session, args.n_ctx, draft_profile=draft_profile)
            if plan_ok else None)
    out = {
        "model": p.to_json(),
        "engines": engines,
        "route": {
            "mode": r.mode, "engine": r.engine,
            "draft_model": r.draft_model, "draft_engine": r.draft_engine,
            "spec_k": r.spec_k, "cut": r.cut, "reasons": r.reasons,
            "serve": r.serve if plan_ok else {}, "manifest_ok": plan_ok,
        },
        "plan": plan,
    }
    if plan_err:
        out["route"]["manifest_error"] = plan_err

    if args.emit_plan and plan:
        with open(args.emit_plan, "w") as f:
            f.write(json.dumps(plan, indent=2) + "\n")
    if args.emit_receipt:
        with open(args.emit_receipt, "w") as f:
            f.write(json.dumps(out, indent=2) + "\n")

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"model:  {p.arch or args.model} "
              f"{'MoE' if p.is_moe else 'dense'} "
              f"{p.params_total:.1f}B total / {p.params_active:.1f}B active, "
              f"{p.n_layers} layers")
        for why in r.reasons:
            print(f"  - {why}")
        if not plan_ok:
            print("route:  refused")
            if plan_err:
                print(f"  manifest check FAILED: {plan_err}")
        else:
            print(f"route:  {r.mode} on {r.engine}"
                  + (f" (draft {os.path.basename(r.draft_model)} "
                     f"k={r.spec_k})" if r.mode == "specsplit" else ""))
            if args.emit_plan:
                print(f"plan:   {args.emit_plan}")
            sv = r.serve
            cmd = (f"splice-core serve --session {args.session} "
                   f"--in {sv['in']} --out {sv['out']}")
            if sv.get("spec_k"):
                cmd += f" --spec-k {sv['spec_k']} --drafter {sv['drafter']}"
            print(f"serve:  {cmd}")
    return 0 if plan_ok else 1


if __name__ == "__main__":
    sys.exit(main())
