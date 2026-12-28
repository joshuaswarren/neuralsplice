"""Text-trunk layouts whose mixer and FFN slots aren't interchangeable.

Canonical IDs are for routing only. GGUF keys retain the producer's prefix;
HF class names and the original model files are never rewritten.
"""
import re

NANO = {"mistral5", "nemochonk"}
FAMILIES = NANO | {"muse_glimmer", "nemotron_cascade3"}
NANO_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
CASCADE_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"


def canonical(model_type, name=""):
    if not isinstance(model_type, str):
        raise ValueError("expected a string model type")
    key = model_type.lower().replace("-", "_").replace(" ", "_").removesuffix("_text")
    # Match architecture IDs, never a filename containing a family name:
    # projectors and external drafts often carry the target's name too.
    if re.fullmatch(r"nemo_?chonk(?:_?nano)?", key):
        return "nemochonk"
    if re.fullmatch(r"mistral_?5(?:_?nano)?", key):
        return "mistral5"
    if key in FAMILIES or key in {"glm5_next", "glm_loop"}:
        return key
    # Hy4.1-Flash ships as hy_v4_flash everywhere (HF model_type, GGUF
    # general.architecture, the sushi registry); TensorFold's family
    # directory spells it hy4_flash.
    if key in {"hy_v4_flash", "hy4_flash", "hyv4flash"}:
        return "hy_v4_flash"
    # Ordinary Nemotron-H models use the same HF class and GGUF prefix.
    if key in {"nemotron_h", "nemotron_h_moe"} and re.search(r"cascade[-_ ]?3(?!\d)", name, re.I):
        return "nemotron_cascade3"
    return model_type


def normalize_hf(cfg, path):
    """Handle the native Mistral params.json dialect as well as HF text configs."""
    architectures = cfg.get("architectures") or [""]
    if not isinstance(architectures, list) or not isinstance(architectures[0], str):
        raise ValueError("expected a list of architecture names")
    arch = architectures[0]
    kind = cfg.get("model_type") or {
        "MuseGlimmerForConditionalGeneration": "muse_glimmer",
        "MuseGlimmerForCausalLM": "muse_glimmer",
        "Mistral5ForCausalLM": "mistral5",
        "Mistral5ForConditionalGeneration": "mistral5",
        "NemoChonkForCausalLM": "nemochonk",
        "NemoChonkForConditionalGeneration": "nemochonk",
        "NemotronHForCausalLM": "nemotron_h",
        "NemotronCascade3ForCausalLM": "nemotron_cascade3",
        "GlmLoopForConditionalGeneration": "glm_loop",
        "GlmLoopForCausalLM": "glm_loop",
        "HYV4FlashForConditionalGeneration": "hy_v4_flash",
        "HYV4FlashForCausalLM": "hy_v4_flash",
    }.get(arch, "")
    if not kind and all(k in cfg for k in ("hybrid_layer_pattern", "gdp", "moe", "dsa")):
        kind = "mistral5" if re.search(r"mistral[-_ ]?5(?!\d)", str(path), re.I) else "nemochonk"
    family = canonical(kind, f"{path} {cfg.get('_name_or_path', '')}")
    if family == "hy_v4_flash":
        return {**cfg, "model_type": family}
    if family == "glm_loop":
        glm_loop(cfg)  # refuse a malformed loop before anything is sized from it
        return {**cfg, "model_type": family}
    if family not in FAMILIES:
        return cfg
    cfg = {**cfg, "model_type": family}
    if family not in NANO:
        return cfg
    moe = cfg.get("moe", {})
    mtp = cfg.get("mtp") or {}
    if not isinstance(moe, dict) or not isinstance(mtp, dict):
        raise ValueError("invalid Nano expert or MTP config")
    aliases = {
        "hidden_size": cfg.get("dim"), "num_attention_heads": cfg.get("n_heads"),
        "num_key_value_heads": cfg.get("n_kv_heads"), "intermediate_size": cfg.get("hidden_dim"),
        "tie_word_embeddings": cfg.get("tied_embeddings"), "num_experts": moe.get("num_experts"),
        "num_experts_per_tok": moe.get("num_experts_per_tok"), "moe_intermediate_size": moe.get("expert_hidden_dim"),
        "n_shared_experts": moe.get("num_shared_experts"), "expert_latent_dim": moe.get("expert_latent_dim"),
    }
    for key, value in aliases.items():
        if value is not None and cfg.setdefault(key, value) != value:
            raise ValueError(f"conflicting Nano {key} fields")
    # The native 72 slots become 40 transformer blocks (one per mixer).
    pattern = cfg.get("hybrid_layer_pattern", NANO_PATTERN)
    if not isinstance(pattern, str) or cfg.get("n_layers", len(pattern)) != len(pattern):
        raise ValueError("invalid Nano hybrid_layer_pattern length")
    if "num_hidden_layers" not in cfg and "n_layers" not in cfg:
        raise ValueError("missing Nano layer count")
    if cfg.get("num_hidden_layers", len(pattern)) == len(pattern):
        cfg["num_hidden_layers"] = pattern.count("M") + pattern.count("*")
    cfg["nextn_layers"] = mtp.get("n_layers", cfg.get("num_nextn_predict_layers", 0))
    return cfg


def gguf_fields(family, fields, count, nextn):
    """Validate the mixed layer vectors before reducing them to scalar widths."""
    if not 0 < count <= 128 or not 0 <= nextn < count:
        raise ValueError(f"invalid {family} block count")
    extra = {"model_type": family, "nextn_layers": nextn}
    fields.setdefault("attention.key_length", 256 if family in NANO else 128)
    if fields.get("attention.value_length", fields["attention.key_length"]) != fields["attention.key_length"]:
        raise ValueError(f"inconsistent {family} key/value widths")
    if family != "muse_glimmer":
        fields.setdefault("expert_shared_count", 1)
    masks = {}
    if family == "muse_glimmer":
        pattern = fields.get("attention.sliding_window_pattern", 4)
        if pattern != 4 and pattern != [1, 1, 1, 0] * 13:
            raise ValueError("invalid Muse-Glimmer sliding window pattern")
        extra["sliding_window"] = fields.get("attention.sliding_window", 2048)
    elif family == "nemotron_cascade3":
        masks = {"attention.head_count_kv": [c == "*" for c in CASCADE_PATTERN],
                 "feed_forward_length": [c == "E" for c in CASCADE_PATTERN]}
        if "expert_shared_feed_forward_length" in fields:
            extra["moe_shared_expert_intermediate_size"] = fields["expert_shared_feed_forward_length"]
    elif family in NANO:
        pattern = fields.get("hybrid_layer_pattern", NANO_PATTERN)
        dwarfstar = family == "mistral5" and count == 44 and "hybrid_layer_pattern" in fields
        # DwarfStar counts four standalone dense blocks and excludes MTP;
        # llama.cpp folds dense FFNs into mixers and includes NextN.
        if not dwarfstar:
            blocks = re.findall(r"[M*][-E]?", NANO_PATTERN) + ["*E"] * nextn
            masks = {"attention.head_count_kv": ["*" in b for b in blocks],
                     "feed_forward_length": ["-" in b for b in blocks],
                     "expert_feed_forward_length": ["E" in b for b in blocks]}
            recurrent = ["M" in b for b in blocks]
            extra["attention_mask"] = tuple(masks["attention.head_count_kv"][:count - nextn])
            if fields.get("attention.recurrent_layers", recurrent) != recurrent:
                raise ValueError("inconsistent Nano recurrent layer mask")
            # llama.cpp writes the GDP dimensions as SSM metadata.
            groups = _positive(fields, "ssm.group_count", 24)
            if fields.get("ssm.inner_size", 64 * groups) != 64 * groups:
                raise ValueError("invalid Nano SSM inner size")
            extra["gdp"] = {
                "n_qk_heads": groups, "n_v_heads": fields.get("ssm.time_step_rank", groups),
                "qk_head_dim": fields.get("ssm.state_size", 128),
                "conv_kernel_size": fields.get("ssm.conv_kernel", 4),
            }
        else:
            extra["gdp"] = {
                "n_qk_heads": fields.get("gdp.qk_head_count", 24),
                "n_v_heads": fields.get("gdp.v_head_count", 24),
                "qk_head_dim": fields.get("gdp.qk_head_dim", 128),
                "v_head_dim": fields.get("gdp.v_head_dim", 64),
                "num_householder": fields.get("gdp.num_householder", 3),
            }
        extra.update(dwarfstar=dwarfstar, hybrid_layer_pattern=pattern,
                     expert_latent_dim=fields.get("moe_latent_size", fields.get("expert_latent_dim", 768)),
                     dsa={"topk": fields.get("attention.indexer.top_k", fields.get("dsa.top_k", 2048)),
                          "head_dim": fields.get("attention.indexer.key_length", fields.get("dsa.head_dim", 128))})
    for key in ("attention.head_count", "attention.head_count_kv", "feed_forward_length",
                "expert_feed_forward_length"):
        values = fields.get(key)
        if not isinstance(values, list):
            continue
        widths = set(values) - {0}
        if (len(values) != count or len(widths) != 1
                or list(map(bool, values)) != masks.get(key, [True] * count)):
            raise ValueError(f"invalid {family} {key} vector")
        fields[key] = widths.pop()
    return extra


def _positive(cfg, key, default=None):
    value = cfg.get(key, default)
    if type(value) is not int or value <= 0:
        raise ValueError(f"invalid {key}: expected a positive integer")
    return value


def glm_loop(cfg):
    """GLM-5.4's loop and cache geometry, as ModelProfile fields.

    The trunk runs a prelude, then the loop layers `loop_cycles` times, then a coda. The first
    pass and all other layers cache an MLA latent plus a rotary key for every token. Later passes
    read the first pass's cache and add only their own last `loop_swa_window` tokens. Each layer
    with a full DSA indexer also caches its keys.
    """
    layers = _positive(cfg, "num_hidden_layers")
    start, width, coda, cycles, window = (_positive(cfg, k) for k in (
        "loop_prelude_layers", "loop_layers", "loop_coda_layers", "loop_cycles", "loop_swa_window"))
    if start + width + coda != layers:
        raise ValueError(f"GLM loop regions cover {start + width + coda} of {layers} layers")
    kinds = cfg.get("indexer_types")
    if (not isinstance(kinds, list) or len(kinds) != layers or kinds[0] != "full"
            or not set(kinds) <= {"full", "shared"}):
        raise ValueError("invalid GLM loop indexer_types: one full or shared entry per layer, the first full")
    return {
        "n_layers": layers + (cycles - 1) * width, "loop_start": start, "loop_end": start + width,
        "loop_count": cycles, "loop_window": window, "dsa_top_k": _positive(cfg, "index_topk"),
        "latent_kv": _positive(cfg, "kv_lora_rank") + _positive(cfg, "qk_rope_head_dim"),
        "indexer_kv": kinds.count("full") * _positive(cfg, "index_head_dim"),
        "nextn_layers": cfg.get("num_nextn_predict_layers", 0),
        "context_length": cfg.get("max_position_embeddings", 0),
    }


def glm_loop_gguf(fields):
    """The same config from llama.cpp's glm-loop metadata (ggml-org/llama.cpp#35707)."""
    start, end = fields.get("loop.start"), fields.get("loop.end")
    layers, kinds = fields.get("block_count"), fields.get("attention.indexer.types")
    if not all(type(v) is int for v in (start, end, layers)) or not isinstance(kinds, list):
        raise ValueError("incomplete GLM loop metadata")
    rope = fields.get("rope.dimension_count", 0)
    return {
        "loop_prelude_layers": start, "loop_layers": end - start, "loop_coda_layers": layers - end,
        "loop_cycles": fields.get("loop.count"), "loop_swa_window": fields.get("attention.sliding_window"),
        "indexer_types": ["full" if k else "shared" for k in kinds],
        "index_topk": fields.get("attention.indexer.top_k"),
        "index_head_dim": fields.get("attention.indexer.key_length"),
        "q_lora_rank": fields.get("attention.q_lora_rank"), "kv_lora_rank": fields.get("attention.kv_lora_rank"),
        "qk_rope_head_dim": rope, "qk_nope_head_dim": fields.get("attention.key_length_mla", 0) - rope,
        "v_head_dim": fields.get("attention.value_length_mla"),
        "max_position_embeddings": fields.get("context_length", 0),
    }


def hf_quant(qc):
    """(name, bits) of the experts' weights, for the quantizers GLM-5.4 is published with; ("", 0) if unknown."""
    method = str(qc.get("quant_method", "")).lower()
    if method in {"mxfp8", "mxfp4"}:
        return method.upper(), int(method[-1])
    if method.startswith("modelopt"):
        layers = qc.get("quantized_layers")
        algos = {str(v.get("quant_algo", "")).upper() for v in layers.values() if isinstance(v, dict)} \
            if isinstance(layers, dict) else {str(qc.get("quant_algo", "")).upper()}
        return ("NVFP4", 4) if "NVFP4" in algos else ("", 0)
    if method == "compressed-tensors" and isinstance(qc.get("config_groups"), dict):
        weights = [g["weights"] for g in qc["config_groups"].values()
                   if isinstance(g, dict) and isinstance(g.get("weights"), dict)]
        bits = {w.get("num_bits") for w in weights}
        if len(bits) == 1 and type(bit := bits.pop()) is int:
            return f"{str(weights[0].get('type', '')).upper()}{bit}", bit
    return "", 0


def _muse(cfg, layers):
    types = (["sliding_attention"] * 3 + ["full_attention"]) * 13
    expert_keys = ("num_experts", "n_routed_experts", "num_local_experts", "num_experts_per_tok")
    if layers != 52 or cfg.get("layer_types", types) != types or any(cfg.get(k) for k in expert_keys):
        raise ValueError("Muse-Glimmer requires 39 sliding and 13 global attention layers")
    _positive(cfg, "sliding_window", 2048)
    if "layer_rope_theta" in cfg:
        theta = cfg["layer_rope_theta"]
        if not isinstance(theta, list) or len(theta) != layers or any(
                not isinstance(v, (int, float)) or not (v == 0 if i % 4 == 3 else v > 0)
                for i, v in enumerate(theta)):
            raise ValueError("Muse-Glimmer global attention must be NoPE")


def _nano(cfg, layers, kv):
    pattern = cfg.get("hybrid_layer_pattern", NANO_PATTERN)
    if (layers != (44 if cfg.get("dwarfstar") else 40) or pattern != NANO_PATTERN
            or kv != 1 or cfg.get("nope", "nope") not in ("nope", True)
            or cfg.get("ffn_type", "squared_relu") not in ("squared_relu", "relu2")):
        raise ValueError("invalid Nano GDP/MQA/NoPE or squared-ReLU layout")
    dsa = cfg.get("dsa", {})
    gdp = cfg.get("gdp", {})
    if not isinstance(dsa, dict) or not isinstance(gdp, dict):
        raise ValueError("invalid Nano DSA/GDP config")
    sharing = ",".join("full" if c == "*" else "off" for c in pattern)
    if (dsa.get("sharing", sharing) != sharing or dsa.get("rope_head_dim", 0)
            or not dsa.get("match_nope", True)):
        raise ValueError("invalid Nano DSA sharing or positional encoding")
    topk = _positive(dsa, "topk", 2048)
    nq = _positive(gdp, "n_qk_heads", 24)
    nv = _positive(gdp, "n_v_heads", 24)
    q_dim = _positive(gdp, "qk_head_dim", 128)
    v_dim = _positive(gdp, "v_head_dim", 64)
    kernel = _positive(gdp, "conv_kernel_size", 4)
    r = _positive(gdp, "num_householder", 3)
    if nq != nv or nq > 256 or (q_dim, v_dim, kernel, r) != (128, 64, 4, 3):
        raise ValueError("invalid Nano GDP head or update count")
    # llama-hparams.cpp n_embd_{k,v}_s for the Householder update:
    # convolution history and a square matrix per head, both f32.
    q, v = nq * q_dim, nv * v_dim
    conv = q + r * (q + v)
    state_bytes = 4 * ((kernel - 1) * conv + nq * q_dim**2)
    projections = conv + 2 * v + nq * (1 + r)
    return topk, projections, state_bytes, _positive(dsa, "head_dim", 128)


def estimate(cfg):
    """Estimate the language trunk only (no vision projector or prediction head)."""
    family = cfg["model_type"]
    layers = _positive(cfg, "num_hidden_layers")
    h = _positive(cfg, "hidden_size")
    vocab = _positive(cfg, "vocab_size")
    heads = _positive(cfg, "num_attention_heads")
    kv = _positive(cfg, "num_key_value_heads")
    hd = _positive(cfg, "head_dim", 256 if family in NANO else 128)
    inter = _positive(cfg, "intermediate_size")
    nextn = cfg.get("nextn_layers", 0)
    if heads % kv or type(nextn) is not int or not 0 <= nextn <= (2 if family in NANO else 0):
        raise ValueError(f"invalid {family} KV or NextN geometry")
    common = h * vocab * (1 if cfg.get("tie_word_embeddings", False) else 2)
    attn = 2 * h * (heads + kv) * hd
    sliding = recurrent = moe = experts = top_k = width = shared = dsa = 0
    routed = 0
    cache = {}
    if family == "muse_glimmer":
        _muse(cfg, layers)
        attention, sliding = layers, 39
        # In addition to Q/K/V/O, every layer gates the attention output.
        common += layers * h * (3 * inter + heads * hd)
    else:
        experts = _positive(cfg, "num_experts", cfg.get("n_routed_experts", cfg.get("num_local_experts")))
        top_k = _positive(cfg, "num_experts_per_tok", cfg.get("num_experts_per_token"))
        if top_k > experts:
            raise ValueError("more selected experts than routed experts")
        width = _positive(cfg, "moe_intermediate_size", inter)
        shared_count = _positive(cfg, "n_shared_experts", 1)
        shared = _positive(cfg, "moe_shared_expert_intermediate_size", width * shared_count)
        if family in NANO:
            dsa, projections, state_bytes, index_dim = _nano(cfg, layers, kv)
            attention, recurrent, moe = (NANO_PATTERN.count(c) for c in "*ME")
            # One MQA indexer key per attention block, not one per query
            # head. Top-k bounds reads, not the resident token history.
            cache = dict(indexer_kv=attention * index_dim, recurrent_bytes=recurrent * state_bytes,
                         attention_mask=cfg.get("attention_mask", ()))
            latent = _positive(cfg, "expert_latent_dim", 768)
            if latent > h:
                raise ValueError("Nano expert latent exceeds trunk width")
            common += recurrent * h * projections + NANO_PATTERN.count("-") * 2 * h * inter + moe * 2 * h * latent
        else:
            pattern = cfg.get("hybrid_override_pattern", CASCADE_PATTERN)
            if layers != 52 or pattern != CASCADE_PATTERN:
                raise ValueError("invalid Cascade-3 Mamba/attention/MoE pattern")
            attention, recurrent, moe = pattern.count("*"), pattern.count("M"), pattern.count("E")
            # Mamba-2 input (gate, x, B, C, dt) and output projections.
            m = _positive(cfg, "mamba_num_heads", 64)
            inner = m * _positive(cfg, "mamba_head_dim", 64)
            state = _positive(cfg, "n_groups", 8) * _positive(cfg, "ssm_state_size", 128)
            common += recurrent * h * (3 * inner + 2 * state + m)
            latent = h
        # Squared ReLU uses up/down, not a third gate matrix. Shared experts
        # always run at trunk width; only the routed Nano experts are latent.
        common += moe * h * (experts + 2 * shared)
        routed = moe * 2 * latent * width
    common += attention * attn
    return dict(n_layers=layers, hidden=h, vocab=vocab, n_kv=kv, head_dim=hd, head_dim_v=hd,
                intermediate=inter, attention_layers=attention, sliding_layers=sliding,
                recurrent_layers=recurrent, moe_layers=moe, dsa_top_k=dsa, nextn_layers=nextn,
                is_moe=bool(moe), num_experts=experts, top_k=top_k, moe_intermediate=width,
                shared_intermediate=shared, params_total=(common + routed * experts) / 1e9,
                params_active=(common + routed * top_k) / 1e9, **cache)


# Layouts engines serve whole even though no trunk estimate exists here yet:
# their mixer and FFN slots differ per layer, so a layer-range split would
# hand a worker rows it cannot execute. Routing tags, not FAMILIES.
ROUTED_WHOLE = {"hy_v4_flash"}


def dfly_head(cfg):
    """A pack's embedded DFly2.1 draft head, or None when it carries none.

    DFly2 packs declare ``speculative_config: {"method": "dfly", ...}`` plus
    a ``dfly_*`` block; the upstream Hy4.1-flash config ships ``dfly_*``
    fields with no ``speculative_config`` (``dfly_mtp_fusion: "fuse012"``),
    which is not a loadable head — the fallback is a plain trunk. A config
    that claims dfly but contradicts the head's geometry is a pack bug, not
    a fallback (mirrors TensorFold's config.zig BadDraftGeometry checks).
    """
    spec = cfg.get("speculative_config")
    if not isinstance(spec, dict) or spec.get("method") != "dfly":
        return None
    tokens = spec.get("num_speculative_tokens")
    layers = cfg.get("dfly_num_hidden_layers")
    total = cfg.get("num_hidden_layers")
    taps_i = cfg.get("dfly_target_index_layer")
    taps_k = cfg.get("dfly_target_kv_layers")
    mask = cfg.get("dfly_mask_token_id")
    vocab = cfg.get("vocab_size")
    types = cfg.get("layer_types")
    if (type(tokens) is not int or tokens < 1
            or type(layers) is not int or layers < 1
            or type(total) is not int or total < 1
            or cfg.get("dfly_mtp_fusion") != "slot0"
            or not cfg.get("dfly_enable_hidden_correction")
            or not isinstance(taps_i, list) or not isinstance(taps_k, list)
            or len(taps_i) != layers or len(taps_k) != layers
            or any(type(i) is not int or not 0 <= i < total for i in (*taps_i, *taps_k))
            or (isinstance(types, list) and len(types) == total
                and any(types[i] != "deepseek_sparse_attention" for i in taps_i))
            or type(mask) is not int or type(vocab) is not int or not 0 <= mask < vocab
            or cfg.get("dfly_target_index_topk") != cfg.get("compressed_indexer_candidate_topk")):
        raise ValueError("invalid hy_v4_flash DFly2.1 draft-head config")
    return {"layers": layers, "tokens": tokens,
            "index_layers": list(taps_i), "kv_layers": list(taps_k)}
