"""vLLM backend for ls_worker_gpu — layer-range executor over stock vLLM
modules, driven outside the scheduler.

Parity argument: the same `LlamaDecoderLayer` modules run with the same
weights, positions, and FlashAttention kernels as a standalone
`LLM.generate`. Two seams matter for bit-exactness:

1. Injection/extraction of the residual stream uses vLLM's fused
   add+RMSNorm idiom directly. A decoder layer returns
   `(hidden, residual)` where `residual` is the post-residual stream
   *before* the final `mlp` add and `hidden` is the mlp output, so
   `hidden + residual` is the post-residual handoff. Injecting passes
   `residual=None`, which makes the layer treat the incoming tensor as
   the residual stream itself — the exact identity, no phantom +0 add.

2. The wire carries fp32 of what vLLM internally keeps as bf16; the
   widen/narrow round-trip is bit-lossless, so a multi-stage pipeline
   observes the same activations a single-process run produces.

KV cache: one buffer per owned attention layer, shape
`[num_blocks, num_kv_heads, block_size, 2*head_size]` (K||V packed),
bound via `AttentionLayerBase.bind_kv_cache`. `slot_mapping` uses an
identity block table, so token at absolute position p lands in slot p.

Parts (post-residual sub-blocks, for the --hop ring):
  attn: h + self_attn(input_layernorm(h))
  mlp:  h + mlp(post_attention_layernorm(h))

vLLM versions: the layer split has passed on 0.35.0 (ENGINE-MATRIX.md R5).
0.27.1 support comes from reading its source; no split has passed on it yet.
"""

from __future__ import annotations

import dataclasses
import re
import sys
from typing import Iterable

from layersplice.engines import wire_layout

MIN_VLLM = (0, 27, 1)
VALIDATED_VLLM = (0, 35, 0)

# FlashAttentionMetadata fields that _metadata sets on every version.
_METADATA_FIELDS = frozenset((
    "num_actual_tokens", "max_query_len", "query_start_loc", "max_seq_len",
    "seq_lens", "block_table", "slot_mapping", "num_decode_reqs",
    "num_decode_tokens", "num_prefill_reqs", "num_prefill_tokens", "causal"))

# vLLM 0.27.1 also requires these; 0.35.0 removed cascade attention. With
# use_cascade False, 0.27.1 takes the plain path and never reads the rest.
_CASCADE_OFF = {
    "use_cascade": False,
    "common_prefix_len": 0,
    "cu_prefix_query_lens": None,
    "prefix_kv_lens": None,
    "suffix_kv_lens": None,
}


class VllmCompatError(RuntimeError):
    """The installed vLLM does not match the internals this backend calls."""


def check_vllm_version(version: str) -> None:
    """Refuse a vLLM older than MIN_VLLM; note one that is not validated."""
    want = ".".join(map(str, VALIDATED_VLLM))
    m = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", version)
    # A source build without git tags calls itself "dev" or "0.1.devN".
    if m is None or version.startswith("0.1.dev"):
        print(f"vllm_backend: cannot tell the vLLM release from {version!r}; "
              f"the layer split is validated on {want}", file=sys.stderr)
        return
    found = tuple(int(x or 0) for x in m.groups())
    if found < MIN_VLLM:
        raise VllmCompatError(
            f"vLLM {version} is too old for the layer split; it needs "
            f"{'.'.join(map(str, MIN_VLLM))} or newer")
    if found != VALIDATED_VLLM:
        print(f"vllm_backend: the layer split is validated on vLLM {want}, "
              f"not on {version}; check it with tests/spark_vllm_parity.py",
              file=sys.stderr)


def metadata_compat(metadata_cls) -> dict:
    """Extra FlashAttentionMetadata arguments the installed vLLM needs.

    Raises VllmCompatError when the class needs a field this backend does not
    know, or lacks one it sets.
    """
    fields = {f.name: f for f in dataclasses.fields(metadata_cls)}
    extra = {k: v for k, v in _CASCADE_OFF.items() if k in fields}
    required = {
        name for name, f in fields.items()
        if f.init and f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING}
    unset = sorted(required - _METADATA_FIELDS - extra.keys())
    gone = sorted(_METADATA_FIELDS - fields.keys())
    if unset or gone:
        raise VllmCompatError(
            "vLLM's FlashAttentionMetadata changed: "
            f"required but not set here {unset}, set here but removed {gone}")
    return extra


def load(model_path, lo, hi, parts, n_ctx=8192, **kw):
    return _Stage(model_path, lo, hi, parts, n_ctx, **kw)


class _Stage:
    def __init__(self, model_path, lo, hi, parts, n_ctx=8192,
                 dtype="bfloat16", gpu_mem_mb="", device="cuda", **kw):
        import torch
        import vllm
        check_vllm_version(vllm.__version__)
        from vllm.config import (CacheConfig, ModelConfig, ParallelConfig,
                                 VllmConfig)
        from vllm.model_executor.model_loader import get_model

        self._torch = torch
        self.parts = parts
        self.n_owned = hi - lo
        self.lo = lo
        self.pos = 0
        self.device = device

        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                     "float32": torch.float32}
        self.h_dtype = dtype_map[dtype]
        # Pair from the last full-layer pass so argmax_last can run the
        # final norm fused (norm on the un-materialized fp32 sum, exactly
        # like the engine's own tail norm does).
        self._last_pair = None
        self.h_dtype_name = "fp32"  # wire dtype; native h_dtype internally

        try:
            self.model_config = ModelConfig(
                model=model_path, dtype=dtype, max_model_len=n_ctx,
                enforce_eager=True)
        except TypeError:
            self.model_config = ModelConfig(
                model=model_path, dtype=dtype, max_model_len=n_ctx)
        self.cache_config = CacheConfig(block_size=16, cache_dtype="auto")
        self.vllm_config = VllmConfig(
            model_config=self.model_config,
            cache_config=self.cache_config,
            parallel_config=ParallelConfig(),
        )
        try:
            from vllm.config import set_current_vllm_config
        except ImportError:
            from vllm.config.vllm import set_current_vllm_config

        with set_current_vllm_config(self.vllm_config):
            try:
                import random
                from vllm.distributed import (
                    init_distributed_environment,
                    initialize_model_parallel)
                port = 28000 + random.randrange(2000)
                init_distributed_environment(
                    world_size=1, rank=0, local_rank=0,
                    distributed_init_method=f"tcp://127.0.0.1:{port}",
                    backend="nccl" if device == "cuda" else "gloo")
                initialize_model_parallel()
            except Exception as e:
                print(f"vllm_backend: distributed init skipped: {e}",
                      file=sys.stderr)
            # Checked before the weights load, so a mismatch fails early.
            from vllm.v1.attention.backends.flash_attn import \
                FlashAttentionMetadata
            self._metadata_extra = metadata_compat(FlashAttentionMetadata)
            self.model = get_model(vllm_config=self.vllm_config)
        inner = self.model.model  # e.g. LlamaModel

        self.layers = list(inner.layers)[lo:hi]
        cfg = self.model_config.hf_config
        self.n_embd = cfg.hidden_size
        self.head_dim = getattr(cfg, "head_dim",
                                cfg.hidden_size // cfg.num_attention_heads)
        self.n_kv = getattr(cfg, "num_key_value_heads",
                            cfg.num_attention_heads)

        self.block_size = self.cache_config.block_size
        self.num_blocks = (n_ctx + self.block_size - 1) // self.block_size + 1

        kv_dtype = torch.bfloat16
        self.attn_names = []
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn.attn  # vllm.model_executor.layers.attention.Attention
            kv_dtype = attn.kv_cache_torch_dtype
            cache = torch.zeros(
                (self.num_blocks, self.n_kv, self.block_size,
                 2 * self.head_dim),
                dtype=kv_dtype, device=device)
            attn.bind_kv_cache(cache)
            self.attn_names.append(attn.layer_name)

        self._block_table = torch.arange(
            self.num_blocks, dtype=torch.int32, device=device).unsqueeze(0)

    # ---- wire codec -----------------------------------------------------

    def decode_hidden(self, buf: bytes, shape):
        torch = self._torch
        n = 1
        for d in shape:
            if d:
                n *= d
        h = torch.frombuffer(bytearray(buf), dtype=torch.float32,
                             count=n).reshape(*[d or 1 for d in shape])
        # Canonical wire fold: accept sglang's [2,S,D]/[3,S,D] stream
        # planes as well as single-plane [1,S,D] (wire_layout contract).
        h = wire_layout.fold_hidden_planes(h, int(shape[0]) or 1)
        return h.to(device=self.device, dtype=self.h_dtype)


    def kv_reset(self):
        """RESET|COMMIT or COMMIT(0xFFFFFFFF): drop the whole prefix.
        Bound KV pages are position-indexed via slot_mapping, so stale
        entries past pos are never attended — resetting pos suffices."""
        self.pos = 0

    def kv_trim(self, n: int):
        """COMMIT(n): roll back n tokens of KV (spec-decode reject)."""
        if n > self.pos:
            raise RuntimeError("commit trim underflow")
        self.pos -= n

    def encode_hidden(self, h) -> bytes:
        return (h.detach().to(self._torch.float32)
                .contiguous().cpu().numpy().tobytes())

    # ---- engine-native ops ----------------------------------------------

    def _metadata(self, s):
        torch = self._torch
        from vllm.v1.attention.backends.flash_attn import \
            FlashAttentionMetadata
        slots = torch.arange(self.pos, self.pos + s, dtype=torch.int64,
                             device=self.device)
        # First record = prefill class (matches standalone chunked-prefill
        # kernel path); later records = decode class. The classes take
        # different FA kernel paths, so misclassifying perturbs numerics.
        is_prefill = self.pos == 0
        return FlashAttentionMetadata(
            num_actual_tokens=s,
            max_query_len=s,
            query_start_loc=torch.tensor([0, s], dtype=torch.int32,
                                         device=self.device),
            max_seq_len=self.pos + s,
            seq_lens=torch.tensor([self.pos + s], dtype=torch.int32,
                                  device=self.device),
            block_table=self._block_table,
            slot_mapping=slots,
            num_decode_reqs=0 if is_prefill else 1,
            num_decode_tokens=0 if is_prefill else s,
            num_prefill_reqs=1 if is_prefill else 0,
            num_prefill_tokens=s if is_prefill else 0,
            causal=True, **self._metadata_extra), slots

    def _ctx(self, s):
        from vllm.forward_context import set_forward_context
        meta, slots = self._metadata(s)
        attn_md = {name: meta for name in self.attn_names}
        slot_md = {name: slots for name in self.attn_names}
        return set_forward_context(attn_md, self.vllm_config,
                                   num_tokens=s, slot_mapping=slot_md,
                                   skip_compiled=True)

    def _flat(self, h):
        return h.reshape(-1, self.n_embd)

    def embed_tokens(self, ids: list[int]):
        torch = self._torch
        t = torch.tensor(ids, dtype=torch.int64, device=self.device)
        return self.model.embed_input_ids(t).unsqueeze(0)

    def _run_layers(self, h):
        """Full attn+mlp span over owned layers; h is [1,S,D] or [S,D]."""
        torch = self._torch
        flat = self._flat(h)
        s = flat.shape[0]
        positions = torch.arange(self.pos, self.pos + s,
                                 dtype=torch.int64, device=self.device)
        with torch.inference_mode(), self._ctx(s):
            if self.parts == "all":
                hidden, residual = flat, None
                for layer in self.layers:
                    hidden, residual = layer(positions, hidden, residual)
                self._last_pair = (hidden, residual)
                out = hidden + residual
            elif self.parts == "attn":
                out = flat
                for layer in self.layers:
                    normed = layer.input_layernorm(out)
                    out = out + layer.self_attn(positions=positions,
                                                hidden_states=normed)
            else:  # mlp
                out = flat
                for layer in self.layers:
                    out = out + layer.mlp(layer.post_attention_layernorm(out))
        self.pos += s
        return out.reshape(h.shape)

    def forward(self, h):
        return self._run_layers(h)

    def step_component(self, h, cursor: int):
        torch = self._torch
        flat = self._flat(h)
        s = flat.shape[0]
        layer = self.layers[cursor]
        positions = torch.arange(self.pos, self.pos + s,
                                 dtype=torch.int64, device=self.device)
        with torch.inference_mode(), self._ctx(s):
            if self.parts == "attn":
                out = flat + layer.self_attn(
                    positions=positions,
                    hidden_states=layer.input_layernorm(flat))
            elif self.parts == "mlp":
                out = flat + layer.mlp(layer.post_attention_layernorm(flat))
            else:
                hidden, residual = layer(positions, flat, None)
                out = hidden + residual
        if cursor == self.n_owned - 1:
            self.pos += s
        return out.reshape(h.shape)

    def argmax_last(self, h):
        torch = self._torch
        flat = self._flat(h)
        with torch.inference_mode():
            if self._last_pair is not None:
                hidden, residual = self._last_pair
                normed, _ = self.model.model.norm(hidden, residual)
            else:
                normed = self.model.model.norm(flat)
            logits = self.model.compute_logits(normed)
            logits = logits.reshape(-1, logits.shape[-1])
            last = logits[-1]
            tok = int(last.argmax().item())
            logits_f16 = (last.to(torch.float16).contiguous().cpu()
                          .numpy().tobytes())
        return tok, logits_f16

    # ---- KV import/export -----------------------------------------------

    def _kv_of(self, layer):
        return layer.self_attn.attn.kv_cache  # [B, n_kv, bs, 2*hd]

    def kv_export_records(self) -> Iterable[tuple[bytes, tuple]]:
        torch = self._torch
        ntok = self.pos
        if ntok == 0:
            return
        nblk = (ntok + self.block_size - 1) // self.block_size
        for layer in self.layers:
            cache = self._kv_of(layer)[:nblk]          # [nb, n_kv, bs, 2hd]
            cache = cache.permute(1, 0, 2, 3).reshape(
                self.n_kv, nblk * self.block_size, 2 * self.head_dim)
            kv = cache[:, :ntok, :]                    # [n_kv, S, 2hd]
            for half in (0, 1):
                part = kv[:, :, half * self.head_dim:
                          (half + 1) * self.head_dim].contiguous()
                u16 = part.view(torch.uint16).cpu().numpy()
                yield u16.tobytes(), (self.n_kv, ntok, self.head_dim)

    def kv_import(self, records) -> int:
        torch = self._torch
        recs = list(records)
        ntok = recs[0][1][1] if recs else 0
        nblk = (ntok + self.block_size - 1) // self.block_size
        for li, layer in enumerate(self.layers):
            cache = self._kv_of(layer)
            k_rec = torch.frombuffer(
                bytearray(recs[2 * li][0]), dtype=torch.uint16
            ).reshape(self.n_kv, ntok, self.head_dim).view(cache.dtype)
            v_rec = torch.frombuffer(
                bytearray(recs[2 * li + 1][0]), dtype=torch.uint16
            ).reshape(self.n_kv, ntok, self.head_dim).view(cache.dtype)
            for pos in range(ntok):
                blk, slot = pos // self.block_size, pos % self.block_size
                cache[blk, :, slot, :self.head_dim] = \
                    k_rec[:, pos, :].to(cache.dtype)
                cache[blk, :, slot, self.head_dim:] = \
                    v_rec[:, pos, :].to(cache.dtype)
        self.pos = ntok
        return ntok
