"""emmy backend for ls_worker_gpu — layer-range executor over
emmy-ml's compiled kernels, driven outside any serving shell.

emmy's serving path wraps its per-layer runner in a vLLM out-of-tree model
(EmmyGenModel, pinned to vLLM 0.23 / the 1Cat fork — neither runs GB10's
aarch64+sm_121). But ``EmmyGenRunner`` itself is vLLM-free: it compiles
two programs per layer — ``forward_layer_pre_device`` (everything up to
attention: stream collapse + norm + qkv projection) and
``forward_layer_post_device`` (o_proj + MLP + residual update) — and the
caller stitches attention in between, which is emmy's own documented
integration seam. This backend stitches a reference torch SDPA over a
plain per-layer KV buffer, with HF rotary embeddings.

Seam (unlike sglang there is no carried residual pair — the carrier IS
the whole stream state):

1. Injection: hidden [S,D] straight in as the carrier.
2. Emission: the carrier — single-plane [1,S,D] fp32 record.
   --parts attn emits [1,S,D_attn+D] = cat(attn_out, carrier) so the mlp
   peer can reconstruct post()'s (attn_out, residual) inputs.
3. Tail: runner.final_norm_device + tied-embed lm_head matmul.

KV: one append buffer per owned layer, [S, n_kv, head_dim] bf16 —
export/import records follow the lsp1 KV contract ([n_kv,s,hd] u16,
K then V per layer).
"""

from __future__ import annotations

from typing import Iterable

from layersplice.engines import wire_layout


def load(model_path, lo, hi, parts, n_ctx=8192, **kw):
    return _Stage(model_path, lo, hi, parts, n_ctx, **kw)


class _Stage:
    def __init__(self, model_path, lo, hi, parts, n_ctx=8192,
                 dtype="bfloat16", device="cuda", **kw):
        import json
        import os
        import torch
        from emmy.serving.gen_runner import EmmyGenRunner

        self._torch = torch
        self.parts = parts
        self.lo = lo
        self.hi = hi
        self.n_ctx = n_ctx
        self.n_owned = hi - lo
        self.pos = 0
        self.device = device
        self.h_dtype = {"bfloat16": torch.bfloat16,
                        "float16": torch.float16,
                        "float32": torch.float32}[dtype]
        self.model_path = model_path

        cfg = json.load(open(os.path.join(model_path, "config.json")))
        self.n_layers_model = cfg["num_hidden_layers"]
        self.n_embd = cfg["hidden_size"]
        self.tied_head = bool(cfg.get("tie_word_embeddings", False))

        self.runner = EmmyGenRunner.create(
            model_path, dtype_str=dtype,
            decode_bucket=int(kw.get("decode_bucket", 16)),
            max_tokens=n_ctx, prefill_bucket=int(kw.get("prefill_bucket", 0)),
            layer_range=(lo, hi),
            include_embed=(lo == 0),
            include_norm=(hi == self.n_layers_model))

        # Per-owned-layer attention geometry + rotary.
        from transformers import AutoConfig
        self.hf_config = AutoConfig.from_pretrained(model_path)
        from transformers.models.qwen3 import modeling_qwen3 as _mq
        self._rope_mod = _mq.Qwen3RotaryEmbedding(
            config=self.hf_config).to(torch.device(device))
        self._apply_rope = _mq.apply_rotary_pos_emb
        self.head_dim, self.n_heads, self.n_kv, _ = self.runner.layer_meta(0)
        self._kc = [None] * self.n_owned
        self._vc = [None] * self.n_owned

        # Rotary lookup table: (cos, sin) for every position 0..max_ctx, built
        # ONCE here by the module's own forward over the full position range.
        # Rows are bit-identical to the per-call rows the old path recomputed
        # (same inv_freq buffer, same fp32 matmul, same device): during decode
        # every owned layer sees the SAME position, and the old path re-ran
        # the trig + an arange launch PER LAYER PER STEP — n_owned redundant
        # rope rounds per token, growing with depth. Each table is [T, D] fp32,
        # cast to the carrier dtype at slice time like the module does.
        # A dynamic-NTK/YaRN rope (scaling != none) keeps the per-call path:
        # its frequencies depend on the SEQUENCE LENGTH seen so far, so a
        # position-indexed table would be wrong. Qwen3 default has none.
        rope_scaling = getattr(self.hf_config, "rope_scaling", None) or {}
        self._rope_dynamic = bool(
            getattr(self._rope_mod, "rope_type", None) not in (None, "none")
            or (rope_scaling.get("rope_type", rope_scaling.get("type")) not in (None, "none", "",))
        )
        if not self._rope_dynamic and n_ctx > 0:
            with torch.inference_mode():
                lut_pos = torch.arange(n_ctx, dtype=torch.int64,
                                       device=device).unsqueeze(0)
                dummy = torch.zeros(1, n_ctx, 1, self.head_dim,
                                    device=device, dtype=torch.float32)
                lut_cos, lut_sin = self._rope_mod(dummy, lut_pos)
            # Store [T, D] without the batch axis; restore it when slicing.
            self._rope_lut_cos = lut_cos[0]
            self._rope_lut_sin = lut_sin[0]
        else:
            self._rope_lut_cos = None
            self._rope_lut_sin = None
        self._rope_cache_key = None
        self._rope_cache = None

        # The runner only keeps the embed table on the stage that owns the
        # embedding; the tail stage needs the head weight regardless.
        # Tied checkpoints carry it as embed_tokens.weight.
        want = ("model.embed_tokens.weight" if self.tied_head
                else "lm_head.weight")
        self._lm_head = None
        from safetensors import safe_open
        for fn in sorted(os.listdir(model_path)):
            if not fn.endswith(".safetensors"):
                continue
            with safe_open(os.path.join(model_path, fn),
                           framework="pt") as f:
                if want in f.keys():
                    self._lm_head = f.get_tensor(want).to(
                        device=device, dtype=self.h_dtype)
                    break
        if self._lm_head is None:
            raise RuntimeError(f"emmy_backend: {want} not in checkpoint")

    # ---- wire codec -------------------------------------------------------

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
        """RESET|COMMIT or COMMIT(0xFFFFFFFF): drop the whole prefix."""
        self.pos = 0
        self._rope_cache_key = None
        self._rope_cache = None
        self._kc = [None] * self.n_owned
        self._vc = [None] * self.n_owned

    def kv_trim(self, n: int):
        """COMMIT(n): roll back n tokens of KV (spec-decode reject)."""
        if n > self.pos:
            raise RuntimeError("commit trim underflow")
        self.pos -= n
        self._rope_cache_key = None
        self._rope_cache = None
        for i in range(self.n_owned):
            if self._kc[i] is not None:
                self._kc[i] = self._kc[i][:, :, :self.pos]
                self._vc[i] = self._vc[i][:, :, :self.pos]

    def encode_hidden(self, h) -> bytes:
        return (h.detach().to(self._torch.float32)
                .contiguous().cpu().numpy().tobytes())

    # ---- attention stitch --------------------------------------------------

    def _rope_cos_sin(self, s: int, dtype):
        """(cos, sin) rows for positions [self.pos, self.pos + s), shared by
        every owned layer within one forward/step.

        LUT path: one slice of the load-time table + a dtype cast — no trig,
        no arange launch, and one result reused across layers instead of one
        rope round per layer. Dynamic (NTK/YaRN) rope keeps the module call:
        its frequencies depend on the sequence length, which a position table
        cannot index. The per-(pos, s) cache hands layers 1..n-1 the layer-0
        result; forward()/kv_reset()/kv_trim() advance or roll back self.pos,
        which rekeys it.
        """
        torch = self._torch
        key = (self.pos, s)
        if key != self._rope_cache_key:
            if self._rope_lut_cos is not None:
                end = self.pos + s
                lut_len = int(self._rope_lut_cos.shape[0])
                if end > lut_len:
                    raise RuntimeError(
                        f"position {self.pos}+{s} exceeds the rope table "
                        f"({lut_len} positions)")
                # Qwen3 expects [batch, sequence, rotary dim], even on prefill.
                cos = self._rope_lut_cos[None, self.pos:end, :].to(dtype)
                sin = self._rope_lut_sin[None, self.pos:end, :].to(dtype)
            else:
                pos = torch.arange(self.pos, self.pos + s,
                                   dtype=torch.int64, device=self.device)
                dummy = torch.zeros(1, s, 1, self.head_dim,
                                    device=self.device, dtype=torch.float32)
                cos, sin = self._rope_mod(dummy, pos.unsqueeze(0))
                cos = cos.to(dtype)
                sin = sin.to(dtype)
            self._rope_cache_key = key
            self._rope_cache = (cos, sin)
        return self._rope_cache

    def _attend(self, layer_i, q, k, v, gate):
        torch = self._torch
        s = q.shape[0]
        q4 = q.reshape(1, s, self.n_heads, self.head_dim).transpose(1, 2)
        k4 = k.reshape(1, s, self.n_kv, self.head_dim).transpose(1, 2)
        cos, sin = self._rope_cos_sin(s, self.h_dtype)
        q4, k4 = self._apply_rope(q4, k4.to(self.h_dtype), cos, sin)
        v4 = v.reshape(1, s, self.n_kv, self.head_dim).transpose(1, 2)

        if self._kc[layer_i] is None:
            self._kc[layer_i], self._vc[layer_i] = k4, v4
        else:
            self._kc[layer_i] = torch.cat([self._kc[layer_i], k4], dim=2)
            self._vc[layer_i] = torch.cat([self._vc[layer_i], v4], dim=2)

        kf, vf = self._kc[layer_i], self._vc[layer_i]
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            kf = kf.repeat_interleave(rep, dim=1)
            vf = vf.repeat_interleave(rep, dim=1)
        past = kf.shape[2] - s
        attn_mask, is_causal = None, False
        if s > 1:
            if past == 0:
                is_causal = True
            else:
                # Chunked record mid-stream: query i may attend keys <=
                # past+i (causal with the prior-token offset).
                qi = torch.arange(s, device=self.device)[:, None]
                kj = torch.arange(past + s, device=self.device)[None, :]
                attn_mask = torch.zeros(s, past + s, dtype=self.h_dtype,
                                        device=self.device)
                attn_mask.masked_fill_(kj > past + qi, float("-inf"))
                attn_mask = attn_mask[None, None]
        out = torch.nn.functional.scaled_dot_product_attention(
            q4.to(self.h_dtype), kf.to(self.h_dtype), vf.to(self.h_dtype),
            is_causal=is_causal, attn_mask=attn_mask)
        return out.transpose(1, 2).reshape(s, self.n_heads * self.head_dim)

    # ---- engine-native ops -------------------------------------------------

    def _flat(self, h):
        return h.reshape(-1, h.shape[-1])

    def embed_tokens(self, ids: list[int]):
        torch = self._torch
        t = torch.tensor(ids, dtype=torch.int64, device=self.device)
        h = self.runner.embed_device(t)
        self._pending_pos = len(ids)
        return h

    def forward(self, h):
        torch = self._torch
        h = self._flat(h)
        if h.shape[-1] != self.n_embd:
            raise ValueError(
                f"emmy_backend.forward: record width {h.shape[-1]} != "
                f"n_embd {self.n_embd} (emmy carries a single-plane "
                f"[S,D] carrier; plane-packed or attn-part records are "
                f"not valid full-layer inputs)")
        s = h.shape[0]
        with torch.inference_mode():
            for i in range(self.n_owned):
                residual = h
                q, k, v, *gate = self.runner.forward_layer_pre_device(i, h)
                attn_out = self._attend(i, q, k, v, gate)
                h = self.runner.forward_layer_post_device(
                    i, attn_out.to(self.h_dtype), residual, *gate)
        self.pos += s
        self._rope_cache_key = None
        self._rope_cache = None
        return h.unsqueeze(0) if h.dim() == 2 else h

    def step_component(self, h, cursor: int):
        """Hop records: attn emits [1,S,D_attn+D] — attn_out concat the
        carrier along the feature dim (widths differ: n_heads*head_dim vs
        n_embd, so they cannot stack as planes); mlp splits it back out
        and emits the carrier (1 plane)."""
        torch = self._torch
        attn_dim = self.n_heads * self.head_dim
        width = h.shape[-1]
        if self.parts == "mlp":
            if width != attn_dim + self.n_embd:
                raise ValueError(
                    f"emmy_backend mlp part: record width {width} != "
                    f"{attn_dim}+{self.n_embd} (expected the attn peer's "
                    f"[attn_out|carrier] record)")
            flat = h.reshape(-1, width)
            attn_out, residual = flat[:, :attn_dim], flat[:, attn_dim:]
        else:
            if width != self.n_embd:
                raise ValueError(
                    f"emmy_backend {self.parts} part: record width {width} "
                    f"!= n_embd {self.n_embd} (expected a single-plane "
                    f"carrier record)")
            attn_out, residual = None, self._flat(h)
        s = (attn_out if attn_out is not None else residual).shape[0]
        with torch.inference_mode():
            if self.parts == "attn":
                q, k, v, *gate = self.runner.forward_layer_pre_device(
                    cursor, residual)
                if gate:
                    raise NotImplementedError(
                        "emmy_backend: gated attention layer cannot ride "
                        "the hop wire")
                attn_out = self._attend(cursor, q, k, v, gate)
                out = torch.cat(
                    [attn_out.to(self.h_dtype), residual], dim=-1
                ).unsqueeze(0)
            elif self.parts == "mlp":
                out = self.runner.forward_layer_post_device(
                    cursor, attn_out.to(self.h_dtype), residual)
                out = out.unsqueeze(0) if out.dim() == 2 else out
            else:
                q, k, v, *gate = self.runner.forward_layer_pre_device(
                    cursor, residual)
                attn_out = self._attend(cursor, q, k, v, gate)
                out = self.runner.forward_layer_post_device(
                    cursor, attn_out.to(self.h_dtype), residual, *gate)
                out = out.unsqueeze(0) if out.dim() == 2 else out
        if cursor == self.n_owned - 1:
            self.pos += s
            self._rope_cache_key = None
            self._rope_cache = None
        return out

    def argmax_last(self, h):
        torch = self._torch
        with torch.inference_mode():
            normed = self.runner.final_norm_device(self._flat(h))
            logits = normed @ self._lm_head.t()
            last = logits[-1]
            tok = int(last.argmax().item())
            logits_f16 = (last.to(torch.float16).contiguous().cpu()
                          .numpy().tobytes())
        return tok, logits_f16

    # ---- KV import/export ---------------------------------------------------

    def kv_export_records(self) -> Iterable[tuple[bytes, tuple]]:
        torch = self._torch
        ntok = self.pos
        if ntok == 0:
            return
        for i in range(self.n_owned):
            for buf in (self._kc[i], self._vc[i]):
                rows = buf[0]  # [n_kv, S, hd]
                u16 = (rows.contiguous().view(torch.uint16).cpu().numpy())
                yield u16.tobytes(), (self.n_kv, ntok, self.head_dim)

    def kv_import(self, records) -> int:
        torch = self._torch
        recs = list(records)
        ntok = recs[0][1][1] if recs else 0
        for i in range(self.n_owned):
            pair = []
            for j in range(2):
                data, shape = recs[2 * i + j]
                rows = torch.frombuffer(
                    bytearray(data), dtype=torch.uint16
                ).reshape(self.n_kv, ntok, self.head_dim).view(self.h_dtype)
                pair.append(rows.unsqueeze(0).to(self.device))
            self._kc[i], self._vc[i] = pair
        self.pos = ntok
        return ntok
