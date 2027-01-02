"""SGLang backend for ls_worker_gpu — layer-range executor over stock
SGLang modules, driven outside the scheduler.

Parity argument: the same decoder-layer modules run with the same weights,
positions, attention backend, and KV pool as a standalone `Engine.generate`
decode, so a contiguous layer range produces the same activations.

Seams (this fork threads residual state through forward_batch, not the
return tuple — sglang.srt.layers.layer_boundary.residual):

1. Injection: a fresh residual stream + the wire tensor passed as the first
   owned layer's input. `attn_boundary.prepare` treats it as the residual
   stream itself — the same idiom as vLLM's residual=None.

2. Emission: `stream_of(fb).export(hidden)` returns the (value, residual)
   pair the engine keeps separate; the wire carries value + residual
   materialized in fp32.

3. Tail norm: `residual_batch.final_norm` applies the fused add+RMSNorm on
   the unmaterialized pair, exactly as the engine's own last rank does —
   argmax_last therefore does not see the materialized rounding.

Forward plumbing follows sglang.benchmark.one_batch: one persistent Req +
ScheduleBatch; prepare_for_extend on the first record, prepare_for_decode
after (seq_lens increments drive positions; Req token history is unused).
"""

from __future__ import annotations

from array import array
from typing import Iterable


def load(model_path, lo, hi, parts, n_ctx=8192, **kw):
    return _Stage(model_path, lo, hi, parts, n_ctx, **kw)


class _Stage:
    def __init__(self, model_path, lo, hi, parts, n_ctx=8192,
                 dtype="bfloat16", device="cuda", **kw):
        import torch
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.distributed import bootstrap
        from sglang.srt.entrypoints.engine import _set_envs_and_config
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.server_args import PortArgs, ServerArgs
        from sglang.srt.runtime_context import (
            SpawnRanks, publish, spawn_world_rank)

        self._torch = torch
        self.parts = parts
        self.lo = lo
        self.n_ctx = n_ctx
        self.n_owned = hi - lo
        self.pos = 0
        self.device = device
        self.h_dtype_name = "fp32"
        self.h_dtype = {"bfloat16": torch.bfloat16,
                        "float16": torch.float16,
                        "float32": torch.float32}[dtype]

        # CUDA-graph runners are never invoked: the backend drives layers
        # directly, bypassing ModelRunner.forward entirely.
        self.server_args = ServerArgs(
            model_path=model_path, dtype=dtype,
            context_length=n_ctx, mem_fraction_static=0.45,
            log_level="warning")
        self.server_args.resolve_once()
        _set_envs_and_config(self.server_args)
        self.port_args = PortArgs.init_new(self.server_args)
        self.model_config = ModelConfig.from_server_args(self.server_args)

        shared = kw.get("runner")
        if shared is not None:
            # Second stage in the same process: init_parallel_runtime can
            # only run once, and pools/allocator are per-runner — reuse
            # them; this stage gets its own Req row and KV slots.
            self.runner = shared
            self.server_args = self.runner.server_args
            self.model_config = self.runner.model_config
        else:
            publish(self.server_args, role="scheduler",
                    ranks=SpawnRanks(
                        world_rank=spawn_world_rank(
                            self.server_args, tp_rank=0, pp_rank=0),
                        gpu_id=0))
            bootstrap.init_parallel_runtime(
                server_args=self.server_args, device=f"{device}:0",
                dist_port=self.port_args.nccl_port)
            bootstrap.init_layer_runtime(model_config=self.model_config)
            self.runner = ModelRunner(
                model_config=self.model_config,
                mem_fraction_static=float(kw.get("mem_frac", 0.45)),
                gpu_id=0, nccl_port=self.port_args.nccl_port,
                server_args=self.server_args)
            self.runner.alloc_memory_pool()
            self.runner.init_attention_backends()

        self.model = self.runner.model          # e.g. Qwen3ForCausalLM
        inner = self.model.model                # e.g. Qwen3Model
        self.layers = list(inner.layers)[lo:hi]
        self.norm = inner.norm
        cfg = self.model_config.hf_config
        self.n_embd = cfg.hidden_size
        self.n_kv = getattr(cfg, "num_key_value_heads",
                            cfg.num_attention_heads)
        self.head_dim = getattr(cfg, "head_dim",
                                cfg.hidden_size // cfg.num_attention_heads)

        self._req = None
        self._batch = None   # persistent ScheduleBatch across records
        self._fb = None      # forward_batch of the current record
        self._tail_hidden = None  # stream-owned last-layer output for final_norm
        self._wire_residual = None  # plane 1 from decode_hidden (pending case)
        self._wire_written = False  # 3-plane record = written residual

    # ---- ScheduleBatch / ForwardBatch plumbing (from one_batch) ----------

    def _new_batch(self, n_tok, extend_start=0, prefix_indices=None):
        from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
        from sglang.srt.runtime_context import get_schedule
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from types import SimpleNamespace

        req = Req(rid=0, origin_input_text="",
                  origin_input_ids=array("q", [0] * n_tok),
                  sampling_params=SamplingParams(temperature=0,
                                               max_new_tokens=self.n_ctx))
        req.full_untruncated_fill_ids = req.origin_input_ids
        req.logprob_start_len = -1
        req.extend_start_loc = extend_start
        req.extend_end = len(req.origin_input_ids)
        if prefix_indices is not None:
            req.prefix_indices = prefix_indices

        tree_cache = SimpleNamespace(
            page_size=get_schedule().page_size,
            device=self.runner.device,
            req_to_token_pool=self.runner.req_to_token_pool,
            token_to_kv_pool_allocator=self.runner.token_to_kv_pool_allocator,
            supports_swa=lambda: False,
            supports_mamba=lambda: False,
            supports_prefix_sharing=lambda: True,
            evict=lambda params: None,
            maybe_hand_to_session=lambda req: None)

        batch = ScheduleBatch.init_new(
            reqs=[req],
            req_to_token_pool=self.runner.req_to_token_pool,
            token_to_kv_pool_allocator=self.runner.token_to_kv_pool_allocator,
            tree_cache=tree_cache,
            model_config=self.runner.model_config,
            enable_overlap=False,
            spec_algorithm=SpeculativeAlgorithm.NONE)
        batch.prepare_for_extend()
        if batch.input_ids is None and batch.prefill_input_ids_cpu is not None:
            batch.input_ids = batch.prefill_input_ids_cpu.to(
                batch.device, non_blocking=True)
            batch.prefill_input_ids_cpu = None
        self._req = req
        return batch

    def _forward_batch(self, n_tok):
        torch = self._torch
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        if self._batch is None:
            self._batch = self._new_batch(n_tok)
        else:
            if n_tok != 1:
                # Post-prefill batched record (VERIFY chunk / multi-token
                # step): carry the existing KV slots in [0, pos) into the new
                # Req via prefix_indices so attention reads the cached prefix
                # rather than uninitialized slots, then free only the old row.
                old_req = self._req
                prefix_indices = None
                old_row = None
                if old_req is not None and self.pos > 0:
                    old_row = int(old_req.req_pool_idx)
                    prefix_indices = self.runner.req_to_token_pool.req_to_token[
                        old_row, :self.pos].clone()
                self._batch = self._new_batch(
                    self.pos + n_tok,
                    extend_start=self.pos,
                    prefix_indices=prefix_indices)
                if old_row is not None:
                    self.runner.req_to_token_pool.free(old_row)
            else:
                self._batch.input_ids = torch.zeros(
                    n_tok, dtype=torch.int64, device=self.device)
                self._batch.prepare_for_decode()
        fb = ForwardBatch.init_new(
            self._batch, self.runner,
            return_hidden_states_before_norm=False)
        if self.parts in ("all", "attn"):
            self.runner.attn_backend.init_forward_metadata(fb)
        self.runner._prepare_eager_forward_batch(fb)
        self._fb = fb
        return fb

    def _ctx(self, fb):
        """forward_context wiring the runner's attn_backend — the eager
        half of ModelRunner._forward_raw."""
        from sglang.srt.model_executor.forward_context import (
            ForwardContext, forward_context)
        return forward_context(
            ForwardContext(attn_backend=self.runner.attn_backend),
            forward_batch=fb)

    # ---- wire codec -------------------------------------------------------

    def decode_hidden(self, buf: bytes, shape):
        torch = self._torch
        n = 1
        for d in shape:
            if d:
                n *= d
        h = torch.frombuffer(bytearray(buf), dtype=torch.float32,
                             count=n).reshape(*[d or 1 for d in shape])
        h = h.to(device=self.device, dtype=self.h_dtype)
        # Plane-encoded residual-stream state (see _materialize).
        self._wire_residual = None
        self._wire_written = False
        if h.dim() >= 3 and h.shape[0] == 2:
            self._wire_residual = h[1]
            h = h[0]
        elif h.dim() >= 3 and h.shape[0] == 3:
            self._wire_written = True
            h = h[0]
        return h


    def kv_reset(self):
        """RESET|COMMIT or COMMIT(0xFFFFFFFF): drop the request entirely.
        The persistent ScheduleBatch is torn down so the next record
        allocates a fresh Req row and req_to_token slots."""
        self.pos = 0
        self._req = None
        self._batch = None
        self._fb = None
        self._tail_hidden = None
        self._wire_residual = None
        self._wire_written = False

    def kv_trim(self, n: int):
        """COMMIT(n): roll back n tokens of KV (spec-decode reject).
        req_to_token keeps stale rows past pos, but attention is bounded
        by the request seq len — shrinking it hides the tail."""
        if n > self.pos:
            raise RuntimeError("commit trim underflow")
        self.pos -= n
        req = self._req
        if req is not None:
            for attr in ("extend_end", "seqlen"):
                if hasattr(req, attr):
                    try:
                        setattr(req, attr, self.pos)
                    except Exception:
                        pass

    def encode_hidden(self, h) -> bytes:
        return (h.detach().to(self._torch.float32)
                .contiguous().cpu().numpy().tobytes())

    # ---- engine-native ops -----------------------------------------------

    def _flat(self, h):
        return h.reshape(-1, self.n_embd)

    def _materialize(self, hidden, fb):
        """Stream export -> wire planes.

        [2,S,D]: value + carried residual (the pending case).
        [3,S,D]: written residual in plane 0 (planes 1-2 padding).
        [1,S,D]: uninitialized stream (not expected mid-stack).
        """
        torch = self._torch
        from sglang.srt.layers.layer_boundary.residual import (
            batch as residual_batch)
        stream = residual_batch.stream_of(fb)
        pending = stream.pending
        if pending is not None and not pending.update.is_plain_add:
            raise NotImplementedError(
                "sglang_backend: non-plain residual update at wire boundary")
        written = pending is None and stream.residual is not None
        value, residual = stream.export(hidden)
        if written:
            z = torch.zeros_like(value)
            return torch.stack([value, z, z])
        if residual is None:
            if pending is not None:
                # pending contribution, no written residual: a zero
                # residual plane reconstructs the same state (x+0 == x).
                return torch.stack([value, torch.zeros_like(value)])
            return value.unsqueeze(0)
        if value.dtype != residual.dtype:
            raise NotImplementedError(
                "sglang_backend: value/residual dtype mismatch "
                f"{value.dtype} vs {residual.dtype}")
        return torch.stack([value, residual])

    def _inject_stream(self, flat, fb):
        """Rebuild the residual stream the wire planes describe, returning
        the first owned layer's input. Mirrors import_replay_handoff."""
        from sglang.srt.layers.layer_boundary.residual import (
            batch as residual_batch)
        from sglang.srt.layers.layer_boundary.residual.add_norm import (
            PLAIN_ADD)
        residual = self._wire_residual
        written = self._wire_written
        self._wire_residual = None
        self._wire_written = False
        if residual is None and not written:
            residual_batch.start(fb)
            return flat
        return residual_batch.import_replay_handoff(
            residual_batch.ReplayHandoff(flat, residual, PLAIN_ADD, written),
            fb)

    def embed_tokens(self, ids: list[int]):
        torch = self._torch
        t = torch.tensor(ids, dtype=torch.int64, device=self.device)
        return self.model.model.embed_tokens(t).unsqueeze(0)

    def _attn_part(self, layer, positions, hidden, fb):
        hidden = layer.attn_boundary.prepare(hidden, fb)
        n_tok = (hidden[0] if isinstance(hidden, tuple) else hidden).shape[0]
        if n_tok:
            hidden = layer.self_attn(positions=positions,
                                     hidden_states=hidden,
                                     forward_batch=fb)
        return layer.attn_boundary.finish(hidden, fb)

    def _mlp_part(self, layer, hidden, fb):
        hidden = layer.ffn_boundary.prepare(hidden, fb)
        hidden = layer.mlp(hidden, forward_batch=fb)
        return layer.ffn_boundary.finish(hidden, fb)

    def _run_layers(self, h):
        torch = self._torch
        flat = self._flat(h)
        s = flat.shape[0]
        fb = self._forward_batch(s)
        positions = fb.positions
        with torch.inference_mode(), self._ctx(fb):
            hidden = self._inject_stream(flat, fb)
            if self.parts == "all":
                for layer in self.layers:
                    hidden = layer(positions, hidden, fb)
            elif self.parts == "attn":
                for layer in self.layers:
                    hidden = self._attn_part(layer, positions, hidden, fb)
            else:
                for layer in self.layers:
                    hidden = self._mlp_part(layer, hidden, fb)
            # Keep the stream-owned output: final_norm validates object
            # identity against the residual stream, so argmax_last cannot
            # use the materialized/reshaped copy.
            self._tail_hidden = hidden
            out = self._materialize(hidden, fb)
        self.pos += s
        # out is [P,S,D] — plane-encoded stream state; encode_hidden
        # serializes it as-is and the peer's decode_hidden splits planes.
        return out

    def forward(self, h):
        return self._run_layers(h)

    def step_component(self, h, cursor: int):
        torch = self._torch
        flat = self._flat(h)
        s = flat.shape[0]
        if cursor == 0:
            fb = self._forward_batch(s)
            self._hop_fb = fb
        fb = self._hop_fb
        layer = self.layers[cursor]
        with torch.inference_mode(), self._ctx(fb):
            # Every hop record carries a full stream pair — rebind the
            # residual stream for this record, not just at cursor 0.
            flat = self._inject_stream(flat, fb)
            if self.parts == "attn":
                hidden = self._attn_part(layer, fb.positions, flat, fb)
            elif self.parts == "mlp":
                hidden = self._mlp_part(layer, flat, fb)
            else:
                hidden = layer(fb.positions, flat, fb)
            out = self._materialize(hidden, fb)
        if cursor == self.n_owned - 1:
            self._tail_hidden = hidden
            self.pos += s
        return out

    def argmax_last(self, h):
        torch = self._torch
        from sglang.srt.layers.layer_boundary.residual import (
            batch as residual_batch)
        tail = self._tail_hidden if self._tail_hidden is not None \
            else self._flat(h)
        with torch.inference_mode():
            fb = self._fb
            normed = residual_batch.final_norm(
                tail, fb, self.norm, skip_empty=True)
            proc = getattr(self.model, "logits_processor", None)
            if proc is not None:
                logits = proc(fb.input_ids, normed, self.model.lm_head, fb)
                logits = logits.next_token_logits
            else:
                logits = self.model.lm_head(normed)
                if isinstance(logits, tuple):
                    logits = logits[0]
            logits = logits.reshape(-1, logits.shape[-1])
            last = logits[-1]
            tok = int(last.argmax().item())
            logits_f16 = (last.to(torch.float16).contiguous().cpu()
                          .numpy().tobytes())
        return tok, logits_f16

    # ---- KV import/export ---------------------------------------------------

    def _req_slots(self, n):
        pool = self.runner.req_to_token_pool
        idx = self._batch.req_pool_indices[0]
        return pool.req_to_token[idx, :n].to(self._torch.int64)

    def _kv_layers(self):
        pool = self.runner.token_to_kv_pool
        for layer in self.layers:
            attn = layer.self_attn.attn
            lid = attn.layer_id
            yield (pool.get_key_buffer(lid), pool.get_value_buffer(lid))

    def kv_export_records(self) -> Iterable[tuple[bytes, tuple]]:
        torch = self._torch
        ntok = self.pos
        if ntok == 0:
            return
        slots = self._req_slots(ntok)
        for k_buf, v_buf in self._kv_layers():
            for buf in (k_buf, v_buf):
                rows = buf[slots]  # [S, n_kv, hd] (or [S, n_kv*hd])
                rows = rows.reshape(ntok, self.n_kv, self.head_dim)
                u16 = (rows.permute(1, 0, 2).contiguous()
                       .view(torch.uint16).cpu().numpy())
                yield u16.tobytes(), (self.n_kv, ntok, self.head_dim)

    def kv_import(self, records) -> int:
        torch = self._torch
        recs = list(records)
        ntok = recs[0][1][1] if recs else 0
        if self._batch is None:
            # Re-patriated consumer: stand up a batch covering ntok tokens so
            # req slots and seq lens exist before scatter. Keep it — the next
            # record continues the same seq through prepare_for_decode.
            self._forward_batch(ntok)
        slots = self._req_slots(ntok)
        for li, (k_buf, v_buf) in enumerate(self._kv_layers()):
            for buf, rec in ((k_buf, recs[2 * li]),
                             (v_buf, recs[2 * li + 1])):
                data, shape = rec
                rows = torch.frombuffer(
                    bytearray(data), dtype=torch.uint16
                ).reshape(self.n_kv, ntok, self.head_dim).view(buf.dtype)
                rows = rows.permute(1, 0, 2)  # [S, n_kv, hd]
                buf[slots] = rows.reshape(ntok, -1).to(buf.dtype).reshape(
                    ntok, *buf[slots].shape[1:])
        self.pos = ntok
        return ntok
