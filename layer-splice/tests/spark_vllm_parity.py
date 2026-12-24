"""Spark-side vLLM parity harness (runs inside vllm/vllm-openai container).

Two checks vs the engine's own greedy decode:

  A) split   — two ls_worker_gpu --engine vllm subprocesses (layers
               0:N/2 and N/2:N) over real lsp1 mailboxes
  B) standalone LLM.generate greedy reference

Verdict: token ids must match bitwise for all steps.

  python3 tests/spark_vllm_parity.py /hf/hub/models--TinyLlama--...snap

Options, environment and failure reports: spark_parity.py.
"""
import spark_parity as parity


def run_reference(model, n_layers, prompt_ids):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype=parity.DTYPE, gpu_memory_utilization=0.45,
              enforce_eager=True, max_model_len=parity.N_CTX)
    # The split never stops at EOS, so the reference must not either.
    sp = SamplingParams(temperature=0.0, max_tokens=parity.NSTEPS,
                        ignore_eos=True)
    out = llm.generate([{"prompt_token_ids": prompt_ids}], sp)
    return list(out[0].outputs[0].token_ids)


def run_inproc(model, n_layers, prompt_ids):
    """In-process seam check: A(0:half)+B(half:N) chained vs Full(0:N),
    bitwise on the emitted fp32 hidden bytes AND on final tokens."""
    from layersplice.engines import load_backend
    b = load_backend("vllm")
    half = n_layers // 2
    kw = {"n_ctx": parity.N_CTX, "dtype": parity.DTYPE}
    full = b.load(model, 0, n_layers, "all", **kw)
    sa = b.load(model, 0, half, "all", **kw)
    sb = b.load(model, half, n_layers, "all", **kw)
    ids = list(prompt_ids)
    mism = []
    for step in range(parity.NSTEPS):
        hf_ = full.embed_tokens(ids)
        ha = sa.embed_tokens(ids)
        fa, fb = full.forward(hf_), sa.forward(ha)
        wire = sa.encode_hidden(fb)
        hb = sb.decode_hidden(wire, (1, len(ids), sa.n_embd))
        fb2 = sb.forward(hb)
        same_bytes = full.encode_hidden(fa) == sb.encode_hidden(fb2)
        d = (fa.float() - fb2.float()).abs()
        ta, _ = full.argmax_last(fa)
        tb, _ = sb.argmax_last(fb2)
        print(f"step{step}: bytes_equal={same_bytes} maxdiff={d.max().item():.3e} "
              f"ndiff={(d > 0).sum().item()} tok_full={ta} tok_split={tb}",
              flush=True)
        if not same_bytes or ta != tb:
            mism.append(step)
        ids = [ta]
    print("inproc mismatches:", mism)
    return not mism


if __name__ == "__main__":
    parity.main(__doc__, "vllm", run_reference, run_inproc)
