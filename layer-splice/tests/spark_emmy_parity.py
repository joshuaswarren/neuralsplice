"""Spark-side emmy parity harness (runs inside the emmy container).

Three checks:

  A) split    — two ls_worker_gpu --engine emmy subprocesses (layers
                0:N/2 and N/2:N) over real lsp1 mailboxes
  B) baseline — emmy's own native path: the monolithic whole-model
                program (_CompiledLM, fp16, greedy) — no LayerSplice
                machinery on the live path
  C) inproc   — Full(0:N) vs chained A+B stages (--inproc): bitwise on
                emitted fp32 bytes AND on tokens

Verdict: token ids must match for all steps.

  python3 tests/spark_emmy_parity.py /hf/hub/models--Qwen--Qwen3-0.6B/...

The baseline compiles the whole model on the CPU. For Qwen3-0.6B on a GB10 it
had not finished after 90 minutes (receipts/spark-gb10-emmy-parity.json), so
the split runs first and the baseline stops at REF_TIMEOUT. For models that
size use --split-only and --inproc and compare their tokens.

Other options, environment and failure reports: spark_parity.py.
"""
import spark_parity as parity


def run_reference(model, n_layers, prompt_ids):
    """emmy's own native generate path: the monolithic whole-model
    compiled program (_CompiledLM, fp16) — the O(S^2) oracle that
    re-runs the whole prefix each step. Greedy argmax sampling."""
    import numpy as np
    from emmy.commands.generate import _CompiledLM, generate

    lm = _CompiledLM.create(model, seq_len=64)
    return generate(lm.logits, list(prompt_ids), max_new_tokens=parity.NSTEPS,
                    eos_ids=None,
                    sampler=lambda lg: int(np.argmax(lg)))


def run_inproc(model, n_layers, prompt_ids):
    """In-process seam check: A(0:half)+B(half:N) chained vs Full(0:N) —
    bitwise on emitted fp32 bytes AND on tokens."""
    from layersplice.engines import load_backend
    b = load_backend("emmy")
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
        hb = sb.decode_hidden(wire, tuple(fb.shape))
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
    parity.main(__doc__, "emmy", run_reference, run_inproc, split_first=True)
