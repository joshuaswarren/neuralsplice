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
"""
import json
import os
import resource
import sys

from spark_vllm_parity import DTYPE, MODEL, NSTEPS, PROMPT_TEXT, run_split


def run_baseline(prompt_ids):
    """emmy's own native generate path: the monolithic whole-model
    compiled program (_CompiledLM, fp16) — the O(S^2) oracle that
    re-runs the whole prefix each step. Greedy argmax sampling."""
    import numpy as np
    from emmy.commands.generate import _CompiledLM, generate

    lm = _CompiledLM.create(MODEL, seq_len=64)
    return generate(lm.logits, list(prompt_ids), max_new_tokens=NSTEPS,
                    eos_ids=None,
                    sampler=lambda lg: int(np.argmax(lg)))


def run_inproc(n_layers, prompt_ids):
    """In-process seam check: A(0:half)+B(half:N) chained vs Full(0:N) —
    bitwise on emitted fp32 bytes AND on tokens."""
    from layersplice.engines import load_backend
    b = load_backend("emmy")
    half = n_layers // 2
    kw = {"n_ctx": 2048, "dtype": DTYPE}
    full = b.load(MODEL, 0, n_layers, "all", **kw)
    sa = b.load(MODEL, 0, half, "all", **kw)
    sb = b.load(MODEL, half, n_layers, "all", **kw)
    ids = list(prompt_ids)
    mism = []
    for step in range(NSTEPS):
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


def main():
    if MODEL is None:
        sys.exit(__doc__)
    # A worker that aborts must not also write a core file.
    _, hard = resource.getrlimit(resource.RLIMIT_CORE)
    resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
    cfg = json.load(open(os.path.join(MODEL, "config.json")))
    n_layers = cfg["num_hidden_layers"]
    print(f"model n_layers={n_layers} arch={cfg['architectures']}",
          flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    prompt_ids = tok(PROMPT_TEXT, add_special_tokens=True)["input_ids"]
    print("prompt ids:", prompt_ids, flush=True)

    if "--inproc" in sys.argv:
        ok = run_inproc(n_layers, prompt_ids)
        sys.exit(0 if ok else 1)

    if "--split-only" in sys.argv:
        split = run_split(n_layers, prompt_ids, "emmy")
        print("split   :", split, flush=True)
        return

    ref = run_baseline(prompt_ids)
    print("baseline:", ref, flush=True)
    split = run_split(n_layers, prompt_ids, "emmy")
    print("split   :", split, flush=True)

    n = min(len(ref), len(split))
    diff = [i for i in range(n) if ref[i] != split[i]]
    print(f"PARITY {n}/{n} steps compared, mismatches={diff}")
    sys.exit(0 if len(ref) == len(split) and not diff else 1)


if __name__ == "__main__":
    main()
