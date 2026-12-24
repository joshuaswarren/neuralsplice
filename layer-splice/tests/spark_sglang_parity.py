"""Spark-side SGLang parity harness (runs inside lmsysorg/sglang container).

Three checks:

  A) split    — two ls_worker_gpu --engine sglang subprocesses (layers
                0:N/2 and N/2:N) over real lsp1 mailboxes
  B) baseline — the engine's own forward path: ModelRunner.extend/decode
                via sglang.benchmark.one_batch (greedy)
  C) inproc   — Full(0:N) vs chained A+B sharing one runner (--inproc)

Verdict: token ids must match for all steps.

  python3 tests/spark_sglang_parity.py /hf/hub/models--Qwen--Qwen3-0.6B/...
"""
import json
import os
import resource
import sys

from spark_vllm_parity import DTYPE, MODEL, NSTEPS, PROMPT_TEXT, run_split

MEM = os.environ.get("MEM_FRAC", "0.25")
WORKER_ARGS = ["--engine-arg", f"mem_frac={MEM}"]


def run_baseline(n_layers, prompt_ids):
    """The engine's own forward path: one_batch's extend/decode over a
    ModelRunner — no LayerSplice machinery on the live path."""
    from layersplice.engines import load_backend
    b = load_backend("sglang")
    st = b.load(MODEL, 0, n_layers, "all", n_ctx=2048, dtype=DTYPE,
                mem_frac=MEM)
    runner = st.runner
    # The engine's forward path consults the graph runners; capture nothing.
    runner.init_cuda_graphs(capture_decode_cuda_graph=False)

    from sglang.benchmark.one_batch import (
        decode, extend, prepare_synthetic_inputs_for_latency_test)
    reqs = prepare_synthetic_inputs_for_latency_test(
        1, len(prompt_ids),
        custom_inputs=[list(prompt_ids)],
        output_len=NSTEPS)
    next_ids, _, batch = extend(reqs, runner)
    out = [int(next_ids[0])]
    for _ in range(NSTEPS - 1):
        next_ids, _ = decode(next_ids, batch, runner)
        out.append(int(next_ids[0]))
    return out


def run_inproc(n_layers, prompt_ids):
    """In-process seam check: A(0:half)+B(half:N) chained vs Full(0:N) on
    a shared runner — bitwise on emitted fp32 bytes AND on tokens."""
    from layersplice.engines import load_backend
    b = load_backend("sglang")
    half = n_layers // 2
    kw = {"n_ctx": 2048, "dtype": DTYPE, "mem_frac": MEM}
    full = b.load(MODEL, 0, n_layers, "all", **kw)
    sa = b.load(MODEL, 0, half, "all", runner=full.runner, **kw)
    sb = b.load(MODEL, half, n_layers, "all", runner=full.runner, **kw)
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
        split = run_split(n_layers, prompt_ids, "sglang", WORKER_ARGS)
        print("split   :", split, flush=True)
        return

    ref = run_baseline(n_layers, prompt_ids)
    print("baseline:", ref, flush=True)
    split = run_split(n_layers, prompt_ids, "sglang", WORKER_ARGS)
    print("split   :", split, flush=True)

    n = min(len(ref), len(split))
    diff = [i for i in range(n) if ref[i] != split[i]]
    print(f"PARITY {n}/{n} steps compared, mismatches={diff}")
    sys.exit(0 if len(ref) == len(split) and not diff else 1)


if __name__ == "__main__":
    main()
