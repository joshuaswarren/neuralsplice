"""Spark-side vLLM parity harness (runs inside vllm/vllm-openai container).

Two checks vs the engine's own greedy decode:

  A) split   — two ls_worker_gpu --engine vllm subprocesses (layers
               0:N/2 and N/2:N) over real lsp1 mailboxes
  B) standalone LLM.generate greedy reference

Verdict: token ids must match bitwise for all steps.

  python3 tests/spark_vllm_parity.py /hf/hub/models--TinyLlama--...snap

Worker output goes to $LOGDIR/wA.log and $LOGDIR/wB.log (default /tmp). If the
split does not finish, the end of both logs is printed here. A worker that is
still running then is stopped with SIGABRT, so its log ends with its stack.
"""
import os
import signal
import struct
import subprocess
import sys
import time
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("LSP1_LIB", os.path.join(ROOT, "native", "liblsp1.so"))

from layersplice import lsp1py  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else None
ENGINE = "vllm"
NSTEPS = 12
N_CTX = 2048  # vLLM refuses a length above the model's own; TinyLlama has 2048
DTYPE = os.environ.get("DTYPE", "bfloat16")
PROMPT_TEXT = "The capital of France is"
SID = "p1"
CAP = 1 << 22
STEP_TIMEOUT_S = 600.0  # the first step includes both model loads
LOG_TAIL_LINES = 200


class WorkerFailure(Exception):
    """A split worker died, or no token arrived in time."""


def chan_path(name):
    return lsp1py.channel_path(SID, name)


def dead_worker(workers, last):
    """Describe a worker that can no longer do its part, or return None.

    On the last step each worker exits 0 after it hands on its record, so a
    clean exit counts as dead only on an earlier step.
    """
    for name, proc in workers.items():
        code = proc.poll()
        if code is not None and (code != 0 or not last):
            return f"worker {name} exited with code {code}"
    if all(proc.poll() is not None for proc in workers.values()):
        return "both workers exited"
    return None


def next_record(chan, workers, last, timeout_s=STEP_TIMEOUT_S, poll_s=1.0):
    """Next record from chan; WorkerFailure once it can no longer arrive."""
    deadline = time.monotonic() + timeout_s
    while True:
        # Look before the read: a worker may exit right after it produces.
        dead = dead_worker(workers, last)
        rec = chan.consume(poll_s)
        if rec is not None:
            return rec
        if dead:
            raise WorkerFailure(dead)
        if time.monotonic() >= deadline:
            raise WorkerFailure(
                f"no token within {timeout_s:g}s, workers still running")


def stop_workers(workers, finished):
    """Let finished workers exit by themselves; stop the others now."""
    if not finished:
        for name, proc in workers.items():
            if proc.poll() is None:
                print(f"stopping worker {name} with SIGABRT to log its stack",
                      file=sys.stderr)
                proc.send_signal(signal.SIGABRT)
    for name, proc in workers.items():
        try:
            proc.wait(timeout=60 if finished else 10)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:  # stuck inside the GPU driver
                print(f"worker {name} (pid {proc.pid}) survived SIGKILL",
                      file=sys.stderr)


def dump_logs(logs):
    for name, path in logs.items():
        with open(path, errors="replace") as f:
            tail = deque(f, maxlen=LOG_TAIL_LINES)
        print(f"===== worker {name}: last {len(tail)} lines of {path} =====",
              file=sys.stderr)
        sys.stderr.writelines(tail)
        print(f"===== end of worker {name} =====", file=sys.stderr, flush=True)


def run_split(n_layers, prompt_ids, engine=None, extra=()):
    """Greedy tokens from two workers; the other spark_* harnesses use it too."""
    import shutil
    sdir = os.path.dirname(chan_path("x"))
    if os.path.isdir(sdir):
        shutil.rmtree(sdir)
    os.makedirs(sdir, exist_ok=True)

    a_in = lsp1py.Channel.create(chan_path("a_in"), "a_in", CAP,
                                 lsp1py.LSP1_DTYPE_U32, 2)
    a_out = lsp1py.Channel.create(chan_path("a_out"), "a_out", CAP,
                                  lsp1py.LSP1_DTYPE_FP32, 3)
    b_out = lsp1py.Channel.create(chan_path("b_out"), "b_out", CAP,
                                  lsp1py.LSP1_DTYPE_U32, 2)

    half = n_layers // 2
    logdir = os.environ.get("LOGDIR", "/tmp")
    # Unbuffered, so a stopped worker's log holds everything it printed.
    # faulthandler adds the Python stack on SIGABRT and on a native crash.
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUNBUFFERED="1",
               PYTHONFAULTHANDLER="1")
    base = [sys.executable,
            os.path.join(ROOT, "layersplice", "ls_worker_gpu.py"),
            "--engine", engine or ENGINE, "--model", MODEL,
            "--engine-arg", f"dtype={DTYPE}",
            "--n-ctx", str(N_CTX),
            "--session", SID]
    stages = {
        "A": ["--layers", f"0:{half}", "--first",
              "--chan-in", "a_in", "--chan-out", "a_out"],
        "B": ["--layers", f"{half}:{n_layers}", "--last",
              "--chan-in", "a_out", "--chan-out", "b_out"],
    }
    logs = {name: os.path.join(logdir, f"w{name}.log") for name in stages}

    workers, toks = {}, []
    try:
        for name, args in stages.items():
            with open(logs[name], "w") as log:
                workers[name] = subprocess.Popen(
                    [*base, *extra, *args], stdout=log, stderr=subprocess.STDOUT,
                    env=env)
        ids = list(prompt_ids)
        for step in range(NSTEPS):
            last = step == NSTEPS - 1
            buf = struct.pack("<%dI" % len(ids), *ids)
            a_in.produce(buf, shape=(1, len(ids)), end=last)
            try:
                rec, _, _ = next_record(b_out, workers, last)
            except WorkerFailure as e:
                sys.exit(f"split failed at step {step}: {e}")
            tok = struct.unpack("<I", rec[:4])[0]
            toks.append(tok)
            ids = [tok]
    finally:
        finished = len(toks) == NSTEPS
        stop_workers(workers, finished)
        if not finished:
            dump_logs({name: logs[name] for name in workers})
    return toks


def run_baseline(prompt_ids):
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, dtype=DTYPE, gpu_memory_utilization=0.45,
              enforce_eager=True, max_model_len=N_CTX)
    # The split never stops at EOS, so the reference must not either.
    sp = SamplingParams(temperature=0.0, max_tokens=NSTEPS, ignore_eos=True)
    out = llm.generate([{"prompt_token_ids": prompt_ids}], sp)
    return list(out[0].outputs[0].token_ids)


def run_inproc(n_layers, prompt_ids):
    """In-process seam check: A(0:half)+B(half:N) chained vs Full(0:N),
    bitwise on the emitted fp32 hidden bytes AND on final tokens."""
    from layersplice.engines import load_backend
    b = load_backend("vllm")
    half = n_layers // 2
    kw = {"n_ctx": N_CTX, "dtype": DTYPE}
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


def main():
    import json
    import resource
    if MODEL is None:
        sys.exit(__doc__)
    # A worker stopped with SIGABRT must not also write a core file.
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
        split = run_split(n_layers, prompt_ids)
        print("split   :", split, flush=True)
        return

    ref = run_baseline(prompt_ids)
    print("baseline:", ref, flush=True)
    split = run_split(n_layers, prompt_ids)
    print("split   :", split, flush=True)

    n = min(len(ref), len(split))
    diff = [i for i in range(n) if ref[i] != split[i]]
    print(f"PARITY {n}/{n} steps compared, mismatches={diff}")
    sys.exit(0 if len(ref) == len(split) and not diff else 1)


if __name__ == "__main__":
    main()
