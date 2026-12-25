"""What the spark_*_parity.py harnesses share: the split over two
ls_worker_gpu processes, its failure reports, and the command line.

  MODEL_DIR             compare the split with the engine's own greedy decode
  MODEL_DIR --split-only
  MODEL_DIR --inproc    chain both halves in this process, compare bitwise

Environment: DTYPE (default bfloat16), LOGDIR (default /tmp) and REF_TIMEOUT,
the seconds allowed for the reference or --inproc run (default 1800).

Worker output goes to wA.log and wB.log in a per-run directory under $LOGDIR.
If the split does not finish, the end of both logs is printed here. A worker
that is still running is stopped with SIGABRT, so its log ends with its stack.
"""
import contextlib
import faulthandler
import json
import os
import resource
import shutil
import signal
import struct
import subprocess
import sys
import time
import uuid
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("LSP1_LIB", os.path.join(ROOT, "native", "liblsp1.so"))

from layersplice import lsp1py  # noqa: E402

# A native crash in the harness itself must print its stack too; the workers
# get the same through PYTHONFAULTHANDLER.
faulthandler.enable()

NSTEPS = 12
N_CTX = 2048  # engines refuse a length above the model's; TinyLlama has 2048
DTYPE = os.environ.get("DTYPE", "bfloat16")
PROMPT_TEXT = "The capital of France is"
CAP = 1 << 22
STEP_TIMEOUT_S = 600.0  # the first step includes both model loads
REF_TIMEOUT_S = float(os.environ.get("REF_TIMEOUT", "1800"))
LOG_TAIL_LINES = 200


class WorkerFailure(Exception):
    """A split worker died, or no token arrived in time."""


def worker_states(workers):
    """How each worker stands, for a failure report: still running, or the code it exited with."""
    if not workers:
        return "no workers were started"
    codes = {name: proc.poll() for name, proc in workers.items()}
    return "; ".join(
        f"worker {name} " + ("still running" if code is None else f"already exited with code {code}")
        for name, code in codes.items())


def dead_worker(workers, last):
    """Describe a worker that can no longer do its part, or return None.

    On the last step each worker exits 0 after it hands on its record, so a
    clean exit counts as dead only on an earlier step. An empty mapping is
    not "both workers exited": nothing was started.
    """
    if not workers:
        return "no workers were started"
    codes = {name: proc.poll() for name, proc in workers.items()}
    for name, code in codes.items():
        if code is not None and (code != 0 or not last):
            return f"worker {name} exited with code {code}"
    if all(code is not None for code in codes.values()):
        if len(codes) == 1:
            return f"worker {next(iter(codes))} exited with code 0"
        return "both workers exited" if len(codes) == 2 else "all workers exited"
    return None


def next_record(chan, workers, last, timeout_s=STEP_TIMEOUT_S, poll_s=1.0):
    """Next record from chan; WorkerFailure once it can no longer arrive."""
    deadline = time.monotonic() + timeout_s
    while True:
        # Drain a buffered record even if its producer just exited, but do not
        # wait for a dead worker or spend a full poll past the step's deadline.
        dead = dead_worker(workers, last)
        remaining = max(0.0, deadline - time.monotonic())
        rec = chan.consume(0.0 if dead else min(poll_s, remaining))
        if rec is not None:
            return rec
        if dead:
            raise WorkerFailure(dead)
        if time.monotonic() >= deadline:
            raise WorkerFailure(
                f"no token within {timeout_s:g}s, {worker_states(workers)}")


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


def dump_logs(logs, workers=None):
    """The tail of each worker's log, and how each worker ended when it is known.

    A log that cannot be read is named and skipped. A dump that raised would
    hide the failure that asked for it and lose every log after the bad one.
    """
    for name, path in logs.items():
        state = ""
        if workers is not None and name in workers:
            code = workers[name].poll()
            state = (" (still running)" if code is None
                     else f" (exited with code {code})")
        try:
            with open(path, errors="replace") as f:
                tail = deque(f, maxlen=LOG_TAIL_LINES)
        except OSError as err:
            print(f"===== worker {name}: no log at {path} "
                  f"({err.strerror or err}) =====", file=sys.stderr, flush=True)
            continue
        print(f"===== worker {name}: last {len(tail)} lines of {path}{state} =====",
              file=sys.stderr)
        sys.stderr.writelines(tail)
        print(f"===== end of worker {name} =====", file=sys.stderr, flush=True)


def run_split(engine, model, n_layers, prompt_ids, engine_args=()):
    """Greedy tokens from layers 0:N/2 and N/2:N in two worker processes."""
    session = f"spark-parity-{uuid.uuid4().hex}"
    logdir = os.path.join(os.environ.get("LOGDIR", "/tmp"), session)
    os.mkdir(logdir, 0o700)
    print(f"split worker logs: {logdir}", flush=True)
    with contextlib.ExitStack() as resources:
        resources.callback(shutil.rmtree, lsp1py.session_dir(session), ignore_errors=True)

        def channel(name, dtype, ndim):
            handle = lsp1py.Channel.create(lsp1py.channel_path(session, name), name, CAP, dtype, ndim)
            resources.callback(handle.close)
            return handle

        a_in = channel("a_in", lsp1py.LSP1_DTYPE_U32, 2)
        channel("a_out", lsp1py.LSP1_DTYPE_FP32, 3)
        b_out = channel("b_out", lsp1py.LSP1_DTYPE_U32, 2)
        return _run_split(engine, model, n_layers, prompt_ids, engine_args, session, logdir, a_in, b_out)


def _run_split(engine, model, n_layers, prompt_ids, engine_args, session, logdir, a_in, b_out):
    half = n_layers // 2
    # Unbuffered, so a stopped worker's log holds everything it printed.
    # faulthandler adds the Python stack on SIGABRT and on a native crash.
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUNBUFFERED="1",
               PYTHONFAULTHANDLER="1")
    base = [sys.executable,
            os.path.join(ROOT, "layersplice", "ls_worker_gpu.py"),
            "--engine", engine, "--model", model,
            "--n-ctx", str(N_CTX),
            "--session", session]
    for arg in (f"dtype={DTYPE}", *engine_args):
        base += ["--engine-arg", arg]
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
                    base + args, stdout=log, stderr=subprocess.STDOUT,
                    env=env)
        ids = list(prompt_ids)
        for step in range(NSTEPS):
            last = step == NSTEPS - 1
            buf = struct.pack("<%dI" % len(ids), *ids)
            a_in.produce(buf, shape=(1, len(ids)), end=last)
            try:
                payload, shape, flags = next_record(b_out, workers, last)
                if shape != (1, 1, 0) or len(payload) != 4:
                    raise WorkerFailure(f"invalid token record: shape={shape}, bytes={len(payload)}")
                eos = lsp1py.LSP1_END_OF_SESSION
                if flags & ~eos:
                    raise WorkerFailure(f"unexpected record flags: {flags:#x}")
                if bool(flags & eos) != last:
                    raise WorkerFailure("missing end of session" if last else "unexpected end of session")
            except WorkerFailure as e:
                sys.exit(f"split failed at step {step}: {e}")
            tok = struct.unpack("<I", payload)[0]
            toks.append(tok)
            ids = [tok]
    finally:
        finished = len(toks) == NSTEPS
        stop_workers(workers, finished)
        if not finished:
            dump_logs({name: logs[name] for name in workers}, workers)
    # A record can be published before a worker faults or hangs during teardown.
    # Keep the record-first receive semantics, but do not certify a failed run.
    for name, proc in workers.items():
        code = proc.poll()
        if code != 0:
            dump_logs(logs, workers)
            failure = "did not exit" if code is None else f"exited with code {code}"
            sys.exit(f"split failed after final record: worker {name} {failure}")
    return toks


@contextlib.contextmanager
def time_limit(seconds, what, grace_s=60.0):
    """Raise TimeoutError in the block once it has run for `seconds`.

    The exception shows where it was, and unwinding lets an engine stop its
    own processes. Python cannot raise inside a native call that never
    returns: `grace_s` later, print every thread's stack and exit instead.
    """
    def expired(signum, frame):
        raise TimeoutError(f"{what} did not finish within {seconds:g}s")

    before = signal.signal(signal.SIGALRM, expired)
    faulthandler.dump_traceback_later(seconds + grace_s, exit=True)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        faulthandler.cancel_dump_traceback_later()
        signal.signal(signal.SIGALRM, before)


def main(doc, engine, run_reference, run_inproc, engine_args=(),
         split_first=False):
    """Run one harness. The engine-specific runs are called as
    run(model, n_layers, prompt_ids)."""
    if len(sys.argv) < 2:
        sys.exit(f"{doc}\n{__doc__}")
    # A worker stopped with SIGABRT must not also write a core file.
    _, hard = resource.getrlimit(resource.RLIMIT_CORE)
    resource.setrlimit(resource.RLIMIT_CORE, (0, hard))

    model = sys.argv[1]
    with open(os.path.join(model, "config.json")) as f:
        cfg = json.load(f)
    n_layers = cfg["num_hidden_layers"]
    print(f"model n_layers={n_layers} arch={cfg['architectures']}",
          flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    prompt_ids = tok(PROMPT_TEXT, add_special_tokens=True)["input_ids"]
    print("prompt ids:", prompt_ids, flush=True)

    if "--inproc" in sys.argv:
        with time_limit(REF_TIMEOUT_S, "the --inproc run"):
            ok = run_inproc(model, n_layers, prompt_ids)
        sys.exit(0 if ok else 1)

    def split():
        toks = run_split(engine, model, n_layers, prompt_ids, engine_args)
        print("split   :", toks, flush=True)
        return toks

    def reference():
        with time_limit(REF_TIMEOUT_S, "the reference run"):
            toks = run_reference(model, n_layers, prompt_ids)
        print("baseline:", toks, flush=True)
        return toks

    if "--split-only" in sys.argv:
        split()
        return
    if split_first:
        toks, ref = split(), reference()
    else:
        ref, toks = reference(), split()

    n = min(len(ref), len(toks))
    diff = [i for i in range(n) if ref[i] != toks[i]]
    print(f"PARITY {n}/{NSTEPS} steps compared, mismatches={diff}")
    if len(ref) != NSTEPS or len(toks) != NSTEPS:
        print(f"expected {NSTEPS} tokens from each run; reference={len(ref)}, split={len(toks)}")
        sys.exit(1)
    sys.exit(1 if diff else 0)
