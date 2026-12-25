"""The real ls-worker-llamacpp on a tiny random Mamba model, on CPU, with every batch it decodes written down.

It needs no GPU and no download, only a built worker (`make -C native ls-worker-llamacpp`), a C compiler and `gguf`.
The model's answers mean nothing. What a test can check is which rows went into which batch, and that two ways of
reading the same prompt end in the same state."""
import os
import shutil
import struct
import subprocess
import uuid
from pathlib import Path

import numpy as np
import pytest

from layersplice import mailbox

NATIVE = Path(__file__).resolve().parents[1] / "native"
WORKER = Path(os.environ.get("LS_WORKER_LLAMACPP") or NATIVE / "ls-worker-llamacpp")
CC = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
COMMIT, RESET, SNAP, RESTORE = 16, 128, 0x20000, 0x40000
ALL = 0xFFFFFFFF
VOCAB, CTX = 64, 16384

# Counts the rows added to a batch and writes the count when the batch is decoded.
SHIM = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static int rows;
void llama_batch_ext_clear(void *b) {
    static void (*real)(void *);
    if (!real) *(void **) &real = dlsym(RTLD_NEXT, "llama_batch_ext_clear");
    rows = 0;
    real(b);
}
int32_t llama_batch_ext_add_token(void *b, int32_t seq, int32_t id) {
    static int32_t (*real)(void *, int32_t, int32_t);
    if (!real) *(void **) &real = dlsym(RTLD_NEXT, "llama_batch_ext_add_token");
    rows++;
    return real(b, seq, id);
}
int32_t llama_process(void *ctx, int type, void *b) {
    static int32_t (*real)(void *, int, void *);
    if (!real) *(void **) &real = dlsym(RTLD_NEXT, "llama_process");
    FILE *f = fopen(getenv("LS_TEST_BATCH_LOG"), "a");
    if (f) { fprintf(f, "%d\n", rows); fclose(f); }
    return real(ctx, type, b);
}
"""


def need_worker():
    if not WORKER.is_file():
        pytest.skip("build ls-worker-llamacpp first")
    if not CC or os.name != "posix" or os.uname().sysname != "Linux":
        pytest.skip("needs a C compiler and LD_PRELOAD")
    pytest.importorskip("gguf")


def write_model(path: Path) -> None:
    import gguf

    embd, inner, state, conv, rank = 16, 32, 4, 4, 1
    rng = np.random.default_rng(7)

    def noise(*shape, scale=0.3):
        return rng.normal(0, scale, shape).astype(np.float32)

    w = gguf.GGUFWriter(str(path), "mamba")
    w.add_context_length(CTX)
    w.add_embedding_length(embd)
    w.add_feed_forward_length(0)
    w.add_head_count(0)
    w.add_block_count(2)
    w.add_vocab_size(VOCAB)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_ssm_conv_kernel(conv)
    w.add_ssm_inner_size(inner)
    w.add_ssm_state_size(state)
    w.add_ssm_time_step_rank(rank)
    w.add_tokenizer_model("no_vocab")
    w.add_tensor("token_embd.weight", noise(VOCAB, embd, scale=1.0))
    w.add_tensor("output.weight", noise(VOCAB, embd, scale=1.0))
    w.add_tensor("output_norm.weight", np.ones(embd, np.float32))
    for i in range(2):
        b = f"blk.{i}."
        w.add_tensor(b + "attn_norm.weight", np.ones(embd, np.float32))
        w.add_tensor(b + "ssm_in.weight", noise(2 * inner, embd))
        w.add_tensor(b + "ssm_conv1d.weight", noise(inner, conv))
        w.add_tensor(b + "ssm_conv1d.bias", noise(inner))
        w.add_tensor(b + "ssm_x.weight", noise(rank + 2 * state, inner))
        w.add_tensor(b + "ssm_dt.weight", noise(inner, rank))
        w.add_tensor(b + "ssm_dt.bias", noise(inner) - 4)
        w.add_tensor(b + "ssm_a", -np.tile(np.arange(1, state + 1, dtype=np.float32), (inner, 1)))
        w.add_tensor(b + "ssm_d", np.ones(inner, np.float32))
        w.add_tensor(b + "ssm_out.weight", noise(embd, inner))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class Worker:
    """One worker process. `ask` sends a record and returns the reply; `batches` takes what was decoded since."""

    def __init__(self, tmp_path: Path, **env: str):
        self.session = "tiny-" + uuid.uuid4().hex[:12]
        model, shim, self.log = tmp_path / "tiny.gguf", tmp_path / "shim.so", tmp_path / f"{self.session}.log"
        if not model.exists():
            write_model(model)
            source = tmp_path / "shim.c"
            source.write_text(SHIM)
            subprocess.run([CC, "-shared", "-fPIC", "-O1", "-o", str(shim), str(source), "-ldl"], check=True)
        self.log.touch()
        self.w = mailbox.ChannelWriter.create(self.session, "rin", (1, CTX), "u32")
        mailbox.ChannelWriter.create(self.session, "rout", (1, 512), "u32").close()
        self.err = open(tmp_path / f"{self.session}.err", "w+")  # noqa: SIM115  (closed in __exit__)
        self.proc = subprocess.Popen(
            [str(WORKER), "--model", str(model), "--session", self.session, "--layers", "0:99", "--first",
             "--last", "--chan-in", "rin", "--chan-out", "rout", "--n-ctx", str(CTX), "--threads", "1",
             "--n-gpu-layers", "0"],
            # Give this tiny fixture a fixed snapshot budget: host memory pressure must not
            # decide whether the root exists. The refusal tests still override it with one byte.
            stderr=self.err, env={**os.environ, "LS_ROOT_MAX_BYTES": str(64 << 20),
                                 "LD_PRELOAD": str(shim), "LS_TEST_BATCH_LOG": str(self.log), **env})
        self.r = mailbox.ChannelReader.open(self.session, "rout", timeout_s=60)
        self.batches()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.proc.kill()
        self.proc.wait()
        self.err.close()
        self.r.close()
        self.w.close()
        mailbox.destroy(self.session)

    def send(self, words, flags: int = 0) -> None:
        words = list(words)
        self.w.send_frame(struct.pack(f"<{len(words)}I", *words), (1, len(words)), flags, 30 * 10**9)

    def ask(self, words, flags: int = 0) -> list[int]:
        self.send(words, flags)
        try:
            data, _, _, _ = self.r.recv_frame(60 * 10**9)
        except Exception:
            self.err.seek(0)
            raise AssertionError(f"no reply; exit {self.proc.poll()}: {self.err.read()[-1500:]}") from None
        return [x[0] for x in struct.iter_unpack("<I", data[: len(data) // 4 * 4])]

    def decode(self, token: int, n: int) -> list[int]:
        out = [token]
        for _ in range(n):
            out.append(self.ask([out[-1]])[0])
        return out

    def batches(self) -> list[int]:
        rows = [int(x) for x in self.log.read_text().split()]
        self.log.write_text("")
        return rows


def prompt(n: int, seed: int = 1) -> list[int]:
    return np.random.default_rng(seed).integers(1, VOCAB, n).tolist()
