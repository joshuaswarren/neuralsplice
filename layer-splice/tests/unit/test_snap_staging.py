"""ON_DEVICE seq-snapshot staging failure must not crash the worker.

Regression for the ON_DEVICE staging OOM finding on neuralsplice#305: the pinned
llama_io_write_device destructor allocated device-side staging buffers
without null checks, and ggml_backend_tensor_copy_n dereferenced the
null tensor buffers on staging OOM — a SIGSEGV before the worker's host
retry could run. The fix in llama-ls-partial.patch runs the staging
eagerly inside state_seq_get_data's try via an idempotent finish(),
flags the failure through llama_ls_seq_staging_failed(), and
ls_worker_llamacpp skips dst growth and takes the host image instead of
repeating the same device allocation. LLAMA_LS_STAGING_FAIL_ALLOC=1
forces the failure path for hardware verification.
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
PATCH = os.path.join(SRC, "native", "llama-ls-partial.patch")
WORKER = os.path.join(SRC, "native", "ls_worker_llamacpp.cpp")


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def test_patch_runs_staging_inside_try_and_guards_copy():
    text = _read(PATCH)
    # the deferred staging moved out of the destructor into an
    # idempotent finish() the get_data path can call inside its try
    assert "void finish()" in text
    assert "io_dev->finish()" in text
    assert "~llama_io_write_device()" in text
    # failed staging allocs leave bufferless cpy tensors; the guard must
    # skip ggml_backend_tensor_copy_n and flag the failure
    assert "staging_ok" in text
    assert "t->buffer != nullptr" in text
    assert "failed_ = true" in text
    # callers distinguish staging OOM from dst capacity through the flag
    assert "ls_seq_staging_failed = true" in text
    assert "llama_ls_seq_staging_failed" in text
    assert "LLAMA_LS_SEQ_STAGING_STATUS" in text
    # deterministic fault injection for the forced-allocation-failure test
    assert "LLAMA_LS_STAGING_FAIL_ALLOC" in text


def test_worker_skips_growth_and_takes_host_image_on_staging_failure():
    text = _read(WORKER)
    # the grow loop must consult the staging flag so a staging OOM does
    # not double snap_buf and repeat the same device allocation
    assert "llama_ls_seq_staging_failed(ctx)" in text
    assert "snap_staging_failed()" in text
    assert "wr == 0 && !snap_staging_failed()" in text
    # retry count is bounded
    assert "snap_grows++ < 32" in text
    # the existing host-image fallback stays intact: host_state_save is the
    # plain get_data when LS_SNAP_EXACT_KV is unset, and the ext form with
    # the exact flag when set
    assert "snap_host = true" in text
    assert "llama_state_seq_get_data(ctx, dst, size, 0)" in text
    assert "llama_state_seq_get_data_ext(ctx, dst, size, 0, LLAMA_LS_STATE_SEQ_FLAGS_EXACT_KV)" in text
    assert "wr = host_state_save(snap_buf.data(), snap_buf.size())" in text
