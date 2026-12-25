"""The worker's chained VERIFY wiring, without compiling or starting a worker."""
import re
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[2] / "native"
WORKER = (NATIVE / "ls_worker_llamacpp.cpp").read_text()
MANAGED = (NATIVE / "ls_managed.h").read_text()


def test_multibatch_verify_passes_the_actual_last_submit_start_to_rollback():
    # A physical Vulkan submit starting at 255 may have width 1 even
    # when verify_limit is 4. The final retained block starts at the
    # actual base, not at a multiple of the nominal width.
    dispatch = WORKER.split("uint32_t last_submit = 0;", 1)[1].split("if (managed) {", 1)[0]
    assert re.search(
        r"for \(int base = 0, end; base < S; base = end\)\s*\{\s*last_submit = \(uint32_t\) base;", dispatch
    )
    assert "kv_block_rows(pos + base, std::min(S - base, width))" in dispatch
    assert "(prefix || (managed && chain)) && end < S" in dispatch
    assert "if (vtoks[i] != ids[i + 1]) S = end;" in dispatch
    assert re.search(
        r"managed_resolve\(proposed\.data\(\), \(uint32_t\) proposed\.size\(\), vtoks\.data\(\), \(uint32_t\) S,\s*"
        r"chained \? last_submit : 0, chained\);",
        WORKER,
    )
    resolver = MANAGED.split("static inline ManagedRound managed_resolve(", 1)[1]
    assert "m >= last_submit" in resolver.split("// Qwen4 split VERIFY", 1)[0]


def test_failed_draft_rewind_falls_back_before_offering_tokens():
    propose = MANAGED.split("int propose(int32_t anchor, int32_t pos, int k, int32_t * out) override", 1)[1]
    no_proposal, remaining = propose.split("common_speculative_draft(spec.get());", 1)
    assert "offered = 0;" in no_proposal
    rollback, _ = remaining.split("offered =", 1)
    assert re.search(r"llama_memory_seq_rm\([^;]+?\)\) \{\s*synced = false;\s*return 0;\s*\}", rollback)
    # A failed rewind produces no proposal, so accept() cannot call the drafter on an unaligned cache.
    accept = MANAGED.split("void accept(int n) override", 1)[1]
    assert "if (offered) common_speculative_accept(" in accept


def test_observe_does_not_revive_a_drafter_if_its_rewind_fails():
    observe = MANAGED.split("void observe(const int32_t * ids, int n, int32_t pos0) override", 1)[1]
    before_process = observe.split("common_speculative_process", 1)[0]
    assert re.search(r"rewind\(pos0\);\s*if \(!synced\) return;", before_process)
