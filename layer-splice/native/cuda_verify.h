#pragma once
#include "llama.h"
#include "verify_rows.h"
#include <new>

static constexpr int CUDA_VERIFY_ROWS = 8;
// The dense whole-model calibration keeps its proven width; only the Qwen4
// split ring widens, so a width-5..8 mismatch there cannot cost dense VERIFY.
static constexpr int CUDA_VERIFY_DENSE_ROWS = 4;

// Compare teacher-forced rows, not just winners. Caller owns an empty context.
// kv_blocks: submit as the dense worker does, never across a KV pad block.
// copy_prefix: read a prefix once and start every width from a host copy of the state it left, serial rows included.
static int cuda_verify_failures(llama_context * ctx, llama_batch_ext * batch, int vocab,
                                std::initializer_list<int> prefixes, int max_rows = CUDA_VERIFY_ROWS,
                                bool kv_blocks = false, bool continuation = false, bool copy_prefix = false,
                                int n_ctx = 0) {
#ifdef HAVE_LLAMA_STATE_SEQ
    std::vector<uint8_t> image;
    int image_rows = 0;
    const auto restore = [&] {
        try {
            return llama_state_seq_set_data(ctx, image.data(), image.size(), 0) == image.size();
        } catch (const std::bad_alloc &) {
            return false;
        }
    };
#else
    (void) copy_prefix;
#endif
    // Only the probed rows need logits. Requesting them on a deep prefix would
    // pin prefix*vocab floats on the host for a pass whose output is discarded.
    auto submit = [&](int pos, int n, bool logits) {
#ifdef HAVE_LLAMA_STATE_SEQ
        const bool copy = copy_prefix && !pos && !logits;
        if (copy && image_rows == n) return restore();
#endif
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            llama_pos p = pos + i;
            const int idx = llama_batch_ext_add_token(batch, 0, (1000 + 13 * p) % vocab);
            if (idx < 0) return false;
            llama_batch_ext_set_pos(batch, idx, &p);
            llama_batch_ext_set_output_logits(batch, idx, logits);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return false;
#ifdef HAVE_LLAMA_STATE_SEQ
        if (copy) {
            // Some memories report less than they write. Allow one larger try,
            // but don't let the host copy exceed 4 GiB or overflow on doubling.
            const auto cap = std::min<uint64_t>(image.max_size(), 1ULL << 32);
            image_rows = 0;
            try {
                size_t need = llama_state_seq_get_size(ctx, 0);
                for (int attempt = 0; attempt < 2 && need && need <= cap; ++attempt) {
                    image.resize(need);
                    const size_t got = llama_state_seq_get_data(ctx, image.data(), image.size(), 0);
                    if (got > 0 && got <= need) {
                        image.resize(got);
                        image_rows = n;
                        break;
                    }
                    image = std::vector<uint8_t>();  // don't hold the failed buffer during the larger allocation
                    if (need > cap / 2) break;
                    need *= 2;
                }
            } catch (const std::bad_alloc &) {
                // Capture is only an optimization. The prefix already decoded is still valid.
            }
            if (!image_rows) {
                image = std::vector<uint8_t>();
                copy_prefix = false;
                return true;
            }
            // The first width starts from the copy too. A failed or partial
            // restore is not an optimization failure: fail admission.
            llama_memory_clear(llama_get_memory(ctx), true);
            return restore();
        }
#endif
        return true;
    };
    return verify_rows(vocab, prefixes, max_rows, kv_blocks, continuation,
                       [&] { llama_memory_clear(llama_get_memory(ctx), true); }, submit,
                       [&](int i) { return llama_get_logits_ith(ctx, i); }, n_ctx);
}

// A ring rollback (n_rs_seq) of t rows after a full-width VERIFY must leave the state a serial
// run would have: the next row's logits must match bitwise. t = 0 is a full accept, where the next
// row must replay every pending row. Caller owns an empty context.
static int cuda_rollback_failures(llama_context * ctx, llama_batch_ext * batch, int vocab,
                                  std::initializer_list<int> prefixes, int width = CUDA_VERIFY_ROWS) {
    if (width < 2 || width > CUDA_VERIFY_ROWS) return -1;
    auto submit = [&](int pos, int n, bool all) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            llama_pos p = pos + i;
            const int idx = llama_batch_ext_add_token(batch, 0, (1000 + 13 * p) % vocab);
            if (idx < 0) return false;
            llama_batch_ext_set_pos(batch, idx, &p);
            llama_batch_ext_set_output_logits(batch, idx, all || i == n - 1);
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    };
    auto * mem = llama_get_memory(ctx);
    std::vector<float> ref(vocab);
    int failures = 0;
    for (int prefix : prefixes) {
        for (int t = 0; t < width; ++t) {
            const int keep = width - t;
            llama_memory_clear(mem, true);
            if (!submit(0, prefix, false)) return -1;
            for (int j = 0; j <= keep; ++j) if (!submit(prefix + j, 1, true)) return -1;
            const float * row = llama_get_logits_ith(ctx, 0);
            if (!row) return -1;
            std::memcpy(ref.data(), row, sizeof(float) * vocab);
            llama_memory_clear(mem, true);
            if (!submit(0, prefix, false) || !submit(prefix, width, true)) return -1;
            if (!llama_memory_seq_rm(mem, 0, prefix + keep, -1)) {
                std::fprintf(stderr, "FAIL rollback prefix=%d trim=%d refused\n", prefix, t);
                ++failures;
                continue;
            }
            if (!submit(prefix + keep, 1, true) || !(row = llama_get_logits_ith(ctx, 0))) return -1;
            for (int k = 0; k < vocab; ++k) {
                if (!std::isfinite(row[k]) || std::memcmp(row + k, ref.data() + k, sizeof(float))) {
                    std::fprintf(stderr, "FAIL rollback prefix=%d trim=%d logit=%d %a vs %a\n",
                                 prefix, t, k, row[k], ref[k]);
                    ++failures;
                    break;
                }
            }
        }
    }
    return failures;
}
