#pragma once
#include "llama.h"
#include "verify_rows.h"

static constexpr int CUDA_VERIFY_ROWS = 8;
// The dense whole-model calibration keeps its proven width; only the Qwen4
// split ring widens, so a width-5..8 mismatch there cannot cost dense VERIFY.
static constexpr int CUDA_VERIFY_DENSE_ROWS = 4;

// Compare teacher-forced rows, not just winners. Caller owns an empty context.
// kv_blocks: submit as the dense worker does, never across a KV pad block.
// copy_prefix: read a prefix once and start every width from a host copy of the state it left, serial rows included.
static int cuda_verify_failures(llama_context * ctx, llama_batch_ext * batch, int vocab,
                                std::initializer_list<int> prefixes, int max_rows = CUDA_VERIFY_ROWS,
                                bool kv_blocks = false, bool continuation = false, bool copy_prefix = false) {
#ifdef HAVE_LLAMA_STATE_SEQ
    std::vector<uint8_t> image;
    int image_rows = 0;
#else
    (void) copy_prefix;
#endif
    // Only the probed rows need logits. Requesting them on a deep prefix would
    // pin prefix*vocab floats on the host for a pass whose output is discarded.
    auto submit = [&](int pos, int n, bool logits) {
#ifdef HAVE_LLAMA_STATE_SEQ
        const bool copy = copy_prefix && !pos && !logits;
        if (copy && image_rows == n) return llama_state_seq_set_data(ctx, image.data(), image.size(), 0) != 0;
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
            // Some memories report less than they write. One larger try, else every width reads the prefix itself.
            image_rows = 0;
            size_t need = llama_state_seq_get_size(ctx, 0);
            for (int i = 0; need && i < 2 && !image_rows; ++i, need *= 2) {
                image.resize(need);
                image.resize(llama_state_seq_get_data(ctx, image.data(), image.size(), 0));
                if (!image.empty()) image_rows = n;
            }
            // The first width starts from the copy too, so no width differs in how its prefix got there.
            if (image_rows) {
                llama_memory_clear(llama_get_memory(ctx), true);
                return llama_state_seq_set_data(ctx, image.data(), image.size(), 0) != 0;
            }
        }
#endif
        return true;
    };
    return verify_rows(vocab, prefixes, max_rows, kv_blocks, continuation,
                       [&] { llama_memory_clear(llama_get_memory(ctx), true); }, submit,
                       [&](int i) { return llama_get_logits_ith(ctx, i); });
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
