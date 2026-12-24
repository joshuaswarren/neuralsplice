// Managed decode round (LSP1_MANAGED) and the in-worker drafter seam.
#pragma once
#include <cstdint>
#include "lsp1.h"

static inline bool managed_request_ok(uint32_t anchor, uint32_t k, uint32_t vocab, int pos, int ctx, uint32_t ceiling) {
    return anchor < vocab && k <= ceiling && pos >= 0 && pos < ctx && k < (uint32_t) (ctx - pos);
}

static inline uint32_t managed_reply_flags(uint32_t request, uint32_t eog, uint32_t emit) {
    // The ordinal of an EOG on a rejected row must not terminate the request.
    if ((eog >> LSP1_EOG_SHIFT) > emit) eog = 0;
    return eog | (request & LSP1_WANT_PIECES) | LSP1_MANAGED_DONE;
}

static inline bool managed_send_stats(lsp1_channel * out, const uint32_t (&stats)[LSP1_MANAGED_STATS]) {
    const uint32_t shape[3] = { 1, LSP1_MANAGED_STATS, 1 };
    return lsp1_produce(out, stats, sizeof(stats), shape, 0, false) != 0;
}

// The target's own argmax rows settle a round: a proposal counts only while every
// proposal before it matched. The reply is emit = accepted + 1 target tokens.
struct ManagedRound {
    uint32_t accepted, emit, trim;
    bool ok;
};

// argmax[i] follows row i of [anchor, draft...]. A chained verify can stop
// early only on a rejection, and the correction must be in the last submit:
// the recurrent ring cannot trim into an earlier submit. Use the actual
// start row, not a nominal width (the KV pad boundary can shorten a submit).
// Non-chained callers pass 0 and must supply the full window.
static inline ManagedRound managed_resolve(const uint32_t * draft, uint32_t offered,
                                           const uint32_t * argmax, uint32_t rows, uint32_t last_submit,
                                           bool chained = false) {
    uint32_t m = 0;
    while (m < offered && m < rows && draft[m] == argmax[m]) ++m;
    const bool ok = rows <= offered + 1 && m >= last_submit &&
                    (rows == offered + 1 || (chained && m < rows));
    return { m, m + 1, ok ? rows - m - 1 : 0, ok };
}

// Qwen4 split VERIFY is asked for by default exactly when a drafter is attached: without the
// 4-row submit a managed round verifies one row per decode and can only lose to plain decode.
// LS_Q4_SPLIT_VERIFY overrides both ways (1 on, anything else off). Calibration still decides.
static inline bool q4_split_wanted(const char * flag, bool drafter) {
    return flag ? flag[0] == '1' && !flag[1] : drafter;
}

// Proposals only: nothing a drafter returns reaches a reply except through VERIFY.
struct LsDrafter {
    virtual ~LsDrafter() = default;
    // The target just decoded n token rows from position pos0; batch index == row.
    virtual void observe(const int32_t * ids, int n, int32_t pos0) = 0;
    // A trim, restore or reset left the target sequence ending before pos.
    virtual void rewind(int32_t pos) = 0;
    // Up to k tokens to follow anchor, which the target decodes at pos.
    virtual int propose(int32_t anchor, int32_t pos, int k, int32_t * out) = 0;
    // n leading tokens of the last proposal matched the target.
    virtual void accept(int n) = 0;
};

#ifdef HAVE_LLAMA_COMMON
#include "common.h"
#include "speculative.h"
#undef die // common.h's macro would rewrite the worker's own die()

#include <algorithm>
#include <stdexcept>
#include <string>

// llama.cpp's speculators behind the seam. draft-dflash2 reads the target's
// hidden-state taps inside process(), so it has to run in the target's process.
struct LsSpecDrafter final : LsDrafter {
    common_params base;
    common_speculative_init_result_ptr loaded; // draft model and context, ctx_other = target
    common_speculative_ptr spec;
    llama_context * dft = nullptr;
    common_batch seen;
    llama_tokens history, draft; // history: every row the target holds
#ifdef HAVE_LLAMA_CHONK
    std::vector<uint8_t> initial_mtp;
#endif
    int offered = 0;
    // A drafter that missed a row keeps quiet until the next reset.
    bool synced = true, begun = false;

    // Throws when llama.cpp refuses the combination.
    LsSpecDrafter(llama_model * model, llama_context * tgt, const std::string & types,
                  const std::string & draft_model, int n_max, int n_gpu_layers, ggml_backend_dev_t device) : seen(tgt) {
        auto & sp = base.speculative;
        sp.types = types.empty() ? common_speculative_types_from_gguf(draft_model)
                                 : common_speculative_types_from_names(string_split<std::string>(types, ','));
        sp.draft.mparams.path = draft_model;
        sp.draft.n_max = n_max;
        sp.draft.n_gpu_layers = n_gpu_layers;
        if (device) sp.draft.devices = { device, nullptr };
        base.n_ctx = (int32_t) llama_n_ctx(tgt);
        base.n_batch = (int32_t) llama_n_batch(tgt);
        base.n_ubatch = (int32_t) llama_n_ubatch(tgt);
        base.n_parallel = 1;
        base.cpuparams.n_threads = llama_n_threads(tgt);
        base.cpuparams_batch.n_threads = llama_n_threads_batch(tgt);
        auto params_dft = common_base_params_to_speculative(base);
        loaded = common_speculative_init_from_params(params_dft, model, tgt);
        dft = loaded->context();
        if ((!draft_model.empty() || types.find("draft-mtp") != std::string::npos) && !dft)
            throw std::runtime_error("draft model load failed");
        if (device) {
            const auto * head = llama_get_model(dft);
            char arch[64] = {};
            llama_model_meta_val_str(head, "general.architecture", arch, sizeof(arch));
            if (std::string(arch) != "nemochonk" || llama_model_n_layer_nextn(head) != 1 ||
                llama_model_n_embd_out(head) != llama_model_n_embd_out(model) ||
                llama_vocab_n_tokens(llama_model_get_vocab(head)) != llama_vocab_n_tokens(llama_model_get_vocab(model)))
                throw std::runtime_error("expected a matching NemoChonk MTP head");
        }
        if (dft) {
            const auto trim = common_context_can_seq_rm(dft);
            // PrismML reports bounded rollback even for the dense NextN KV on a hybrid trunk.
            bool can_trim = trim == COMMON_CONTEXT_SEQ_RM_TYPE_PART;
#if defined(HAVE_LLAMA_PTQ1) && defined(HAVE_LLAMA_RS_SEQ)
            can_trim |= trim == COMMON_CONTEXT_SEQ_RM_TYPE_RS && types == "draft-mtp" &&
                        (llama_model_ftype(model) & ~LLAMA_FTYPE_GUESSED) == LLAMA_FTYPE_MOSTLY_PTQ1_0 &&
                        llama_n_rs_seq(dft) >= (uint32_t) n_max;
#endif
            if (!can_trim) throw std::runtime_error("draft context cannot trim positions");
        }
        sp.draft.ctx_tgt = tgt;
        sp.draft.ctx_dft = dft;
        spec.reset(common_speculative_init(sp, 1));
        if (!spec) throw std::runtime_error("no speculative implementation matches --draft-spec");
#ifdef HAVE_LLAMA_CHONK
        if (device && !common_speculative_get_state(spec.get(), 0, initial_mtp))
            throw std::runtime_error("cannot save initial MTP hidden row");
#endif
    }

    void observe(const int32_t * ids, int n, int32_t pos0) override {
        if ((size_t) pos0 > history.size()) synced = false;
        if (synced && (size_t) pos0 < history.size()) rewind(pos0);
        if (!synced) return; // A failed rewind cannot be cured by processing rows at the wrong position.
        seen.clear();
        for (int i = 0; i < n; ++i) seen.add(ids[i], pos0 + i, 0, false);
        synced = common_speculative_process(spec.get(), seen);
        if (synced) history.insert(history.end(), ids, ids + n);
    }

    void rewind(int32_t pos) override {
        if (pos == 0) {
            synced = true;
            begun = false;
            offered = 0;
#ifdef HAVE_LLAMA_CHONK
            if (!initial_mtp.empty()) common_speculative_set_state(spec.get(), 0, initial_mtp);
#endif
        }
        if ((size_t) pos > history.size()) synced = false;
        if (!synced) return;
        if (dft && !llama_memory_seq_rm(llama_get_memory(dft), 0, pos, -1)) {
            synced = false;
            return;
        }
        history.resize(pos);
    }

    int propose(int32_t anchor, int32_t pos, int k, int32_t * out) override {
        offered = 0;
        if (!synced || (size_t) pos != history.size() || k <= 0) return 0;
        if (!begun) common_speculative_begin(spec.get(), 0, history);
        begun = true;
        draft.clear();
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.n_max = k;
        dp.pos0 = pos;
        dp.id_last = anchor;
        dp.prompt = &history;
        dp.result = &draft;
        dp.result_q = nullptr;
        common_speculative_draft(spec.get());
        // As llama-server does: drop what the drafter decoded past the committed
        // boundary. VERIFY feeds the same rows back through observe().
        if (dft && !llama_memory_seq_rm(llama_get_memory(dft), 0, pos, -1)) {
            synced = false;
            return 0; // The target can still decode its anchor, but this draft cannot be replayed.
        }
        offered = (int) std::min<size_t>(draft.size(), k);
        std::copy_n(draft.begin(), offered, out);
        return offered;
    }

    void accept(int n) override {
        if (synced && offered) common_speculative_accept(spec.get(), 0, (uint16_t) n);
        offered = 0;
    }
};
#endif
