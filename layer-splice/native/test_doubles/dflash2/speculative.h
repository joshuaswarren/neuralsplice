#pragma once
#include "common.h"
#include <memory>

struct common_speculative_init_result {
    llama_context * context() { return dflash.load ? &dflash.draft : nullptr; }
};
using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;
inline common_speculative_init_result_ptr common_speculative_init_from_params(int, llama_model *, llama_context *) {
    return std::make_unique<common_speculative_init_result>();
}

struct common_speculative {
    struct Params {
        bool drafting = false;
        int n_max = 0, pos0 = 0, id_last = 0;
        llama_tokens * prompt = nullptr, * result = nullptr;
        void * result_q = nullptr;
    } params;
};
using common_speculative_ptr = std::unique_ptr<common_speculative>;
inline common_speculative * common_speculative_init(const common_params_speculative &, int) {
    return dflash.init_ok ? new common_speculative : nullptr;
}
inline bool common_speculative_process(common_speculative *, const common_batch & batch) {
    dflash.positions.insert(dflash.positions.end(), batch.positions.begin(), batch.positions.end());
    return dflash.process_ok;
}
inline void common_speculative_begin(common_speculative *, int, const llama_tokens &) {
    ++dflash.begins;
}
inline common_speculative::Params & common_speculative_get_draft_params(common_speculative * spec, int) {
    return spec->params;
}
inline void common_speculative_draft(common_speculative * spec) {
    ++dflash.generates;
    *spec->params.result = dflash.proposal;
}
inline void common_speculative_accept(common_speculative *, int, uint16_t n) {
    dflash.accepts.push_back(n);
}
