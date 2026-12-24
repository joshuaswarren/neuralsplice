// See common.h here.
#pragma once
#include "common.h"

struct common_speculative_draft_params {
    bool drafting = false;
    int32_t n_max = 0;
    llama_pos pos0 = 0;
    llama_token id_last = 0;
    const llama_tokens * prompt = nullptr;
    llama_tokens * result = nullptr;
    void * result_q = nullptr;
};
struct common_speculative {
    llama_context * target;
    int n_max, drawn = 0, offered = 0;
    common_speculative_draft_params params;
};
struct common_speculative_deleter { void operator()(common_speculative * s) const { delete s; } };
typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;
struct common_speculative_init_result { llama_context * context() { return nullptr; } };
typedef std::unique_ptr<common_speculative_init_result> common_speculative_init_result_ptr;

inline void fake_drafter_check(bool ok, const char * what) {
    if (ok) return;
    fprintf(stderr, "fake drafter: %s\n", what);
    abort();
}
inline std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> &) { return { COMMON_SPECULATIVE_TYPE_FAKE }; }
inline std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string &) { return { COMMON_SPECULATIVE_TYPE_FAKE }; }
inline common_params common_base_params_to_speculative(const common_params & p) { return p; }
inline common_speculative_init_result_ptr common_speculative_init_from_params(common_params &, llama_model *, llama_context *) {
    return std::make_unique<common_speculative_init_result>();
}
inline common_speculative * common_speculative_init(common_params_speculative & p, uint32_t) {
    return new common_speculative{ p.draft.ctx_tgt, p.draft.n_max, 0, 0, {} };
}
inline common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * s, llama_seq_id) { return s->params; }
inline void common_speculative_begin(common_speculative *, llama_seq_id, const llama_tokens &) {}

inline bool common_speculative_process(common_speculative * s, const common_batch & rows) {
    const auto & held = s->target->mem.tokens;
    for (size_t i = 0; i < rows.ids.size(); ++i)
        fake_drafter_check((size_t) rows.pos[i] < held.size() && held[rows.pos[i]] == rows.ids[i], "saw a row the target does not hold");
    return true;
}
inline void common_speculative_draft(common_speculative * s) {
    fake_drafter_check(*s->params.prompt == s->target->mem.tokens, "out of step with the target");
    const char * env = getenv("FAKE_DRAFT_MISS");
    const int miss = env ? atoi(env) : 0;
    fake_memory ahead = s->target->mem;
    llama_token next = s->params.id_last;
    for (int i = 0; i < std::min(s->n_max, s->params.n_max); ++i) {
        next = fake_argmax(ahead.run(&next, 1, true, 0, s->target->pads())[0]);
        s->params.result->push_back(miss && ++s->drawn % miss == 0 ? next ^ 1 : next);
    }
    s->offered = (int) s->params.result->size();
}
inline void common_speculative_accept(common_speculative * s, llama_seq_id, uint16_t n) {
    fake_drafter_check(n <= s->offered, "accepted more than it offered");
}
