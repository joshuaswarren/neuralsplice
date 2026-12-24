// Test double for the llama-common speculators behind LsSpecDrafter (see llama.h here). The drafter copies the target
// and decodes ahead, so its proposals are right except every FAKE_DRAFT_MISS-th one. It aborts when the worker shows it
// other rows than the target holds: a real drafter would only get worse, and no token would tell.
#pragma once
#include "llama.h"
#include <memory>
#include <sstream>

typedef std::vector<llama_token> llama_tokens;
enum common_speculative_type { COMMON_SPECULATIVE_TYPE_FAKE };
enum common_context_seq_rm_type { COMMON_CONTEXT_SEQ_RM_TYPE_PART, COMMON_CONTEXT_SEQ_RM_TYPE_RS };
inline common_context_seq_rm_type common_context_can_seq_rm(llama_context *) { return COMMON_CONTEXT_SEQ_RM_TYPE_PART; }

struct common_params_speculative {
    std::vector<common_speculative_type> types;
    struct {
        struct { std::string path; } mparams;
        int n_max = 0, n_gpu_layers = 0;
        std::vector<ggml_backend_dev_t> devices;
        llama_context * ctx_tgt = nullptr, * ctx_dft = nullptr;
    } draft;
};
struct common_params {
    common_params_speculative speculative;
    int32_t n_ctx = 0, n_batch = 0, n_ubatch = 0, n_parallel = 0;
    struct { int n_threads = 0; } cpuparams, cpuparams_batch;
};
struct common_batch {
    llama_tokens ids;
    std::vector<llama_pos> pos;
    explicit common_batch(llama_context *) {}
    void clear() { ids.clear(); pos.clear(); }
    void add(llama_token id, llama_pos p, llama_seq_id, bool) { ids.push_back(id); pos.push_back(p); }
};
template <class T> std::vector<T> string_split(const std::string & text, char delim) {
    std::vector<T> parts;
    std::stringstream in(text);
    for (std::string part; std::getline(in, part, delim);) parts.push_back(part);
    return parts;
}
