// Minimal llama.cpp common API double for LsSpecDrafter. No model or backend.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

using llama_tokens = std::vector<int32_t>;
struct llama_model {};
struct llama_context {};
using ggml_backend_dev_t = void *;

struct DFlashFixture {
    llama_context draft;
    bool load = true, partial_trim = true, trim_ok = true, process_ok = true, init_ok = true;
    int begins = 0, generates = 0;
    std::vector<int> trims, accepts, positions;
    llama_tokens proposal{7, 8, 9};
};
inline DFlashFixture dflash;

inline int llama_n_ctx(llama_context *) { return 512; }
inline int llama_n_batch(llama_context *) { return 32; }
inline int llama_n_ubatch(llama_context *) { return 8; }
inline int llama_n_threads(llama_context *) { return 1; }
inline int llama_n_threads_batch(llama_context *) { return 1; }
inline llama_model * llama_get_model(llama_context *) { return nullptr; }
inline int llama_model_meta_val_str(const llama_model *, const char *, char *, size_t) { return 0; }
inline int llama_model_n_layer_nextn(const llama_model *) { return 0; }
inline int llama_model_n_embd_out(const llama_model *) { return 0; }
inline int llama_model_get_vocab(const llama_model *) { return 0; }
inline int llama_vocab_n_tokens(int) { return 0; }
inline llama_context * llama_get_memory(llama_context * ctx) { return ctx; }
inline bool llama_memory_seq_rm(llama_context *, int, int pos, int) {
    dflash.trims.push_back(pos);
    return dflash.trim_ok;
}

struct common_params_speculative {
    int types = 0;
    struct {
        struct { std::string path; } mparams;
        int n_max = 0, n_gpu_layers = 0;
        std::vector<ggml_backend_dev_t> devices;
        llama_context * ctx_tgt = nullptr, * ctx_dft = nullptr;
    } draft;
};
struct common_params {
    common_params_speculative speculative;
    int n_ctx = 0, n_batch = 0, n_ubatch = 0, n_parallel = 0;
    struct { int n_threads = 0; } cpuparams, cpuparams_batch;
};
template<class T>
inline std::vector<T> string_split(const std::string & text, char) { return {T(text)}; }
inline int common_speculative_types_from_gguf(const std::string &) { return 0; }
inline int common_speculative_types_from_names(const std::vector<std::string> &) { return 0; }
inline int common_base_params_to_speculative(const common_params &) { return 0; }
inline constexpr int COMMON_CONTEXT_SEQ_RM_TYPE_PART = 1;
inline int common_context_can_seq_rm(llama_context *) {
    return dflash.partial_trim ? COMMON_CONTEXT_SEQ_RM_TYPE_PART : 0;
}

struct common_batch {
    std::vector<int32_t> positions;
    explicit common_batch(llama_context *) {}
    void clear() { positions.clear(); }
    void add(int32_t, int32_t pos, int, bool) { positions.push_back(pos); }
};
