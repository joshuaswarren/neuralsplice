// Test double for the llama.cpp API that ls_worker_llamacpp.cpp uses. tests/unit/test_llamacpp_ring_worker.py builds
// the real worker against it, so its admission, batch cuts, trims and snapshots run without a model or a GPU.
//
// The toy hybrid hashes every token into a recurrent state and an attention cache. What a GPU may round differently
// changes the hash, and so the tokens: the rows of an ordinary ubatch, and the padded KV length a row attends over
// (not on Qwen4, whose CUDA rows were measured the same on both sides of a pad block).
// Rollback follows llama.cpp fb8774a7 (llama-memory-recurrent.cpp, split_equal) with llama-cuda-verify.patch:
// one committed state plus the inputs of the last short ubatch, and a trim reaches only into those, once.
//
// The model file name is the architecture. FAKE_LLAMA_FAULT breaks one thing (see fault()), FAKE_LLAMA_TRACE logs the
// ubatch sizes of every decode, one line each.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

typedef int32_t llama_pos;
typedef int32_t llama_token;
typedef int32_t llama_seq_id;

enum ggml_type { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0,
                 GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_I32 };
enum ggml_op { GGML_OP_NONE, GGML_OP_MUL_MAT_ID };
struct ggml_backend_buffer;
struct ggml_tensor {
    ggml_type type; ggml_op op; int64_t ne[4]; size_t nb[4]; ggml_tensor * src[10]; void * data; char name[64];
    ggml_backend_buffer * buffer;
};
typedef const char * ggml_backend_dev_t;
typedef const char * ggml_backend_reg_t;

enum llama_ftype { LLAMA_FTYPE_MOSTLY_Q4_K_M = 15, LLAMA_FTYPE_GUESSED = 1024 };
enum llama_split_mode { LLAMA_SPLIT_MODE_NONE };
enum llama_flash_attn_type { LLAMA_FLASH_ATTN_TYPE_AUTO, LLAMA_FLASH_ATTN_TYPE_ENABLED, LLAMA_FLASH_ATTN_TYPE_DISABLED };
enum llama_process_type { LLAMA_PROCESS_TYPE_DECODE };
#define LLAMA_STATE_SEQ_FLAGS_ON_DEVICE 2
#define LLAMA_LS_STATE_SEQ_FLAGS_EXACT_KV (1u << 16)
#define GGML_API   // ls_llama_kv.h looks for it

static constexpr int FAKE_VOCAB = 512;
inline bool fault(const char * name) {   // stock wide deep after replay refuse nonfinite
    const char * f = getenv("FAKE_LLAMA_FAULT");
    return f && !strcmp(f, name);
}
inline uint64_t fake_mix(uint64_t a, uint64_t b) {
    a = (a ^ (b + 0x9e3779b97f4a7c15ull + (a << 6))) * 0xbf58476d1ce4e5b9ull;
    return a ^ (a >> 31);
}

inline int fake_splice_mode(int) { return 0; }
inline size_t ggml_nbytes(const ggml_tensor *) { return 0; }
inline bool ggml_backend_buffer_is_host(ggml_backend_buffer *) { return true; }
inline void ggml_backend_tensor_get(const ggml_tensor *, void *, size_t, size_t) {}
inline ggml_backend_dev_t ggml_backend_dev_by_name(const char * name) { return strcmp(name, "CUDA0") ? nullptr : "CUDA0"; }
inline ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t) { return "CUDA"; }
inline ggml_backend_reg_t ggml_backend_reg_by_name(const char * name) { return strcmp(name, "CUDA") ? nullptr : "CUDA"; }
inline void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t, const char * name) {
    return !fault("stock") && !strcmp(name, "ggml_cuda_splice_q4_v1") ? (void *) fake_splice_mode : nullptr;
}

struct llama_vocab {};
struct llama_model { std::string arch; llama_vocab vocab; };
struct llama_model_params { ggml_backend_dev_t * devices; int n_gpu_layers, main_gpu; llama_split_mode split_mode; bool load_mtp; };
struct llama_context_params {
    uint32_t n_ctx, n_batch, n_ubatch, n_outputs_max_per_seq, n_rs_seq;
    int n_threads, n_threads_batch;
    llama_flash_attn_type flash_attn_type;
    bool swa_full; // the real library default is true; llama-server's is false
    ggml_type type_k, type_v;
    bool embeddings;
    bool (*cb_eval)(ggml_tensor *, bool, void *);
    void * cb_eval_user_data;
};

struct fake_memory {
    uint64_t state = 1;              // committed: every row before `pending`
    std::vector<uint64_t> pending;   // inputs of the last ubatch if it can still be rolled back
    int budget = 0;                  // rows a trim may still drop
    bool trimmed = false;
    std::vector<uint64_t> kv;        // attention digest per position
    std::vector<llama_token> tokens; // what the sequence holds

    // One physical ubatch. Returns one digest per row.
    std::vector<uint64_t> run(const llama_token * ids, int n, bool exact, uint32_t ring, bool pads) {
        if (fault("replay") && trimmed && !pending.empty()) pending.pop_back();
        for (uint64_t x : pending) state = fake_mix(state, x);
        if (fault("after") && !trimmed && !pending.empty()) state = fake_mix(state, 7);
        const int kv_len = ((int) kv.size() + n + 255) / 256 * 256;
        const int head = fault("wide") && exact && n >= 5;   // wrong logits over a right state
        if (fault("deep") && kv_len > 4096) exact = false;
        const int shape = exact ? 1 : n;
        pending.clear();
        std::vector<uint64_t> out;
        uint64_t s = state;
        for (int i = 0; i < n; ++i) {
            const uint64_t input = fake_mix(ids[i], shape);
            pending.push_back(input);
            s = fake_mix(s, input);
            kv.push_back(fake_mix(kv.empty() ? 2 : kv.back(), input));
            tokens.push_back(ids[i]);
            out.push_back(fake_mix(fake_mix(s, kv.back()), (pads ? kv_len : 0) + head));
        }
        const bool keep = n >= 2 && n <= (int) ring + 1;
        if (!keep) { state = s; pending.clear(); }
        budget = keep ? n - 1 : 0;
        trimmed = false;
        return out;
    }
    bool trim(int keep) {
        const int drop = (int) tokens.size() - keep;
        if (drop <= 0) return true;
        if (drop > budget || fault("refuse")) return false;
        pending.resize(pending.size() - drop);
        kv.resize(keep);
        tokens.resize(keep);
        budget = 0;
        trimmed = true;
        return true;
    }
};
inline float fake_logit(uint64_t digest, int k) { return (float) (fake_mix(digest, k) >> 40) / 16777216.0f; }
inline llama_token fake_argmax(uint64_t digest) {
    int best = 0;
    for (int k = 1; k < FAKE_VOCAB; ++k) if (fake_logit(digest, k) > fake_logit(digest, best)) best = k;
    return best;
}

typedef fake_memory * llama_memory_t;
struct llama_context {
    llama_model * model;
    llama_context_params params;
    fake_memory mem;
    std::map<int, std::vector<float>> logits;   // batch index -> row
    fake_memory device_copy;                    // the one live on-device snapshot
    uint64_t device_id = 0;
    bool hybrid() const { return model->arch != "qwen3"; }
    bool pads() const { return model->arch != "qwen4exp"; }
};
struct llama_batch_ext { std::vector<llama_token> ids; std::vector<llama_pos> pos; std::vector<char> out; };
struct llama_embd { const float * data; size_t n, width; };

inline void llama_backend_init() {}
inline bool llama_supports_gpu_offload() { return true; }
inline llama_model_params llama_model_default_params() { return {}; }
inline llama_context_params llama_context_default_params() {
    llama_context_params p{};
    p.swa_full = true; // mirror the real library default the worker must override
    return p;
}
inline llama_model * llama_model_load_from_file(const char * path, llama_model_params) {
    std::string arch = path;
    arch = arch.substr(arch.find_last_of('/') + 1);
    return new llama_model{ arch.substr(0, arch.find('.')), {} };
}
inline void llama_model_free(llama_model * m) { delete m; }
inline int llama_model_ftype(const llama_model *) { return 0; }
inline const llama_vocab * llama_model_get_vocab(const llama_model * m) { return &m->vocab; }
inline bool llama_model_is_recurrent(const llama_model *) { return false; }
inline bool llama_model_is_hybrid(const llama_model * m) { return m->arch != "qwen3"; }
inline int32_t llama_model_n_layer(const llama_model *) { return 4; }
inline int32_t llama_model_n_layer_nextn(const llama_model *) { return 0; }
inline int32_t llama_model_n_embd(const llama_model *) { return 8; }
inline int32_t llama_model_n_embd_out(const llama_model *) { return 8; }
inline int32_t llama_model_n_head_kv(const llama_model *) { return 2; }
inline int32_t llama_model_meta_count(const llama_model *) { return 0; }
inline int32_t llama_model_meta_key_by_index(const llama_model *, int32_t, char *, size_t) { return -1; }
inline int32_t llama_model_meta_val_str_by_index(const llama_model *, int32_t, char *, size_t) { return -1; }
inline int32_t llama_model_meta_val_str(const llama_model * m, const char * key, char * buf, size_t n) {
    return strcmp(key, "general.architecture") ? -1 : snprintf(buf, n, "%s", m->arch.c_str());
}
inline int32_t llama_vocab_n_tokens(const llama_vocab *) { return FAKE_VOCAB; }
inline bool llama_vocab_is_eog(const llama_vocab *, llama_token) { return false; }
inline int32_t llama_token_to_piece(const llama_vocab *, llama_token, char *, int32_t, int32_t, bool) { return 0; }

inline llama_context * llama_init_from_model(llama_model * m, llama_context_params p) {
    auto * c = new llama_context{ m, p, {}, {}, {} };
    if (!c->hybrid()) c->params.n_rs_seq = 0;
    return c;
}
inline void llama_free(llama_context * c) { delete c; }
inline uint32_t llama_n_ctx(const llama_context * c) { return c->params.n_ctx; }
inline uint32_t llama_n_batch(const llama_context * c) { return c->params.n_batch; }
inline uint32_t llama_n_ubatch(const llama_context * c) { return c->params.n_ubatch; }
inline uint32_t llama_n_rs_seq(const llama_context * c) { return c->params.n_rs_seq; }
inline int32_t llama_n_threads(const llama_context * c) { return c->params.n_threads; }
inline int32_t llama_n_threads_batch(const llama_context * c) { return c->params.n_threads_batch; }
inline const llama_model * llama_get_model(const llama_context * c) { return c->model; }
inline void llama_synchronize(llama_context *) {}
inline llama_memory_t llama_get_memory(llama_context * c) { return &c->mem; }
inline void llama_memory_clear(llama_memory_t mem, bool) { *mem = {}; }
inline bool llama_memory_seq_rm(llama_memory_t mem, llama_seq_id, llama_pos p0, llama_pos) {
    if (p0 > 0) return mem->trim(p0);
    *mem = {};
    return true;
}

inline llama_batch_ext * llama_batch_ext_init(llama_context *) { return new llama_batch_ext; }
inline void llama_batch_ext_free(llama_batch_ext * b) { delete b; }
inline void llama_batch_ext_clear(llama_batch_ext * b) { *b = {}; }
inline int32_t llama_batch_ext_add_token(llama_batch_ext * b, llama_seq_id, llama_token id) {
    b->ids.push_back(id); b->pos.push_back(-1); b->out.push_back(0);
    return (int32_t) b->ids.size() - 1;
}
inline int32_t llama_batch_ext_add_embd(llama_batch_ext *, llama_seq_id, llama_embd) { return -1; }
inline bool llama_batch_ext_set_pos(llama_batch_ext * b, int32_t i, const llama_pos * p) { b->pos[i] = *p; return true; }
inline bool llama_batch_ext_set_output_logits(llama_batch_ext * b, int32_t i, bool on) { b->out[i] = on; return true; }

inline int32_t llama_process(llama_context * c, llama_process_type, llama_batch_ext * b) {
    const int n = (int) b->ids.size(), keep = c->params.n_rs_seq ? (int) c->params.n_rs_seq + 1 : 0;
    for (int i = 0; i < n; ++i)
        if (b->pos[i] != (llama_pos) c->mem.tokens.size() + i || b->pos[i] >= (llama_pos) c->params.n_ctx) return -1;
    // llama-cuda-verify.patch: a 2-9 row batch with every row output, under the flag, runs each row as a one-row decode.
    const char * flag = getenv("LS_Q4_SPLIT_VERIFY");
    const bool verify = !fault("stock") && c->hybrid() && n > 1 && n <= 9 && flag && !strcmp(flag, "1") &&
                        std::count(b->out.begin(), b->out.end(), 1) == n && c->params.n_rs_seq < 8;
    const int ubatch = verify ? std::min(8, (int) c->params.n_ubatch) : (int) c->params.n_ubatch;
    static FILE * trace = getenv("FAKE_LLAMA_TRACE") ? fopen(getenv("FAKE_LLAMA_TRACE"), "a") : nullptr;
    if (const char * path = getenv("FAKE_LLAMA_OUTPUT_TRACE")) {
        if (FILE * log = fopen(path, "a")) {
            fprintf(log, "%d %d %d %d\n", n, (int) std::count(b->out.begin(), b->out.end(), 1),
                    c->params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED, c->params.swa_full);
            fclose(log);
        }
    }
    c->logits.clear();
    for (int base = 0; base < n;) {
        const int left = n - base;
        int rows = std::min(left, ubatch);
        if (keep && ubatch == keep) rows = left > keep ? std::min(ubatch, left - keep) : rows;
        else if (keep && left - rows && left - rows < keep) rows = left - keep;
        const auto digests = c->mem.run(b->ids.data() + base, rows, verify, c->params.n_rs_seq, c->pads());
        for (int i = 0; i < rows; ++i) {
            if (!b->out[base + i]) continue;
            auto & row = c->logits[base + i];
            for (int k = 0; k < FAKE_VOCAB; ++k) row.push_back(fake_logit(digests[i], k));
            if (fault("nonfinite")) row[3] = NAN, row[4] = INFINITY, row[5] = -INFINITY;
        }
        if (trace) fprintf(trace, "%s%d", base ? "," : "", rows);
        base += rows;
    }
    if (trace) { fputc('\n', trace); fflush(trace); }
    return 0;
}
inline float * llama_get_logits_ith(llama_context * c, int32_t i) {
    if (c->logits.empty()) return nullptr;
    const auto row = i < 0 ? std::prev(c->logits.end()) : c->logits.find(i);
    return row == c->logits.end() ? nullptr : row->second.data();
}
inline float * llama_get_embeddings_ith(llama_context *, int32_t) { return nullptr; }

// A host image owns its bytes. An on-device one is a handle, and only the newest is live, as in llama.cpp.
inline std::vector<uint8_t> fake_image(const fake_memory & m) {
    std::vector<uint64_t> w = { m.state, m.trimmed, m.pending.size(), m.kv.size() };
    w.insert(w.end(), m.pending.begin(), m.pending.end());
    w.insert(w.end(), m.kv.begin(), m.kv.end());
    w.insert(w.end(), m.tokens.begin(), m.tokens.end());
    const auto * p = (const uint8_t *) w.data();
    return { p, p + w.size() * 8 };
}
inline size_t llama_state_seq_get_size(llama_context * c, llama_seq_id) { return fake_image(c->mem).size(); }
inline size_t llama_state_seq_get_data(llama_context * c, uint8_t * dst, size_t size, llama_seq_id) {
    const auto image = fake_image(c->mem);
    if (size < image.size()) return 0;
    memcpy(dst, image.data(), image.size());
    return image.size();
}
inline size_t llama_state_seq_set_data(llama_context * c, const uint8_t * src, size_t size, llama_seq_id) {
    std::vector<uint64_t> w(size / 8);
    memcpy(w.data(), src, w.size() * 8);
    if (w.size() < 4 || w.size() != 4 + w[2] + 2 * w[3]) return 0;
    const auto pending = w.begin() + 4, kv = pending + w[2], tokens = kv + w[3];
    fake_memory m;
    m.state = w[0];
    m.trimmed = w[1];
    m.pending.assign(pending, kv);   // pending inputs travel with the state, the right to trim them does not
    m.kv.assign(kv, tokens);
    m.tokens.assign(tokens, w.end());
    c->mem = m;
    return size;
}
inline size_t llama_state_seq_get_size_ext(llama_context * c, llama_seq_id seq, uint32_t flags) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) return 8;
    return llama_state_seq_get_size(c, seq) + (flags & LLAMA_LS_STATE_SEQ_FLAGS_EXACT_KV ? 1 : 0);
}
inline size_t llama_state_seq_get_data_ext(llama_context * c, uint8_t * dst, size_t size, llama_seq_id seq, uint32_t flags) {
    if (!(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE)) {
        if (!(flags & LLAMA_LS_STATE_SEQ_FLAGS_EXACT_KV)) return llama_state_seq_get_data(c, dst, size, seq);
        if (!size) return 0;
        size_t n = llama_state_seq_get_data(c, dst, size - 1, seq);
        if (!n) return 0;
        dst[n] = 0x58;
        return n + 1;
    }
    if (size < 8) return 0;
    c->device_copy = c->mem;
    memcpy(dst, &++c->device_id, 8);
    return 8;
}
inline size_t llama_state_seq_set_data_ext(llama_context * c, const uint8_t * src, size_t size, llama_seq_id seq, uint32_t flags) {
    if (!(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE)) {
        if (!(flags & LLAMA_LS_STATE_SEQ_FLAGS_EXACT_KV)) return llama_state_seq_set_data(c, src, size, seq);
        if (!size || src[size - 1] != 0x58) return 0;
        return llama_state_seq_set_data(c, src, size - 1, seq) ? size : 0;
    }
    if (size != 8 || memcmp(src, &c->device_id, 8)) return 0;
    c->mem = c->device_copy;
    c->mem.budget = 0;
    return size;
}

// Device top-k is for the dense path only: refusing the sampler keeps the worker on full logits.
struct llama_sampler {};
struct llama_sampler_chain_params {};
inline llama_sampler_chain_params llama_sampler_chain_default_params() { return {}; }
inline llama_sampler * llama_sampler_chain_init(llama_sampler_chain_params) { return new llama_sampler; }
inline llama_sampler * llama_sampler_init_top_k(int32_t) { return new llama_sampler; }
inline void llama_sampler_chain_add(llama_sampler *, llama_sampler * s) { delete s; }
inline void llama_sampler_free(llama_sampler * s) { delete s; }
inline bool llama_set_sampler(llama_context *, llama_seq_id, llama_sampler * s) { return s == nullptr; }
inline float * llama_get_sampled_logits_ith(llama_context *, int32_t) { return nullptr; }
inline llama_token * llama_get_sampled_candidates_ith(llama_context *, int32_t) { return nullptr; }
inline uint32_t llama_get_sampled_logits_count_ith(llama_context *, int32_t) { return 0; }
inline uint32_t llama_get_sampled_candidates_count_ith(llama_context *, int32_t) { return 0; }
