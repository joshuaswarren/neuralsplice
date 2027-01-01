// ls-worker-llamacpp: LayerSplice worker on llama.cpp. One process owns a
// contiguous transformer-layer range on one llama.cpp context; activations
// cross via LSP1 SHM channels (frozen ABI v1, post-residual fp32 stream).
//
// Input payloads (mirrors worker_mlx.py):
//   --first   -> token ids  [1,S]  u32   (embedded here via tok_embd)
//   otherwise -> hidden     [1,S,D] fp32 (injected via ubatch.embd)
// Output payloads:
//   non-last  -> hidden     [1,S,D] fp32
//   --last    -> argmax id  [1,1]  u32; with SEND_LOGITS, an extra [1,1,V] fp16
// END_OF_SESSION on the last input record ends the worker.
//
// --draft-spec TYPES / --draft-model GGUF attach an in-process drafter (ls_managed.h)
// to a whole-model worker, which then serves LSP1_MANAGED rounds: draft, VERIFY and
// COMMIT in one record. Every emitted token is still the target's own argmax.
// --draft-chain lets a round verify more proposals than one split-VERIFY block holds, in
// chained blocks. Off by default: on the GB10 it measured slower than one block
// (receipts/2026-12-16-gb10-dflash2-base-quiet).
//
// Partial decode needs llama_ls_set_layer_range (native on SandRunes main).

#include "lsp1.h"
#include "cuda_verify.h"
#include "draft_pick.h"
#include "ls_managed.h"
#include "chonk.h"
#include "econ_gate.h"
#include "ls_llama_kv.h"
#include "prompt_cuts.h"
#include "verify_limit.h"
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef BUILD_SANDRUNES
#if !defined(HAVE_LLAMA_LS) || !defined(HAVE_LLAMA_LS_ARCH) || !defined(HAVE_LLAMA_STATE_SEQ)
#error SandRunes main with native LayerSplice and OECP is required
#endif
#include "oecp.h"
#include <cerrno>
#include <climits>
#include <csignal>
#include <sys/socket.h>
#include <sys/un.h>
#endif
#include <fstream>

#include <algorithm>
#include <cstdint>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static void die(const char * msg) {
    fprintf(stderr, "ls-worker-llamacpp: %s\n", msg);
    exit(1);
}

#ifdef _WIN32
static inline int ls_setenv(const char * name, const char * val) {
    return _putenv_s(name, val);
}
static inline int ls_unsetenv(const char * name) {
    return _putenv_s(name, "");
}
#else
static inline int ls_setenv(const char * name, const char * val) {
    return setenv(name, val, 1);
}
static inline int ls_unsetenv(const char * name) {
    return unsetenv(name);
}
#endif

// Observe only the committed anchor, never future proposals. Graph tensors are
// valid during the callback; no tensor pointer survives a graph rebuild.
struct ExpertHeat {
    bool collect = false;
    uint32_t slots = 0;
    std::vector<uint32_t> plan, report;
    std::vector<bool> seen;

    void prefetch(const ggml_tensor * w, size_t layer) {
        // Repacked backend-private weights need not have a host-addressable expert stride.
        if (!w->buffer || !ggml_backend_buffer_is_host(w->buffer) || !w->data ||
            w->ne[2] <= 1 || !w->nb[2] || layer >= plan.size() / slots) return;
#ifdef _WIN32
        (void) w;
        (void) layer;
        return;
#else
        static const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0) return;
        for (size_t i = 0; i < slots; ++i) {
            const auto id = plan[layer * slots + i];
            if (id >= w->ne[2] || id >= ggml_nbytes(w) / w->nb[2]) continue;
            const auto addr = (uintptr_t) w->data + id * w->nb[2];
            const auto off = addr % page;
            if (madvise((void *)(addr - off), w->nb[2] + off, MADV_WILLNEED) == 0) report[0]++;
        }
#endif
    }

    static bool eval(ggml_tensor * t, bool ask, void * data) {
        auto & h = *static_cast<ExpertHeat *>(data);
        if (!h.collect || t->op != GGML_OP_MUL_MAT_ID) return !ask;
        const auto * w = t->src[0];
        const auto * ids = t->src[2];
        unsigned layer;
        if (sscanf(w->name, "blk.%u.", &layer) != 1 || layer >= h.seen.size()) return !ask;
        if (ask) {
            if (h.slots) h.prefetch(w, layer);
            return !h.seen[layer] && ids->type == GGML_TYPE_I32 && ids->ne[0] > 0 &&
                   ids->ne[0] <= 4096 && ids->nb[0] == sizeof(uint32_t);
        }
        h.seen[layer] = true;
        h.report.push_back(layer);
        h.report.push_back((uint32_t) ids->ne[0]);
        const size_t start = h.report.size();
        h.report.resize(start + ids->ne[0]);
        ggml_backend_tensor_get(ids, h.report.data() + start, 0, ids->ne[0] * sizeof(uint32_t));
        return true;
    }
};

// A stock CUDA backend changes reduction trees even at two rows. Never trust an env flag alone.
static int cuda_verify_limit(ggml_backend_dev_t gpu, const llama_model * model,
                             llama_context * ctx, llama_batch_ext * batch, int vocab,
                             int n_ctx) {
    using Enabled = bool (*)();
    auto enabled = reinterpret_cast<Enabled>(ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(gpu), "ggml_cuda_splice_verify_v1"));
    if (!enabled || !enabled()) return 1;

    char arch[64] = {}, type[32] = {};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    llama_model_meta_val_str(model, "general.file_type", type, sizeof(type));
    if (strcmp(arch, "qwen3") || std::to_string(LLAMA_FTYPE_MOSTLY_Q4_K_M) != type ||
        llama_model_n_head_kv(model) != 8) return 1;
    for (const char * key : {"qwen3.attention.key_length", "qwen3.attention.value_length"}) {
        char dim[16] = {};
        llama_model_meta_val_str(model, key, dim, sizeof(dim));
        if (strcmp(dim, "128")) return 1;
    }
    // Probe both sides of the attention tile boundary before admitting the first request.
    // A third probe sits just under a 256-token KV pad boundary deep in the cache
    // (verify_deep_prefix): batched VERIFY rows decode against the full KV prefix, so
    // admission at large contexts must show the same row-wise logits identity with the
    // pad boundary inside the probed rows, not only at the shallow prefixes the patch
    // was first validated on. The probes submit as VERIFY does: one physical batch per
    // KV pad block (kv_block_rows).
    const int deep_prefix = verify_deep_prefix(n_ctx);
    const int failures = deep_prefix > 0
        ? cuda_verify_failures(ctx, batch, vocab, {48, 255, deep_prefix}, CUDA_VERIFY_DENSE_ROWS, true)
        : cuda_verify_failures(ctx, batch, vocab, {48, 255}, CUDA_VERIFY_DENSE_ROWS, true);
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch_ext_clear(batch);
    fprintf(stderr, "ls-worker-llamacpp: CUDA full-logit calibration %s\n", failures ? "failed" : "passed");
    return failures == 0 ? CUDA_VERIFY_DENSE_ROWS : 1;
}

#ifdef HAVE_LLAMA_COMMON
// A drafter may tap the target's graph (DFlash2 reads five hidden-state layers, draft-mtp the
// final hidden row of every token). Admit it only if the target's logits stay bitwise identical
// with it attached, in the shapes the worker decodes: a prefill with its output-row rule, one
// VERIFY-width submit and a single row. Caller owns an empty context.
static std::vector<float> drafter_probe(llama_context * ctx, llama_batch_ext * batch, int vocab,
                                        int width, bool prefill_all_rows, LsDrafter * drafter) {
    std::vector<float> rows;
    llama_pos pos = 0;
    const int sizes[] = { 48, width, 1 };
    for (int s = 0; s < 3; ++s) {
        const int n = sizes[s];
        const bool prefill = s == 0;
        std::vector<int32_t> ids(n);
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            llama_pos p = pos + i;
            ids[i] = (1000 + 13 * p) % vocab;
            const int idx = llama_batch_ext_add_token(batch, 0, ids[i]);
            if (idx < 0) return {};
            llama_batch_ext_set_pos(batch, idx, &p);
            llama_batch_ext_set_output_logits(batch, idx, prefill_all_rows || !prefill || i == n - 1);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return {};
        if (drafter) drafter->observe(ids.data(), n, pos);
        for (int i = prefill ? n - 1 : 0; i < n; ++i) {
            const float * row = llama_get_logits_ith(ctx, prefill && !prefill_all_rows ? -1 : i);
            if (!row) return {};
            rows.insert(rows.end(), row, row + vocab);
        }
        pos += n;
    }
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch_ext_clear(batch);
    if (drafter) drafter->rewind(0);
    return rows;
}
#endif

// argmax over a fp32 logits row: strictly-greater compare, so ties keep
// the lowest index — identical to the scalar loop this replaces. The
// branchy scan tops out ~6-12ms on a 248K vocab; NEON runs it ~10x down.
static int32_t argmax_f32(const float * x, int32_t n) {
#if defined(__ARM_NEON)
    int32_t i = 0;
    if (n >= 4) {
    float32x4_t vmax = vld1q_f32(x);
    int32x4_t  vidx = {0, 1, 2, 3};
    int32x4_t  cur = {4, 5, 6, 7};
    const int32x4_t step = vdupq_n_s32(4);
    for (i = 4; i + 4 <= n; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        uint32x4_t  m = vcgtq_f32(xv, vmax);      // NaN-safe: false on NaN
        vmax = vbslq_f32(m, xv, vmax);
        vidx = vbslq_s32(m, cur, vidx);
        cur = vaddq_s32(cur, step);
    }
    // reduce 4 lanes: best value, lowest index on ties
    float bv[4]; int32_t bi[4];
    vst1q_f32(bv, vmax); vst1q_s32(bi, vidx);
    int32_t best = bi[0]; float bvf = bv[0];
    for (int j = 1; j < 4; j++)
        if (bv[j] > bvf || (bv[j] == bvf && bi[j] < best)) {
            bvf = bv[j]; best = bi[j];
        }
    for (; i < n; i++)
        if (x[i] > bvf) { bvf = x[i]; best = i; }
    return best;
    }
#endif
    return draft_pick(x, n).id;
}

// fp32 -> fp16 (round-to-nearest-even, flush denorms); SEND_LOGITS payloads
static uint16_t f32_to_f16(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    uint32_t sign = (b >> 16) & 0x8000u;
    int e = (int) ((b >> 23) & 0xff) - 112;
    uint32_t m = b & 0x7fffffu;
    if (e <= 0)   return (uint16_t) sign;
    // NaN and Inf stay so: the door refuses such a row, but a large finite logit wins the sample.
    if (e == 255 - 112) return (uint16_t) (sign | (m ? 0x7e00u : 0x7c00u));
    if (e >= 31)  return (uint16_t) (sign | 0x7bffu);
    return (uint16_t) (sign | ((e << 10) +
            ((m + 0xfffu + (m >> 13 & 1)) >> 13)));
}

// fp32 -> bf16 (round-to-nearest-even); wire KV records carry bf16 bits
static uint16_t f32_to_bf16(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    return (uint16_t) ((b + 0x7fffu + ((b >> 16) & 1)) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// Keep the IDs contiguous, including on VERIFY. Never truncate a token.
static void send_argmax(lsp1_channel * out, const llama_vocab * vocab,
                        const uint32_t * ids, uint32_t n, uint32_t flags, bool end) {
    constexpr uint32_t stride = 1 + LSP1_PIECE_BYTES / 4;
    constexpr uint32_t width = 1 + stride;
    uint32_t shape[3] = { 1, n, 1 };
    flags &= ~LSP1_END_OF_SESSION;
    if ((flags & LSP1_WANT_PIECES) && n <= 16 && n * width * 4 <= lsp1_channel_capacity(out)) {
        uint32_t packet[16 * width];
        memcpy(packet, ids, n * 4);
        for (uint32_t i = 0; i < n; i++) {
            uint32_t * slot = packet + n + i * stride;
            char * data = reinterpret_cast<char *>(slot + 1);
            const int len = llama_token_to_piece(vocab, ids[i], data, LSP1_PIECE_BYTES, 0, true);
            if (len < 0) break;
            slot[0] = (uint32_t) len;
            memset(data + len, 0, LSP1_PIECE_BYTES - len);
            if (i + 1 == n) {
                shape[2] = width;
                lsp1_produce(out, packet, n * width * 4, shape, flags | LSP1_HAS_PIECES, end);
                return;
            }
        }
    }
    lsp1_produce(out, ids, n * 4, shape, flags, end);
}

static uint32_t raw_winner(const float * logits, int vocab, uint16_t * gap) {
    if (!gap) return argmax_f32(logits, vocab);
    const auto pick = draft_pick(logits, vocab);
    *gap = f32_to_f16(pick.gap);
    return pick.id;
}

#ifdef HAVE_LLAMA_TOP2
// Device top-k need not be sorted or stable. A tie may hide a lower ID outside the pair.
static bool read_top2(llama_context * ctx, int row, int vocab, uint32_t & token, uint16_t * gap) {
    const auto * scores = llama_get_sampled_logits_ith(ctx, row);
    const auto * ids = llama_get_sampled_candidates_ith(ctx, row);
    if (!scores || !ids || llama_get_sampled_logits_count_ith(ctx, row) != 2 ||
        llama_get_sampled_candidates_count_ith(ctx, row) != 2 ||
        ids[0] < 0 || ids[0] >= vocab || ids[1] < 0 || ids[1] >= vocab || ids[0] == ids[1] ||
        !std::isfinite(scores[0]) || !std::isfinite(scores[1]) || scores[0] == scores[1])
        return false;
    const int best = scores[1] > scores[0];
    token = ids[best];
    if (gap) *gap = f32_to_f16(scores[best] - scores[1 - best]);
    return true;
}
#endif

#ifdef BUILD_SANDRUNES
static int connected_unix_fd(const char * value) {
    char * end = nullptr;
    errno = 0;
    const long n = strtol(value, &end, 10);
    if (end == value || *end || errno || n < 3 || n > INT_MAX) die("invalid --oecp-fd");
    const int fd = static_cast<int>(n);
    int type = 0;
    socklen_t len = sizeof(type);
    if (getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &len) || type != SOCK_STREAM)
        die("--oecp-fd requires a stream socket");
    sockaddr_storage peer = {};
    len = sizeof(peer);
    if (getpeername(fd, reinterpret_cast<sockaddr *>(&peer), &len) || peer.ss_family != AF_UNIX)
        die("--oecp-fd requires a connected UNIX socket");
    return fd;
}

static int serve_oecp(llama_model * model, llama_context * ctx, int fd) {
    std::signal(SIGPIPE, SIG_IGN);
    oecp_engine_t * eng = nullptr;
    // Use exact width 1 until this backend has a batched parity receipt.
    if (llama_oecp_engine_create(model, ctx, 1, &eng) != OECP_OK) die("OECP engine creation failed");
    const oecp_status_t status = llama_oecp_uds_handle_client_fd(eng, fd);
    oecp_engine_destroy(eng);
    close(fd);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    if (status != OECP_OK) die(oecp_status_name(status));
    return 0;
}
#endif

int main(int argc, char ** argv) {
#ifdef BUILD_SANDRUNES
    static_assert(OECP_ABI_VERSION == 1, "unsupported OECP ABI");
    if (argc == 2 && !strcmp(argv[1], "--sandrunes-abi")) {
        printf("%u\n", OECP_ABI_VERSION);
        return 0;
    }
    int oecp_fd = -1;
#endif
    std::string model_path, session, chan_in, chan_out, ready_file, report;
    int lo = -1, hi = -1;
    bool first = false, last = false;
    int  parts = 0; // 0=all, 1=attn only, 2=mlp only
    bool hop_mode = false; // per-record single-layer cursor (component ping-pong)
    std::string chan_tok, chan_out2, chan_kv, chan_kv_in, loaded_file;
    std::string draft_spec, draft_model;
    int draft_n_max = 4;
    size_t chonk_cache = 0;
#if defined(HAVE_LLAMA_COMMON) || defined(HAVE_LLAMA_CHONK)
    ggml_backend_dev_t chonk_gpu = nullptr;
#endif
    bool draft_chain = false;
    int n_ctx = 16384, n_threads = 0, n_gpu_layers = -1, main_gpu = 0;
    bool cpu_last_logits = false, cpu_no_fa = false;
    LsLlamaKvType kv_type_k = LsLlamaKvType::F16;
    LsLlamaKvType kv_type_v = LsLlamaKvType::F16;
    bool expert_heat = false;
    ExpertHeat heat;
    // per-seq recurrent-state snapshots for seq_rm rollback on hybrid
    // models (spec-decode COMMIT); parsed unconditionally so the flag is
    // accepted on builds without HAVE_LLAMA_RS_SEQ (snapshot-only there)
    int n_rs_seq = 32;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&](const char * k) -> const char * {
            if (i + 1 >= argc) die(k);
            return argv[++i];
        };
        if      (a == "--model")      model_path = need("--model");
        else if (a == "--layers") {   const char * l = need("--layers");
                                      if (sscanf(l, "%d:%d", &lo, &hi) != 2) die("--layers lo:hi"); }
        else if (a == "--first")      first = true;
        else if (a == "--last")       last = true;
        else if (a == "--hop")        hop_mode = true;
        else if (a == "--expert-heat") expert_heat = true;
        else if (a == "--chan-tok" && i + 1 < argc) chan_tok = argv[++i];
        else if (a == "--chan-out2" && i + 1 < argc) chan_out2 = argv[++i];
        else if (a == "--chan-kv" && i + 1 < argc) chan_kv = argv[++i];
        else if (a == "--chan-kv-in" && i + 1 < argc) chan_kv_in = argv[++i];
        else if (a == "--loaded-file" && i + 1 < argc) loaded_file = argv[++i];
        else if (a == "--parts" && i + 1 < argc) {
            std::string v = argv[++i];
            if (v == "all")       parts = 0;
            else if (v == "attn") parts = 1;
            else if (v == "mlp")  parts = 2;
            else die("--parts must be all|attn|mlp");
        }
        else if (a == "--session")    session = need("--session");
        else if (a == "--chan-in")    chan_in = need("--chan-in");
        else if (a == "--chan-out")   chan_out = need("--chan-out");
        else if (a == "--ready-file") ready_file = need("--ready-file");
#ifdef BUILD_SANDRUNES
        else if (a == "--oecp-fd")    oecp_fd = connected_unix_fd(need("--oecp-fd"));
#endif
        else if (a == "--report")     report = need("--report");
        else if (a == "--n-ctx")      n_ctx = atoi(need("--n-ctx"));
        else if (a == "--cpu-last-logits") cpu_last_logits = true;
        else if (a == "--cpu-no-fa") cpu_no_fa = true;
        else if (a == "--n-rs-seq")   n_rs_seq = atoi(need("--n-rs-seq"));
        else if (a == "--threads")    n_threads = atoi(need("--threads"));
        else if (a == "--n-gpu-layers") n_gpu_layers = atoi(need("--n-gpu-layers"));
        else if (a == "--main-gpu") main_gpu = atoi(need("--main-gpu"));
        else if (a == "--draft-spec") draft_spec = need("--draft-spec");
        else if (a == "--draft-model") draft_model = need("--draft-model");
        else if (a == "--draft-n-max") draft_n_max = atoi(need("--draft-n-max"));
        else if (a == "--draft-chain") draft_chain = true;
        else if (a == "--chonk-cache-mib") {
            chonk_cache = chonk_cache_bytes(need("--chonk-cache-mib"));
            if (!chonk_cache) die("invalid --chonk-cache-mib");
        }
        else if (a == "--cache-type-k") {
            if (!ls_llama_parse_kv_type(need("--cache-type-k"), kv_type_k)) die("invalid --cache-type-k");
        }
        else if (a == "--cache-type-v") {
            if (!ls_llama_parse_kv_type(need("--cache-type-v"), kv_type_v)) die("invalid --cache-type-v");
        }
        else if (a == "--kv-int8") {
            kv_type_k = LsLlamaKvType::Q8_0;
            kv_type_v = LsLlamaKvType::Q8_0;
        }
        else die("unknown arg");
    }
#ifdef BUILD_SANDRUNES
    if (oecp_fd >= 0) {
        if (model_path.empty() || !session.empty() || lo != -1 || hi != -1 || first || last || parts || hop_mode ||
            !chan_in.empty() || !chan_out.empty() || !chan_tok.empty() || !chan_out2.empty() ||
            !chan_kv.empty() || !chan_kv_in.empty() ||
            !draft_spec.empty() || !draft_model.empty() || draft_chain || chonk_cache || expert_heat)
            die("--oecp-fd requires --model and is exclusive of LSP1, layer cuts and drafters");
    } else
#endif
    if (model_path.empty() || session.empty() || lo < 0)
        die("required: --model --session --layers lo:hi");
    if (!ls_llama_kv_wire_compatible(kv_type_k, kv_type_v, !chan_kv.empty(), !chan_kv_in.empty()))
        die("quantized KV cache (--cache-type-k/--cache-type-v/--kv-int8) is incompatible with --chan-kv/--chan-kv-in");
#ifndef HAVE_LLAMA_COMMON
    if (!draft_spec.empty() || !draft_model.empty())
        die("--draft-spec/--draft-model need a build against llama-common");
#endif
    if (draft_n_max < 1 || draft_n_max > 512) die("--draft-n-max must be between 1 and 512");

    const bool chonk_mtp = chonk_cache && !draft_model.empty();
    if (chonk_cache) {
#if defined(HAVE_LLAMA_CHONK) && defined(HAVE_LLAMA_COMMON) && defined(HAVE_LLAMA_STATE_SEQ) && \
    defined(HAVE_LLAMA_RS_SEQ) && defined(HAVE_LLAMA_TOP2)
        if (!first || !last || hop_mode || parts || lo || main_gpu || n_gpu_layers <= 0 || n_ctx < 259 ||
            expert_heat || !chan_kv.empty() || !chan_kv_in.empty() || draft_chain ||
            (getenv("LS_SNAP_STATE") && !atoi(getenv("LS_SNAP_STATE"))))
            die("--chonk-cache-mib needs one whole GPU target, history replay and n_ctx >= 259");
        if (draft_spec != (chonk_mtp ? "draft-mtp" : ""))
            die("Chonk requires --draft-spec draft-mtp and --draft-model, or neither for the serial control");
        draft_n_max = CHONK_K;
        if (!chonk_configure(chonk_mtp)) die("Chonk setup failed; unset LLAMA_MOE_CACHE_TRACE");
#else
        die("--chonk-cache-mib requires a Chonk build with llama-common and recurrent rollback");
#endif
    }
    // Opt-in CPU controls for a matched stock llama-server comparison. Never
    // override a GPU calibration, a split worker's output rows or quantized KV.
    if ((cpu_last_logits || cpu_no_fa) &&
        (n_gpu_layers != 0 || !first || !last || hop_mode || parts || lo != 0 || hi != -1))
        die("CPU comparison flags require --n-gpu-layers 0 --first --last --layers 0:-1");
    if (cpu_no_fa && ls_llama_kv_needs_flash_attn(kv_type_k, kv_type_v))
        die("--cpu-no-fa conflicts with the selected KV type");
    llama_backend_init();
    auto mparams = llama_model_default_params();
#if defined(HAVE_LLAMA_CHONK) && defined(HAVE_LLAMA_COMMON)
    ggml_backend_dev_t devices[2] = {};
    llama_model_tensor_buft_override overrides[2] = {};
    if (chonk_cache) {
        chonk_gpu = ggml_backend_dev_by_name("CUDA0");
        if (!chonk_gpu) chonk_gpu = ggml_backend_dev_by_name("Vulkan0");
        if (!chonk_gpu) die("Chonk requires CUDA0 or Vulkan0");
        devices[0] = chonk_gpu;
        mparams.devices = devices;
        overrides[0] = llm_ffn_exps_cpu_override();
        mparams.tensor_buft_overrides = overrides;
    }
#endif
    if (n_gpu_layers >= 0)
        mparams.n_gpu_layers = n_gpu_layers;
    mparams.main_gpu = main_gpu;
    mparams.split_mode = LLAMA_SPLIT_MODE_NONE; // single device only
#ifdef HAVE_LLAMA_PLE_PREWARM
    // LS_PLE_PREWARM=willneed|populate|detached|off: prefetch the lazy host
    // PLE table at model load (llama_model_params.ple_prewarm; needs the
    // llama-ple-prewarm.patch fork). Default off (0): the detached mode (3)
    // measured a new stall class on cold cache and populate (2) can exceed
    // the readiness budget, so both stay explicit opt-ins. Mode 3 runs
    // MADV_POPULATE_READ on a background thread so readiness does not wait
    // for it; the job is cancelled and joined before the model mapping is
    // freed.
    mparams.ple_prewarm = 0;
    if (const char * pw = getenv("LS_PLE_PREWARM")) {
        if (!strcmp(pw, "populate") || !strcmp(pw, "2")) mparams.ple_prewarm = 2;
        else if (!strcmp(pw, "detached") || !strcmp(pw, "background") || !strcmp(pw, "3")) mparams.ple_prewarm = 3;
        else if (!strcmp(pw, "willneed") || !strcmp(pw, "1")) mparams.ple_prewarm = 1;
        else if (!strcmp(pw, "off") || !strcmp(pw, "0") || !strcmp(pw, "none")) mparams.ple_prewarm = 0;
        else fprintf(stderr, "LS_PLE_PREWARM: unknown value '%s' (want willneed|populate|detached|off)\n", pw);
    }
    fprintf(stderr, "LS_PLE_PREWARM effective=%d\n", mparams.ple_prewarm);
#else
    if (getenv("LS_PLE_PREWARM"))
        fprintf(stderr, "LS_PLE_PREWARM: llama build lacks ple_prewarm support\n");
#endif
#ifdef HAVE_LLAMA_COMMON
    // The target's own NextN head stays unloaded unless a drafter is going to run on it.
    mparams.load_mtp = draft_spec.find("draft-mtp") != std::string::npos;
#endif
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) die("model load failed");
#ifdef HAVE_LLAMA_COMMON
    if (mparams.load_mtp && draft_model.empty() && llama_model_n_layer_nextn(model) <= 0)
        die("draft-mtp needs a target with a NextN head, or a --draft-model");
#endif
#ifdef HAVE_LLAMA_PTQ1
    const bool bonsai = (llama_model_ftype(model) & ~LLAMA_FTYPE_GUESSED) == LLAMA_FTYPE_MOSTLY_PTQ1_0;
    if (bonsai) fprintf(stderr, "ls-worker-prismml: PTQ1_0\n");
#else
    constexpr bool bonsai = false;
#endif

    auto cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) n_ctx;
    cparams.n_batch = (uint32_t) n_ctx;
    cparams.n_ubatch = 512;
    if (bonsai) cparams.n_batch = std::min(cparams.n_batch, cparams.n_ubatch);
    cparams.type_k = ls_llama_kv_to_ggml(kv_type_k);
    cparams.type_v = ls_llama_kv_to_ggml(kv_type_v);
    if (ls_llama_kv_needs_flash_attn(kv_type_k, kv_type_v))
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (cpu_no_fa)
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    // A stock llama-server runs the compact SWA cache: its common swa_full defaults to
    // false, while the library default here is true. The two layouts only agree while
    // neither cache trims - and a compact cache trims as soon as a suffix outgrows
    // n_swa + n_ubatch cells, which changes the padded KV length (n_kv) the SWA
    // attention reduces over from there on. The SWA member of a restored seq holds
    // only the window anyway, so a full-size worker cache diverges from stock's
    // trimmed one mid-suffix (CI run 53001088521: lfm3's second greedy token). Match
    // stock: compact, so both arms trim at the same cells and pad n_kv identically.
    if (cpu_last_logits || cpu_no_fa)
        cparams.swa_full = false;
#ifdef HAVE_LLAMA_CHONK
    if (chonk_cache) {
        char family[64] = {}, experts[32] = {};
        llama_model_meta_val_str(model, "general.architecture", family, sizeof(family));
        llama_model_meta_val_str(model, "nemochonk.expert_count", experts, sizeof(experts));
        const int layers = llama_model_n_layer(model);
        if (strcmp(family, "nemochonk") || !llama_model_is_hybrid(model) || atoi(experts) <= 0 ||
            llama_model_n_layer_nextn(model) || n_gpu_layers <= layers || (hi >= 0 && hi != layers))
            die("Chonk requires a full NemoChonk MoE trunk with host experts");
        size_t available, total;
        ggml_backend_dev_memory(chonk_gpu, &available, &total);
        if (total && chonk_cache >= available) die("Chonk expert cache exceeds free device memory");
        cparams.moe_cache_size = chonk_cache;
        cparams.moe_cache_cpu_share = 0.0f;
        // Bound the all-row hidden tap and logits by the physical prefill batch, not context length.
        cparams.n_batch = std::min(cparams.n_batch, cparams.n_ubatch);
    }
#endif
#ifdef HAVE_LLAMA_TOP2
    // sampler rows, not the raw prefill batch - except draft-mtp, whose hidden tap needs every prompt row
    // output, so the sampler's per-row buffers must cover a whole prefill submit (n_ubatch rows).
    cparams.n_outputs_max_per_seq = (chonk_cache || mparams.load_mtp) ? cparams.n_ubatch : CUDA_VERIFY_ROWS;
#endif
    // Qwen4 split VERIFY (llama-cuda-verify.patch; measured sm_86, sm_120, sm_121, Vulkan on the M1 Max): batched rows are bit-exact, and a COMMIT inside
    // the last VERIFY rolls back through a 3-row ring instead of snapshot replay. Default with an in-worker
    // drafter (q4_split_wanted; receipts/2026-12-15-gb10-dflash2-managed-decode). Opt-in without one
    // (LS_Q4_SPLIT_VERIFY=1): with history lookup, held-out coding and reasoning ran 0.98-0.99x plain
    // (RTX 5060 Ti), and plain decode pays ~2% for the ring. Admission also needs a passing calibration.
    // Qwen3.5 / 3.8 hybrids (gdn_ring) take the same ring, flag and calibration on CUDA; no receipt covers them yet.
    bool q4_ring = false;
    bool gdn_ring = false;
    // Vulkan attention reduces over the padded KV length: its VERIFY never crosses a 256-cell pad block (kv_blocks).
    bool q4_vulkan = false;
#ifdef HAVE_LLAMA_RS_SEQ
    {
        const bool want = q4_split_wanted(getenv("LS_Q4_SPLIT_VERIFY"), !draft_spec.empty() || !draft_model.empty());
        char arch[32] = {};
        llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
        auto reg = ggml_backend_reg_by_name("CUDA");
        bool split = reg && ggml_backend_reg_get_proc_address(reg, "ggml_cuda_splice_q4_v1");
        if (!split && (reg = ggml_backend_reg_by_name("Vulkan")))
            split = q4_vulkan = ggml_backend_reg_get_proc_address(reg, "ggml_vk_splice_q4_v1") != nullptr;
        const int n_layer = llama_model_n_layer(model);
        const LsRing kind = ls_ring_kind(arch, split && !q4_vulkan, q4_vulkan,
                                         kv_type_k == LsLlamaKvType::F16 && kv_type_v == LsLlamaKvType::F16);
        q4_ring = want && kind != LsRing::none && !bonsai &&
                  first && last && !hop_mode && !parts && lo <= 0 && (hi < 0 || hi == n_layer) &&
                  n_gpu_layers > n_layer && main_gpu == 0 && chan_kv_in.empty() && n_ctx >= 259;
        gdn_ring = q4_ring && kind == LsRing::gdn;
        if (want && !q4_ring && !bonsai && (!strcmp(arch, "qwen35") || !strcmp(arch, "qwen35moe")))
            fprintf(stderr, "ls-worker-llamacpp: %s batched VERIFY not tried: it needs llama-cuda-verify.patch, one Ampere "
                    "or newer GPU holding the whole model, F16 KV and n_ctx >= 259\n", arch);
    }
    // Recurrent/hybrid models (qwen35/GDN) COMMIT through the snap_state
    // snapshot+replay path — the seq_rm rollback ring is unreliable at
    // this cadence ([LIVE] 'commit seq_rm failed' on Qwen3.8-27B,
    // 2026-12-12: rollback depth outruns retained rs_max snapshots under
    // rs_replay) and the ring costs (1+n_rs_seq)x recurrent-state memory.
    // q4_ring keeps the snapshot path as the fallback for deeper trims.
    cparams.n_rs_seq = (llama_model_is_recurrent(model) || llama_model_is_hybrid(model)) ? 0 : (uint32_t) n_rs_seq;
    if (chonk_mtp) cparams.n_rs_seq = CHONK_K;
#endif
    if (!last || hop_mode) cparams.embeddings = true;   // hidden-emitting stages
    if (n_threads <= 0) {
        // Implicit GGML default is 4 threads, which throttles CPU-mapped
        // table lookups (PLE/expert) during prefill. Default to the host's
        // usable cores, capped at 32; --threads still overrides exactly.
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        long hc = (long) si.dwNumberOfProcessors;
#else
        long hc = sysconf(_SC_NPROCESSORS_ONLN);
#endif
        n_threads = hc > 0 ? (int) std::min<long>(hc, 32) : 4;
    }
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    if (expert_heat) {
        if (n_gpu_layers != 0 || !first || !last || hop_mode || parts)
            die("expert heat requires a full CPU target");
        heat.seen.resize(llama_model_n_layer(model));
        cparams.cb_eval = ExpertHeat::eval;
        cparams.cb_eval_user_data = &heat;
    }
#ifdef HAVE_LLAMA_RS_SEQ
    if (q4_ring) {
        // Calibrate a throwaway context with the runtime parameters, before the real one exists, so a
        // mismatch falls back to the snapshot path instead of failing: every logit at widths 2-8
        // and their next scalar row, then every ring rollback of 1-7 rows.
        ls_setenv("LS_Q4_SPLIT_VERIFY", "1");   // the patched llama reads it on each decode
        auto cal = cparams;
        cal.n_rs_seq = CUDA_VERIFY_ROWS - 1;
        const bool blocks = q4_vulkan || gdn_ring;
        int rows = -1, rolls = -1;
        if (llama_context * c = llama_init_from_model(model, cal)) {
            if (llama_n_rs_seq(c) == CUDA_VERIFY_ROWS - 1) {
                llama_batch_ext * b = llama_batch_ext_init(c);
                const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
                // Submit as VERIFY does. The Vulkan rollback probe must fit one full-width
                // submit before the pad, not straddle it with a batch production never uses.
                // A GDN trunk also checks the row after every width, which reads the state that batch left.
                rows = cuda_verify_failures(c, b, vocab, {48, 255}, CUDA_VERIFY_ROWS, blocks, gdn_ring);
                if (rows == 0)
                    rolls = ls_check_q4_rollback_widths(CUDA_VERIFY_ROWS, blocks, [&](int width, int prefix) {
                        return cuda_rollback_failures(c, b, vocab, {48, prefix}, width);
                    });
                // Last, as it is the slow one: a pad boundary deep in the cache. From 4096 cells the KV length takes
                // part in the CUDA kernel choice; deeper prefixes would only lengthen startup.
                const int deep = gdn_ring ? std::min(verify_deep_prefix(n_ctx), 4095) : -1;
                if (rows == 0 && rolls == 0 && deep > 0)
                    rows = cuda_verify_failures(c, b, vocab, {deep}, CUDA_VERIFY_ROWS, blocks, true);
                llama_batch_ext_free(b);
            }
            llama_free(c);
        }
        q4_ring = rows == 0 && rolls == 0;
        fprintf(stderr, "ls-worker-llamacpp: %s split VERIFY calibration rows=%d rollbacks=%d (0 = exact) -> %s\n",
                gdn_ring ? "hybrid GDN" : "Qwen4", rows, rolls, q4_ring ? "on" : "off, snapshot path");
        gdn_ring = gdn_ring && q4_ring;
        if (q4_ring) cparams.n_rs_seq = CUDA_VERIFY_ROWS - 1;
    }
    // The patched llama reads the flag on every decode: a worker that was not admitted must not split batches.
    if (!q4_ring) ls_unsetenv("LS_Q4_SPLIT_VERIFY");
#endif
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) die("ctx init failed");
#ifdef BUILD_SANDRUNES
    if (oecp_fd >= 0) return serve_oecp(model, ctx, oecp_fd);
#endif

    const int32_t n_layers = llama_model_n_layer(model);
    const int32_t n_embd = llama_model_n_embd(model);
#ifdef HAVE_LLAMA_LS_ARCH
    const int32_t ls_sup = llama_ls_arch_split_support(ctx);
    const int32_t n_resid = llama_ls_resid_width(ctx);
#else
    const int32_t n_resid = n_embd;
    int32_t ls_sup = 0;
#ifdef HAVE_LLAMA_LS
    // Only these six graphs implement cuts in the legacy partial-decode patch.
    char arch[64] = {};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    for (const char * name : {"llama", "qwen2", "qwen3", "qwen3moe", "gemma3", "deepseek2"})
        if (!strcmp(arch, name)) ls_sup = 3;
#endif
#endif
    if ((hop_mode || lo > 0 || (hi >= 0 && hi < n_layers)) && !(ls_sup & 1))
        die("arch does not support layer-range splits - compose whole-model/specsplit");
    if (parts != 0 && !(ls_sup & 2))
        die("arch does not support sub-layer parts - use whole-layer splits or whole-model");
#ifdef HAVE_LLAMA_LS
    llama_ls_set_layer_range(ctx, lo, hi < 0 ? n_layers : hi);
    llama_ls_set_parts(ctx, parts);
#endif
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    bool model_moe = false;
    for (int32_t i = 0; i < llama_model_meta_count(model); i++) {
        char key[256];
        char val[64];
        if (llama_model_meta_key_by_index(model, i, key, sizeof(key)) < 0 ||
            llama_model_meta_val_str_by_index(model, i, val, sizeof(val)) < 0)
            continue;
        if ((strstr(key, ".expert_count") || strstr(key, ".expert_used_count")) &&
            atoi(val) > 0) {
            model_moe = true;
            break;
        }
    }
    fprintf(stderr, "ls-worker-llamacpp: model=%s layers=%d:%d n_layers=%d n_embd=%d n_vocab=%d kv_k=%s kv_v=%s\n",
            model_path.c_str(), lo, hi, n_layers, n_embd, n_vocab,
            ls_llama_kv_type_name(kv_type_k), ls_llama_kv_type_name(kv_type_v));

    // Everything the verify-limit calibration and the drafter admission need,
    // derived before any channel exists: the peer channel files are created by
    // the drive, so readiness must not depend on them.
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
#ifdef HAVE_LLAMA_LS
    llama_ls_set_pos_repeat(batch, hop_mode);
#endif
    const int n_owned = (hi < 0 ? (int) llama_model_n_layer(model) : hi) - lo;
    const bool component = (hop_mode && n_owned > 1);
    // COMMIT fallback for recurrent/hybrid state that seq_rm cannot
    // position-trim (qwen35/GDN): one open snapshot window — snap once at
    // the first uncommitted token, accumulate every ingested/drafted id
    // until the next COMMIT, restore+replay the kept prefix on trim, then
    // re-base. A trim may span several records (spec overlap can reach
    // 2K+1 rows back), so the window must not re-snap per record. Dense
    // KV models keep the seq_rm path.
    // NOTE: the older claim that tail-trim COMMITs always work via plain
    // seq_rm on hybrids is falsified — [LIVE] 2026-12-12 'commit seq_rm
    // failed' on Qwen3.8-27B GDN when the rollback depth outran retained
    // rs snapshots. Hybrids now force n_rs_seq=0 at ctx-param time and
    // stay on the snapshot path.
    // LS_SNAP_STATE=0 opts back into the cheap seq_rm path (breaks
    // hybrid COMMITs — escape hatch for dense-model experiments only).
    bool snap_state = !hop_mode &&
        (llama_model_is_recurrent(model) || llama_model_is_hybrid(model));
    if (getenv("LS_SNAP_STATE") && atoi(getenv("LS_SNAP_STATE")) == 0)
        snap_state = false;
#ifdef HAVE_LLAMA_RS_SEQ
    // hybrid/recurrent models already forced n_rs_seq=0 above; dense KV
    // models never reach snap_state anyway.
#endif

    // LCP prefix-cache reuse (default on, LS_LCP=0 opts out): an eligible
    // whole-model worker treats RESET as a soft request boundary — the wipe
    // defers to the next prompt ingest, which restores the deepest
    // checkpoint at or below the common prefix and evaluates only the tail.
    // Recurrent/hybrid models restore host state_seq snapshots; dense KV
    // models position-trim with seq_rm. Workers that cannot prove prefix
    // identity (splits, hops, kv-import, hidden-input stages) keep the
    // immediate wipe, so the request-boundary invariant is unchanged.
    bool lcp_ok = false;
    bool lcp_dense = false;
#ifdef HAVE_LLAMA_STATE_SEQ
    {
        const bool model_recurrent =
            llama_model_is_recurrent(model) || llama_model_is_hybrid(model);
        const bool lcp_base = first && last && !hop_mode && !component && !chonk_cache &&
                              parts == 0 && chan_kv_in.empty();
        lcp_ok = lcp_base && !(bonsai && mparams.load_mtp) && !(getenv("LS_LCP") && atoi(getenv("LS_LCP")) == 0) &&
                 (snap_state || !model_recurrent);
        lcp_dense = lcp_ok && !snap_state;
    }
#endif

    const bool cpu_only = n_gpu_layers == 0 || !llama_supports_gpu_offload();
    const auto cuda = cpu_only ? nullptr : ggml_backend_dev_by_name("CUDA0");
    const bool vulkan = !cpu_only && ggml_backend_dev_by_name("Vulkan0");
    // A GPU prefill asks for its last row's logits only, as llama-server does. All rows would also make llama
    // take a Vulkan prompt's 4-row checkpoint tail for a Qwen4 VERIFY and run it in the split mode.
    // draft-mtp taps the final hidden row of EVERY prompt token, so llama refuses a prefill that
    // outputs only its last row ("pooled embedding requires all tokens output").
    // A stock completion needs only the final prompt logit row. Keep all
    // VERIFY rows and the existing MTP exception even in the CPU control.
    const bool prompt_all_rows = chonk_cache || mparams.load_mtp ||
                                 (!cuda && !vulkan && !cpu_last_logits);
    if (cpu_last_logits || cpu_no_fa)
        fprintf(stderr, "ls-worker-llamacpp: cpu_prefill_logits=%s no_fa=%d swa_full=%d\n",
                prompt_all_rows ? "all" : "last", (int) cpu_no_fa, (int) cparams.swa_full);
    int verify_limit = ls_start_verify_limit(cpu_only, cuda, vulkan);
    // Recurrent multi-row VERIFY can change later greedy tokens even on CPU.
    if (snap_state || bonsai) verify_limit = 1;
#if defined(HAVE_LLAMA_PTQ1) && defined(HAVE_LLAMA_STATE_SEQ) && defined(HAVE_LLAMA_TOP2)
    if (bonsai && snap_state && first && last && !parts && !lo && (hi < 0 || hi == n_layers) &&
        chan_kv_in.empty() && !model_moe && n_ctx >= 257 && (!draft_spec.empty() || !draft_model.empty()) &&
        !(getenv("LS_CUDA_VERIFY") && atoi(getenv("LS_CUDA_VERIFY")) == 0)) {
        const int width = std::min(draft_n_max + 1, cpu_only ? 3 : CUDA_VERIFY_ROWS);
        // The hybrid trunk's attention layers pad KV to 256 cells, so the admission
        // probes the same deep prefix the dense path does: a batched row that only
        // diverges deep in the cache must still keep verify_limit at 1.
        const int deep = verify_deep_prefix(n_ctx);
        const int failures = deep > 0
            ? cuda_verify_failures(ctx, batch, n_vocab, {1, 48, 256 - width, deep}, width, true, true)
            : cuda_verify_failures(ctx, batch, n_vocab, {1, 48, 256 - width}, width, true, true);
        if (!failures)
            verify_limit = width;
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch_ext_clear(batch);
    }
#endif
    if (q4_ring) verify_limit = CUDA_VERIFY_ROWS;   // calibrated before the context was created
    else if (!bonsai && !snap_state && cuda && first && last && !hop_mode && !parts && !lo && (hi < 0 || hi == n_layers) &&
        n_gpu_layers > n_layers && main_gpu == 0 && !model_moe && chan_kv_in.empty() && !component && n_ctx >= 259 && n_ctx <= 2048) {
        verify_limit = cuda_verify_limit(cuda, model, ctx, batch, n_vocab, n_ctx);
    }
#ifdef HAVE_LLAMA_CHONK
    if (chonk_cache) {
        if (llama_n_rs_seq(ctx) != (chonk_mtp ? CHONK_K : 0)) die("Chonk rollback depth refused");
        if (chonk_mtp) {
            // Probe both possible draft lengths, including all rejection positions, before readiness.
            verify_limit = CHONK_K + 1;
            if (cuda_verify_failures(ctx, batch, n_vocab, {1, 48, 254}, verify_limit, true))
                die("Chonk VERIFY differs from serial logits");
            for (int width = 2; width <= verify_limit; ++width)
                if (cuda_rollback_failures(ctx, batch, n_vocab, {48, 256 - width}, width))
                    die("Chonk rollback differs from serial logits");
            if (!llama_moe_prefetch_active(ctx)) die("Chonk probe saw no cache reuse or early uploads");
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_batch_ext_clear(batch);
        }
        fprintf(stderr, "Chonk device=%s cache_mib=%zu n_rs_seq=%u\n",
                ggml_backend_dev_name(chonk_gpu), chonk_cache / CHONK_MIB, llama_n_rs_seq(ctx));
    }
#endif
    // LS_VERIFY_LIMIT=N caps the rows one VERIFY pass may decode, after every path above.
    // 1 is the serial control: each row in its own pass, as plain greedy decode runs them.
    // The CPU start value of 3 relies on repack staying in GEMV, and that does not hold
    // everywhere: gemma-4-E2B-it Q4_0 on a 4-thread x86 returned another token at index 10
    // of one of sixteen prompts under a 3-row pass, with its own prompt cache exact against
    // the stateless server on every pair (receipts: G24 sparse KV + DFlash2, CI run 52664518945).
    if (const char * cap = getenv("LS_VERIFY_LIMIT")) {
        const int wanted = atoi(cap);
        if (wanted >= 1) verify_limit = std::min(verify_limit, wanted);
    }
    fprintf(stderr, "ls-worker-llamacpp: verify_limit=%d\n", verify_limit);

    std::unique_ptr<LsDrafter> drafter;
#ifdef HAVE_LLAMA_COMMON
    if (!draft_spec.empty() || !draft_model.empty()) {
        if (!first || !last || hop_mode || parts || !chan_kv_in.empty() || lo > 0 || (hi >= 0 && hi < n_layers))
            die("an in-worker drafter requires a whole-model --first --last worker");
        const int width = verify_limit ? verify_limit : draft_n_max + 1;
        const auto before = drafter_probe(ctx, batch, n_vocab, width, prompt_all_rows, nullptr);
        try {
            drafter = std::make_unique<LsSpecDrafter>(model, ctx, draft_spec, draft_model, draft_n_max,
                                                      n_gpu_layers, chonk_gpu);
        } catch (const std::exception & e) {
            die(e.what());
        }
        const auto after = drafter_probe(ctx, batch, n_vocab, width, prompt_all_rows, drafter.get());
        if (before.empty() || before.size() != after.size() ||
            memcmp(before.data(), after.data(), before.size() * sizeof(float))) {
            fprintf(stderr, "ls-worker-llamacpp: drafter probe sizes before=%zu after=%zu\n", before.size(), after.size());
            if (before.size() == after.size()) {
                // Say where it differs: prefill (1 row), VERIFY width, or the single row.
                const size_t V = (size_t) n_vocab;
                const size_t seg[4] = { 0, V, V * (1 + (size_t) width), V * (2 + (size_t) width) };
                const char * name[3] = { "prefill-last-row", "verify-width", "single-row" };
                for (int g = 0; g < 3; ++g) {
                    size_t bad = 0; float worst = 0;
                    for (size_t i = seg[g]; i < seg[g + 1] && i < before.size(); ++i)
                        if (before[i] != after[i]) { ++bad; worst = std::max(worst, std::fabs(before[i] - after[i])); }
                    fprintf(stderr, "ls-worker-llamacpp: drafter probe %s: %zu of %zu logits differ, max |delta| %g\n",
                            name[g], bad, seg[g + 1] - seg[g], worst);
                }
            }
            die("the drafter changes the target's logits: managed decode refused");
        }
        fprintf(stderr, "ls-worker-llamacpp: in-worker drafter admitted, %zu target logit rows bitwise unchanged\n",
                before.size() / n_vocab);
    }
#endif

    // Ready means "fully initialized, about to wait for the peer channels":
    // model load, calibration and drafter admission are done, so a supervisor
    // that gates the drive process on this file measures ingest-only prefill.
    // It must precede lsp1_channel_open: those files are created by the drive.
    if (!ready_file.empty()) {
        FILE * f = fopen(ready_file.c_str(), "w");
        if (f) {
#if defined(_WIN32)
            fprintf(f, "%lu\n", (unsigned long)GetCurrentProcessId());
#elif defined(__linux__)
            // The supervisor tracks door-owned replacements by their ready PID.
            fprintf(f, "%d\n", (int)getpid());
#else
            fputc('1', f);
#endif
            fclose(f);
        }
    }

    char p_in[LSP1_PATH_MAX], p_out[LSP1_PATH_MAX];
    lsp1_channel_path(p_in, session.c_str(), chan_in.c_str());
    lsp1_channel_path(p_out, session.c_str(), chan_out.c_str());
    lsp1_channel * in = lsp1_channel_open(p_in, false, 300.0);
    lsp1_channel * out = lsp1_channel_open(p_out, false, 300.0);
    lsp1_channel * in_tok = nullptr;
    lsp1_channel * out2 = nullptr;
    if (!in || !out) die("channel open failed");
    if (!chan_tok.empty()) {
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, session.c_str(), chan_tok.c_str());
        in_tok = lsp1_channel_open(p, false, 300.0);
        if (!in_tok) die("chan-tok open failed");
    }
    if (!chan_out2.empty()) {
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, session.c_str(), chan_out2.c_str());
        out2 = lsp1_channel_open(p, false, 300.0);
        if (!out2) die("chan-out2 open failed");
    }
    lsp1_channel * kv_out = nullptr;
    if (!chan_kv.empty()) {
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, session.c_str(), chan_kv.c_str());
        kv_out = lsp1_channel_open(p, false, 300.0);
        if (!kv_out) die("chan-kv open failed");
    }
    lsp1_channel * kv_in = nullptr;
    if (!chan_kv_in.empty()) {
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, session.c_str(), chan_kv_in.c_str());
        kv_in = lsp1_channel_open(p, true, 600.0);
        if (!kv_in) die("chan-kv-in open failed");
    }

    llama_pos pos = 0;
    /* pos == root_pos alone is not image identity: the no-op restore shortcut
       is allowed only while no frame has touched the seq since SNAP/RESTORE. */
    bool root_live = false;
    size_t prompt_total = 0;  // whole prompt, announced by the RESET before a root seed; 0 = the next record is all of it
    bool   root_tail = false; // the next token record continues the prompt whose root was just parked or restored
    /* A RESET on an LCP-eligible worker defers its wipe to the next ingest:
       the seq, history and checkpoint ring stay alive so the incoming
       prompt can reuse the deepest matching prefix. */
    bool lcp_pending = false;
    const bool dbg = getenv("LS_DEBUG") != nullptr;
#ifndef HAVE_LLAMA_LS
    (void) hop_mode;
#endif

#ifdef HAVE_LLAMA_STATE_SEQ
    // COMMIT fallback for recurrent/hybrid state that seq_rm cannot
    // position-trim (qwen35/GDN): one open snapshot window — snap once at
    // the first uncommitted token, accumulate every ingested/drafted id
    // until the next COMMIT, restore+replay the kept prefix on trim, then
    // re-base. A trim may span several records (spec overlap can reach
    // 2K+1 rows back), so the window must not re-snap per record. Dense
    // KV models keep the seq_rm path. Declared with the verify-limit
    // calibration above, which reads it.
    std::vector<uint8_t>  snap_buf;
    size_t                snap_len = 0;
    // snap_buf may hold a HOST image (taken after an ON_DEVICE failure);
    // restore must use the matching setter.
    bool                  snap_host = false;
    // A watchdog rewind can cross a closed snapshot. Retain IDs, not extra KV copies.
    std::vector<uint32_t> history;
    size_t prompt_rows = 0;
    std::vector<size_t> prompt_ends; // where each batch of that prompt ended. A replay must end its batches there too.
    llama_pos             snap_pos = -1;
    /* ON_DEVICE keeps tensor payloads device-side — the host buf carries
       metadata only. A hybrid-model full-seq snapshot is ~23MB of host
       traffic per spec round otherwise. Taking a device snapshot
       invalidates prior ones for that seq, which is fine: at most one is
       live at a time. On unified-memory hosts the device path can LOSE —
       each snap reallocs + copies the full seq state on-GPU — so the flag
       is gated on LS_SNAP_ON_DEVICE (default on). */
#ifdef LLAMA_LS_STATE_SEQ_FLAGS_EXACT_KV
    /* Exact-layout snapshots: KEEP_MASKED is now the EXACT_KV flag's contract
       (all cells, their indices, and the ring head replayed on restore). The
       env var is the deployment switch; the flag is the wire contract. */
    const bool snap_exact = getenv("LS_STATE_KEEP_MASKED") != nullptr &&
        atoi(getenv("LS_STATE_KEEP_MASKED")) != 0;
#define LS_SNAP_FLAGS (snap_exact ? LLAMA_LS_STATE_SEQ_FLAGS_EXACT_KV : 0)
#else
    /* Pre-flag llama builds: the patched library reads LS_STATE_KEEP_MASKED
       directly in llama_kv_cache::state_write. */
    const bool snap_exact = false;
#define LS_SNAP_FLAGS 0
#endif
#ifdef LLAMA_STATE_SEQ_FLAGS_ON_DEVICE
    const bool snap_on_device = !getenv("LS_SNAP_ON_DEVICE") ||
        atoi(getenv("LS_SNAP_ON_DEVICE")) != 0;
#define LS_SNAP_GET_SIZE(c)          (snap_on_device ? \
    llama_state_seq_get_size_ext((c), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE | LS_SNAP_FLAGS) : \
    llama_state_seq_get_size_ext((c), 0, LS_SNAP_FLAGS))
#define LS_SNAP_GET_DATA(c, d, n)    (snap_on_device ? \
    llama_state_seq_get_data_ext((c), (d), (n), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE | LS_SNAP_FLAGS) : \
    llama_state_seq_get_data_ext((c), (d), (n), 0, LS_SNAP_FLAGS))
/* A state image serializes cells without their pool indices: restoring onto a
   cache whose ring head has drifted lands the cells at different physical
   indices than a fresh prefill would place them, and the padded KV lengths
   (n_kv) of the two histories then differ, which flips greedy tokens on SWA
   layers (reproduced live on lfm3: the restored request's second decode chose
   a different runner-up). Clear first, so the restored cells sit exactly where
   a fresh prefill's would. */
#define LS_SNAP_SET_DATA(c, d, n)    (llama_memory_clear(llama_get_memory(c), true), \
    (snap_on_device ? \
    llama_state_seq_set_data_ext((c), (d), (n), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE | LS_SNAP_FLAGS) : \
    llama_state_seq_set_data_ext((c), (d), (n), 0, LS_SNAP_FLAGS)))
#ifdef LLAMA_LS_SEQ_STAGING_STATUS
    // True when the last ON_DEVICE get_data returned 0 because the
    // device-side staging allocation failed (VRAM OOM) rather than because
    // dst was too small. Growing dst and retrying would repeat the same
    // cudaMalloc, so the caller must take the host image instead.
    auto snap_staging_failed = [&]() {
        return snap_on_device && llama_ls_seq_staging_failed(ctx);
    };
#else
    auto snap_staging_failed = []() { return false; };
#endif
#else
    /* No ON_DEVICE in this llama build: plain HOST images (no staging, no
       invalidation), and LS_SNAP_FLAGS is 0 — pre-change behavior. */
#define LS_SNAP_GET_SIZE(c)          llama_state_seq_get_size((c), 0)
#define LS_SNAP_GET_DATA(c, d, n)    llama_state_seq_get_data((c), (d), (n), 0)
#define LS_SNAP_SET_DATA(c, d, n)    (llama_memory_clear(llama_get_memory(c), true), \
    llama_state_seq_set_data((c), (d), (n), 0))
    auto snap_staging_failed = []() { return false; };
#endif
    auto take_snap = [&]() {
        auto _s0 = std::chrono::steady_clock::now();
        snap_host = false;
        /* The seq state grows between snaps; sizing snap_buf only when
           empty leaves a buffer for an earlier, smaller state. get_data
           then fails "unexpectedly reached end of buffer", and every
           retry runs the ON_DEVICE destructor path, which reallocs the
           device-side staging copy of every state tensor — the cudaMalloc
           OOM seen at 240K ctx on a 24 GB card. Re-size from the CURRENT
           get_size on every call. */
        const size_t need = LS_SNAP_GET_SIZE(ctx);
        if (need > snap_buf.size())
            snap_buf.resize(need);
        // some memories report a smaller size than they serialize
        // (hybrid meta rows): grow until the copy fits. A staging
        // allocation failure is not a capacity problem - stop growing.
        size_t wr = snap_buf.empty() ? 0 :
            LS_SNAP_GET_DATA(ctx, snap_buf.data(), snap_buf.size());
        int snap_grows = 0;
        while (wr == 0 && !snap_staging_failed() &&
                snap_buf.size() < (size_t) 1 << 30 && snap_grows++ < 32) {
            snap_buf.resize(snap_buf.size() * 2 + 4096);
            wr = LS_SNAP_GET_DATA(ctx, snap_buf.data(), snap_buf.size());
        }
#ifdef LLAMA_STATE_SEQ_FLAGS_ON_DEVICE
        if (wr == 0 && snap_on_device) {
            /* The ON_DEVICE writer keeps a device-side copy of the whole
               seq state in mem_storage; when the tensor footprint changes
               that staging buffer is realloc'd, and on a nearly-full card
               the cudaMalloc fails even though the host buffer was sized
               correctly. A HOST image needs no staging alloc — retry the
               snapshot through the plain path once. */
            snap_host = true;
            /* A HOST image (no ON_DEVICE): it survives later snapshots. */
            const size_t hneed = llama_state_seq_get_size_ext(ctx, 0, LS_SNAP_FLAGS);
            if (hneed > snap_buf.size())
                snap_buf.resize(hneed);
            wr = llama_state_seq_get_data_ext(ctx, snap_buf.data(), snap_buf.size(), 0, LS_SNAP_FLAGS);
            while (wr == 0 && snap_buf.size() < (size_t) 1 << 30) {
                snap_buf.resize(snap_buf.size() * 2 + 4096);
                wr = llama_state_seq_get_data_ext(ctx, snap_buf.data(), snap_buf.size(), 0, LS_SNAP_FLAGS);
            }
        }
#endif
        if (wr == 0) die("state snapshot failed");
        snap_len = wr;
        snap_pos = pos;
        if (dbg)
            fprintf(stderr, "SNAP %.2fms bytes=%zu pos=%d\n",
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - _s0).count(),
                    snap_len, (int) snap_pos);
    };

    /* Root-fork mechanism M1: an OWNED HOST image of the whole seq,
     * independent of the COMMIT window's on-device snapshot. Sibling
     * switches restore it serially; mutating a sibling can never alias
     * back into the frozen bytes. One root per worker; a new SNAP or a
     * prefix mutation rotates the generation. */
    LsLlamaRootImage    root_img;
    llama_pos           root_pos = -1;
    size_t              root_prompt_rows = 0;
    std::vector<uint32_t> root_history;
    uint32_t            root_gen = 0;
    LsLlamaRootStats    root_stats{};
    const size_t        root_max_bytes = [] {
        if (const char * e = getenv("LS_ROOT_MAX_BYTES"); e && e[0]) {
            const long long v = atoll(e);
            return v > 0 ? static_cast<size_t>(v) : size_t(0);
        }
        std::ifstream meminfo("/proc/meminfo");
        return ls_llama_host_root_limit(meminfo, LS_LLAMA_DEFAULT_ROOT_CAP);
    }();

    /* LCP checkpoint ring: OWNED HOST images of the whole seq taken at
       prefill chunk boundaries and each prompt ingest's end — the same
       boundary set llama-server's --cache-prompt uses, so a repeated or
       prefix-sharing prompt restores the deepest entry at/below the common
       prefix and re-evaluates only the tail. Host bytes (flags NONE), so
       ON_DEVICE COMMIT snapshots can never invalidate them. An entry stays
       valid while the seq prefix it covers is unchanged; a restore drops
       every entry past the common prefix. LS_LCP_MAX_BYTES caps the ring
       (default 3 GiB, ~40 Qwen4-sized checkpoints). */
    struct LcpSnap { llama_pos pos; std::vector<uint8_t> buf; size_t len; };
    std::vector<LcpSnap> lcp_ring;
    size_t              lcp_bytes = 0;
    const size_t        lcp_max_bytes = [] {
        const char * e = getenv("LS_LCP_MAX_BYTES");
        return e ? (size_t) atoll(e) : (size_t) 3 << 30;
    }();
    auto lcp_capture = [&](llama_pos at) {
        /* Only recurrent/hybrid state needs host checkpoints: dense KV
           position-trims with seq_rm and never touches the ring. */
        if (!lcp_ok || !snap_state || at <= 0) return;
        /* HOST images only: a later snapshot invalidates an ON_DEVICE one,
           and ring entries must keep restoring their own state. The plain
           calls also keep the fake-llama unit contract (full-image host
           snapshots); CI runs the lease with LS_LCP=0 anyway. */
        size_t need = llama_state_seq_get_size(ctx, 0);
        if (!need) return;
        lcp_ring.erase(std::remove_if(lcp_ring.begin(), lcp_ring.end(),
            [&](const LcpSnap & s) {
                if (s.pos != at) return false;
                lcp_bytes -= s.len;
                return true;
            }), lcp_ring.end());
        std::vector<uint8_t> buf(need);
        // some memories report a smaller size than they serialize: grow
        // until the copy fits, bounded by lcp_max_bytes.
        const size_t grow_cap = ls_llama_snap_growth_cap(need, lcp_max_bytes);
        if (!grow_cap) return;
        size_t wr = llama_state_seq_get_data(ctx, buf.data(), buf.size(), 0);
        while (wr == 0 && buf.size() < grow_cap) {
            buf.resize(std::min(grow_cap, buf.size() * 2 + 4096));
            wr = llama_state_seq_get_data(ctx, buf.data(), buf.size(), 0);
        }
        if (!wr) return; // soft-fail: LCP reuse is an optimization, never fatal
        lcp_ring.push_back({ at, std::move(buf), wr });
        lcp_bytes += wr;
        // Evict the shallowest entries first: deep prefixes cost the most
        // to recompute, and short prefixes are cheap to re-prefill anyway.
        while (lcp_bytes > lcp_max_bytes && !lcp_ring.empty()) {
            size_t mi = 0;
            for (size_t i = 1; i < lcp_ring.size(); i++)
                if (lcp_ring[i].pos < lcp_ring[mi].pos) mi = i;
            lcp_bytes -= lcp_ring[mi].len;
            lcp_ring.erase(lcp_ring.begin() + mi);
        }
    };
#else
    const bool snap_state = false;
    (void) snap_state;
#endif

    // Match llama-server's recurrent checkpoint cuts: changing batch shape changes greedy IDs.
    const auto prefill_rows = [&](int frame, int prompt) {
        if (!snap_state || !first || !last) return frame;
        const int rows = prompt_batch_rows(frame, prompt, (int) llama_n_batch(ctx), (int) llama_n_ubatch(ctx));
        return q4_ring ? ring_prefill_rows(rows, (int) llama_n_ubatch(ctx), CUDA_VERIFY_ROWS) : rows;
    };

    // component split: parts != all + multi-layer range -> each inbound
    // record is ONE layer's sub-block, hops cycle lo..hi-1 in order.
    // cursor 0 takes token ids when --first; --last argmaxes on the
    // final layer's hop only. pos advances once per full layer cycle.
    // (n_owned / component are derived with the calibration above.)
    int hop = 0;
    bool pending_end = false;
    const bool resident = getenv("LS_WORKER_RESIDENT") != nullptr;

    // kv-in: decode side of the phase split — consume 2 records per layer
    // ([n_kv, n_pos, hd] bf16 K then V), import into the cache, then resume
    // decode at pos = n_pos. Loaded-file fires first so driver bring-up
    // gating prices model load out of the measured arm.
    if (kv_in) {
        if (!loaded_file.empty()) {
            FILE * f = fopen(loaded_file.c_str(), "w");
            if (f) { fputc('1', f); fclose(f); }
        }
        const int nl = llama_model_n_layer(model);
        const int exp_kv = llama_model_n_head_kv(model);
        std::vector<uint16_t> kbuf, vbuf;
        std::vector<float> kf, vf;
        uint32_t shape[3], flags;
        std::vector<uint8_t> kvb(lsp1_channel_capacity(kv_in));
        for (int il = 0; il < nl; il++) {
            uint32_t kdims[3] = { 0, 0, 0 };
            for (int kv = 0; kv < 2; kv++) {
                int rc = lsp1_consume(kv_in, kvb.data(), kvb.size(), shape, &flags, 600.0);
                if (rc <= 0) die("kv-in consume timeout");
                uint32_t dims[3] = { 0, 0, 0 };
                int nd = 0;
                for (int d = 0; d < 3; d++) if (shape[d]) dims[nd++] = shape[d];
                if (nd < 2) die("kv-in record rank < 2");
                if (dims[0] != (uint32_t) exp_kv) die("kv head count mismatch");
                const int np   = (int) dims[1];
                const int hd   = nd > 2 ? (int) dims[2] : 1;
                const size_t n = (size_t) exp_kv * np * hd;
                // lsp1_consume returns 1, not bytes: the declared shape IS
                // the payload size (prod(dims) * elem size), so validate the
                // dims and copy exactly n elems — never more than declared
                const size_t wire_n = (size_t) dims[0] * dims[1] * dims[2];
                if (wire_n != n) die("kv-in record size mismatch");
                if (kv == 0) {
                    kdims[0] = dims[0]; kdims[1] = dims[1]; kdims[2] = dims[2];
                    kbuf.resize(n); kf.resize(n);
                    memcpy(kbuf.data(), kvb.data(), n * 2);
                    pos = np;
                } else {
                    // V must carry the same dims as K — a mismatched V
                    // record is a protocol violation, not a layout variant
                    if (dims[0] != kdims[0] || dims[1] != kdims[1] ||
                        dims[2] != kdims[2]) die("kv-in V shape != K shape");
                    vbuf.resize(n); vf.resize(n);
                    memcpy(vbuf.data(), kvb.data(), n * 2);
                }
            }
            for (size_t i = 0; i < kf.size(); i++) kf[i] = bf16_to_f32(kbuf[i]);
            for (size_t i = 0; i < vf.size(); i++) vf[i] = bf16_to_f32(vbuf[i]);
            int32_t wr = -1;
#ifdef HAVE_LLAMA_LS
            wr = llama_ls_kv_write(ctx, il, kf.data(), vf.data(), (int32_t) pos);
            if (wr != 0) die("kv write failed");
#else
            die("kv write requires llama_ls patch");
#endif
            if (dbg && il == 0) {
                double sin_ = 0, vin = 0;
                for (size_t i = 0; i < kf.size(); i++) sin_ += kf[i];
                for (size_t i = 0; i < vf.size(); i++) vin += vf[i];
                std::vector<float> rk(kf.size()), rv(vf.size());
#ifdef HAVE_LLAMA_LS
                int32_t rr = llama_ls_kv_read(ctx, il, rk.data(), rv.data());
#else
                int32_t rr = -1;
#endif
                double sout = 0, vout = 0;
                for (size_t i = 0; i < rk.size(); i++) sout += rk[i];
                for (size_t i = 0; i < rv.size(); i++) vout += rv[i];
                fprintf(stderr, "kvdbg il0 write=%d read=%d ksum_in=%f ksum_out=%f vsum_in=%f vsum_out=%f\n",
                        wr, rr, sin_, sout, vin, vout);
            }
        }
        // drain the EOS sentinel
        lsp1_consume(kv_in, kvb.data(), kvb.size(), shape, &flags, 60.0);
        fprintf(stderr, "ls-worker-llamacpp: imported kv for %d layers, pos=%d\n", nl, (int) pos);
    }

    bool reported_stable = false;

    // Managed-decode economics gate - the decision rules live in econ_gate.h.
    // LS_ECON_OFF=1 leaves drafting always on (gate bypassed).
    EconGate econ;
    const bool econ_bypass = getenv("LS_ECON_OFF") != nullptr;

    // (the drafter is built and admitted before readiness, above)
    // One COMMIT for the wire op and for a managed round: drop the last n_trim rows.
    auto commit_trim = [&](uint32_t n_trim, bool managed_round = false) {
        bool trimmed = false;
#ifdef HAVE_LLAMA_STATE_SEQ
        // The ring holds the rows of the last submit only; it refuses deeper trims without mutating.
        const bool compact_trim = chonk_mtp && managed_round;
        if ((q4_ring || compact_trim) && n_trim && n_trim < (uint32_t) verify_limit && n_trim <= history.size() &&
            llama_memory_seq_rm(llama_get_memory(ctx), 0, pos - (llama_pos) n_trim, -1)) {
            pos -= (llama_pos) n_trim;
            history.resize(history.size() - n_trim);
            snap_pos = -1;
            trimmed = true;
        } else if (compact_trim && n_trim) {
            die("Chonk refused a calibrated recurrent trim");
        } else if (q4_ring && n_trim) {
            fprintf(stderr, "ls-worker-llamacpp: ring trim %u refused at pos %d, replaying history\n",
                    n_trim, (int) pos);
        }
        if (!trimmed && snap_state && n_trim <= history.size()) {
            const llama_pos goal = pos - (llama_pos) n_trim;
            const size_t keep = history.size() - n_trim;
            const bool restore = n_trim && snap_pos >= 0 && goal >= snap_pos;
            if (restore) {
                /* fresh cell placement, see LS_SNAP_SET_DATA (the macro clears too) */
                const size_t restored = (size_t) LS_SNAP_SET_DATA(ctx, snap_buf.data(), snap_len);
                if (restored == 0)
                    die("commit state restore failed");
                pos = snap_pos;
            } else if (n_trim) {
                if (history.size() != (size_t) pos) die("cannot replay imported prefix");
                auto mem = llama_get_memory(ctx);
                if (!llama_memory_seq_rm(mem, 0, 0, -1)) llama_memory_clear(mem, true);
                if (drafter && mparams.load_mtp) drafter->rewind(0);
                pos = 0;
            }
            while (pos < goal) {
                // Match prefill then single-token recurrence, not a different batched reduction.
                const auto next = std::upper_bound(prompt_ends.begin(), prompt_ends.end(), (size_t) pos);
                const size_t rows = next == prompt_ends.end() ? 1 : std::min(keep, *next) - pos;
                const size_t start = keep - (goal - pos);
                llama_batch_ext_clear(batch);
                for (size_t i = 0; i < rows; i++) {
                    int idx = llama_batch_ext_add_token(batch, 0,
                            (llama_token) history[start + i]);
                    if (idx < 0) die("batch add failed");
                    llama_pos p_i = pos + (llama_pos) i;
                    llama_batch_ext_set_pos(batch, idx, &p_i);
                    if (mparams.load_mtp) llama_batch_ext_set_output_logits(batch, idx, true);
                }
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
                    die("commit replay failed");
                // accept() already selected the MTP hidden row. Only the target lost these rows.
                if (drafter && !(restore && managed_round && mparams.load_mtp))
                    drafter->observe((const int32_t *) history.data() + start, (int) rows, pos);
                pos += (llama_pos) rows;
                lsp1_progress(out); // a replay from row 0 takes as long as the prompt did
            }
            history.resize(keep);
            snap_pos = -1; /* re-base at the resolved boundary */
            trimmed = true;
        }
#endif
        if (!trimmed) {
            if (!llama_memory_seq_rm(llama_get_memory(ctx), 0,
                                     pos - (llama_pos) n_trim, -1))
                die("commit seq_rm failed");
            pos -= (llama_pos) n_trim;
#ifdef HAVE_LLAMA_STATE_SEQ
            history.resize(std::min(history.size(), (size_t) pos));
            snap_pos = -1;
#endif
        }
#ifdef HAVE_LLAMA_STATE_SEQ
        /* A trim rewrote the seq tail: checkpoints past the new pos describe
           states that no longer exist. Deeper entries stay valid — replay
           reproduces the same token prefix. */
        if (!lcp_ring.empty()) {
            lcp_ring.erase(std::remove_if(lcp_ring.begin(), lcp_ring.end(),
                [&](const LcpSnap & s) { return s.pos > pos; }), lcp_ring.end());
            lcp_bytes = 0;
            for (const auto & s : lcp_ring) lcp_bytes += s.len;
        }
#endif
        if (drafter && n_trim) drafter->rewind(pos);
    };

    std::vector<uint8_t> buf;
    std::vector<float> h_out;
    std::vector<uint32_t> vtoks;
    std::vector<uint16_t> vgaps;
    // Dense CUDA VERIFY was calibrated one KV pad block at a time; the Qwen4 ring needs its whole last batch,
    // so on Vulkan, and on a GDN ring, a managed round stops its draft at the pad block instead.
    const bool kv_blocks = bonsai || chonk_mtp || (cuda && !q4_ring) || (q4_ring && (q4_vulkan || gdn_ring));
    // A managed round may verify more proposals than one ring block holds, in chained blocks. managed_resolve()
    // counts whole blocks, so a ring that also stops at KV pad blocks verifies one block per round.
    const bool chain = q4_ring && draft_chain && !kv_blocks;
#ifdef HAVE_LLAMA_TOP2
    // The top-2 tie fallback rewinds a whole 4-row submit, one row deeper than the ring keeps.
    bool compact = verify_limit == CUDA_VERIFY_DENSE_ROWS && !q4_ring && !snap_state;
    llama_sampler * sampler = nullptr;
    auto detach = [&] {
        llama_synchronize(ctx);
        if (!llama_set_sampler(ctx, 0, nullptr)) die("detach top-k failed");
        llama_sampler_free(sampler);
        sampler = nullptr;
        compact = false;
    };
#endif
#ifdef HAVE_LLAMA_STATE_SEQ
    /* The deferred RESET's cold path: identical to the old immediate wipe.
       Used when the next record cannot prove a reusable prefix (non-prompt
       ingest, VERIFY/MANAGED/DRAFT/COMMIT/ROOT arriving while pending). */
    auto lcp_wipe = [&]() {
        auto mem = llama_get_memory(ctx);
        if (!llama_memory_seq_rm(mem, 0, 0, -1))
            llama_memory_clear(mem, true);
        pos = 0;
        hop = 0;
        if (drafter) drafter->rewind(0);
        history.clear();
        prompt_rows = 0;
        prompt_ends.clear();
        snap_pos = -1;
        lcp_ring.clear();
        lcp_bytes = 0;
    };
#else
    auto lcp_wipe = [&]() {};
#endif
    for (;;) {
        uint32_t shape[3], flags;
        if (buf.size() < lsp1_channel_capacity(in))
            buf.resize(lsp1_channel_capacity(in));
        lsp1_channel * chan_now = in;
        // cursor is resolved after consume for shape, but hop count is known now
        if (component && first && (hop % n_owned) == 0 && in_tok)
            chan_now = in_tok;
        int rc = lsp1_consume(chan_now, buf.data(), buf.size(), shape, &flags, 600.0);
        if (rc <= 0) die("consume timeout");
        pending_end |= !!(flags & LSP1_END_OF_SESSION);
        if (flags & LSP1_EXPERT_PLAN) {
            if (!expert_heat || flags != LSP1_EXPERT_PLAN || !shape[0] || shape[0] != heat.seen.size() ||
                !shape[1] || shape[1] > 4096 || shape[2] || shape[1] > buf.size() / 4 / shape[0])
                die("invalid expert plan");
            heat.slots = shape[1];
            heat.plan.resize((size_t) shape[0] * shape[1]);
            memcpy(heat.plan.data(), buf.data(), heat.plan.size() * 4);
            continue;
        }
        if (flags & (LSP1_ROOT_SNAP | LSP1_ROOT_RESTORE | LSP1_ROOT_DROP)) {
#ifdef HAVE_LLAMA_STATE_SEQ
            /* A ROOT op never continues a pending prompt's prefix reuse:
               the seq is about to be re-based (or snapshotted over), so the
               deferred wipe resolves cold now. */
            if (lcp_pending) { lcp_pending = false; lcp_wipe(); }
            auto _r0 = std::chrono::steady_clock::now();
            uint32_t status = 0;
            if (flags & LSP1_ROOT_DROP) {
                root_img.release(); root_pos = -1; root_history.clear();
                root_live = false;
                root_stats.on_drop();
            } else if (flags & LSP1_ROOT_SNAP) {
                /* Host image: no ON_DEVICE — a later COMMIT snapshot would
                   invalidate it. EXACT_KV keeps cells at their live indices +
                   head (the lease's exactness contract). */
                size_t need = llama_state_seq_get_size_ext(ctx, 0, LS_SNAP_FLAGS);
                const size_t grow_cap = ls_llama_snap_growth_cap(need, root_max_bytes);
                if (!ls_llama_root_can_admit(need, root_max_bytes) || grow_cap == 0) {
                    status = 2;
                    root_stats.on_reject_oom();
                } else {
                    /* The copy overwrites the old image, so it stops being restorable
                       here, not when the new one is complete. */
                    root_pos = -1; root_history.clear(); root_live = false;
                    size_t wr = 0;
                    bool room = root_img.reserve(need);
                    while (room) {
                        wr = llama_state_seq_get_data_ext(ctx, root_img.data.get(), root_img.cap, 0, LS_SNAP_FLAGS);
                        if (wr || root_img.cap >= grow_cap) break;
                        room = root_img.reserve(std::min(grow_cap, root_img.cap * 2 + 4096));
                    }
                    if (wr == 0) {
                        status = 2;
                        root_img.release();
                    } else {
                        root_img.len = wr;
                        root_pos = pos;
                        root_prompt_rows = prompt_rows;
                        root_history = history;
                        root_gen += 1;
                        root_live = true;
                        root_stats.on_snap(wr);
                        /* The live seq must sit exactly on the frozen image for the
                           next sibling restore to be a no-op. */
                        snap_pos = -1;
                    }
                }
            } else { /* ROOT_RESTORE */
                /* The image is immutable truth: restoring always rewrites the
                   seq onto it, whatever the live prefix did since SNAP. A
                   stale/foreign ROOT is a routing-layer (lease) concern. */
                if (root_pos < 0 || root_img.len == 0) {
                    status = 1; /* no live root */
                } else if (pos == root_pos && root_live) {
                    /* Proven still parked on the image: free no-op. */
                    root_stats.on_restore(true);
                } else {
                    /* EXACT_KV restore replays the saved indices + head, so the
                       seq resumes exactly where the live one sat. */
                    if (llama_state_seq_set_data_ext(ctx, root_img.data.get(), root_img.len, 0, LS_SNAP_FLAGS) == 0)
                        status = 4;
                    else {
                        pos = root_pos;
                        prompt_rows = root_prompt_rows;
                        history = root_history;
                        root_live = true;
                        root_stats.on_restore(false);
                        if (drafter) drafter->rewind(pos);
                        snap_pos = -1; /* a restore re-bases the COMMIT window */
                        /* Ring entries captured the pre-restore seq; the
                           restored image may differ under the same pos. */
                        lcp_ring.clear();
                        lcp_bytes = 0;
                    }
                }
            }
            // A refused SNAP leaves the seq at the root too: only the suffix follows either way.
            root_tail = (flags & LSP1_ROOT_SNAP) || ((flags & LSP1_ROOT_RESTORE) && status == 0);
            const uint32_t reply[2] = { status, (uint32_t) std::max(pos, 0) };
            const uint32_t rshape[3] = { 1, 2, 1 };
            if (!lsp1_produce(out, reply, sizeof(reply), rshape,
                              flags & ~(LSP1_ROOT_SNAP | LSP1_ROOT_RESTORE | LSP1_ROOT_DROP | LSP1_END_OF_SESSION),
                              pending_end))
                die("root reply failed");
            if (dbg)
                fprintf(stderr, "ROOT op=%u status=%u pos=%d gen=%u %.2fms\n",
                        flags & (LSP1_ROOT_SNAP | LSP1_ROOT_RESTORE | LSP1_ROOT_DROP),
                        status, (int) pos, root_gen,
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - _r0).count());
            if (pending_end) { if (resident) pending_end = false; else break; }
            continue; /* control op: emit nothing else */
#else
            const uint32_t reply[2] = { 9, 0 };
            const uint32_t rshape[3] = { 1, 2, 1 };
            if (!lsp1_produce(out, reply, sizeof(reply), rshape, 0, pending_end))
                die("root reply failed");
            if (pending_end) { if (resident) pending_end = false; else break; }
            continue;
#endif
        }
        if (flags & (LSP1_RESET | LSP1_COMMIT)) {
            auto _c0 = std::chrono::steady_clock::now();
            uint64_t nb = 1;
            for (int i = 0; i < 3; i++)
                if (shape[i]) nb *= shape[i];
            nb *= lsp1_channel_dtype_size(chan_now);
            if (nb < 4) die("commit payload < 4 bytes");
            const uint32_t n_trim = *(const uint32_t *) buf.data();
            root_live = false; /* RESET and COMMIT both move the live seq off the image */
            root_tail = false;
            // Only a whole-model worker cuts by it. One stage forwards word 0 alone, so the next has no second word.
            prompt_total = first && last ? announced_prompt_rows(flags, shape, (const uint32_t *) buf.data()) : 0;
            if ((flags & LSP1_RESET) || n_trim == UINT32_MAX) {
                /* LCP-eligible worker: RESET becomes a soft request boundary.
                   The seq, token history and checkpoint ring stay alive so the
                   next prompt ingest can restore the deepest matching prefix
                   and re-evaluate only its tail. Any non-prompt record, ROOT
                   op or failed LCP match resolves through lcp_wipe() — the
                   cold path is byte-identical to the old immediate wipe. */
                if (lcp_ok) {
                    lcp_pending = true;
#ifdef HAVE_LLAMA_STATE_SEQ
                    /* A full reset erases the causal prefix the image covered,
                       and any open COMMIT snapshot window: its bytes describe
                       the old request's state, not the next prompt's. */
                    root_img.release(); root_pos = -1; root_history.clear();
                    snap_pos = -1;
#endif
                    if (!last && !hop_mode && !lsp1_produce(out, buf.data(), 4, shape, flags, pending_end))
                        die("forward reset failed");
                    if (dbg) fprintf(stderr, "RESET deferred (lcp) pos=%d\n", (int) pos);
                    if (pending_end) { if (resident) pending_end = false; else break; }
                    continue;
                }
                auto mem = llama_get_memory(ctx);
                if (!llama_memory_seq_rm(mem, 0, 0, -1))
                    llama_memory_clear(mem, true);
                pos = 0;
                hop = 0;
                if (drafter) drafter->rewind(0);
#ifdef HAVE_LLAMA_STATE_SEQ
                history.clear();
                prompt_rows = 0;
                prompt_ends.clear();
                snap_pos = -1;
                /* A full reset erases the causal prefix the image covered. */
                root_img.release(); root_pos = -1; root_history.clear();
#endif
#ifdef HAVE_LLAMA_STATE_SEQ
                lcp_ring.clear();
                lcp_bytes = 0;
#endif
                // Every linear stage owns KV. Hop channels can form cycles.
                if (!last && !hop_mode && !lsp1_produce(out, buf.data(), 4, shape, flags, pending_end))
                    die("forward reset failed");
                if (dbg) fprintf(stderr, "RESET pos=0\n");
                if (pending_end) { if (resident) pending_end = false; else break; }
                continue;
            }
            if (lcp_pending) { lcp_pending = false; lcp_wipe(); }
            if (n_trim > (uint32_t) pos) die("commit trim underflow");
            commit_trim(n_trim);
            if (!last && !hop_mode && !lsp1_produce(out, buf.data(), 4, shape, flags, pending_end))
                die("forward commit failed");
            if (dbg) fprintf(stderr, "hop %d COMMIT trim=%u pos=%d %.2fms\n",
                             hop, n_trim, (int) pos,
                             std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - _c0).count());
            if (pending_end) { if (resident) pending_end = false; else break; }
            continue; /* control op: emit nothing */
        }
        /* Every frame past the control ops ingests or drafts tokens: the live
           seq leaves the parked image, so a later pos==root_pos is not proof. */
        root_live = false;
        /* A pending RESET followed by a seq-mutating op that cannot prove a
           prompt prefix (managed round, spec draft, verify submit) resolves
           the deferred wipe cold. Plain token ingests get the LCP path below. */
        if (lcp_pending && (flags & (LSP1_MANAGED | LSP1_DRAFT | LSP1_VERIFY))) {
            lcp_pending = false;
            lcp_wipe();
        }
        // A managed round is the VERIFY of [anchor, proposals] and its COMMIT, both run here
        // by the code the wire ops use: the reply holds target argmaxes and nothing else.
        const bool managed = flags & LSP1_MANAGED;
        std::vector<uint32_t> proposed;
        uint32_t stats[LSP1_MANAGED_STATS] = {};
        if (managed) {
            if (component || !first || !last) die("managed op requires non-component --first --last");
            uint64_t nb = lsp1_channel_dtype_size(chan_now);
            for (int i = 0; i < 3; i++)
                if (shape[i]) nb *= shape[i];
            if (nb != 8 || lsp1_channel_dtype_size(chan_now) != 4) die("bad managed payload");
            const uint32_t anchor = ((const uint32_t *) buf.data())[0];
            const uint32_t K = ((const uint32_t *) buf.data())[1];
            if (!managed_request_ok(anchor, K, n_vocab, pos, n_ctx, chonk_cache ? (chonk_mtp ? CHONK_K : 0) : 512))
                die("invalid managed token or position");
            const auto t0 = std::chrono::steady_clock::now();
            // One target submit per round, or a chain of them that stops after the first rejection
            // (scalar rows, or ring-width blocks with --draft-chain): a rejection then trims inside
            // the rows the rollback ring holds and the drafter's accept() indexes.
            int cap = (int) std::min<uint32_t>(K, verify_limit > 1 && !chain ? verify_limit - 1 : K);
            if (bonsai) cap = std::min(cap, draft_n_max);
            if (!econ_bypass && !econ.drafting()) cap = 0;   // losing or calibrating: anchor row only
            if (kv_blocks && !chain) cap = kv_block_rows(pos, cap + 1) - 1;   // one submit, so one ring block
            proposed.resize(cap);
            int n = drafter && cap ? drafter->propose((int32_t) anchor, pos, cap, (int32_t *) proposed.data()) : 0;
            n = std::clamp(n, 0, cap);
            // A proposal outside the vocabulary ends the draft before it reaches the target.
            for (int i = 0; i < n; i++)
                if (proposed[i] >= (uint32_t) n_vocab) n = i;
            proposed.resize(n);
            stats[0] = (uint32_t) n;
            stats[3] = (uint32_t) std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (buf.size() < (size_t) (n + 1) * 4) buf.resize((size_t) (n + 1) * 4);
            std::copy(proposed.begin(), proposed.end(), (uint32_t *) buf.data() + 1);
            shape[0] = 1; shape[1] = (uint32_t) n + 1; shape[2] = 0;
            flags = (flags & LSP1_WANT_PIECES) | LSP1_VERIFY | LSP1_VERIFY_PREFIX;
        }
#ifdef HAVE_LLAMA_TOP2
        // Changing sampler bindings rebuilds the CUDA scheduler. Keep it across
        // greedy prefills/resets; raw-vocab operations make a one-way transition.
        const bool raw = (flags & LSP1_DRAFT) || (!(flags & LSP1_VERIFY) && (flags & LSP1_SEND_LOGITS));
        if (sampler && raw) detach();
        if (compact && !sampler && !raw && (flags & LSP1_VERIFY)) {
            sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(sampler, llama_sampler_init_top_k(2));
            if (!llama_set_sampler(ctx, 0, sampler)) detach();
        }
#endif
        if (flags & LSP1_DRAFT) {
            /* spec-decode drafting: payload u32 {anchor, K} runs a
               K-step greedy autoregression worker-side and emits ONE u32
               record of K proposed tokens — one mailbox RTT for the whole
               draft chain instead of K serial ingests. KV keeps anchor +
               the first K-1 proposals; the driver COMMITs n_trim = K-1-j
               after j accepts. Full-model mode only. */
            if (component || !first || !last)
                die("draft op requires non-component --first --last");
            uint64_t nb = 1;
            for (int i = 0; i < 3; i++)
                if (shape[i]) nb *= shape[i];
            nb *= lsp1_channel_dtype_size(chan_now);
            // Also accept pre-separation DRAFT input bit 16 from older drivers.
            const uint32_t adaptive = LSP1_DRAFT_ADAPTIVE | (1u << 16);
            const bool pair = flags & LSP1_DRAFT_PAIR;
            if (nb != (pair ? 12u : 8u) || lsp1_channel_dtype_size(chan_now) != 4 ||
                (pair && snap_state)) die("bad draft payload");
            const uint32_t anchor = ((const uint32_t *) buf.data())[0];
            const uint32_t K = ((const uint32_t *) buf.data())[1];
            if (K == 0 || K > 512) die("bad draft K");
            const uint32_t prior = pair ? ((const uint32_t *) buf.data())[2] : 0;
            if (anchor >= (uint32_t) n_vocab || prior >= (uint32_t) n_vocab ||
                pos + (llama_pos) K + pair > n_ctx) die("invalid draft token or position");
            if (!snap_state) flags |= LSP1_DRAFT_PAIR;
#ifdef HAVE_LLAMA_STATE_SEQ
            if (snap_state && snap_pos < 0) take_snap();
#endif
            std::vector<uint32_t> toks(K);
            llama_token cur = (llama_token) anchor;
            for (uint32_t i = 0; i < K; i++) {
                llama_batch_ext_clear(batch);
                if (pair && i == 0) {
                    const int prev = llama_batch_ext_add_token(batch, 0, (llama_token) prior);
                    if (prev < 0) die("draft prefix add failed");
                    llama_pos p = pos++;
                    llama_batch_ext_set_pos(batch, prev, &p);
                    llama_batch_ext_set_output_logits(batch, prev, false);
#ifdef HAVE_LLAMA_STATE_SEQ
                    if (lcp_ok) history.push_back(prior);
#endif
                }
                int idx = llama_batch_ext_add_token(batch, 0, cur);
                if (idx < 0) die("batch add failed");
#ifdef HAVE_LLAMA_STATE_SEQ
                if ((snap_state && snap_pos >= 0) || lcp_ok)
                    history.push_back((uint32_t) cur);
#endif
                llama_pos p0 = pos;
                llama_batch_ext_set_pos(batch, idx, &p0);
                llama_batch_ext_set_output_logits(batch, idx, true);
                auto _d0 = std::chrono::steady_clock::now();
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
                    die("llama_process failed");
                if (dbg)
                    fprintf(stderr, "draft %u/%u COMPUTE %.2fms pos=%d\n",
                            i + 1, K,
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - _d0).count(),
                            (int) pos);
                pos += 1;
                auto _a0 = std::chrono::steady_clock::now();
                float * logits = llama_get_logits_ith(ctx, -1);
                auto _a1 = std::chrono::steady_clock::now();
                // Proposal-only presence penalty. Never modify the target sampler.
                if ((flags & LSP1_DRAFT_PENALTY) && cur >= 0 && cur < n_vocab) {
                    logits[cur] -= 1.0f;
                    flags |= LSP1_PENALTY_APPLIED;
                }
                const bool price = (flags & adaptive) && i + 1 < K && n_vocab > 1;
#ifdef __ARM_NEON
                const auto pick = price ? draft_pick(logits, n_vocab) : DraftPick{argmax_f32(logits, n_vocab), 0};
#else
                const auto pick = draft_pick(logits, n_vocab);
#endif
                const int32_t best = pick.id;
                if (dbg)
                    fprintf(stderr, "draft %u/%u SYNC %.2fms SCAN %.2fms\n",
                            i + 1, K,
                            std::chrono::duration<double, std::milli>(
                                _a1 - _a0).count(),
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - _a1).count());
                toks[i] = (uint32_t) best;
                cur = (llama_token) best;
                // Require 4:1 odds over the runner-up before buying another serial draft pass.
                if (price && !(pick.gap >= 1.38629436f)) {
                    toks.resize(i + 1);
                    break;
                }
            }
            flags &= ~adaptive;
            uint32_t dshape[3] = { 1, (uint32_t) toks.size(), 1 }; /* count in dim1: valid
               under channel-rank-2 and rank-3 readers */
            lsp1_channel * out_now = (component && out2) ? out2 : out;
            auto _p0 = std::chrono::steady_clock::now();
            lsp1_produce(out_now, toks.data(), toks.size() * 4, dshape,
                         flags & ~(LSP1_END_OF_SESSION | LSP1_DRAFT),
                         pending_end);
            if (dbg)
                fprintf(stderr, "draft PRODUCE %.2fms\n",
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - _p0).count());
            if (pending_end) { if (resident) pending_end = false; else break; }
            continue;
        }
        int S = (int) (shape[1] ? shape[1] : shape[0]);
        if (dbg) {
            const int n = shape[2] ? (int) shape[2] : 1;
            const float * f = (const float *) buf.data();
            double mn = f[0], mx = f[0], sum = 0;
            for (int i = 0; i < S * n; i++) {
                mn = std::min(mn, (double) f[i]); mx = std::max(mx, (double) f[i]); sum += f[i];
            }
            fprintf(stderr, "hop %d IN shape=[%u,%u,%u] min=%.4f max=%.4f mean=%.4f\n",
                    hop, shape[0], shape[1], shape[2], mn, mx, sum / (S * n));
        }

        const int cursor = component ? (hop % n_owned) : -1;
        if (component)
#ifdef HAVE_LLAMA_LS
            llama_ls_set_layer_range(ctx, lo + cursor, lo + cursor + 1);
#else
            die("component mode requires llama_ls patch");
#endif
        const bool is_tok = first && (!component || cursor == 0);
        const bool is_last = last && (!component || cursor == n_owned - 1);
        const bool verify = flags & LSP1_VERIFY;
        heat.collect = expert_heat && verify && (flags & LSP1_WANT_EXPERTS);
        if (heat.collect) {
            heat.report.assign(1, 0);
            std::fill(heat.seen.begin(), heat.seen.end(), false);
        }
        const uint32_t * ids = (const uint32_t *) buf.data();
        const float * hidden = (const float *) buf.data();
        if (S <= 0 || (size_t) S > buf.size() / 4 / (is_tok ? 1 : n_resid))
            die("invalid input row count");
        const int width = verify && verify_limit ? verify_limit : S;
        const bool prefix = verify && (flags & LSP1_VERIFY_PREFIX) && width == 1 &&
                            is_tok && is_last && !component && !hop_mode;
        /* LCP reuse: a plain token ingest after a deferred RESET keeps the
           deepest seq prefix the new prompt shares with `history` and
           evaluates only the tail. Dense KV trims with seq_rm; recurrent /
           hybrid state restores the deepest ring checkpoint at/below the
           common prefix and replays the gap through the same chunked
           prefill path a fresh ingest would use. Any mismatch falls back to
           lcp_wipe() — identical to the old immediate RESET. */
        bool lcp_tail = false;   /* ingest continues a restored prefix: chunk it */
        std::vector<uint32_t> lcp_merged; /* replay+tail ids for rs restore */
#ifdef HAVE_LLAMA_STATE_SEQ
        bool lcp_snap = false;   /* this ingest is a request prompt: ring it */
        if (lcp_pending && is_tok && !verify && !component) {
            lcp_pending = false;
            const int s_orig = S;
            size_t lcp_len = 0;
            /* history must mirror the seq exactly or prefix proof is void. */
            if (history.size() == (size_t) pos) {
                const size_t hmax = std::min(history.size(), (size_t) S);
                while (lcp_len < hmax && history[lcp_len] == ids[lcp_len]) lcp_len++;
                /* A prompt fully covered by retained history leaves zero
                   tail tokens to ingest, so no fresh logits exist for the
                   reply — keep all but the last token. */
                if (S > 0 && lcp_len >= (size_t) S) lcp_len = (size_t) S - 1;
            }
            if (lcp_dense) {
                if (lcp_len) {
                    auto mem = llama_get_memory(ctx);
                    if (!llama_memory_seq_rm(mem, 0, (llama_pos) lcp_len, -1))
                        lcp_wipe();
                    else {
                        pos = (llama_pos) lcp_len;
                        history.resize(lcp_len);
                        if (drafter) drafter->rewind(pos);
                        snap_pos = -1;
                        prompt_rows = (size_t) s_orig;
                        ids += lcp_len;
                        S -= (int) lcp_len;
                        lcp_snap = true;
                        if (dbg) fprintf(stderr, "LCP dense keep=%zu tail=%d\n", lcp_len, S);
                    }
                } else {
                    lcp_wipe();
                }
            } else {
                /* Identical tokens are not enough for recurrent state: the previous
                   request's short tail used different batch shapes. Reuse only a
                   checkpoint on the current history's matching prefill schedule. */
                const int matching = last_matching_prompt_cut(
                    prompt_ends, (int) lcp_len, (int) std::max(prompt_total, (size_t) S),
                    (int) llama_n_batch(ctx), (int) llama_n_ubatch(ctx));
                const LcpSnap * best = nullptr;
                for (const auto & s : lcp_ring)
                    if (s.pos <= matching && (!best || s.pos > best->pos) &&
                        std::binary_search(prompt_ends.begin(), prompt_ends.end(), (size_t) s.pos))
                        best = &s;
                if (!best) {
                    lcp_wipe();
                } else {
                    const llama_pos c = best->pos;
                    llama_memory_clear(llama_get_memory(ctx), true); /* fresh cell placement, see LS_SNAP_SET_DATA */
                    if (llama_state_seq_set_data(ctx, best->buf.data(), best->len, 0) == 0) {
                        lcp_wipe(); /* restore failed: cold path */
                    } else {
                        /* Replay tokens c..lcp_len (retained prefix the
                           checkpoint does not cover), then ingest the new
                           tail — one merged record keeps batching identical
                           to a fresh ingest of the whole prompt. */
                        lcp_merged.reserve((size_t) S - c);
                        lcp_merged.insert(lcp_merged.end(), history.begin() + c, history.begin() + lcp_len);
                        lcp_merged.insert(lcp_merged.end(), ids + lcp_len, ids + S);
                        history.resize(c);
                        pos = c;
                        if (drafter) drafter->rewind(pos);
                        snap_pos = -1;
                        /* Anything after the restored cut is recomputed, including
                           old tail checkpoints inside the shared token prefix. */
                        lcp_ring.erase(std::remove_if(lcp_ring.begin(), lcp_ring.end(),
                            [&](const LcpSnap & s) { return s.pos > c; }),
                            lcp_ring.end());
                        lcp_bytes = 0;
                        for (const auto & s : lcp_ring) lcp_bytes += s.len;
                        ids = lcp_merged.data();
                        S = (int) lcp_merged.size();
                        prompt_rows = (size_t) s_orig;
                        lcp_tail = true;
                        lcp_snap = true;
                        if (dbg) fprintf(stderr, "LCP rs ckpt=%d keep=%zu merged=%d\n",
                                         (int) c, lcp_len, S);
                    }
                }
            }
        } else if (lcp_pending) {
            lcp_pending = false;
            lcp_wipe();
        }
        /* Fresh prompt ingest (cold start or post-wipe): its chunk boundaries
           seed the ring for the next request. */
        if (!lcp_snap && lcp_ok && snap_state && is_tok && !verify && !component &&
            !hop_mode && pos == 0)
            lcp_snap = true;
#endif
#ifdef HAVE_LLAMA_STATE_SEQ
        if (is_tok && snap_state) {
            // A scalar prefix leaves no rejected suffix. Only a rewind needs replay.
            const bool replayable = prefix && !kv_in && history.size() == (size_t) pos &&
                                    prompt_rows && history.size() > prompt_rows;
            if ((!pos || root_tail) && !verify) prompt_rows = (size_t) pos + S;
            // Ring mode trims inside the last VERIFY without a snapshot; deeper trims replay history. On a GDN ring a
            // wire VERIFY can take two submits, so it keeps the snapshot: a deeper trim must not re-read the prompt.
            else if (snap_pos < 0 && !replayable && (!q4_ring || (gdn_ring && !managed)) && !chonk_mtp) take_snap();
        }
#endif
        if (!is_last) h_out.resize((size_t) S * n_resid);
        if (is_last) {
            vtoks.resize(verify ? S : 1);
            if (flags & LSP1_SEND_LOGITS) vgaps.resize(S);
        }
        // Changing row count resets CUDA graph warmup. The calibrated causal prefix cannot see right padding.
        // Legacy VERIFY used bit 15, which has a different meaning on DRAFT.
        const uint32_t stable = LSP1_VERIFY_STABLE | (1u << 15);
        const bool pad = verify && (flags & stable) &&
                         width == (q4_ring ? CUDA_VERIFY_ROWS : CUDA_VERIFY_DENSE_ROWS) &&
                         S < width && pos <= n_ctx - width && !snap_state &&
                         (!kv_blocks || kv_block_rows(pos, width) == width);
        if (verify) flags &= ~(stable | LSP1_VERIFY_PREFIX);
        uint32_t eog = 0;
        auto _t0 = std::chrono::steady_clock::now();
        const bool prefill = (!pos || lcp_tail || root_tail) && !verify && snap_state && first && last;
        const int prompt_end = (int) std::max(prompt_total, (size_t) pos + S) - pos;
        prompt_total = 0;
        root_tail = false;
        uint32_t last_submit = 0;
        for (int base = 0, end; base < S; base = end) {
            last_submit = (uint32_t) base;
            end = prefill ? base + prefill_rows(S - base, prompt_end - base)
                : base + (verify && kv_blocks ? kv_block_rows(pos + base, std::min(S - base, width))
                                              : std::min(S - base, width));
            llama_batch_ext_clear(batch);
            for (int i = base; i < (pad ? width : end); i++) {
                int idx;
                if (is_tok) {
                    idx = llama_batch_ext_add_token(batch, 0, (llama_token) ids[std::min(i, S - 1)]);
                } else {
                    llama_embd e = { hidden + (size_t) i * n_resid, 1, (size_t) n_resid };
                    idx = llama_batch_ext_add_embd(batch, 0, e);
                }
                if (idx < 0) die("batch add failed");
                llama_pos p_i = pos + (llama_pos) i;
                llama_batch_ext_set_pos(batch, idx, &p_i);
                // Only the final prompt row is consumed by a whole-model greedy worker.
                // drafter_probe() mirrors this rule: keep the two in step.
                llama_batch_ext_set_output_logits(batch, idx, prompt_all_rows || !first || !last || component || verify || i == S - 1);
            }
            // An all-rows-output prefill (draft-mtp) would be taken for a split-VERIFY ring submit by the
            // patched llama, which reads this flag on every decode: only real VERIFY rows get the ring.
            if (q4_ring && prompt_all_rows) ls_setenv("LS_Q4_SPLIT_VERIFY", verify ? "1" : "0");
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
                die("llama_process failed");
            bool have_pairs = false;
#ifdef HAVE_LLAMA_TOP2
            if (sampler && is_last && !(prefill && end < S)) {
                for (int i = base; i < (verify ? end : 1); ++i) {
                    if (read_top2(ctx, verify ? i - base : -1, n_vocab, vtoks[i],
                                  flags & LSP1_SEND_LOGITS ? &vgaps[i] : nullptr)) continue;
                    // Replay before publishing the hidden rows: the drafter can only consume this submit once.
                    detach();
                    if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, pos + base, -1) ||
                        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
                        die("top-k replay failed");
                    fprintf(stderr, "ls-worker-llamacpp: ambiguous top-k, using full logits\n");
                    break;
                }
                have_pairs = sampler != nullptr;
            }
#endif
#ifdef HAVE_LLAMA_STATE_SEQ
            if (lcp_snap) lcp_capture(pos + (llama_pos) end);
            if (is_tok && snap_state && (size_t) pos + end <= prompt_rows) {
                // A resume from the cache or a root replaces whatever was read past it.
                while (!prompt_ends.empty() && prompt_ends.back() > (size_t) pos + base) prompt_ends.pop_back();
                prompt_ends.push_back((size_t) pos + end);
            }
#endif
            if (drafter && is_tok) drafter->observe((const int32_t *) ids + base, end - base, pos + base);
            if (prefill && end < S) {
                lsp1_progress(out); // the door's deadline must not count a prompt still being read
                continue;
            }
            // Each submit replaces llama's output views. Gather before the next one.
            if (!is_last) {
                for (int i = base; i < end; i++) {
                    float * e = llama_get_embeddings_ith(ctx, i - base);
                    memcpy(h_out.data() + (size_t) i * n_resid, e, (size_t) n_resid * sizeof(float));
                }
            } else {
                if (!verify) {
                    // With every row output (draft-mtp) -1 is not this submit's last row: index it.
                    if (!have_pairs) vtoks[0] = argmax_f32(llama_get_logits_ith(ctx, prompt_all_rows ? end - base - 1 : -1), n_vocab);
                    continue;
                }
                for (int i = base; i < end; ++i) {
                    if (!have_pairs)
                        vtoks[i] = raw_winner(llama_get_logits_ith(ctx, i - base), n_vocab,
                                              flags & LSP1_SEND_LOGITS ? &vgaps[i] : nullptr);
                    if (!eog && llama_vocab_is_eog(vocab, vtoks[i]))
                        eog = (uint32_t)(i + 1) << LSP1_EOG_SHIFT;
                }
                // A chained verification knows the first rejection before it submits the rows behind
                // it: scalar rows, or whole ring blocks in a chained managed round. A dense VERIFY
                // split at a KV pad block is one logical submit and always runs to its last row.
                if ((prefix || (managed && chain)) && end < S)
                    for (int i = base; i < end; ++i)
                        if (vtoks[i] != ids[i + 1]) S = end;
            }
        }
#ifdef HAVE_LLAMA_STATE_SEQ
        /* lcp_ok workers mirror every ingested token id so a deferred RESET
           can prove prefix identity; snap_state workers need it for COMMIT
           replay regardless of eligibility. */
        if (is_tok && (snap_state || lcp_ok))
            history.insert(history.end(), ids, ids + S);
#endif
        if (pad) {
            if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, pos + S, -1))
                die("failed to discard VERIFY padding");
            if (!reported_stable) fprintf(stderr, "ls-worker-llamacpp: stable VERIFY %d -> %d\n", S, width);
            reported_stable = true;
        }
        if (dbg && !verify && is_last)
            fprintf(stderr, "ingest S=%d pos=%d first_tok=%d eog=%d all_rows=%d\n", S, (int) pos, (int) vtoks[0],
                    (int) llama_vocab_is_eog(vocab, vtoks[0]), (int) prompt_all_rows);
        if (!component || cursor == n_owned - 1) pos += S;
        if (dbg)
            fprintf(stderr, "hop %d COMPUTE %.2fms\n", hop,
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - _t0).count());

        if (is_last) {
            lsp1_channel * out_now = (component && out2) ? out2 : out;
            if (managed) {
                const auto t1 = std::chrono::steady_clock::now();
                const bool chained = prefix || chain;
                const auto r = managed_resolve(proposed.data(), (uint32_t) proposed.size(), vtoks.data(), (uint32_t) S,
                                               chained ? last_submit : 0, chained);
                if (!r.ok) die("managed verify left no correction row");
                if (drafter) drafter->accept((int) r.accepted);
                commit_trim(r.trim, true);
                const auto us = [](auto d) {
                    return (uint32_t) std::chrono::duration_cast<std::chrono::microseconds>(d).count();
                };
                stats[1] = r.accepted;
                stats[2] = (uint32_t) S;
                stats[4] = us(t1 - _t0);
                stats[5] = us(std::chrono::steady_clock::now() - t1);
                if (!econ_bypass) {
                    const bool was_off = econ.off;
                    econ.observe(stats[2], stats[4], stats[3], stats[5], r.emit, stats[0]);
                    if (!was_off && econ.off) {
                        fprintf(stderr,
                                "ls-worker-llamacpp: managed economics off - drafting loses over %llu rounds\n",
                                (unsigned long long) econ.rounds);
                    } else if (was_off && !econ.off) {
                        fprintf(stderr,
                                "ls-worker-llamacpp: managed economics on - probe won after %llu rounds\n",
                                (unsigned long long) econ.rounds);
                    }
                }
                send_argmax(out_now, vocab, vtoks.data(), r.emit, managed_reply_flags(flags, eog, r.emit), pending_end);
                if (!managed_send_stats(out_now, stats))
                    die("managed stats record does not fit the output channel");
            } else if (verify) {
                if (heat.collect) flags |= LSP1_HAS_EXPERTS;
                send_argmax(out_now, vocab, vtoks.data(), S, eog | flags, pending_end);
                if (flags & LSP1_SEND_LOGITS) {
                    uint32_t vshape[3] = { 1, (uint32_t) S, 1 };
                    if (!lsp1_produce(out_now, vgaps.data(), (uint64_t) S * 2, vshape, 0, false))
                        die("verify gap output exceeds channel capacity");
                }
                if (heat.collect) {
                    uint32_t dims[3] = { 1, (uint32_t) heat.report.size(), 0 };
                    if (!lsp1_produce(out_now, heat.report.data(), heat.report.size() * 4, dims, LSP1_HAS_EXPERTS, false))
                        die("expert report exceeds output capacity");
                    heat.collect = false;
                    heat.slots = 0;
                }
            } else {
                if (llama_vocab_is_eog(vocab, vtoks[0])) flags |= 1u << LSP1_EOG_SHIFT;
                send_argmax(out_now, vocab, vtoks.data(), 1, flags, pending_end);
                if (flags & LSP1_SEND_LOGITS) {
                    const float * logits = llama_get_logits_ith(ctx, -1);
                    /* ABI.md: logits records are fp16, matching worker_mlx. */
                    static std::vector<uint16_t> hbuf;
                    hbuf.resize((size_t) n_vocab);
                    for (int32_t i = 0; i < n_vocab; i++)
                        hbuf[i] = f32_to_f16(logits[i]);
                    uint32_t lshape[3] = { 1, 1, (uint32_t) n_vocab };
                    if (!lsp1_produce(out_now, hbuf.data(), (uint64_t) n_vocab * 2,
                                      lshape, 0, false))
                        die("logits output exceeds channel capacity");
                }
            }
        } else {
            if (dbg) {
                double mn = h_out[0], mx = h_out[0], sum = 0;
                for (float v : h_out) { mn = std::min(mn, (double) v); mx = std::max(mx, (double) v); sum += v; }
                fprintf(stderr, "hop %d OUT min=%.4f max=%.4f mean=%.4f\n", hop, mn, mx, sum / h_out.size());
            }
            uint32_t oshape[3] = { 1, (uint32_t) S, (uint32_t) n_resid };
            if (!lsp1_produce(out, h_out.data(), h_out.size() * 4, oshape,
                              flags & ~LSP1_END_OF_SESSION,
                              component && cursor != n_owned - 1 ? false : pending_end))
                die("hidden output exceeds channel capacity");
        }
        if (kv_out && (flags & LSP1_EXPORT_KV)) {
            // 1-handoff phase split: stream each owned layer's K/V as
            // [n_kv,S,hd] bf16 records (K then V per layer, layer order),
            // then an EOS sentinel. Mirrors worker_mlx's --chan-kv export.
            std::vector<float> kvf, vvf;
            std::vector<uint16_t> kvb;
            for (int il = lo; il < lo + n_owned; il++) {
                int32_t n_kv, n_pos, hd;
#ifdef HAVE_LLAMA_LS
                if (llama_ls_kv_shape(ctx, il, &n_kv, &n_pos, &hd) <= 0)
#else
                if (true)
#endif
                    die("kv export unsupported (memory/layout)");
                kvf.resize((size_t) n_kv * n_pos * hd);
                vvf.resize((size_t) n_kv * n_pos * hd);
                kvb.resize((size_t) n_kv * n_pos * hd);
#ifdef HAVE_LLAMA_LS
                if (llama_ls_kv_read(ctx, il, kvf.data(), vvf.data()) <= 0)
#else
                if (true)
#endif
                    die("kv read failed");
                uint32_t kshape[3] = { (uint32_t) n_kv, (uint32_t) n_pos,
                                       (uint32_t) hd };
                for (size_t e = 0; e < kvb.size(); e++)
                    kvb[e] = f32_to_bf16(kvf[e]);
                lsp1_produce(kv_out, kvb.data(), (uint64_t) kvb.size() * 2,
                             kshape, 0, false);
                for (size_t e = 0; e < kvb.size(); e++)
                    kvb[e] = f32_to_bf16(vvf[e]);
                lsp1_produce(kv_out, kvb.data(), (uint64_t) kvb.size() * 2,
                             kshape, 0, false);
            }
            uint16_t eos = 0;
            uint32_t eshape[3] = { 1, 0, 0 };
            lsp1_produce(kv_out, &eos, 2, eshape, LSP1_END_OF_SESSION, true);
            fprintf(stderr, "ls-worker-llamacpp: kv exported %d layers\n",
                    n_owned);
            if (last)
                break; // consumer role hands off to the decode stage
        }
        if (pending_end && (!component || cursor == n_owned - 1)) {
            if (resident) { pending_end = false; hop++; continue; }
            break;
        }
        hop++;
    }

    if (!report.empty()) {
        FILE * f = fopen(report.c_str(), "w");
        if (f) {
            const char * range = (ls_sup & 1) ? "true" : "false";
            const char * sub = (ls_sup & 2) ? "true" : "false";
            fprintf(f,
                "{\"engine\":\"llamacpp\",\"layers\":[%d,%d],\"pos\":%d,"
                "\"model\":{\"n_layers\":%d,\"n_embd\":%d,\"n_vocab\":%d,\"moe\":%s},"
                "\"capabilities\":{"
                "\"layer_range\":%s,"
                "\"embed\":%s,"
                "\"attn\":%s,"
                "\"mlp\":%s,"
                "\"shared_expert\":false,"
                "\"routed_experts\":false,"
                "\"lm_head\":%s,"
                "\"kv_export\":%s,"
                "\"kv_import\":%s,"
                "\"norm_tail\":false,"
                "\"hop\":%s,"
                /* Draft/verify advertise only with a managed
                 * receipt (offered/accepted + lossless parity). The shared
                 * source has none; llama.cpp row 5 re-asserts the claim from
                 * receipts/2026-12-14-rtx5060ti-qwen4-split-verify. */
                "\"draft\":false,"
                "\"verify\":false,"
                "\"commit\":true,"
                "\"sample\":true},"
                "\"kv_cache\":{\"type_k\":\"%s\",\"type_v\":\"%s\"},"
                "\"root_stats\":{\"snaps\":%llu,\"restores\":%llu,\"noop_restores\":%llu,"
                "\"drops\":%llu,\"rejected_oom\":%llu,\"bytes_peak\":%llu}}\n",
                lo, hi, (int) pos, n_layers, n_embd, n_vocab,
                model_moe ? "true" : "false",
                range, range, sub, sub, range, range, range, range,
                ls_llama_kv_type_name(kv_type_k), ls_llama_kv_type_name(kv_type_v),
                (unsigned long long) root_stats.snaps, (unsigned long long) root_stats.restores,
                (unsigned long long) root_stats.noop_restores, (unsigned long long) root_stats.drops,
                (unsigned long long) root_stats.rejected_oom, (unsigned long long) root_stats.bytes_peak
            );
            fclose(f);
        }
    }
    drafter.reset(); // The MTP context borrows the target's buffers.
    llama_batch_ext_free(batch);
    lsp1_channel_close(in);
    lsp1_channel_close(out);
    llama_free(ctx);
#ifdef HAVE_LLAMA_TOP2
    if (sampler) llama_sampler_free(sampler);
#endif
    llama_model_free(model);
    return 0;
}
