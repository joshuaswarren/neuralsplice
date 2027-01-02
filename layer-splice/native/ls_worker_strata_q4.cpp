// ls-worker-strata-q4: LayerSplice LSP1 managed-decode worker for Strata Q4Lite
// (.strata packs + PLE-Q8/Q4 engrams + in-worker DFlash2 Tree8 single-graph CUDA
// Graph speculation).
//
// Wire contract (frozen LSP1 ABI v1, layer-splice/ABI.md):
//   * Accepts token records [1,S] u32 (prefill / plain decode) -> argmax [1,1] u32
//     (and when LSP1_SEND_LOGITS is set, a trailing [1,1,V] fp16 logits record so
//     the door can sample the first token and negotiate DFlash2 rejection).
//   * Accepts LSP1_MANAGED {anchor, K} -> emits [1,emit,1] u32 (LSP1_MANAGED_DONE,
//     optional inline UTF-8 pieces via LSP1_HAS_PIECES, EOG packed at LSP1_EOG_SHIFT)
//     followed by [1,LSP1_MANAGED_STATS,1] u32 {offered, accepted, rows, draft_us,
//     verify_us, commit_us}.
//   * Reuses exact prompt prefixes across RESET and parks explicit LSP1 roots.
//   * Warms CUDA graphs and locks/pre-faults the PLE table in RAM before writing
//     --ready-file so the first served request runs warm with zero cold-paging.
//   * --capabilities prints the composable capability manifest and exits.
//
// Builds cleanly without the Strata Q4Lite SDK (protocol-only stub answering
// --capabilities); linking against libq4lite_gpu.a + libq4lite_core.a enables
// LS_STRATA_Q4_ENGINE=1.

#include "ls_q4_kv.h"
#include "ls_q4_slots.h"
#include "ls_strata_q4_loop.h"

#include <csignal>

#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>

/* SIGTERM/SIGINT are the supervisor's stop order: remember it and let the
 * serve loop (1 s poll ticks) unwind between frames — the default action
 * would kill the process mid-DMA and strand the GPU state on VFIO hosts. */
static_assert(std::atomic_bool::is_always_lock_free);
static std::atomic_bool g_stop{false};
static void on_stop_signal(int) { g_stop.store(true, std::memory_order_relaxed); }


#if defined(__has_include)
#  if __has_include("q4_engine.hpp") && __has_include("q4_dflash2_bw.hpp") && __has_include(<cuda_runtime.h>)
#    define LS_STRATA_Q4_ENGINE 1
#    include <cuda_runtime.h>
#    if defined(__linux__)
#      include <sys/sysinfo.h>
#    endif
#    include "strata/core/q4_arch_switch.hpp"
#    include "strata/core/vmm.hpp"
#    include "strata/kernels/ngram.hpp"
#    include "strata/platform/memory.hpp"
#    include "strata/q4lite/q4_file.hpp"
#    include "strata/spec/suffix_drafter.hpp"
#    include "q4_batch.hpp"
#    include "q4_bw.hpp"
#    include "q4_dflash2_bw.hpp"
#    include "q4_elastic.hpp"
#    include "q4_engine.hpp"
#    include "q4_kv_elastic.hpp"
#    include "q4_model.hpp"
#    include "q4_mtp_reserve.hpp"
#    include "q4_tier.hpp"
#  endif
#endif
#ifndef LS_STRATA_Q4_ENGINE
#  define LS_STRATA_Q4_ENGINE 0
#endif

#if LS_STRATA_Q4_ENGINE
// The real SDK declares this inside strata::q4lite; the no-SDK stub declares it
// globally. One using-declaration covers every call site in this file.
using strata::q4lite::q4_free_device_bytes;
#endif

static void die(const char * msg) {
    LS_STRATA_Q4_DIE(msg);
}

static void print_capabilities() {
#if LS_STRATA_Q4_ENGINE
    const bool eng = true;
#else
    const bool eng = false;
#endif
    printf("engine=strata\n");
    printf("abi=lsp1.1\n");
    printf("family=qwen4exp\n");
    printf("engine_bind=%s\n", eng ? "linked (q4lite)" : "none (protocol-only build)");
    printf("cap=layer_range %s\n",        eng ? "supported (monolith 0:40)" : "stub");
    printf("cap=embed %s\n",              eng ? "supported (--first)" : "stub");
    printf("cap=lm_head %s\n",            eng ? "supported (--last)" : "stub");
    printf("cap=sample %s\n",             eng ? "argmax (strictly-greater, ties keep lowest index) + SEND_LOGITS [1,1,V] fp16" : "stub");
    printf("cap=routed_experts %s\n",     eng ? "supported (VRAM-resident Compact tier)" : "stub");
    printf("cap=draft %s\n",              eng ? "supported (in-worker DFlash2 Tree8 CUDA Graph; receipt receipts/2026-12-19-rtx3090-strata-e2e-managed/receipt.json)" : "stub");
    printf("cap=verify %s\n",             eng ? "supported (DFlash2 tree verify widths 2..8)" : "stub");
    printf("cap=commit_trim %s\n",        eng ? "commit boundary + RESET only (mid-sequence trims refused)" : "stub");
    printf("cap=root %s\n",               eng ? "supported (worker-local prefix LRU)" : "stub");
    printf("cap=kv_precision %s\n",       eng ? "supported (fp16, int8)" : "stub");
    printf("cap=slots %s\n",              eng ? "supported (--slots 2..16 serve batching (no drafter); --slots/--parallel N 1..64 parity sweep)" : "stub");
    printf("cap=pieces %s\n",             "supported (inline LSP1_HAS_PIECES with --tokenizer)");
    printf("wire=tokens [1,S] u32; argmax [1,1] u32 (+[1,1,V] fp16 on SEND_LOGITS); managed [1,emit,1] u32 + stats [1,6,1] u32\n");
}

[[maybe_unused]] static std::vector<int32_t> parse_csv_ids(const char * s) {
    std::vector<int32_t> out;
    if (!s || !s[0]) return out;
    const char * p = s;
    while (*p) {
        char * e = nullptr;
        long v = std::strtol(p, &e, 10);
        if (e == p) break;
        out.push_back(static_cast<int32_t>(v));
        p = e;
        if (*p == ',') ++p;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

[[maybe_unused]] static std::string auto_find_sibling(const std::string & model_path,
                                                      const std::vector<std::string> & patterns) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path dir = fs::path(model_path).parent_path();
    if (dir.empty()) dir = ".";
    if (!fs::is_directory(dir, ec)) return "";
    std::vector<fs::path> entries;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        if (e.is_regular_file(ec)) entries.push_back(e.path());
    }
    std::sort(entries.begin(), entries.end());
    for (const auto & pat : patterns) {
        for (const auto & p : entries) {
            std::string name = p.filename().string();
            std::string lower = name;
            for (char & c : lower) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (lower.find(pat) != std::string::npos) return p.string();
        }
    }
    return "";
}

[[maybe_unused]] static void write_ready_atomic(const std::string & path) {
    if (path.empty()) return;
    const std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "w");
    if (!f) die("cannot write ready file");
    fputc('1', f);
    fclose(f);
    if (rename(tmp.c_str(), path.c_str()) != 0) die("cannot rename ready file");
}

#if LS_STRATA_Q4_ENGINE
#include "ls_q4_images.h"
#include "ls_q4_sample_window.h"

#include "ls_q4_snapshot_cuda.h"

struct Q4LiteWorkerAdapter {
    strata::q4lite::Q4Engine & eng;
    strata::q4lite::Q4Dflash2 & df2;
    strata::q4lite::Q4Dflash2Runner & df2_runner;
    const std::vector<const strata::q4lite::KvElastic *> & kv_els;
    int device = 0;
    bool use_df2;
    int tree_n;
    float eff_draft_conf;
    LsQ4SampleScratch sampling{};
    using Tier = LsQ4Tier;
    LsQ4TieredImages<LsQ4CudaImage> images;
    const char* snapshot_dir = std::getenv("LS_Q4_SNAPSHOT_DIR");

    auto transfer_snapshot() {
        return [this](LsQ4CudaImage& dst, Tier tier, const LsQ4CudaImage& src, Tier, size_t bytes) {
            return LsQ4SnapshotCopy(eng.stream()).transfer(dst, tier, src, bytes, snapshot_dir);
        };
    }

    Q4LiteWorkerAdapter(strata::q4lite::Q4Engine& e, strata::q4lite::Q4Dflash2& d,
                        strata::q4lite::Q4Dflash2Runner& r,
                        const std::vector<const strata::q4lite::KvElastic *>& kvs,
                        bool use, int tree, float conf, int dev = 0)
        : device(dev), eng(e), df2(d), df2_runner(r), kv_els(kvs), use_df2(use), tree_n(tree), eff_draft_conf(conf) {
        refresh_device_snap_budget();
        refresh_host_snap_budget();
    }

    size_t kv_unmapped_bytes() const {
        size_t total = 0;
        for (const strata::q4lite::KvElastic * kv : kv_els) {
            if (!kv) continue;
            const uint64_t full = kv->full_bytes_total();
            const uint64_t mapped = kv->mapped_bytes();
            if (full > mapped) total += static_cast<size_t>(full - mapped);
        }
        return total;
    }

    int slots() const { return eng.slots(); }
    int slot() const { return eng.slot(); }
    bool select_slot(int k) { return eng.select_slot(k); }
    int slot_pos(int k) const { return eng.slot_pos(k); }
    size_t state_bytes() const { return eng.state_bytes(); }
    double step_ms() const { return eng.last_forward_ms; }

    LsQ4GpuMem gpu_mem() const {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || total_b == 0) {
            return LsQ4GpuMem{};
        }
        LsQ4GpuMem m;
        m.valid = true;
        m.free_bytes = static_cast<uint64_t>(free_b);
        m.total_bytes = static_cast<uint64_t>(total_b);
        m.used_bytes = m.total_bytes > m.free_bytes ? (m.total_bytes - m.free_bytes) : 0;
        uint64_t ignored_total = 0;
        bool unified = false;
        (void)q4_free_device_bytes(device, &ignored_total, &unified);
        m.integrated = unified;
        return m;
    }

    bool forward(const int32_t * ids, int N, int n_logits, std::vector<float> * logits,
                 std::string & err, int * argmax_out) {
        return eng.forward(ids, N, n_logits, logits, err, argmax_out);
    }

    bool forward_batch(const int * slots_arr, const int * ids, int B,
                       std::vector<float> * logits, std::string & err, int * argmax_out) {
        if (slots_arr && B >= 1) {
            refresh_device_snap_budget();
        }
        return eng.forward_batch(slots_arr, ids, B, logits, err, argmax_out);
    }

    void refresh_device_snap_budget() {
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return;
        const size_t held = images.bytes(Tier::hot);
        const size_t avail = held > std::numeric_limits<size_t>::max() - free_bytes
                                 ? std::numeric_limits<size_t>::max()
                                 : free_bytes + held;
        images.set_limit(Tier::hot, ls_q4_device_snap_limit(avail, kv_unmapped_bytes()), transfer_snapshot());
    }

    void refresh_host_snap_budget() {
        images.set_limit(Tier::disk, snapshot_dir && *snapshot_dir ? size_t{32} << 30 : 0, transfer_snapshot());
        images.set_limit(Tier::ram, host_snap_limit(images.bytes(Tier::ram)), transfer_snapshot());
    }

    static size_t host_snap_limit(size_t held_bytes = 0) {
        size_t limit = size_t{16} << 30;
#if defined(__linux__)
        struct sysinfo si;
        if (sysinfo(&si) == 0 && si.mem_unit > 0)
            limit = static_cast<size_t>(si.freeram) * si.mem_unit / 2;
        std::ifstream meminfo("/proc/meminfo");
        limit = ls_q4_host_snap_limit(meminfo, limit, held_bytes);
#endif
        return limit;
    }

    void snapshots_set_owner(const std::array<uint8_t, 32>& id, uint64_t e) {
        images.select(id, e, transfer_snapshot());
    }
    void snapshots_clear_owner() {
        images.pause(transfer_snapshot());
    }
    bool snapshot_has_exact(const int32_t* ids, int n) const {
        return images.has_exact(ids, n);
    }
    template<class Apply>
    bool snapshot_restore(const int32_t* ids, int n, int chunk, int& reused, int& next,
                          Apply&& apply, bool* attempted) {
        return images.restore(ids, n, chunk, reused, next,
            [&](const LsQ4CudaImage& image, Tier, int count, size_t) {
                return apply(image, count);
            }, transfer_snapshot(), attempted) != Tier::miss;
    }

    int chunk_size() const { return std::max(1, eng.opt.max_tokens); }

    bool visit(const int32_t* ids, int n, const strata::q4lite::PrefixVisit& copy) {
        return eng.visit_prefix(ids, n, copy) && (!use_df2 || df2.visit_prefix(copy));
    }

    bool save_prefix(const int32_t* ids, int n, int first, bool boundary) {
        size_t bytes = 0;
        if (!visit(nullptr, n, [&](void*, size_t len) {
                if (len > std::numeric_limits<size_t>::max() - bytes) return false;
                bytes += len;
                return true;
            }) || bytes == 0) return false;
        refresh_host_snap_budget();
        refresh_device_snap_budget();
        const Tier saved = images.save(ids, n, first, boundary, bytes,
            [&](LsQ4CudaImage& image, Tier tier, size_t size) {
                if (!image.allocate(tier, size, snapshot_dir)) return false;
                LsQ4SnapshotCopy copy(eng.stream());
                size_t offset = 0;
                const bool copied = visit(nullptr, n, [&](void* live, size_t len) {
                    if (len > bytes - offset || !copy.capture(image, offset, live, len)) return false;
                    offset += len;
                    return true;
                });
                return copy.sync() && copied && offset == bytes && (!image.disk || image.disk.finish());
            }, transfer_snapshot());
        static constexpr const char* tier_names[] = {"device", "host", "disk", "miss"};
        fprintf(stderr, "ls-worker-strata-q4: snap n=%d bytes=%zu tier=%s dev_bytes=%zu host_bytes=%zu disk_bytes=%zu\n",
                n, bytes, tier_names[size_t(saved)], images.bytes(Tier::hot), images.bytes(Tier::ram),
                images.bytes(Tier::disk));
        return saved != Tier::miss;
    }

    bool restore_prefix(const int32_t* ids, int n, const LsQ4CudaImage& image) {
        const size_t bytes = image.size;
        LsQ4SnapshotCopy copy(eng.stream());
        size_t offset = 0;
        const bool copied = visit(ids, n, [&](void* live, size_t len) {
            if (len > bytes - offset || !copy.restore(live, image, offset, len)) return false;
            offset += len;
            return true;
        });
        if (image.disk) image.disk.discard_cache();
        if (!copy.sync() || !copied || offset != bytes) return false;
        reset_suffix(ids, n);
        return true;
    }

    bool restore_prefix_exact(const int32_t* ids, int n, int& first) {
        int reused = 0;
        return snapshot_restore(ids, n, 0, reused, first,
            [&](const LsQ4CudaImage& image, int count) {
                return restore_prefix(ids, count, image);
            }, nullptr);
    }

    void reset_suffix(const int32_t* ids, int n) {
        if (!use_df2) return;
        df2_runner.reset_greedy();
        df2_runner.reset_suffix(eng.stream());
        for (int i = 0; i < n; i += chunk_size())
            df2_runner.ingest_suffix_host(ids + i, std::min(chunk_size(), n - i), eng.stream());
    }

    int pos() const { return eng.pos(); }
    int vocab() const { return eng.vocab(); }
    bool has_df2() const { return use_df2; }

    void reset() {
        eng.reset();
        if (use_df2) {
            df2.reset(eng.stream());
            df2_runner.reset_suffix(eng.stream());
            df2_runner.reset_greedy();
        }
    }

    void start_greedy(int next_tok) {
        df2_runner.begin_greedy(eng, next_tok, tree_n, eff_draft_conf);
    }

    void after_prefill_reply() {
        std::string ignore_err;
        (void) df2_runner.prepare_initial_async(eng, df2, ignore_err);
    }

    bool prefill(const int32_t * ids, int S, std::vector<float> * logits, int & next_tok, std::string & err) {
        const int cur_slot = eng.slot();
        if (cur_slot >= 0 && static_cast<size_t>(cur_slot) < kv_els.size() && kv_els[static_cast<size_t>(cur_slot)] &&
            static_cast<int64_t>(eng.pos()) + S > kv_els[static_cast<size_t>(cur_slot)]->cells_mapped()) {
            refresh_host_snap_budget();
            refresh_device_snap_budget();
        }
        const int chunk = chunk_size();
        for (int off = 0; off < S; off += chunk) {
            const int nb = std::min(chunk, S - off);
            const bool last = (off + nb == S);
            if (!last) eng.hint_next(ids + off + nb, std::min(chunk, S - (off + nb)));
            if (!eng.forward(ids + off, nb, last ? 1 : 0, last ? logits : nullptr, err, last ? &next_tok : nullptr))
                return false;
            if (use_df2) {
                // Older tap projections would be overwritten before the first draft.
                if (S - off - nb < df2.kRing &&
                    !df2.ingest_taps(eng.taps_dev(), nb, eng.pos() - nb, eng.stream(), err)) return false;
                df2_runner.ingest_suffix_host(ids + off, nb, eng.stream());
            }
        }
        return true;
    }

    bool decode_plain(const int32_t * ids, int S,
                      std::vector<float> * logits, int & next_tok, std::string & err) {
        return eng.forward(ids, S, 1, logits, err, &next_tok);
    }

    bool step_sampled(int anchor, int k, const LsQ4Sampling & params, int * out, int & n, int & offered,
                      int & rows, uint32_t & draft_us, uint32_t & verify_us, std::string & err) {
        return ls_q4_sample_window(*this, anchor, k, params, out, n, offered, rows, draft_us, verify_us, err);
    }

    bool step_managed(int32_t anchor, int K, int * out_toks, int & out_n, int & out_off,
                      int & out_rows, uint32_t & draft_us, uint32_t & verify_us, std::string & err) {
        if (use_df2) {
            return df2_runner.step_greedy(eng, df2, anchor, K, out_toks, out_n, out_off,
                                          out_rows, draft_us, verify_us, err);
        }
        const auto t0 = std::chrono::steady_clock::now();
        int next_tok = 0;
        if (!eng.forward(&anchor, 1, 1, nullptr, err, &next_tok))
            return false;
        const auto t1 = std::chrono::steady_clock::now();
        out_toks[0] = next_tok;
        out_n = 1;
        out_off = 0;
        out_rows = 1;
        draft_us = 0;
        verify_us = static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
        return true;
    }
};

// --slots N > 1: the engine's batch slots behind ls_strata_q4_serve_slots.
struct Q4LiteSlotAdapter {
#ifdef Q4LITE_BATCH_EXACT_ROWS
    static constexpr int kExactRows = Q4LITE_BATCH_EXACT_ROWS;
#else
    static constexpr int kExactRows = 1;  // never served: --slots refuses this SDK
#endif
    strata::q4lite::Q4Engine & eng;

    int slots() const { return eng.slots(); }
    int slot_pos(int k) const { return eng.slot_pos(k); }

    bool select(int k, std::string & err) {
        if (eng.select_slot(k)) return true;
        err = "cannot select slot " + std::to_string(k);
        return false;
    }

    bool slot_reset(int k, std::string & err) {
        if (!select(k, err)) return false;
        eng.reset();
        return true;
    }

    // Same chunk cuts as a cold --slots 1 prompt: batch shape can change low bits.
    bool slot_prefill(int k, const int32_t * ids, int n, int & next, std::string & err) {
        if (!select(k, err)) return false;
        const int chunk = std::max(1, eng.opt.max_tokens);
        for (int off = 0; off < n; off += chunk) {
            const int nb = std::min(chunk, n - off);
            const bool last = off + nb == n;
            if (!last) eng.hint_next(ids + off + nb, std::min(chunk, n - (off + nb)));
            if (!eng.forward(ids + off, nb, last ? 1 : 0, nullptr, err, last ? &next : nullptr)) return false;
        }
        return true;
    }

    // At most kExactRows rows per engine pass: above that the packed GEMVs sum in
    // another order than lone decode and a near-tie can pick another token.
    bool slot_step(const int * slots, const int * ids, int rows, int * next, std::string & err) {
        for (int r = 0; r < rows; r += kExactRows) {
            const int n = std::min(kExactRows, rows - r);
            // A lone row takes the single-sequence decode graph of its slot.
            const bool ok = n > 1 ? eng.forward_batch(slots + r, ids + r, n, nullptr, err, next + r)
                                  : select(slots[r], err) && eng.forward(ids + r, 1, 1, nullptr, err, next + r);
            if (!ok) return false;
        }
        return true;
    }

    // Build every slot's decode graph and run every row count of a batched pass.
    bool warm(const int * prompt, int n, std::string & err) {
        std::vector<int> ids, rows, cur(static_cast<size_t>(slots()), -1);
        for (int k = 0; k < slots(); ++k) {
            if (!slot_reset(k, err) || !slot_prefill(k, prompt, n, cur[static_cast<size_t>(k)], err)) return false;
            rows.push_back(k);
            for (int r = 0; r < 3; ++r) {
                const int tok = cur[static_cast<size_t>(k)];
                if (!slot_step(&k, &tok, 1, &cur[static_cast<size_t>(k)], err)) return false;
            }
        }
        for (int b = 2; b <= std::min(slots(), kExactRows); ++b)
            for (int r = 0; r < 3; ++r) {
                ids = cur;
                if (!slot_step(rows.data(), ids.data(), b, cur.data(), err)) return false;
            }
        for (int k = slots() - 1; k >= 0; --k)
            if (!slot_reset(k, err)) return false;
        return true;
    }
};

static bool parse_opts_and_run(int argc, char ** argv) {
    using namespace strata::q4lite;

    std::string model_path, ple_path, draft_path, tok_path;
    std::string session, chan_in, chan_out, ready_file, report_path;
    std::string ple_io = "ram";
    std::string eog_csv = "248044,248046";
    int device = 0;
    int max_ctx = -1;
    int max_tokens = 0;
    int slots = 1;
    int tree_n = 8;
    float draft_conf = -1.0f;
    int kv_format = LS_Q4_KV_FP16;
    uint64_t vram_reserve_mb = 4000;
    bool vram_reserve_set = false;
    bool no_draft = false;
    bool no_warmup = false;
    bool slots_parity_test = false;
    bool lockstep_ttft = false;
    bool allow_draft = false;
    std::string prompts_path;
    std::vector<int> active_concurrencies;
    int gen_tokens = 64;
    LsQ4SlotFault fault = LsQ4SlotFault::None;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * k) -> const char * {
            if (i + 1 >= argc) die(k);
            return argv[++i];
        };
        if      (a == "--capabilities") { print_capabilities(); return true; }
        else if (a == "--model") model_path = need("--model");
        else if (a == "--ple-gguf") ple_path = need("--ple-gguf");
        else if (a == "--draft-model" || a == "--dflash2") draft_path = need("--draft-model");
        else if (a == "--no-draft") no_draft = true;
        else if (a == "--no-warmup") no_warmup = true;
        else if (a == "--tokenizer") tok_path = need("--tokenizer");
        else if (a == "--session") session = need("--session");
        else if (a == "--chan-in") chan_in = need("--chan-in");
        else if (a == "--chan-out") chan_out = need("--chan-out");
        else if (a == "--ready-file") ready_file = need("--ready-file");
        else if (a == "--report") report_path = need("--report");
        else if (a == "--layers" || a == "--parts") { (void)need(a.c_str()); }
        else if (a == "--first" || a == "--last") { /* monolith whole-model */ }
        else if (a == "--gpu" || a == "--device") device = std::atoi(need(a.c_str()));
        else if (a == "--max-ctx" || a == "--max-context" || a == "--n-ctx") max_ctx = std::atoi(need(a.c_str()));
        else if (a == "--max-tokens") max_tokens = std::atoi(need("--max-tokens"));
        else if (a == "--slots" || a == "--parallel") {
            if (!ls_q4_parse_slots(need(a.c_str()), slots)) die("--slots/--parallel must be 1..64");
        }
        else if (a == "--slots-parity-test") slots_parity_test = true;
        else if (a == "--lockstep-ttft") lockstep_ttft = true;
        else if (a == "--allow-draft") allow_draft = true;
        else if (a == "--concurrency") {
            if (!ls_q4_parse_concurrencies(need("--concurrency"), active_concurrencies))
                die("--concurrency must be comma-separated integers in 1..64 (e.g. 1,2,4,8)");
        }
        else if (a == "--prompts-file") prompts_path = need("--prompts-file");
        else if (a == "--gen") gen_tokens = std::atoi(need("--gen"));
        else if (a == "--fault-inject") {
            if (!ls_q4_parse_slot_fault(need("--fault-inject"), fault))
                die("--fault-inject must be none|swap-slots|alias-slot0|corrupt-neighbor-pos");
        }
        else if (a == "--tree") tree_n = std::max(2, std::min(16, std::atoi(need("--tree"))));
        else if (a == "--draft-conf") draft_conf = static_cast<float>(std::atof(need("--draft-conf")));
        else if (a == "--vram-reserve" || a == "--vram-reserve-mib") {
            vram_reserve_mb = static_cast<uint64_t>(std::atoll(need(a.c_str())));
            vram_reserve_set = true;
        }
        else if (a == "--ple-io") ple_io = need("--ple-io");
        else if (a == "--eog") eog_csv = need("--eog");
        else if (a == "--kv-int8") kv_format = LS_Q4_KV_INT8;
        else if (a == "--kv" || a == "--kv-cache") {
            if (!ls_q4_parse_kv_format(need(a.c_str()), kv_format))
                die("--kv must be fp16 or int8");
        }
        else if (a == "--cache-type-k" || a == "--cache-type-v") {
            int parsed = LS_Q4_KV_FP16;
            if (!ls_q4_parse_kv_format(need(a.c_str()), parsed))
                die("--cache-type-k/--cache-type-v on strata-q4 must be fp16/f16 or int8/q8_0");
            kv_format = parsed;
        }
        else if (a == "--draft-spec") {
            std::string ds = need("--draft-spec");
            if (ds == "off" || ds == "none") no_draft = true;
        }
        else {
            fprintf(stderr, "ls-worker-strata-q4: ignoring unknown arg %s\n", a.c_str());
        }
    }

    if (slots_parity_test) {
        if (!allow_draft || slots > 1) no_draft = true;
        if (model_path.empty())
            die("usage: ls-worker-strata-q4 --slots-parity-test --slots N --model PACK.strata --prompts-file F [--concurrency 1,2,4,8] [--lockstep-ttft] [--allow-draft] [--ple-gguf PLE] [--gen G] [--max-ctx C] [--kv fp16|int8] [--fault-inject none|swap-slots|alias-slot0|corrupt-neighbor-pos] [--report R.json]");
        if (prompts_path.empty()) die("--slots-parity-test requires --prompts-file");
        if (gen_tokens < 2) die("--gen must be >= 2");
        if (active_concurrencies.empty()) {
            active_concurrencies = {1, 2, 4, 8};
        }
        if (slots <= 0) slots = 1;
        for (int c : active_concurrencies) {
            if (c > slots) slots = c;
        }
    } else if (model_path.empty() || session.empty() || chan_in.empty() || chan_out.empty()) {
        die("usage: ls-worker-strata-q4 --model PACK.strata --session S --chan-in IN --chan-out OUT [--slots N|--parallel N] [--ple-gguf PLE] [--draft-model DF2] [--tokenizer TOK.json] [--no-draft] [--ready-file F]");
    }
    if (slots > 1 && !slots_parity_test && slots > LS_Q4_MAX_SLOTS)
        die("--slots serve batching supports 2..16 (the parity sweep allows up to 64)");
#ifndef Q4LITE_BATCH_EXACT_ROWS
    if (slots > 1)
        die("--slots needs an SDK built with strata-q4-batch-exact.patch: batched rows are not bit-exact without it");
#endif

    max_ctx = ls_q4_effective_max_ctx(max_ctx, slots, kv_format);

    // Auto-discover sibling PLE and DFlash2 assets when not explicitly supplied.
    if (ple_path.empty()) {
        if (const char * ep = std::getenv("LS_STRATA_PLE_GGUF"); ep && ep[0]) ple_path = ep;
        else ple_path = auto_find_sibling(model_path, {"ple-q8_0.gguf", "ple-q8.gguf", "ple-q4.gguf", "ple"});
    }
    if (!no_draft && draft_path.empty()) {
        if (const char * ed = std::getenv("LS_STRATA_Q4_DRAFT"); ed && ed[0]) draft_path = ed;
        else draft_path = auto_find_sibling(model_path, {"dflash2-q8", "dflash2_q8", "dflash2"});
    }
    if (tok_path.empty()) {
        if (const char * et = std::getenv("LS_STRATA_TOKENIZER"); et && et[0]) tok_path = et;
        else tok_path = auto_find_sibling(model_path, {"tokenizer.json"});
    }

    PieceTable pt;
    if (!slots_parity_test && !tok_path.empty()) {
        if (pt.load_tokenizer_json(tok_path)) {
            fprintf(stderr, "ls-worker-strata-q4: loaded %zu inline pieces from %s\n",
                    pt.pieces.size(), tok_path.c_str());
        } else {
            fprintf(stderr, "ls-worker-strata-q4: warning: failed to load tokenizer %s\n", tok_path.c_str());
        }
    }

    const std::vector<int32_t> eog_ids = parse_csv_ids(eog_csv.c_str());

    // Query the device profile before selecting the RTX 3090 defaults.
    if (cudaSetDevice(device) != cudaSuccess) die("cudaSetDevice failed");
    const auto & bwp = bw::device_profile(device);
    if (!max_tokens) max_tokens = bwp.sku == bw::BwSku::Rtx3090Class ? 4096 : 1024;
    // Select only the matching three-product TF32 scorer, not the other NV8211 paths.
    if (bwp.enabled && bwp.exact && bwp.sku == bw::BwSku::Rtx3090Class &&
        !std::getenv("STRATA_NV8211") && !std::getenv("STRATA_SM86_PERF"))
        setenv("STRATA_SELECT_TC_V2", "1", 0);
    strata::spec::SuffixDrafter::set_v2_default(bwp.enabled);

    std::string err;
    Q4File f;
    if (!f.open(model_path, err)) die(("open model: " + err).c_str());

    uint64_t total0 = 0;
    bool integrated = false;
    const uint64_t baseline_free_bytes = q4_free_device_bytes(device, &total0, &integrated);
    const uint64_t baseline_used_bytes =
        (total0 > baseline_free_bytes) ? (total0 - baseline_free_bytes) : 0;

    const bool want_df2 = !no_draft && !draft_path.empty() && (slots == 1) &&
                          (!slots_parity_test || (allow_draft && active_concurrencies.size() == 1 && active_concurrencies[0] == 1));
    if (slots > 1 && !slots_parity_test) {
        no_draft = true;
        fprintf(stderr, "ls-worker-strata-q4: slots=%d using batched decode path (DFlash2 drafter disabled)\n", slots);
    }
    if (!vram_reserve_set) {
        vram_reserve_mb = want_df2 ? 4000 : 2048;
    }
    const int el_mode = (!integrated && strata::core::vmm_available()) ? 1 : 0;

    GpuModel model;
    LoadOptions lo;
    lo.device = device;
    lo.load_experts = false;
    lo.embed_on_host = false;
    if (!model.load(f, lo, err)) die(("model load: " + err).c_str());

    // Open PLE table initially (will upgrade to locked/faulted RAM after experts load)
    strata::kernels::PleTable ple;
    bool has_ple = !ple_path.empty();
    if (has_ple) {
        strata::kernels::PleIoOptions pio;
        if (!ple.open(ple_path, err, pio)) die(("ple open: " + err).c_str());
    }

    std::error_code fs_ec;
    const auto raw_file_bytes = std::filesystem::file_size(model_path, fs_ec);
    const uint64_t model_file_bytes = fs_ec ? 0 : static_cast<uint64_t>(raw_file_bytes);
    EngineOptions eo;
    eo.max_tokens = max_tokens;
    eo.max_ctx = max_ctx;
    eo.kv_format = kv_format;
    eo.device = device;
    eo.warm_df2_windows = want_df2;
    eo.logits_rows = ls_q4_effective_logits_rows(16, slots);
    eo.slots = slots;
    if (el_mode && slots > 1) eo.kv_init_cells = std::min(max_ctx, 1024);
    KvElastic kv_el;
    std::vector<std::unique_ptr<KvElastic>> kv_el_more;
    std::vector<const KvElastic *> kv_el_all;
    if (el_mode) {
        eo.kv_elastic = &kv_el;
        kv_el_all.push_back(&kv_el);
        if (slots > 1) {
            kv_el_more.reserve(static_cast<size_t>(slots - 1));
            for (int k = 1; k < slots; ++k) {
                kv_el_more.emplace_back(new KvElastic());
                eo.kv_elastic_more.push_back(kv_el_more.back().get());
                kv_el_all.push_back(kv_el_more.back().get());
            }
        }
    }

    Q4Engine eng;
    if (!eng.init(model, eo, has_ple ? &ple : nullptr, err)) die(("engine init: " + err).c_str());
    if (eng.slots() != slots) die("engine did not allocate the requested slots");
    fprintf(stderr, "ls-worker-strata-q4: slots=%d max_ctx=%d kv_format=%s state_arena=%.2f MiB\n",
            eng.slots(), max_ctx, ls_q4_kv_format_name(kv_format),
            eng.state_bytes() / 1048576.0);

    ElasticExperts el_experts;
    if (el_mode == 1) {
        uint64_t kv_full_total = 0;
        uint64_t kv_mapped_total = 0;
        for (const KvElastic * kv : kv_el_all) {
            kv_full_total += kv->full_bytes_total();
            kv_mapped_total += kv->mapped_bytes();
        }
        ElasticOptions eopt;
        eopt.floor_bytes = vram_reserve_mb * (1ull << 20);
        eopt.path = model_path;
        eopt.swaps_per_round = 0;
        eopt.kv_reserve_bytes = ls_q4_kv_elastic_reserve_bytes(kv_full_total, kv_mapped_total);
        fprintf(stderr, "ls-worker-strata-q4: kv_format=%s elastic_kv_full=%.2f GiB reserve=%.2f GiB slots=%d\n",
                ls_q4_kv_format_name(kv_format),
                kv_full_total / 1073741824.0,
                eopt.kv_reserve_bytes / 1073741824.0, slots);
        const uint64_t phys = strata::platform::total_physical_memory();
        eopt.ram_budget_bytes = phys > (10ull << 30) ? phys - (10ull << 30) : 0;
        if (!el_experts.init(f, model, eopt, err)) die(("elastic experts: " + err).c_str());
        kv_el.set_source(&el_experts);
        for (std::unique_ptr<KvElastic> & kv_extra : kv_el_more) kv_extra->set_source(&el_experts);
        if (!model.build_packed_s8(eopt.floor_bytes, err)) die(("pack s8: " + err).c_str());
        if (!model.build_bw_vhead(eopt.floor_bytes, err)) die(("bw vhead: " + err).c_str());
    } else {
        const uint64_t freeb = q4_free_device_bytes(device);
        const uint64_t reserve = vram_reserve_mb * (1ull << 20);
        ExpertPlan plan;
        plan.vram_budget = freeb > reserve ? freeb - reserve : 0;
        if (!model.load_experts(f, plan, err)) die(("load experts: " + err).c_str());
        if (!model.build_packed_s8(reserve, err)) die(("pack s8: " + err).c_str());
        if (!model.build_bw_vhead(reserve, err)) die(("bw vhead: " + err).c_str());
    }

    fprintf(stderr, "ls-worker-strata-q4: experts %d VRAM (%.2f GiB), %d host (%.2f GiB), bw=%d exact=%d\n",
            model.experts_vram, model.expert_vram_bytes / 1073741824.0,
            model.experts_host, model.expert_host_bytes / 1073741824.0,
            bwp.enabled ? 1 : 0, bwp.exact ? 1 : 0);

    // Upgrade PLE table to pre-faulted, RAM-locked mapping (zero cold-paging illusion!)
    if (has_ple && ple_io != "direct") {
        const uint64_t need = ple.table_bytes();
        strata::kernels::PleIoOptions rio;
        rio.mode = strata::kernels::PleIo::Mmap;
        rio.lock = (ple_io != "mmap");
        ple.close();
        std::string perr;
        if (ple.open(ple_path, perr, rio)) {
            fprintf(stderr, "ls-worker-strata-q4: PLE table %s in RAM (%.2f GiB)\n",
                    ple.locked() ? "locked+faulted" : "mapped+faulted", need / 1073741824.0);
        } else {
            fprintf(stderr, "ls-worker-strata-q4: PLE RAM lock fallback (%s), trying mmap\n", perr.c_str());
            ple.close();
            rio.lock = false;
            if (!ple.open(ple_path, perr, rio)) {
                strata::kernels::PleIoOptions dio;
                if (!ple.open(ple_path, err, dio)) die(("ple reopen: " + err).c_str());
            }
        }
    }

    Q4Dflash2 df2;
    Q4Dflash2Runner df2_runner;
    bool use_df2 = want_df2;
    const float dflt_conf = (bwp.sku == bw::BwSku::Rtx3090Class && tree_n <= 8) ? 0.95f : 0.35f;
    const float eff_draft_conf = (draft_conf >= 0.0f) ? draft_conf : dflt_conf;
    if (use_df2) {
        if (!df2.load(draft_path, device, err)) die(("dflash2 load: " + err).c_str());
        if (!df2.init(model, eng.stream(), err)) die(("dflash2 init: " + err).c_str());
        if (!df2_runner.init(eng, df2, err)) die(("dflash2 runner init: " + err).c_str());
        fprintf(stderr, "ls-worker-strata-q4: %s (tree_n=%d, draft_conf=%.2f, win7=%d, win8=%d)\n",
                df2.report().c_str(), tree_n, eff_draft_conf,
                eng.window_ok(7) ? 1 : 0, eng.window_ok(8) ? 1 : 0);
    } else {
        fprintf(stderr, "ls-worker-strata-q4: plain decode mode (no drafter)\n");
    }

    // Warm CUDA Graphs (N=1 plain and N=tree_n DFlash2) BEFORE signalling ready!
    if (!no_warmup) {
        const int warm_prompt[8] = {248045, 8678, 198, 24342, 286, 4879, 369, 716};
        if (use_df2) {
            int first_tok = 0;
            double pf_ms = 0.0;
            if (!df2_runner.prefill(eng, df2, warm_prompt, 8, first_tok, pf_ms, err))
                die(("warmup prefill: " + err).c_str());
            df2_runner.begin_greedy(eng, first_tok, tree_n, eff_draft_conf);
            int cur = first_tok;
            for (int r = 0; r < 3; ++r) {
                int out_t[16] = {};
                int out_n = 0, out_off = 0, out_rows = 0;
                uint32_t du = 0, vu = 0;
                if (!df2_runner.step_greedy(eng, df2, cur, tree_n - 1, out_t, out_n, out_off, out_rows, du, vu, err))
                    die(("warmup df2 step: " + err).c_str());
                cur = out_t[out_n - 1];
            }
            for (int r = 0; r < 3; ++r) {
                int out_t[16] = {};
                int out_n = 0, out_off = 0, out_rows = 0;
                uint32_t du = 0, vu = 0;
                if (!df2_runner.step_greedy(eng, df2, cur, 0, out_t, out_n, out_off, out_rows, du, vu, err))
                    die(("warmup plain step: " + err).c_str());
                cur = out_t[0];
            }
            eng.reset();
            df2.reset(eng.stream());
            df2_runner.reset_suffix(eng.stream());
            df2_runner.reset_greedy();
            cudaStreamSynchronize(eng.stream());
        } else if (!slots_parity_test && slots > 1) {
            if (!Q4LiteSlotAdapter{ eng }.warm(warm_prompt, 8, err))
                die(("warmup slots: " + err).c_str());
            cudaStreamSynchronize(eng.stream());
        } else {
            eng.select_slot(0);
            eng.reset();
            int tok = 0;
            if (!eng.forward(warm_prompt, 8, 1, nullptr, err, &tok))
                die(("warmup plain prefill: " + err).c_str());
            for (int r = 0; r < 3; ++r) {
                if (!eng.forward(&tok, 1, 1, nullptr, err, &tok))
                    die(("warmup plain decode: " + err).c_str());
            }
            eng.reset();
            if (slots > 1) {
                std::vector<int> warm_slots(static_cast<size_t>(slots));
                std::vector<int> warm_toks(static_cast<size_t>(slots), tok);
                std::vector<int> warm_nxt(static_cast<size_t>(slots), 0);
                for (int k = 0; k < slots; ++k) {
                    warm_slots[static_cast<size_t>(k)] = k;
                    if (k > 0) {
                        eng.select_slot(k);
                        eng.reset();
                        if (!eng.forward(warm_prompt, 8, 1, nullptr, err, &warm_toks[static_cast<size_t>(k)]))
                            die(("warmup slot prefill: " + err).c_str());
                    }
                }
                eng.select_slot(0);
                for (int r = 0; r < 2; ++r) {
                    if (!eng.forward_batch(warm_slots.data(), warm_toks.data(), slots, nullptr, err, warm_nxt.data()))
                        die(("warmup batch decode: " + err).c_str());
                    warm_toks = warm_nxt;
                }
                for (int k = 0; k < slots; ++k) {
                    eng.select_slot(k);
                    eng.reset();
                }
                eng.select_slot(0);
            }
            cudaStreamSynchronize(eng.stream());
        }
        fprintf(stderr, "ls-worker-strata-q4: CUDA graphs + warm PLE ready\n");
    }

    if (slots_parity_test) {
        std::ifstream pf(prompts_path);
        if (!pf) die("cannot open --prompts-file");
        std::vector<std::vector<int32_t>> prompts;
        std::string line;
        while (std::getline(pf, line)) {
            std::vector<int32_t> row;
            const char * p = line.c_str();
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\r') ++p;
                if (!*p) break;
                char * end = nullptr;
                const long id = std::strtol(p, &end, 10);
                if (end == p) break;
                row.push_back(static_cast<int32_t>(id));
                p = end;
            }
            if (!row.empty()) prompts.push_back(std::move(row));
        }
        const uint64_t model_resident = model_file_bytes +
                                        static_cast<uint64_t>(model.expert_vram_bytes) +
                                        static_cast<uint64_t>(eng.state_bytes());
        LsQ4SelftestOpts st_opts;
        st_opts.fault = fault;
        st_opts.report_json = report_path.empty() ? nullptr : report_path.c_str();
        st_opts.active_concurrencies = active_concurrencies;
        st_opts.lockstep_ttft = lockstep_ttft;
        st_opts.baseline_used_bytes = baseline_used_bytes;
        st_opts.model_resident_bytes = model_resident;
        Q4LiteWorkerAdapter parity_adapter{ eng, df2, df2_runner, kv_el_all, want_df2, tree_n, eff_draft_conf, device };
        const int rc = ls_q4_run_slots_parity_selftest_ex(
            parity_adapter, prompts, gen_tokens, kv_format, st_opts, nullptr);
        cudaDeviceSynchronize();
        if (has_ple) ple.close();
        return rc == 0;
    }

    // Attach LSP1 channels created by splice-core
    char in_path[LSP1_PATH_MAX], out_path[LSP1_PATH_MAX];
    lsp1_channel_path(in_path, session.c_str(), chan_in.c_str());
    lsp1_channel_path(out_path, session.c_str(), chan_out.c_str());
    lsp1_channel * in = lsp1_channel_open(in_path, false, 60.0);
    if (!in) die("cannot open chan-in");
    lsp1_channel * out = lsp1_channel_open(out_path, false, 60.0);
    if (!out) die("cannot open chan-out");

    write_ready_atomic(ready_file);
    fprintf(stderr, "ls-worker-strata-q4: serving session=%s in=%s out=%s\n",
            session.c_str(), chan_in.c_str(), chan_out.c_str());

    LsStrataQ4Stats st;
    if (slots > 1) {
        Q4LiteSlotAdapter slot_adapter{ eng };
        st = ls_strata_q4_serve_slots(slot_adapter, in, out, eog_ids, &g_stop);
    } else {
        Q4LiteWorkerAdapter adapter{ eng, df2, df2_runner, kv_el_all, use_df2, tree_n, eff_draft_conf, device };
        st = ls_strata_q4_serve(adapter, in, out, pt, eog_ids, &g_stop);
    }

    if (!report_path.empty()) {
        FILE * rf = fopen(report_path.c_str(), "w");
        if (rf) {
            fprintf(rf, "{\"engine\":\"strata-q4\",\"kv_format\":\"%s\",\"slots\":%d,\"requests\":%llu,\"rounds\":%llu,\"offered\":%llu,\"accepted\":%llu}\n",
                    ls_q4_kv_format_name(kv_format), eng.slots(),
                    (unsigned long long) st.total_reqs, (unsigned long long) st.total_rounds,
                    (unsigned long long) st.total_offered, (unsigned long long) st.total_accepted);
            fclose(rf);
        }
    }
    lsp1_channel_close(in);
    lsp1_channel_close(out);
    cudaDeviceSynchronize();
    if (has_ple) ple.close();
    return true;
}
#endif

int main(int argc, char ** argv) {
    {
        struct sigaction sa;
        std::memset(&sa, 0, sizeof(sa));
        sa.sa_handler = on_stop_signal;
        sigaction(SIGTERM, &sa, nullptr);
        sigaction(SIGINT, &sa, nullptr);
    }
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--capabilities") == 0) {
            print_capabilities();
            return 0;
        }
    }
#if LS_STRATA_Q4_ENGINE
    const bool ok = parse_opts_and_run(argc, argv);
    // Release the device only after the engine and its CUDA buffers leave scope.
    cudaDeviceReset();
    return ok ? 0 : 1;
#else
    die("built without Strata Q4Lite SDK (set STRATA_SRC and STRATA_Q4_BUILD)");
    return 1;
#endif
}
