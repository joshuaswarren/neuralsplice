// test_q4_slots: ls-worker-strata-q4's two serve loops over a fake engine, with
// the real worker's command line. tests/bench_strata_q4_slots.py drives it.
//
// The next token is a hash of everything in the slot's KV, so a row that ever
// ran on another slot's state answers differently from then on.
#include "ls_q4_kv.h"
#include "ls_q4_tiered_images.h"
#include "ls_strata_q4_loop.h"
#include "ls_q4_slots.h"

#include <limits>

struct FakeEngine {
    std::vector<std::vector<int32_t>> kv;
    explicit FakeEngine(int slots) : kv(static_cast<size_t>(slots)) {}

    int push(int slot, const int32_t * ids, int n) {
        auto & h = kv[static_cast<size_t>(slot)];
        h.insert(h.end(), ids, ids + n);
        uint64_t x = 1469598103934665603ull;
        for (int32_t id : h) x = (x ^ static_cast<uint32_t>(id)) * 1099511628211ull;
        return static_cast<int>((x >> 20) % 50000);
    }

    // --slots N
    int slots() const { return static_cast<int>(kv.size()); }
    int slot_pos(int k) const { return static_cast<int>(kv[static_cast<size_t>(k)].size()); }
    bool slot_reset(int k, std::string &) { kv[static_cast<size_t>(k)].clear(); return true; }
    bool slot_prefill(int k, const int32_t * ids, int n, int & next, std::string &) {
        next = push(k, ids, n);
        return true;
    }
    bool slot_step(const int * rows, const int * ids, int n, int * next, std::string &) {
        for (int r = 0; r < n; ++r) next[r] = push(rows[r], ids + r, 1);
        return true;
    }

    // --slots 1: what ls_strata_q4_serve asks of an engine without a drafter
    int chunk_size() const { return 4; }
    int pos() const { return slot_pos(0); }
    int vocab() const { return 50000; }
    bool has_df2() const { return false; }
    void reset() { kv[0].clear(); }
    void snapshots_set_owner(const std::array<uint8_t, 32> &, uint64_t) {}
    void snapshots_clear_owner() {}
    bool snapshot_has_exact(const int32_t *, int) const { return false; }
    template <class Apply>
    bool snapshot_restore(const int32_t *, int, int, int &, int &, Apply &&, bool *) { return false; }
    bool save_prefix(const int32_t *, int, int, bool) { return false; }
    bool restore_prefix(const int32_t *, int, int) { return false; }
    bool restore_prefix_exact(const int32_t *, int, int &) { return false; }
    void reset_suffix(const int32_t *, int) {}
    void start_greedy(int) {}
    void after_prefill_reply() {}
    bool prefill(const int32_t * ids, int n, std::vector<float> *, int & next, std::string &) {
        next = push(0, ids, n);
        return true;
    }
    bool decode_plain(const int32_t * ids, int n, std::vector<float> *, int & next, std::string &) {
        next = push(0, ids, n);
        return true;
    }
    bool step_managed(int32_t, int, int *, int &, int &, int &, uint32_t &, uint32_t &, std::string & err) {
        err = "fake engine has no drafter";
        return false;
    }
    bool step_sampled(int, int, const LsQ4Sampling &, int *, int &, int &, int &, uint32_t &, uint32_t &,
                      std::string & err) {
        err = "fake engine has no drafter";
        return false;
    }
};

int main(int argc, char ** argv) {
    std::string session, chan_in, chan_out, ready;
    int slots = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&]() -> const char * {
            if (i + 1 >= argc) std::exit(2);
            return argv[++i];
        };
        if (a == "--session") session = need();
        else if (a == "--chan-in") chan_in = need();
        else if (a == "--chan-out") chan_out = need();
        else if (a == "--ready-file") ready = need();
        else if (a == "--slots") {
            if (!ls_q4_parse_slots(need(), slots)) return 2;
        }
    }
    if (session.empty()) return 2;
    char path[LSP1_PATH_MAX];
    lsp1_channel * in = lsp1_channel_open(lsp1_channel_path(path, session.c_str(), chan_in.c_str()), false, 10.0);
    lsp1_channel * out = lsp1_channel_open(lsp1_channel_path(path, session.c_str(), chan_out.c_str()), false, 10.0);
    if (!in || !out) return 2;
    if (FILE * f = fopen(ready.c_str(), "w")) fclose(f);

    FakeEngine eng(slots);
    const std::vector<int32_t> eog = { 248044, 248046 };
    if (slots > 1) ls_strata_q4_serve_slots(eng, in, out, eog);
    else ls_strata_q4_serve(eng, in, out, PieceTable{}, eog);
    lsp1_channel_close(in);
    lsp1_channel_close(out);
    return 0;
}
