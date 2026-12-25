// Real LsSpecDrafter+managed resolution with a CPU-only llama.cpp API double.
#define HAVE_LLAMA_COMMON
#include "ls_managed.h"
#include <cassert>
#include <string_view>

static LsSpecDrafter drafter(llama_context & target) {
    return LsSpecDrafter(nullptr, &target, "draft-dflash2", "fixture.gguf", 4, 0, nullptr);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    const std::string_view scenario(argv[1]);
    llama_context target;
    if (scenario == "load" || scenario == "no-trim" || scenario == "init") {
        dflash.load = scenario != "load";
        dflash.partial_trim = scenario != "no-trim";
        dflash.init_ok = scenario != "init";
        try {
            auto d = drafter(target);
            assert(false && "invalid drafter was admitted");
        } catch (const std::runtime_error & error) {
            const std::string_view reason = error.what();
            if (scenario == "load") assert(reason == "draft model load failed");
            if (scenario == "no-trim") assert(reason == "draft context cannot trim positions");
            if (scenario == "init") assert(reason == "no speculative implementation matches --draft-spec");
        }
        return 0;
    }

    auto d = drafter(target);
    const int32_t prompt[]{1, 2};
    int32_t out[]{-1, -1};
    d.observe(prompt, 2, 0);
    if (scenario == "draft-trim") {
        dflash.trim_ok = false;
        assert(d.propose(3, 2, 2, out) == 0 && out[0] == -1);
        d.accept(0);
        assert(dflash.accepts.empty());
    } else if (scenario == "overwrite-trim") {
        dflash.trim_ok = false;
        d.observe(prompt, 1, 1); // overwrite an earlier row: trim must precede process
        assert((dflash.positions == std::vector<int>{0, 1}));
        assert(d.propose(3, 2, 2, out) == 0);
    } else if (scenario == "process") {
        assert(d.propose(3, 2, 2, out) == 2);
        dflash.process_ok = false;
        const int32_t verified[]{3, out[0], out[1]};
        d.observe(verified, 3, 2);
        d.accept(1); // the target can accept a prefix, but the drafter didn't process it
        assert(dflash.accepts.empty());
        assert(d.propose(4, 5, 2, out) == 0);
    } else if (scenario == "gap") {
        d.observe(prompt, 1, 3);
        assert((dflash.positions == std::vector<int>{0, 1}));
        assert(d.propose(3, 2, 2, out) == 0);
    } else {
        assert(scenario == "reject-and-continue");
        assert(d.propose(3, 2, 0, out) == 0);
        assert(d.propose(3, 1, 2, out) == 0);
        assert(dflash.begins == 0 && dflash.generates == 0);
        assert(d.propose(3, 2, 2, out) == 2);
        const int32_t verified[]{3, out[0], out[1]};
        const uint32_t proposal[]{uint32_t(out[0]), uint32_t(out[1])};
        const uint32_t winners[]{7, 99, 101};
        d.observe(verified, 3, 2);
        auto r = managed_resolve(proposal, 2, winners, 3, 0);
        assert(r.ok && r.accepted == 1 && r.emit == 2 && r.trim == 1);
        d.accept(r.accepted);
        d.accept(r.accepted); // A round is acknowledged at most once.
        d.rewind(5 - r.trim);
        assert(d.propose(99, 4, 2, out) == 2);
        assert((dflash.positions == std::vector<int>{0, 1, 2, 3, 4}));
        assert((dflash.accepts == std::vector<int>{1}));
        assert((dflash.trims == std::vector<int>{2, 4, 4}));
        assert(dflash.begins == 1 && dflash.generates == 2);
        return 0;
    }

    // A positive rewind cannot resurrect a failed drafter. A successful
    // reset and complete prompt can, and must start a fresh draft sequence.
    const int began = dflash.begins;
    const auto seen = dflash.positions.size();
    dflash.trim_ok = dflash.process_ok = true;
    d.rewind(1);
    assert(d.propose(3, 1, 2, out) == 0);
    dflash.trim_ok = false;
    d.rewind(0);
    d.observe(prompt, 2, 0);
    assert(d.propose(3, 2, 2, out) == 0 && dflash.positions.size() == seen);
    dflash.trim_ok = true;
    d.rewind(0);
    d.observe(prompt, 2, 0);
    assert(d.propose(3, 2, 2, out) == 2 && dflash.begins == began + 1);
}
