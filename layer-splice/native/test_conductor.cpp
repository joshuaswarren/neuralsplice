#include "conductor.h"
#include "ls_managed.h"
#include <cassert>
#include <cstdio>

using namespace conductor;

int main() {
    Slot slot;
    Sample s{};
    slot.put(1, {91, 2, 1, 18000, false});
    assert(slot.get(1, s) && s.token == 91 && s.accepted == 1);
    slot.put(65, {99, 3, 2, 21000, true});
    assert(!slot.get(1, s));
    slot.stamp.store(131);
    assert(!slot.get(65, s));

    Policy policy;
    Plan p{};
    for (unsigned i = 0; i < 8; ++i) p = policy.update({i, 1, 1, 50000, false});
    policy.update({8, 0, 0, 32000, false});
    p = policy.update({9, 2, 0, 64000, false});
    assert(p.k > 0);
    for (unsigned i = 0; i < 12; ++i) p = policy.update({i, 0, 0, 40000, false, true});
    assert(p.k == 0);
    for (unsigned i = 12; i < 25; ++i) p = policy.update({i, 0, 0, 8800, false});
    assert(p.k > 0);
    for (unsigned i = 0; i < 16; ++i) p = policy.update({7, 2, 2, 17000, false});
    assert(p.k == 2 && p.width == 4);

    Index index;
    std::vector<uint32_t> h{81,82,83,1,2,3,4,5,6,7,8,9,10,11,12,13,14, 2,3,4,5,71, 81,82,83,1,2,3,4};
    index.prefill(h);
    auto copy = index.find(h, 5, 4, 7);
    assert(copy.n == 3 && copy.start == 8);
    assert(index.find(h, 5, 1, 7).n == 0);
    assert(index.find(h, 5, 4, 2).n == 2);
    assert(index.find(h, 5, 4, 0).n == 0);
    assert(index.find(h, 44, 4, 7).n == 0);
    uint32_t target[] = {6,7,88,9,10,11,12,13};
    auto r = managed_resolve(h.data() + copy.start, copy.n, target, copy.n + 1, 0);
    assert(r.ok && r.emit == 3 && r.trim == 1 && target[r.emit - 1] == 88);
    h.assign(48, 7);
    index.prefill(h);
    assert(index.find(h, 7, 4, 7).n == 3);
    assert(snapshot_budget(1000, 0) == 0 && snapshot_budget(1000, 512) == 500);
    assert(snapshot_budget(1000, 4096) == 1000);
    assert(snapshot_budget(0, 4096) == 0);

    Sidecar side;
    for (unsigned i = 0; i < 500; ++i) side.push({i, 2, 1, 18000, false});
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (!side.read().fresh && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
    assert(side.read().fresh);
    const auto start = std::chrono::steady_clock::now();
    unsigned consumed = 0;
    for (unsigned i = 0; i < 1000000; ++i) consumed += side.read().fresh;
    double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / 1e6;
    std::printf("advisory mean %.2f ns (%u valid reads)\n", ns, consumed);
    assert(consumed == 1000000 && ns < 1000);
    side.reset();
    assert(!side.read().fresh);
}
