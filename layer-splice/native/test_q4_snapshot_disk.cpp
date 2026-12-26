#include "ls_q4_snapshot_disk.h"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <random>
#include <vector>

int main() {
    char directory[] = "/tmp/ls-q4-snapshot-XXXXXX";
    assert(::mkdtemp(directory));
    std::mt19937 rng(843611);
    for (size_t bytes : {1u, 4095u, 4096u, 4097u, 3u * 1024 * 1024 + 113u}) {
        std::vector<uint8_t> input(bytes), output(bytes);
        for (uint8_t& x : input) x = static_cast<uint8_t>(rng());
        LsQ4SnapshotDisk file;
        assert(!file.open(""));
        assert(file.open(directory) && std::filesystem::is_empty(directory));
        for (size_t at = 0; at < bytes;) {
            const size_t len = std::min(bytes - at, 1u + size_t(rng() % 65536));
            assert(file.write(at, input.data() + at, len));
            at += len;
        }
        assert(file.finish());
        LsQ4SnapshotDisk resumed(std::move(file));
        assert(!file && resumed);
        for (size_t at = 0; at < bytes;) {
            const size_t len = std::min(bytes - at, 1u + size_t(rng() % 131072));
            assert(resumed.read(at, output.data() + at, len));
            at += len;
        }
        resumed.discard_cache();
        assert(output == input);
        uint8_t byte = 0;
        assert(!resumed.read(bytes, &byte, 1)); // no zero-padding on a short read
        assert(!resumed.read(SIZE_MAX, &byte, 1));
        file = std::move(resumed);
        assert(file && !resumed);
        assert(file.read(bytes - 1, &byte, 1) && byte == input.back());
    }
    assert(std::filesystem::remove(directory));
    std::puts("Q4 snapshot disk: ok");
}
