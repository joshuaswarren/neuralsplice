// Host and device headroom for Strata Q4 prefix snapshot tiers.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>

// Reserve unmapped elastic-KV growth plus driver/graph headroom (1 GiB,
// matching KvElastic's kDriverKeepBytes) before sizing the device snapshot
// pool so parked prefix snapshots never force elastic KV to reclaim experts.
inline constexpr size_t kLsQ4DeviceKvHeadroom = size_t{1} << 30;
inline constexpr size_t kLsQ4HostRamFloorCap = size_t{10} << 30;

inline size_t ls_q4_device_snap_limit(size_t free_vram, size_t kv_unmapped,
                                      size_t driver_keep = kLsQ4DeviceKvHeadroom) {
    const size_t reserve = kv_unmapped > SIZE_MAX - driver_keep
                               ? SIZE_MAX
                               : kv_unmapped + driver_keep;
    if (free_vram <= reserve) return 0;
    return (free_vram - reserve) / 2;
}

// Bound pinned host snapshots to half of effective Linux MemAvailable while
// preserving a host-RAM safety floor (min(10 GiB, MemTotal / 4)) so pinned
// snapshots never starve the OS or trip host memory guards. `held_bytes` adds
// back pinned snapshots already held by this worker when recomputing live.
// Linux MemAvailable includes reclaimable page cache. A reported zero is a real limit.
inline size_t ls_q4_host_snap_limit(std::istream& meminfo, size_t fallback_limit,
                                    size_t held_bytes = 0) {
    std::string line;
    bool have_avail = false, have_total = false;
    size_t avail_bytes = 0, total_bytes = 0;
    auto parse_kb = [](const std::string& row_str, size_t& out) -> bool {
        std::istringstream row(row_str);
        std::string key, unit, extra;
        int64_t kb;
        if (row >> key >> kb >> unit && unit == "kB" && !(row >> extra) &&
            kb >= 0 && static_cast<uint64_t>(kb) <= SIZE_MAX / 1024) {
            out = static_cast<size_t>(kb) * 1024;
            return true;
        }
        return false;
    };
    while (std::getline(meminfo, line)) {
        if (line.compare(0, 9, "MemTotal:") == 0) {
            have_total = parse_kb(line, total_bytes);
        } else if (line.compare(0, 13, "MemAvailable:") == 0) {
            have_avail = parse_kb(line, avail_bytes);
            if (!have_avail) return fallback_limit;
        }
    }
    if (!have_avail) return fallback_limit;
    const size_t effective = held_bytes > SIZE_MAX - avail_bytes
                                 ? SIZE_MAX
                                 : avail_bytes + held_bytes;
    size_t cap = effective / 2;
    if (have_total && total_bytes > 0) {
        const size_t floor_bytes = std::min(kLsQ4HostRamFloorCap, total_bytes / 4);
        const size_t above_floor = effective > floor_bytes ? effective - floor_bytes : 0;
        cap = std::min(cap, above_floor);
    }
    return cap;
}
