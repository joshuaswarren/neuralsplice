//! Linux thread CPU-time ABBA for schedule1 and observe on the same round trace.
//! From the checkout root:
//!   src=layer-splice/native/splice-core/src; base=$(mktemp -d)
//!   git show <base>:$src/prefix_scheduler.zig > "$base/prefix_scheduler.zig"
//!   cp "$src/os_compat.zig" "$base/"
//!   zig build-exe -O ReleaseFast -lc --dep baseline -Mroot="$src/bench_prefix_scheduler.zig" -Mbaseline="$base/prefix_scheduler.zig"
//!   ./bench_prefix_scheduler
const std = @import("std");
const baseline = @import("baseline");
const candidate = @import("prefix_scheduler.zig");

const Round = struct { offered: usize, accepted: usize, ms: f32 };
const rounds = 4096;
const repeats = 64;

fn cpuNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.THREAD_CPUTIME_ID, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + ts.nsec;
}

fn run(comptime Scheduler: type, trace: *const [rounds]Round, gamma: u8) struct { f64, u64 } {
    var scheduler: Scheduler = .{};
    for (trace) |r| scheduler.observe(r.accepted, r.offered, r.ms);
    var digest: u64 = 0;
    const start = cpuNs();
    for (0..repeats) |_| {
        for (trace) |r| {
            const k = scheduler.schedule1(null, gamma);
            digest = digest *% 31 +% k;
            scheduler.observe(r.accepted, r.offered, r.ms);
        }
    }
    const elapsed: f64 = @floatFromInt(cpuNs() - start);
    for (0..candidate.MAX_B + 2) |b| {
        digest = digest *% 31 +% @as(u32, @bitCast(scheduler.spsAt(b)));
    }
    return .{ elapsed / (rounds * repeats), digest };
}

pub fn main() !void {
    const cases = .{
        .{ "sparse-g4", @as(u8, 4), &[_]usize{ 0, 4 } },
        .{ "sparse-g12", @as(u8, 12), &[_]usize{ 0, 3, 8, 12 } },
        .{ "dense-g12", @as(u8, 12), &[_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 } },
    };
    inline for (cases) |case| {
        const name, const gamma, const offered = case;
        var trace: [rounds]Round = undefined;
        var prng = std.Random.DefaultPrng.init(0x535053);
        const random = prng.random();
        for (&trace) |*r| {
            const k = offered[random.uintLessThan(usize, offered.len)];
            r.* = .{
                .offered = k,
                .accepted = random.intRangeAtMost(usize, 0, k),
                .ms = 1.0 + 0.25 * @as(f32, @floatFromInt(k)) + random.float(f32),
            };
        }
        if (run(baseline.PrefixScheduler, &trace, gamma)[1] != run(candidate.PrefixScheduler, &trace, gamma)[1])
            return error.ParityMismatch;
        for (0..7) |_| {
            const a1 = run(baseline.PrefixScheduler, &trace, gamma);
            const b1 = run(candidate.PrefixScheduler, &trace, gamma);
            const b2 = run(candidate.PrefixScheduler, &trace, gamma);
            const a2 = run(baseline.PrefixScheduler, &trace, gamma);
            if (a1[1] != b1[1] or a1[1] != b2[1] or a1[1] != a2[1]) return error.ParityMismatch;
            std.debug.print("{s} ns/round A-B-B-A: {d:.2} {d:.2} {d:.2} {d:.2} digest={x}\n", .{ name, a1[0], b1[0], b2[0], a2[0], a1[1] });
        }
    }
}
