//! Linux CPU time for the admission inspection of four chat bodies, not queue wait or decode.
//! From splice-core, with the base door_scheduler.zig and os_compat.zig in $base:
//! zig build-exe -O ReleaseFast -lc --dep baseline -Mroot=src/bench_door_admission.zig -O ReleaseFast -Mbaseline=$base/door_scheduler.zig
//! ./bench_door_admission
const std = @import("std");
const baseline = @import("baseline");
const candidate = @import("door_scheduler.zig");

fn cpuNs() i64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.THREAD_CPUTIME_ID, &ts) != 0) @panic("thread clock unavailable");
    return ts.sec * std.time.ns_per_s + ts.nsec;
}

fn matches(a: baseline.RequestMeta, b: candidate.RequestMeta) bool {
    inline for (@typeInfo(candidate.RequestMeta).@"struct".field_names) |field| {
        if (!std.meta.eql(@field(a, field), @field(b, field))) return false;
    }
    return true;
}

fn measure(comptime door: type, bodies: []const []const u8, repeats: usize) !f64 {
    const start = cpuNs();
    for (0..repeats) |_| {
        for (bodies) |body| {
            const meta = try door.inspectRequestBody(body);
            std.mem.doNotOptimizeAway(&meta);
        }
    }
    const elapsed: f64 = @floatFromInt(cpuNs() - start);
    return elapsed / @as(f64, @floatFromInt(repeats * bodies.len));
}

fn bench(name: []const u8, unit: []const u8, size: usize, shared: bool) !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const text = try alloc.alloc(u8, size);
    for (text, 0..) |*c, i| c.* = unit[i % unit.len];
    var bodies: [4][]const u8 = undefined;
    for (&bodies, 0..) |*body, i| {
        body.* = try std.fmt.allocPrint(alloc, "{{\"model\":\"chat\",\"messages\":[{{\"role\":\"system\",\"content\":\"{s}\"}},{{\"role\":\"user\",\"content\":\"{s} question {d}\"}}],\"stream\":true}}", .{ if (shared) text else "", if (shared) "" else text, i });
        const a = try baseline.inspectRequestBody(body.*);
        var b = try candidate.inspectRequestBody(body.*);
        if (!matches(a, b)) return error.MetadataMismatch;
        b.est_prompt_tokens += 1;
        if (matches(a, b)) return error.MissedBadEstimate;
    }
    const repeats = 1024 * 1024 / (4 * size);
    for (0..7) |_| {
        std.debug.print("{s} ns/request ABBA:", .{name});
        inline for (.{ baseline, candidate, candidate, baseline }) |door| {
            std.debug.print(" {d:.1}", .{try measure(door, &bodies, repeats)});
        }
        std.debug.print("\n", .{});
    }
}

pub fn main() !void {
    const prose = "Summarize the changes to the ledger for each month. Explain any unusual costs. ";
    try bench("short", prose, 64, false);
    try bench("user128K", prose, 128 * 1024, false);
    try bench("shared128K", prose, 128 * 1024, true);
    try bench("dense128K", "a b  c d e ", 128 * 1024, true);
}
