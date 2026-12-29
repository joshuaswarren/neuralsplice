//! ABBA of the steered verifier's local proposal lookup, not model inference.
//! `base_suffix` is the base module (or the legacy functions from base driver.zig).
const std = @import("std");
const base = @import("base_suffix");
const candidate = @import("suffix_lookup.zig");
const clock = @import("os_compat.zig");

const rows = 12;
const calls = 192;
const rounds = 5;
const budget = 8;
const Kind = enum { recent_hit, repeated_anchor, older_hit, miss };
const Case = struct { len: usize, kind: Kind };
const Sample = struct { ns_per_call: f64, digest: u64 };
const Proposal = struct { tokens: []const u32, owned: ?[]u32 = null };

fn fixtures(alloc: std.mem.Allocator, c: Case) ![]u32 {
    const all = try alloc.alloc(u32, rows * c.len);
    var rng = std.Random.DefaultPrng.init(7826);
    const random = rng.random();
    for (0..rows) |r| {
        const history = all[r * c.len ..][0..c.len];
        for (history) |*token| token.* = random.int(u32) % 30_000;
        var suffix: [8]u32 = undefined;
        for (&suffix, 0..) |*id, i| id.* = @intCast(40_000 + 11 * r + i);
        switch (c.kind) {
            .recent_hit => @memcpy(history[c.len - 16 ..][0..5], suffix[3..]),
            .older_hit => @memcpy(history[c.len / 3 ..][0..3], suffix[5..]),
            .repeated_anchor => {
                var i: usize = 5;
                while (i < c.len - suffix.len) : (i += 9) history[i] = suffix[7];
            },
            .miss => {},
        }
        @memcpy(history[c.len - suffix.len ..], &suffix);
    }
    return all;
}

fn lookup(comptime before: bool, alloc: std.mem.Allocator, history: []const u32) !Proposal {
    // The no-model steered verifier prefers a 5-token recent match, then
    // falls back to the longest available 1..3 token n-gram across history.
    const copy = if (before) base.historyContinuation(history, 5) else candidate.historyContinuation(history, 5);
    if (copy.len > 0) return .{ .tokens = copy[0..@min(copy.len, budget)] };
    if (before) {
        if (comptime @typeInfo(@TypeOf(base.ngramDraft)).@"fn".param_types.len == 3) {
            return .{ .tokens = base.ngramDraft(history, budget, 3) };
        } else {
            const owned = try base.ngramDraft(alloc, history, budget, 3);
            return .{ .tokens = owned, .owned = owned };
        }
    }
    return .{ .tokens = candidate.ngramDraft(history, budget, 3) };
}

fn checkParity(alloc: std.mem.Allocator, all: []const u32, c: Case) !void {
    for (0..rows) |r| {
        const history = all[r * c.len ..][0..c.len];
        const a = try lookup(true, alloc, history);
        defer if (a.owned) |owned| alloc.free(owned);
        const b = try lookup(false, alloc, history);
        if (!std.mem.eql(u32, a.tokens, b.tokens)) return error.ProposalMismatch;
        const prompt = history[0 .. c.len - 8];
        const generated = history[c.len - 8 ..];
        if (!std.mem.eql(u32, base.promptContinuation(prompt, generated), candidate.promptContinuation(prompt, generated))) {
            return error.PromptMismatch;
        }
    }
}

fn run(comptime before: bool, alloc: std.mem.Allocator, all: []const u32, c: Case) !Sample {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const scratch = arena.allocator();
    // Warm allocator and lookups identically; don't time fixture generation.
    for (0..rows) |r| {
        const warm = try lookup(before, scratch, all[r * c.len ..][0..c.len]);
        if (warm.owned) |owned| scratch.free(owned);
    }
    var digest: u64 = 0;
    const start = clock.nowNs();
    for (0..calls) |i| {
        const history = all[(i % rows) * c.len ..][0..c.len];
        const proposal = try lookup(before, scratch, history);
        digest = digest *% 31 +% @as(u64, @intCast(proposal.tokens.len));
        for (proposal.tokens) |token| digest = digest *% 31 +% @as(u64, token);
        if (proposal.owned) |owned| scratch.free(owned);
    }
    return .{ .ns_per_call = @as(f64, @floatFromInt(clock.nowNs() - start)) / calls, .digest = digest };
}

fn benchmark(alloc: std.mem.Allocator, c: Case) !void {
    const all = try fixtures(alloc, c);
    defer alloc.free(all);
    try checkParity(alloc, all, c);
    std.debug.print("\n{s}, history={d}: {d} exact proposal comparisons\n", .{ @tagName(c.kind), c.len, rows });
    var ratios: [rounds]f64 = undefined;
    for (&ratios, 0..) |*ratio, i| {
        const a0 = try run(true, alloc, all, c);
        const b0 = try run(false, alloc, all, c);
        const b1 = try run(false, alloc, all, c);
        const a1 = try run(true, alloc, all, c);
        if (a0.digest != b0.digest or a0.digest != b1.digest or a0.digest != a1.digest) return error.BenchmarkMismatch;
        ratio.* = (a0.ns_per_call + a1.ns_per_call) / (b0.ns_per_call + b1.ns_per_call);
        std.debug.print("  cycle {d} ns/proposal ABBA: {d:.1} {d:.1} {d:.1} {d:.1}\n", .{
            i + 1, a0.ns_per_call, b0.ns_per_call, b1.ns_per_call, a1.ns_per_call,
        });
    }
    std.mem.sort(f64, &ratios, {}, struct {
        fn less(_: void, a: f64, b: f64) bool {
            return a < b;
        }
    }.less);
    const paired = ratios[rounds / 2];
    std.debug.print("  median paired speedup: {d:.3}x ({d:.1}% less lookup time)\n", .{ paired, 100 * (1 - 1 / paired) });
}

pub fn main() !void {
    for ([_]Case{
        .{ .len = 8192, .kind = .recent_hit },
        .{ .len = 8192, .kind = .repeated_anchor },
        .{ .len = 32768, .kind = .older_hit },
        .{ .len = 131072, .kind = .miss },
    }) |c| try benchmark(std.heap.page_allocator, c);
}
