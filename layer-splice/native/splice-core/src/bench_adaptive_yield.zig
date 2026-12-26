//! Matched ABBA of the live AdaptiveK decide + observe loop, excluding VERIFY.
//! Build with base_adaptive set to the exact base adaptive_k.zig and its imports.
const std = @import("std");
const base = @import("base_adaptive");
const candidate = @import("adaptive_k.zig");
const clock = @import("os_compat.zig");

const max_k = candidate.MAX_K;
const events = 2048;
const calls = 24576;
const cycles = 5;
const Mode = enum { measured, budget, prompt_copy };
const Case = struct { label: []const u8, cap: u8, mode: Mode, acceptance: f32, costs: [max_k + 1]f32 };
const Tick = struct { model_match: u8, copy_match: u8, limit: usize, jitter: f32, copy_len: usize, contention: u32 };
const Sample = struct { ns_per_round: f64, digest: u64 };

fn trace(c: Case) [events]Tick {
    var gen = std.Random.DefaultPrng.init(388);
    const rng = gen.random();
    var ticks: [events]Tick = undefined;
    for (&ticks, 0..) |*t, i| {
        var model: u8 = 0;
        var copy: u8 = 0;
        // Changing acceptance exercises hysteresis, warm repricing and probes.
        const a = if (i % 256 < 40) c.acceptance * 0.6 else c.acceptance;
        while (model < max_k and rng.float(f32) < a) model += 1;
        while (copy < max_k and rng.float(f32) < 0.94) copy += 1;
        t.* = .{
            .model_match = model,
            .copy_match = copy,
            .limit = if (i % 29 == 0) i % max_k else 200,
            .jitter = 0.95 + 0.1 * rng.float(f32),
            .copy_len = if (i % 3 == 0) 3 + i % 7 else 0,
            .contention = if (i % 19 < 4) 2 else 1,
        };
    }
    return ticks;
}

fn init(comptime Mod: type, c: Case) Mod.AdaptiveK {
    var policy = Mod.AdaptiveK{ .acc_hits = 96, .acc_trials = 100, .cost_ms = c.costs };
    for (&policy.copy_cost_ms, 0..) |*ms, i| ms.* = c.costs[0] + 0.9 * @as(f32, @floatFromInt(i));
    policy.beginRequest();
    return policy;
}

fn input(comptime Mod: type, c: Case, t: Tick) Mod.Input {
    return .{
        .max_k = c.cap,
        .base_k = @min(3, c.cap),
        .copy_len = if (c.mode == .prompt_copy) t.copy_len else 0,
        .max_drafts = t.limit,
        .budget = if (c.mode == .budget) .{ .lookahead = true, .concurrency = t.contention } else null,
    };
}

fn observe(comptime Mod: type, policy: *Mod.AdaptiveK, c: Case, t: Tick, choice: Mod.Choice) void {
    const k = @min(choice.k, t.limit);
    const matched = @min(k, if (choice.route == .copy) t.copy_match else t.model_match);
    const ms = if (choice.route == .copy) c.costs[0] + 0.9 * @as(f32, @floatFromInt(k)) else c.costs[k];
    policy.observe(.{
        .route = choice.route,
        .offered = k,
        .matched = matched,
        .emitted = matched + 1,
        .round_ms = ms * t.jitter + (if (choice.lookahead) @as(f32, 0.8) else 0),
        .lookahead = choice.lookahead,
        .lookahead_hit = choice.lookahead and matched == k,
        .context = 8192 + @as(usize, @intCast(policy.rounds)),
        .shared = t.contention > 1,
    });
}

fn parity(c: Case, ticks: *const [events]Tick) !void {
    var a = init(base, c);
    var b = init(candidate, c);
    for (0..calls) |i| {
        if (i % events == 0) {
            a.beginRequest();
            b.beginRequest();
        }
        const t = ticks[i % events];
        const x = a.decide(input(base, c, t));
        const y = b.decide(input(candidate, c, t));
        if (x.k != y.k or @backingInt(x.route) != @backingInt(y.route) or x.probe != y.probe or x.lookahead != y.lookahead) {
            return error.AdaptiveChoiceMismatch;
        }
        observe(base, &a, c, t, x);
        observe(candidate, &b, c, t, y);
    }
    const u = a.state();
    const v = b.state();
    if (u.rounds != v.rounds or @as(u32, @bitCast(u.acc_hits)) != @as(u32, @bitCast(v.acc_hits)) or
        @as(u32, @bitCast(u.acc_trials)) != @as(u32, @bitCast(v.acc_trials)) or
        !std.mem.eql(u8, std.mem.asBytes(&u.cost_ms), std.mem.asBytes(&v.cost_ms)) or
        !std.mem.eql(u8, std.mem.asBytes(&u.copy_cost_ms), std.mem.asBytes(&v.copy_cost_ms))) return error.AdaptiveStateMismatch;
}

fn run(comptime Mod: type, c: Case, ticks: *const [events]Tick) Sample {
    var policy = init(Mod, c);
    var digest: u64 = 0;
    const start = clock.nowNs();
    for (0..calls) |i| {
        if (i % events == 0) policy.beginRequest();
        const t = ticks[i % events];
        const choice = policy.decide(input(Mod, c, t));
        digest = digest *% 31 +% (@as(u64, choice.k) | (@as(u64, @backingInt(choice.route)) << 8) |
            (@as(u64, @intFromBool(choice.probe)) << 10) | (@as(u64, @intFromBool(choice.lookahead)) << 11));
        observe(Mod, &policy, c, t, choice);
    }
    return .{ .ns_per_round = @as(f64, @floatFromInt(clock.nowNs() - start)) / calls, .digest = digest };
}

fn benchmark(c: Case) !void {
    const ticks = trace(c);
    try parity(c, &ticks);
    var ratios: [cycles]f64 = undefined;
    std.debug.print("\n{s}, max K={d}: {d} exact choices plus final calibration parity\n", .{ c.label, c.cap, calls });
    for (&ratios, 0..) |*ratio, i| {
        const a0 = run(base, c, &ticks);
        const b0 = run(candidate, c, &ticks);
        const b1 = run(candidate, c, &ticks);
        const a1 = run(base, c, &ticks);
        if (a0.digest != b0.digest or a0.digest != b1.digest or a0.digest != a1.digest) return error.BenchmarkChoiceMismatch;
        ratio.* = (a0.ns_per_round + a1.ns_per_round) / (b0.ns_per_round + b1.ns_per_round);
        std.debug.print("  cycle {d} ns/round ABBA: {d:.1} {d:.1} {d:.1} {d:.1}\n", .{
            i + 1, a0.ns_per_round, b0.ns_per_round, b1.ns_per_round, a1.ns_per_round,
        });
    }
    std.mem.sort(f64, &ratios, {}, struct {
        fn less(_: void, a: f64, b: f64) bool {
            return a < b;
        }
    }.less);
    const paired = ratios[cycles / 2];
    std.debug.print("  median paired speedup: {d:.3}x ({d:.1}% less scheduler time)\n", .{ paired, 100 * (1 - 1 / paired) });
}

pub fn main() !void {
    const narrow = [max_k + 1]f32{ 7.3, 14.3, 20.3, 20.9, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    const wide = [max_k + 1]f32{ 7.3, 9, 13, 14, 25, 27, 29, 31, 45, 47, 49, 51, 70 };
    for ([_]Case{
        .{ .label = "5060 Ti calibrated depths", .cap = 3, .mode = .measured, .acceptance = 0.95, .costs = narrow },
        .{ .label = "stepped measured depths", .cap = 12, .mode = .measured, .acceptance = 0.90, .costs = wide },
        .{ .label = "budget and look-ahead", .cap = 12, .mode = .budget, .acceptance = 0.94, .costs = wide },
        .{ .label = "prompt-copy competition", .cap = 12, .mode = .prompt_copy, .acceptance = 0.82, .costs = wide },
    }) |c| try benchmark(c);
}
