//! Matched ABBA for splice-core MoE expert-heat profiling, planning, and spill replay.
//! The base_expert_heat module must be the exact base commit's expert_heat.zig.
const std = @import("std");
const base = @import("base_expert_heat");
const candidate = @import("expert_heat.zig");
const clock = @import("os_compat.zig");

const cycles = 7;

fn statsEqual(a: base.SimStats, b: candidate.SimStats) bool {
    return a.events == b.events and
        a.routed == b.routed and
        a.hits == b.hits and
        a.joins == b.joins and
        a.misses == b.misses and
        a.prefetch_issued == b.prefetch_issued and
        a.prefetch_landed == b.prefetch_landed and
        a.prefetch_hidden == b.prefetch_hidden and
        a.prefetch_cancelled == b.prefetch_cancelled and
        a.prefetch_wasted == b.prefetch_wasted and
        a.transitions == b.transitions and
        a.demand_promotions == b.demand_promotions and
        a.replans == b.replans and
        a.demand_bytes == b.demand_bytes and
        a.prefetch_bytes == b.prefetch_bytes and
        a.exposed_fetch_ns == b.exposed_fetch_ns and
        a.wall_ns == b.wall_ns and
        a.queue_max_seen == b.queue_max_seen and
        a.control_updates == b.control_updates and
        a.control_ns == b.control_ns and
        a.demand_wait_on_prefetch_ns == b.demand_wait_on_prefetch_ns and
        a.prefetch_window_rejects == b.prefetch_window_rejects and
        a.invariant_breaks == b.invariant_breaks;
}

fn benchObserveAndPlan(comptime Mod: type, alloc: std.mem.Allocator, events: []const Mod.RouteEvent, n_layers: usize, n_experts: usize, fast_slots: u32) !struct { ns: f64, checksum: u64 } {
    var prof = try Mod.ExpertHeatProfiler.init(alloc, n_layers, n_experts, 0.05);
    defer prof.deinit();
    var planner = Mod.HotExpertPlanner{};
    const caps = try alloc.alloc(u32, n_layers);
    defer alloc.free(caps);
    @memset(caps, fast_slots);

    var checksum: u64 = 0;
    const start = clock.nowNs();
    var active: ?*Mod.TierPlan = null;
    defer if (active) |tp| tp.deinit();

    for (events, 0..) |ev, i| {
        prof.observeRouting(ev.layer, ev.experts);
        if (i >= 64 and i % 32 == 0) {
            const tp = try planner.plan(alloc, &prof, caps);
            if (active) |old| {
                const cap_now = Mod.HotExpertPlanner.capturedNow(&prof, old);
                checksum +%= @bitCast(cap_now);
                old.deinit();
            }
            active = tp;
            for (tp.perm[0..@min(tp.perm.len, 64)]) |p| checksum = checksum *% 31 +% p;
        }
    }
    for (prof.heat) |h| checksum = checksum *% 131 +% @as(u32, @bitCast(h));
    const elapsed = clock.nowNs() - start;
    return .{ .ns = @as(f64, @floatFromInt(elapsed)), .checksum = checksum };
}

fn benchReplay(comptime Mod: type, alloc: std.mem.Allocator, cfg: Mod.SimConfig, policy: Mod.SpillPolicy, events: []const Mod.RouteEvent) !struct { ns: f64, stats: Mod.SimStats } {
    const start = clock.nowNs();
    const stats = try Mod.replay(alloc, cfg, policy, events, &.{});
    const elapsed = clock.nowNs() - start;
    return .{ .ns = @as(f64, @floatFromInt(elapsed)), .stats = stats };
}

fn reportMedian(label: []const u8, base_ms: []f64, cand_ms: []f64) void {
    const asc = struct {
        fn less(_: void, a: f64, b: f64) bool {
            return a < b;
        }
    }.less;
    std.mem.sort(f64, base_ms, {}, asc);
    std.mem.sort(f64, cand_ms, {}, asc);
    const bm = base_ms[base_ms.len / 2];
    const cm = cand_ms[cand_ms.len / 2];
    const ratio = bm / cm;
    std.debug.print("{s}: before={d:.3} ms, after={d:.3} ms, speedup={d:.3}x ({d:.1}% less time)\n", .{
        label, bm, cm, ratio, 100.0 * (1.0 - 1.0 / ratio),
    });
}

pub fn main() !void {
    const alloc = std.heap.page_allocator;

    // 1. Online EMA observeRouting + HotExpertPlanner.plan + capturedNow (64L x 256E, top-8)
    const cfg_obs_base = base.SimConfig{
        .n_layers = 64,
        .n_experts = 256,
        .fast_slots = 64,
        .expert_bytes = 6_000_000,
        .link_bytes_per_ns = 32.0,
    };
    const spec_obs_base = base.TraceSpec{
        .n_events = 2048,
        .top_k = 8,
        .hot_per_layer = 48,
        .hot_fraction = 0.88,
        .drift_at = 1024,
        .seed = 20261226,
    };
    const ev_obs_base = try base.genTrace(alloc, cfg_obs_base, spec_obs_base);
    defer base.freeTrace(alloc, ev_obs_base);

    const cfg_obs_cand = candidate.SimConfig{
        .n_layers = 64,
        .n_experts = 256,
        .fast_slots = 64,
        .expert_bytes = 6_000_000,
        .link_bytes_per_ns = 32.0,
    };
    const spec_obs_cand = candidate.TraceSpec{
        .n_events = 2048,
        .top_k = 8,
        .hot_per_layer = 48,
        .hot_fraction = 0.88,
        .drift_at = 1024,
        .seed = 20261226,
    };
    const ev_obs_cand = try candidate.genTrace(alloc, cfg_obs_cand, spec_obs_cand);
    defer candidate.freeTrace(alloc, ev_obs_cand);

    // Warmup + exact parity check
    const obs_b0 = try benchObserveAndPlan(base, alloc, ev_obs_base, 64, 256, 64);
    const obs_c0 = try benchObserveAndPlan(candidate, alloc, ev_obs_cand, 64, 256, 64);
    if (obs_b0.checksum != obs_c0.checksum) return error.ObservePlanChecksumMismatch;

    var b_obs: [cycles * 2]f64 = undefined;
    var c_obs: [cycles * 2]f64 = undefined;
    for (0..cycles) |i| {
        const a0 = try benchObserveAndPlan(base, alloc, ev_obs_base, 64, 256, 64);
        const c1 = try benchObserveAndPlan(candidate, alloc, ev_obs_cand, 64, 256, 64);
        const c2 = try benchObserveAndPlan(candidate, alloc, ev_obs_cand, 64, 256, 64);
        const a1 = try benchObserveAndPlan(base, alloc, ev_obs_base, 64, 256, 64);
        if (a0.checksum != c1.checksum or c1.checksum != c2.checksum or a0.checksum != a1.checksum)
            return error.ObservePlanChecksumMismatch;
        b_obs[2 * i] = a0.ns / 1e6;
        b_obs[2 * i + 1] = a1.ns / 1e6;
        c_obs[2 * i] = c1.ns / 1e6;
        c_obs[2 * i + 1] = c2.ns / 1e6;
    }
    reportMedian("observe+plan (64L x 256E, 2048 events, bit-exact)", &b_obs, &c_obs);

    // 2. SpillSim.replay (EMA & Oracle, 40L x 256E, 96 fast slots, 4000 events with drift)
    const cfg_r_base = base.SimConfig{
        .n_layers = 40,
        .n_experts = 256,
        .fast_slots = 96,
        .expert_bytes = 6_000_000,
        .link_bytes_per_ns = 32.0,
        .hit_ns = 400,
        .step_ns = 200_000,
        .transition_slots = 4,
        .ema_alpha = 0.1,
        .ema_min_steps_between = 16,
        .ema_replan_every = 16,
        .ema_warmup_events = 80,
        .oracle_lead_events = 12,
    };
    const spec_r_base = base.TraceSpec{
        .n_events = 4000,
        .top_k = 8,
        .hot_per_layer = 64,
        .hot_fraction = 0.85,
        .drift_at = 2000,
        .seed = 777,
    };
    const ev_r_base = try base.genTrace(alloc, cfg_r_base, spec_r_base);
    defer base.freeTrace(alloc, ev_r_base);

    const cfg_r_cand = candidate.SimConfig{
        .n_layers = 40,
        .n_experts = 256,
        .fast_slots = 96,
        .expert_bytes = 6_000_000,
        .link_bytes_per_ns = 32.0,
        .hit_ns = 400,
        .step_ns = 200_000,
        .transition_slots = 4,
        .ema_alpha = 0.1,
        .ema_min_steps_between = 16,
        .ema_replan_every = 16,
        .ema_warmup_events = 80,
        .oracle_lead_events = 12,
    };
    const spec_r_cand = candidate.TraceSpec{
        .n_events = 4000,
        .top_k = 8,
        .hot_per_layer = 64,
        .hot_fraction = 0.85,
        .drift_at = 2000,
        .seed = 777,
    };
    const ev_r_cand = try candidate.genTrace(alloc, cfg_r_cand, spec_r_cand);
    defer candidate.freeTrace(alloc, ev_r_cand);

    inline for (.{ .{ "replay_ema (40L x 256E, 4000 events, exact stats)", base.SpillPolicy.ema, candidate.SpillPolicy.ema }, .{ "replay_oracle (40L x 256E, 4000 events, exact stats)", base.SpillPolicy.oracle, candidate.SpillPolicy.oracle } }) |entry| {
        const w_b = try benchReplay(base, alloc, cfg_r_base, entry[1], ev_r_base);
        const w_c = try benchReplay(candidate, alloc, cfg_r_cand, entry[2], ev_r_cand);
        if (!statsEqual(w_b.stats, w_c.stats)) return error.ReplayStatsMismatch;

        var bm: [cycles * 2]f64 = undefined;
        var cm: [cycles * 2]f64 = undefined;
        for (0..cycles) |i| {
            const a0 = try benchReplay(base, alloc, cfg_r_base, entry[1], ev_r_base);
            const c1 = try benchReplay(candidate, alloc, cfg_r_cand, entry[2], ev_r_cand);
            const c2 = try benchReplay(candidate, alloc, cfg_r_cand, entry[2], ev_r_cand);
            const a1 = try benchReplay(base, alloc, cfg_r_base, entry[1], ev_r_base);
            if (!statsEqual(a0.stats, c1.stats) or !statsEqual(a1.stats, c2.stats))
                return error.ReplayStatsMismatch;
            bm[2 * i] = a0.ns / 1e6;
            bm[2 * i + 1] = a1.ns / 1e6;
            cm[2 * i] = c1.ns / 1e6;
            cm[2 * i + 1] = c2.ns / 1e6;
        }
        reportMedian(entry[0], &bm, &cm);
    }
}
