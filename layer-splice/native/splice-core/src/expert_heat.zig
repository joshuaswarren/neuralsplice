// expert_heat.zig — Runtime Hot-Expert Heat Placement (Metacontroller Pillar B
// extension, inspired by balanced-experts scheduling, generalized for
// heterogeneous VRAM/RAM and multi-node MoE serving).
//
// Two pieces:
//
//   (1) ExpertHeatProfiler — ONLINE per-layer expert routing-heat profiler.
//       Maintains an EMA over routed expert ids per MoE layer. Zero offline
//       calibration: heat emerges from observed router picks alone, so a cold
//       start converges within ~1/alpha steps and silently tracks drift.
//
//   (2) HotExpertPlanner / TierPlan — a LOSSLESS expert-to-tier permutation.
//       The plan is only an index map: `perm[layer][slot] -> logical expert id`
//       gives the physical residency order (slots < fast_slots live in the fast
//       tier, e.g. VRAM; the rest spill to RAM / slower accelerators), and
//       `inverse[layer][logical] -> slot` is the router-index remap a worker
//       applies to each routed expert id at lookup time. Expert weight
//       *content* is byte-identical — only residency order changes — and
//       weight files / checkpoints are never read or written, so token output
//       parity holds by construction (proved in tests below).
//
// Thrash control: `replanExpertTiers` emits a new plan only when the captured
// fast-tier heat mass improves by >= `min_gain` (relative) and at least
// `min_steps_between` routing updates elapsed — distributions that wobble a
// few percent keep the resident layout.
const std = @import("std");

pub const Tier = enum(u8) {
    fast = 0, // resident accelerator memory (VRAM / fastest node)
    slow = 1, // host RAM / slower node — spillover, ordered coldest-deepest
};

pub const ExpertHeatProfiler = struct {
    alloc: std.mem.Allocator,
    n_layers: usize,
    n_experts: usize,
    /// Per-step EMA step size. heat[e] <- (1-a)*heat[e] + a*1{routed}.
    /// alpha = 0.05 -> ~60-step convergence horizon, matches decode cadence.
    alpha: f32,
    /// Layer-major heat matrix: heat[layer * n_experts + expert].
    heat: []f32,
    /// Routing observations consumed (per layer-call, not per token).
    updates: u64 = 0,

    pub fn init(
        alloc: std.mem.Allocator,
        n_layers: usize,
        n_experts: usize,
        alpha: f32,
    ) !ExpertHeatProfiler {
        if (n_layers == 0 or n_experts == 0) return error.BadMoeDims;
        const heat = try alloc.alloc(f32, n_layers * n_experts);
        @memset(heat, 0.0);
        return .{
            .alloc = alloc,
            .n_layers = n_layers,
            .n_experts = n_experts,
            .alpha = std.math.clamp(alpha, 1e-4, 1.0),
            .heat = heat,
        };
    }

    pub fn deinit(self: *ExpertHeatProfiler) void {
        self.alloc.free(self.heat);
        self.heat = &.{};
    }

    /// Record one layer's routed expert set for a step. Called once per MoE
    /// layer per token; ids beyond n_experts are dropped defensively.
    /// Cost: O(n_experts) row decay + O(len(ids)) bumps — ~256 fmul/layer/step,
    /// far under the metacontroller's <50us/step budget.
    pub fn observeRouting(self: *ExpertHeatProfiler, layer: usize, expert_ids: []const u32) void {
        if (layer >= self.n_layers) return;
        const row = self.heat[layer * self.n_experts .. (layer + 1) * self.n_experts];
        const keep = 1.0 - self.alpha;
        const V = 8;
        const keep_v: @Vector(V, f32) = @splat(keep);
        var i: usize = 0;
        while (i + V <= row.len) : (i += V) {
            const chunk: @Vector(V, f32) = row[i..][0..V].*;
            row[i..][0..V].* = chunk * keep_v;
        }
        while (i < row.len) : (i += 1) row[i] *= keep;
        for (expert_ids) |e| {
            if (e < self.n_experts) row[e] += self.alpha;
        }
        self.updates +|= 1;
    }

    pub fn heatRow(self: *const ExpertHeatProfiler, layer: usize) []const f32 {
        std.debug.assert(layer < self.n_layers);
        return self.heat[layer * self.n_experts .. (layer + 1) * self.n_experts];
    }

    pub fn layerMass(self: *const ExpertHeatProfiler, layer: usize) f64 {
        var s: f64 = 0.0;
        for (self.heatRow(layer)) |h| s += h;
        return s;
    }

    /// Fill `out` with expert indices sorted by heat descending
    /// (ties -> lower index first, deterministic). Returns count written.
    pub fn topKIndices(self: *const ExpertHeatProfiler, layer: usize, out: []u32) usize {
        const row = self.heatRow(layer);
        const n = @min(out.len, self.n_experts);
        if (n == 0) return 0;
        var keys_buf: [512]u64 = undefined;
        var zeros_buf: [512]u32 = undefined;
        if (self.n_experts > keys_buf.len) return self.topKHeap(row, out, n);

        // Fast path for non-negative EMA heats: partition positive heats from
        // zero heats (already in ascending index order) and pack
        // (~bitCast(h) << 32) | idx into u64 so sorting stays in registers
        // with zero indirect array gathers.
        var active: usize = 0;
        var zcnt: usize = 0;
        var all_nonneg = true;
        for (row, 0..) |h, i| {
            if (h > 0.0) {
                const inv_bits: u32 = ~@as(u32, @bitCast(h));
                keys_buf[active] = (@as(u64, inv_bits) << 32) | @as(u64, @intCast(i));
                active += 1;
            } else if (h == 0.0) {
                zeros_buf[zcnt] = @intCast(i);
                zcnt += 1;
            } else {
                all_nonneg = false;
                break;
            }
        }
        if (all_nonneg) {
            if (active > 1) {
                std.mem.sort(u64, keys_buf[0..active], {}, std.sort.asc(u64));
            }
            const take_active = @min(n, active);
            for (0..take_active) |k| out[k] = @truncate(keys_buf[k]);
            if (take_active < n) {
                @memcpy(out[take_active..n], zeros_buf[0 .. n - take_active]);
            }
            return n;
        }

        // General fallback (negative/NaN entries).
        var idx_buf: [512]u32 = undefined;
        const idx = idx_buf[0..self.n_experts];
        for (idx, 0..) |*v, i| v.* = @intCast(i);
        const HeatOrder = struct {
            h: []const f32,
            fn lessThan(ctx: @This(), a: u32, b: u32) bool {
                if (ctx.h[a] != ctx.h[b]) return ctx.h[a] > ctx.h[b];
                return a < b;
            }
        };
        std.mem.sort(u32, idx, HeatOrder{ .h = row }, HeatOrder.lessThan);
        @memcpy(out[0..n], idx[0..n]);
        return n;
    }

    /// Fallback partial selection for very wide expert counts.
    fn topKHeap(self: *const ExpertHeatProfiler, row: []const f32, out: []u32, n: usize) usize {
        _ = self;
        // Insertion-select top-n; n is typically <= 64 (fast tier slots).
        var filled: usize = 0;
        for (row, 0..) |h, ei| {
            const e: u32 = @intCast(ei);
            var pos = filled;
            while (pos > 0) : (pos -= 1) {
                const cur = out[pos - 1];
                if (row[cur] > h or (row[cur] == h and cur < e)) break;
                if (pos < n) out[pos] = cur;
            }
            if (pos < n) {
                out[pos] = e;
                if (filled < n) filled += 1;
            }
        }
        return filled;
    }
};

/// Lossless expert-to-tier placement: index maps only, no weight data.
pub const TierPlan = struct {
    alloc: std.mem.Allocator,
    n_layers: usize,
    n_experts: usize,
    /// perm[layer * n_experts + slot] = logical expert id resident at `slot`.
    perm: []u32,
    /// inverse[layer * n_experts + logical] = physical slot (router remap table).
    inverse: []u32,
    /// Fast-tier capacity per layer (slots [0, fast_slots[l]) are fast).
    fast_slots: []u32,
    /// Fraction of total per-layer heat mass captured by the fast tier.
    captured: f64,
    /// Profiler update counter at emit time (for hysteresis bookkeeping).
    emitted_at_update: u64,
    plan_seq: u64 = 0,

    pub fn deinit(self: *TierPlan) void {
        self.alloc.free(self.perm);
        self.alloc.free(self.inverse);
        self.alloc.free(self.fast_slots);
        self.alloc.destroy(self);
    }

    /// Router-index remap: physical residency slot for a logical expert id.
    pub fn slotOf(self: *const TierPlan, layer: usize, expert: u32) u32 {
        return self.inverse[layer * self.n_experts + expert];
    }

    /// Logical expert resident at a physical slot.
    pub fn expertAt(self: *const TierPlan, layer: usize, slot: u32) u32 {
        return self.perm[layer * self.n_experts + slot];
    }

    pub fn tierOf(self: *const TierPlan, layer: usize, expert: u32) Tier {
        return if (self.slotOf(layer, expert) < self.fast_slots[layer]) .fast else .slow;
    }

    /// Published-map consult for one routed expert: O(1) logical -> slot -> tier.
    /// This is the map a fast-path consumer (R) consults per routed pick.
    ///   .hit  — expert is resident in the fast tier at `slot`; gather now.
    ///   .miss — the true expert lives in the slow tier at `slot`. MISS FENCE:
    ///           the consumer waits for those exact bytes (demand fetch or
    ///           demand-join on an in-flight prefetch) before it uses them.
    ///           A miss never substitutes another expert, never drops the pick,
    ///           and never perturbs the router's gather order.
    pub fn resolve(self: *const TierPlan, layer: usize, expert: u32) Resolution {
        const slot = self.slotOf(layer, expert);
        return if (slot < self.fast_slots[layer]) .{ .hit = slot } else .{ .miss = slot };
    }

    /// Router-order gather consult: resolves every routed logical id and writes
    /// one Resolution per pick IN INPUT ORDER — the order the summation must
    /// keep. Returns the fast-tier hit count. The plan permutes residency only;
    /// it never permutes the router's selected set or its order.
    pub fn resolveGather(self: *const TierPlan, layer: usize, expert_ids: []const u32, out: []Resolution) usize {
        std.debug.assert(out.len >= expert_ids.len);
        var hits: usize = 0;
        for (expert_ids, 0..) |e, i| {
            out[i] = self.resolve(layer, e);
            if (out[i] == .hit) hits += 1;
        }
        return hits;
    }
};

/// One resolved pick in the published logical-ID -> residency-slot map.
/// Hardware note (arXiv:2612.10247, Intel Arc Pro B60): the B60 lacks
/// host-memory atomics, so the fence's completion word must live in device
/// memory mapped to host and be polled with an acquire fence (~10 us RTT);
/// do NOT signal via host atomics, and keep the uncore clock up (a parked
/// uncore slows CPU-side steps 30-40%).
pub const Resolution = union(enum) {
    /// Fast-tier residency slot — gather proceeds without waiting.
    hit: u32,
    /// Slow-tier slot of the true expert — the fence point. The bytes at this
    /// slot are authoritative; consuming anything else breaks router parity.
    miss: u32,
};

pub const PlanConfig = struct {
    /// Relative captured-heat improvement required to displace the active plan.
    min_gain: f64 = 0.02,
    /// Minimum profiler updates between emitted plans (anti-thrash).
    min_steps_between: u64 = 32,
    /// Layers whose total heat mass is below this keep natural order (cold layer
    /// where routing has barely been exercised).
    heat_floor: f64 = 1e-6,
};

pub const HotExpertPlanner = struct {
    cfg: PlanConfig = .{},
    seq: u64 = 0,

    /// Compute a candidate plan from current heat. Caller decides via
    /// `shouldEmit` whether to swap it in. `fast_slots[l]` <= n_experts.
    pub fn plan(
        self: *HotExpertPlanner,
        alloc: std.mem.Allocator,
        prof: *const ExpertHeatProfiler,
        fast_slots: []const u32,
    ) !*TierPlan {
        std.debug.assert(fast_slots.len == prof.n_layers);
        const n = prof.n_layers * prof.n_experts;
        var perm = try alloc.alloc(u32, n);
        errdefer alloc.free(perm);
        var inverse = try alloc.alloc(u32, n);
        errdefer alloc.free(inverse);
        var fs = try alloc.alloc(u32, prof.n_layers);
        errdefer alloc.free(fs);

        var captured: f64 = 0.0;
        for (0..prof.n_layers) |l| {
            const cap = @min(fast_slots[l], @as(u32, @intCast(prof.n_experts)));
            fs[l] = cap;
            const row = prof.heatRow(l);
            const mass = prof.layerMass(l);
            const p = perm[l * prof.n_experts .. (l + 1) * prof.n_experts];
            const inv = inverse[l * prof.n_experts .. (l + 1) * prof.n_experts];
            if (mass < self.cfg.heat_floor) {
                // Cold layer: keep natural residency order (no churn on untested
                // distributions). Still a valid bijection.
                for (p, 0..) |*v, i| v.* = @intCast(i);
            } else {
                const cnt = prof.topKIndices(l, p);
                std.debug.assert(cnt == prof.n_experts);
            }
            for (p, 0..) |e, s| inv[e] = @intCast(s);
            for (p[0..cap]) |e| captured += row[e];
        }

        const total_mass = blk: {
            var m: f64 = 0.0;
            for (prof.heat) |h| m += h;
            break :blk m;
        };
        self.seq += 1;
        const tp = try alloc.create(TierPlan);
        tp.* = .{
            .alloc = alloc,
            .n_layers = prof.n_layers,
            .n_experts = prof.n_experts,
            .perm = perm,
            .inverse = inverse,
            .fast_slots = fs,
            .captured = if (total_mass > 1e-9) captured / total_mass else 0.0,
            .emitted_at_update = prof.updates,
            .plan_seq = self.seq,
        };
        return tp;
    }

    /// Fraction of CURRENT heat mass the plan's fast tier would capture —
    /// the plan's fast-tier expert ids re-scored on today's EMA matrix.
    /// A stale plan's score decays as routing drifts off its hot set, which
    /// is what lets `shouldEmit` notice a real distribution shift.
    pub fn capturedNow(prof: *const ExpertHeatProfiler, tp: *const TierPlan) f64 {
        var captured: f64 = 0.0;
        var total: f64 = 0.0;
        for (0..tp.n_layers) |l| {
            const row = prof.heatRow(l);
            for (row, 0..) |h, e| {
                total += h;
                if (tp.slotOf(l, @intCast(e)) < tp.fast_slots[l]) captured += h;
            }
        }
        return if (total > 1e-9) captured / total else 0.0;
    }

    /// Hysteresis gate: emit a new plan only on a real improvement.
    /// Always emits the first plan once the profiler has seen updates.
    pub fn shouldEmit(
        self: *const HotExpertPlanner,
        active: ?*const TierPlan,
        candidate: *const TierPlan,
        prof: *const ExpertHeatProfiler,
    ) bool {
        const active_plan = active orelse return candidate.emitted_at_update > 0;
        const elapsed = candidate.emitted_at_update -| active_plan.emitted_at_update;
        if (elapsed < self.cfg.min_steps_between) return false;
        // fast-slot layout change always replans (e.g. memory pressure event).
        for (0..candidate.n_layers) |l| {
            if (candidate.fast_slots[l] != active_plan.fast_slots[l]) return true;
        }
        const active_now = capturedNow(prof, active_plan);
        const base = @max(active_now, 1e-9);
        return candidate.captured >= base * (1.0 + self.cfg.min_gain);
    }
};

/// Measured fast-tier hit rate of a routing sample under a placement.
/// `slotFn` maps logical expert -> slot; fast iff slot < fast_cap.
/// Used by the simulated residency speedup tests and by live hit-rate
/// telemetry (`MetaController.hotHitEma`).
pub fn hitRate(expert_ids: []const u32, layer: usize, tp: *const TierPlan) f32 {
    if (expert_ids.len == 0) return 0.0;
    var hits: usize = 0;
    for (expert_ids) |e| {
        if (e < tp.n_experts and tp.tierOf(layer, e) == .fast) hits += 1;
    }
    return @as(f32, @floatFromInt(hits)) / @as(f32, @floatFromInt(expert_ids.len));
}

// ================= Astra #4: equal-byte spill replay harness =================
//
// Replays a routed-expert trace through four residency policies under an
// IDENTICAL byte budget so that static / EMA / oracle placement can be priced
// against the natural layout before any double-buffered GPU layer is wired:
//
//   - Every policy owns <= `fast_slots` resident experts per layer plus
//     `transition_slots` in-flight swaps per layer (the double-buffer slot).
//     Bytes are equal by construction; the sim asserts the bound every step.
//   - One serialized DMA channel models the spill link (PCIe/eGPU-class) for
//     16-24 GB single-GPU spills (RTX 5060 Ti / RX 9070 / Arc Pro B60):
//     demand fetches serialize on it, prefetches queue behind it.
//   - MISS FENCING on the link: a demand miss jumps ahead of queued (not yet
//     started) prefetches and demand-joins an in-flight transfer of the same
//     expert, waiting only its remainder. The true expert's bytes always
//     serve the pick — no substitution, no reorder.
//   - Wall = per-event `step_ns` + `hit_ns` per routed pick + exposed fetch
//     wait. Prefetches are hidden when they land before the demand; wrong
//     prefetches still burn link time (counted in prefetch_bytes and able to
//     delay a demand fetch that queues behind an in-flight one).
//
// Policies: `natural` (identity, no replanning), `static_freq` (deployment-
// baked hottest-fit from trace frequency), `ema` (ExpertHeatProfiler +
// hysteresis planner + prefetch transitions), `oracle` (Belady placement:
// demand promotion + lookahead prefetch gated by next-use; an upper bound —
// if even oracle removes <35% of wall vs natural, the mechanism is rejected).

/// One routed layer-call: the layer index and the router's selected expert ids
/// in router order (the gather order a worker must keep, bit-exact).
pub const RouteEvent = struct {
    layer: u16,
    experts: []const u32,
};

/// A recorded prefetch decision to replay verbatim — telemetry replay of a
/// real prefetch schedule, and the deterministic hook for join/fence tests.
pub const ForcedPrefetch = struct {
    /// Issue when the sim reaches this event index (before servicing it).
    at_event: u32,
    layer: u16,
    expert: u32,
    /// Resident to displace at landing; null picks the policy's own victim.
    victim: ?u32 = null,
};

pub const SimConfig = struct {
    n_layers: u32,
    n_experts: u32,
    /// Resident experts per layer — uniform for every policy. Equal bytes:
    /// resident bytes = fast_slots * expert_bytes for everyone.
    fast_slots: u32,
    /// Bytes per expert weight (per layer slice), for link-time conversion.
    expert_bytes: u64,
    /// Serialized-channel bandwidth. One DMA queue: demand and prefetch share.
    link_bytes_per_ns: f64,
    /// Resident gather cost per routed pick (read + add into the sum).
    hit_ns: u64 = 200,
    /// Baseline exposed time per event (non-gather decode work); gives the
    /// link idle time to hide prefetch bytes.
    step_ns: u64 = 0,
    /// In-flight residency swaps per layer (the double-buffered layer).
    transition_slots: u32 = 1,
    /// Global pending-prefetch queue bound.
    max_pending_prefetch: usize = 256,
    /// Latency of one published-slot-map write on the control plane. The map
    /// lives in zero-copy pinned/mapped host memory on a path ISOLATED from
    /// the bulk DMA channel: ~0.40 ms regardless of queue depth, vs ~74 ms
    /// when a map update queues behind spilled-expert transfers on the bulk
    /// stream (vllm#74081 pitfall, relayed via Main 2026-12-14). Charged to
    /// wall only — never to `now`, so the DMA timeline keeps running during a
    /// control write. shortcut: charged per synchronous mutation (plan
    /// publication, demand promotion); per-prefetch designation writes ride
    /// the DMA command submission and cost nothing extra. Revisit with write
    /// coalescing if control_ns ever dominates wall.
    control_ns: u64 = 400_000,
    /// Ferry-style online window gate: a policy prefetch may issue only when
    /// it can complete inside the measured DMA-idle window (w_ema), i.e.
    /// floor(W/T_e) >= 1 for T_e = fetch. A prefetch that cannot hide steals
    /// link time from demand misses and loses to on-demand fetch
    /// (arXiv:2612.14885 Ferry, arXiv:2606.21868 WiSP — brief 2026-12-14).
    prefetch_window_gate: bool = true,
    /// EMA rate for the measured idle window.
    window_alpha: f32 = 0.2,
    /// Oracle prefetch lookahead, in events.
    oracle_lead_events: u32 = 8,
    /// EMA policy knobs.
    ema_alpha: f32 = 0.05,
    ema_min_gain: f64 = 0.02,
    ema_min_steps_between: u64 = 32,
    /// Events between EMA replan evaluations.
    ema_replan_every: u32 = 16,
    /// First EMA replan is allowed after this many events (warmup).
    ema_warmup_events: u32 = 32,
};

/// One-way transfer time of a single expert over the link.
pub fn fetchNs(cfg: SimConfig) u64 {
    return @intFromFloat(@ceil(@as(f64, @floatFromInt(cfg.expert_bytes)) / cfg.link_bytes_per_ns));
}

pub const SpillPolicy = enum { natural, static_freq, ema, oracle };

/// Telemetry a replay reports per policy. `routed = hits + joins + misses`,
/// always — every routed pick is served exactly once with the true expert.
pub const SimStats = struct {
    events: u64 = 0,
    routed: u64 = 0,
    hits: u64 = 0,
    /// Demanded while a prefetch/demand transfer was in flight; waited only
    /// the remainder of the in-flight transfer.
    joins: u64 = 0,
    /// Cold demand fetch — the pick was nowhere on the link.
    misses: u64 = 0,
    prefetch_issued: u64 = 0,
    prefetch_landed: u64 = 0,
    /// Prefetch landed before its first demand — fully hidden bytes.
    prefetch_hidden: u64 = 0,
    /// Pending prefetch cancelled (superseded plan or queue reclaim).
    prefetch_cancelled: u64 = 0,
    /// Landed prefetch evicted or left resident without ever being demanded.
    prefetch_wasted: u64 = 0,
    /// Residency swaps completed (prefetch land + demand-fill promote).
    transitions: u64 = 0,
    /// Demand fetches that also changed residency (oracle Belady promote).
    demand_promotions: u64 = 0,
    /// Replans emitted (EMA policy).
    replans: u64 = 0,
    /// Bytes moved, split by cause. Wrong fetches are counted here, not hidden.
    demand_bytes: u64 = 0,
    prefetch_bytes: u64 = 0,
    /// Sum of exposed fetch waits (demand miss + join remainder).
    exposed_fetch_ns: u64 = 0,
    wall_ns: u64 = 0,
    queue_max_seen: u64 = 0,
    /// Published-map writes on the isolated control path (plan publications +
    /// demand promotions). Charged to wall, never to the DMA channel — the
    /// vllm#74081 pitfall made control-plane.
    control_updates: u64 = 0,
    control_ns: u64 = 0,
    /// Demand-fetch wait attributable to an in-flight PREFETCH ahead of it —
    /// the exact bandwidth wrong prefetches steal from demand misses
    /// (Ferry arXiv:2612.14885 / WiSP arXiv:2606.21868 warnings).
    demand_wait_on_prefetch_ns: u64 = 0,
    /// Policy prefetches refused by the measured idle-window gate.
    prefetch_window_rejects: u64 = 0,
    /// Invariant trips — must stay zero: unrouted serve, capacity breach,
    /// gather-order break. A nonzero value fails the run, not the policy.
    invariant_breaks: u64 = 0,

    pub fn hitRate(self: *const SimStats) f64 {
        if (self.routed == 0) return 0;
        return (@as(f64, @floatFromInt(self.hits)) + @as(f64, @floatFromInt(self.joins))) /
            @as(f64, @floatFromInt(self.routed));
    }

    /// Fraction of `other`'s wall this run removed (negative = regression).
    pub fn wallRemovedVs(self: *const SimStats, other: *const SimStats) f64 {
        if (other.wall_ns == 0) return 0;
        return 1.0 - @as(f64, @floatFromInt(self.wall_ns)) / @as(f64, @floatFromInt(other.wall_ns));
    }
};

const TransferKind = enum { demand, prefetch };

const Transfer = struct {
    layer: u16,
    expert: u32,
    /// Projected completion; only index 0 is actually in flight.
    done_ns: u64,
    kind: TransferKind,
    /// Resident expert displaced when this transfer lands; `none` = fill an
    /// empty slot or serve transient (no promotion).
    victim: u32 = NO_VICTIM,
    /// Landing changes residency (prefetch always; demand only on promote).
    promote: bool = false,
    /// Set when a demand join consumed this transfer mid-flight.
    joined: bool = false,
};

const NO_VICTIM = std.math.maxInt(u32);

/// Deterministic synthetic trace: each layer keeps a `hot_per_layer` hot set
/// and routes `top_k` picks per event, `hot_fraction` of them from the hot
/// set; at `drift_at` every hot set rotates to a fresh deterministic set —
/// the stable-then-shifted shape spill traces take.
pub const TraceSpec = struct {
    n_events: usize,
    top_k: u32 = 8,
    hot_per_layer: u32 = 24,
    hot_fraction: f32 = 0.85,
    drift_at: usize = 0,
    seed: u64 = 0x5eed,
};

pub fn genTrace(alloc: std.mem.Allocator, cfg: SimConfig, spec: TraceSpec) ![]RouteEvent {
    var rng = std.Random.DefaultPrng.init(spec.seed);
    const r = rng.random();
    const L: usize = cfg.n_layers;
    const E: usize = cfg.n_experts;
    const hot_n = @min(spec.hot_per_layer, cfg.n_experts);

    // Two hot-set generations per layer (pre/post drift), disjoint draws.
    var hotsets = try alloc.alloc(u32, 2 * L * hot_n);
    defer alloc.free(hotsets);
    var used = try alloc.alloc(bool, E);
    defer alloc.free(used);
    for (0..2 * L) |gen_l| {
        @memset(used, false);
        const base = gen_l * hot_n;
        var fill: usize = 0;
        while (fill < hot_n) {
            const e = r.uintLessThan(u32, @intCast(E));
            if (used[e]) continue;
            used[e] = true;
            hotsets[base + fill] = e;
            fill += 1;
        }
    }

    const events = try alloc.alloc(RouteEvent, spec.n_events);
    var picked = try alloc.alloc(bool, E);
    defer alloc.free(picked);
    for (events, 0..) |*ev, i| {
        const layer: u16 = @intCast(i % L); // round-robin: every layer once per token
        const gen: usize = if (spec.drift_at != 0 and i >= spec.drift_at) 1 else 0;
        const hot = hotsets[(gen * L + layer) * hot_n ..][0..hot_n];
        const ids = try alloc.alloc(u32, spec.top_k);
        @memset(picked, false);
        var n: usize = 0;
        while (n < spec.top_k) {
            const from_hot = r.float(f32) < spec.hot_fraction;
            const e = if (from_hot) hot[r.uintLessThan(usize, hot_n)] else r.uintLessThan(u32, @intCast(E));
            if (picked[e]) continue; // router picks are distinct
            picked[e] = true;
            ids[n] = e;
            n += 1;
        }
        ev.* = .{ .layer = layer, .experts = ids };
    }
    return events;
}

pub fn freeTrace(alloc: std.mem.Allocator, events: []RouteEvent) void {
    for (events) |ev| alloc.free(ev.experts);
    alloc.free(events);
}

/// The replay harness. One instance per policy run; traces are shared
/// read-only between runs so the byte budget comparison is exactly equal.
pub const SpillSim = struct {
    alloc: std.mem.Allocator,
    cfg: SimConfig,
    events: []const RouteEvent,
    /// Flat CSR next-use index built only for `.oracle` (zero allocations for
    /// `.natural`, `.static_freq`, `.ema`): entries for `(l, e)` live in
    /// `use_data[offsets[k] .. offsets[k + 1]]` with `cursor[k]` pointing at
    /// the first entry >= the current event.
    offsets: []u32 = &.{},
    use_data: []u32 = &.{},
    cursor: []u32 = &.{},
    /// Measured DMA-idle window EMA (ns) — Ferry's W, estimated online from
    /// gaps between demand bytes, seeded at step_ns. The prefetch gate admits
    /// a transfer only when floor(W/T_e) >= 1 for T_e = fetch_ns.
    w_ema: u64 = 0,
    /// When the DMA channel last drained to idle (0 = never observed).
    idle_since: u64 = 0,

    fn indexOf(self: *const SpillSim, l: u16, e: u32) usize {
        return @as(usize, l) * self.cfg.n_experts + e;
    }

    /// Next event index at which (l,e) is routed, or null (never again).
    inline fn nextUse(self: *const SpillSim, l: u16, e: u32) ?u32 {
        const k = self.indexOf(l, e);
        const c = self.cursor[k];
        return if (c < self.offsets[k + 1]) self.use_data[c] else null;
    }

    fn buildUseIndex(alloc: std.mem.Allocator, cfg: SimConfig, events: []const RouteEvent, need_csr: bool) !SpillSim {
        if (!need_csr) {
            return .{ .alloc = alloc, .cfg = cfg, .events = events };
        }
        const n = @as(usize, cfg.n_layers) * cfg.n_experts;
        const offsets = try alloc.alloc(u32, n + 1);
        errdefer alloc.free(offsets);
        @memset(offsets, 0);
        for (events) |ev| {
            const base_off = @as(usize, ev.layer) * cfg.n_experts;
            for (ev.experts) |e| {
                if (e < cfg.n_experts) offsets[base_off + e + 1] += 1;
            }
        }
        for (1..n + 1) |i| offsets[i] += offsets[i - 1];
        const total: usize = offsets[n];
        const use_data = try alloc.alloc(u32, total);
        errdefer alloc.free(use_data);
        const cursor = try alloc.alloc(u32, n);
        errdefer alloc.free(cursor);
        @memcpy(cursor, offsets[0..n]);
        for (events, 0..) |ev, i| {
            const base_off = @as(usize, ev.layer) * cfg.n_experts;
            for (ev.experts) |e| {
                if (e < cfg.n_experts) {
                    const k = base_off + e;
                    use_data[cursor[k]] = @intCast(i);
                    cursor[k] += 1;
                }
            }
        }
        @memcpy(cursor, offsets[0..n]);
        return .{
            .alloc = alloc,
            .cfg = cfg,
            .events = events,
            .offsets = offsets,
            .use_data = use_data,
            .cursor = cursor,
        };
    }

    fn deinitIndex(self: *SpillSim) void {
        if (self.offsets.len > 0) self.alloc.free(self.offsets);
        if (self.use_data.len > 0) self.alloc.free(self.use_data);
        if (self.cursor.len > 0) self.alloc.free(self.cursor);
    }
};

const Resident = struct {
    set: std.bit_set.DynamicBitSet,
    count: u32 = 0,
    /// Prefetch-landed experts not yet demanded — the wasted-fetch ledger.
    fresh: std.bit_set.DynamicBitSet,
};

fn setHas(set: *const std.bit_set.DynamicBitSet, e: u32) bool {
    return set.isSet(@intCast(e));
}

/// Replay `events` under `policy` at `cfg`'s byte budget; `forced` prefetches
/// replay a recorded schedule verbatim (telemetry replay / deterministic
/// join-and-fence tests). Returns per-policy telemetry.
pub fn replay(
    alloc: std.mem.Allocator,
    cfg: SimConfig,
    policy: SpillPolicy,
    events: []const RouteEvent,
    forced: []const ForcedPrefetch,
) !SimStats {
    var sim = try SpillSim.buildUseIndex(alloc, cfg, events, policy == .oracle);
    sim.w_ema = cfg.step_ns; // seed the idle-window estimate at one step
    defer sim.deinitIndex();
    const L: usize = cfg.n_layers;
    const E: usize = cfg.n_experts;
    const cap: u32 = cfg.fast_slots;
    const fetch = fetchNs(cfg);

    var res = try alloc.alloc(Resident, L);
    defer {
        for (res) |*r| {
            r.set.deinit();
            r.fresh.deinit();
        }
        alloc.free(res);
    }
    for (res, 0..) |*r, l| {
        r.* = .{
            .set = try std.bit_set.DynamicBitSet.initEmpty(alloc, E),
            .fresh = try std.bit_set.DynamicBitSet.initEmpty(alloc, E),
        };
        // Baked initial residency, identical bytes for every policy:
        // natural order {0..cap} — static_freq reseats below, oracle/ema keep it.
        for (0..@min(cap, cfg.n_experts)) |e| r.set.set(e);
        r.count = @min(cap, cfg.n_experts);
        _ = l;
    }

    // static_freq: deployment-baked hottest-fit — residency = the trace's top
    // frequency per layer, present from step 0 (the bake is a deployment cost,
    // amortized, so no link time is charged for it).
    if (policy == .static_freq) {
        const counts = try alloc.alloc(u32, L * E);
        defer alloc.free(counts);
        @memset(counts, 0);
        for (events) |ev| {
            const base_off = @as(usize, ev.layer) * E;
            for (ev.experts) |e| {
                if (e < cfg.n_experts) counts[base_off + e] += 1;
            }
        }
        const ids = try alloc.alloc(u32, E);
        defer alloc.free(ids);
        for (0..L) |l| {
            res[l].set.setRangeValue(.{ .start = 0, .end = E }, false);
            res[l].count = 0;
            // order expert ids by use count desc, index asc
            const Order = struct {
                cnt: []const u32,
                fn lt(ctx: @This(), a: u32, b: u32) bool {
                    const la = ctx.cnt[a];
                    const lb = ctx.cnt[b];
                    if (la != lb) return la > lb;
                    return a < b;
                }
            };
            for (ids, 0..) |*v, i| v.* = @intCast(i);
            const off = l * E;
            std.mem.sort(u32, ids, Order{ .cnt = counts[off .. off + E] }, Order.lt);
            for (ids[0..@min(cap, E)]) |e| res[l].set.set(e);
            res[l].count = @min(cap, @as(u32, @intCast(E)));
        }
    }

    // EMA policy state.
    var prof: ?ExpertHeatProfiler = null;
    var planner = HotExpertPlanner{ .cfg = .{
        .min_gain = cfg.ema_min_gain,
        .min_steps_between = cfg.ema_min_steps_between,
    } };
    var active_plan: ?*TierPlan = null;
    var desired = try alloc.alloc(std.bit_set.DynamicBitSet, L);
    var pending = try alloc.alloc(std.ArrayList(u32), L); // experts awaiting issue
    const pending_head = try alloc.alloc(usize, L);
    @memset(pending_head, 0);
    defer {
        if (prof) |*p| p.deinit();
        if (active_plan) |tp| tp.deinit();
        for (desired) |*d| d.deinit();
        for (pending) |*p| p.deinit(alloc);
        alloc.free(desired);
        alloc.free(pending);
        alloc.free(pending_head);
    }
    for (0..L) |l| {
        desired[l] = try std.bit_set.DynamicBitSet.initEmpty(alloc, E);
        pending[l] = .empty;
    }
    if (policy == .ema) {
        prof = try ExpertHeatProfiler.init(alloc, L, E, cfg.ema_alpha);
        // initial desired = the natural starting residency
        for (0..L) |l| for (0..@min(cap, E)) |e| desired[l].set(e);
    }

    var stats = SimStats{ .events = events.len };
    var queue: std.ArrayList(Transfer) = .empty;
    defer queue.deinit(alloc);
    var qidx = try QueueIndex.init(alloc, L, E);
    defer qidx.deinit(alloc);
    var now: u64 = 0;
    var forced_i: usize = 0;
    const caps_buf = try alloc.alloc(u32, L);
    defer alloc.free(caps_buf);
    @memset(caps_buf, cap);

    for (events, 0..) |ev, ei| {
        now += cfg.step_ns;
        const drained = landDue(&queue, &qidx, res, cap, now, &stats);
        if (queue.items.len == 0 and drained > 0) sim.idle_since = drained;

        // Verbatim replay of a recorded prefetch schedule.
        while (forced_i < forced.len and forced[forced_i].at_event == ei) : (forced_i += 1) {
            const fp = forced[forced_i];
            const v = fp.victim orelse NO_VICTIM;
            _ = try issuePrefetch(alloc, cfg, &queue, &qidx, res, fp.layer, fp.expert, v, now, fetch, &stats);
        }

        // Policy-side work for this event (observation, replans, prefetch issue).
        switch (policy) {
            .ema => {
                prof.?.observeRouting(ev.layer, ev.experts);
                if (ei >= cfg.ema_warmup_events and ei % cfg.ema_replan_every == 0) {
                    const cand = try planner.plan(alloc, &prof.?, caps_buf);
                    if (planner.shouldEmit(active_plan, cand, &prof.?)) {
                        if (active_plan) |old| old.deinit();
                        active_plan = cand;
                        stats.replans += 1;
                        controlOp(cfg, &stats); // the published-map write
                        for (0..L) |l| {
                            const p = active_plan.?;
                            desired[l].setRangeValue(.{ .start = 0, .end = E }, false);
                            const top_slice = p.perm[l * E ..][0..@min(cap, @as(u32, @intCast(E)))];
                            for (top_slice) |e2| desired[l].set(e2);
                            // pending transitions = desired \ (resident ∪ in-flight), in plan order
                            pending[l].clearRetainingCapacity();
                            pending_head[l] = 0;
                            for (top_slice) |e2| {
                                if (!setHas(&res[l].set, e2) and !qidx.hasTransfer(@intCast(l), e2))
                                    try pending[l].append(alloc, e2);
                            }
                            cancelUndesired(&queue, &qidx, &desired[l], @intCast(l), fetch, &stats);
                        }
                    } else cand.deinit();
                }
            },
            else => {},
        }

        // Advance use cursors past this event so nextUse() sees only the future.
        if (policy == .oracle) {
            for (ev.experts) |e0| {
                if (e0 >= cfg.n_experts) continue;
                const k = sim.indexOf(ev.layer, e0);
                if (sim.cursor[k] < sim.offsets[k + 1]) sim.cursor[k] += 1;
            }
        }

        // Service the routed picks in router order — gather order preserved
        // end to end; a miss fences on the true expert, never substitutes.
        for (ev.experts) |e| {
            stats.routed += 1;
            if (e >= cfg.n_experts) {
                stats.invariant_breaks += 1;
                continue;
            }
            const r = &res[ev.layer];
            if (setHas(&r.set, e)) {
                if (r.fresh.isSet(e)) {
                    r.fresh.unset(e);
                    stats.prefetch_hidden += 1; // landed prefetch converted a miss into a hit
                }
                stats.hits += 1;
                now += cfg.hit_ns;
                continue;
            }
            var victim: u32 = NO_VICTIM;
            var promote = false;
            if (policy == .oracle) {
                // Belady demand-fill: promote iff some resident's next use is
                // strictly later than the incoming expert's (or a slot is free).
                if (r.count < cap) {
                    promote = true;
                } else {
                    const v = oracleVictim(&sim, &qidx, r, ev.layer);
                    const vu = sim.nextUse(ev.layer, v) orelse NEVER;
                    const eu = sim.nextUse(ev.layer, e) orelse NEVER;
                    if (v != NO_VICTIM and vu > eu) {
                        promote = true;
                        victim = v;
                    }
                }
            } else if (policy == .ema) {
                // Resident-First + selective admission (Ferry 2612.14885): a
                // demanded DESIRED expert promotes for free — the fetch is
                // already exposed, the residency flip is a map write, not
                // bandwidth. A non-desired miss bypasses (no thrash, no cost).
                if (desired[ev.layer].isSet(e)) {
                    if (r.count < cap) {
                        promote = true;
                    } else {
                        const v = emaVictim(&prof.?, &qidx, &res[ev.layer], &desired[ev.layer], ev.layer);
                        if (v != NO_VICTIM) {
                            promote = true;
                            victim = v;
                        }
                    }
                }
            }
            // Ferry's W: sample the DMA-idle window ending at this demand
            // byte. A queue holding only prefetches still counts — the window
            // existed and the prefetches rode it (their cost shows up in
            // demand_wait_on_prefetch_ns when the demand arrives mid-flight).
            if (qidx.demand_count > 0) {
                // Link saturated by demand bytes: the window is zero — decay
                // the estimate toward it (WiSP: prefetch under saturation hurts).
                sim.w_ema = @intFromFloat(@as(f64, @floatFromInt(sim.w_ema)) * (1.0 - cfg.window_alpha));
            } else {
                const w = now -| sim.idle_since;
                if (w > 0)
                    sim.w_ema = @intFromFloat(@as(f64, @floatFromInt(w)) * cfg.window_alpha +
                        @as(f64, @floatFromInt(sim.w_ema)) * (1.0 - cfg.window_alpha));
            }
            const wait = try demandFetch(alloc, &queue, &qidx, ev.layer, e, victim, promote, cfg.expert_bytes, now, fetch, &stats);
            if (promote) controlOp(cfg, &stats); // residency promotion mutates the map
            stats.exposed_fetch_ns += wait;
            now += wait + cfg.hit_ns;
            const drained2 = landDue(&queue, &qidx, res, cap, now, &stats);
            if (queue.items.len == 0 and drained2 > 0) sim.idle_since = drained2;
        }

        // Prefetch issue runs AFTER this event's own demand bytes — a
        // prefetch that starts ahead of a same-step miss becomes Ferry's
        // intra-step collision: the demand fences on its in-flight remainder.
        switch (policy) {
            .ema => {
                // issue pending transitions while the double-buffer slot is free
                for (0..L) |l| {
                    while (pending_head[l] < pending[l].items.len and
                        qidx.layer_residency[l] < cfg.transition_slots and
                        queue.items.len < cfg.max_pending_prefetch)
                    {
                        // Ferry gate: the transfer must complete inside the
                        // measured idle window, floor(W/T_e) >= 1 — else it
                        // steals link time from the next demand miss.
                        const proj = if (queue.items.len == 0) now + fetch else queue.items[queue.items.len - 1].done_ns + fetch;
                        if (cfg.prefetch_window_gate and proj > now + sim.w_ema) {
                            stats.prefetch_window_rejects += 1;
                            break;
                        }
                        const e2 = pending[l].items[pending_head[l]];
                        pending_head[l] += 1;
                        const v = emaVictim(&prof.?, &qidx, &res[l], &desired[l], @intCast(l));
                        if (!try issuePrefetch(alloc, cfg, &queue, &qidx, res, @intCast(l), e2, v, now, fetch, &stats)) break;
                    }
                }
            },
            .oracle => {
                // Lookahead prefetch: for each demand inside the lead window
                // that is not resident or in flight, prefetch it when a Belady
                // victim exists (a resident needed strictly later than e).
                const end = @min(ei + 1 + cfg.oracle_lead_events, events.len);
                for (events[ei + 1 .. end], ei + 1..) |fev, j| {
                    for (fev.experts) |e| {
                        if (e >= cfg.n_experts) continue;
                        if (setHas(&res[fev.layer].set, e)) continue;
                        if (qidx.hasTransfer(fev.layer, e)) continue;
                        if (qidx.layer_residency[fev.layer] >= cfg.transition_slots) break;
                        if (queue.items.len >= cfg.max_pending_prefetch) break;
                        const v = oracleVictim(&sim, &qidx, &res[fev.layer], fev.layer);
                        if (v != NO_VICTIM and (sim.nextUse(fev.layer, v) orelse NEVER) > j)
                            _ = try issuePrefetch(alloc, cfg, &queue, &qidx, res, fev.layer, e, v, now, fetch, &stats);
                    }
                }
            },
            else => {},
        }

        // Equal-byte and serve invariants hold at every event boundary.
        for (res) |*r| {
            if (r.count > cap) stats.invariant_breaks += 1;
        }
    }
    // Every prefetch that landed but was never demanded was a wrong fetch.
    for (res) |*r| stats.prefetch_wasted += @intCast(r.fresh.count());
    if (stats.routed != stats.hits + stats.joins + stats.misses) stats.invariant_breaks += 1;
    stats.wall_ns = now + stats.control_ns; // control path adds wall, not DMA time
    return stats;
}

const NEVER = std.math.maxInt(u32);

/// O(1) sidecar index for the serialized DMA transfer queue: replaces
/// O(Q) transfer membership, per-layer in-flight residency counts,
/// demand-busy checks, and O(fast_slots * Q) victim commitment scans.
const QueueIndex = struct {
    n_experts: usize,
    inflight: std.bit_set.DynamicBitSet,
    layer_residency: []u32,
    victim_refs: []u16,
    demand_count: u32 = 0,

    fn init(alloc: std.mem.Allocator, n_layers: usize, n_experts: usize) !QueueIndex {
        const total = n_layers * n_experts;
        var inflight = try std.bit_set.DynamicBitSet.initEmpty(alloc, total);
        errdefer inflight.deinit();
        const layer_residency = try alloc.alloc(u32, n_layers);
        errdefer alloc.free(layer_residency);
        @memset(layer_residency, 0);
        const victim_refs = try alloc.alloc(u16, total);
        @memset(victim_refs, 0);
        return .{
            .n_experts = n_experts,
            .inflight = inflight,
            .layer_residency = layer_residency,
            .victim_refs = victim_refs,
        };
    }

    fn deinit(self: *QueueIndex, alloc: std.mem.Allocator) void {
        self.inflight.deinit();
        alloc.free(self.layer_residency);
        alloc.free(self.victim_refs);
    }

    inline fn key(self: *const QueueIndex, layer: u16, e: u32) usize {
        return @as(usize, layer) * self.n_experts + e;
    }

    inline fn hasTransfer(self: *const QueueIndex, layer: u16, e: u32) bool {
        return self.inflight.isSet(self.key(layer, e));
    }

    inline fn victimCommitted(self: *const QueueIndex, layer: u16, v: u32) bool {
        return self.victim_refs[self.key(layer, v)] > 0;
    }

    inline fn onPush(self: *QueueIndex, t: Transfer) void {
        self.inflight.set(self.key(t.layer, t.expert));
        if (t.kind == .prefetch or t.promote) self.layer_residency[t.layer] += 1;
        if (t.kind == .demand) self.demand_count += 1;
        if (t.victim != NO_VICTIM) self.victim_refs[self.key(t.layer, t.victim)] += 1;
    }

    inline fn onRemove(self: *QueueIndex, t: Transfer) void {
        self.inflight.unset(self.key(t.layer, t.expert));
        if (t.kind == .prefetch or t.promote) self.layer_residency[t.layer] -= 1;
        if (t.kind == .demand) self.demand_count -= 1;
        if (t.victim != NO_VICTIM) self.victim_refs[self.key(t.layer, t.victim)] -= 1;
    }
};

fn findTransfer(q: []const Transfer, qidx: *const QueueIndex, layer: u16, e: u32) ?usize {
    if (!qidx.hasTransfer(layer, e)) return null;
    for (q, 0..) |t, i| {
        if (t.layer == layer and t.expert == e) return i;
    }
    return null;
}

/// Re-project pending done times after a queue reorder; index 0 is in flight
/// and already owns its completion time.
fn retimeFrom(q: []Transfer, from: usize, fetch: u64) void {
    if (from >= q.len) return;
    for (q[from..], from..) |*t, i| t.done_ns = q[i - 1].done_ns + fetch;
}

/// Apply one completed transfer's residency change. A refused add (layer full,
/// committed victim already gone) counts as a wrong fetch, not a crash.
fn applySwap(r: *Resident, cap: u32, t: Transfer, stats: *SimStats) void {
    var displaced = false;
    if (t.victim != NO_VICTIM and r.set.isSet(t.victim)) {
        if (r.fresh.isSet(t.victim)) stats.prefetch_wasted += 1;
        r.fresh.unset(t.victim);
        r.set.unset(t.victim);
        r.count -= 1;
        displaced = true;
    }
    if (!r.set.isSet(t.expert) and (displaced or r.count < cap)) {
        r.set.set(t.expert);
        r.count += 1;
        if (t.kind == .prefetch and !t.joined) r.fresh.set(t.expert);
    } else if (t.kind == .prefetch and !r.set.isSet(t.expert)) {
        stats.prefetch_wasted += 1;
    }
}

/// Land every transfer whose completion time has passed, front of queue
/// first. Returns the newest landed done time (0 when nothing landed).
fn landDue(
    queue: *std.ArrayList(Transfer),
    qidx: *QueueIndex,
    res: []Resident,
    cap: u32,
    now: u64,
    stats: *SimStats,
) u64 {
    var last: u64 = 0;
    var landed: usize = 0;
    while (landed < queue.items.len and queue.items[landed].done_ns <= now) : (landed += 1) {
        const t = queue.items[landed];
        qidx.onRemove(t);
        last = t.done_ns;
        const r = &res[t.layer];
        if (t.kind == .prefetch) stats.prefetch_landed += 1;
        if (t.promote) {
            stats.transitions += 1;
            if (t.kind == .demand) stats.demand_promotions += 1;
            applySwap(r, cap, t, stats);
        }
    }
    if (landed > 0) {
        queue.replaceRangeAssumeCapacity(0, landed, &.{});
    }
    return last;
}

/// One published-slot-map write on the isolated control path — never queued
/// on the bulk DMA channel (vllm#74081).
fn controlOp(cfg: SimConfig, stats: *SimStats) void {
    stats.control_updates += 1;
    stats.control_ns += cfg.control_ns;
}

/// Issue a residency-transition prefetch. Gated by the layer's free
/// transition slot and the global queue bound; appends at the tail of the
/// serialized channel. Returns false when the transfer could not be queued.
fn issuePrefetch(
    alloc: std.mem.Allocator,
    cfg: SimConfig,
    queue: *std.ArrayList(Transfer),
    qidx: *QueueIndex,
    res: []Resident,
    layer: u16,
    e: u32,
    victim: u32,
    now: u64,
    fetch: u64,
    stats: *SimStats,
) !bool {
    if (e >= cfg.n_experts) return false;
    const r = &res[layer];
    if (setHas(&r.set, e)) return false;
    if (qidx.hasTransfer(layer, e)) return false;
    if (qidx.layer_residency[layer] >= cfg.transition_slots) return false;
    if (queue.items.len >= cfg.max_pending_prefetch) return false;
    var v = victim;
    if (v == NO_VICTIM and r.count >= cfg.fast_slots) v = defaultVictim(qidx, r, layer, e);
    if (v != NO_VICTIM and !setHas(&r.set, v)) v = NO_VICTIM;
    const done = if (queue.items.len == 0) now + fetch else queue.items[queue.items.len - 1].done_ns + fetch;
    const t = Transfer{
        .layer = layer,
        .expert = e,
        .done_ns = done,
        .kind = .prefetch,
        .promote = true,
        .victim = v,
    };
    try queue.append(alloc, t);
    qidx.onPush(t);
    stats.prefetch_issued += 1;
    stats.prefetch_bytes += cfg.expert_bytes;
    if (queue.items.len > stats.queue_max_seen) stats.queue_max_seen = @intCast(queue.items.len);
    return true;
}

/// Demand-fetch the true expert: join an in-flight/pending transfer (waiting
/// only its remainder) or enqueue a new demand transfer ahead of pending
/// prefetches. Returns the exposed wait in ns.
fn demandFetch(
    alloc: std.mem.Allocator,
    queue: *std.ArrayList(Transfer),
    qidx: *QueueIndex,
    layer: u16,
    e: u32,
    victim: u32,
    promote: bool,
    expert_bytes: u64,
    now: u64,
    fetch: u64,
    stats: *SimStats,
) !u64 {
    if (findTransfer(queue.items, qidx, layer, e)) |pos| {
        if (pos > 1) {
            // MISS-FENCE priority: the demand pulls ahead of queued prefetches.
            const tmp = queue.items[pos];
            std.mem.copyBackwards(Transfer, queue.items[2 .. pos + 1], queue.items[1..pos]);
            queue.items[1] = tmp;
            queue.items[1].done_ns = queue.items[0].done_ns + fetch;
            retimeFrom(queue.items, 2, fetch);
        }
        const idx = @min(pos, 1);
        queue.items[idx].joined = true;
        stats.joins += 1;
        const wait = queue.items[idx].done_ns -| now;
        if (idx == 1 and queue.items[0].kind == .prefetch)
            stats.demand_wait_on_prefetch_ns += @min(wait, queue.items[0].done_ns -| now);
        return wait;
    }
    // enqueue behind the in-flight transfer and earlier demands, ahead of prefetch
    var pos: usize = 1;
    while (pos < queue.items.len and queue.items[pos].kind == .demand) pos += 1;
    pos = @min(pos, queue.items.len);
    const start: u64 = if (pos == 0) now else queue.items[pos - 1].done_ns;
    const t = Transfer{
        .layer = layer,
        .expert = e,
        .done_ns = start + fetch,
        .kind = .demand,
        .promote = promote,
        .victim = victim,
    };
    try queue.insert(alloc, pos, t);
    qidx.onPush(t);
    retimeFrom(queue.items, pos + 1, fetch);
    stats.misses += 1;
    stats.demand_bytes += expert_bytes;
    if (queue.items.len > stats.queue_max_seen) stats.queue_max_seen = @intCast(queue.items.len);
    const wait = start + fetch - now;
    if (queue.items.len > 1 and queue.items[0].kind == .prefetch)
        stats.demand_wait_on_prefetch_ns += @min(wait, queue.items[0].done_ns -| now);
    return wait;
}

/// Cancel pending (not in-flight) prefetches for `layer` whose expert left
/// the desired residency set; freed queue space is retimed.
fn cancelUndesired(
    queue: *std.ArrayList(Transfer),
    qidx: *QueueIndex,
    desired: *const std.bit_set.DynamicBitSet,
    layer: u16,
    fetch: u64,
    stats: *SimStats,
) void {
    if (queue.items.len <= 1 or qidx.layer_residency[layer] == 0) return;
    var write_i: usize = 1;
    for (queue.items[1..]) |t| {
        if (t.kind == .prefetch and t.layer == layer and !desired.isSet(t.expert)) {
            qidx.onRemove(t);
            stats.prefetch_cancelled += 1;
            continue;
        }
        queue.items[write_i] = t;
        write_i += 1;
    }
    if (write_i < queue.items.len) {
        queue.items.len = write_i;
        retimeFrom(queue.items, 1, fetch);
    }
}

/// Deterministic fallback victim: first resident (index order) that is not the
/// incoming expert and not already a committed victim.
fn defaultVictim(qidx: *const QueueIndex, r: *const Resident, layer: u16, e: u32) u32 {
    var it = r.set.iterator(.{});
    while (it.next()) |v| {
        const vu: u32 = @intCast(v);
        if (vu != e and !qidx.victimCommitted(layer, vu)) return vu;
    }
    return NO_VICTIM;
}

/// EMA victim: lowest-heat resident outside the desired set.
fn emaVictim(
    prof: *const ExpertHeatProfiler,
    qidx: *const QueueIndex,
    r: *const Resident,
    desired: *const std.bit_set.DynamicBitSet,
    layer: u16,
) u32 {
    const row = prof.heatRow(layer);
    var best: u32 = NO_VICTIM;
    var bh: f32 = std.math.inf(f32);
    var it = r.set.iterator(.{});
    while (it.next()) |v| {
        const vu: u32 = @intCast(v);
        if (desired.isSet(v)) continue;
        if (qidx.victimCommitted(layer, vu)) continue;
        if (row[v] < bh) {
            bh = row[v];
            best = vu;
        }
    }
    return best;
}

/// Belady victim: resident with the farthest next use (never-again is best).
fn oracleVictim(sim: *SpillSim, qidx: *const QueueIndex, r: *const Resident, layer: u16) u32 {
    var best: u32 = NO_VICTIM;
    var best_use: u32 = 0;
    var it = r.set.iterator(.{});
    while (it.next()) |v| {
        const vu: u32 = @intCast(v);
        if (qidx.victimCommitted(layer, vu)) continue;
        const nu = sim.nextUse(layer, vu) orelse NEVER;
        if (nu > best_use) {
            best_use = nu;
            best = vu;
        }
    }
    return best;
}

const testing = std.testing;

fn feedUniform(prof: *ExpertHeatProfiler, steps: usize, layer: usize, hot: []const u32) void {
    for (0..steps) |_| prof.observeRouting(layer, hot);
}

test "EMA heat: routed experts converge to 1, unrouted stay near 0" {
    var prof = try ExpertHeatProfiler.init(testing.allocator, 2, 8, 0.1);
    defer prof.deinit();
    feedUniform(&prof, 60, 0, &.{ 1, 3, 5 });
    const row = prof.heatRow(0);
    try testing.expect(row[1] > 0.9 and row[3] > 0.9 and row[5] > 0.9);
    try testing.expect(row[0] < 1e-6 and row[7] < 1e-6);
    // untouched layer stays zero
    try testing.expectApproxEqAbs(@as(f32, 0), prof.heatRow(1)[4], 1e-9);
    try testing.expectEqual(@as(u64, 60), prof.updates);
}

test "EMA heat: tracks a drift in routing distribution" {
    var prof = try ExpertHeatProfiler.init(testing.allocator, 1, 8, 0.1);
    defer prof.deinit();
    feedUniform(&prof, 60, 0, &.{0});
    feedUniform(&prof, 60, 0, &.{7});
    const row = prof.heatRow(0);
    try testing.expect(row[7] > 0.9);
    try testing.expect(row[0] < 0.01); // old hot expert decayed away
}

test "topKIndices: heat-desc order with deterministic index tie-break" {
    var prof = try ExpertHeatProfiler.init(testing.allocator, 1, 8, 0.2);
    defer prof.deinit();
    feedUniform(&prof, 30, 0, &.{ 5, 2 });
    feedUniform(&prof, 2, 0, &.{0}); // brief rival bump: 0 gets ~0.36, 2/5 stay ~0.64
    var out: [8]u32 = undefined;
    const n = prof.topKIndices(0, &out);
    try testing.expectEqual(@as(usize, 8), n);
    // 2 and 5 tie on mass -> lower index first; 0 third; index-sorted tail.
    try testing.expectEqual(@as(u32, 2), out[0]);
    try testing.expectEqual(@as(u32, 5), out[1]);
    try testing.expectEqual(@as(u32, 0), out[2]);
    const row = prof.heatRow(0);
    const tail = out[3..];
    for (tail[1..], tail[0 .. tail.len - 1]) |a, b| {
        if (row[a] == row[b]) try testing.expect(a > b);
    }
}

test "planner: perm is a bijection and hottest experts occupy fast slots" {
    var prof = try ExpertHeatProfiler.init(testing.allocator, 2, 16, 0.15);
    defer prof.deinit();
    feedUniform(&prof, 80, 0, &.{ 9, 4, 14, 1 });
    feedUniform(&prof, 80, 1, &.{ 2, 6 });

    var planner = HotExpertPlanner{};
    const caps = [_]u32{ 4, 4 };
    const tp = try planner.plan(testing.allocator, &prof, &caps);
    defer tp.deinit();

    // bijection: perm[inverse[e]] == e for every expert
    for (0..2) |l| {
        var seen: [16]bool = @splat(false);
        for (0..16) |s| {
            const e = tp.expertAt(l, @intCast(s));
            try testing.expect(!seen[e]);
            seen[e] = true;
            try testing.expectEqual(@as(u32, @intCast(s)), tp.slotOf(l, e));
        }
    }
    // layer 0's four hot experts are exactly its fast tier
    for ([_]u32{ 9, 4, 14, 1 }) |e|
        try testing.expectEqual(Tier.fast, tp.tierOf(0, e));
    for ([_]u32{ 0, 3, 5, 7, 8, 10, 11, 12, 13, 15 }) |e|
        try testing.expectEqual(Tier.slow, tp.tierOf(0, e));
    // layer 1 has only 2 hot — hottest 4 slots include them plus 2 by-mass
    try testing.expectEqual(Tier.fast, tp.tierOf(1, 2));
    try testing.expectEqual(Tier.fast, tp.tierOf(1, 6));
    // captured mass: layer0 hot mass + layer1 all mass / total
    try testing.expect(tp.captured > 0.5);
}

test "lossless remap: residency permutation preserves logical gather (parity by construction)" {
    // Models the worker-side apply: weights land in residency order perm[],
    // router emits logical id e -> reads residency[slotOf(e)] -> same weight.
    var prof = try ExpertHeatProfiler.init(testing.allocator, 1, 8, 0.2);
    defer prof.deinit();
    feedUniform(&prof, 40, 0, &.{ 6, 1, 4 });

    var planner = HotExpertPlanner{};
    const caps = [_]u32{4};
    const tp = try planner.plan(testing.allocator, &prof, &caps);
    defer tp.deinit();

    // logical weight "checksums" (never touched by the planner — index maps only)
    const weight_tag = [8]u32{ 100, 101, 102, 103, 104, 105, 106, 107 };
    var residency: [8]u32 = undefined;
    for (0..8) |s| residency[s] = weight_tag[tp.expertAt(0, @intCast(s))];
    // every routed logical expert gathers its identical weight
    for (0..8) |e| {
        const slot = tp.slotOf(0, @intCast(e));
        try testing.expectEqual(weight_tag[e], residency[slot]);
    }
}

test "hysteresis: first plan emits, small wobble suppressed, real shift replans" {
    var prof = try ExpertHeatProfiler.init(testing.allocator, 1, 8, 0.1);
    defer prof.deinit();
    var planner = HotExpertPlanner{ .cfg = .{ .min_gain = 0.05, .min_steps_between = 8 } };
    const caps = [_]u32{3};

    const p1 = try planner.plan(testing.allocator, &prof, &caps);
    defer p1.deinit();
    try testing.expect(!planner.shouldEmit(null, p1, &prof)); // nothing observed yet

    feedUniform(&prof, 40, 0, &.{ 1, 2, 3 });
    const p2 = try planner.plan(testing.allocator, &prof, &caps);
    defer p2.deinit();
    try testing.expect(planner.shouldEmit(null, p2, &prof)); // first real plan
    const active = p2;

    // small wobble: same hot set + occasional cold pick -> captured heat barely moves
    for (0..20) |i| {
        if (i % 4 == 0) prof.observeRouting(0, &.{1}) else prof.observeRouting(0, &.{ 1, 2, 3 });
    }
    const p3 = try planner.plan(testing.allocator, &prof, &caps);
    defer p3.deinit();
    try testing.expect(!planner.shouldEmit(active, p3, &prof));

    // real shift: new hot set -> captured heat jumps
    feedUniform(&prof, 60, 0, &.{ 5, 6, 7 });
    const p4 = try planner.plan(testing.allocator, &prof, &caps);
    defer p4.deinit();
    try testing.expect(planner.shouldEmit(active, p4, &prof));
    // fast-slot budget change always replans
    const caps2 = [_]u32{2};
    const p5 = try planner.plan(testing.allocator, &prof, &caps2);
    defer p5.deinit();
    try testing.expect(planner.shouldEmit(active, p5, &prof));
}

test "simulated MoE residency: heat placement beats natural order (hit-rate + modeled latency)" {
    // 8 layers x 64 experts, top-4 routing, 8 true hot experts per layer in
    // scattered positions — mirrors Qwen/DeepSeek-scale MoE widths.
    const L = 8;
    const E = 64;
    const FAST = 16; // 25% VRAM residency budget per layer
    var prof = try ExpertHeatProfiler.init(testing.allocator, L, E, 0.05);
    defer prof.deinit();

    // deterministic traffic: hot experts per layer + a rotating cold tail
    var hot: [L][4]u32 = undefined;
    for (0..L) |l| {
        hot[l] = .{
            @intCast((l * 17 + 11) % E),
            @intCast((l * 23 + 29) % E),
            @intCast((l * 31 + 47) % E),
            @intCast((l * 7 + 53) % E),
        };
    }
    // 200 steps: 80% of picks come from the hot set, 20% spread over cold experts
    var step: usize = 0;
    while (step < 200) : (step += 1) {
        for (0..L) |l| {
            var ids: [4]u32 = undefined;
            for (0..3) |k| ids[k] = hot[l][(step + k) % 4];
            ids[3] = @intCast((step * 13 + l * 5) % E); // cold tail pick
            prof.observeRouting(l, &ids);
        }
    }

    var planner = HotExpertPlanner{};
    var caps: [L]u32 = @splat(FAST);
    const tp = try planner.plan(testing.allocator, &prof, &caps);
    defer tp.deinit();

    // measure hit rate on a fresh traffic window under (a) natural order
    // (slot = logical id) and (b) the heat plan.
    var nat_hits: usize = 0;
    var plan_hits: usize = 0;
    var routed_total: usize = 0;
    step = 0;
    while (step < 100) : (step += 1) {
        for (0..L) |l| {
            var ids: [4]u32 = undefined;
            for (0..3) |k| ids[k] = hot[l][(step + k) % 4];
            ids[3] = @intCast((step * 13 + l * 5) % E);
            routed_total += 4;
            for (ids) |e| {
                if (e < FAST) nat_hits += 1; // natural placement
                if (tp.tierOf(l, e) == .fast) plan_hits += 1;
            }
        }
    }
    const nat_rate = @as(f64, @floatFromInt(nat_hits)) / @as(f64, @floatFromInt(routed_total));
    const plan_rate = @as(f64, @floatFromInt(plan_hits)) / @as(f64, @floatFromInt(routed_total));

    // modeled expert-fetch latency: fast tier 1.0, slow tier 6.0 (VRAM vs
    // host-RAM pull, conservative for PCIe spill)
    const nat_lat = 1.0 * nat_rate + 6.0 * (1.0 - nat_rate);
    const plan_lat = 1.0 * plan_rate + 6.0 * (1.0 - plan_rate);

    try testing.expect(plan_rate > nat_rate + 0.35); // decisive hit-rate gain
    try testing.expect(plan_lat < nat_lat * 0.65); // >35% modeled latency cut
    try testing.expect(tp.captured > 0.6);
}

test "hitRate helper agrees with tierOf accounting" {
    var prof = try ExpertHeatProfiler.init(testing.allocator, 1, 8, 0.2);
    defer prof.deinit();
    feedUniform(&prof, 40, 0, &.{ 0, 7 });
    var planner = HotExpertPlanner{};
    const caps = [_]u32{4};
    const tp = try planner.plan(testing.allocator, &prof, &caps);
    defer tp.deinit();
    // fast tier = {0,7} + two lowest-index zero-heat experts {1,2};
    // ids {0,7,3,5} -> exactly the two hot picks hit.
    const ids = [_]u32{ 0, 7, 3, 5 };
    try testing.expectApproxEqAbs(@as(f32, 0.5), hitRate(&ids, 0, tp), 1e-6);
}

// ---------------- Astra #4 tests: map, fence, harness, invariants ----------------

test "published map: resolve/resolveGather preserve router order and fence misses" {
    var prof = try ExpertHeatProfiler.init(testing.allocator, 1, 8, 0.2);
    defer prof.deinit();
    feedUniform(&prof, 40, 0, &.{ 6, 1, 4 });
    var planner = HotExpertPlanner{};
    const caps = [_]u32{4};
    const tp = try planner.plan(testing.allocator, &prof, &caps);
    defer tp.deinit();

    // fast tier = {1,4,6} + lowest-index zero-heat expert {0}
    const ids = [_]u32{ 7, 6, 3, 1 }; // router order; 6,1 fast — 7,3 slow
    var out: [4]Resolution = undefined;
    const hits = tp.resolveGather(0, &ids, &out);
    try testing.expectEqual(@as(usize, 2), hits);
    for (ids, 0..) |e, i| {
        const slot = switch (out[i]) {
            .hit => |s| s,
            .miss => |s| s,
        };
        try testing.expectEqual(tp.slotOf(0, e), slot); // same map, same slot
        try testing.expectEqual(tp.tierOf(0, e) == .fast, out[i] == .hit);
    }
    // a slow-tier resolution carries the true expert's slow slot — the fence
    // point the consumer waits on; it never names another expert.
    try testing.expect(out[0] == .miss and out[2] == .miss);
    try testing.expectEqual(tp.slotOf(0, 7), out[0].miss);
}

test "bit-exact gather: permuted residency serves identical bytes in router order" {
    var prof = try ExpertHeatProfiler.init(testing.allocator, 1, 8, 0.2);
    defer prof.deinit();
    feedUniform(&prof, 60, 0, &.{ 2, 5, 7 });
    var planner = HotExpertPlanner{};
    const caps = [_]u32{3};
    const tp = try planner.plan(testing.allocator, &prof, &caps);
    defer tp.deinit();

    // Stand-in for expert weight bytes: any plan must serve these exactly.
    const weight = [8]u64{ 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7 };
    const score = [8]f32{ 0, 0, 0.4, 0, 0, 0.35, 0, 0.25 };
    const routed = [_]u32{ 5, 7, 2 }; // router order (score-ranked)
    var residency: [8]u64 = undefined;
    for (0..8) |s| residency[s] = weight[tp.expertAt(0, @intCast(s))];

    var gathered: [3]u64 = undefined;
    var res: [3]Resolution = undefined;
    _ = tp.resolveGather(0, &routed, &res);
    for (routed, 0..) |_, i| {
        const slot = switch (res[i]) {
            .hit => |s| s,
            .miss => |s| s,
        };
        gathered[i] = residency[slot];
    }
    for (routed, 0..) |e, i| try testing.expectEqual(weight[e], gathered[i]);

    // Summation invariant: score-weighted sum in emit order is identical to
    // the unpermuted reference — order and bytes both survive permutation.
    var sum_plan: f64 = 0;
    var sum_ref: f64 = 0;
    for (routed, 0..) |e, i| {
        sum_plan += score[e] * @as(f64, @floatFromInt(gathered[i]));
        sum_ref += score[e] * @as(f64, @floatFromInt(weight[e]));
    }
    try testing.expectEqual(sum_ref, sum_plan);
}

test "plan publication: a pinned plan stays stable while a newer plan exists" {
    // Consumers pin a TierPlan for a request/step; emitting a new plan must
    // not mutate the pinned map (fences resolve against one consistent map).
    var prof = try ExpertHeatProfiler.init(testing.allocator, 1, 8, 0.1);
    defer prof.deinit();
    var planner = HotExpertPlanner{ .cfg = .{ .min_gain = 0.0, .min_steps_between = 1 } };
    const caps = [_]u32{3};
    feedUniform(&prof, 40, 0, &.{ 1, 2, 3 });
    const p1 = try planner.plan(testing.allocator, &prof, &caps);
    defer p1.deinit();
    const slot_before = p1.slotOf(0, 7);
    feedUniform(&prof, 60, 0, &.{ 4, 5, 6 });
    const p2 = try planner.plan(testing.allocator, &prof, &caps);
    defer p2.deinit();
    try testing.expect(p2.plan_seq > p1.plan_seq);
    try testing.expectEqual(slot_before, p1.slotOf(0, 7)); // pinned map unchanged
}

fn tinySpillCfg() SimConfig {
    return .{
        .n_layers = 1,
        .n_experts = 8,
        .fast_slots = 2,
        .expert_bytes = 1_000_000,
        .link_bytes_per_ns = 10.0, // fetch = 100_000 ns
        .hit_ns = 5,
        .step_ns = 0,
    };
}

fn oneLayerEvents(comptime rows: []const []const u32) [rows.len]RouteEvent {
    var evs: [rows.len]RouteEvent = undefined;
    for (rows, 0..) |ids, i| evs[i] = .{ .layer = 0, .experts = ids };
    return evs;
}

test "replay: demand-join fences on an in-flight prefetch (remainder wait only)" {
    const cfg = tinySpillCfg();
    const r0 = [_]u32{0};
    const r1 = [_]u32{3};
    const r2 = [_]u32{7};
    const events = oneLayerEvents(&.{ &r0, &r1, &r2 });
    // prefetch e3 (evict e0) issued at event 0; still in flight at event 1.
    const forced = [_]ForcedPrefetch{.{ .at_event = 0, .layer = 0, .expert = 3, .victim = 0 }};
    const stats = try replay(testing.allocator, cfg, .natural, &events, &forced);
    try testing.expectEqual(@as(u64, 0), stats.invariant_breaks);
    try testing.expectEqual(@as(u64, 3), stats.routed);
    try testing.expectEqual(@as(u64, 1), stats.hits); // e0 resident
    try testing.expectEqual(@as(u64, 1), stats.joins); // e3 demand-joined the prefetch
    try testing.expectEqual(@as(u64, 1), stats.misses); // e7 cold
    try testing.expectEqual(@as(u64, 1), stats.prefetch_issued);
    try testing.expectEqual(@as(u64, 1), stats.prefetch_landed);
    // join wait = remainder of the in-flight transfer, not a fresh fetch.
    try testing.expect(stats.exposed_fetch_ns < 2 * fetchNs(cfg));
    // e7 paid the full fetch behind nothing queued (prefetch landed first).
    try testing.expect(stats.wall_ns == stats.exposed_fetch_ns + 3 * cfg.hit_ns);
}

test "replay: miss-fence never substitutes — every routed pick served its true expert" {
    const cfg = tinySpillCfg();
    const r0 = [_]u32{ 5, 6, 7 }; // all cold under natural (res={0,1})
    const events = oneLayerEvents(&.{&r0});
    const stats = try replay(testing.allocator, cfg, .natural, &events, &.{});
    try testing.expectEqual(@as(u64, 0), stats.invariant_breaks);
    try testing.expectEqual(@as(u64, 3), stats.misses);
    try testing.expectEqual(@as(u64, 0), stats.hits + stats.joins);
    // three serialized demand fetches: exposed = 3 full fetches
    try testing.expectEqual(3 * fetchNs(cfg), stats.exposed_fetch_ns);
}

test "replay: capacity invariant holds and queue-bounded prefetch back-pressures" {
    var cfg = tinySpillCfg();
    cfg.transition_slots = 1;
    cfg.max_pending_prefetch = 2;
    const r0 = [_]u32{0};
    const events = oneLayerEvents(&.{&r0});
    // four forced prefetches at event 0: only transition_slots+queue slots exist
    const forced = [_]ForcedPrefetch{
        .{ .at_event = 0, .layer = 0, .expert = 3, .victim = 0 },
        .{ .at_event = 0, .layer = 0, .expert = 4, .victim = 1 },
        .{ .at_event = 0, .layer = 0, .expert = 5, .victim = 0 },
        .{ .at_event = 0, .layer = 0, .expert = 6, .victim = 1 },
    };
    const stats = try replay(testing.allocator, cfg, .natural, &events, &forced);
    try testing.expectEqual(@as(u64, 0), stats.invariant_breaks);
    try testing.expect(stats.prefetch_issued < forced.len); // back-pressured
    try testing.expect(stats.queue_max_seen <= cfg.max_pending_prefetch);
}

test "replay: equal-byte policies — oracle bounds, ema beats natural on stable skew" {
    const cfg = SimConfig{
        .n_layers = 4,
        .n_experts = 64,
        .fast_slots = 16,
        .expert_bytes = 8_000_000,
        .link_bytes_per_ns = 8.0, // fetch = 1_000_000 ns
        .hit_ns = 200,
        .step_ns = 50_000,
        .ema_alpha = 0.2,
        .ema_min_gain = 0.02,
        .ema_min_steps_between = 8,
        .ema_replan_every = 8,
        .ema_warmup_events = 16,
        .oracle_lead_events = 6,
    };
    const spec = TraceSpec{ .n_events = 800, .top_k = 4, .hot_per_layer = 10, .hot_fraction = 0.9, .seed = 42 };
    const events = try genTrace(testing.allocator, cfg, spec);
    defer freeTrace(testing.allocator, events);

    const nat = try replay(testing.allocator, cfg, .natural, events, &.{});
    const sta = try replay(testing.allocator, cfg, .static_freq, events, &.{});
    const ema = try replay(testing.allocator, cfg, .ema, events, &.{});
    const ora = try replay(testing.allocator, cfg, .oracle, events, &.{});

    for ([_]SimStats{ nat, sta, ema, ora }) |s| {
        try testing.expectEqual(@as(u64, 0), s.invariant_breaks);
        try testing.expectEqual(@as(u64, spec.n_events * spec.top_k), s.routed);
    }
    try testing.expect(sta.hitRate() > nat.hitRate()); // baked hottest-fit works
    try testing.expect(ema.hitRate() > nat.hitRate()); // online placement works
    try testing.expect(ora.misses <= ema.misses); // Belady bounds misses
    try testing.expect(ora.wall_ns <= ema.wall_ns); // and wall, here
    try testing.expect(ema.replans > 0); // the planner actually re-planned
}

test "replay: spilled-MoE shape — 256 experts top-8 on a 16-24GB-class spill budget" {
    // Qwen4-class: 40 MoE layers, 256 experts, 8 routed. A 16-24 GB card keeps
    // ~40% of the expert set resident; the rest spills over a PCIe-class link.
    const cfg = SimConfig{
        .n_layers = 40,
        .n_experts = 256,
        .fast_slots = 96,
        .expert_bytes = 6_000_000, // ~6 MiB expert slice
        .link_bytes_per_ns = 32.0, // ~32 GB/s eGPU/PCIe link -> ~187.5us fetch
        .hit_ns = 400,
        .step_ns = 200_000, // ~0.2 ms exposed compute per layer-call
        .ema_alpha = 0.1,
        .ema_min_steps_between = 16,
        .ema_replan_every = 16,
        .ema_warmup_events = 80,
        .oracle_lead_events = 8,
    };
    const spec = TraceSpec{ .n_events = 2_400, .top_k = 8, .hot_per_layer = 64, .hot_fraction = 0.9, .seed = 7 };
    const events = try genTrace(testing.allocator, cfg, spec);
    defer freeTrace(testing.allocator, events);

    const nat = try replay(testing.allocator, cfg, .natural, events, &.{});
    const sta = try replay(testing.allocator, cfg, .static_freq, events, &.{});
    const ema = try replay(testing.allocator, cfg, .ema, events, &.{});
    const ora = try replay(testing.allocator, cfg, .oracle, events, &.{});

    for ([_]SimStats{ nat, sta, ema, ora }) |s|
        try testing.expectEqual(@as(u64, 0), s.invariant_breaks);

    // Placement pays here: pinned hot placement removes the exposed spill
    // stalls the natural layout eats on every cold pick.
    try testing.expect(sta.wall_ns < nat.wall_ns);
    try testing.expect(ema.wall_ns < nat.wall_ns);
    // The mechanism's own kill-test bound: if even the oracle cannot clear
    // 35% of wall, the target is rejected (see astra-10x-splice-plan §2 #4).
    try testing.expect(ora.wallRemovedVs(&nat) > 0.35);
    try testing.expect(ora.misses <= ema.misses);
    // Equal-byte audit: same budget -> only prefetch traffic differs.
    try testing.expect(ema.prefetch_issued > 0);
    try testing.expect(sta.prefetch_issued == 0); // baked, no link cost
}

test "replay: oracle also wins when routing drifts mid-trace" {
    const cfg = SimConfig{
        .n_layers = 4,
        .n_experts = 64,
        .fast_slots = 16,
        .expert_bytes = 4_000_000,
        .link_bytes_per_ns = 16.0,
        .hit_ns = 200,
        .step_ns = 80_000,
        .ema_alpha = 0.15,
        .ema_min_steps_between = 8,
        .ema_replan_every = 8,
        .ema_warmup_events = 16,
        .oracle_lead_events = 6,
    };
    const spec = TraceSpec{ .n_events = 1_200, .top_k = 4, .hot_per_layer = 12, .hot_fraction = 0.9, .drift_at = 600, .seed = 9 };
    const events = try genTrace(testing.allocator, cfg, spec);
    defer freeTrace(testing.allocator, events);

    const nat = try replay(testing.allocator, cfg, .natural, events, &.{});
    const sta = try replay(testing.allocator, cfg, .static_freq, events, &.{});
    const ema = try replay(testing.allocator, cfg, .ema, events, &.{});
    const ora = try replay(testing.allocator, cfg, .oracle, events, &.{});

    for ([_]SimStats{ nat, sta, ema, ora }) |s|
        try testing.expectEqual(@as(u64, 0), s.invariant_breaks);
    try testing.expect(ora.misses <= sta.misses);
    try testing.expect(ora.misses <= ema.misses);
    try testing.expect(ema.wall_ns <= nat.wall_ns); // adapts through the shift
}

test "replay: control plane — map writes never queue behind bulk DMA" {
    // Same trace, fast vs slow link: the slow run's deep DMA queue does not
    // delay or multiply control ops — they ride an isolated path (vllm#74081).
    const cfg = SimConfig{
        .n_layers = 2,
        .n_experts = 32,
        .fast_slots = 8,
        .expert_bytes = 1_000_000,
        .link_bytes_per_ns = 8.0, // fetch = 125_000 ns
        .hit_ns = 100,
        .step_ns = 400_000, // wide idle window -> prefetch is allowed
        .ema_alpha = 0.5,
        .ema_min_gain = 0.0,
        .ema_min_steps_between = 1,
        .ema_replan_every = 4,
        .ema_warmup_events = 4,
    };
    const spec = TraceSpec{ .n_events = 64, .top_k = 2, .hot_per_layer = 12, .hot_fraction = 0.8, .drift_at = 32, .seed = 7 };
    const events = try genTrace(testing.allocator, cfg, spec);
    defer freeTrace(testing.allocator, events);
    var slow = cfg;
    slow.link_bytes_per_ns = 0.2; // fetch = 5_000_000 ns — deep DMA backlog
    const fast_run = try replay(testing.allocator, cfg, .ema, events, &.{});
    const slow_run = try replay(testing.allocator, slow, .ema, events, &.{});
    try testing.expectEqual(@as(u64, 0), fast_run.invariant_breaks + slow_run.invariant_breaks);
    // Op COUNTS legitimately differ (promotion depends on residency, which
    // depends on what landed); the invariant is that every control write is
    // charged exactly control_ns and applies at issue time — never queued
    // behind the DMA channel, however deep it runs.
    for ([_]SimStats{ fast_run, slow_run }) |s| {
        try testing.expect(s.control_updates > 0);
        try testing.expectEqual(s.control_updates * cfg.control_ns, s.control_ns);
        try testing.expect(s.wall_ns >= s.control_ns);
    }
    // The slow run really was saturated: more window rejects, much more wall.
    try testing.expect(slow_run.prefetch_window_rejects > fast_run.prefetch_window_rejects);
    try testing.expect(slow_run.wall_ns > fast_run.wall_ns);
}

test "replay: prefetch window gate — no issue outside the measured idle window" {
    // fetch (5M ns) >> the measured windows (~step-scale gaps): the Ferry gate
    // must refuse issue; ungated replay issues anyway and steals bandwidth.
    var cfg = SimConfig{
        .n_layers = 1,
        .n_experts = 16,
        .fast_slots = 4,
        .expert_bytes = 1_000_000,
        .link_bytes_per_ns = 0.2, // fetch = 5_000_000 ns
        .hit_ns = 100,
        .step_ns = 200_000,
        .ema_alpha = 0.5,
        .ema_min_gain = 0.0,
        .ema_min_steps_between = 1,
        .ema_replan_every = 4,
        .ema_warmup_events = 2,
    };
    const spec = TraceSpec{ .n_events = 48, .top_k = 2, .hot_per_layer = 8, .hot_fraction = 0.6, .drift_at = 24, .seed = 3 };
    const events = try genTrace(testing.allocator, cfg, spec);
    defer freeTrace(testing.allocator, events);
    const gated = try replay(testing.allocator, cfg, .ema, events, &.{});
    cfg.prefetch_window_gate = false;
    const ungated = try replay(testing.allocator, cfg, .ema, events, &.{});
    try testing.expectEqual(@as(u64, 0), gated.invariant_breaks);
    try testing.expect(gated.prefetch_window_rejects > 0);
    try testing.expect(gated.prefetch_issued < ungated.prefetch_issued);
    try testing.expect(gated.demand_wait_on_prefetch_ns <= ungated.demand_wait_on_prefetch_ns);
}

test "replay: demand wait on an in-flight prefetch is measured (Ferry theft)" {
    const cfg = tinySpillCfg(); // fetch = 100_000 ns, step = 0, hit = 5
    const r0 = [_]u32{0};
    const r1 = [_]u32{7};
    const events = oneLayerEvents(&.{ &r0, &r1 });
    // prefetch e3 issued at event 0, still in flight when e7 misses.
    const forced = [_]ForcedPrefetch{.{ .at_event = 0, .layer = 0, .expert = 3, .victim = 0 }};
    const stats = try replay(testing.allocator, cfg, .natural, &events, &forced);
    try testing.expectEqual(@as(u64, 0), stats.invariant_breaks);
    // e7 waits the prefetch remainder (99_995) then its own fetch (100_000).
    // Only the prefetch's remainder is bandwidth stolen from the demand.
    try testing.expectEqual(fetchNs(cfg) - cfg.hit_ns, stats.demand_wait_on_prefetch_ns);
    try testing.expectEqual(2 * fetchNs(cfg) - cfg.hit_ns, stats.exposed_fetch_ns);
}

test "SIMD observeRouting matches scalar decay bit-for-bit across non-multiple width" {
    const n_experts: usize = 37; // non-multiple of SIMD vector width 8
    var prof = try ExpertHeatProfiler.init(testing.allocator, 1, n_experts, 0.07);
    defer prof.deinit();
    var ref: [n_experts]f32 = @splat(0.0);
    const keep: f32 = 1.0 - prof.alpha;

    const picks = [_][]const u32{ &.{ 0, 7, 36 }, &.{ 1, 8, 15, 35 }, &.{ 0, 36 } };
    for (0..40) |step| {
        const ids = picks[step % picks.len];
        prof.observeRouting(0, ids);
        for (&ref) |*h| h.* *= keep;
        for (ids) |e| ref[e] += prof.alpha;
    }
    const row = prof.heatRow(0);
    for (row, ref) |got, want| {
        try testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
    }
}

test "topKIndices packed-key sort matches exact tie-break with zero-heat tail and partial output" {
    var prof = try ExpertHeatProfiler.init(testing.allocator, 1, 256, 0.1);
    defer prof.deinit();
    // Experts 200 and 12 tie at highest heat; 77 is second; rest stay 0.0.
    feedUniform(&prof, 25, 0, &.{ 200, 12 });
    feedUniform(&prof, 5, 0, &.{77});

    var partial: [5]u32 = undefined;
    try testing.expectEqual(@as(usize, 5), prof.topKIndices(0, &partial));
    try testing.expectEqual(@as(u32, 12), partial[0]);
    try testing.expectEqual(@as(u32, 200), partial[1]);
    try testing.expectEqual(@as(u32, 77), partial[2]);
    // Zero-heat tail starts with lowest indices 0, 1
    try testing.expectEqual(@as(u32, 0), partial[3]);
    try testing.expectEqual(@as(u32, 1), partial[4]);
}

test "capturedNow sums in expert order: tiny heats before a hot expert are not rounded away" {
    var prof = try ExpertHeatProfiler.init(testing.allocator, 1, 5, 0.5);
    defer prof.deinit();
    prof.observeRouting(0, &.{ 0, 1, 2, 3 });
    feedUniform(&prof, 52, 0, &.{});
    prof.observeRouting(0, &.{ 4, 4 });
    try testing.expectEqualSlices(f32, &.{ 0x1p-54, 0x1p-54, 0x1p-54, 0x1p-54, 1.0 }, prof.heatRow(0));
    var planner = HotExpertPlanner{};
    const tp = try planner.plan(testing.allocator, &prof, &.{5});
    defer tp.deinit();
    try testing.expectEqual(@as(f64, 1.0), HotExpertPlanner.capturedNow(&prof, tp));
}

test "plan total mass is one flat sum: a later layer's tiny heats round away" {
    var prof = try ExpertHeatProfiler.init(testing.allocator, 2, 4, 0.5);
    defer prof.deinit();
    prof.observeRouting(0, &.{ 0, 0 });
    prof.observeRouting(1, &.{ 0, 1, 2, 3 });
    feedUniform(&prof, 53, 1, &.{});
    try testing.expectEqualSlices(f32, &.{ 0x1p-54, 0x1p-54, 0x1p-54, 0x1p-54 }, prof.heatRow(1));
    var planner = HotExpertPlanner{};
    const tp = try planner.plan(testing.allocator, &prof, &.{ 1, 0 });
    defer tp.deinit();
    try testing.expectEqual(@as(f64, 1.0), tp.captured);
}
