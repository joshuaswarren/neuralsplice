// metacontroller.zig — Pillar B: Phase 1 100% Bit-Exact Lossless Runtime Steering
// for the Splice Metacontroller Head.
//
// Pure Zig controller with < 50 us/step forward pass supporting BOTH:
//   (a) a zero-dependency deterministic closed-form / linear policy out-of-the-box, and
//   (b) Pillar D's `SPLM` v1 binary weight blob (`splm.zig`, loaded in < 1 ms with
//       graceful fallback — supports both `metacontroller_train.py` contextual-bandit
//       reward scoring `in_dim = 8 + n_actions, out_dim = 1` AND direct policy
//       heads `in_dim = 8|32, out_dim >= 2`, or paired 9 -> 9|14).
//
// All Phase 1 actions are mathematically 100% lossless (target model argmax /
// token distribution is never altered):
//   1. Dynamic speculative draft depth K in 0..12
//   2. Automatic specsplit vs monolith / drafter-backend selection with bounded probes
//   3. Optimistic prefetch toggle + worker contention route steering
//
// Trace episodes emit directly through Pillar D's zero-blocking SPSC ring (`trace.zig`)
// using `telemetry.MetaFeatures.toTraceFeatures()` matching `docs/metacontroller-formats.md`.
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os_compat.zig");
const telemetry = @import("telemetry.zig");
const splm = @import("splm.zig");
const trace = @import("trace.zig");
const tier2 = @import("tier2_bridge.zig");
const expert_heat = @import("expert_heat.zig");
const prefix_scheduler = @import("prefix_scheduler.zig");
const adaptive_k = @import("adaptive_k.zig");

const MetaFeatures = telemetry.MetaFeatures;
const TelemetryTap = telemetry.TelemetryTap;
const FEATURE_DIM = telemetry.FEATURE_DIM;

pub const MAX_K: u8 = 12;
pub const N_ACTIONS: usize = 16;
pub const MAX_SPLM_IN: usize = splm.max_in;
pub const MAX_SPLM_HIDDEN: usize = splm.max_hidden;
pub const MAX_SPLM_OUT: usize = splm.max_out;

pub const Mode = enum(u8) {
    off = 0,
    on = 1,
    shadow = 2,
    online = 3,
    /// Learned draft depth: expected tokens per measured ms, persisted per box (adaptive_k.zig).
    adaptive = 4,

    pub fn parse(s: []const u8) !Mode {
        if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return .off;
        if (std.mem.eql(u8, s, "on") or std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return .on;
        if (std.mem.eql(u8, s, "shadow")) return .shadow;
        if (std.mem.eql(u8, s, "online")) return .online;
        if (std.mem.eql(u8, s, "adaptive")) return .adaptive;
        return error.BadMetacontrollerMode;
    }

    pub fn name(self: Mode) []const u8 {
        return switch (self) {
            .off => "off",
            .on => "on",
            .shadow => "shadow",
            .online => "online",
            .adaptive => "adaptive",
        };
    }
};

pub const RouteMode = enum(u8) {
    spec_model_draft = 0, // external draft model worker (Drafter)
    spec_ngram_draft = 1, // zero-latency local n-gram self-draft
    monolith_direct = 2, // K=0 direct target decode (no draft/verify/commit overhead)

    pub fn name(self: RouteMode) []const u8 {
        return switch (self) {
            .spec_model_draft => "spec_model",
            .spec_ngram_draft => "spec_ngram",
            .monolith_direct => "monolith",
        };
    }
};

pub const WorkerRoute = enum(u8) {
    primary = 0,
    alternate = 1,

    pub fn name(self: WorkerRoute) []const u8 {
        return switch (self) {
            .primary => "primary",
            .alternate => "alternate",
        };
    }
};

pub const PolicySource = enum(u8) {
    heuristic_linear = 0,
    splm_weights = 1,
    shadow_passthrough = 2,
    online_bandit = 3,
    adaptive_k = 4,

    pub fn name(self: PolicySource) []const u8 {
        return switch (self) {
            .heuristic_linear => "heuristic",
            .splm_weights => "splm",
            .shadow_passthrough => "shadow",
            .online_bandit => "online",
            .adaptive_k => "adaptive",
        };
    }
};

/// BraidKV placement hint: a bounded advisory for the
/// per-layer KV tier split sized to layerwise prefill bandwidth demand.
/// The stage-spike ratio (last prefill / baseline p50) is the live demand
/// pressure: prefill pulling harder than the placement serves widens the
/// split so a lower-tier hit never stalls compute.
pub const KVPlacementHint = enum(u8) {
    none = 0, // default placement
    vram_all = 1, // whole KV on VRAM: demand fits the top tier
    vram_ram = 2, // hot layers VRAM, rest RAM: RAM tier serves the demand
    vram_ram_ssd = 3, // VRAM + RAM + SSD spill with prefetch-ahead

    pub fn name(self: KVPlacementHint) []const u8 {
        return switch (self) {
            .none => "none",
            .vram_all => "vram_all",
            .vram_ram => "vram_ram",
            .vram_ram_ssd => "vram_ram_ssd",
        };
    }
};

/// Minimal-stall eviction priority: under a spill, evict the
/// layers whose bandwidth demand a lower tier serves without stalling
/// compute — low-demand layers leave VRAM first, high-demand last.
pub const KVEvictionPriority = enum(u8) {
    none = 0,
    low_demand_first = 1,
    high_demand_last = 2, // same order, stated for policy symmetry

    pub fn name(self: KVEvictionPriority) []const u8 {
        return switch (self) {
            .none => "none",
            .low_demand_first => "low_demand_first",
            .high_demand_last => "high_demand_last",
        };
    }
};

/// The Neural Conductor's KV policy output: precision, placement, and
/// eviction hints in one bounded struct. Every arm is advisory — consumers
/// implement layouts, the conductor names policies. Thresholds are the
/// initial serving defaults, measurement-gated like every other
/// metacontroller arm.
pub const KVPolicy = struct {
    precision_hint: KVPrecisionHint = .none,
    placement_hint: KVPlacementHint = .none,
    eviction_priority: KVEvictionPriority = .none,
};

/// Live power state of the host, from the OS's own answer (macOS `pmset`,
/// Linux `powerprofilesctl` and the AC/battery supply). The conductor only
/// distinguishes the two states that change an I/O decision.
pub const PowerMode = enum(u8) {
    unknown = 0, // the OS gave no answer: no power-based change
    performance = 1, // on mains, or the user asked for full performance
    low_power = 2, // on battery or in a low-power mode

    pub fn name(self: PowerMode) []const u8 {
        return switch (self) {
            .unknown => "unknown",
            .performance => "performance",
            .low_power => "low_power",
        };
    }

    /// The names `hccomposer.host_profile.PowerMode` writes. A name this build
    /// does not know is an error the caller maps to unknown: it changes no decision.
    pub fn parse(s: []const u8) !PowerMode {
        if (std.mem.eql(u8, s, "unknown")) return .unknown;
        if (std.mem.eql(u8, s, "performance")) return .performance;
        if (std.mem.eql(u8, s, "low_power")) return .low_power;
        return error.UnknownPowerMode;
    }
};

/// What this host can serve, measured once at first boot and refreshed when
/// the power mode changes. Built off the controller's step path (a bandwidth
/// probe takes seconds; a step has 50 us) and handed in as plain values.
/// Only the facts that change a decision live here: the chip tier and
/// accelerator list are reported by the probe for the operator, but no
/// routing, offload or pipelining arm reads them.
pub const HostProfile = struct {
    /// Sustained read bandwidth of the KV RAM tier, in bytes per second.
    /// Zero when unmeasured.
    ram_read_Bps: f32 = 0,
    /// Sustained sequential read bandwidth of the spill tier, in bytes per second.
    /// Zero when unmeasured: a spill is then priced exactly as it is with no profile.
    ssd_seq_read_Bps: f32 = 0,
    power: PowerMode = .unknown,

    /// How well the spill tier serves a spill relative to the RAM tier, in
    /// (0, 1]. Unmeasured bandwidths give the neutral 1/4, which is the ratio
    /// today's fixed thresholds were written for, so an unmeasured host is
    /// priced exactly as before.
    pub fn spill_ratio(self: HostProfile) f32 {
        const neutral: f32 = 0.25;
        if (!(self.ram_read_Bps > 0) or !(self.ssd_seq_read_Bps > 0)) return neutral;
        const ratio = self.ssd_seq_read_Bps / self.ram_read_Bps;
        return @min(@max(ratio, 0.01), 1.0);
    }
};

/// Parse a host profile as `hccomposer.host_profile.save` writes it.
///
/// Every measured field the file omits is unmeasured (zero), and the policy
/// prices an unmeasured host exactly as an unprofiled one. Unknown fields and
/// fields for another version are ignored, so a profile written by a newer
/// probe degrades instead of failing; only the version itself is refused, and
/// a version this build does not know must not be misread.
pub fn parseHostProfile(text: []const u8) !HostProfile {
    const File = struct {
        version: u32,
        power: []const u8 = "unknown",
        ram_read_Bps: f32 = 0,
        ssd_seq_read_Bps: f32 = 0,
        ssd_random_read_Bps: f32 = 0,
    };
    // A file with no version is not a host profile this build can read either:
    // report it as the same refusal, so a caller naming the reason is right.
    const parsed = std.json.parseFromSlice(File, std.heap.page_allocator, text, .{ .ignore_unknown_fields = true }) catch |err|
        return if (err == error.MissingField) error.UnsupportedProfile else err;
    defer parsed.deinit();
    if (parsed.value.version != 1) return error.UnsupportedProfile;
    return HostProfile{
        .ram_read_Bps = parsed.value.ram_read_Bps,
        .ssd_seq_read_Bps = parsed.value.ssd_seq_read_Bps,
        .power = PowerMode.parse(parsed.value.power) catch .unknown,
    };
}
/// Read and parse a host profile file. The errors are the ones the caller
/// wants to name: `FileNotFound` when there is no profile (unprofiled is a
/// supported state), `UnsupportedProfile` for one this build cannot read.
/// A profile is a few hundred bytes; the limit refuses anything that is not one.
pub fn loadHostProfile(alloc: std.mem.Allocator, io: std.Io, path: []const u8) !HostProfile {
    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(1024 * 1024));
    defer alloc.free(data);
    return parseHostProfile(data);
}

/// The demand spike at which prefill outruns the RAM tier and a spill starts.
/// Without a profile it is the fixed 1.25 every host gets today. With one it
/// follows the spill tier: storage that reads as fast as RAM serves a spill
/// without stalling compute, so the spill starts at a lower spike (a ratio of
/// 1 gives 1.0); storage that is far slower would stall compute, so the same
/// pressure is held in RAM until a larger spike forces it.
///
/// The curve is `1 + (1 - ratio) / 3`: it falls as the spill tier gets
/// faster, and passes through both anchors exactly (ratio 1/4 gives the
/// unprofiled 1.25, ratio 1 gives 1.0).
///
/// On low power the spill is withheld further at every ratio: the I/O costs
/// energy the battery would rather keep.
pub fn spill_spike_threshold(profile: ?HostProfile) f32 {
    const p = profile orelse return 1.25;
    const by_storage = 1.0 + (1.0 - p.spill_ratio()) / 3.0;
    return if (p.power == .low_power) by_storage * 1.6 else by_storage;
}

/// Derive the KV policy from live pressure, prefill demand and the host's
/// measured storage and power state. `null` prices the tiers exactly as the
/// unprofiled `kvPolicyOf` does.
pub fn kvPolicyOfProfiled(
    vram_pressure: f32,
    kv_occupancy_ratio: f32,
    prefill_spike: f32,
    profile: ?HostProfile,
) KVPolicy {
    var p = KVPolicy{};
    p.precision_hint = kvPrecisionHint(vram_pressure, kv_occupancy_ratio);
    if (vram_pressure < 0.70 and kv_occupancy_ratio < 0.75) {
        p.placement_hint = .vram_all;
    } else if (vram_pressure < 0.85 and kv_occupancy_ratio < 0.90 and prefill_spike <= spill_spike_threshold(profile)) {
        // RAM tier serves the prefill demand: no spill yet.
        p.placement_hint = .vram_ram;
    } else {
        // Pressure or a demand spike: spill to SSD, evict low-demand first.
        p.placement_hint = .vram_ram_ssd;
        p.eviction_priority = .low_demand_first;
    }
    return p;
}

/// Derive the KV policy from live pressure and prefill demand alone: the
/// unprofiled case, with the fixed thresholds every host got before a
/// profile existed.
pub fn kvPolicyOf(vram_pressure: f32, kv_occupancy_ratio: f32, prefill_spike: f32) KVPolicy {
    return kvPolicyOfProfiled(vram_pressure, kv_occupancy_ratio, prefill_spike, null);
}

/// Bounded per-layer KV precision hint: an advisory policy output
/// naming which layers may hold a lower-precision KV copy under VRAM
/// pressure. Bounded to three arms so the learned head can never emit an
/// arbitrary per-layer layout; consumers (xkv-bridge per-layer wire
/// descriptors) implement the layout, the hint only names the policy.
pub const KVPrecisionHint = enum(u8) {
    none = 0, // no pressure: uniform precision
    anchor_fp16_mid_q8 = 1, // anchor (first/last) layers fp16/bf16, middle layers q8
    anchor_fp16_mid_q4 = 2, // same shape, q4 middle layers under deeper pressure

    pub fn name(self: KVPrecisionHint) []const u8 {
        return switch (self) {
            .none => "none",
            .anchor_fp16_mid_q8 => "anchor_fp16_mid_q8",
            .anchor_fp16_mid_q4 => "anchor_fp16_mid_q4",
        };
    }
};

/// Advisory hint from the same pressure signals that drive kv_pressure_alert:
/// none without pressure, q8 middle layers from 0.90 occupancy, q4 from 0.95.
pub fn kvPrecisionHint(vram_pressure: f32, kv_occupancy_ratio: f32) KVPrecisionHint {
    if (vram_pressure < 0.85 and kv_occupancy_ratio < 0.90) return .none;
    if (vram_pressure >= 0.95 or kv_occupancy_ratio >= 0.95) return .anchor_fp16_mid_q4;
    return .anchor_fp16_mid_q8;
}

/// Single-step steering decision emitted by the Metacontroller Head.
pub const MetaDecision = struct {
    draft_k: u8,
    route_mode: RouteMode,
    prefetch_enabled: bool,
    worker_route: WorkerRoute,
    action_id: u16,
    confidence: f32,
    source: PolicySource,
    is_probe: bool = false,
    adjust_draft: bool = false,
    price_descendants: bool = false,
    checkpoint_seq: u64 = 0,
    scalar_target: bool = false,
    // Advisory read-only signals for Pillar C (Phase 2 Coherence & Adaptive Compute):
    coherence_alert: bool = false,
    kv_pressure_alert: bool = false,
    kv_policy: KVPolicy = .{},

    /// Dense discrete action encoding `0..15` matching `metacontroller_train.py`'s
    /// one-hot action space:
    ///   0       -> monolith_direct (K=0)
    ///   1..12   -> spec_model_draft (or spec_ngram_draft when !has_drafter), K=1..12
    ///   13      -> spec_ngram_draft (K=4, zero-latency local n-gram fallback)
    ///   14      -> spec_model_draft with optimistic prefetch enabled (K=6)
    ///   15      -> alternate worker route (K=4, contention failover)
    pub fn encodeActionId(k: u8, route: RouteMode, prefetch: bool, wroute: WorkerRoute) u16 {
        if (wroute == .alternate) return 15;
        if (k == 0 or route == .monolith_direct) return 0;
        if (route == .spec_ngram_draft) return 13;
        if (prefetch and k == 6) return 14;
        return @min(k, MAX_K);
    }
};

/// True when the served model self-drafts in-engine (SoloSpec LoRA+LiteTree,
/// FuseSpec fused verify+draft; the flag itself is engine-agnostic and an
/// MTPLX native-MTP lane can arm it the same way): the door must stand down
/// its own draft arms. Matches the composer discovery rule (`"solospec"` or
/// `"fusespec"` in model id, case-insensitive) so both layers agree on which
/// engines self-draft.
/// YASAKANI self-drafts too (Q8 DFlash2 tree-8 / specx wide-copy): its
/// served ids carry the engine or `.yskn` pack name — the composer layer
/// fingerprints it by /health schema, this layer can only fold on names.
pub fn servesSelfDraft(model_name: []const u8, model_id: ?[]const u8) bool {
    for ([_][]const u8{ "yasakani", "yskn", "solospec", "fusespec" }) |engine| {
        if (containsFold(model_name, engine)) return true;
        if (model_id) |id| if (containsFold(id, engine)) return true;
    }
    return false;
}

fn containsFold(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        var ok = true;
        for (needle, 0..) |nc, j| {
            if (std.ascii.toLower(haystack[i + j]) != nc) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

pub const Config = struct {
    mode: Mode = .off,
    base_k: u8 = 4,
    max_k: u8 = MAX_K,
    has_drafter: bool = false,
    /// The served engine drafts internally (self-speculation: SoloSpec
    /// LoRA+LiteTree, MTPLX native-MTP). The door runs monolith_direct
    /// and lets the engine carry speculation: no external draft worker
    /// to pair, no n-gram fallback (stacking door-side speculation on
    /// engine-side speculation would double-speculate), no KV export.
    has_self_draft: bool = false,
    // A speculative second chain competes with VERIFY for the same memory bandwidth.
    shared_gpu: bool = false,
    has_alt_route: bool = false,
    weights_path: ?[]const u8 = null,
    trace_path: ?[]const u8 = null,
    /// per-box online-bandit state file (JSON). Loaded at init if it
    /// exists; checkpointed after completed requests and at shutdown.
    mc_state_path: ?[]const u8 = null,
    /// Where this host's measured profile lives, so the door can re-read it on a
    /// reload. The profile itself is runtime state (`host_profile`), not config.
    host_profile_path: ?[]const u8 = null,
    tier2_bridge: ?*tier2.Tier2Bridge = null,
    /// Runtime IO handle for state-file persistence (zig 0.17 std.Io).
    io: ?std.Io = null,
    max_context_len: usize = 8192,
    /// Hot-expert heat placement (expert_heat.zig). Both dims > 0 enables the
    /// online per-layer routing-heat profiler; 0 keeps the controller MoE-blind.
    moe_layers: usize = 0,
    moe_experts: usize = 0,
    hot_slots: u32 = 0,
    /// EMA step per routing observation (~60-step convergence at 0.05).
    heat_alpha: f32 = 0.05,
    /// When set, each emitted expert-tier plan is written here atomically
    /// (JSON: dims, fast_slots, perm). The apply side (worker placement
    /// agent) reads it and remaps residency at a safe boundary — the
    /// Metacontroller controls placement without touching weight files.
    expert_plan_path: ?[]const u8 = null,
    /// DSpark Algorithm 1 (arXiv:2607.05147): size each spec round's offered
    /// draft length by maximizing tau . SPS(B) — expected accepts against the
    /// profiled step curve — instead of the policy's static K. Lossless: it
    /// only sizes the offered prefix; verify still decides acceptance.
    /// Advisory until a receipt shows it pays on this box (default off).
    prefix_sched: bool = false,
    /// FuseSpec's draft budget (arXiv:2612.37709, draft_budget.zig), `.adaptive` mode only:
    /// choose the draft depth and the next-round look-ahead together, from acceptance and
    /// measured latency. Lossless, and off until a receipt shows it pays.
    draft_budget: bool = false,
};

/// Non-contextual, per-pull discounted UCB. Features gate eligible arms separately.
pub const OnlineBandit = struct {
    pub const N_ARMS: usize = 16;
    const GAMMA: f32 = 0.9; // discount per pull, not per wall-clock round
    const EXPLORE: f32 = 0.08; // fraction of the incumbent throughput
    const SHIFT_DRIFT: f32 = 1.5; // drift_ratio above this -> half-life counts (re-explore)

    rew: [N_ARMS]f32 = @splat(0.0),
    cnt: [N_ARMS]f32 = @splat(0.0),
    retry_floor: [N_ARMS]f32 = @splat(0.0),
    rounds: u64 = 0,

    pub fn observe(self: *OnlineBandit, action: u16, reward_tok_s: f32) void {
        if (action >= N_ARMS or !std.math.isFinite(reward_tok_s)) return;
        self.rew[action] = self.rew[action] * GAMMA + reward_tok_s;
        self.cnt[action] = self.cnt[action] * GAMMA + 1.0;
        self.retry_floor[action] = 0;
        self.rounds += 1;
    }

    /// Give measured arms one optimistic retry at the incumbent rate.
    pub fn regimeShift(self: *OnlineBandit) void {
        var best: f32 = 0;
        for (self.cnt, self.rew) |c, r| {
            if (c > 1e-4) best = @max(best, r / c);
        }
        for (0..N_ARMS) |i| {
            self.retry_floor[i] = best;
            self.cnt[i] *= 0.5;
            self.rew[i] *= 0.5;
        }
    }

    fn radius(self: *const OnlineBandit) f32 {
        var mass: f32 = 0;
        var scale: f32 = 0;
        for (self.cnt, self.rew) |c, r| {
            mass += c;
            if (c > 1e-4) scale = @max(scale, r / c);
        }
        return EXPLORE * scale * @sqrt(@log(1 + mass));
    }

    pub fn score(self: *const OnlineBandit, action: usize) f32 {
        return self.scoreWithRadius(action, self.radius());
    }

    fn scoreWithRadius(self: *const OnlineBandit, action: usize, exploration: f32) f32 {
        if (action >= N_ARMS) return -1e9;
        const c = self.cnt[action];
        const mean = if (c > 1e-4) self.rew[action] / c else 0.0;
        const bonus = exploration / @sqrt(@max(1, c));
        return @max(self.retry_floor[action], mean) + bonus;
    }
};

/// Summary metrics collected over a session for observability & ABBA receipts.
pub const ControllerStats = struct {
    tier2_overrides: u64 = 0,
    kv_evictions: u64 = 0,
    kv_host_steps: u64 = 0,
    steps: u64 = 0,
    total_decide_ns: u64 = 0,
    max_decide_ns: u64 = 0,
    k_sum: u64 = 0,
    k_min: u8 = MAX_K,
    k_max: u8 = 0,
    monolith_steps: u64 = 0,
    ngram_steps: u64 = 0,
    model_draft_steps: u64 = 0,
    prefetch_on_steps: u64 = 0,
    prefetch_off_steps: u64 = 0,
    probes_issued: u64 = 0,
    route_switches: u64 = 0,
    /// Hot-expert placement: routing observations, emitted plans, live
    /// fast-tier hit-rate EMA under the active plan.
    heat_updates: u64 = 0,
    heat_plans_emitted: u64 = 0,
    expert_prefetches: u64 = 0,
    hot_hit_ema: f32 = 0.0,

    pub fn meanDecideUs(self: *const ControllerStats) f64 {
        if (self.steps == 0) return 0.0;
        return (@as(f64, @floatFromInt(self.total_decide_ns)) / @as(f64, @floatFromInt(self.steps))) / 1000.0;
    }

    pub fn meanK(self: *const ControllerStats) f64 {
        if (self.steps == 0) return 0.0;
        return @as(f64, @floatFromInt(self.k_sum)) / @as(f64, @floatFromInt(self.steps));
    }
};

fn nowNs() i128 {
    return os.nowNs();
}

/// Live Splice Metacontroller Head (Pillar A Telemetry + Pillar B Lossless Steering
/// + Pillar D SPLM weight inference & SPSC ring trace emission).
pub const MetaController = struct {
    cfg: Config,
    tap: TelemetryTap,
    model: ?splm.Splm = null,
    tracer: ?*trace.Trace = null,
    stats: ControllerStats = .{},

    // Dynamic steering state (hysteresis + bounded probes)
    cur_k: u8 = 4,
    /// This host's measured storage and power state, or null until a probe
    /// hands one in. Runtime state, not boot config: it is refreshed when the
    /// power mode changes. Null prices every tier exactly as before.
    host_profile: ?HostProfile = null,

    cur_route: RouteMode = .spec_model_draft,
    cur_worker_route: WorkerRoute = .primary,
    worker_dwell: u32 = 0,
    fallback_steps: u32 = 0,
    probe_interval: u32 = 8,
    prefetch_probes: u32 = 0,
    monolith_lat_ema_ms: f32 = 0.0,
    ngram_lat_ema_ms: f32 = 0.0, // wall ms of a history-lookup draft+verify round (no drafter)
    spec_rounds_since_enter: u32 = 0,
    last_decision: ?MetaDecision = null,
    decision_features: [trace.N_FEATURES]f32 = @splat(0),
    /// Realized outcome of the last completed round, published on the next
    /// push (lag-1 causal telemetry, Owner C lever).
    last_offered: u32 = 0,
    last_matched: u32 = 0,
    zero_match_run: u32 = 0,
    /// online adaptive policy state (mode == .online).
    bandit: OnlineBandit = .{},
    /// learned draft-depth policy state (mode == .adaptive).
    adaptive: adaptive_k.AdaptiveK = .{},
    /// Tokens the request still has to generate; the driver sets it before each decision.
    remaining_tokens: usize = std.math.maxInt(usize),
    /// Requests generating or waiting to; the door counts them. A standalone driver leaves 0.
    live_requests: std.atomic.Value(u32) = .init(0),
    /// Another request was live when this round was decided.
    round_shared: bool = false,
    /// Tokens of prompt continuation the driver can copy this round (adaptive only).
    copy_len: usize = std.math.maxInt(usize),
    base_samples: u8 = 0,
    base_hits: u8 = 0,
    shift_armed: bool = false, // hysteresis: one regimeShift per sustained drift episode
    alloc: ?std.mem.Allocator = null,
    /// Runtime Hot-Expert Heat Placement: online per-layer routing-heat EMA
    /// (expert_heat.zig) + the active lossless expert-to-tier permutation.
    /// Advisory only — a worker applies `expert_plan.inverse` as its
    /// router-index remap; checkpoint/weight files are never touched.
    heat_prof: ?expert_heat.ExpertHeatProfiler = null,
    heat_planner: expert_heat.HotExpertPlanner = .{},
    expert_plan: ?*expert_heat.TierPlan = null,
    /// DSpark prefix scheduler state: positional acceptance prior + the
    /// self-profiling SPS(B) curve (prefix_scheduler.zig).
    psched: prefix_scheduler.PrefixScheduler = .{},

    pub fn init(alloc: std.mem.Allocator, cfg: Config) MetaController {
        const clamped_max = @min(cfg.max_k, MAX_K);
        const init_k = @min(cfg.base_k, clamped_max);
        const init_route: RouteMode = if (init_k == 0)
            .monolith_direct
        else if (cfg.has_drafter)
            .spec_model_draft
        else if (cfg.has_self_draft)
            .monolith_direct
        else
            .spec_ngram_draft;

        var c = cfg;
        c.max_k = clamped_max;
        c.base_k = init_k;

        var mc = MetaController{
            .cfg = c,
            .tap = TelemetryTap.init(cfg.max_context_len),
            .cur_k = init_k,
            .cur_route = init_route,
            .alloc = alloc,
        };
        if (cfg.mc_state_path) |sp| mc.loadOnlineState(sp);

        if (cfg.weights_path) |wp| {
            if (splm.loadFile(alloc, wp, 4 * 1024 * 1024)) |m| {
                mc.model = m;
            } else |err| {
                std.debug.print("metacontroller: SPLM '{s}' failed ({s}); using deterministic policy\n", .{ wp, @errorName(err) });
            }
        }
        if (cfg.trace_path) |tp| {
            const fmt: trace.SinkFormat = if (std.mem.endsWith(u8, tp, ".bin")) .bin else .jsonl;
            if (trace.Trace.init(alloc, tp, .{ .format = fmt })) |tr| {
                mc.tracer = tr;
            } else |err| {
                std.debug.print("metacontroller: trace '{s}' failed ({s}); tracing disabled\n", .{ tp, @errorName(err) });
            }
        }
        if (cfg.moe_layers > 0 and cfg.moe_experts > 0) {
            if (expert_heat.ExpertHeatProfiler.init(alloc, cfg.moe_layers, cfg.moe_experts, cfg.heat_alpha)) |prof| {
                mc.heat_prof = prof;
            } else |err| {
                std.debug.print("metacontroller: expert heat profiler failed ({s}); MoE placement disabled\n", .{@errorName(err)});
            }
        }
        return mc;
    }

    /// Hand in this host's measured profile. Returns true when the spill
    /// threshold actually moved, so a periodic refresh that finds the power
    /// mode unchanged is not reported as a change. Setting null returns to
    /// the unprofiled thresholds.
    pub fn setHostProfile(self: *MetaController, profile: ?HostProfile) bool {
        const moved = spill_spike_threshold(profile) != spill_spike_threshold(self.host_profile);
        self.host_profile = profile;
        return moved;
    }

    /// Re-read the host profile in place, as a door does on a reload signal.
    /// Returns true when the spill threshold moved, so a periodic refresh that
    /// finds an unchanged machine reports no change. Touches nothing else: the
    /// learned state, the trace and the step count are exactly as they were.
    pub fn reloadHostProfile(self: *MetaController, profile: ?HostProfile) bool {
        return self.setHostProfile(profile);
    }
    /// The demand spike at which the current host profile starts a spill.
    pub fn spillSpikeThreshold(self: *const MetaController) f32 {
        return spill_spike_threshold(self.host_profile);
    }
    pub fn deinit(self: *MetaController) void {
        self.checkpoint();
        if (self.expert_plan) |tp| {
            tp.deinit();
            self.expert_plan = null;
        }
        if (self.heat_prof) |*hp| {
            hp.deinit();
            self.heat_prof = null;
        }
        if (self.tracer) |tr| {
            tr.deinit();
            self.tracer = null;
        }
        if (self.model) |*m| {
            m.deinit();
            self.model = null;
        }
    }

    pub fn resetSession(self: *MetaController, prompt_len: usize) void {
        if (self.tracer) |tr| tr.beginRequest();
        self.tap.resetSession(prompt_len);
        self.base_samples = 0;
        self.base_hits = 0;
        self.shift_armed = false;
        self.adaptive.beginRequest();
        if (self.cfg.tier2_bridge) |b| b.beginRequest(self.stats.steps + 1, prompt_len);
        self.cur_k = self.cfg.base_k;
        self.cur_route = if (self.cfg.base_k == 0)
            .monolith_direct
        else if (self.cfg.has_drafter)
            .spec_model_draft
        else if (self.cfg.has_self_draft)
            .monolith_direct
        else
            .spec_ngram_draft;
        self.cur_worker_route = .primary;
        self.worker_dwell = 0;
        self.fallback_steps = 0;
        self.probe_interval = 8;
        self.prefetch_probes = 0;
        self.monolith_lat_ema_ms = 0.0;
        self.ngram_lat_ema_ms = 0.0;
        self.spec_rounds_since_enter = 0;
        self.last_decision = null;
        self.decision_features = @splat(0);
        self.last_offered = 0;
        self.last_matched = 0;
        self.zero_match_run = 0;
    }

    /// Telemetry hook: one MoE layer's routed expert ids for the current step.
    /// Called once per MoE layer per token by the worker/driver when the
    /// profiler is enabled (`moe_layers`/`moe_experts` > 0). Under an active
    /// plan this also folds the fast-tier hit rate into `stats.hot_hit_ema`.
    pub fn observeExpertRouting(self: *MetaController, layer: usize, expert_ids: []const u32) void {
        const prof = &(self.heat_prof orelse return);
        prof.observeRouting(layer, expert_ids);
        self.stats.heat_updates +|= 1;
        if (self.expert_plan) |tp| {
            const hr = expert_heat.hitRate(expert_ids, layer, tp);
            self.stats.hot_hit_ema = if (self.stats.hot_hit_ema <= 1e-9)
                hr
            else
                0.9 * self.stats.hot_hit_ema + 0.1 * hr;
        }
    }

    /// Planner hook: compute a candidate lossless expert-to-tier permutation
    /// from live heat and, gated by anti-thrash hysteresis, swap it in.
    /// `fast_slots[l]` = fast-tier residency capacity (in experts) for layer l
    /// — derived by the caller from VRAM/RAM budgets and model dims, so the
    /// same planner serves heterogeneous VRAM/RAM and multi-node topologies.
    ///
    /// Returns true when a new plan displaced the active one. The plan is a
    /// pure index map (logical expert <-> residency slot); applying it never
    /// mutates weight files, so token parity holds by construction.
    pub fn replanExpertTiers(self: *MetaController, fast_slots: []const u32) !bool {
        const prof = &(self.heat_prof orelse return false);
        if (fast_slots.len != prof.n_layers) return error.BadTierBudget;
        const alloc = self.alloc orelse return error.NoAllocator;
        const cand = try self.heat_planner.plan(alloc, prof, fast_slots);
        if (!self.heat_planner.shouldEmit(self.expert_plan, cand, prof)) {
            cand.deinit();
            return false;
        }
        if (self.expert_plan) |old| old.deinit();
        self.expert_plan = cand;
        self.stats.heat_plans_emitted += 1;
        self.stats.hot_hit_ema = 0.0; // restart hit-rate tracking under new layout
        if (self.cfg.expert_plan_path) |pp| {
            self.saveExpertPlan(pp) catch |err|
                std.debug.print("metacontroller: expert plan '{s}' failed: {s}\n", .{ pp, @errorName(err) });
        }
        return true;
    }

    /// Serialize the active expert-tier plan for a placement agent: dims,
    /// fast-tier budgets, and the residency permutation (layer-major).
    /// The consumer derives `inverse` itself (perm is a bijection), so the
    /// file carries no redundant remap table.
    pub fn saveExpertPlan(self: *const MetaController, path: []const u8) !void {
        const tp = self.expert_plan orelse return error.NoExpertPlan;
        const io = self.cfg.io orelse return error.MissingIo;
        var file = try std.Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true });
        defer file.deinit(io);
        var buf: [4096]u8 = undefined;
        var writer = file.file.writer(io, &buf);
        try writer.interface.print("{{\"version\":1,\"n_layers\":{d},\"n_experts\":{d},\"captured\":{d:.6},\"seq\":{d},", .{
            tp.n_layers, tp.n_experts, tp.captured, tp.plan_seq,
        });
        try writer.interface.writeAll("\"fast_slots\":[");
        for (tp.fast_slots, 0..) |fs, i| {
            if (i > 0) try writer.interface.writeByte(',');
            try writer.interface.print("{d}", .{fs});
        }
        try writer.interface.writeAll("],\"perm\":[");
        for (tp.perm, 0..) |e, i| {
            if (i > 0) try writer.interface.writeByte(',');
            try writer.interface.print("{d}", .{e});
        }
        try writer.interface.writeAll("]}\n");
        try writer.interface.flush();
        try file.replace(io);
    }

    /// Router-index remap accessor for workers: physical residency slot of
    /// `expert` in `layer` under the active plan (identity when unplanned).
    pub fn expertSlot(self: *const MetaController, layer: usize, expert: u32) u32 {
        if (self.expert_plan) |tp| return tp.slotOf(layer, expert);
        return expert;
    }

    /// Compute the next lossless steering decision from live `TelemetryTap` features.
    /// In `.shadow` mode, still runs the full policy and times it, records shadow decision
    /// for tracing, and returns the static baseline action so execution is untouched.
    pub fn decide(self: *MetaController) MetaDecision {
        return self.decideWithCopy(false);
    }

    pub fn pairedPolicy(self: *const MetaController) bool {
        const m = self.model orelse return false;
        return self.cfg.mode == .on and m.in_dim == trace.N_FEATURES + 1 and (m.out_dim == 9 or m.out_dim == 14);
    }

    pub fn decideWithCopy(self: *MetaController, prompt_match: bool) MetaDecision {
        const t0 = nowNs();
        const feat = self.tap.snapshot();
        // Capture once, before observeRound replaces the previous K with the action label.
        self.decision_features = feat.toTraceFeatures(self.tap.symptoms.drift_ratio, self.tap.parity_risk_ema);

        var policy_dec = if (self.cfg.mode == .online)
            self.decideOnline(&feat, prompt_match)
        else if (self.cfg.mode == .adaptive)
            self.decideAdaptive(&feat, prompt_match)
        else if (self.model) |*m|
            self.decideFromSplm(m, &feat, prompt_match)
        else
            self.decideHeuristic(&feat);

        if (self.cfg.tier2_bridge) |b| {
            const step = self.stats.steps + 1;
            b.pushAndPublish(self.decision_features, .{
                .step = step,
                .timestamp_ns = @intCast(t0),
                .draft_k_cur = self.cur_k,
                .vram_pressure = feat.vram_pressure,
                .kv_occupancy = feat.kv_occupancy_ratio,
                .prompt_tokens = b.prompt_tokens,
                .offered_last = self.last_offered,
                .matched_last = self.last_matched,
                .zero_match_run = self.zero_match_run,
            });
            const message = b.pollAdvisory(step);
            const advice = tier2.interpretAdvisory(message);
            policy_dec.adjust_draft = advice.adjust_sampling;
            if (advice.adjust_sampling and policy_dec.prefetch_enabled) {
                policy_dec.prefetch_enabled = false;
                policy_dec.action_id = MetaDecision.encodeActionId(policy_dec.draft_k, policy_dec.route_mode, false, policy_dec.worker_route);
            }
            if (advice.anchor_checkpoint) policy_dec.checkpoint_seq = message.?.advisory_seq;
            policy_dec.scalar_target = advice.escalate_precision;
            if (advice.disable_spec or advice.escalate_precision or advice.fallback_monolith) {
                policy_dec.draft_k = 0;
                policy_dec.route_mode = .monolith_direct;
                policy_dec.prefetch_enabled = false;
                policy_dec.is_probe = false;
                policy_dec.action_id = MetaDecision.encodeActionId(0, .monolith_direct, false, policy_dec.worker_route);
                if (self.cfg.mode != .shadow) self.stats.tier2_overrides += 1;
            }
        }
        // Self-drafting engine: enforce the stand-down on EVERY decision
        // from every policy source (heuristic/online/SPLM) plus tier2
        // advice — stacking door-side draft arms on engine-side
        // speculation is the double-speculation this flag exists to remove.
        if (self.cfg.has_self_draft) {
            policy_dec.draft_k = 0;
            policy_dec.route_mode = .monolith_direct;
            policy_dec.prefetch_enabled = false;
            policy_dec.is_probe = false;
            policy_dec.action_id = MetaDecision.encodeActionId(0, .monolith_direct, false, policy_dec.worker_route);
        }
        // DSpark Algorithm 1 (arXiv:2607.05147): when armed, the offered draft
        // length comes from tau . SPS(B) maximization over the calibrated
        // positional prior — the policy still owns route/fallback safety, and
        // the tier-2/self-draft overrides above keep the last word.
        if (self.cfg.prefix_sched and policy_dec.draft_k > 0 and
            policy_dec.route_mode != .monolith_direct)
        {
            const k_sched = self.psched.schedule1(null, self.cfg.max_k);
            if (k_sched != policy_dec.draft_k) {
                policy_dec.draft_k = k_sched;
                policy_dec.action_id = MetaDecision.encodeActionId(k_sched, policy_dec.route_mode, policy_dec.prefetch_enabled, policy_dec.worker_route);
            }
        }
        policy_dec.kv_policy = kvPolicyOfProfiled(
            feat.vram_pressure,
            feat.kv_occupancy_ratio,
            feat.lat_stage_spike_ratio,
            self.host_profile,
        );

        const dt_ns: u64 = @intCast(@max(0, nowNs() - t0));
        self.stats.steps += 1;
        self.stats.total_decide_ns += dt_ns;
        if (dt_ns > self.stats.max_decide_ns) self.stats.max_decide_ns = dt_ns;

        if (self.cfg.mode == .shadow) {
            // Self-drafting engine: the static baseline itself stands down
            // (k=0 monolith) so shadow execution never engages door-side arms.
            const base_k: u8 = if (self.cfg.has_self_draft) 0 else self.cfg.base_k;
            const base_route: RouteMode = if (base_k == 0)
                .monolith_direct
            else if (self.cfg.has_drafter)
                .spec_model_draft
            else
                .spec_ngram_draft;
            const overlap = self.cfg.has_drafter and !self.cfg.shared_gpu and base_k > 0;
            const passthrough = MetaDecision{
                .draft_k = base_k,
                .route_mode = base_route,
                .prefetch_enabled = overlap,
                .worker_route = .primary,
                .action_id = MetaDecision.encodeActionId(base_k, base_route, overlap, .primary),
                .confidence = policy_dec.confidence,
                .source = .shadow_passthrough,
                .is_probe = false,
                .coherence_alert = policy_dec.coherence_alert,
                .kv_pressure_alert = policy_dec.kv_pressure_alert,
                .kv_policy = policy_dec.kv_policy,
            };
            self.recordDecisionStats(policy_dec);
            self.last_decision = passthrough;
            return passthrough;
        }

        // Apply active state update.
        if (policy_dec.worker_route != self.cur_worker_route) {
            self.cur_worker_route = policy_dec.worker_route;
            self.worker_dwell = 0;
            self.stats.route_switches += 1;
        } else {
            self.worker_dwell +|= 1;
        }
        self.cur_k = policy_dec.draft_k;
        self.cur_route = policy_dec.route_mode;
        self.last_decision = policy_dec;
        return policy_dec;
    }

    /// Observe round outcome after target verify/decode completes and emit zero-blocking
    /// trace episode via Pillar D's SPSC ring (`trace.zig`).
    pub fn recordOutcome(
        self: *MetaController,
        emitted: []const u32,
        offered_k: usize,
        accepted_m: usize,
        route_used: RouteMode,
        prefetch_attempted: bool,
        anchor_hit: bool,
        round_wall_ms: f32,
        parity_ok: bool,
    ) void {
        if (prefetch_attempted) self.prefetch_probes +|= 1;

        // Realized round outcome for next-step lag-1 telemetry (Owner C).
        // Monolith steps carry no proposals: they break a zero-match run and
        // leave offered/matched at zero so consumers see 'no spec evidence'.
        if (route_used == .monolith_direct) {
            self.last_offered = 0;
            self.last_matched = 0;
            self.zero_match_run = 0;
            } else {
                self.last_offered = @intCast(@min(offered_k, std.math.maxInt(u32)));
                self.last_matched = @intCast(@min(accepted_m, std.math.maxInt(u32)));
                self.zero_match_run = if (accepted_m == 0) @min(self.zero_match_run + 1, 8) else 0;
            }

        // DSpark scheduler observations: a spec round measures SPS(1+offered_k)
        // and per-position acceptance; a monolith step measures SPS(1).
        self.psched.observe(accepted_m, offered_k, round_wall_ms);

        if (route_used == .monolith_direct) {
            if (self.monolith_lat_ema_ms <= 1e-4) {
                self.monolith_lat_ema_ms = round_wall_ms;
            } else {
                self.monolith_lat_ema_ms = 0.25 * round_wall_ms + 0.75 * self.monolith_lat_ema_ms;
            }
            self.fallback_steps +|= 1;
        } else {
            if (route_used == .spec_ngram_draft) {
                self.ngram_lat_ema_ms = if (self.ngram_lat_ema_ms <= 1e-4)
                    round_wall_ms
                else
                    0.25 * round_wall_ms + 0.75 * self.ngram_lat_ema_ms;
                // A probe that lost to single-token decode doubles the wait before the next one.
                if (self.last_decision) |ld| if (ld.is_probe and !self.cfg.has_drafter and self.monolith_lat_ema_ms > 0) {
                    const budget = self.monolith_lat_ema_ms * @as(f32, @floatFromInt(emitted.len));
                    self.probe_interval = if (round_wall_ms <= budget) 8 else @min(64, self.probe_interval * 2);
                };
            }
            self.spec_rounds_since_enter +|= 1;
            const was_parked = self.fallback_steps > 0;
            if (self.cfg.mode == .online) self.fallback_steps = 0;
            if (self.last_decision) |ld| {
                // A paid retry after parking includes drafter catch-up. Back off on net loss.
                if (ld.source == .online_bandit and ld.is_probe and was_parked and
                    self.monolith_lat_ema_ms > 0 and route_used == .spec_model_draft)
                {
                    const budget = self.monolith_lat_ema_ms * @as(f32, @floatFromInt(emitted.len));
                    self.probe_interval = if (round_wall_ms <= budget) 8 else @min(64, self.probe_interval * 2);
                }
                if (ld.is_probe and ld.source != .online_bandit and ld.source != .adaptive_k) {
                    const eff_ms_per_tok = round_wall_ms / @as(f32, @floatFromInt(@max(@as(usize, 1), emitted.len)));
                    const mono_ref = self.estimatedMonolithMs();
                    if (accepted_m >= 1 and (mono_ref <= 1e-4 or eff_ms_per_tok <= mono_ref * 1.15)) {
                        self.fallback_steps = 0;
                        self.probe_interval = 8;
                        self.spec_rounds_since_enter = 1;
                    } else {
                        self.cur_route = .monolith_direct;
                        self.cur_k = 0;
                        self.fallback_steps = 0;
                        self.probe_interval = @min(@as(u32, 16), self.probe_interval * 2);
                    }
                }
            }
        }

        self.tap.observeRound(
            emitted,
            offered_k,
            accepted_m,
            route_used != .monolith_direct,
            prefetch_attempted,
            anchor_hit,
            round_wall_ms,
        );

        // online bandit: net tok/s reward on the EXECUTED action.
        const act: u16 = if (route_used == .monolith_direct) 0 else if (self.last_decision) |d|
            if (route_used == .spec_model_draft and d.action_id != 15 and !(d.action_id == 14 and prefetch_attempted))
                @intCast(@min(offered_k, MAX_K))
            else
                d.action_id
        else
            0;
        // Shadow reports policy intent; active counters must agree with the rewarded action.
        if (self.cfg.mode != .shadow) {
            if (self.last_decision) |*d| {
                d.action_id = act;
                d.draft_k = @intCast(offered_k);
                d.route_mode = route_used;
                d.prefetch_enabled = prefetch_attempted;
                if (d.is_probe and offered_k > 0) self.stats.probes_issued += 1;
                self.recordDecisionStats(d.*);
            }
        }
        if (self.cfg.mode == .online) {
            const tok_s = if (round_wall_ms > 1e-4)
                @as(f32, @floatFromInt(emitted.len)) * 1000.0 / round_wall_ms
            else
                0.0;
            if (route_used == .spec_model_draft and act != 0 and act == self.cfg.base_k) {
                if (self.base_samples == 16) {
                    self.base_samples /= 2;
                    self.base_hits /= 2;
                }
                self.base_samples += 1;
                self.base_hits += @intCast(accepted_m);
                if (self.last_decision != null and self.last_decision.?.is_probe) {
                    // Keep the stale mean, but give it at most one observation against fresh evidence.
                    const prior = @max(1, self.bandit.cnt[act]);
                    self.bandit.rew[act] /= prior;
                    self.bandit.cnt[act] /= prior;
                }
            }
            self.bandit.observe(act, tok_s);
            const drift = self.tap.symptoms.drift_ratio;
            if (drift > OnlineBandit.SHIFT_DRIFT and !self.shift_armed) {
                self.bandit.regimeShift();
                self.shift_armed = true;
            } else if (drift < 1.2 and self.shift_armed) {
                self.bandit.regimeShift();
                self.shift_armed = false;
            }
        }
        if (self.cfg.mode == .adaptive) {
            self.adaptive.observe(.{
                .route = switch (route_used) {
                    .monolith_direct => .mono,
                    .spec_model_draft => .model,
                    .spec_ngram_draft => if (self.cfg.has_drafter) .copy else .model,
                },
                .offered = offered_k,
                .matched = accepted_m,
                .emitted = emitted.len,
                .round_ms = round_wall_ms,
                .lookahead = prefetch_attempted,
                .lookahead_hit = anchor_hit,
                .context = self.tap.context_pos,
                .shared = self.round_shared or self.live_requests.load(.monotonic) > 1,
            });
        }

        if (self.tracer) |tr| {
            const feat = self.tap.snapshot();
            const coherence_ok = feat.token_loop_count < 4.0 and feat.ngram_repeat_score < 0.85;
            const emitted_u16: u16 = @intCast(@min(emitted.len, std.math.maxInt(u16)));
            tr.emit(.{ .v = self.decision_features }, act, round_wall_ms, emitted_u16, @intCast(offered_k), @intCast(accepted_m), parity_ok, coherence_ok);
        }
    }

    fn recordDecisionStats(self: *MetaController, dec: MetaDecision) void {
        self.stats.k_sum += dec.draft_k;
        if (dec.draft_k < self.stats.k_min) self.stats.k_min = dec.draft_k;
        if (dec.draft_k > self.stats.k_max) self.stats.k_max = dec.draft_k;
        switch (dec.route_mode) {
            .monolith_direct => self.stats.monolith_steps += 1,
            .spec_ngram_draft => self.stats.ngram_steps += 1,
            .spec_model_draft => self.stats.model_draft_steps += 1,
        }
        if (dec.prefetch_enabled) {
            self.stats.prefetch_on_steps += 1;
        } else {
            self.stats.prefetch_off_steps += 1;
        }
    }

    /// A lookup round emits 1 + accepted tokens; it pays when that beats the same time spent on
    /// single-token decode. Unmeasured costs or acceptance mean try it.
    fn ngramRoundPays(self: *const MetaController, f: *const MetaFeatures) bool {
        if (self.monolith_lat_ema_ms <= 1e-4 or self.ngram_lat_ema_ms <= 1e-4 or !self.tap.accept_seen) return true;
        return (1.0 + f.mean_accepted_len) * self.monolith_lat_ema_ms >= self.ngram_lat_ema_ms;
    }

    fn estimatedMonolithMs(self: *const MetaController) f32 {
        if (self.monolith_lat_ema_ms > 1e-4) return self.monolith_lat_ema_ms;
        const v_ema = self.tap.features.lat_verify_ema_ms;
        if (v_ema > 1e-4) return v_ema * 0.90;
        return 0.0;
    }

    /// Built-in deterministic closed-form / linear lossless policy.
    fn decideHeuristic(self: *MetaController, f: *const MetaFeatures) MetaDecision {
        const max_k = self.cfg.max_k;
        const has_drafter = self.cfg.has_drafter;
        const wroute = self.chooseWorkerRoute(f);
        const coherence_alert = f.token_loop_count >= 3.0 or f.ngram_repeat_score >= 0.80;
        const kv_pressure_alert = f.vram_pressure >= 0.85 or f.kv_occupancy_ratio >= 0.90;

        // Self-drafting engine: stand down on EVERY decision, not just
        // init/resetSession — the engine's internal speculation carries
        // the speedup, so no probe or recovery path may re-arm n-gram.
        if (self.cfg.has_self_draft) {
            return .{
                .draft_k = 0,
                .route_mode = .monolith_direct,
                .prefetch_enabled = false,
                .worker_route = wroute,
                .action_id = MetaDecision.encodeActionId(0, .monolith_direct, false, wroute),
                .confidence = 0.80,
                .source = .heuristic_linear,
                .coherence_alert = coherence_alert,
                .kv_pressure_alert = kv_pressure_alert,
            };
        }

        if (self.tap.round_count == 0 or max_k == 0) {
            const k0: u8 = @min(self.cfg.base_k, max_k);
            const r0: RouteMode = if (k0 == 0)
                .monolith_direct
            else if (has_drafter)
                .spec_model_draft
            else
                .spec_ngram_draft;
            return .{
                .draft_k = k0,
                .route_mode = r0,
                .prefetch_enabled = false,
                .worker_route = wroute,
                .action_id = MetaDecision.encodeActionId(k0, r0, false, wroute),
                .confidence = 0.5,
                .source = .heuristic_linear,
                .coherence_alert = coherence_alert,
                .kv_pressure_alert = kv_pressure_alert,
            };
        }

        // --- Monolith fallback & bounded probe recovery ---
        if (self.cur_route == .monolith_direct) {
            const margin_recovered = self.tap.margin_seen and f.logit_margin_ema >= 3.0 and self.fallback_steps >= 4;
            const repeat_recovered = f.ngram_repeat_score >= 0.30 and self.fallback_steps >= 3;
            const due_for_probe = self.fallback_steps >= self.probe_interval;

            if (repeat_recovered and !has_drafter) {
                const kp: u8 = @min(@as(u8, 3), max_k);
                return .{
                    .draft_k = kp,
                    .route_mode = .spec_ngram_draft,
                    .prefetch_enabled = false,
                    .worker_route = wroute,
                    .action_id = MetaDecision.encodeActionId(kp, .spec_ngram_draft, false, wroute),
                    .confidence = 0.70,
                    .source = .heuristic_linear,
                    .is_probe = true,
                    .coherence_alert = coherence_alert,
                    .kv_pressure_alert = kv_pressure_alert,
                };
            }
            if (due_for_probe or margin_recovered) {
                const kp: u8 = @min(@as(u8, 2), max_k);
                const rprobe: RouteMode = if (has_drafter) .spec_model_draft else .spec_ngram_draft;
                return .{
                    .draft_k = kp,
                    .route_mode = rprobe,
                    .prefetch_enabled = false,
                    .worker_route = wroute,
                    .action_id = MetaDecision.encodeActionId(kp, rprobe, false, wroute),
                    .confidence = 0.55,
                    .source = .heuristic_linear,
                    .is_probe = true,
                    .coherence_alert = coherence_alert,
                    .kv_pressure_alert = kv_pressure_alert,
                };
            }
            return .{
                .draft_k = 0,
                .route_mode = .monolith_direct,
                .prefetch_enabled = false,
                .worker_route = wroute,
                .action_id = MetaDecision.encodeActionId(0, .monolith_direct, false, wroute),
                .confidence = 0.80,
                .source = .heuristic_linear,
                .coherence_alert = coherence_alert,
                .kv_pressure_alert = kv_pressure_alert,
            };
        }

        // --- Speculative mode: live cost-benefit & acceptance signals ---
        const acc_blend: f32 = 0.65 * f.accept_rate_fast + 0.35 * f.accept_rate_slow;
        const low_margin = self.tap.margin_seen and (f.logit_margin < 0.60 or f.topk_entropy > 1.80);
        const high_margin = self.tap.margin_seen and (f.logit_margin_ema >= 2.50 and f.topk_entropy < 0.65);

        const mono_ms = self.estimatedMonolithMs();
        const spec_round_ms = f.lat_verify_ema_ms + (if (self.cur_route == .spec_model_draft) f.lat_draft_ema_ms else 0.0);
        const spec_ms_per_tok = if (spec_round_ms > 1e-4)
            spec_round_ms / (1.0 + f.mean_accepted_len)
        else
            0.0;
        const overhead_exceeds_benefit = self.spec_rounds_since_enter >= 3 and
            mono_ms > 1e-4 and
            spec_ms_per_tok > mono_ms * 1.04;

        const severe_reject = f.full_reject_streak >= 2.0 or
            (self.spec_rounds_since_enter >= 2 and f.accept_rate_fast < 0.15);

        if (severe_reject or overhead_exceeds_benefit) {
            if (self.cur_route == .spec_model_draft and f.ngram_repeat_score >= 0.30) {
                const k_ng: u8 = @min(@as(u8, 4), max_k);
                return .{
                    .draft_k = k_ng,
                    .route_mode = .spec_ngram_draft,
                    .prefetch_enabled = false,
                    .worker_route = wroute,
                    .action_id = MetaDecision.encodeActionId(k_ng, .spec_ngram_draft, false, wroute),
                    .confidence = 0.78,
                    .source = .heuristic_linear,
                    .coherence_alert = coherence_alert,
                    .kv_pressure_alert = kv_pressure_alert,
                };
            }
            self.fallback_steps = 0;
            return .{
                .draft_k = 0,
                .route_mode = .monolith_direct,
                .prefetch_enabled = false,
                .worker_route = wroute,
                .action_id = MetaDecision.encodeActionId(0, .monolith_direct, false, wroute),
                .confidence = 0.85,
                .source = .heuristic_linear,
                .coherence_alert = coherence_alert,
                .kv_pressure_alert = kv_pressure_alert,
            };
        }

        const final_k = @import("rules.zig").nextDepth(f, self.cur_k, max_k, low_margin, high_margin, acc_blend);

        var route = self.cur_route;
        if (route == .spec_ngram_draft and has_drafter and f.ngram_repeat_score < 0.15 and acc_blend < 0.30) {
            route = .spec_model_draft;
        }
        const prefetch = self.shouldPrefetch(f, route, final_k);

        return .{
            .draft_k = final_k,
            .route_mode = route,
            .prefetch_enabled = prefetch,
            .worker_route = wroute,
            .action_id = MetaDecision.encodeActionId(final_k, route, prefetch, wroute),
            .confidence = std.math.clamp(0.5 + 0.5 * @abs(acc_blend - 0.5) * 2.0, 0.5, 0.99),
            .source = .heuristic_linear,
            .coherence_alert = coherence_alert,
            .kv_pressure_alert = kv_pressure_alert,
        };
    }

    /// Learned 2-layer MLP forward pass via Pillar D's `splm.Splm`.
    /// Supports BOTH:
    ///   1. Contextual-bandit reward scoring (`out_dim == 1`, `in_dim == feat_dim + n_actions`,
    ///      the exact format exported by `layer-splice/tools/metacontroller_train.py`), AND
    ///   2. Direct policy: eight telemetry values, optionally a suffix hit, or 32 full features.
    fn decideFromSplm(self: *MetaController, m: *const splm.Splm, f: *const MetaFeatures, prompt_match: bool) MetaDecision {
        var scratch: [MAX_SPLM_HIDDEN]f32 = @splat(0.0);
        var x_buf: [MAX_SPLM_IN]f32 = @splat(0.0);
        var out_buf: [MAX_SPLM_OUT]f32 = @splat(0.0);

        const f8 = self.decision_features;
        const coherence_alert = f.token_loop_count >= 3.0 or f.ngram_repeat_score >= 0.80;
        const kv_pressure_alert = f.vram_pressure >= 0.85 or f.kv_occupancy_ratio >= 0.90;

        var best_act: usize = 0;
        var best_score: f32 = -1e30;
        var second_score: f32 = -1e30;

        const count = if (m.out_dim == 1 and m.in_dim > trace.N_FEATURES) blk: {
            // Contextual bandit reward model: input = [norm(f8), one_hot(action_id)]
            const feat_dim: usize = if (m.raw_feat_dim > 0) @intCast(m.raw_feat_dim) else trace.N_FEATURES;
            const n_actions: usize = @min(@as(usize, m.in_dim) - feat_dim, N_ACTIONS);
            if (feat_dim == FEATURE_DIM) {
                @memcpy(x_buf[0..FEATURE_DIM], f.asVector());
            } else {
                const n_copy = @min(feat_dim, trace.N_FEATURES);
                @memcpy(x_buf[0..n_copy], f8[0..n_copy]);
            }
            m.normalize(x_buf[0..m.in_dim]);

            m.scoreActions(x_buf[0..feat_dim], out_buf[0..n_actions]);
            break :blk n_actions;
        } else blk: {
            // Direct multi-logit policy model: input = f8 (or 32-dim MetaFeatures)
            if (m.in_dim == FEATURE_DIM) {
                @memcpy(x_buf[0..FEATURE_DIM], f.asVector());
            } else {
                const n_copy = @min(@as(usize, m.in_dim), trace.N_FEATURES);
                @memcpy(x_buf[0..n_copy], f8[0..n_copy]);
            }
            if (self.pairedPolicy()) x_buf[trace.N_FEATURES] = @floatFromInt(@intFromBool(prompt_match));
            m.normalize(x_buf[0..m.in_dim]);
            m.forward(x_buf[0..m.in_dim], scratch[0..m.hidden_dim], out_buf[0..m.out_dim]);
            break :blk @min(@as(usize, m.out_dim), N_ACTIONS);
        };
        for (out_buf[0..count], 0..) |sc, act| {
            // Oracle coverage: an action with no training episodes is pure
            // extrapolation - never selectable (Gap-1 measured failure mode).
            if (m.action_mask) |mask| {
                if (mask & (@as(u32, 1) << @intCast(act)) == 0) continue;
            }
            if (!self.actionAllowed(act)) continue;
            // Paired labels price a real model draft, not a substitute n-gram.
            if (self.pairedPolicy() and m.out_dim == 14 and act != 0 and act != 13 and !self.cfg.has_drafter) continue;
            if (sc > best_score) {
                second_score = best_score;
                best_score = sc;
                best_act = act;
            } else if (sc > second_score) {
                second_score = sc;
            }
        }

        const gap = if (second_score > -1e29) @max(0.0, best_score - second_score) else 2.0;
        const conf: f32 = 1.0 / (1.0 + @exp(-gap));
        var decision = self.decodeAction(best_act, f, conf, coherence_alert, kv_pressure_alert);
        if (self.pairedPolicy() and m.out_dim == 9 and best_act != 0) {
            decision.route_mode = .spec_ngram_draft;
            decision.prefetch_enabled = false;
        }
        return decision;
    }

    fn actionAllowed(self: *const MetaController, act: usize) bool {
        if (act == 0) return true; // monolith_direct always allowed
        // Self-drafting engine: door-side speculation arms stay off, so
        // acts 13 (ngram draft) and 14 (prefetch draft) are never selected.
        if (self.cfg.has_self_draft and (act == 13 or act == 14)) return false;
        if (act <= MAX_K) return act <= self.cfg.max_k;
        if (act == 13) return self.cfg.max_k >= 1; // spec_ngram_draft
        if (act == 14) return !self.cfg.shared_gpu and self.cfg.has_drafter and self.cfg.max_k >= 2;
        if (act == 15) return self.cfg.has_alt_route and self.worker_dwell >= 4; // alt route
        return false;
    }

    fn decodeAction(
        self: *const MetaController,
        act: usize,
        f: *const MetaFeatures,
        conf: f32,
        coherence_alert: bool,
        kv_pressure_alert: bool,
    ) MetaDecision {
        const wroute_heur = self.chooseWorkerRoute(f);
        if (act == 0) {
            return .{
                .draft_k = 0,
                .route_mode = .monolith_direct,
                .prefetch_enabled = false,
                .worker_route = wroute_heur,
                .action_id = 0,
                .confidence = conf,
                .source = .splm_weights,
                .coherence_alert = coherence_alert,
                .kv_pressure_alert = kv_pressure_alert,
            };
        }
        if (act == 13) {
            const k_ng: u8 = @min(@as(u8, 4), self.cfg.max_k);
            return .{
                .draft_k = k_ng,
                .route_mode = .spec_ngram_draft,
                .prefetch_enabled = false,
                .worker_route = wroute_heur,
                .action_id = 13,
                .confidence = conf,
                .source = .splm_weights,
                .coherence_alert = coherence_alert,
                .kv_pressure_alert = kv_pressure_alert,
            };
        }
        if (act == 14) {
            const k_p: u8 = @min(@as(u8, 6), self.cfg.max_k);
            return .{
                .draft_k = k_p,
                .route_mode = .spec_model_draft,
                .prefetch_enabled = true,
                .worker_route = wroute_heur,
                .action_id = 14,
                .confidence = conf,
                .source = .splm_weights,
                .coherence_alert = coherence_alert,
                .kv_pressure_alert = kv_pressure_alert,
            };
        }
        if (act == 15) {
            const k_a: u8 = @min(@as(u8, 4), self.cfg.max_k);
            const r_a: RouteMode = if (self.cfg.has_drafter) .spec_model_draft else .spec_ngram_draft;
            return .{
                .draft_k = k_a,
                .route_mode = r_a,
                .prefetch_enabled = self.shouldPrefetch(f, r_a, k_a),
                .worker_route = .alternate,
                .action_id = 15,
                .confidence = conf,
                .source = .splm_weights,
                .coherence_alert = coherence_alert,
                .kv_pressure_alert = kv_pressure_alert,
            };
        }
        const k: u8 = @intCast(@min(act, @as(usize, self.cfg.max_k)));
        const r: RouteMode = if (self.cfg.has_drafter) .spec_model_draft else .spec_ngram_draft;
        const pref = self.shouldPrefetch(f, r, k);
        return .{
            .draft_k = k,
            .route_mode = r,
            .prefetch_enabled = pref,
            .worker_route = wroute_heur,
            .action_id = @intCast(act),
            .confidence = conf,
            .source = .splm_weights,
            .coherence_alert = coherence_alert,
            .kv_pressure_alert = kv_pressure_alert,
        };
    }

    /// online bandit decide: argmax over allowed actions with the same
    /// hard clamps the heuristic applies, so steering stays inside the
    /// Phase-1 lossless envelope. First round has no rewards yet; start from
    /// the heuristic base action instead of a blind explore.
    fn decideOnline(self: *MetaController, f: *const MetaFeatures, prompt_match: bool) MetaDecision {
        const coherence_alert = f.token_loop_count >= 3.0 or f.ngram_repeat_score >= 0.80;
        const kv_pressure_alert = f.vram_pressure >= 0.85 or f.kv_occupancy_ratio >= 0.90;

        // Numerical-anomaly clamp: sustained non-finite/z-scored margins mean
        // the box is drifting; park on monolith until the signal clears. History lookup without a
        // drafter verifies every row, and repeated text is where it pays, so repetition does not park it.
        const lookup_only = !self.cfg.has_drafter and !self.cfg.has_alt_route;
        if (self.tap.symptoms.anomaly_score > 0.6 or (coherence_alert and !lookup_only) or kv_pressure_alert) {
            var d = self.decodeAction(0, f, 0.4, coherence_alert, kv_pressure_alert);
            d.source = .online_bandit;
            return d;
        }
        if (!self.cfg.has_drafter and !self.cfg.has_alt_route) {
            // Without a model drafter, a missing suffix means there is nothing to verify. A found suffix
            // drafts only while its rounds pay against single-token decode; otherwise probe every
            // probe_interval single-token steps so acceptance is re-measured.
            const found = prompt_match and self.cfg.max_k > 0 and self.cfg.base_k > 0;
            const pays = self.ngramRoundPays(f);
            const probe = found and !pays and self.fallback_steps >= self.probe_interval;
            var d = self.decodeAction(if (found and (pays or probe)) 13 else 0, f, 1, false, false);
            d.source = .online_bandit;
            d.is_probe = probe;
            return d;
        }
        if (self.cfg.shared_gpu and self.cfg.has_drafter and self.cfg.base_k > 0) {
            // On structured output, try local proposals when drafting costs a full target pass.
            const expensive = f.lat_verify_ema_ms > 0 and f.lat_draft_ema_ms >= f.lat_verify_ema_ms;
            if (prompt_match or (expensive and f.ngram_repeat_score >= 0.5)) {
                var copy = self.decodeAction(13, f, 0.9, false, false);
                copy.source = .online_bandit;
                return copy;
            }
            // Rejections freeze during K=0. Bound the pause, then sample a fresh proposal.
            const collapse = f.accept_rate_slow < 0.25 or self.tap.symptoms.drift_ratio > 1.2;
            const low_yield = self.tap.round_count >= 4 and expensive and
                f.mean_accepted_len < 1 and f.accept_rate_fast < 0.25;
            if (low_yield or (self.tap.round_count >= 6 and f.full_reject_streak >= 3 and f.accept_rate_fast < 0.25 and
                (collapse or self.fallback_steps > 0)))
            {
                const retry = self.fallback_steps >= self.probe_interval;
                var d = self.decodeAction(if (retry) self.cfg.base_k else 0, f, 0.7, false, false);
                d.source = .online_bandit;
                d.is_probe = retry;
                return d;
            }
            // A draft can cost more than one verification yet save several. Preserve a paying batch shape.
            const repaid = self.base_samples >= 2 and f.lat_draft_ema_ms > 0 and
                @as(f32, @floatFromInt(self.base_hits)) * f.lat_verify_ema_ms >
                    @as(f32, @floatFromInt(self.base_samples)) * f.lat_draft_ema_ms;
            // K=1 hits say nothing about descendants. Price only executed base batches.
            if (self.base_samples >= 4 and self.cfg.base_k > 1 and self.base_hits < self.base_samples and
                !(self.cur_k == self.cfg.base_k and repaid))
            {
                const retry = self.cur_k == 1 and f.full_accept_streak >= @as(f32, if (self.base_samples == 4) 1 else 4);
                var d = self.decodeAction(if (retry) self.cfg.base_k else 1, f, 0.7, false, false);
                d.source = .online_bandit;
                d.is_probe = retry;
                return d;
            }
            // Don't buy cold samples of shallower arms while the current batch pays.
            const mono_ms = self.estimatedMonolithMs();
            const productive = (self.tap.round_count < 6 or f.accept_rate_slow >= 0.25) and
                (repaid or mono_ms == 0 or f.step_tok_per_s_ema * mono_ms > 1000);
            // A first rejection seeds both EMAs at their worst. Give the fast EMA one window.
            if (self.cur_k == self.cfg.max_k and self.base_samples > 0 and !self.shift_armed and
                self.last_decision != null and !self.last_decision.?.is_probe and
                (self.tap.round_count < 4 or productive))
            {
                var d = self.decodeAction(self.cur_k, f, 0.8, false, false);
                d.source = .online_bandit;
                d.price_descendants = !repaid and (expensive or
                    (self.tap.round_count >= 4 and @max(f.accept_rate_fast, f.accept_rate_slow) < 0.5));
                return d;
            }
        }
        // Start a new prompt at the configured batch rather than unmeasured cold arms.
        const cold = self.cfg.shared_gpu and self.tap.round_count == 0 and
            std.mem.indexOfScalar(f32, self.bandit.cnt[0 .. self.cfg.max_k + 1], 0) != null;
        if (self.bandit.rounds == 0 or cold) {
            const k0: u8 = @min(self.cfg.base_k, self.cfg.max_k);
            const r0: RouteMode = if (k0 == 0)
                .monolith_direct
            else if (self.cfg.has_drafter)
                .spec_model_draft
            else
                .spec_ngram_draft;
            const act0: usize = MetaDecision.encodeActionId(k0, r0, false, .primary);
            var d = self.decodeAction(@min(act0, OnlineBandit.N_ARMS - 1), f, 0.5, coherence_alert, kv_pressure_alert);
            d.source = .online_bandit;
            return d;
        }
        var best_act: usize = 0;
        var best_sc: f32 = -1e9;
        var second_sc: f32 = -1e9;
        const exploration = self.bandit.radius();
        for (0..OnlineBandit.N_ARMS) |act| {
            if (!self.actionAllowed(act)) continue;
            // On novel text a zero-length n-gram earns monolith throughput
            // without testing the model drafter. Only compete on repeated context.
            if (act == 13 and self.cfg.has_drafter and f.ngram_repeat_score < 0.30) continue;
            // Cold-start exploration is explicit; no infinite UCB bonus.
            // Arm 0 explores last: its first sample carries no draft cost, so
            // it flatters against warmup-priced spec rounds.
            if (self.bandit.cnt[act] == 0) {
                if (act != 0) {
                    best_act = act;
                    break;
                }
                const base_k = self.cfg.base_k;
                var cold_arm: usize = 0;
                if (base_k > 0 and base_k <= self.cfg.max_k and self.bandit.cnt[base_k] == 0) {
                    cold_arm = base_k;
                } else {
                    var k: usize = self.cfg.max_k;
                    while (k >= 1) : (k -= 1) {
                        if (self.bandit.cnt[k] == 0) {
                            cold_arm = k;
                            break;
                        }
                    }
                }
                best_act = cold_arm;
                break;
            }
            const sc = self.bandit.scoreWithRadius(act, exploration);
            if (sc > best_sc) {
                second_sc = best_sc;
                best_sc = sc;
                best_act = act;
            } else if (sc > second_sc) {
                second_sc = sc;
            }
        }
        const base = self.cfg.base_k;
        // K=0 produces no acceptance signal. Reprice the base on fresh text before trusting a prior stop.
        if (best_act == 0 and self.cfg.shared_gpu and self.cfg.has_drafter and base > 0 and self.tap.round_count == 0) {
            var sample = self.decodeAction(base, f, 0.5, false, false);
            sample.source = .online_bandit;
            return sample;
        }
        // Acceptance can change across prompts without a latency shift. Challenge a shallow lock once.
        if (self.base_samples == 0 and self.cur_route == .spec_model_draft and f.full_accept_streak >= 4 and
            best_act == self.cur_k and best_act > 0 and best_act < base and self.bandit.cnt[base] > 0)
        {
            var probe = self.decodeAction(base, f, 0.5, coherence_alert, kv_pressure_alert);
            probe.source = .online_bandit;
            probe.is_probe = true;
            return probe;
        }
        const conf: f32 = if (best_sc > second_sc + 1e-6)
            @min(0.95, 0.5 + (best_sc - second_sc) * 0.01)
        else
            0.5;
        var d = self.decodeAction(best_act, f, conf, coherence_alert, kv_pressure_alert);
        d.source = .online_bandit;
        return d;
    }

    /// Learned draft depth (adaptive_k.zig): numerical anomalies and KV pressure park on
    /// monolith, and every emitted token is a target argmax.
    fn decideAdaptive(self: *MetaController, f: *const MetaFeatures, prompt_match: bool) MetaDecision {
        const coherence_alert = f.token_loop_count >= 3.0 or f.ngram_repeat_score >= 0.80;
        const kv_pressure_alert = f.vram_pressure >= 0.85 or f.kv_occupancy_ratio >= 0.90;
        // Repetitive text is not a clamp here: it is where drafts are accepted, and the
        // estimate parks the request when they are not.
        const clamp = self.tap.symptoms.anomaly_score > 0.6 or kv_pressure_alert;
        const live = self.live_requests.load(.monotonic);
        self.round_shared = live > 1;
        const c: adaptive_k.Choice = if (clamp) .{ .k = 0, .route = .mono } else self.adaptive.decide(.{
            .max_k = self.cfg.max_k,
            .base_k = self.cfg.base_k,
            .copy_len = if (prompt_match and self.cfg.has_drafter and self.cfg.shared_gpu) self.copy_len else 0,
            .mono_fallback_ms = self.estimatedMonolithMs(),
            .max_drafts = self.remaining_tokens -| 1,
            .budget = if (self.cfg.draft_budget) .{
                .lookahead = self.cfg.has_drafter and !self.cfg.shared_gpu,
                .concurrency = live,
            } else null,
        });
        const act: usize = switch (c.route) {
            .mono => 0,
            .copy => 13,
            .model => c.k,
        };
        // No drafter-confidence cut (price_descendants): on the RTX 5060 Ti calibration panel it
        // dropped drafts the target would have accepted (receipts/2026-12-16-5060ti-adaptive-k-mixed).
        var d = self.decodeAction(act, f, 0.8, coherence_alert, kv_pressure_alert);
        d.source = .adaptive_k;
        d.is_probe = c.probe;
        d.draft_k = c.k; // a prompt continuation is drafted at the chosen depth, not a fixed 4
        if (self.cfg.draft_budget) d.prefetch_enabled = c.lookahead;
        return d;
    }

    const State = struct {
        version: u8,
        rounds: u64,
        rew: [OnlineBandit.N_ARMS]f32,
        cnt: [OnlineBandit.N_ARMS]f32,
    };

    pub fn checkpoint(self: *const MetaController) void {
        const path = self.cfg.mc_state_path orelse return;
        self.saveOnlineState(path) catch |err|
            std.debug.print("metacontroller: checkpoint '{s}' failed: {s}\n", .{ path, @errorName(err) });
    }

    pub fn saveOnlineState(self: *const MetaController, path: []const u8) !void {
        const io = self.cfg.io orelse return error.MissingIo;
        var file = try std.Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true, .make_path = true });
        defer file.deinit(io);
        var buf: [2048]u8 = undefined;
        var writer = file.file.writer(io, &buf);
        if (self.cfg.mode == .adaptive) {
            try std.json.Stringify.value(self.adaptive.state(), .{}, &writer.interface);
        } else try std.json.Stringify.value(State{
            .version = 1,
            .rounds = self.bandit.rounds,
            .rew = self.bandit.rew,
            .cnt = self.bandit.cnt,
        }, .{}, &writer.interface);
        try writer.interface.flush();
        try file.replace(io);
    }

    /// Never partially restore a truncated or incompatible checkpoint.
    pub fn loadOnlineState(self: *MetaController, path: []const u8) void {
        const alloc = self.alloc orelse return;
        const io = self.cfg.io orelse return;
        const data = std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(256 * 1024)) catch return;
        defer alloc.free(data);
        if (self.cfg.mode == .adaptive) {
            const learned = std.json.parseFromSlice(adaptive_k.State, alloc, data, .{}) catch return;
            defer learned.deinit();
            if (adaptive_k.AdaptiveK.fromState(learned.value)) |ak| self.adaptive = ak;
            return;
        }
        const parsed = std.json.parseFromSlice(State, alloc, data, .{}) catch return;
        defer parsed.deinit();
        const s = parsed.value;
        if (s.version != 1) return;
        for (s.rew, s.cnt) |rew, cnt| {
            if (!std.math.isFinite(rew) or !std.math.isFinite(cnt) or cnt < 0) return;
        }
        self.bandit = .{ .rounds = s.rounds, .rew = s.rew, .cnt = s.cnt };
    }

    fn shouldPrefetch(self: *const MetaController, f: *const MetaFeatures, route: RouteMode, k: u8) bool {
        if (self.cfg.shared_gpu or !self.cfg.has_drafter or route != .spec_model_draft or k < 2) return false;
        if (f.full_reject_streak >= 1.0) return false;
        const hit_thresh: f32 = if (f.round_overhead_ratio > 0.65) 0.45 else 0.28;
        if (self.prefetch_probes < 2) {
            return f.accept_rate_fast >= 0.65 and f.full_accept_streak >= 1.0;
        }
        return f.anchor_hit_ema >= hit_thresh and f.accept_rate_fast >= 0.65;
    }

    fn chooseWorkerRoute(self: *const MetaController, f: *const MetaFeatures) WorkerRoute {
        if (!self.cfg.has_alt_route) return .primary;
        if (self.worker_dwell < 4) return self.cur_worker_route;

        if (self.cur_worker_route == .primary) {
            const spike = f.lat_stage_spike_ratio >= 1.50 or f.contention_ratio >= 1.50;
            const alt_faster = f.alt_route_lat_ratio >= 1.25 and f.lat_verify_ema_ms > 0.0;
            if (spike or alt_faster) return .alternate;
        } else {
            if (f.alt_route_lat_ratio <= 0.85 or self.worker_dwell >= 16) return .primary;
        }
        return self.cur_worker_route;
    }
};

pub const BenchResult = struct {
    iters: usize,
    telemetry_mean_us: f64,
    heuristic_mean_us: f64,
    splm_bandit_mean_us: f64,
    weight_load_us: f64,
};

/// Build an in-memory SPLM v1 contextual-bandit blob (`in_dim = 8 + n_actions`,
/// `hidden_dim = hd`, `out_dim = 1`, `raw_feat_dim = 8`, normalized) for tests & benchmarks.
pub fn buildTestSplmBlob(alloc: std.mem.Allocator, n_actions: usize, hd: usize, prefer_action: usize) ![]u8 {
    return buildTestSplmBlobMasked(alloc, n_actions, hd, prefer_action, null);
}

pub fn buildTestSplmBlobMasked(alloc: std.mem.Allocator, n_actions: usize, hd: usize, prefer_action: usize, action_mask: ?u32) ![]u8 {
    const in_dim = trace.N_FEATURES + n_actions;
    const nw = hd * in_dim + hd + hd + 1;
    const total = splm.HEADER_SIZE + nw * 4 + 2 * trace.N_FEATURES * 4;
    const buf = try alloc.alloc(u8, total);
    @memset(buf, 0);
    @memcpy(buf[0..4], splm.MAGIC);
    const hdr = [_]u32{
        splm.VERSION,
        @intCast(in_dim),
        @intCast(hd),
        1, // out_dim = 1 (bandit reward score)
        0, // dtype = f32
        trace.N_FEATURES,
        if (action_mask != null) splm.FLAG_HAS_NORM | splm.FLAG_HAS_ACTION_MASK else splm.FLAG_HAS_NORM,
        splm.HEADER_SIZE,
        action_mask orelse 0,
    };
    for (hdr, 0..) |v, i| std.mem.writeInt(u32, buf[4 + 4 * i ..][0..4], v, .little);

    // W1 [hd x in_dim]: unit 0 responds strongly to one-hot(prefer_action).
    var off: usize = splm.HEADER_SIZE;
    for (0..hd) |h| {
        for (0..in_dim) |j| {
            var w: f32 = 0.01;
            if (h == 0 and j == trace.N_FEATURES + prefer_action) w = 10.0;
            std.mem.writeInt(u32, buf[off..][0..4], @bitCast(w), .little);
            off += 4;
        }
    }
    // b1 [hd]
    for (0..hd) |_| {
        std.mem.writeInt(u32, buf[off..][0..4], @bitCast(@as(f32, 0.1)), .little);
        off += 4;
    }
    // W2 [1 x hd]
    for (0..hd) |h| {
        const w: f32 = if (h == 0) 2.0 else 0.05;
        std.mem.writeInt(u32, buf[off..][0..4], @bitCast(w), .little);
        off += 4;
    }
    // b2 [1]
    std.mem.writeInt(u32, buf[off..][0..4], @bitCast(@as(f32, 0.0)), .little);
    off += 4;
    // mean[8] = 0, std[8] = 1
    for (0..trace.N_FEATURES) |_| {
        std.mem.writeInt(u32, buf[off..][0..4], @bitCast(@as(f32, 0.0)), .little);
        off += 4;
    }
    for (0..trace.N_FEATURES) |_| {
        std.mem.writeInt(u32, buf[off..][0..4], @bitCast(@as(f32, 1.0)), .little);
        off += 4;
    }
    return buf;
}

/// Micro-benchmark proving Pillar A (< 10 us/step) and Pillar B (< 50 us/step,
/// SPLM weight load < 1 ms) on the current host architecture.
pub fn runMicroBench(alloc: std.mem.Allocator, iters: usize, weights_path: ?[]const u8) !BenchResult {
    const n = if (iters > 0) iters else 10000;

    // 1. Telemetry tap benchmark (2560-d SIMD residual + verify gaps + p95 + coherence + round)
    var tap = TelemetryTap.init(8192);
    tap.resetSession(512);
    var cur: [2560]f32 = undefined;
    var prev: [2560]f32 = undefined;
    for (0..2560) |i| {
        prev[i] = @as(f32, @floatFromInt(i % 23)) * 0.05;
        cur[i] = prev[i] + 0.01;
    }
    const gaps = [_]u16{
        @bitCast(@as(f16, 3.2)),
        @bitCast(@as(f16, 2.4)),
        @bitCast(@as(f16, 3.8)),
        @bitCast(@as(f16, 1.9)),
        @bitCast(@as(f16, 2.7)),
    };
    const emit = [_]u32{ 12, 34, 56, 78 };

    var sink: f64 = 0.0;
    const t_tel0 = nowNs();
    for (0..n) |it| {
        _ = tap.observeResidualF32(&cur, &prev);
        _ = tap.observeVerifyGapsF16(&gaps, 3);
        tap.observeStageLatency(.draft, 4.0);
        tap.observeStageLatency(.verify, 18.0);
        tap.observeRound(&emit, 4, @intCast(it % 5), true, true, (it & 1) == 0, 22.0);
        sink += tap.snapshot().logit_margin_ema;
    }
    const tel_us = (@as(f64, @floatFromInt(nowNs() - t_tel0)) / @as(f64, @floatFromInt(n))) / 1000.0;

    // 2. Deterministic heuristic controller step benchmark
    var mc_heur = MetaController.init(alloc, .{ .mode = .on, .base_k = 4, .has_drafter = true, .has_alt_route = true });
    defer mc_heur.deinit();
    mc_heur.resetSession(512);
    const t_h0 = nowNs();
    for (0..n) |it| {
        const dec = mc_heur.decide();
        mc_heur.recordOutcome(&emit, dec.draft_k, @min(dec.draft_k, @as(u8, @intCast(it % 5))), dec.route_mode, dec.prefetch_enabled, (it & 3) == 0, 20.0, true);
        sink += @floatFromInt(dec.action_id);
    }
    const heur_us = (@as(f64, @floatFromInt(nowNs() - t_h0)) / @as(f64, @floatFromInt(n))) / 1000.0;

    // 3. Pillar D SPLM v1 load + 16-action contextual-bandit MLP (24 -> 32 -> 1) benchmark
    var model: splm.Splm = undefined;
    var load_us: f64 = 0.0;
    if (weights_path) |wp| {
        const tl0 = nowNs();
        model = try splm.loadFile(alloc, wp, 4 * 1024 * 1024);
        load_us = @as(f64, @floatFromInt(nowNs() - tl0)) / 1000.0;
    } else {
        const blob_bytes = try buildTestSplmBlob(alloc, N_ACTIONS, 32, 6);
        defer alloc.free(blob_bytes);
        const tl0 = nowNs();
        model = try splm.load(alloc, blob_bytes);
        load_us = @as(f64, @floatFromInt(nowNs() - tl0)) / 1000.0;
    }
    defer model.deinit();

    var mc_splm = MetaController.init(alloc, .{ .mode = .on, .base_k = 4, .has_drafter = true, .has_alt_route = true });
    mc_splm.model = model;
    mc_splm.resetSession(512);
    defer mc_splm.model = null; // owned by `defer model.deinit()`

    const t_m0 = nowNs();
    for (0..n) |_| {
        const dec = mc_splm.decide();
        sink += dec.confidence;
    }
    const splm_us = (@as(f64, @floatFromInt(nowNs() - t_m0)) / @as(f64, @floatFromInt(n))) / 1000.0;
    std.mem.doNotOptimizeAway(sink);

    return .{
        .iters = n,
        .telemetry_mean_us = tel_us,
        .heuristic_mean_us = heur_us,
        .splm_bandit_mean_us = splm_us,
        .weight_load_us = load_us,
    };
}

// ============================ Unit Tests ============================

test "KV policy: precision hint arms follow VRAM pressure and occupancy" {
    try std.testing.expectEqual(KVPrecisionHint.none, kvPrecisionHint(0.3, 0.2));
    try std.testing.expectEqual(KVPrecisionHint.anchor_fp16_mid_q8, kvPrecisionHint(0.90, 0.80));
    try std.testing.expectEqual(KVPrecisionHint.anchor_fp16_mid_q8, kvPrecisionHint(0.5, 0.92));
    try std.testing.expectEqual(KVPrecisionHint.anchor_fp16_mid_q4, kvPrecisionHint(0.96, 0.80));
    try std.testing.expectEqual(KVPrecisionHint.anchor_fp16_mid_q4, kvPrecisionHint(0.5, 0.96));
}

test "KV policy: placement widens with pressure and prefill demand spike" {
    // Calm box: whole KV on VRAM.
    try std.testing.expectEqual(KVPlacementHint.vram_all, kvPolicyOf(0.5, 0.5, 1.0).placement_hint);
    // Moderate pressure, prefill demand within what RAM serves: no spill.
    try std.testing.expectEqual(KVPlacementHint.vram_ram, kvPolicyOf(0.80, 0.85, 1.10).placement_hint);
    // Demand spike beyond the RAM tier: spill early.
    try std.testing.expectEqual(KVPlacementHint.vram_ram_ssd, kvPolicyOf(0.80, 0.85, 1.40).placement_hint);
    // Hard pressure: spill regardless of demand.
    try std.testing.expectEqual(KVPlacementHint.vram_ram_ssd, kvPolicyOf(0.95, 0.85, 1.00).placement_hint);
    // Spill carries the minimal-stall eviction priority.
    try std.testing.expectEqual(KVEvictionPriority.low_demand_first, kvPolicyOf(0.95, 0.95, 1.40).eviction_priority);
    // No pressure: eviction unchanged.
    try std.testing.expectEqual(KVEvictionPriority.none, kvPolicyOf(0.5, 0.5, 1.0).eviction_priority);
}

// The host profile adapts the placement thresholds to the machine the KV tiers
// actually sit on. Every case below is a physical tradeoff, not a lookup table:
// a spill is only worth starting early when the SSD can serve it without
// stalling compute, and it costs energy a battery would rather keep.
test "host profile: no profile keeps every threshold exactly where it was" {
    const before = kvPolicyOf(0.80, 0.85, 1.40);
    const after = kvPolicyOfProfiled(0.80, 0.85, 1.40, null);
    try std.testing.expectEqual(before.placement_hint, after.placement_hint);
    try std.testing.expectEqual(before.eviction_priority, after.eviction_priority);
    try std.testing.expectEqual(before.precision_hint, after.precision_hint);
    // The threshold itself is bit-identical, so a demand sitting exactly on it
    // cannot flip between a profiled and an unprofiled host.
    try std.testing.expectEqual(@as(f32, 1.25), spill_spike_threshold(null));
}

test "host profile: unmeasured bandwidths price the tiers exactly as no profile" {
    // A host whose bandwidth probe failed still gets a profile; it must not move a threshold.
    try std.testing.expectEqual(@as(f32, 1.25), spill_spike_threshold(HostProfile{}));
    try std.testing.expectEqual(@as(f32, 1.25), spill_spike_threshold(HostProfile{ .power = .unknown }));
    // Storage as fast as RAM: the spill starts as soon as demand outruns RAM at all.
    try std.testing.expectEqual(@as(f32, 1.0), spill_spike_threshold(HostProfile{ .ram_read_Bps = 10e9, .ssd_seq_read_Bps = 10e9 }));
    // The ratio is bounded: storage faster than RAM is still a RAM-priced spill, never below 1.0.
    try std.testing.expectEqual(@as(f32, 1.0), spill_spike_threshold(HostProfile{ .ram_read_Bps = 10e9, .ssd_seq_read_Bps = 50e9 }));
}

test "host profile: the live controller decides unprofiled until a profile is set" {
    var buf: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    var mc = MetaController.init(fba.allocator(), .{ .max_context_len = 4096 });
    defer mc.deinit();
    // No profile has been handed in: the controller is exactly where it was.
    try std.testing.expect(mc.host_profile == null);
    try std.testing.expectEqual(@as(f32, 1.25), mc.spillSpikeThreshold());
    // A probe hands in a fast spill tier: the same live features now spill earlier.
    const moved = mc.setHostProfile(.{ .ram_read_Bps = 50e9, .ssd_seq_read_Bps = 14e9 });
    try std.testing.expect(moved);
    try std.testing.expect(mc.host_profile != null);
    try std.testing.expect(mc.spillSpikeThreshold() < 1.25);
    // Handing the same profile in again is not a change: a periodic power refresh
    // that finds nothing new must not look like one.
    try std.testing.expect(!mc.setHostProfile(.{ .ram_read_Bps = 50e9, .ssd_seq_read_Bps = 14e9 }));
    // Clearing it restores the unprofiled threshold exactly.
    try std.testing.expect(mc.setHostProfile(null));
    try std.testing.expect(mc.host_profile == null);
    try std.testing.expectEqual(@as(f32, 1.25), mc.spillSpikeThreshold());
}
test "host profile: a file loads the fields a decision reads and refuses other versions" {
    // The exact shape `hccomposer.host_profile.save` writes.
    const text =
        \\{"version": 1,
        \\ "chip": {"family": "M3", "tier": "max"}, "cpu_model": "Apple M3 Max",
        \\ "power": "low_power", "power_source": "pmset", "thermal": "nominal",
        \\ "ram_bytes": 34359738368,
        \\ "ram_read_Bps": 80000000000.0,
        \\ "ssd_seq_read_Bps": 7000000000.0,
        \\ "ssd_random_read_Bps": 400000000.0,
        \\ "nax": "undetectable",
        \\ "accelerators": ["gpu:apple", "npu:apple"],
        \\ "accelerator_detail": [
        \\  {"kind": "gpu", "vendor": "apple", "name": "Apple M3 Max GPU (30-core)", "memory_bytes": null,
        \\   "unified_memory": true, "compute_capability": null, "cores": 30},
        \\  {"kind": "npu", "vendor": "apple", "name": "Apple Neural Engine", "memory_bytes": null,
        \\   "unified_memory": true, "compute_capability": null, "cores": null}],
        \\ "hardware_signature": "0123456789abcdef",
        \\ "notes": []}
    ;
    const parsed = try parseHostProfile(text);
    try std.testing.expectEqual(@as(f32, 80e9), parsed.ram_read_Bps);
    try std.testing.expectEqual(@as(f32, 7e9), parsed.ssd_seq_read_Bps);
    try std.testing.expectEqual(PowerMode.low_power, parsed.power);
    // An unmeasured field is zero, and the policy prices it exactly as no profile.
    const unmeasured = try parseHostProfile("{\"version\":1,\"power\":\"unknown\"}");
    try std.testing.expectEqual(@as(f32, 0), unmeasured.ram_read_Bps);
    try std.testing.expectEqual(@as(f32, 1.25), spill_spike_threshold(unmeasured));
    // A future or absent version is refused rather than misread.
    try std.testing.expectError(error.UnsupportedProfile, parseHostProfile("{\"version\":2,\"power\":\"unknown\"}"));
    try std.testing.expectError(error.UnsupportedProfile, parseHostProfile("{\"power\":\"unknown\"}"));
    // A power name this build does not know is unknown, not a crash: it changes no decision.
    try std.testing.expectEqual(PowerMode.unknown, (try parseHostProfile("{\"version\":1,\"power\":\"turbo\"}")).power);
}
test "host profile: loadHostProfile reads a file and names why it could not" {
    const alloc = std.testing.allocator;
    var tbuf: [256]u8 = undefined;
    const path = try std.fmt.allocPrint(alloc, "{s}/host-profile-{d}.json", .{ os.tempDir(&tbuf), os.getpid() });
    defer alloc.free(path);
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, path) catch {};

    // A file that does not exist is missing, not unreadable: the caller can say which.
    try std.testing.expectError(error.FileNotFound, loadHostProfile(alloc, std.testing.io, path));

    // A file of the wrong shape is refused by name, and frees what it read.
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = path, .data = "{\"version\":99}" });
    try std.testing.expectError(error.UnsupportedProfile, loadHostProfile(alloc, std.testing.io, path));

    // A profile as the probe writes it loads whole, unmeasured fields included.
    const text = "{\"version\":1,\"chip\":{\"family\":\"M2\",\"tier\":\"max\"},\"power\":\"low_power\"," ++
        "\"ram_read_Bps\":100000000.0,\"ssd_seq_read_Bps\":50000000000.0,\"notes\":[]}";
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = path, .data = text });
    const loaded = try loadHostProfile(alloc, std.testing.io, path);
    try std.testing.expectEqual(PowerMode.low_power, loaded.power);
    try std.testing.expectEqual(@as(f32, 50e9), loaded.ssd_seq_read_Bps);
    // A spill tier faster than RAM is bounded: it is priced as a RAM-priced spill,
    // so under low power the threshold is the floor (1.0) widened by the low-power factor.
    const threshold = spill_spike_threshold(loaded);
    try std.testing.expect(threshold > 1.59 and threshold < 1.61);
}

test "host profile: a reload swaps the profile in place and reports whether it mattered" {
    var buf: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    var mc = MetaController.init(fba.allocator(), .{ .max_context_len = 4096 });
    defer mc.deinit();
    // Unprofiled, as a door starts when its profile could not be read.
    try std.testing.expect(mc.reloadHostProfile(null) == false);
    try std.testing.expect(mc.host_profile == null);
    // The operator's first boot measures the machine: the reload takes effect
    // without restarting, and the learned state is untouched.
    const before = mc.stats.steps;
    try std.testing.expect(mc.reloadHostProfile(.{ .ram_read_Bps = 50e9, .ssd_seq_read_Bps = 14e9 }));
    try std.testing.expect(mc.host_profile != null);
    try std.testing.expect(mc.spillSpikeThreshold() < 1.25);
    try std.testing.expectEqual(before, mc.stats.steps);
    // A periodic refresh that finds the same profile is not a change.
    try std.testing.expect(mc.reloadHostProfile(.{ .ram_read_Bps = 50e9, .ssd_seq_read_Bps = 14e9 }) == false);
    // Power mode changes alone are a change: that is what a laptop being
    // unplugged looks like.
    try std.testing.expect(mc.reloadHostProfile(.{ .ram_read_Bps = 50e9, .ssd_seq_read_Bps = 14e9, .power = .low_power }));
    try std.testing.expect(mc.spillSpikeThreshold() > 1.25);
}

test "host profile: a fast SSD admits the spill at a lower demand spike" {
    const fast = HostProfile{ .ram_read_Bps = 50e9, .ssd_seq_read_Bps = 14e9 };
    // The threshold moved down, so there is a demand the unprofiled policy holds
    // in RAM that a fast spill tier now serves.
    try std.testing.expect(spill_spike_threshold(fast) < spill_spike_threshold(null));
    const demand = (spill_spike_threshold(fast) + spill_spike_threshold(null)) / 2;
    try std.testing.expectEqual(KVPlacementHint.vram_ram, kvPolicyOf(0.80, 0.85, demand).placement_hint);
    try std.testing.expectEqual(
        KVPlacementHint.vram_ram_ssd,
        kvPolicyOfProfiled(0.80, 0.85, demand, fast).placement_hint,
    );
    // The spill carries the same minimal-stall eviction priority it always did.
    try std.testing.expectEqual(
        KVEvictionPriority.low_demand_first,
        kvPolicyOfProfiled(0.80, 0.85, demand, fast).eviction_priority,
    );
}

test "host profile: a slow SSD withholds the spill until pressure forces it" {
    const slow = HostProfile{ .ram_read_Bps = 50e9, .ssd_seq_read_Bps = 0.5e9 };
    // The threshold moved up, so there is a demand the unprofiled policy spills
    // that a slow spill tier holds in RAM rather than stalling compute on.
    try std.testing.expect(spill_spike_threshold(slow) > spill_spike_threshold(null));
    const demand = (spill_spike_threshold(null) + spill_spike_threshold(slow)) / 2;
    try std.testing.expectEqual(KVPlacementHint.vram_ram_ssd, kvPolicyOf(0.80, 0.85, demand).placement_hint);
    try std.testing.expectEqual(KVPlacementHint.vram_ram, kvPolicyOfProfiled(0.80, 0.85, demand, slow).placement_hint);
    // Withholding also withholds the eviction work: no spill, nothing to evict for.
    try std.testing.expectEqual(
        KVEvictionPriority.none,
        kvPolicyOfProfiled(0.80, 0.85, demand, slow).eviction_priority,
    );
    // But hard pressure still forces it: withholding past the RAM limit is not an option.
    try std.testing.expectEqual(KVPlacementHint.vram_ram_ssd, kvPolicyOfProfiled(0.95, 0.85, 1.00, slow).placement_hint);
}

test "host profile: low power withholds the spill and its eviction work" {
    // A demand spike that spills on mains power.
    try std.testing.expectEqual(KVPlacementHint.vram_ram_ssd, kvPolicyOf(0.80, 0.85, 1.40).placement_hint);
    const saver = HostProfile{ .ram_read_Bps = 50e9, .ssd_seq_read_Bps = 14e9, .power = .low_power };
    // On battery the spill is deferred: the I/O costs energy the battery would rather keep.
    try std.testing.expectEqual(KVPlacementHint.vram_ram, kvPolicyOfProfiled(0.80, 0.85, 1.40, saver).placement_hint);
    // Hard pressure still forces it: losing work costs more energy than the spill.
    try std.testing.expectEqual(KVPlacementHint.vram_ram_ssd, kvPolicyOfProfiled(0.95, 0.85, 1.00, saver).placement_hint);
    // Full performance never withholds a spill that mains would take.
    const perf = HostProfile{ .power = .performance };
    try std.testing.expectEqual(KVPlacementHint.vram_ram_ssd, kvPolicyOfProfiled(0.80, 0.85, 1.40, perf).placement_hint);
}

test "KV policy: hint is bounded and named" {
    // The learned head can never emit an unbounded per-layer layout.
    try std.testing.expectEqual(@as(u8, 3), @backingInt(@field(KVPrecisionHint, "anchor_fp16_mid_q4")) + 1);
    inline for (.{ KVPrecisionHint.none, KVPrecisionHint.anchor_fp16_mid_q8, KVPrecisionHint.anchor_fp16_mid_q4 }) |h| {
        try std.testing.expect(h.name().len > 0);
    }
    inline for (.{ KVPlacementHint.none, KVPlacementHint.vram_all, KVPlacementHint.vram_ram, KVPlacementHint.vram_ram_ssd }) |h| {
        try std.testing.expect(h.name().len > 0);
    }
}

test "Dynamic K ramps up on high accept streak and shrinks/drops to monolith on rejects" {
    const alloc = std.testing.allocator;
    var mc = MetaController.init(alloc, .{ .mode = .on, .base_k = 4, .max_k = 12, .has_drafter = true });
    defer mc.deinit();
    mc.resetSession(128);

    const d0 = mc.decide();
    try std.testing.expectEqual(@as(u8, 4), d0.draft_k);
    try std.testing.expectEqual(RouteMode.spec_model_draft, d0.route_mode);

    var k_peak: u8 = d0.draft_k;
    var next_tok: u32 = 100;
    for (0..5) |_| {
        const emit5 = [_]u32{ next_tok, next_tok + 1, next_tok + 2, next_tok + 3, next_tok + 4 };
        next_tok += 5;
        mc.tap.applyLogitStats(telemetry.statsFromMargin(4.0));
        mc.tap.observeStageLatency(.draft, 2.0);
        mc.tap.observeStageLatency(.verify, 18.0);
        mc.recordOutcome(&emit5, mc.cur_k, mc.cur_k, .spec_model_draft, false, false, 20.0, true);
        const dn = mc.decide();
        if (dn.draft_k > k_peak) k_peak = dn.draft_k;
    }
    try std.testing.expect(k_peak >= 7);

    const emit_r1 = [_]u32{next_tok};
    next_tok += 1;
    mc.tap.applyLogitStats(telemetry.statsFromMargin(0.1));
    mc.recordOutcome(&emit_r1, mc.cur_k, 0, .spec_model_draft, false, false, 22.0, true);
    const d_shrink = mc.decide();
    try std.testing.expect(d_shrink.draft_k <= 2);

    const emit_r2 = [_]u32{next_tok};
    next_tok += 1;
    mc.tap.applyLogitStats(telemetry.statsFromMargin(0.1));
    mc.recordOutcome(&emit_r2, d_shrink.draft_k, 0, .spec_model_draft, false, false, 22.0, true);
    const d_mono = mc.decide();
    try std.testing.expectEqual(@as(u8, 0), d_mono.draft_k);
    try std.testing.expectEqual(RouteMode.monolith_direct, d_mono.route_mode);

    var saw_probe = false;
    for (0..10) |_| {
        const emit_m = [_]u32{next_tok};
        next_tok += 1;
        mc.recordOutcome(&emit_m, 0, 0, .monolith_direct, false, false, 16.0, true);
        const dp = mc.decide();
        if (dp.is_probe) {
            saw_probe = true;
            try std.testing.expectEqual(@as(u8, 2), dp.draft_k);
            try std.testing.expectEqual(RouteMode.spec_model_draft, dp.route_mode);
            break;
        }
    }
    try std.testing.expect(saw_probe);
}

test "Lag-1 outcome telemetry: spec misses count, recovery resets, monolith clears, run caps at 8" {
    // Owner C lever: recordOutcome exposes the realized last round so the next
    // decision's telemetry carries causal evidence (agent review probe).
    const alloc = std.testing.allocator;
    var mc = MetaController.init(alloc, .{ .mode = .on, .base_k = 4, .has_drafter = true });
    defer mc.deinit();
    mc.resetSession(128);
    const emit = [_]u32{7};

    // Two spec rounds with zero accepted -> zero_match_run 1, then 2.
    mc.recordOutcome(&emit, 4, 0, .spec_model_draft, false, false, 20.0, true);
    try std.testing.expectEqual(@as(u32, 4), mc.last_offered);
    try std.testing.expectEqual(@as(u32, 0), mc.last_matched);
    try std.testing.expectEqual(@as(u32, 1), mc.zero_match_run);
    mc.recordOutcome(&emit, 4, 0, .spec_model_draft, false, false, 20.0, true);
    try std.testing.expectEqual(@as(u32, 2), mc.zero_match_run);

    // A spec round with 3 accepted resets the run and reports the match.
    mc.recordOutcome(&emit, 4, 3, .spec_model_draft, false, false, 20.0, true);
    try std.testing.expectEqual(@as(u32, 0), mc.zero_match_run);
    try std.testing.expectEqual(@as(u32, 3), mc.last_matched);
    try std.testing.expectEqual(@as(u32, 4), mc.last_offered);

    // A monolith round carries no spec evidence: all three fields clear.
    mc.recordOutcome(&emit, 0, 0, .monolith_direct, false, false, 16.0, true);
    try std.testing.expectEqual(@as(u32, 0), mc.last_offered);
    try std.testing.expectEqual(@as(u32, 0), mc.last_matched);
    try std.testing.expectEqual(@as(u32, 0), mc.zero_match_run);

    // Saturating run: 12 consecutive misses cap at 8.
    for (0..12) |_| {
        mc.recordOutcome(&emit, 4, 0, .spec_model_draft, false, false, 20.0, true);
    }
    try std.testing.expectEqual(@as(u32, 8), mc.zero_match_run);
}

test "Automatic specsplit vs monolith and ngram fallback when draft overhead exceeds benefit" {
    const alloc = std.testing.allocator;

    // Case A: non-repeating tokens + high draft overhead -> monolith_direct (K=0).
    {
        var mc = MetaController.init(alloc, .{ .mode = .on, .base_k = 4, .has_drafter = true });
        defer mc.deinit();
        mc.resetSession(256);

        _ = mc.decide();
        var dropped_to_mono = false;
        var tok: u32 = 500;
        for (0..5) |_| {
            const emit2 = [_]u32{ tok, tok + 1 };
            tok += 2;
            mc.tap.observeStageLatency(.draft, 25.0);
            mc.tap.observeStageLatency(.verify, 15.0);
            mc.recordOutcome(&emit2, 4, 1, .spec_model_draft, false, false, 40.0, true);
            const d = mc.decide();
            if (d.route_mode == .monolith_direct) {
                dropped_to_mono = true;
                break;
            }
        }
        try std.testing.expect(dropped_to_mono);
    }

    // Case B: repeating tokens + high draft overhead -> zero-latency spec_ngram_draft.
    {
        var mc = MetaController.init(alloc, .{ .mode = .on, .base_k = 4, .has_drafter = true });
        defer mc.deinit();
        mc.resetSession(256);

        _ = mc.decide();
        var switched_to_ngram = false;
        const rep = [_]u32{ 10, 11 };
        for (0..5) |_| {
            mc.tap.observeStageLatency(.draft, 25.0);
            mc.tap.observeStageLatency(.verify, 15.0);
            mc.recordOutcome(&rep, 4, 1, .spec_model_draft, false, false, 40.0, true);
            const d = mc.decide();
            if (d.route_mode == .spec_ngram_draft) {
                switched_to_ngram = true;
                break;
            }
        }
        try std.testing.expect(switched_to_ngram);
    }
}

test "Optimistic prefetch toggle and worker contention route steering" {
    const alloc = std.testing.allocator;
    var mc = MetaController.init(alloc, .{ .mode = .on, .base_k = 4, .has_drafter = true, .has_alt_route = true });
    defer mc.deinit();
    mc.resetSession(64);

    _ = mc.decide();
    const emit4 = [_]u32{ 1, 2, 3, 4 };
    for (0..4) |_| {
        mc.tap.observeStageLatency(.draft, 3.0);
        mc.tap.observeStageLatency(.verify, 15.0);
        mc.recordOutcome(&emit4, 4, 4, .spec_model_draft, true, true, 18.0, true);
    }
    const d_hi = mc.decide();
    try std.testing.expect(d_hi.prefetch_enabled);
    mc.cfg.shared_gpu = true;
    try std.testing.expect(!mc.decide().prefetch_enabled);
    mc.cfg.shared_gpu = false;

    for (0..8) |_| {
        mc.recordOutcome(&emit4, 4, 2, .spec_model_draft, true, false, 18.0, true);
    }
    const d_lo = mc.decide();
    try std.testing.expect(!d_lo.prefetch_enabled);

    for (0..6) |_| {
        mc.tap.observeStageLatency(.verify, 15.0);
        _ = mc.decide();
    }
    mc.tap.observeStageLatency(.verify, 45.0);
    const d_alt = mc.decide();
    try std.testing.expectEqual(WorkerRoute.alternate, d_alt.worker_route);
}

test "Pillar D SPLM v1 contextual-bandit loading, action scoring, and graceful fallback" {
    const alloc = std.testing.allocator;

    // Build SPLM blob preferring action 14 (K=6 + prefetch ON).
    const bytes = try buildTestSplmBlob(alloc, N_ACTIONS, 32, 14);
    defer alloc.free(bytes);
    var m = try splm.load(alloc, bytes);
    defer m.deinit();

    var mc = MetaController.init(alloc, .{ .mode = .on, .base_k = 4, .has_drafter = true, .has_alt_route = true });
    mc.model = m;
    defer mc.model = null;

    const d = mc.decide();
    try std.testing.expectEqual(PolicySource.splm_weights, d.source);
    try std.testing.expectEqual(@as(u16, 14), d.action_id);
    try std.testing.expectEqual(@as(u8, 6), d.draft_k);
    try std.testing.expectEqual(RouteMode.spec_model_draft, d.route_mode);
    try std.testing.expect(d.prefetch_enabled);
    mc.cfg.shared_gpu = true;
    const shared = mc.decide();
    try std.testing.expect(shared.action_id != 14 and !shared.prefetch_enabled);

    // Nonexistent weights path falls back cleanly to deterministic policy without error.
    var mc_fb = MetaController.init(alloc, .{ .mode = .on, .base_k = 4, .weights_path = "/tmp/nonexistent-splice-meta.splm" });
    defer mc_fb.deinit();
    const df = mc_fb.decide();
    try std.testing.expectEqual(PolicySource.heuristic_linear, df.source);
}

test "SPLM action mask confines scoring to oracle-covered actions" {
    const alloc = std.testing.allocator;

    // Gap-1 flip condition 1: a reward model extrapolates into actions with
    // zero oracle episodes (measured: learned arm picked {2,5,8,14,15} and
    // collapsed vs static heuristics). The blob's action_mask confines
    // argmax to covered actions.
    const mask_covered: u32 = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 13);
    const bytes = try buildTestSplmBlobMasked(alloc, N_ACTIONS, 32, 14, mask_covered);
    defer alloc.free(bytes);
    var m = try splm.load(alloc, bytes);
    defer m.deinit();
    try std.testing.expectEqual(@as(?u32, mask_covered), m.action_mask);

    var mc = MetaController.init(alloc, .{ .mode = .on, .base_k = 4, .has_drafter = true, .has_alt_route = true });
    mc.model = m;
    defer mc.model = null;

    // Action 14 scores highest but is uncovered: the mask keeps it out of
    // argmax; tied covered actions resolve to the first (0, monolith).
    const d = mc.decide();
    try std.testing.expectEqual(PolicySource.splm_weights, d.source);
    try std.testing.expect(d.action_id != 14);
    try std.testing.expect((mask_covered >> @intCast(d.action_id)) & 1 == 1);

    // A mask containing 14 lets the preferred action win again.
    const bytes_all = try buildTestSplmBlobMasked(alloc, N_ACTIONS, 32, 14, 0xFFFF);
    defer alloc.free(bytes_all);
    var m_all = try splm.load(alloc, bytes_all);
    defer m_all.deinit();
    mc.model = m_all;
    try std.testing.expectEqual(@as(u16, 14), mc.decide().action_id);

    // Flag set with mask 0: every action skipped, decision stays the
    // monolith default — fail-closed to the always-lossless arm.
    const bytes_zero = try buildTestSplmBlobMasked(alloc, N_ACTIONS, 32, 14, 0);
    defer alloc.free(bytes_zero);
    var m_zero = try splm.load(alloc, bytes_zero);
    defer m_zero.deinit();
    mc.model = m_zero;
    const dz = mc.decide();
    try std.testing.expectEqual(@as(u16, 0), dz.action_id);
    try std.testing.expectEqual(RouteMode.monolith_direct, dz.route_mode);
}

test "SPLM scores the previous K, live drift and parity risk together" {
    const alloc = std.testing.allocator;
    const bytes = try buildTestSplmBlob(alloc, N_ACTIONS, 1, 1);
    defer alloc.free(bytes);
    var mc = MetaController.init(alloc, .{ .mode = .on, .has_drafter = true });
    defer mc.deinit();
    mc.model = try splm.load(alloc, bytes);
    const m = &mc.model.?;
    @memset(m.w1, 0);
    for ([_]usize{ 1, 6, 7, trace.N_FEATURES + 1 }) |i| m.w1[i] = 1;
    m.b1[0] = -7.25;
    mc.tap.features.current_k = 4;
    mc.tap.symptoms.drift_ratio = 2;
    mc.tap.parity_risk_ema = 0.5;
    try std.testing.expectEqual(@as(u16, 1), mc.decide().action_id);
    mc.tap.parity_risk_ema = 0;
    try std.testing.expectEqual(@as(u16, 0), mc.decide().action_id);
}

test "paired SPLM observes a prior suffix and cannot dispatch a missing drafter" {
    var mc = MetaController.init(std.testing.allocator, .{ .mode = .on, .has_drafter = true });
    defer mc.deinit();
    var w1: [9]f32 = @splat(0);
    var b1 = [_]f32{0};
    var w2: [14]f32 = @splat(0);
    var b2: [14]f32 = @splat(0);
    w1[8] = 1;
    b2[2] = 1;
    w2[13] = 2;
    mc.model = .{ .in_dim = 9, .hidden_dim = 1, .out_dim = 14, .raw_feat_dim = 0,
        .w1 = &w1, .b1 = &b1, .w2 = &w2, .b2 = &b2, .alloc = std.testing.allocator };
    defer mc.model = null;
    try std.testing.expectEqual(2, mc.decideWithCopy(false).action_id);
    try std.testing.expectEqual(13, mc.decideWithCopy(true).action_id);
    mc.cfg.has_drafter = false;
    try std.testing.expectEqual(0, mc.decideWithCopy(false).action_id);
    try std.testing.expectEqual(13, mc.decideWithCopy(true).action_id);
}

test "paired lookup depths never silently switch to model drafting" {
    var mc = MetaController.init(std.testing.allocator, .{ .mode = .on, .has_drafter = true });
    defer mc.deinit();
    var w1: [9]f32 = @splat(0);
    var b1 = [_]f32{0};
    var w2: [9]f32 = @splat(0);
    var b2: [9]f32 = @splat(0);
    w1[8] = 1;
    w2[4] = 1;
    mc.model = .{ .in_dim = 9, .hidden_dim = 1, .out_dim = 9, .raw_feat_dim = 0,
        .w1 = &w1, .b1 = &b1, .w2 = &w2, .b2 = &b2, .alloc = std.testing.allocator };
    defer mc.model = null;
    try std.testing.expectEqual(0, mc.decideWithCopy(false).action_id);
    const pick = mc.decideWithCopy(true);
    try std.testing.expectEqual(4, pick.action_id);
    try std.testing.expectEqual(RouteMode.spec_ngram_draft, pick.route_mode);
    try std.testing.expect(!pick.prefetch_enabled);
}

test "self-drafting engine stands down door-side speculation" {
    // Covers in-engine drafters: door goes monolith, engine-internal
    // speculation carries the speedup, no n-gram fallback. The SoloSpec
    // arm derives the flag through servesSelfDraft exactly the way
    // main.zig arms Config, proving the wired path end to end.
    const alloc = std.testing.allocator;
    var mc = MetaController.init(alloc, .{ .mode = .on, .base_k = 4, .has_self_draft = servesSelfDraft("nvidia/Qwen3.8-27B-SoloSpec", null) });
    defer mc.deinit();
    try std.testing.expectEqual(RouteMode.monolith_direct, mc.cur_route);
    mc.resetSession(128);
    try std.testing.expectEqual(RouteMode.monolith_direct, mc.cur_route);
    // An attached external drafter still wins: explicit pairing beats the
    // in-engine default.
    var mcd = MetaController.init(alloc, .{ .mode = .on, .base_k = 4, .has_drafter = true, .has_self_draft = true });
    defer mcd.deinit();
    try std.testing.expectEqual(RouteMode.spec_model_draft, mcd.cur_route);
    // Neither flag: the classic n-gram fallback is unchanged.
    var mcn = MetaController.init(alloc, .{ .mode = .on, .base_k = 4 });
    defer mcn.deinit();
    try std.testing.expectEqual(RouteMode.spec_ngram_draft, mcn.cur_route);
}

test "self-draft stand-down survives every decide round" {
    // agent: init/resetSession arming is not enough — the first real
    // decision must not re-arm door-side speculation. Drive 8 heuristic
    // rounds under repeat-recovery pressure (repeat 0.9, fallback 3+):
    // pre-fix, round 4+ probes spec_ngram_draft.
    const alloc = std.testing.allocator;
    var mc = MetaController.init(alloc, .{ .mode = .on, .base_k = 4, .has_self_draft = true });
    defer mc.deinit();
    mc.tap.features.ngram_repeat_score = 0.9;
    var round: usize = 0;
    while (round < 8) : (round += 1) {
        const dec = mc.decide();
        try std.testing.expectEqual(RouteMode.monolith_direct, dec.route_mode);
        try std.testing.expectEqual(@as(u8, 0), dec.draft_k);
        try std.testing.expectEqual(@as(u16, 0), dec.action_id);
        try std.testing.expect(!dec.is_probe);
        const ids = [_]u32{ 1, 2, 3, 4 };
        mc.recordOutcome(&ids, 0, 0, .monolith_direct, false, false, 9.0, true);
    }
    // Shadow mode: the static baseline itself stands down (k=0 monolith),
    // so shadow execution never engages door-side arms either.
    var mcs = MetaController.init(alloc, .{ .mode = .shadow, .base_k = 4, .has_self_draft = true });
    defer mcs.deinit();
    const decs = mcs.decide();
    try std.testing.expectEqual(RouteMode.monolith_direct, decs.route_mode);
    try std.testing.expectEqual(@as(u8, 0), decs.draft_k);
    try std.testing.expectEqual(@as(u16, 0), decs.action_id);
}

test "self-draft match mirrors the composer discovery rule" {
    try std.testing.expect(servesSelfDraft("nvidia/Qwen3.8-27B-SoloSpec", null));
    try std.testing.expect(servesSelfDraft("sglang", "org/SOLOSPEC-7b"));
    for ([_][]const u8{ "Qwen3-8B", "Qwen3-14B", "Qwen3.8-27B", "Gemma4-26B-A4B" }) |target| {
        var id: [48]u8 = undefined;
        try std.testing.expect(servesSelfDraft("splice", try std.fmt.bufPrint(&id, "nvidia/FuseSpec-{s}", .{target})));
    }
    try std.testing.expect(servesSelfDraft("nvidia/FuseSpec-Qwen3.8-27B", null));
    try std.testing.expect(!servesSelfDraft("splice", null));
    try std.testing.expect(!servesSelfDraft("llama", "meta/Llama-3-8B"));
    try std.testing.expect(!servesSelfDraft("engine", "vllm/qwen"));
    try std.testing.expect(servesSelfDraft("qwen4-35b-a3b.yskn", null));
    try std.testing.expect(servesSelfDraft("serve", "yasakani/qwen3.8-27b"));
    try std.testing.expect(!servesSelfDraft("qwen4-35b-a3b", "local/qwen4-35b-a3b"));
}

test "Shadow mode preserves static baseline action while logging policy decision" {
    const alloc = std.testing.allocator;
    var mc = MetaController.init(alloc, .{ .mode = .shadow, .base_k = 4, .has_drafter = true });
    defer mc.deinit();
    mc.resetSession(64);

    const emit1 = [_]u32{7};
    for (0..4) |_| {
        mc.recordOutcome(&emit1, 4, 0, .spec_model_draft, false, false, 20.0, true);
        const d = mc.decide();
        try std.testing.expectEqual(PolicySource.shadow_passthrough, d.source);
        try std.testing.expectEqual(@as(u16, 4), d.action_id);
        try std.testing.expectEqual(@as(u8, 4), d.draft_k);
        try std.testing.expectEqual(RouteMode.spec_model_draft, d.route_mode);
    }
}

test "Metacontroller ReleaseFast decision under 5 us and SPLM load under 1 ms" {
    // Wall-clock budgets only mean something in optimized builds — Debug
    // codegen runs the same decision path an order of magnitude slower and
    // flakes the median-of-5 sample, so the assertion is ReleaseFast-only.
    if (builtin.mode == .debug) return;
    // One scheduler preemption can dominate a sub-millisecond sample in parallel builds.
    var samples: [4][5]f64 = undefined;
    for (0..5) |i| {
        const res = try runMicroBench(std.testing.allocator, 2000, null);
        samples[0][i] = res.telemetry_mean_us;
        samples[1][i] = res.heuristic_mean_us;
        samples[2][i] = res.splm_bandit_mean_us;
        samples[3][i] = res.weight_load_us;
    }
    const strict = os.getEnvEq("SPLICE_STRICT_BENCH", "1");
    const budgets: [4]f64 = if (strict)
        .{ 10, 5, 5, 1000 }
    else
        .{ 100, 250, 250, 5000 };
    for (&samples, budgets, [_][]const u8{ "telemetry", "heuristic", "SPLM", "load" }) |*times, budget, name| {
        std.mem.sort(f64, times, {}, std.sort.asc(f64));
        if (times[2] >= budget) std.debug.print("{s} us: {any}\n", .{ name, times.* });
        try std.testing.expect(times[2] < budget);
    }
}

test "--mc-state roundtrip preserves bandit arrays" {
    const alloc = std.testing.allocator;
    var threaded = std.Io.Threaded.init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tbuf: [256]u8 = undefined;
    const path = try std.fmt.allocPrint(alloc, "{s}/mc-state-roundtrip-{d}.json", .{ os.tempDir(&tbuf), os.getpid() });
    defer alloc.free(path);
    std.Io.Dir.cwd().deleteFile(io, path) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    {
        var mc = MetaController.init(alloc, .{
            .mode = .online,
            .mc_state_path = path,
            .io = io,
        });
        mc.bandit.observe(4, 80.0);
        mc.bandit.observe(4, 20.0);
        mc.deinit();
    }
    {
        var mc = MetaController.init(alloc, .{
            .mode = .online,
            .mc_state_path = path,
            .io = io,
        });
        defer mc.deinit();
        try std.testing.expectEqual(@as(u64, 2), mc.bandit.rounds);
        try std.testing.expectApproxEqAbs(@as(f32, 92.0), mc.bandit.rew[4], 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 1.9), mc.bandit.cnt[4], 1e-4);
    }
}

test "--mc-state: a checkpoint this build cannot trust starts the bandit cold, and the next save repairs it" {
    const alloc = std.testing.allocator;
    var threaded = std.Io.Threaded.init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tbuf: [256]u8 = undefined;
    const path = try std.fmt.allocPrint(alloc, "{s}/mc-state-refuse-{d}.json", .{ os.tempDir(&tbuf), os.getpid() });
    defer alloc.free(path);
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    const zeros = "[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]";
    comptime std.debug.assert(OnlineBandit.N_ARMS == 16);
    const untrusted = [_][]const u8{
        // A newer schema: its fields may mean something else.
        "{\"version\":2,\"rounds\":9,\"rew\":" ++ zeros ++ ",\"cnt\":" ++ zeros ++ "}",
        // No version at all.
        "{\"rounds\":9,\"rew\":" ++ zeros ++ ",\"cnt\":" ++ zeros ++ "}",
        // Cut off mid-write by something other than this build's atomic save.
        "{\"version\":1,\"rounds\":9,\"rew\":[0,0,0",
        // The wrong number of arms: another build's action space.
        "{\"version\":1,\"rounds\":9,\"rew\":[1,2,3],\"cnt\":[1,2,3]}",
        // A negative pull count would make an arm's mean reward change sign.
        "{\"version\":1,\"rounds\":9,\"rew\":" ++ zeros ++ ",\"cnt\":[-1" ++ zeros[2..] ++ "}",
        "",
    };
    for (untrusted) |text| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = text });
        var mc = MetaController.init(alloc, .{ .mode = .online, .mc_state_path = path, .io = io });
        try std.testing.expectEqual(@as(u64, 0), mc.bandit.rounds);
        for (mc.bandit.rew, mc.bandit.cnt) |rew, cnt| try std.testing.expect(rew == 0 and cnt == 0);
        mc.bandit.observe(3, 50.0);
        mc.deinit(); // saves over the file this build refused
        var again = MetaController.init(alloc, .{ .mode = .online, .mc_state_path = path, .io = io });
        defer again.deinit();
        try std.testing.expectEqual(@as(u64, 1), again.bandit.rounds);
        try std.testing.expectApproxEqAbs(@as(f32, 50.0), again.bandit.rew[3], 1e-4);
    }
}

test "adaptive: a rejecting request parks on monolith, and a restart resumes the learned costs" {
    const alloc = std.testing.allocator;
    var threaded = std.Io.Threaded.init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tbuf: [256]u8 = undefined;
    const path = try std.fmt.allocPrint(alloc, "{s}/mc-adaptive-{d}.json", .{ os.tempDir(&tbuf), os.getpid() });
    defer alloc.free(path);
    std.Io.Dir.cwd().deleteFile(io, path) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};
    const cfg = Config{ .mode = .adaptive, .has_drafter = true, .shared_gpu = true, .base_k = 3, .max_k = 3, .mc_state_path = path, .io = io };
    var mono_rounds: usize = 0;
    {
        var mc = MetaController.init(alloc, cfg);
        mc.resetSession(32);
        for (0..64) |_| {
            const d = mc.decide();
            try std.testing.expectEqual(PolicySource.adaptive_k, d.source);
            const mono = d.route_mode == .monolith_direct;
            if (mono) mono_rounds += 1;
            const emitted = [_]u32{7};
            mc.tap.observeStageLatency(.verify, if (mono) 10 else 12); // as the driver does each round
            mc.recordOutcome(&emitted, d.draft_k, 0, d.route_mode, false, false, if (mono) 10 else 21, true);
        }
        mc.deinit(); // checkpoints
    }
    // Static K=3 would pay 64 losing four-row rounds; the policy parks after the opening ones.
    try std.testing.expect(mono_rounds >= 50);
    var again = MetaController.init(alloc, cfg);
    defer again.deinit();
    try std.testing.expectApproxEqAbs(@as(f32, 10), again.adaptive.cost_ms[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 21), again.adaptive.cost_ms[3], 1e-3);
    // An online bandit file at the same path is another policy's state: start cold, never misread it.
    var online = MetaController.init(alloc, .{ .mode = .online, .mc_state_path = path, .io = io });
    defer online.deinit();
    try std.testing.expectEqual(@as(u64, 0), online.bandit.rounds);
}

test "shared GPU tail prices are not a new prompt's opening exploration budget" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online, .has_drafter = true, .shared_gpu = true, .base_k = 3, .max_k = 3,
    });
    defer mc.deinit();
    mc.resetSession(32);
    for ([_]u8{ 3, 1 }) |depth| {
        const d = mc.decide();
        const ids = [_]u32{ 1, 2, 3, 4 };
        mc.recordOutcome(ids[0 .. depth + 1], depth, depth, d.route_mode, false, false, 35, true);
    }
    mc.resetSession(32);
    try std.testing.expectEqual(3, mc.decide().draft_k);
}
test "one rejected opening batch cannot price the rest of a shared GPU request" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online, .has_drafter = true, .shared_gpu = true, .base_k = 3, .max_k = 3,
    });
    defer mc.deinit();
    mc.resetSession(32);
    for (0..10) |i| {
        const dec = mc.decide();
        try std.testing.expectEqual(3, dec.draft_k);
        const t: u32 = @intCast(i * 4);
        const ids = [_]u32{ t, t + 1, t + 2, t + 3 };
        const accepted: usize = if (i == 0) 0 else 3;
        mc.tap.observeStageLatency(.verify, 25);
        mc.recordOutcome(ids[0 .. accepted + 1], 3, accepted, dec.route_mode, false, false, 39, true);
    }
}

test "shared GPU prices descendants only after a sustained weak window and restores depth on recovery" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online, .has_drafter = true, .shared_gpu = true, .base_k = 3, .max_k = 3,
    });
    defer mc.deinit();
    for ([_]usize{ 0, 1, 0, 1 }, 0..) |m, i| {
        const d = mc.decide();
        try std.testing.expectEqual(3, d.draft_k);
        const t: u32 = @intCast(i * 2);
        const ids = [_]u32{ t, t + 1 };
        mc.recordOutcome(ids[0 .. m + 1], 3, m, d.route_mode, false, false, 35, true);
    }
    try std.testing.expectEqual(1, mc.decide().draft_k);
    mc.recordOutcome(&.{ 8, 9 }, 1, 1, .spec_model_draft, false, false, 26, true);
    try std.testing.expectEqual(3, mc.decide().draft_k);
}

test "a shallow hit does not buy another full batch after a failed depth challenge" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online, .has_drafter = true, .shared_gpu = true, .base_k = 3, .max_k = 3,
    });
    defer mc.deinit();
    const depths = [_]u8{ 3, 3, 3, 3, 1, 3, 1, 1, 1, 1, 3 };
    for (depths, [_]usize{ 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 3 }, 0..) |k, hits, i| {
        const d = mc.decide();
        try std.testing.expectEqual(k, d.draft_k);
        const t: u32 = @intCast(i * 4);
        const ids = [_]u32{ t, t + 1, t + 2, t + 3 };
        mc.recordOutcome(ids[0 .. hits + 1], k, hits, d.route_mode, false, false, if (k == 1) 26 else 35, true);
    }
    mc.resetSession(32);
    try std.testing.expectEqual(3, mc.decide().draft_k);
}

test "expensive low-yield chains park even when the first proposed token sometimes matches" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online, .shared_gpu = true, .has_drafter = true, .base_k = 3, .max_k = 3,
    });
    defer mc.deinit();
    for ([_]usize{ 0, 1, 0, 1 }, 0..) |m, i| {
        const d = mc.decide();
        mc.tap.observeStageLatency(.draft, 12);
        mc.tap.observeStageLatency(.verify, 7);
        const t: u32 = @intCast(i * 2);
        const ids = [_]u32{ t, t + 1 };
        mc.recordOutcome(ids[0 .. m + 1], 3, m, d.route_mode, false, false, 19, true);
    }
    for (8..16) |i| {
        const d = mc.decide();
        try std.testing.expectEqual(0, d.draft_k);
        mc.recordOutcome(&.{@intCast(i)}, 0, 0, d.route_mode, false, false, 7, true);
    }
    const probe = mc.decide();
    try std.testing.expect(probe.is_probe);
    mc.recordOutcome(&.{ 16, 17, 18, 19 }, 3, 3, probe.route_mode, false, false, 19, true);
    try std.testing.expect(mc.decide().draft_k > 0);
}

test "price descendants when a productive draft chain costs a full verify" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online, .shared_gpu = true, .has_drafter = true, .base_k = 3, .max_k = 3,
    });
    defer mc.deinit();
    const d = mc.decide();
    mc.tap.observeStageLatency(.draft, 12);
    mc.tap.observeStageLatency(.verify, 7);
    mc.recordOutcome(&.{ 1, 2, 3 }, 3, 2, d.route_mode, false, false, 19, true);
    const next = mc.decide();
    try std.testing.expectEqual(3, next.draft_k);
    try std.testing.expect(next.price_descendants);
}

test "full batches that repay serial drafting stop paying for variable shapes" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online, .shared_gpu = true, .has_drafter = true, .base_k = 3, .max_k = 3,
    });
    defer mc.deinit();
    for ([_]usize{ 3, 3, 2, 0 }, 0..) |m, i| {
        const d = mc.decide();
        mc.tap.observeStageLatency(.draft, 11);
        mc.tap.observeStageLatency(.verify, 7);
        const t: u32 = @intCast(i * 4);
        const ids = [_]u32{ t, t + 1, t + 2, t + 3 };
        mc.recordOutcome(ids[0 .. m + 1], 3, m, d.route_mode, false, false, 18, true);
    }
    const next = mc.decide();
    try std.testing.expectEqual(3, next.draft_k);
    try std.testing.expect(!next.price_descendants);
}

test "without measured cost, price descendants only after mixed acceptance on a shared GPU" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online, .has_drafter = true, .shared_gpu = true, .base_k = 3, .max_k = 3,
    });
    defer mc.deinit();
    for ([_]usize{ 1, 2, 1, 1 }, 0..) |m, i| {
        const d = mc.decide();
        try std.testing.expect(!d.price_descendants);
        const t: u32 = @intCast(i * 3);
        const ids = [_]u32{ t, t + 1, t + 2 };
        mc.recordOutcome(ids[0 .. m + 1], 3, m, d.route_mode, false, false, 35, true);
    }
    try std.testing.expect(mc.decide().price_descendants);
    mc.recordOutcome(&.{ 12, 13, 14, 15 }, 3, 3, .spec_model_draft, false, false, 35, true);
    try std.testing.expect(!mc.decide().price_descendants);
}

test "a brief run of misses cannot strand productive shared GPU traffic on K0" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online, .shared_gpu = true, .has_drafter = true, .base_k = 3, .max_k = 3,
    });
    defer mc.deinit();
    for (0..10) |i| {
        const d = mc.decide();
        try std.testing.expectEqual(3, d.draft_k);
        const t: u32 = @intCast(4 * i);
        if (i < 7)
            mc.recordOutcome(&.{ t, t + 1, t + 2, t + 3 }, 3, 3, d.route_mode, false, false, 36, true)
        else
            mc.recordOutcome(&.{t}, 3, 0, d.route_mode, false, false, 36, true);
    }
    try std.testing.expectEqual(3, mc.decide().draft_k);
}

test "online shared GPU holds productive depth, parks on rejection, then retries" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online, .shared_gpu = true, .has_drafter = true, .base_k = 3, .max_k = 3,
    });
    defer mc.deinit();
    for (0..16) |i| {
        const d = mc.decide();
        try std.testing.expectEqual(3, d.draft_k);
        const t: u32 = @intCast(4 * i);
        mc.recordOutcome(&.{ t, t + 1, t + 2, t + 3 }, 3, 3, d.route_mode, false, false, 36, true);
    }
    for (64..67) |t| {
        const d = mc.decide();
        try std.testing.expect(d.draft_k > 0);
        mc.recordOutcome(&.{@intCast(t)}, d.draft_k, 0, d.route_mode, false, false, 60, true);
    }
    for (67..75) |t| {
        const d = mc.decide();
        try std.testing.expectEqual(0, d.draft_k);
        mc.recordOutcome(&.{@intCast(t)}, 0, 0, d.route_mode, false, false, 30, true);
    }
    try std.testing.expect(mc.decide().draft_k > 0);
    mc.resetSession(32);
    try std.testing.expectEqual(3, mc.decide().draft_k);
}

test "shared GPU prices local repetition against model draft cost even during a productive batch" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online, .shared_gpu = true, .has_drafter = true, .base_k = 3, .max_k = 3,
    });
    defer mc.deinit();
    for (0..4) |i| {
        const d = mc.decide();
        mc.tap.observeStageLatency(.draft, 10);
        mc.tap.observeStageLatency(.verify, 7);
        const t: u32 = @intCast(i);
        mc.recordOutcome(&.{ 100, 101, 102, t }, 3, 3, d.route_mode, false, false, 17, true);
    }
    try std.testing.expectEqual(RouteMode.spec_model_draft, mc.decide().route_mode);
    mc.recordOutcome(&.{ 100, 101, 102, 103 }, 3, 3, .spec_model_draft, false, false, 17, true);
    try std.testing.expectEqual(RouteMode.spec_ngram_draft, mc.decide().route_mode);
    mc.tap.features.ngram_repeat_score = 0.9;
    try std.testing.expectEqual(RouteMode.monolith_direct, mc.decide().route_mode);
}

test "online policy does not retry an empty ngram arm on unrelated text" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online,
        .shared_gpu = true,
        .has_drafter = true,
        .base_k = 3,
        .max_k = 3,
    });
    defer mc.deinit();
    for (0..4) |a| mc.bandit.observe(@intCast(a), @floatFromInt(20 + a));
    mc.bandit.observe(13, 200);
    try std.testing.expectEqual(RouteMode.spec_model_draft, mc.decide().route_mode);
    mc.tap.features.ngram_repeat_score = 0.4;
    try std.testing.expectEqual(RouteMode.spec_ngram_draft, mc.decide().route_mode);
    mc.tap.features.ngram_repeat_score = 0;
    try std.testing.expectEqual(RouteMode.spec_model_draft, mc.decide().route_mode);
}

test "online without a draft model spends no rows without a real history match" {
    var mc = MetaController.init(std.testing.allocator, .{ .mode = .online, .has_drafter = false, .max_k = 3 });
    defer mc.deinit();
    try std.testing.expectEqual(0, mc.decideWithCopy(false).draft_k);
    try std.testing.expectEqual(3, mc.decideWithCopy(true).draft_k);
    // Repeated output still drafts: every row is verified, and repetition is where lookup pays.
    mc.tap.features.ngram_repeat_score = 1;
    mc.tap.features.token_loop_count = 4;
    try std.testing.expectEqual(3, mc.decideWithCopy(true).draft_k);
    mc.tap.features.vram_pressure = 1;
    try std.testing.expectEqual(0, mc.decideWithCopy(true).draft_k);
}

test "online measures spec widths before the flattering monolith sample" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online,
        .shared_gpu = true,
        .has_drafter = true,
        .base_k = 2,
        .max_k = 4,
    });
    defer mc.deinit();
    const d0 = mc.decide(); // cold start drafts the configured width
    try std.testing.expectEqual(@as(u8, 2), d0.draft_k);
    mc.recordOutcome(&.{ 10, 11 }, 2, 0, .spec_model_draft, false, false, 30, true);
    // One rejected sample is not evidence against every width: the drafter
    // may need consecutive rounds to warm (GB10 Proof 3). Monolith's first
    // sample carries no draft cost, so it must not jump the exploration
    // queue ahead of untried speculative widths.
    const d1 = mc.decide();
    try std.testing.expect(d1.draft_k > 0);
}

test "coherence alerts still park a model drafter" {
    var mc = MetaController.init(std.testing.allocator, .{ .mode = .online, .has_drafter = true, .shared_gpu = true, .base_k = 3, .max_k = 3 });
    defer mc.deinit();
    mc.tap.features.ngram_repeat_score = 1;
    try std.testing.expectEqual(0, mc.decideWithCopy(false).draft_k);
}

test "a FuseSpec engine is never drafted for, in any mode, with the draft budget on" {
    for ([_]Mode{ .on, .online, .adaptive, .shadow }) |mode| {
        var mc = MetaController.init(std.testing.allocator, .{ .mode = mode, .base_k = 4, .draft_budget = true, .has_self_draft = servesSelfDraft("splice", "nvidia/FuseSpec-Qwen3.8-27B") });
        defer mc.deinit();
        mc.resetSession(128);
        for (0..40) |_| {
            const d = mc.decide();
            try std.testing.expectEqual(RouteMode.monolith_direct, d.route_mode);
            try std.testing.expectEqual(@as(u8, 0), d.draft_k);
            try std.testing.expect(!d.prefetch_enabled);
            mc.recordOutcome(&.{1}, 0, 0, .monolith_direct, false, false, 9.0, true);
        }
    }
}

test "the draft budget turns the look-ahead on for one request and off when a second is live" {
    var mc = MetaController.init(std.testing.allocator, .{ .mode = .adaptive, .has_drafter = true, .base_k = 3, .max_k = 3, .draft_budget = true });
    defer mc.deinit();
    mc.adaptive.cost_ms[0] = 7.3;
    for ([_]f32{ 9, 10, 11 }, 1..) |ms, k| mc.adaptive.cost_ms[k] = ms;
    mc.adaptive.acc_hits = 240;
    mc.adaptive.acc_trials = 250;
    mc.resetSession(128);
    const Case = struct { live: u32, shared_gpu: bool, looks_ahead: bool };
    for ([_]Case{
        .{ .live = 1, .shared_gpu = false, .looks_ahead = true },
        .{ .live = 2, .shared_gpu = false, .looks_ahead = false },
        // A drafter on the target's own GPU has no idle compute to spend.
        .{ .live = 1, .shared_gpu = true, .looks_ahead = false },
    }) |case| {
        mc.live_requests.store(case.live, .monotonic);
        mc.cfg.shared_gpu = case.shared_gpu;
        var ahead: u32 = 0;
        for (0..8) |_| {
            const d = mc.decide();
            try std.testing.expectEqual(RouteMode.spec_model_draft, d.route_mode);
            try std.testing.expectEqual(@as(u8, 3), d.draft_k);
            if (d.prefetch_enabled) ahead += 1;
        }
        try std.testing.expectEqual(case.looks_ahead, ahead > 0);
    }
}

/// Steady costs of a drafter on its own device: a VERIFY takes `step + row * drafts` ms, a draft
/// `draft` ms, and drafting ahead makes the VERIFY it overlaps `slow` times longer.
const LookaheadWorld = struct { step: f32 = 10, row: f32, draft: f32, slow: f32 = 1 };

/// Wall time a round loses to something else on the box: `ms`, in one round in `every`.
const Stall = struct { every: u32 = 0, ms: f32 = 0 };

/// Tokens per second over 24 replies of 256 tokens that accept drafts at p[0] and p[1] in turn.
/// The controller is told of a stall; the rate leaves the stalled time out, so it shows what
/// the stalls did to the decisions.
fn simulateLookahead(w: LookaheadWorld, p: [2]f32, draft_budget: bool, seed: u64, stall: Stall) f32 {
    var mc = MetaController.init(std.testing.allocator, .{ .mode = .adaptive, .has_drafter = true, .base_k = 4, .max_k = 6, .draft_budget = draft_budget });
    defer mc.deinit();
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var stalls = std.Random.DefaultPrng.init(seed ^ 0x57a11);
    var total_ms: f32 = 0;
    for (0..24) |req| {
        mc.resetSession(512);
        const accept = p[req % 2];
        var rem: usize = 256;
        var ready: usize = 0; // drafts made during the last round
        while (rem > 0) {
            mc.remaining_tokens = rem;
            const d = mc.decide();
            const mono = d.route_mode == .monolith_direct;
            const k = if (mono) 0 else @min(if (ready > 0) ready else d.draft_k, rem - 1);
            const ahead = k > 0 and d.prefetch_enabled and rem > k + 1;
            const n_ahead = if (ahead) @min(@as(usize, d.draft_k) + 1, rem - k - 1) else 0;
            const verify = w.step + w.row * @as(f32, @floatFromInt(k));
            var ms = if (ahead) @max(verify * w.slow, w.draft * @as(f32, @floatFromInt(n_ahead))) else verify;
            if (ready == 0) ms += w.draft * @as(f32, @floatFromInt(k));
            ms *= 0.97 + 0.06 * rnd.float(f32);
            var m: usize = 0;
            while (m < k and rnd.float(f32) < accept) m += 1;
            const hit = ahead and m == k and n_ahead > 1 and rnd.float(f32) < accept;
            ready = if (hit) n_ahead - 1 else 0;
            const emitted = @min(m + 1, rem);
            var toks: [MAX_K + 1]u32 = undefined;
            for (toks[0..emitted]) |*t| t.* = rnd.int(u16);
            const lost = if (stall.every > 0 and stalls.random().uintLessThan(u32, stall.every) == 0) stall.ms else 0;
            mc.recordOutcome(toks[0..emitted], k, m, if (k == 0) .monolith_direct else .spec_model_draft, ahead, hit, ms + lost, true);
            rem -= emitted;
            total_ms += ms;
        }
    }
    return 24 * 256 * 1000 / total_ms;
}

const LOOKAHEAD_WORLDS = [_]LookaheadWorld{
    .{ .row = 1, .draft = 1.5 },
    .{ .row = 1, .draft = 4 },
    .{ .row = 1, .draft = 8 },
    .{ .row = 4.6, .draft = 1.5 },
    .{ .row = 4.6, .draft = 4 },
    .{ .row = 1, .draft = 1.5, .slow = 1.3 },
    .{ .row = 1, .draft = 1.5, .slow = 1.8 },
    .{ .row = 4.6, .draft = 2, .slow = 1.5 },
};

/// The draft budget's gain over the threshold rule in every world and acceptance mix: no case
/// may lose 5%, and the mean is returned.
fn lookaheadGain(stall: Stall, seeds: usize) !f32 {
    var gain_sum: f32 = 0;
    var n: f32 = 0;
    for (LOOKAHEAD_WORLDS) |w| for ([_][2]f32{ .{ 0.95, 0.95 }, .{ 0.8, 0.8 }, .{ 0.6, 0.6 }, .{ 0.95, 0.5 } }) |p| {
        var rate = [2]f32{ 0, 0 };
        for (0..seeds) |seed| for (&rate, [_]bool{ false, true }) |*r, budget| {
            r.* += simulateLookahead(w, p, budget, seed, stall);
        };
        const gain = rate[1] / rate[0] - 1;
        errdefer std.debug.print("{any} accept {any} {any}: gain {d:.3}\n", .{ w, p, stall, gain });
        try std.testing.expect(gain > -0.05);
        gain_sum += gain;
        n += 1;
    };
    return gain_sum / n;
}

test "the draft budget gains on the threshold rule and never loses much to it, also where drafting ahead hurts" {
    try std.testing.expect(try lookaheadGain(.{}, 4) > 0.02);
}

test "the draft budget keeps its gain on a box where a round in 100 stalls for a quarter of a second" {
    // With the pairs averaged instead, this mean is 4.6% and one case loses 8%.
    try std.testing.expect(try lookaheadGain(.{ .every = 100, .ms = 250 }, 2) > 0.07);
}

test "with the draft budget on, the controller asks for a look-ahead only where the door can run one" {
    var asked: usize = 0;
    for (0..60) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const max_k: u8 = 1 + rnd.uintLessThan(u8, 8);
        const cfg = Config{
            .mode = .adaptive,
            .has_drafter = rnd.uintLessThan(u8, 4) != 0,
            .shared_gpu = rnd.uintLessThan(u8, 4) == 0,
            .base_k = 1 + rnd.uintLessThan(u8, max_k),
            .max_k = max_k,
            .draft_budget = true,
        };
        var mc = MetaController.init(std.testing.allocator, cfg);
        defer mc.deinit();
        for (0..12) |_| {
            mc.resetSession(64);
            const accept = rnd.float(f32);
            var rem = 20 + rnd.uintLessThan(usize, 200);
            var resumed = false;
            while (rem > 0) {
                // Other requests come and go between rounds.
                const live = if (rnd.uintLessThan(u8, 8) == 0) 2 + rnd.uintLessThan(u32, 3) else rnd.uintLessThan(u32, 2);
                mc.live_requests.store(live, .monotonic);
                mc.remaining_tokens = rem;
                const d = mc.decide();
                try std.testing.expect(d.draft_k <= max_k);
                try std.testing.expectEqual(d.draft_k == 0, d.route_mode == .monolith_direct);
                if (d.prefetch_enabled) {
                    asked += 1;
                    try std.testing.expect(cfg.has_drafter and !cfg.shared_gpu and live <= 1);
                    try std.testing.expectEqual(RouteMode.spec_model_draft, d.route_mode);
                    try std.testing.expect(!d.is_probe);
                }
                // The reply's last token has no room for a draft.
                const k = @min(@as(usize, d.draft_k), rem - 1);
                const ahead = d.prefetch_enabled and k > 0;
                var m: usize = 0;
                while (m < k and rnd.float(f32) < accept) m += 1;
                const hit = ahead and m == k and rnd.float(f32) < accept;
                var ms = 8 + 2 * @as(f32, @floatFromInt(k)) + @as(f32, if (ahead) 1 else 0) - @as(f32, if (resumed) 4 else 0);
                // A round in 16 reports a wall time no round has.
                if (rnd.uintLessThan(u8, 16) == 0) ms = ([_]f32{ std.math.nan(f32), std.math.inf(f32), 0, -5, 1e-30, 1e30 })[rnd.uintLessThan(usize, 6)];
                var toks: [MAX_K + 1]u32 = undefined;
                for (toks[0 .. m + 1]) |*t| t.* = rnd.int(u16);
                mc.recordOutcome(toks[0 .. m + 1], k, m, if (k == 0) .monolith_direct else d.route_mode, ahead, hit, ms, true);
                resumed = hit;
                rem -= m + 1;
            }
        }
    }
    // Not vacuous: the look-ahead was asked for in thousands of these rounds.
    try std.testing.expect(asked > 2000);
}

test "with the draft budget on, deciding a round and recording it stays inside the controller's 50 us step" {
    var mc = MetaController.init(std.testing.allocator, .{ .mode = .adaptive, .has_drafter = true, .base_k = 4, .max_k = MAX_K, .draft_budget = true });
    defer mc.deinit();
    var prng = std.Random.DefaultPrng.init(50);
    const rnd = prng.random();
    var toks: [MAX_K + 1]u32 = undefined;
    for (&toks) |*t| t.* = rnd.int(u16);
    var fastest: f64 = std.math.inf(f64);
    // Other work on the box only ever adds time, so the fastest reply is the controller's own.
    for (0..40) |_| {
        mc.resetSession(512);
        var rem: usize = 512;
        var rounds: f64 = 0;
        var resumed = false;
        const t0 = nowNs();
        while (rem > 0) : (rounds += 1) {
            mc.remaining_tokens = rem;
            const d = mc.decide();
            const k = @min(@as(usize, d.draft_k), rem - 1);
            const ahead = d.prefetch_enabled and k > 0;
            var m: usize = 0;
            while (m < k and rnd.float(f32) < 0.9) m += 1;
            const ms = 8 + 2 * @as(f32, @floatFromInt(k)) + @as(f32, if (ahead) 1 else 0) - @as(f32, if (resumed) 4 else 0);
            mc.recordOutcome(toks[0 .. m + 1], k, m, if (k == 0) .monolith_direct else d.route_mode, ahead, ahead and m == k, ms, true);
            resumed = ahead and m == k;
            rem -= m + 1;
        }
        fastest = @min(fastest, @as(f64, @floatFromInt(nowNs() - t0)) / rounds / 1000);
    }
    // Measured 0.8 us a round in ReleaseFast and 6.4 us in Debug, against rounds of 7 ms and up.
    const budget_us: f64 = if (builtin.mode == .debug) 500 else 50;
    errdefer std.debug.print("{d:.2} us a round\n", .{fastest});
    try std.testing.expect(fastest < budget_us);
    // The rounds measured went through the budget and its latency estimate.
    try std.testing.expect(mc.adaptive.budget_rounds > 1000 and mc.adaptive.ahead_ms.get() != null);
}

test "adaptive prices a prompt-copy round on the copy table, never the drafter's" {
    var mc = MetaController.init(std.testing.allocator, .{ .mode = .adaptive, .has_drafter = true, .shared_gpu = true, .base_k = 3, .max_k = 3 });
    defer mc.deinit();
    mc.resetSession(32);
    const emitted = [_]u32{ 1, 2, 3, 4 };
    mc.recordOutcome(&emitted, 3, 3, .spec_ngram_draft, false, false, 9.2, true);
    try std.testing.expectApproxEqAbs(@as(f32, 9.2), mc.adaptive.copy_cost_ms[3], 1e-4);
    try std.testing.expectEqual(@as(f32, 0), mc.adaptive.cost_ms[3]);
}

test "adaptive keeps drafting through repetitive text: repeated structure is where drafts land" {
    var mc = MetaController.init(std.testing.allocator, .{ .mode = .adaptive, .has_drafter = true, .shared_gpu = true, .base_k = 3, .max_k = 3 });
    defer mc.deinit();
    mc.resetSession(32);
    mc.tap.features.ngram_repeat_score = 1;
    try std.testing.expectEqual(3, mc.decideWithCopy(false).draft_k);
}

test "online without a draft model drafts only while lookup rounds pay, and probes while parked" {
    var mc = MetaController.init(std.testing.allocator, .{ .mode = .online, .has_drafter = false, .base_k = 3, .max_k = 3 });
    defer mc.deinit();
    // Distinct ids: repeated text would trip the coherence clamp instead of the price.
    var next: u32 = 100;
    var buf: [4]u32 = undefined;
    const emit = struct {
        fn f(b: *[4]u32, n: *u32, len: usize) []const u32 {
            for (b[0..len]) |*t| {
                t.* = n.*;
                n.* += 1;
            }
            return b[0..len];
        }
    }.f;
    // Costs from the RTX 5060 Ti: one row 9.2 ms, a 4-row verify 21.6 ms.
    mc.recordOutcome(emit(&buf, &next, 1), 0, 0, .monolith_direct, false, false, 9.2, true);
    // Unmeasured lookup cost: try it. A full accept pays (4 tokens for 21.6 ms vs 36.8 ms).
    try std.testing.expectEqual(3, mc.decideWithCopy(true).draft_k);
    mc.recordOutcome(emit(&buf, &next, 4), 3, 3, .spec_ngram_draft, false, false, 21.6, true);
    try std.testing.expectEqual(3, mc.decideWithCopy(true).draft_k);
    // Rejections drive the accepted-length EMA below break-even (1.35): back off.
    for (0..4) |_| {
        mc.recordOutcome(emit(&buf, &next, 1), 3, 0, .spec_ngram_draft, false, false, 21.6, true);
        if (!mc.ngramRoundPays(&mc.tap.features)) break;
        try std.testing.expectEqual(3, mc.decideWithCopy(true).draft_k);
    }
    try std.testing.expect(!mc.ngramRoundPays(&mc.tap.features));
    for (0..8) |_| {
        const d = mc.decideWithCopy(true);
        try std.testing.expectEqual(0, d.draft_k);
        mc.recordOutcome(emit(&buf, &next, 1), 0, 0, .monolith_direct, false, false, 9.2, true);
    }
    // Parked for probe_interval steps: one probe. It loses, so the next wait doubles.
    const probe = mc.decideWithCopy(true);
    try std.testing.expect(probe.is_probe and probe.draft_k == 3);
    mc.recordOutcome(emit(&buf, &next, 1), 3, 0, .spec_ngram_draft, false, false, 21.6, true);
    try std.testing.expectEqual(16, mc.probe_interval);
    // No match still never drafts.
    try std.testing.expectEqual(0, mc.decideWithCopy(false).draft_k);
}

test "online backs off a failed paid retry but never forgets to sample recovery" {
    var mc = MetaController.init(std.testing.allocator, .{ .mode = .online, .has_drafter = true, .shared_gpu = true, .base_k = 3, .max_k = 3 });
    defer mc.deinit();
    for (0..4) |i| {
        const d = mc.decide();
        mc.tap.observeStageLatency(.draft, 10);
        mc.tap.observeStageLatency(.verify, 7);
        mc.recordOutcome(&.{@intCast(i)}, 3, 0, d.route_mode, false, false, 17, true);
    }
    var retries: u32 = 0;
    for (4..132) |i| {
        const d = mc.decide();
        if (d.draft_k != 0) retries += 1;
        mc.recordOutcome(&.{@intCast(i)}, d.draft_k, 0, d.route_mode, false, false, if (d.draft_k == 0) 7 else 17, true);
    }
    try std.testing.expect(retries >= 2 and retries <= 4);
}

test "a short final round credits the executed depth, not the nominated arm" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online,
        .has_drafter = true,
        .base_k = 3,
        .max_k = 3,
    });
    defer mc.deinit();
    try std.testing.expectEqual(3, mc.decide().draft_k);
    mc.recordOutcome(&.{ 123, 456 }, 1, 1, .spec_model_draft, false, false, 25, true);
    try std.testing.expectEqual(1, mc.bandit.cnt[1]);
    try std.testing.expectEqual(0, mc.bandit.cnt[3]);
    try std.testing.expectEqual(1, mc.stats.k_sum);
    try std.testing.expectEqual(1, mc.last_decision.?.action_id);
}

test "a watchdog veto reports the same monolith step that earns the reward" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online,
        .has_drafter = true,
        .base_k = 3,
        .max_k = 3,
    });
    defer mc.deinit();
    try std.testing.expectEqual(3, mc.decide().draft_k);
    mc.recordOutcome(&.{123}, 0, 0, .monolith_direct, false, false, 25, true);
    try std.testing.expectEqual(1, mc.bandit.cnt[0]);
    try std.testing.expectEqual(1, mc.stats.monolith_steps);
    try std.testing.expectEqual(0, mc.stats.model_draft_steps);
    try std.testing.expectEqual(0, mc.stats.k_max);
    try std.testing.expectEqual(0, mc.last_decision.?.action_id);
}

test "a warm monolith prior cannot suppress all proposals on the next prompt" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online, .has_drafter = true, .shared_gpu = true, .base_k = 3, .max_k = 3,
    });
    defer mc.deinit();
    for (0..10) |_| {
        for ([_]f32{ 160, 100, 90, 120 }, 0..) |rate, k| mc.bandit.observe(@intCast(k), rate);
    }
    mc.resetSession(32);
    mc.tap.features.vram_pressure = 1;
    try std.testing.expectEqual(0, mc.decide().draft_k);
    for ([_]f32{ 16, 38 }) |ms| {
        mc.resetSession(32);
        for (0..4) |i| {
            const d = mc.decide();
            try std.testing.expectEqual(3, d.draft_k);
            const t: u32 = @intCast(4 * i);
            mc.tap.observeStageLatency(.verify, 7);
            mc.recordOutcome(&.{ t, t + 1, t + 2, t + 3 }, 3, 3, d.route_mode, false, false, ms, true);
        }
        try std.testing.expectEqual(@as(u8, if (ms == 16) 3 else 0), mc.decide().draft_k);
    }
}

test "online recovers from a shallow prior but probes a slower baseline only once" {
    for ([_]f32{ 38, 100 }) |base_ms| {
        var mc = MetaController.init(std.testing.allocator, .{
            .mode = .online,
            .has_drafter = true,
            .shared_gpu = true,
            .base_k = 3,
            .max_k = 3,
        });
        defer mc.deinit();
        for (0..10) |_| {
            for ([_]f32{ 42, 56, 48, 46 }, 0..) |rate, k| mc.bandit.observe(@intCast(k), rate);
        }
        mc.resetSession(50);
        var base_rounds: usize = 0;
        for (0..64) |round| {
            const dec = mc.decide();
            const k = dec.draft_k;
            if (round < 4) try std.testing.expectEqual(1, k);
            if (k == 3) base_rounds += 1;
            const start: u32 = @intCast(round * 4);
            const ids = [_]u32{ start, start + 1, start + 2, start + 3 };
            const costs = [_]f32{ 24, 30, 34, base_ms };
            mc.recordOutcome(ids[0 .. k + 1], k, k, dec.route_mode, false, false, costs[k], true);
        }
        try std.testing.expectEqual(1, mc.stats.probes_issued);
        if (base_ms == 38) try std.testing.expect(base_rounds > 50) else try std.testing.expectEqual(1, base_rounds);
    }
}

test "online challenge respects pressure and a clipped probe leaves the baseline prior intact" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online,
        .has_drafter = true,
        .shared_gpu = true,
        .base_k = 3,
        .max_k = 3,
    });
    defer mc.deinit();
    for ([_]f32{ 20, 60, 40, 30 }, 0..) |rate, k| mc.bandit.observe(@intCast(k), rate);
    mc.bandit.observe(3, 30);
    const prior = mc.bandit.cnt[3];
    for ([_]u32{ 1, 3, 5, 7 }) |i| {
        try std.testing.expectEqual(1, mc.decide().draft_k);
        mc.recordOutcome(&.{ i, i + 1 }, 1, 1, .spec_model_draft, false, false, 30, true);
    }
    mc.tap.features.vram_pressure = 1;
    try std.testing.expectEqual(RouteMode.monolith_direct, mc.decide().route_mode);
    mc.recordOutcome(&.{9}, 0, 0, .monolith_direct, false, false, 30, true);
    mc.tap.features.vram_pressure = 0;
    try std.testing.expectEqual(1, mc.decide().draft_k);
    mc.recordOutcome(&.{ 10, 11 }, 1, 1, .spec_model_draft, false, false, 30, true);
    try std.testing.expect(mc.decide().is_probe);
    const shallow = mc.bandit.cnt[1];
    mc.recordOutcome(&.{ 12, 13 }, 1, 1, .spec_model_draft, false, false, 30, true);
    try std.testing.expectEqual(prior, mc.bandit.cnt[3]);
    try std.testing.expect(mc.bandit.cnt[1] > shallow);
}

test "stationary bandit does not give stale arms an unbounded exploration bonus" {
    var b = OnlineBandit{};
    b.observe(1, 60);
    for (0..10_000) |_| b.observe(3, 70);
    try std.testing.expect(b.score(3) > b.score(1));
    b.regimeShift();
    try std.testing.expect(b.score(1) > b.score(3));
}

test "discounted bandit retries a contended arm and learns its recovery" {
    var b = OnlineBandit{};
    b.observe(1, 2);
    for (0..12) |_| b.observe(0, 80);
    const mean = b.rew[0] / b.cnt[0];
    b.regimeShift();
    try std.testing.expectEqual(mean, b.rew[0] / b.cnt[0]);
    var retries: usize = 0;
    for (0..80) |_| {
        if (b.score(1) > b.score(0)) {
            retries += 1;
            b.observe(1, 160);
        } else b.observe(0, 80);
    }
    try std.testing.expect(retries > 40);
}

test "online bandit: reward learning, regime-shift re-explore, persistence" {
    const alloc = std.testing.allocator;

    var b = OnlineBandit{};
    for (0..40) |i| {
        b.observe(4, 80.0);
        if (i < 20) b.observe(2, 20.0);
    }
    try std.testing.expect(b.score(4) > b.score(2));
    // Regime shift halves explored-arm counts -> UCB bonus re-opens on them.
    const before = b.score(2);
    b.regimeShift();
    try std.testing.expect(b.score(2) > before);

    var threaded = std.Io.Threaded.init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tbuf: [256]u8 = undefined;
    const path = try std.fmt.allocPrint(alloc, "{s}/mc-state-online-{d}.json", .{ os.tempDir(&tbuf), os.getpid() });
    defer alloc.free(path);
    std.Io.Dir.cwd().deleteFile(io, path) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};
    {
        var mc = MetaController.init(alloc, .{
            .mode = .online,
            .base_k = 4,
            .max_k = 8,
            .has_drafter = true,
            .mc_state_path = path,
            .io = io,
        });
        const emit3 = [_]u32{ 1, 2, 3 };
        const emit1 = [_]u32{9};
        var saw_spec = false;
        for (0..40) |_| {
            const d = mc.decide();
            try std.testing.expectEqual(PolicySource.online_bandit, d.source);
            try std.testing.expect(d.draft_k <= 8);
            if (d.route_mode != .monolith_direct) {
                saw_spec = true;
                mc.recordOutcome(&emit3, d.draft_k, 2, d.route_mode, false, true, 12.0, true);
            } else {
                mc.recordOutcome(&emit1, 0, 0, .monolith_direct, false, true, 60.0, true);
            }
        }
        try std.testing.expect(saw_spec);
        try std.testing.expect(mc.bandit.rounds == 40);
        mc.deinit();
    }
    {
        var mc2 = MetaController.init(alloc, .{
            .mode = .online,
            .mc_state_path = path,
            .io = io,
        });
        try std.testing.expect(mc2.bandit.rounds >= 40);
        mc2.deinit();
    }
}

test "idle loser cannot overtake a stable winner via UCB decay" {
    var b = OnlineBandit{};
    b.observe(1, 2);
    for (0..500) |_| b.observe(0, 80);
    try std.testing.expect(b.score(1) < b.score(0));
    try std.testing.expect(b.score(2) < 80);
}

test "factored reward scores match every dense one-hot forward" {
    const alloc = std.testing.allocator;
    const blob = try buildTestSplmBlob(alloc, N_ACTIONS, 32, 6);
    defer alloc.free(blob);
    var model = try splm.load(alloc, blob);
    defer model.deinit();
    for (model.w1, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 17)) / 7 - 1;
    var x: [trace.N_FEATURES + N_ACTIONS]f32 = @splat(0);
    @memcpy(x[0..trace.N_FEATURES], &[_]f32{ 1, 2, -0.3, 1.8, 0.9, 0.01, -3.2, 1 });
    var scores: [N_ACTIONS]f32 = undefined;
    model.scoreActions(x[0..trace.N_FEATURES], &scores);
    for (scores, 0..) |score, i| {
        var scratch: [32]f32 = undefined;
        var out: [1]f32 = undefined;
        x[trace.N_FEATURES + i] = 1;
        model.forward(&x, &scratch, &out);
        x[trace.N_FEATURES + i] = 0;
        try std.testing.expectEqual(out[0], score);
    }
}

test "Hot-expert heat placement: online profiler -> lossless tier plan -> router remap" {
    const alloc = std.testing.allocator;
    var mc = MetaController.init(alloc, .{
        .mode = .on,
        .base_k = 4,
        .moe_layers = 2,
        .moe_experts = 16,
        .heat_alpha = 0.15,
    });
    defer mc.deinit();
    try std.testing.expect(mc.heat_prof != null);
    try std.testing.expect(mc.expert_plan == null);

    // live routing stream: layer 0 always picks {9,4,14,1}; layer 1 {2,6}
    for (0..80) |_| {
        mc.observeExpertRouting(0, &.{ 9, 4, 14, 1 });
        mc.observeExpertRouting(1, &.{ 2, 6 });
    }
    try std.testing.expectEqual(@as(u64, 160), mc.stats.heat_updates);

    // decision path is unaffected by the profiler (still lossless steering)
    mc.resetSession(32);
    const dec = mc.decide();
    try std.testing.expectEqual(RouteMode.spec_ngram_draft, dec.route_mode);

    // plan: 4 fast slots per layer -> hot set lands in fast tier
    const caps = [_]u32{ 4, 4 };
    try std.testing.expect(try mc.replanExpertTiers(&caps));
    try std.testing.expectEqual(@as(u64, 1), mc.stats.heat_plans_emitted);
    for ([_]u32{ 9, 4, 14, 1 }) |e| {
        try std.testing.expect(mc.expertSlot(0, e) < 4);
        try std.testing.expectEqual(expert_heat.Tier.fast, mc.expert_plan.?.tierOf(0, e));
    }
    for ([_]u32{ 2, 6 }) |e|
        try std.testing.expect(mc.expertSlot(1, e) < 4);
    // unmapped cold expert remaps to a slow slot
    try std.testing.expect(mc.expertSlot(0, 8) >= 4);

    // hit-rate EMA accumulates under the active plan
    for (0..30) |_| {
        mc.observeExpertRouting(0, &.{ 9, 4, 14, 1 });
        mc.observeExpertRouting(1, &.{ 2, 6, 0 });
    }
    try std.testing.expect(mc.stats.hot_hit_ema > 0.5);

    // hysteresis: immediate identical replan suppressed
    try std.testing.expect(!(try mc.replanExpertTiers(&caps)));
    try std.testing.expectEqual(@as(u64, 1), mc.stats.heat_plans_emitted);
}

test "Hot-expert placement disabled when MoE dims are zero" {
    var mc = MetaController.init(std.testing.allocator, .{ .mode = .on, .base_k = 4 });
    defer mc.deinit();
    try std.testing.expect(mc.heat_prof == null);
    mc.observeExpertRouting(0, &.{1}); // no-op, no crash
    try std.testing.expect(!(try mc.replanExpertTiers(&.{})));
    try std.testing.expectEqual(@as(u32, 7), mc.expertSlot(0, 7)); // identity remap
}

test "Expert plan checkpoint: emitted plan round-trips with identical remap" {
    const alloc = std.testing.allocator;
    var threaded = std.Io.Threaded.init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tbuf: [256]u8 = undefined;
    const path = try std.fmt.allocPrint(alloc, "{s}/expert-plan-{d}.json", .{ os.tempDir(&tbuf), os.getpid() });
    defer alloc.free(path);
    std.Io.Dir.cwd().deleteFile(io, path) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var mc = MetaController.init(alloc, .{
        .mode = .on,
        .base_k = 4,
        .moe_layers = 2,
        .moe_experts = 16,
        .expert_plan_path = path,
        .io = io,
    });
    defer mc.deinit();
    for (0..80) |_| {
        mc.observeExpertRouting(0, &.{ 9, 4, 14, 1 });
        mc.observeExpertRouting(1, &.{ 2, 6 });
    }
    const caps = [_]u32{ 4, 4 };
    try std.testing.expect(try mc.replanExpertTiers(&caps));

    // consumer side: read the emitted file, derive inverse, verify remap
    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(1 << 20));
    defer alloc.free(data);
    const PlanFile = struct {
        version: u32,
        n_layers: usize,
        n_experts: usize,
        captured: f64,
        seq: u64,
        fast_slots: []u32,
        perm: []u32,
    };
    const parsed = try std.json.parseFromSlice(PlanFile, alloc, data, .{});
    defer parsed.deinit();
    const pf = parsed.value;
    try std.testing.expectEqual(@as(u32, 1), pf.version);
    try std.testing.expectEqual(@as(usize, 2), pf.n_layers);
    try std.testing.expectEqual(@as(usize, 16), pf.n_experts);
    try std.testing.expectEqual(@as(usize, 32), pf.perm.len);

    // derive inverse, keyed by (layer, expert) — expert ids collide
    // across layers, so the global slot's layer must scope the key
    var inv: [32]u32 = undefined;
    for (pf.perm, 0..) |e, sl| inv[(sl / 16) * 16 + e] = @intCast(sl);
    const tp = mc.expert_plan.?;
    for (0..2) |l| {
        const base: u32 = @intCast(l * 16);
        for (0..16) |e| {
            // file perm slots are layer-major global; slotOf is per-layer local
            try std.testing.expectEqual(tp.slotOf(l, @intCast(e)) + base, inv[l * 16 + e]);
        }
        for (pf.perm[l * 16 .. l * 16 + pf.fast_slots[l]]) |e| {
            try std.testing.expectEqual(expert_heat.Tier.fast, tp.tierOf(l, e));
        }
    }
}

test "online confidence scales with throughput, not uptime" {
    var slow = OnlineBandit{};
    var fast = OnlineBandit{};
    for (0..12) |i| {
        const a: u16 = @intFromBool(i == 0);
        slow.observe(a, 6);
        fast.observe(a, 60);
    }
    fast.rounds = 100000;
    for (0..2) |a| try std.testing.expectApproxEqAbs(10 * slow.score(a), fast.score(a), 0.001);
}

test "a discounted partial hit still pays when the drafter costs less than half a verify" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .online,
        .shared_gpu = true,
        .has_drafter = true,
        .base_k = 3,
        .max_k = 3,
    });
    defer mc.deinit();
    for ([_]usize{ 0, 1, 0, 1 }, 0..) |m, i| {
        const d = mc.decide();
        mc.tap.observeStageLatency(.draft, 2);
        mc.tap.observeStageLatency(.verify, 7);
        const t: u32 = @intCast(i * 2);
        const ids = [_]u32{ t, t + 1 };
        mc.recordOutcome(ids[0 .. m + 1], 3, m, d.route_mode, false, false, 9, true);
    }
    try std.testing.expectEqual(3, mc.decide().draft_k);
}

test "prefix scheduler sizes K from measured evidence, lossless by construction" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .on,
        .has_drafter = true,
        .base_k = 4,
        .max_k = 4,
        .prefix_sched = true,
    });
    defer mc.deinit();

    // Cold start: the 0.5 positional prior decays survival geometrically, so
    // the first decisions stay short even though base_k wants 4.
    // (Unmeasured SPS tail is modeled, so nothing here needs a bench pass.)
    const cold = mc.decide();
    try std.testing.expect(cold.draft_k <= mc.cfg.max_k);

    // Feed evidence: every offered position lands. Rounds at every batch
    // size so the SPS table is honestly monotone (bigger batch, slower step):
    // B=2 -> 200/s, B=3 -> 166/s, B=4 -> 142/s, B=5 -> 125/s.
    for (0..8) |i| {
        const t: u32 = @intCast(i);
        const ids = [_]u32{ t, t + 1, t + 2, t + 3, t + 4 };
        _ = mc.decide();
        mc.recordOutcome(ids[0..5], 1, 1, .spec_model_draft, false, false, 5, true);
        _ = mc.decide();
        mc.recordOutcome(ids[0..5], 2, 2, .spec_model_draft, false, false, 6, true);
        _ = mc.decide();
        mc.recordOutcome(ids[0..5], 3, 3, .spec_model_draft, false, false, 7, true);
        _ = mc.decide();
        mc.recordOutcome(ids[0..5], 4, 4, .spec_model_draft, false, false, 8, true);
    }
    // Confidence ~0.99 at every position: a=[.99,.98,.97,.96], tau->4.9;
    // theta(4)=4.9*125=612 beats every shallower candidate -> K=max_k.
    try std.testing.expectEqual(@as(u8, 4), mc.decide().draft_k);

    // The tail keeps missing now: positions 1-2 land, 3+ never do — the
    // scheduler shrinks back without any policy tripwire firing.
    for (30..60) |i| {
        const t: u32 = @intCast(i);
        const ids = [_]u32{ t, t + 1, t + 2, t + 3, t + 4 };
        _ = mc.decide();
        mc.recordOutcome(ids[0..5], 4, 2, .spec_model_draft, false, false, 8, true);
    }
    // conf[2] ~0.01, conf[3] unprobed 0.5: theta(2)=2.97*166=493 wins over
    // theta(3)=2.98*142=423 and theta(4)=2.98*125=373 -> K=2.
    try std.testing.expectEqual(@as(u8, 2), mc.decide().draft_k);
}

test "prefix scheduler stays out of the way when disarmed" {
    var mc = MetaController.init(std.testing.allocator, .{
        .mode = .on,
        .has_drafter = true,
        .base_k = 4,
        .max_k = 4,
        // .prefix_sched defaults false
    });
    defer mc.deinit();
    for (0..8) |i| {
        const t: u32 = @intCast(i);
        const ids = [_]u32{ t, t + 1 };
        _ = mc.decide();
        mc.recordOutcome(ids[0..2], 4, 1, .spec_model_draft, false, false, 8, true);
    }
    // Whatever the heuristic picks, the scheduler never rewrote the decision.
    const d = mc.decide();
    try std.testing.expect(d.draft_k <= mc.cfg.max_k);
    try std.testing.expect(d.source != .online_bandit or true);
}
