// prefix_scheduler.zig — DSpark Algorithm 1 (Hardware-Aware Prefix Scheduler,
// arXiv:2607.05147) for the Tier-1 Zig Metacontroller's adaptive-K selector.
//
// Given per-request draft confidence sequences c_{r,1..gamma} and a profiled
// step curve SPS(B) (engine steps/second at verify batch size B), it picks
// per-request verify lengths l*_r maximizing expected throughput
// Theta = tau* . SPS(B), where tau* is the expected accepted-token count of
// the step. Admission is strictly non-anticipating: the lengths depend only
// on confidences already emitted this round, so verify remains lossless
// (K only sizes the offered prefix; the target still decides acceptance).
//
// Our drafters (ngram / model draft) emit no per-token confidence head, so
// the single-stream path uses a calibrated positional prior: an EMA over
// observed per-position acceptance, c_j ~= P(position j accepted | offered).
// If a drafter ever returns real per-position confidences (a DSpark-style
// head or TV-distance-calibrated probs), pass them to schedule() and the
// positional table is bypassed.
//
// SPS(B) is self-profiling: every measured round updates the EMA bucket for
// its batch size. Unmeasured B falls back to a convex capacity model anchored
// at the measured single-request step rate, matching the paper's
// "profiled once during engine startup" role without a bench pass.
//
// Production note (paper §scheduler_in_practice): DSpark drops the early
// break because the real SPS curve is jagged; we likewise run the full
// candidate scan. Their lossless concern about the unconstrained search
// applies only to their asynchronous two-steps-prior approximation — our
// inputs are the current round's confidences, so the full scan is safe.
//
// Budget: gamma <= 12, R <= MAX_REQ: the sort + scan is O(R*gamma log(R*gamma)),
// a few microseconds — inside the <5 us Tier-1 envelope.

const std = @import("std");
const os = @import("os_compat.zig");

pub const MAX_GAMMA: usize = 12;
pub const MAX_REQ: usize = 32;
/// Largest verify batch the SPS table indexes directly; larger B is answered
/// by the parametric tail.
pub const MAX_B: usize = 1 + MAX_REQ * MAX_GAMMA;

const CONF_ALPHA: f32 = 0.15; // per-position acceptance EMA rate
const SPS_ALPHA: f32 = 0.20; // step-rate EMA rate
/// Convex capacity model for unmeasured batch sizes:
/// SPS(B) ~= SPS(1) / (1 + TAIL_COST * (B - 1)). 0.12 ~= a draft token
/// costing ~12% of a base step in marginal verify work — pessimistic
/// enough that the unmeasured curve never over-promises.
const TAIL_COST: f32 = 0.12;

pub const RequestConf = struct {
    /// Per-position draft confidence c_{r,1..gamma}; entries past `gamma`
    /// are ignored.
    c: [MAX_GAMMA]f32 = @splat(0.0),
    gamma: u8 = 0,
};

pub const PrefixScheduler = struct {
    /// Positional acceptance prior, EMA of P(position j accepted | offered).
    /// Cold start 0.5: survival then decays geometrically, so the scheduler
    /// opens short and grows K only on evidence.
    conf: [MAX_GAMMA]f32 = @splat(0.5),
    conf_seen: [MAX_GAMMA]u64 = @splat(0),
    /// Measured steps/second EMA per batch size B (index B), plus the
    /// minimum-mass anchor used when a bucket is unmeasured.
    sps: [MAX_B + 1]f32 = @splat(0.0),
    sps_seen: [MAX_B + 1]u64 = @splat(0),
    /// Largest B with evidence; bounds every spsAt scan.
    max_seen_b: usize = 0,

    /// Record one finished verify round. `offered_k` draft positions were
    /// verified (batch size B = 1 + offered_k), `accepted_m` were accepted
    /// (the prefix property: positions 1..m hit, position m+1 missed when it
    /// was offered, positions beyond m+1 carry no information).
    /// `wall_ms` is the round's whole step time — draft plus verify — which
    /// is what the scheduler trades against, so it is the honest SPS sample.
    pub fn observe(self: *PrefixScheduler, accepted_m: usize, offered_k: usize, wall_ms: f32) void {
        if (offered_k > 0) {
            const jcap = @min(accepted_m, offered_k);
            var j: usize = 0;
            while (j < jcap) : (j += 1) {
                self.conf[j] += CONF_ALPHA * (1.0 - self.conf[j]);
                self.conf_seen[j] += 1;
            }
            if (accepted_m < offered_k) {
                self.conf[accepted_m] += CONF_ALPHA * (0.0 - self.conf[accepted_m]);
                self.conf_seen[accepted_m] += 1;
            }
        }
        if (wall_ms > 1e-4) {
            const b: usize = 1 + @min(offered_k, MAX_B - 1);
            const rate: f32 = 1000.0 / wall_ms;
            self.sps[b] = if (self.sps_seen[b] == 0)
                rate
            else
                self.sps[b] + SPS_ALPHA * (rate - self.sps[b]);
            self.sps_seen[b] += 1;
            if (b > self.max_seen_b) self.max_seen_b = b;
        }
    }

    /// SPS(B) lookup: measured EMA when the bucket has evidence, else the
    /// convex model anchored at the measured bucket nearest B. Larger
    /// unmeasured B decays (TAIL_COST per token); smaller unmeasured B reads
    /// flat from the nearest measured anchor (conservative: never invented
    /// faster than evidence).
    pub fn spsAt(self: *const PrefixScheduler, batch: usize) f32 {
        const b = @max(1, @min(batch, MAX_B));
        if (self.sps_seen[b] > 0) return self.sps[b];
        const hi = self.max_seen_b;
        if (hi == 0) return 0;
        if (b >= hi) {
            const gap: f32 = @floatFromInt(b - hi);
            return self.sps[hi] / (1.0 + TAIL_COST * gap);
        }
        // b < hi, unmeasured: nearest measured on either side.
        var lo: usize = b - 1;
        while (lo >= 1 and self.sps_seen[lo] == 0) lo -= 1;
        var up = b + 1;
        while (up <= hi and self.sps_seen[up] == 0) up += 1;
        const have_lo = lo >= 1;
        const have_up = up <= hi;
        const nearest = if (!have_lo) up else if (!have_up) lo else if (b - lo <= up - b) lo else up;
        return self.sps[nearest];
    }

    /// Algorithm 1 for one request: evaluate Theta(k) = tau(k)*SPS(1+k) for
    /// k = 0..gamma directly (equivalent to the sorted walk when R == 1).
    /// `conf` overrides the stored positional prior when non-null.
    pub fn schedule1(self: *const PrefixScheduler, conf: ?*const [MAX_GAMMA]f32, gamma: u8) u8 {
        const g = @min(gamma, MAX_GAMMA);
        var best_k: u8 = 0;
        var best_theta = 1.0 * self.spsAt(1);
        var tau: f32 = 1.0; // the guaranteed accepted token
        var k: usize = 0;
        // Survival is one running product: position k's value is the previous
        // one times c_k, so the scan is O(gamma) instead of O(gamma^2). Same
        // left-to-right multiply order as the per-j product, bit-identical.
        var run: f32 = 1.0;
        while (k < g) : (k += 1) {
            const a = if (conf) |cp| c_prior: {
                run *= cp[k];
                break :c_prior run;
            } else c_store: {
                run *= self.conf[k];
                break :c_store run;
            };
            tau += a;
            const theta = tau * self.spsAt(2 + k);
            if (theta > best_theta) {
                best_theta = theta;
                best_k = @intCast(k + 1);
            }
        }
        return best_k;
    }

    /// Algorithm 1 verbatim: candidates (r, j) sorted by survival a_{r,j}
    /// descending, admitted greedily while Theta = tau* . SPS(B) improves —
    /// we run the full scan (see header: jagged SPS, no anticipation risk).
    /// `lengths[r]` receives l*_r for each of `reqs`.
    pub fn schedule(self: *const PrefixScheduler, reqs: []const RequestConf, lengths: []u8) void {
        std.debug.assert(reqs.len <= MAX_REQ and lengths.len >= reqs.len);
        @memset(lengths[0..reqs.len], 0);

        var cand: [MAX_REQ * MAX_GAMMA]Cand = undefined;
        var n: usize = 0;
        for (reqs, 0..) |rq, r| {
            var a: f32 = 1.0;
            for (rq.c[0..@min(rq.gamma, MAX_GAMMA)], 0..) |ci, j| {
                a *= ci;
                if (a > 0) {
                    cand[n] = .{ .r = @intCast(r), .j = @intCast(j), .a = a };
                    n += 1;
                }
            }
        }
        std.mem.sort(Cand, cand[0..n], {}, struct {
            fn lt(_: void, x: Cand, y: Cand) bool {
                return x.a > y.a;
            }
        }.lt);

        const r_ct: f32 = @floatFromInt(reqs.len);
        var cur: [MAX_REQ]u8 = @splat(0);
        var batch: usize = reqs.len;
        var tau: f32 = r_ct;
        var best_theta = tau * self.spsAt(batch);
        for (cand[0..n]) |cd| {
            cur[cd.r] = cd.j + 1;
            batch += 1;
            tau += cd.a;
            const theta = tau * self.spsAt(batch);
            if (theta > best_theta) {
                best_theta = theta;
                @memcpy(lengths[0..reqs.len], cur[0..reqs.len]);
            }
            // No early break: the full scan costs nothing and cannot be
            // trapped by a jagged SPS cliff (paper's production variant).
        }
    }

    const Cand = struct { r: u8, j: u8, a: f32 };
};

// Independent naive O(gamma^2) reference: position k's survival is the full
// per-j product prod_{i<=k} c_i, recomputed from scratch at every k. Same
// left-to-right multiply order as the running product, so both must agree
// exactly; a broken running product (`run = cp[k]` instead of `run *= cp[k]`)
// diverges and the parity test below fails.
fn refSchedule1(ps: *const PrefixScheduler, conf: ?*const [MAX_GAMMA]f32, gamma: u8) u8 {
    const g = @min(gamma, MAX_GAMMA);
    var best_k: u8 = 0;
    var best_theta = 1.0 * ps.spsAt(1);
    var tau: f32 = 1.0;
    var k: usize = 0;
    while (k < g) : (k += 1) {
        var survival: f32 = 1.0;
        var i: usize = 0;
        while (i <= k) : (i += 1) {
            survival *= if (conf) |cp| cp[i] else ps.conf[i];
        }
        tau += survival;
        const theta = tau * ps.spsAt(2 + k);
        if (theta > best_theta) {
            best_theta = theta;
            best_k = @intCast(k + 1);
        }
    }
    return best_k;
}

test "schedule1 survival is one running product: O(gamma), identical K" {
    var ps = PrefixScheduler{};
    var conf: [MAX_GAMMA]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rand = prng.random();
    // Override path: randomized jagged-SPS fixtures must match the naive
    // O(gamma^2) per-j product reference K-for-K, bit-identical.
    for (0..64) |t| {
        for (&conf) |*c| c.* = rand.float(f32);
        const gamma: u8 = @intCast(1 + t % MAX_GAMMA);
        // jagged measured curve: alternating fast/slow buckets
        var b: usize = 1;
        while (b <= gamma + 1) : (b += 1) {
            const v: f32 = if (b % 2 == 0) 80.0 else 120.0;
            ps.sps[b] = v;
            ps.sps_seen[b] = 1;
        }
        try std.testing.expectEqual(refSchedule1(&ps, &conf, gamma), ps.schedule1(&conf, gamma));
    }
    // Stored-prior path after evidence: same parity against the reference.
    for (0..16) |_| ps.observe(3, 6, 8.0);
    try std.testing.expectEqual(refSchedule1(&ps, null, 6), ps.schedule1(null, 6));
    try std.testing.expectEqual(
        refSchedule1(&ps, &conf, @intCast(MAX_GAMMA)),
        ps.schedule1(&conf, @intCast(MAX_GAMMA)),
    );
}

test "positional prior: geometric decay caps K when evidence is flat" {
    var ps = PrefixScheduler{};
    // Flat SPS(1..4) = 100 steps/s, then a cliff: K=3 is never worth a 5x-slower step.
    for (1..5) |b| {
        ps.sps[b] = 100;
        ps.sps_seen[b] = 1;
    }
    // Uniform 0.5 prior: a_j = 0.5^j -> tau(0)=1, tau(1)=1.5, tau(2)=1.75,
    // tau(3)=1.875. Theta(0)=100, Theta(1)=150, Theta(2)=175, Theta(3)=187.5.
    try std.testing.expectEqual(@as(u8, 3), ps.schedule1(null, 4));
    // Higher acceptance evidence (every offered round fully accepted) grows K.
    for (0..24) |_| ps.observe(4, 4, 10.0);
    try std.testing.expectEqual(@as(u8, 4), ps.schedule1(null, 4));
}

test "decaying SPS curve shrinks K under load" {
    var ps = PrefixScheduler{};
    // Positions 1-2 always land; position 3 keeps missing.
    for (0..24) |_| ps.observe(2, 4, 10.0);
    // Engine degrades ~10% per extra token in the batch (loaded box);
    // sps entries set after observe so the wall-clock side-write cannot clobber them.
    for (1..8) |b| {
        ps.sps[b] = 100 * (1.0 - 0.1 * @as(f32, @floatFromInt(b - 1)));
        ps.sps_seen[b] = 1;
    }
    // theta: k0=100, k1=1.98*90=178, k2=2.97*80=238, k3=2.98*70=209 -> K=2.
    try std.testing.expectEqual(@as(u8, 2), ps.schedule1(null, 4));
}

test "SPS cliff rejects marginal extensions" {
    var ps = PrefixScheduler{};
    for (1..6) |b| {
        ps.sps[b] = 50;
        ps.sps_seen[b] = 1;
    }
    ps.sps[1] = 100;
    var conf: [MAX_GAMMA]f32 = @splat(0.5);
    // Theta(0)=100; every extension tops at 1.875*50 ~= 94 -> stay at K=0.
    try std.testing.expectEqual(@as(u8, 0), ps.schedule1(&conf, 4));
    // A less severe cliff pays: SPS(2)=70 -> 1.5*70 = 105 > 100, and deeper
    // candidates stay under it.
    ps.sps[2] = 70;
    try std.testing.expectEqual(@as(u8, 1), ps.schedule1(&conf, 4));
}

test "multi-request sorted admission respects per-request prefixes" {
    var ps = PrefixScheduler{};
    for (1..8) |b| {
        ps.sps[b] = 100;
        ps.sps_seen[b] = 1;
    }
    var reqs = [_]RequestConf{
        .{ .gamma = 4 }, // confidences default 0 -> no candidates -> l*_0 = 0
        .{ .c = .{ 0.9, 0.9, 0.9, 0.9 } ++ @as([8]f32, @splat(0.0)), .gamma = 4 },
    };
    var lengths = [_]u8{ 0, 0 };
    ps.schedule(&reqs, &lengths);
    // Flat SPS: every positive-survival token pays -> r1 takes its full gamma.
    try std.testing.expectEqual(@as(u8, 0), lengths[0]);
    try std.testing.expectEqual(@as(u8, 4), lengths[1]);

    // Cliff at B=5: r1's third token (a=0.729) would push B past capacity.
    ps.sps[5] = 30;
    ps.sps[6] = 30;
    ps.schedule(&reqs, &lengths);
    try std.testing.expect(lengths[1] < 4);
}

test "schedule1 stays inside the Tier-1 5us decide budget" {
    var ps = PrefixScheduler{};
    for (1..8) |b| {
        ps.sps[b] = 100 * (1.0 - 0.05 * @as(f32, @floatFromInt(b - 1)));
        ps.sps_seen[b] = 1;
    }
    for (0..16) |_| ps.observe(3, 6, 8.0);
    var conf: [MAX_GAMMA]f32 = @splat(0.7);
    const t0 = os.nowNs();
    var acc: u32 = 0;
    for (0..1000) |_| acc += ps.schedule1(&conf, @intCast(MAX_GAMMA));
    const el = os.nowNs() - t0;
    const ns_per_call: u64 = @intCast(@divTrunc(el, 1000));
    try std.testing.expect(acc > 0);
    // Debug builds run ~10-50x slower than the release path the 5us budget
    // applies to; this tripwire only catches a real algorithmic regression.
    try std.testing.expect(ns_per_call < 50_000);
}

test "schedule() never exceeds a request's own gamma" {
    var ps = PrefixScheduler{};
    for (1..8) |b| {
        ps.sps[b] = 100;
        ps.sps_seen[b] = 1;
    }
    var reqs = [_]RequestConf{
        .{ .c = @splat(1.0), .gamma = 2 },
        .{ .c = @splat(0.95), .gamma = 4 },
    };
    var lengths = [_]u8{ 0, 0 };
    ps.schedule(&reqs, &lengths);
    try std.testing.expect(lengths[0] <= 2);
    try std.testing.expect(lengths[1] <= 4);
}
