// adaptive_k.zig — the learned draft-depth policy behind `--metacontroller adaptive`.
//
// Each round picks K in 0..max_k by expected emitted tokens per measured millisecond.
// A K-draft round emits (1 - a^(K+1)) / (1 - a) tokens when each draft is accepted with
// probability a, and costs the measured wall time of a K-draft round; K=0 emits one token
// per measured single-row step. `a` is this request's draft acceptance, decayed over about
// five rounds and seeded from what this box has accepted before.
//
// Leaving speculation changes the VERIFY shape and leaves the drafter behind, so a request
// parks on K=0 only when speculation loses even at one standard error above its acceptance.
// A parked request re-measures with a probe of two full-depth rounds, at exponentially longer
// intervals while probes find nothing: the first round pays the drafter catch-up and the shape
// change, the second prices a steady round, so a cost measured under a passing load spike
// cannot keep the request parked. A prompt continuation is drafted for free when its own
// acceptance pays.
//
// Round costs and acceptance are kept per box and model (`--mc-state`), so a restart starts
// calibrated. Every emitted token is still the target's argmax.
//
// With a draft budget (`--draft-budget`, draft_budget.zig) the depth is chosen together with
// whether to draft the next round while VERIFY runs. Without room for that look-ahead the
// budget picks the same depth as above.
const std = @import("std");
const draft_budget = @import("draft_budget.zig");

pub const MAX_K: usize = 12;

/// Per spec round of this request: about five rounds of memory.
const FAST_DECAY: f32 = 0.8;
/// Weight of the box's acceptance in a new request's estimate, in draft trials.
const PRIOR_TRIALS: f32 = 2.0;
/// Per observation: the box's acceptance tracks the last few hundred rounds.
const POOL_DECAY: f32 = 0.995;
/// Interference only ever adds wall time, so a faster round is stronger evidence than a slower one.
const COST_EMA_UP: f32 = 0.2;
const COST_EMA_DOWN: f32 = 0.5;
/// Switching between one-row and multi-row VERIFY must pay this much more than staying.
const SWITCH_MARGIN: f32 = 0.06;
/// Within speculation, changing depth must pay this much.
const DEPTH_MARGIN: f32 = 0.03;
const PROBE_MIN: u32 = 16;
const PROBE_MAX: u32 = 128;
const MAX_ALPHA: f32 = 0.98;
/// Under a budget, one round in this many takes the other look-ahead choice: its cost is
/// learned from rounds with and without it.
const EXPLORE_EVERY: u32 = 32;
/// Speculative decisions between re-pricing the least recently priced depth, so a price taken
/// during a slowdown cannot lock a depth out for good.
const REPRICE_EVERY: u32 = 256;

pub const Route = enum { mono, model, copy };

pub const Input = struct {
    max_k: u8,
    base_k: u8,
    /// Tokens of prompt continuation available to copy (0 = none).
    copy_len: usize = 0,
    /// Single-row step estimate to use until one is measured (0 = unknown).
    mono_fallback_ms: f32 = 0,
    /// Most drafts this round can carry (tokens left to generate, less the target's own).
    max_drafts: usize = std.math.maxInt(usize),
    budget: ?Budget = null,
};

pub const Budget = struct {
    /// The drafter has its own device, so it can draft the next round while VERIFY runs.
    lookahead: bool,
    /// Requests sharing the engine.
    concurrency: u32 = 1,
};

pub const Choice = struct {
    k: u8,
    route: Route,
    probe: bool = false,
    /// Draft the next round while VERIFY runs. Set only under a budget.
    lookahead: bool = false,
};

pub const Outcome = struct {
    route: Route,
    offered: usize,
    matched: usize,
    emitted: usize,
    round_ms: f32,
    /// The next round was drafted while VERIFY ran, and those drafts are usable.
    lookahead: bool = false,
    lookahead_hit: bool = false,
    context: usize = 0,
    /// Another request was live, so the wall time is not this round's own.
    shared: bool = false,
};

/// Persisted calibration. A file of another kind or version is ignored whole.
pub const State = struct {
    kind: []const u8,
    version: u8,
    rounds: u64,
    acc_hits: f32,
    acc_trials: f32,
    cost_ms: [MAX_K + 1]f32,
    copy_cost_ms: [MAX_K + 1]f32,
};
pub const STATE_KIND = "adaptive-k";

/// Reuse binary powers across one acceptance curve. The general f32 pow
/// computes these same factors (scaled by powers of two) separately for
/// each depth. Above 2^-9 all powers through a^(MAX_K+1) are normal, so
/// removing the exact binary scaling preserves every multiply's rounding.
/// The other inputs still use the original formula.
const DepthYield = struct {
    comptime {
        // 2^(-9*14) is the smallest normal f32; the ladder has four bits.
        std.debug.assert(MAX_K + 1 <= 14);
    }

    a: f32,
    den: f32,
    powers: [4]f32,
    direct: bool,

    fn init(a: f32) DepthYield {
        const direct = a >= 0x1p-9 and a < 0.9999;
        if (!direct) return .{ .a = a, .den = undefined, .powers = undefined, .direct = false };
        const a2 = a * a;
        const a4 = a2 * a2;
        return .{ .a = a, .den = 1 - a, .powers = .{ a, a2, a4, a4 * a4 }, .direct = true };
    }

    fn tokens(self: DepthYield, k: usize) f32 {
        if (!self.direct) return AdaptiveK.expectedTokens(self.a, k);
        const n = k + 1;
        var power: f32 = 1;
        // Least significant bit first: the pinned std.math.pow order.
        inline for (0..4) |bit| {
            if (n & (1 << bit) != 0) power *= self.powers[bit];
        }
        return (1 - power) / self.den;
    }
};

pub const AdaptiveK = struct {
    // Learned on this box, persisted.
    rounds: u64 = 0,
    acc_hits: f32 = 0,
    acc_trials: f32 = 0,
    /// Wall ms of a round by executed depth; index 0 is a single-row step. 0 = unmeasured.
    cost_ms: [MAX_K + 1]f32 = @splat(0),
    copy_cost_ms: [MAX_K + 1]f32 = @splat(0),

    // This request.
    req_hits: f32 = 0,
    req_trials: f32 = 0,
    copy_hits: f32 = 0,
    copy_trials: f32 = 0,
    cur_k: u8 = 0,
    parked: u32 = 0,
    probe_interval: u32 = PROBE_MIN,
    /// Probe rounds still to run, and the drafts they have had accepted so far.
    probe_left: u8 = 0,
    probe_hits: usize = 0,
    probe_k: u8 = 0,
    /// Tokens emitted since the drafter last drafted. Past one, the next model round includes
    /// a drafter catch-up (or, opening a request, the first multi-row VERIFY after prefill),
    /// so its wall time is not the steady cost of its depth.
    drafter_lag: usize = 0,
    pending_probe: bool = false,
    /// `rounds` when each depth was last priced in this process (0 = not yet).
    priced_round: [MAX_K + 1]u64 = @splat(0),
    since_reprice: u32 = 0,
    /// Under a budget: the ms a look-ahead adds to its own round, and the ms (negative) that
    /// starting from one adds to the next.
    ahead_ms: draft_budget.Marginal = .{},
    resume_ms: draft_budget.Marginal = .{},
    budget_rounds: u32 = 0,
    /// This round was decided under a budget.
    budgeted: bool = false,
    /// The next round starts from drafts made during the last one.
    resumes: bool = false,

    pub fn beginRequest(self: *AdaptiveK) void {
        self.req_hits = PRIOR_TRIALS * self.pooledAlpha();
        self.req_trials = PRIOR_TRIALS;
        self.copy_hits = 0.6;
        self.copy_trials = 1;
        self.parked = 0;
        self.probe_interval = PROBE_MIN;
        self.probe_left = 0;
        self.drafter_lag = 2;
        self.pending_probe = false;
        self.resumes = false;
    }

    /// This box's acceptance (Laplace-smoothed).
    fn pooledAlpha(self: *const AdaptiveK) f32 {
        return (self.acc_hits + 1) / (self.acc_trials + 2);
    }

    pub fn alpha(self: *const AdaptiveK) f32 {
        return std.math.clamp(self.req_hits / self.req_trials, 0, MAX_ALPHA);
    }

    /// One standard error above this request's acceptance: the case for staying in speculation.
    pub fn alphaUpper(self: *const AdaptiveK) f32 {
        const a = self.alpha();
        return std.math.clamp(a + @sqrt(a * (1 - a) / @max(1, self.req_trials)), 0, MAX_ALPHA);
    }

    pub fn expectedTokens(a: f32, k: usize) f32 {
        if (a >= 0.9999) return @floatFromInt(k + 1);
        return (1 - std.math.pow(f32, a, @floatFromInt(k + 1))) / (1 - a);
    }

    /// Tokens per ms at depth k from its measured cost; 0 while unmeasured. Cost does not grow
    /// smoothly with depth (a VERIFY past the target's batch width runs in chunks), so an
    /// unmeasured depth is priced by running it, never by extrapolation.
    fn rate(self: *const AdaptiveK, curve: DepthYield, k: usize) f32 {
        const c = self.cost_ms[k];
        return if (c > 0) curve.tokens(k) / c else 0;
    }

    /// Best measured depth and its rate under this acceptance curve.
    fn bestDepth(self: *const AdaptiveK, curve: DepthYield, max_k: usize) struct { k: usize, rate: f32 } {
        var best: usize = 0;
        var best_rate: f32 = 0;
        for (1..max_k + 1) |k| {
            const r = self.rate(curve, k);
            if (r > best_rate) {
                best_rate = r;
                best = k;
            }
        }
        return .{ .k = best, .rate = best_rate };
    }

    pub fn decide(self: *AdaptiveK, in: Input) Choice {
        const max_k: usize = @min(in.max_k, MAX_K);
        const base_k: u8 = @intCast(@min(in.base_k, max_k));
        self.pending_probe = false;
        self.budgeted = in.budget != null;
        if (max_k == 0) return self.choose(.{ .k = 0, .route = .mono });
        if (self.probe_left > 0) {
            self.pending_probe = true;
            return .{ .k = self.probe_k, .route = .model, .probe = true };
        }
        const mono_ms = if (self.cost_ms[0] > 0) self.cost_ms[0] else in.mono_fallback_ms;
        // Nothing to compare yet: run the configured depth, as static speculation would.
        if (mono_ms <= 0 or self.cost_ms[base_k] <= 0) {
            return self.choose(.{ .k = base_k, .route = if (base_k == 0) .mono else .model });
        }
        // An unpriced depth cannot win. Price outward from the best priced depth while a
        // neighbour is unpriced (the state file keeps the prices): a cold box pays two or three
        // rounds, not one per depth, and re-pricing reaches the far depths later. A depth the
        // reply has no room for is priced on a later request.
        const upper = self.bestDepth(DepthYield.init(self.alphaUpper()), max_k);
        const lim = @min(max_k, in.max_drafts);
        for ([_]usize{ upper.k + 1, upper.k -| 1 }) |k| {
            if (k >= 1 and k <= lim and self.cost_ms[k] <= 0) return self.choose(.{ .k = @intCast(k), .route = .model });
        }
        const mono_rate = 1 / mono_ms;
        self.since_reprice +|= 1;
        if (in.copy_len > 0) {
            // A prompt continuation costs no draft passes, and is accepted at its own rate: its
            // depth is priced on its own table, each depth once, at a single-step guess until then.
            // Only depths the continuation can fill are offered, so a guessed depth gets priced.
            const ac = std.math.clamp(self.copy_hits / self.copy_trials, 0, MAX_ALPHA);
            const curve = DepthYield.init(ac);
            var ck: usize = 0;
            var copy_rate: f32 = 0;
            for (1..@min(max_k, in.max_drafts, in.copy_len) + 1) |k| {
                const measured = self.copy_cost_ms[k] > 0;
                const r = curve.tokens(k) / if (measured) self.copy_cost_ms[k] else mono_ms * 1.15;
                if (!measured or r > copy_rate) {
                    ck = k;
                    copy_rate = r;
                    if (!measured) break;
                }
            }
            if (copy_rate > @max(mono_rate, upper.rate)) {
                return self.choose(.{ .k = @intCast(ck), .route = .copy });
            }
        }
        const speculate = if (self.cur_k == 0)
            upper.rate > mono_rate * (1 + SWITCH_MARGIN)
        else
            upper.rate * (1 + SWITCH_MARGIN) >= mono_rate;
        if (speculate) {
            if (self.since_reprice >= REPRICE_EVERY) {
                if (stalestDepth(self, lim)) |k| {
                    self.since_reprice = 0;
                    return self.choose(.{ .k = k, .route = .model });
                }
            }
            const a = self.alpha();
            const curve = DepthYield.init(a);
            const depth = self.bestDepth(curve, max_k);
            if (in.budget) |b| return self.choose(self.planned(a, depth.k, depth.rate, max_k, b));
            const keep = self.cur_k > 0 and self.rate(curve, self.cur_k) >= depth.rate * (1 - DEPTH_MARGIN);
            const k = if (keep) self.cur_k else depth.k;
            return self.choose(.{ .k = @intCast(k), .route = .model });
        }
        // Parked: K=0 earns nothing to learn from. Re-measure acceptance now and then.
        self.parked += 1;
        if (self.parked >= self.probe_interval) {
            // The question is whether the text is back to what this box usually sees: probe at
            // the depth that would win at the box's own acceptance.
            // A re-price that falls due while parked rides the probe: its second round is steady.
            self.parked = 0;
            self.probe_left = 2;
            self.probe_hits = 0;
            self.probe_k = @intCast(self.bestDepth(DepthYield.init(self.pooledAlpha()), max_k).k);
            if (self.since_reprice >= REPRICE_EVERY) {
                if (stalestDepth(self, lim)) |k| {
                    self.since_reprice = 0;
                    self.probe_k = k;
                }
            }
            self.pending_probe = true;
            return .{ .k = self.probe_k, .route = .model, .probe = true };
        }
        return self.choose(.{ .k = 0, .route = .mono });
    }

    /// The depth and look-ahead that gain the most over this request's best measured rate. At
    /// that rate no depth alone scores above zero and the best one scores zero, so without a
    /// look-ahead this is the measured-rate choice, hysteresis included.
    fn planned(self: *AdaptiveK, a: f32, best_k: usize, rate_per_ms: f32, max_k: usize, b: Budget) Choice {
        const accept: [MAX_K]f32 = @splat(a);
        var row_cost: [MAX_K + 1]f32 = undefined;
        for (&row_cost, self.cost_ms) |*c, ms| c.* = if (ms > 0) ms * rate_per_ms else std.math.inf(f32);
        if (self.cur_k > 0) row_cost[self.cur_k] *= 1 - DEPTH_MARGIN;
        const plan = draft_budget.solve(.{
            .accept = accept[0..max_k],
            .row_cost = row_cost[0 .. max_k + 1],
            .gamma = if (self.ahead_ms.get()) |ms| rate_per_ms * @max(ms, 0) else draft_budget.DEFAULT_GAMMA,
            // The look-ahead also has to guess the target's own next token.
            .hit_value = if (self.resume_ms.get()) |ms| a * rate_per_ms * @max(-ms, 0) else 1,
            .min_branches = 0,
            .max_branches = @intFromBool(b.lookahead),
            .concurrency = b.concurrency,
        });
        // Every width is ruled out: a state file can hold a price so small that its rate is
        // infinite. The measured rate still names a depth, and running it re-prices it.
        if (plan.rows < 2) return .{ .k = @intCast(best_k), .route = if (best_k > 0) .model else .mono };
        var ahead = plan.branches > 0;
        if (b.lookahead and b.concurrency <= 1) {
            self.budget_rounds +%= 1;
            // Until it has a price, two rounds each way: strict alternation would only ever
            // look ahead in rounds that did not start from a look-ahead, and never compare.
            const other = if (self.ahead_ms.get() == null) self.budget_rounds & 2 != 0 else self.budget_rounds % EXPLORE_EVERY == 0;
            if (other) ahead = !ahead;
        }
        return .{ .k = plan.rows - 1, .route = .model, .lookahead = ahead };
    }

    /// The depth (1..lim) priced longest ago in this process; null when no depth fits.
    fn stalestDepth(self: *const AdaptiveK, lim: usize) ?u8 {
        var stalest: usize = 0;
        for (1..lim + 1) |k| {
            if (stalest == 0 or self.priced_round[k] < self.priced_round[stalest]) stalest = k;
        }
        return if (stalest == 0) null else @intCast(stalest);
    }

    fn choose(self: *AdaptiveK, c: Choice) Choice {
        self.cur_k = c.k;
        if (c.k > 0) self.parked = 0;
        return c;
    }

    pub fn observe(self: *AdaptiveK, o: Outcome) void {
        defer self.pending_probe = false;
        const resumed = self.resumes;
        self.resumes = o.lookahead_hit;
        if (o.emitted == 0 or !std.math.isFinite(o.round_ms) or o.round_ms <= 0) return;
        const m = @min(o.matched, o.offered);
        const hits: f32 = @floatFromInt(m);
        const trials: f32 = hits + @as(f32, if (m < o.offered) 1 else 0);
        self.rounds += 1;
        switch (o.route) {
            .mono => {
                ema(&self.cost_ms[0], o.round_ms);
                self.drafter_lag += o.emitted;
                self.cur_k = 0; // a safety clamp may have overruled the chosen depth
            },
            .copy => {
                if (o.offered > 0 and o.offered <= MAX_K) ema(&self.copy_cost_ms[o.offered], o.round_ms);
                self.copy_hits = FAST_DECAY * self.copy_hits + hits;
                self.copy_trials = FAST_DECAY * self.copy_trials + trials;
                self.drafter_lag += o.emitted;
            },
            .model => {
                if (o.offered > 0 and o.offered <= MAX_K and self.drafter_lag <= 1) {
                    if (self.budgeted and !o.shared) {
                        const ctx = std.math.log2_int(usize, @max(1, o.context));
                        const rows: u8 = @intCast(o.offered + 1);
                        self.ahead_ms.observe(self.rounds, .{ .ctx = ctx, .rows = rows, .other = resumed }, @intFromBool(o.lookahead), o.round_ms);
                        self.resume_ms.observe(self.rounds, .{ .ctx = ctx, .rows = rows, .other = o.lookahead }, @intFromBool(resumed), o.round_ms);
                    }
                    // The budget charges a look-ahead and credits its hit by themselves, so a
                    // depth's price holds neither.
                    const price: ?f32 = if (!self.budgeted)
                        o.round_ms
                    else if (o.lookahead)
                        null
                    else if (!resumed)
                        o.round_ms
                    else if (self.resume_ms.get()) |ms| o.round_ms - @min(ms, 0) else null;
                    if (price) |ms| {
                        ema(&self.cost_ms[o.offered], ms);
                        self.priced_round[o.offered] = self.rounds;
                    }
                }
                self.drafter_lag = 0;
                if (o.offered > 0) {
                    self.req_hits = FAST_DECAY * self.req_hits + hits;
                    self.req_trials = FAST_DECAY * self.req_trials + trials;
                    self.acc_hits = POOL_DECAY * self.acc_hits + hits;
                    self.acc_trials = POOL_DECAY * self.acc_trials + trials;
                }
                if (self.pending_probe and self.probe_left > 0) {
                    self.probe_left -= 1;
                    self.probe_hits += m;
                    if (self.probe_left == 0) {
                        self.probe_interval = if (self.probe_hits == 0) @min(PROBE_MAX, self.probe_interval * 2) else PROBE_MIN;
                        // The probe's verdict decides the next round, not the depth it probed at.
                        self.cur_k = 0;
                    }
                }
            },
        }
    }

    fn ema(slot: *f32, v: f32) void {
        slot.* = if (slot.* <= 0) v else slot.* + (if (v < slot.*) COST_EMA_DOWN else COST_EMA_UP) * (v - slot.*);
    }

    pub fn state(self: *const AdaptiveK) State {
        return .{
            .kind = STATE_KIND,
            .version = 1,
            .rounds = self.rounds,
            .acc_hits = self.acc_hits,
            .acc_trials = self.acc_trials,
            .cost_ms = self.cost_ms,
            .copy_cost_ms = self.copy_cost_ms,
        };
    }

    /// A state this build cannot trust (other kind, version, impossible values) is refused whole.
    pub fn fromState(s: State) ?AdaptiveK {
        if (!std.mem.eql(u8, s.kind, STATE_KIND) or s.version != 1) return null;
        if (!std.math.isFinite(s.acc_hits) or !std.math.isFinite(s.acc_trials) or
            s.acc_hits < 0 or s.acc_trials < s.acc_hits) return null;
        for (s.cost_ms, s.copy_cost_ms) |c, cc| {
            if (!std.math.isFinite(c) or !std.math.isFinite(cc) or c < 0 or cc < 0) return null;
        }
        return .{
            .rounds = s.rounds,
            .acc_hits = s.acc_hits,
            .acc_trials = s.acc_trials,
            .cost_ms = s.cost_ms,
            .copy_cost_ms = s.copy_cost_ms,
        };
    }
};

test "depth yields preserve the exact original f32 power formula at every supported depth" {
    const boundary = [_]f32{ 0, 0x1p-10, 0x1p-9, 0x1.000002p-9, 0.249, 0.5, 0.9, MAX_ALPHA, 0.9999, 1 };
    for (boundary) |a| {
        const curve = DepthYield.init(a);
        for (0..MAX_K + 1) |k| {
            try std.testing.expectEqual(@as(u32, @bitCast(AdaptiveK.expectedTokens(a, k))), @as(u32, @bitCast(curve.tokens(k))));
        }
    }

    var rng = std.Random.DefaultPrng.init(388);
    const rnd = rng.random();
    for (0..12_000) |i| {
        // Include representable values on every exponent between the lower
        // fast-path bound and one, not just uniformly distributed alphas.
        const bits = 0x3b000000 + rnd.uintLessThan(u32, 0x3f800000 - 0x3b000000);
        const a: f32 = if (i % 2 == 0) @bitCast(bits) else rnd.float(f32);
        const curve = DepthYield.init(a);
        for (0..MAX_K + 1) |k| {
            try std.testing.expectEqual(@as(u32, @bitCast(AdaptiveK.expectedTokens(a, k))), @as(u32, @bitCast(curve.tokens(k))));
        }
    }
}

// The RTX 5060 Ti pair (Qwen3-4B Q4_K_M target, Qwen3-0.6B draft) as measured on the
// calibration panel: a 7.3 ms single-row step against a 20.9 ms three-draft round, so
// speculation pays there only above ~0.8 acceptance.
fn calibrated() AdaptiveK {
    var ak = AdaptiveK{};
    ak.cost_ms[0] = 7.3;
    ak.cost_ms[1] = 14.3;
    ak.cost_ms[2] = 20.3;
    ak.cost_ms[3] = 20.9;
    ak.acc_hits = 210;
    ak.acc_trials = 250;
    return ak;
}

/// What rounds really cost on that pair, whatever the policy believes.
const REAL_MS = [_]f32{ 7.3, 14.3, 20.3, 20.9 };

/// Run `rounds` decisions, accepting min(pattern[i], k) drafts in round i.
fn run(ak: *AdaptiveK, rounds: usize, pattern: []const usize) [MAX_K + 1]u32 {
    var hist: [MAX_K + 1]u32 = @splat(0);
    for (0..rounds) |i| {
        const c = ak.decide(.{ .max_k = 3, .base_k = 3 });
        hist[c.k] += 1;
        const m = @min(pattern[i % pattern.len], c.k);
        ak.observe(.{ .route = c.route, .offered = c.k, .matched = m, .emitted = m + 1, .round_ms = REAL_MS[c.k] });
    }
    return hist;
}

test "without a look-ahead the draft budget decides exactly as the measured rate does" {
    // Same rounds through both; costs jump at K=4, and one arm is contended throughout.
    const real = [_]f32{ 7.3, 9, 13, 14, 25, 27, 29, 31, 45, 47, 49, 51, 70 };
    for ([_]Budget{ .{ .lookahead = false }, .{ .lookahead = true, .concurrency = 2 } }) |b| {
        var prng = std.Random.DefaultPrng.init(9);
        var ak = [2]AdaptiveK{ .{}, .{} };
        for (0..12) |req| {
            for (&ak) |*x| x.beginRequest();
            const p = 0.3 + 0.06 * @as(f32, @floatFromInt(req));
            for (0..200) |_| {
                const c = ak[0].decide(.{ .max_k = 12, .base_k = 4, .mono_fallback_ms = 7.3 });
                const d = ak[1].decide(.{ .max_k = 12, .base_k = 4, .mono_fallback_ms = 7.3, .budget = b });
                try std.testing.expectEqual(c, d);
                var m: usize = 0;
                while (m < c.k and prng.random().float(f32) < p) m += 1;
                for (&ak) |*x| x.observe(.{ .route = c.route, .offered = c.k, .matched = m, .emitted = m + 1, .round_ms = real[c.k] });
            }
        }
    }
}

test "the look-ahead stops when drafting ahead turns out to cost more than it saves" {
    // Every draft is accepted, so a look-ahead always hits and saves 6 ms. It is free at first,
    // then each one adds 30 ms to its round.
    var ak = AdaptiveK{ .acc_hits = 240, .acc_trials = 250 };
    const real = [_]f32{ 7.3, 15, 17, 18, 20 };
    for (real, 0..) |ms, k| ak.cost_ms[k] = ms;
    for ([_]f32{ 0, 30 }, 0..) |extra, phase| {
        ak.beginRequest();
        var ahead: u32 = 0;
        var resumed = false;
        for (0..256) |i| {
            const c = ak.decide(.{ .max_k = 4, .base_k = 4, .budget = .{ .lookahead = true } });
            const ms = real[c.k] + (if (c.lookahead) extra else 0) - @as(f32, if (resumed) 6 else 0);
            ak.observe(.{ .route = c.route, .offered = c.k, .matched = c.k, .emitted = c.k + 1, .round_ms = ms, .lookahead = c.lookahead, .lookahead_hit = c.lookahead, .context = 1000 });
            resumed = c.lookahead;
            if (i < 128) continue;
            if (c.lookahead) ahead += 1;
            try std.testing.expectApproxEqAbs(@as(f32, 20), ak.cost_ms[4], 1); // priced without the look-ahead
        }
        // What is left of the losing choice is the one round in 32 that re-prices it.
        try std.testing.expectEqual(@as(u32, if (phase == 0) 124 else 4), ahead);
    }
}

test "a look-ahead is worth the time it saves only as often as it hits" {
    // Two drafts at 0.8 each are both accepted 0.64 of the time, and the look-ahead has to guess
    // the target's own token after them as well: it is usable 0.512 of the time. A hit saves
    // 6 ms, so the look-ahead is worth 3.07 ms a round, not 3.84.
    for ([_]f32{ 2.8, 3.4 }, [_]bool{ true, false }) |adds_ms, pays| {
        var ak = AdaptiveK{};
        for ([_]f32{ 7.3, 9, 10 }, 0..) |ms, k| ak.cost_ms[k] = ms;
        ak.ahead_ms = .{ .ms = adds_ms, .pairs = draft_budget.Marginal.WARMUP };
        ak.resume_ms = .{ .ms = -6, .pairs = draft_budget.Marginal.WARMUP };
        const depth = ak.bestDepth(DepthYield.init(0.8), 2);
        const c = ak.planned(0.8, depth.k, depth.rate, 2, .{ .lookahead = true });
        try std.testing.expectEqual(@as(u8, 2), c.k);
        try std.testing.expectEqual(pays, c.lookahead);
    }
}

/// A box whose round costs do not grow smoothly with depth: steps, plateaus and dips.
fn randomBox(rnd: std.Random) [MAX_K + 1]f32 {
    var real: [MAX_K + 1]f32 = undefined;
    real[0] = 4 + 8 * rnd.float(f32);
    for (1..MAX_K + 1) |k| real[k] = @max(real[0], real[k - 1] + 8 * (rnd.float(f32) - 0.25));
    return real;
}

test "on any box, without a look-ahead the draft budget decides exactly as the measured rate does" {
    var decisions: usize = 0;
    for (0..200) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const real = randomBox(rnd);
        const max_k: u8 = 1 + rnd.uintLessThan(u8, MAX_K);
        const base_k = rnd.uintLessThan(u8, max_k + 1);
        const b: Budget = if (seed % 2 == 0) .{ .lookahead = false } else .{ .lookahead = true, .concurrency = 2 + rnd.uintLessThan(u32, 3) };
        var ak = [2]AdaptiveK{ .{}, .{} };
        for (0..8) |_| {
            for (&ak) |*x| x.beginRequest();
            const p = rnd.float(f32);
            var rem = 20 + rnd.uintLessThan(usize, 300);
            while (rem > 0) {
                const in = Input{ .max_k = max_k, .base_k = base_k, .mono_fallback_ms = real[0], .max_drafts = rem - 1 };
                var budgeted = in;
                budgeted.budget = b;
                const c = ak[0].decide(in);
                try std.testing.expectEqual(c, ak[1].decide(budgeted));
                if (c.route == .model and !c.probe) decisions += 1;
                const k = @min(c.k, rem - 1);
                var m: usize = 0;
                while (m < k and rnd.float(f32) < p) m += 1;
                const ms = real[k] * (0.97 + 0.06 * rnd.float(f32));
                for (&ak) |*x| x.observe(.{ .route = c.route, .offered = k, .matched = m, .emitted = m + 1, .round_ms = ms, .context = rem });
                rem -= m + 1;
            }
        }
        try std.testing.expectEqual(ak[0].cost_ms, ak[1].cost_ms);
    }
    // Not vacuous: most of these were speculative depth choices.
    try std.testing.expect(decisions > 50_000);
}

test "under a budget every choice is one the driver can run, whatever the rounds report" {
    const inf = std.math.inf(f32);
    const odd_ms = [_]f32{ std.math.nan(f32), inf, -inf, -1, 0, 1e-30, 1e30 };
    for (0..200) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const real = randomBox(rnd);
        const max_k: u8 = rnd.uintLessThan(u8, MAX_K + 4); // past MAX_K too
        const base_k = rnd.uintLessThan(u8, MAX_K + 4);
        const lim = @min(max_k, MAX_K);
        var ak = AdaptiveK{};
        for (0..6) |_| {
            ak.beginRequest();
            const p = rnd.float(f32);
            var resumed = false;
            for (0..300) |_| {
                const b: ?Budget = if (rnd.uintLessThan(u8, 16) == 0) null else .{ .lookahead = rnd.uintLessThan(u8, 8) != 0, .concurrency = rnd.uintLessThan(u32, 3) };
                const c = ak.decide(.{ .max_k = max_k, .base_k = base_k, .mono_fallback_ms = real[0], .budget = b });
                try std.testing.expect(c.k <= lim);
                try std.testing.expect(c.k > 0 or c.route == .mono);
                if (c.lookahead) {
                    // Only a priced model round drafts ahead, and only alone on a drafter of its own.
                    try std.testing.expect(c.route == .model and !c.probe and ak.cost_ms[c.k] > 0);
                    try std.testing.expect(b.?.lookahead and b.?.concurrency <= 1);
                }
                var m: usize = 0;
                while (m < c.k and rnd.float(f32) < p) m += 1;
                const hit = c.lookahead and m == c.k and rnd.float(f32) < p;
                var ms = real[c.k] + @as(f32, if (c.lookahead) 2 else 0) - @as(f32, if (resumed) 3 else 0);
                var o = Outcome{ .route = c.route, .offered = c.k, .matched = m, .emitted = m + 1, .round_ms = ms, .lookahead = c.lookahead, .lookahead_hit = hit, .context = rnd.uintLessThan(usize, 9000), .shared = rnd.uintLessThan(u8, 10) == 0 };
                // One round in eight reports something no round should.
                switch (rnd.uintLessThan(u8, 40)) {
                    0 => ms = odd_ms[rnd.uintLessThan(usize, odd_ms.len)],
                    1 => o.matched = c.k + 5,
                    2 => o.emitted = 0,
                    3 => o.offered = MAX_K + 9,
                    4 => o.context = std.math.maxInt(usize),
                    else => {},
                }
                o.round_ms = ms;
                ak.observe(o);
                resumed = hit;
                for (ak.cost_ms) |cost| try std.testing.expect(std.math.isFinite(cost) and cost >= 0);
                try std.testing.expect(std.math.isFinite(ak.ahead_ms.ms) and std.math.isFinite(ak.resume_ms.ms));
                const a = ak.alpha();
                try std.testing.expect(a >= 0 and a <= MAX_ALPHA);
            }
        }
        // What it learned is still a state the next start accepts.
        try std.testing.expect(AdaptiveK.fromState(ak.state()) != null);
    }
}

test "a round that stalls now and then leaves the look-ahead on where it pays and off where it costs" {
    // Every draft is accepted, so a look-ahead always hits and saves 6 ms. It is free on the
    // first box and adds 30 ms to its round on the second. One round in 50 loses a quarter of
    // a second to something else.
    const real = [_]f32{ 7.3, 15, 17, 18, 20 };
    for ([_]f32{ 0, 30 }) |extra| for (0..3) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        var ak = AdaptiveK{ .acc_hits = 240, .acc_trials = 250 };
        for (real, 0..) |ms, k| ak.cost_ms[k] = ms;
        var ahead: f32 = 0;
        var rounds: f32 = 0;
        for (0..16) |_| {
            ak.beginRequest();
            var resumed = false;
            for (0..256) |_| {
                const c = ak.decide(.{ .max_k = 4, .base_k = 4, .budget = .{ .lookahead = true } });
                const stall: f32 = if (rnd.uintLessThan(u32, 50) == 0) 250 else 0;
                const ms = real[c.k] + (if (c.lookahead) extra else 0) - @as(f32, if (resumed) 6 else 0) + stall;
                ak.observe(.{ .route = c.route, .offered = c.k, .matched = c.k, .emitted = c.k + 1, .round_ms = ms, .lookahead = c.lookahead, .lookahead_hit = c.lookahead, .context = 1000 });
                resumed = c.lookahead;
                if (c.lookahead) ahead += 1;
                rounds += 1;
            }
        }
        // What is left of the losing choice is the round in 32 that re-prices it, and a few more.
        if (extra == 0) try std.testing.expect(ahead / rounds > 0.9) else try std.testing.expect(ahead / rounds < 0.1);
    };
}

test "a price too small to be a round's is run and re-priced, not left as a model round without drafts" {
    // The state file takes any finite price that is not negative. At this one the rate is
    // infinite, and that rules every width out of the budget.
    var cost: [MAX_K + 1]f32 = @splat(0);
    cost[0] = 7.3;
    cost[1] = 14;
    cost[2] = 1e-44;
    cost[3] = 21;
    const real = [_]f32{ 7.3, 14, 16, 21 };
    for ([_]?Budget{ null, .{ .lookahead = false }, .{ .lookahead = true } }) |budget| {
        var ak = AdaptiveK.fromState(.{ .kind = STATE_KIND, .version = 1, .rounds = 10, .acc_hits = 210, .acc_trials = 250, .cost_ms = cost, .copy_cost_ms = @splat(0) }).?;
        ak.beginRequest();
        var speculative: u32 = 0;
        for (0..400) |_| {
            const c = ak.decide(.{ .max_k = 3, .base_k = 3, .budget = budget });
            try std.testing.expect(c.k > 0 or c.route == .mono);
            if (c.k > 0) speculative += 1;
            ak.observe(.{ .route = c.route, .offered = c.k, .matched = c.k, .emitted = c.k + 1, .round_ms = real[c.k], .lookahead = c.lookahead, .lookahead_hit = c.lookahead });
        }
        try std.testing.expectEqual(@as(u32, 400), speculative);
        try std.testing.expectApproxEqAbs(@as(f32, 16), ak.cost_ms[2], 0.5);
    }
}

test "expected tokens: geometric acceptance, capped at a full batch" {
    try std.testing.expectApproxEqAbs(@as(f32, 1), AdaptiveK.expectedTokens(0, 3), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.75), AdaptiveK.expectedTokens(0.5, 2), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4), AdaptiveK.expectedTokens(1, 3), 1e-6);
}

test "a cold box runs the configured depth until both costs are measured" {
    var ak = AdaptiveK{};
    ak.beginRequest();
    const c = ak.decide(.{ .max_k = 3, .base_k = 3 });
    try std.testing.expectEqual(@as(u8, 3), c.k);
    try std.testing.expectEqual(Route.model, c.route);
}

test "rejected drafts park the request on K=0 within a few rounds and probes back off" {
    var ak = calibrated();
    ak.beginRequest();
    const hist = run(&ak, 256, &.{0});
    // Static K=3 would run 256 losing rounds; the policy parks and probes 16, 32, 64, 128 steps apart.
    try std.testing.expect(hist[0] >= 240);
    try std.testing.expectEqual(PROBE_MAX, ak.probe_interval);
}

test "an accepting request keeps the full batch" {
    var ak = calibrated();
    ak.beginRequest();
    const hist = run(&ak, 64, &.{3});
    try std.testing.expectEqual(@as(u32, 64), hist[3]);
}

test "short runs of rejections do not park a request that speculation pays for" {
    // 3.25 tokens a round on average: above the 2.86 a three-draft round needs here.
    var ak = calibrated();
    ak.beginRequest();
    const hist = run(&ak, 64, &.{ 3, 3, 1, 3, 0, 3, 0, 0, 3, 3, 2, 3, 3, 3, 1, 3 });
    try std.testing.expectEqual(@as(u32, 0), hist[0]);
}

test "a parked request resumes speculation when a probe finds acceptance again" {
    var ak = calibrated();
    ak.beginRequest();
    _ = run(&ak, 40, &.{0});
    try std.testing.expectEqual(@as(u8, 0), ak.cur_k);
    const hist = run(&ak, 80, &.{3});
    try std.testing.expect(hist[3] >= 60);
}

test "a round cost learned under a passing load spike cannot keep a productive request parked" {
    // The restarted door loaded a 34 ms three-draft round; the card now does it in 20.9 ms.
    var ak = calibrated();
    ak.cost_ms[3] = 34;
    ak.cost_ms[2] = 30;
    ak.cost_ms[1] = 25;
    ak.beginRequest();
    const hist = run(&ak, 192, &.{3});
    try std.testing.expect(ak.cost_ms[3] < 24);
    try std.testing.expect(hist[3] >= 150);
}

test "uncapped, a cold box prices outward from the configured depth and the cheapest productive one wins" {
    // A four-row VERIFY: four or more drafts run the target in chunks, so cost jumps at K=4.
    const real = [_]f32{ 7.3, 14.3, 20.3, 20.9, 32, 35, 38, 41, 52, 55, 58, 61, 72 };
    const pattern = [_]usize{ 3, 3, 1, 3, 0, 3, 2, 3 };
    var ak = AdaptiveK{};
    var hist: [MAX_K + 1]u32 = @splat(0);
    for (0..4) |_| {
        ak.beginRequest();
        for (0..64) |i| {
            const c = ak.decide(.{ .max_k = 12, .base_k = 4, .mono_fallback_ms = 7.3 });
            hist[c.k] += 1;
            const m = @min(pattern[i % pattern.len], c.k);
            ak.observe(.{ .route = c.route, .offered = c.k, .matched = m, .emitted = m + 1, .round_ms = real[c.k] });
        }
    }
    var far: u32 = 0;
    for (hist[6..]) |n| far += n;
    try std.testing.expect(far <= 2);
    try std.testing.expect(hist[3] >= 200);
}

test "a cold box serving 16-token replies stays within 15% of static K=3" {
    // `splice serve` admits the door on a few short samples from a cold state.
    const real = [_]f32{ 7.3, 14.3, 20.3, 20.9, 32, 35, 38, 41, 52, 55, 58, 61, 72 };
    const pattern = [_]usize{ 3, 3, 1, 3, 0, 3, 2, 3 };
    var ms = [2]f32{ 0, 0 };
    var toks = [2]f32{ 0, 0 };
    for (0..2) |arm| {
        var ak = AdaptiveK{};
        var i: usize = 0;
        for (0..3) |_| {
            ak.beginRequest();
            var rem: usize = 16;
            while (rem > 0) : (i += 1) {
                const want: u8 = if (arm == 0) ak.decide(.{ .max_k = 12, .base_k = 3, .mono_fallback_ms = 7.3, .max_drafts = rem - 1 }).k else 3;
                const k = @min(want, rem - 1);
                const m = @min(pattern[i % pattern.len], k);
                const emitted = @min(m + 1, rem);
                if (arm == 0) ak.observe(.{ .route = if (k == 0) .mono else .model, .offered = k, .matched = m, .emitted = emitted, .round_ms = real[k] });
                ms[arm] += real[k];
                toks[arm] += @floatFromInt(emitted);
                rem -= emitted;
            }
        }
    }
    try std.testing.expect(ms[0] / toks[0] <= 1.15 * ms[1] / toks[1]);
}

test "a depth priced during a slowdown is re-priced and wins again" {
    // Depth 2 really costs 16 ms but was saved at 60 ms; every round accepts two drafts.
    const real = [_]f32{ 7.3, 14.3, 16, 20.9 };
    var ak = calibrated();
    ak.cost_ms = .{ 7.3, 14.3, 60, 40, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var late_k2: usize = 0;
    for (0..20) |req| {
        ak.beginRequest();
        for (0..192) |_| {
            const c = ak.decide(.{ .max_k = 3, .base_k = 3 });
            const m = @min(2, c.k);
            ak.observe(.{ .route = c.route, .offered = c.k, .matched = m, .emitted = m + 1, .round_ms = real[c.k] });
            if (req >= 15 and c.k == 2) late_k2 += 1;
        }
    }
    try std.testing.expect(ak.cost_ms[2] < 20);
    try std.testing.expect(late_k2 * 5 >= 4 * 5 * 192);
}

test "short replies never leave a cold box drafting depths it cannot price" {
    // Eight-token replies, every draft rejected, no depth cap: the policy must still park.
    var ak = AdaptiveK{};
    var spec_late: usize = 0;
    var rounds_late: usize = 0;
    for (0..50) |req| {
        ak.beginRequest();
        var rem: usize = 8;
        while (rem > 0) : (rem -= 1) {
            const c = ak.decide(.{ .max_k = 12, .base_k = 4, .mono_fallback_ms = 7.3, .max_drafts = rem - 1 });
            const k = @min(c.k, rem - 1);
            ak.observe(.{ .route = if (k == 0) .mono else c.route, .offered = k, .matched = 0, .emitted = 1, .round_ms = if (k == 0) 7.3 else 12 + 3 * @as(f32, @floatFromInt(k)) });
            if (req >= 25) {
                rounds_late += 1;
                if (k > 0) spec_late += 1;
            }
        }
    }
    try std.testing.expect(spec_late * 5 <= rounds_late);
}

test "a prompt continuation is drafted as deep as its own acceptance pays, whatever the drafter does" {
    var ak = calibrated();
    ak.beginRequest();
    var depth_hist: [MAX_K + 1]u32 = @splat(0);
    for (0..48) |_| {
        const c = ak.decide(.{ .max_k = 3, .base_k = 3, .copy_len = 8 });
        if (c.route == .copy) depth_hist[c.k] += 1;
        // The copied text is accepted whole; the drafter would have missed every token.
        const m: usize = if (c.route == .copy) c.k else 0;
        const ms: f32 = if (c.route == .copy) 9.2 else REAL_MS[c.k];
        ak.observe(.{ .route = c.route, .offered = c.k, .matched = m, .emitted = m + 1, .round_ms = ms });
    }
    try std.testing.expect(depth_hist[3] >= 40);
}

test "a one-token continuation is priced at one token, so a better drafter keeps the round" {
    // Copying the one token costs 12 ms for 2 tokens; the drafter's 20.9 ms round yields 4.
    var ak = calibrated();
    ak.beginRequest();
    var copied: usize = 0;
    for (0..64) |_| {
        const c = ak.decide(.{ .max_k = 3, .base_k = 3, .copy_len = 1 });
        const k = if (c.route == .copy) @min(c.k, 1) else c.k;
        if (c.route == .copy) copied += 1;
        const ms: f32 = if (c.route == .copy) 12 else REAL_MS[c.k];
        ak.observe(.{ .route = c.route, .offered = k, .matched = k, .emitted = k + 1, .round_ms = ms });
    }
    try std.testing.expect(copied <= 4);
}

test "a round after a drafter catch-up does not price its depth" {
    var ak = calibrated();
    ak.beginRequest();
    ak.observe(.{ .route = .mono, .offered = 0, .matched = 0, .emitted = 1, .round_ms = 7.3 });
    ak.observe(.{ .route = .mono, .offered = 0, .matched = 0, .emitted = 1, .round_ms = 7.3 });
    ak.observe(.{ .route = .model, .offered = 3, .matched = 3, .emitted = 4, .round_ms = 90 });
    try std.testing.expectApproxEqAbs(@as(f32, 20.9), ak.cost_ms[3], 1e-4);
    ak.observe(.{ .route = .model, .offered = 3, .matched = 3, .emitted = 4, .round_ms = 25.9 });
    try std.testing.expectApproxEqAbs(@as(f32, 21.9), ak.cost_ms[3], 1e-4);
    ak.observe(.{ .route = .model, .offered = 3, .matched = 3, .emitted = 4, .round_ms = 19.9 });
    try std.testing.expectApproxEqAbs(@as(f32, 20.9), ak.cost_ms[3], 1e-4);
}

test "state round-trips, and a state of another kind or with impossible values is refused" {
    const ak = calibrated();
    const back = AdaptiveK.fromState(ak.state()).?;
    try std.testing.expectEqualSlices(f32, &ak.cost_ms, &back.cost_ms);
    try std.testing.expectEqual(ak.acc_trials, back.acc_trials);
    var s = ak.state();
    s.kind = "online";
    try std.testing.expect(AdaptiveK.fromState(s) == null);
    s = ak.state();
    s.acc_hits = 251; // more hits than trials
    try std.testing.expect(AdaptiveK.fromState(s) == null);
    s = ak.state();
    s.cost_ms[2] = std.math.nan(f32);
    try std.testing.expect(AdaptiveK.fromState(s) == null);
    s = ak.state();
    s.version = 2;
    try std.testing.expect(AdaptiveK.fromState(s) == null);
}
