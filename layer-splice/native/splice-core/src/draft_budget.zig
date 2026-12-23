// draft_budget.zig — FuseSpec's adaptive draft budget (arXiv:2612.37709, Eq. 9 and 21-24).
//
// A round verifies the first r rows of a proposal while up to M next-round drafts are
// prepared, each continuing from a guessed prefix length. Row 1 is the target's own token, so
// its acceptance is certain. solve() picks r and the prefixes together (Eq. 9):
//
//     maximize  E[k*] + Pr(k* in K) - gamma * |K| - row_cost(r)
//
//     S_1 = 1, S_k = v_2 * ... * v_k                          (Eq. 21, survival)
//     E[k*] = S_1 + ... + S_r                                 (Eq. 22, progress)
//     Pr(k* in K) = S_r + sum over the shorter prefixes k of S_k - S_(k+1)   (Eq. 23)
//     D_m(t) = max(D_m(t-1), D_(m-1)(t-1) + S_t - S_(t+1))    (Eq. 24)
//
// The longest prefix is always r. The search takes O(rows * M) time and memory.
//
// Two terms are not in the paper; their defaults give Eq. 9 exactly. `row_cost`: a GB200
// verifies 16 rows for about the price of one, a consumer card pays about half a plain step
// per row (docs/moe-verify-cost-model.md), so the caller charges each width what it measured.
// `hit_value`: Eq. 9 counts a usable next-round draft as one token, and an engine that can
// measure the drafting time it saves passes that instead.
//
// The budget only sizes proposals. The target still decides every emitted token.
const std = @import("std");

pub const MAX_ROWS: usize = 16;
pub const MAX_BRANCHES: usize = 5;

pub const Problem = struct {
    /// v_2..v_B: chance that each draft is accepted when all before it are. B is accept.len + 1.
    accept: []const f32,
    /// Tokens forgone by verifying r rows, at index r - 1. Infinity rules a width out.
    row_cost: []const f32 = &.{},
    /// Tokens forgone per next-round draft.
    gamma: f32,
    /// Tokens gained when the round ends at a prefix that has a draft ready.
    hit_value: f32 = 1,
    /// Next-round drafts the engine always prepares: 1 in a fused pass, 0 for a separate drafter.
    min_branches: usize = 1,
    max_branches: usize = MAX_BRANCHES,
    /// Requests sharing the engine.
    concurrency: u32 = 1,
};

pub const Plan = struct {
    /// Rows to verify, the target's own token included.
    rows: u8 = 1,
    branches: u8 = 0,
    /// Prefix length each next-round draft continues from, ascending; the last equals `rows`.
    prefixes: [MAX_BRANCHES]u8 = @splat(0),
    score: f32 = -std.math.inf(f32),
};

/// Best plan; ties go to fewer drafts, then fewer rows. When every width is ruled out the plan
/// is one row and no drafts.
pub fn solve(p: Problem) Plan {
    std.debug.assert(p.min_branches <= MAX_BRANCHES);
    const b = @min(p.accept.len + 1, MAX_ROWS);
    // Extra drafts pay out of idle compute. A second request uses that compute, so the engine's
    // minimum is a hard limit there, whatever latency was measured alone.
    const max_m = if (p.concurrency > 1) p.min_branches else @min(p.max_branches, MAX_BRANCHES);

    var s: [MAX_ROWS + 1]f32 = undefined; // 1-based, as in the paper
    s[1] = 1;
    for (2..b + 1) |k| s[k] = s[k - 1] * std.math.clamp(p.accept[k - 2], 0, 1);

    // d[m][t]: most coverage from exactly m prefixes in 1..t.
    var d: [MAX_BRANCHES][MAX_ROWS]f32 = @splat(@splat(-std.math.inf(f32)));
    var took: [MAX_BRANCHES][MAX_ROWS]bool = @splat(@splat(false));
    d[0] = @splat(0);
    for (1..@max(max_m, 1)) |m| {
        for (1..b) |t| {
            const pick = d[m - 1][t - 1] + s[t] - s[t + 1];
            took[m][t] = pick > d[m][t - 1];
            d[m][t] = @max(d[m][t - 1], pick);
        }
    }

    var best = Plan{};
    for (p.min_branches..max_m + 1) |m| {
        var progress: f32 = 1;
        for (2..b + 1) |r| {
            progress += s[r];
            if (m > r) continue;
            const coverage = if (m == 0) 0 else s[r] + d[m - 1][r - 1];
            const cost = if (r <= p.row_cost.len) p.row_cost[r - 1] else 0;
            const score = progress + p.hit_value * coverage - p.gamma * @as(f32, @floatFromInt(m)) - cost;
            if (score > best.score) best = .{ .rows = @intCast(r), .branches = @intCast(m), .score = score };
        }
    }
    if (best.branches > 0) {
        var m: usize = best.branches - 1;
        var t: usize = best.rows - 1;
        best.prefixes[m] = best.rows;
        while (m > 0) : (t -= 1) {
            if (took[m][t]) {
                m -= 1;
                best.prefixes[m] = @intCast(t);
            }
        }
    }
    return best;
}

/// What one more unit of something adds to a round's wall time, learned online from pairs of
/// comparable rounds that differ only in it: next-round drafts prepared, for the paper's
/// latency penalty.
///
/// The paper resets this per request. Here it outlives the request: the cost belongs to the
/// machine, and a short reply ends before four pairs exist.
pub const Marginal = struct {
    /// Rounds are comparable when all of these match.
    pub const Key = struct {
        /// log2 of the context length.
        ctx: u8,
        rows: u8,
        /// Anything else that changes a round's cost.
        other: bool,
    };
    const Sample = struct { round: u64, key: Key, units: u8, ms: f32 };

    pub const WINDOW: usize = 32;
    pub const WARMUP: u32 = 4;
    pub const WEIGHT: f32 = 1.0 / 8.0;

    ring: [WINDOW]?Sample = @splat(null),
    next: usize = 0,
    /// Mean of the first four pairs, then a moving average.
    ms: f32 = 0,
    pairs: u32 = 0,

    pub fn observe(self: *Marginal, round: u64, key: Key, units: u8, ms: f32) void {
        if (!std.math.isFinite(ms) or ms <= 0) return;
        // Pair with the latest comparable round: the machine has drifted least since.
        for (1..WINDOW + 1) |back| {
            const o = self.ring[(self.next + WINDOW - back) % WINDOW] orelse break;
            if (round - o.round > WINDOW) break;
            if (o.units == units or !std.meta.eql(o.key, key)) continue;
            const marginal = (ms - o.ms) / (@as(f32, @floatFromInt(units)) - @as(f32, @floatFromInt(o.units)));
            self.pairs +|= 1;
            const weight = if (self.pairs <= WARMUP) 1 / @as(f32, @floatFromInt(self.pairs)) else WEIGHT;
            self.ms += weight * (marginal - self.ms);
            break;
        }
        self.ring[self.next] = .{ .round = round, .key = key, .units = units, .ms = ms };
        self.next = (self.next + 1) % WINDOW;
    }

    /// Null until four pairs have been seen.
    pub fn get(self: *const Marginal) ?f32 {
        return if (self.pairs >= WARMUP) self.ms else null;
    }
};

/// The paper's latency penalty until one is measured, in tokens per draft.
pub const DEFAULT_GAMMA: f32 = 0.12;

/// Eq. 9 for one set of prefixes, written straight from Eq. 21-23 with no recurrence.
fn scoreOf(p: Problem, rows: usize, prefixes: []const u8) f32 {
    var survival: [MAX_ROWS + 1]f32 = undefined;
    survival[0] = 1;
    for (1..p.accept.len + 1) |i| survival[i] = survival[i - 1] * p.accept[i - 1];
    var score: f32 = -p.gamma * @as(f32, @floatFromInt(prefixes.len));
    for (survival[0..rows]) |x| score += x;
    for (prefixes) |k| score += p.hit_value * if (k == rows) survival[k - 1] else survival[k - 1] - survival[k];
    if (rows <= p.row_cost.len) score -= p.row_cost[rows - 1];
    return score;
}

/// Best score over every allowed width and every set of prefixes that ends at it.
fn bruteForce(p: Problem) f32 {
    var best = -std.math.inf(f32);
    for (2..p.accept.len + 2) |rows| {
        for (0..@as(usize, 1) << @intCast(rows)) |set| {
            var prefixes: [MAX_ROWS]u8 = undefined;
            var n: usize = 0;
            for (0..rows) |i| if (set >> @intCast(i) & 1 == 1) {
                prefixes[n] = @intCast(i + 1);
                n += 1;
            };
            if (n < p.min_branches or n > p.max_branches) continue;
            if (n > 0 and prefixes[n - 1] != rows) continue;
            best = @max(best, scoreOf(p, rows, prefixes[0..n]));
        }
    }
    return best;
}

test "solve finds the best of all feasible plans, and its prefixes earn the score it reports" {
    var prng = std.Random.DefaultPrng.init(0x37709);
    const rnd = prng.random();
    for (0..600) |i| {
        var accept: [8]f32 = undefined;
        var row_cost: [9]f32 = undefined;
        for (&accept) |*v| v.* = rnd.float(f32);
        for (&row_cost) |*c| c.* = 2 * rnd.float(f32);
        const p = Problem{
            .accept = accept[0 .. 1 + i % 8],
            .row_cost = if (i % 3 == 0) &.{} else row_cost[0 .. 2 + i % 8],
            .gamma = 0.4 * rnd.float(f32),
            .hit_value = if (i % 5 == 0) 1 else 3 * rnd.float(f32),
            .min_branches = i % 2,
            .max_branches = 1 + i % MAX_BRANCHES,
        };
        const plan = solve(p);
        const picked = plan.prefixes[0..plan.branches];
        try std.testing.expectApproxEqAbs(bruteForce(p), plan.score, 1e-4);
        try std.testing.expectApproxEqAbs(plan.score, scoreOf(p, plan.rows, picked), 1e-4);
        for (picked, 0..) |k, j| try std.testing.expect(k >= 1 and (j == 0 or k > picked[j - 1]));
        if (plan.branches > 0) try std.testing.expectEqual(plan.rows, picked[picked.len - 1]);
    }
}

test "drafts go where acceptance is likely to stop, and a dearer draft buys fewer of them" {
    // Survival 1, .9, .27, .243: the proposal probably ends after row 2.
    const accept = [_]f32{ 0.9, 0.3, 0.9 };
    const cheap = solve(.{ .accept = &accept, .gamma = 0.12 });
    try std.testing.expectEqualSlices(u8, &.{ 2, 4 }, cheap.prefixes[0..cheap.branches]);
    const dear = solve(.{ .accept = &accept, .gamma = 0.7 });
    try std.testing.expectEqual(@as(u8, 1), dear.branches);
}

test "a shared engine gets its minimum number of drafts, however cheap they measured alone" {
    const accept = [_]f32{ 0.9, 0.5, 0.9, 0.5 };
    var p = Problem{ .accept = &accept, .gamma = 0 };
    try std.testing.expect(solve(p).branches > 1);
    p.concurrency = 2;
    try std.testing.expectEqual(@as(u8, 1), solve(p).branches);
    p.min_branches = 0;
    try std.testing.expectEqual(@as(u8, 0), solve(p).branches);
}

test "a width with no price is never verified" {
    const inf = std.math.inf(f32);
    const accept = [_]f32{ 1, 1, 1 };
    try std.testing.expectEqual(@as(u8, 3), solve(.{ .accept = &accept, .row_cost = &.{ 0, 0, 0, inf }, .gamma = 0 }).rows);
    const none = solve(.{ .accept = &accept, .row_cost = &.{ inf, inf, inf, inf }, .gamma = 0 });
    try std.testing.expectEqual(@as(u8, 1), none.rows);
    try std.testing.expectEqual(@as(u8, 0), none.branches);
}

test "a marginal cost is the mean of four pairs, then a 1/8 moving average" {
    const key = Marginal.Key{ .ctx = 12, .rows = 5, .other = false };
    var l = Marginal{};
    // Each step from one unit to three makes one pair. 2, 3, 4, 5 ms per unit: mean 3.5.
    for ([_]f32{ 2, 3, 4, 5 }, 0..) |marginal, i| {
        try std.testing.expectEqual(null, l.get());
        l.ring = @splat(null);
        l.observe(2 * i, key, 1, 20);
        l.observe(2 * i + 1, key, 3, 20 + 2 * marginal);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 3.5), l.get().?, 1e-5);
    l.ring = @splat(null);
    l.observe(20, key, 1, 20);
    l.observe(21, key, 2, 31.5); // 11.5 ms: 3.5 + (11.5 - 3.5) / 8
    try std.testing.expectApproxEqAbs(@as(f32, 4.5), l.get().?, 1e-5);
}

test "only comparable rounds within the window pair up" {
    const key = Marginal.Key{ .ctx = 12, .rows = 5, .other = false };
    var l = Marginal{};
    l.observe(0, key, 1, 20);
    l.observe(1, .{ .ctx = 13, .rows = 5, .other = false }, 2, 30);
    l.observe(2, .{ .ctx = 12, .rows = 4, .other = false }, 2, 30);
    l.observe(3, .{ .ctx = 12, .rows = 5, .other = true }, 2, 30);
    l.observe(4, key, 1, 25);
    l.observe(4 + Marginal.WINDOW + 1, key, 2, 30);
    l.observe(40, key, 1, std.math.nan(f32));
    try std.testing.expectEqual(@as(u32, 0), l.pairs);
    l.observe(41, key, 1, 20);
    try std.testing.expectEqual(@as(u32, 1), l.pairs);
}
