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
///
/// No input makes it fail. An acceptance that is not a number counts as zero, a penalty or hit
/// value that is not a number buys no drafts, and a minimum the limits cannot meet rules every
/// width out.
pub fn solve(p: Problem) Plan {
    const b = @min(p.accept.len + 1, MAX_ROWS);
    // Extra drafts pay out of idle compute. A second request uses that compute, so the engine's
    // minimum is a hard limit there, whatever latency was measured alone.
    const max_m = if (p.concurrency > 1) p.min_branches else @min(p.max_branches, MAX_BRANCHES);
    if (p.min_branches > @min(max_m, MAX_BRANCHES)) return .{};

    var s: [MAX_ROWS + 1]f32 = undefined; // 1-based, as in the paper
    s[1] = 1;
    for (2..b + 1) |k| {
        // Not clamp(): that turns NaN into certainty.
        const v = p.accept[k - 2];
        s[k] = s[k - 1] * if (v >= 0) @min(v, 1) else 0;
    }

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
            const cost = if (r <= p.row_cost.len) p.row_cost[r - 1] else 0;
            // No drafts: neither term applies, even when one is infinite or not a number.
            const drafts = if (m == 0) 0 else p.hit_value * (s[r] + d[m - 1][r - 1]) - p.gamma * @as(f32, @floatFromInt(m));
            const score = progress + drafts - cost;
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
///
/// The paper also averages the pairs: the mean of the first four, then a 1/8 moving average.
/// Here it is the median of the last five. A round that stalls puts its whole stall into one
/// pair. Averaged in at 1/8, a quarter of a second moves the estimate by 30 ms, more than a
/// look-ahead saves, and takes some 25 more pairs to fade; the choice is wrong until then.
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
    /// Pairs the estimate is the median of: two of them may be stalls, and a real change
    /// shows after three.
    pub const RECENT: usize = 5;

    ring: [WINDOW]?Sample = @splat(null),
    next: usize = 0,
    recent: [RECENT]f32 = @splat(0),
    next_recent: usize = 0,
    /// Median of the last five pairs, or of those seen so far.
    ms: f32 = 0,
    pairs: u32 = 0,

    pub fn observe(self: *Marginal, round: u64, key: Key, units: u8, ms: f32) void {
        if (!std.math.isFinite(ms) or ms <= 0) return;
        // Pair with the latest comparable round: the machine has drifted least since.
        for (1..WINDOW + 1) |back| {
            const o = self.ring[(self.next + WINDOW - back) % WINDOW] orelse break;
            // A round numbered before the one it follows is outside the window too.
            if (round -% o.round > WINDOW) break;
            if (o.units == units or !std.meta.eql(o.key, key)) continue;
            self.recent[self.next_recent] = (ms - o.ms) / (@as(f32, @floatFromInt(units)) - @as(f32, @floatFromInt(o.units)));
            self.next_recent = (self.next_recent + 1) % RECENT;
            self.pairs +|= 1;
            var sorted = self.recent;
            const seen = sorted[0..@min(self.pairs, RECENT)];
            std.mem.sort(f32, seen, {}, std.sort.asc(f32));
            // Halved before adding: two pairs near the largest float still have a finite middle.
            self.ms = seen[(seen.len - 1) / 2] / 2 + seen[seen.len / 2] / 2;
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

/// The rules every plan keeps, whatever the problem.
fn expectWellFormed(p: Problem, plan: Plan) !void {
    const expect = std.testing.expect;
    const picked = plan.prefixes[0..plan.branches];
    for (plan.prefixes[plan.branches..]) |unused| try expect(unused == 0);
    if (plan.rows == 1) return expect(plan.branches == 0); // every width ruled out
    try expect(plan.rows >= 2 and plan.rows <= @min(p.accept.len + 1, MAX_ROWS));
    const limit = if (p.concurrency > 1) p.min_branches else @min(p.max_branches, MAX_BRANCHES);
    try expect(plan.branches >= p.min_branches and plan.branches <= limit);
    for (picked, 0..) |k, j| try expect(k >= 1 and (j == 0 or k > picked[j - 1]));
    if (picked.len > 0) try expect(picked[picked.len - 1] == plan.rows);
    if (plan.rows <= p.row_cost.len) try expect(p.row_cost[plan.rows - 1] != std.math.inf(f32));
    try expect(!std.math.isNan(plan.score));
}

test "solve stays the best of all plans at its limits of sixteen rows and five drafts" {
    var prng = std.Random.DefaultPrng.init(0x16);
    const rnd = prng.random();
    var widest: u8 = 0;
    var most: u8 = 0;
    for (0..48) |i| {
        var accept: [MAX_ROWS - 1]f32 = undefined;
        var row_cost: [MAX_ROWS]f32 = undefined;
        // Drafts that mostly survive and rows that cost little keep the long plans in play.
        for (&accept) |*v| v.* = 0.6 + 0.4 * rnd.float(f32);
        for (&row_cost, 0..) |*c, r| c.* = 0.05 * @as(f32, @floatFromInt(r)) * rnd.float(f32);
        const p = Problem{
            .accept = &accept,
            .row_cost = if (i % 2 == 0) &.{} else &row_cost,
            .gamma = 0.04 * rnd.float(f32),
            .hit_value = 0.5 + rnd.float(f32),
            .min_branches = i % 3,
        };
        const plan = solve(p);
        try expectWellFormed(p, plan);
        try std.testing.expectApproxEqAbs(bruteForce(p), plan.score, 1e-4);
        try std.testing.expectApproxEqAbs(plan.score, scoreOf(p, plan.rows, plan.prefixes[0..plan.branches]), 1e-4);
        widest = @max(widest, plan.rows);
        most = @max(most, plan.branches);
    }
    try std.testing.expectEqual(@as(u8, MAX_ROWS), widest);
    try std.testing.expectEqual(@as(u8, MAX_BRANCHES), most);
}

test "the shorter prefixes sit on the largest drops in survival" {
    var prng = std.Random.DefaultPrng.init(0x24);
    const rnd = prng.random();
    for (0..400) |i| {
        var accept: [MAX_ROWS - 1]f32 = undefined;
        for (&accept) |*v| v.* = rnd.float(f32);
        const p = Problem{ .accept = accept[0 .. 2 + i % 14], .gamma = 0, .min_branches = 2 + i % 4 };
        const plan = solve(p);
        if (plan.rows == 1) continue; // fewer rows than drafts asked for
        try expectWellFormed(p, plan);
        // drop[k - 1]: the chance that the round ends at exactly prefix k.
        var drop: [MAX_ROWS]f32 = undefined;
        var survival: f32 = 1;
        for (drop[0 .. plan.rows - 1], accept[0 .. plan.rows - 1]) |*x, v| {
            x.* = survival * (1 - v);
            survival *= v;
        }
        var covered: f32 = 0;
        for (plan.prefixes[0 .. plan.branches - 1]) |k| covered += drop[k - 1];
        std.mem.sort(f32, drop[0 .. plan.rows - 1], {}, std.sort.desc(f32));
        var largest: f32 = 0;
        for (drop[0 .. plan.branches - 1]) |x| largest += x;
        try std.testing.expectApproxEqAbs(largest, covered, 1e-5);
    }
}

test "a dearer draft, a tighter limit or a second request never raises the score, and a dearer draft never buys more" {
    var prng = std.Random.DefaultPrng.init(0x9);
    const rnd = prng.random();
    for (0..2000) |i| {
        var accept: [MAX_ROWS - 1]f32 = undefined;
        var row_cost: [MAX_ROWS]f32 = undefined;
        for (&accept) |*v| v.* = rnd.float(f32);
        for (&row_cost) |*c| c.* = rnd.float(f32);
        const p = Problem{
            .accept = accept[0 .. 1 + i % 15],
            .row_cost = row_cost[0 .. i % 17],
            .gamma = 0.5 * rnd.float(f32),
            .hit_value = 2 * rnd.float(f32),
            .min_branches = i % 2,
            .max_branches = 1 + i % MAX_BRANCHES,
        };
        const plan = solve(p);
        try expectWellFormed(p, plan);

        var q = p;
        q.gamma += 0.05;
        try std.testing.expect(solve(q).score <= plan.score + 1e-5);
        try std.testing.expect(solve(q).branches <= plan.branches);
        q = p;
        q.hit_value += 0.5;
        try std.testing.expect(solve(q).score >= plan.score - 1e-5);
        q = p;
        q.max_branches -= 1;
        try std.testing.expect(solve(q).score <= plan.score + 1e-5);
        q = p;
        q.min_branches += 1;
        try std.testing.expect(solve(q).score <= plan.score + 1e-5);
        q = p;
        q.concurrency = 2 + rnd.uintLessThan(u32, 8);
        const shared = solve(q);
        try expectWellFormed(q, shared);
        try std.testing.expect(shared.score <= plan.score + 1e-5);
        try std.testing.expect(shared.rows == 1 or shared.branches == p.min_branches);
    }
}

test "equal plans go to fewer drafts, then to fewer rows" {
    // Drafts that are always accepted: every row adds a token, and a shorter prefix covers nothing.
    const sure: [MAX_ROWS - 1]f32 = @splat(1);
    const all = solve(.{ .accept = &sure, .gamma = 0, .min_branches = 0 });
    try std.testing.expectEqual(@as(u8, MAX_ROWS), all.rows);
    try std.testing.expectEqualSlices(u8, &.{MAX_ROWS}, all.prefixes[0..all.branches]);
    // Drafts that are never accepted: every width scores one token, and a draft from the
    // longest prefix covers nothing.
    const never: [MAX_ROWS - 1]f32 = @splat(0);
    const none = solve(.{ .accept = &never, .gamma = 0, .min_branches = 0, .max_branches = 1 });
    try std.testing.expectEqual(@as(u8, 2), none.rows);
    try std.testing.expectEqual(@as(u8, 0), none.branches);
    // Allowed more, it adds the one prefix the round is sure to end at, at the fewest rows.
    const two = solve(.{ .accept = &never, .gamma = 0, .min_branches = 0 });
    try std.testing.expectEqualSlices(u8, &.{ 1, 2 }, two.prefixes[0..two.branches]);
}

test "an acceptance that is not a number counts as zero, and one outside 0..1 as the nearer end" {
    const nan = std.math.nan(f32);
    // Survival 1, 1, 0: the third row and a draft from it are worth nothing.
    const broken = solve(.{ .accept = &.{ 1, nan, 1, 1 }, .gamma = 0.12 });
    try std.testing.expectEqualSlices(u8, &.{2}, broken.prefixes[0..broken.branches]);
    try std.testing.expectApproxEqAbs(@as(f32, 2 + 1 - 0.12), broken.score, 1e-6);
    const sane = solve(.{ .accept = &.{ 1, 0, 1, 1 }, .gamma = 0.12 });
    const wild = solve(.{ .accept = &.{ 7, -std.math.inf(f32), std.math.inf(f32), 1e30 }, .gamma = 0.12 });
    try std.testing.expectEqual(sane, wild);
    try std.testing.expectEqual(sane, broken);
}

test "a penalty or hit value that is not a number buys no drafts, and the depth is still chosen" {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const accept = [_]f32{ 0.9, 0.9, 0.9 };
    const row_cost = [_]f32{ 0, 0.1, 0.2, 2 };
    const alone = solve(.{ .accept = &accept, .row_cost = &row_cost, .gamma = 0.12, .max_branches = 0, .min_branches = 0 });
    try std.testing.expectEqual(@as(u8, 3), alone.rows);
    for ([_][2]f32{ .{ nan, 1 }, .{ inf, 1 }, .{ 0.12, nan }, .{ 0.12, -inf }, .{ nan, nan }, .{ inf, inf } }) |x| {
        const plan = solve(.{ .accept = &accept, .row_cost = &row_cost, .gamma = x[0], .hit_value = x[1], .min_branches = 0 });
        try std.testing.expectEqual(alone, plan);
        // An engine that must draft has no plan left.
        try std.testing.expectEqual(Plan{}, solve(.{ .accept = &accept, .row_cost = &row_cost, .gamma = x[0], .hit_value = x[1] }));
    }
}

test "a minimum the limits cannot meet rules every width out" {
    const accept = [_]f32{ 0.9, 0.9, 0.9 };
    for (0..9) |min| for (0..9) |max| for (1..3) |concurrency| {
        const p = Problem{ .accept = &accept, .gamma = 0, .min_branches = min, .max_branches = max, .concurrency = @intCast(concurrency) };
        const plan = solve(p);
        try expectWellFormed(p, plan);
        // Four rows hold at most four prefixes.
        const limit = if (concurrency > 1) min else @min(max, MAX_BRANCHES);
        try std.testing.expectEqual(min <= @min(limit, MAX_BRANCHES, accept.len + 1), plan.rows > 1);
    };
}

test "no problem breaks solve" {
    const inf = std.math.inf(f32);
    const values = [_]f32{ std.math.nan(f32), inf, -inf, -1, -0.0, 0, 1e-30, 0.3, 0.9, 1, 1.5, 1e30, std.math.floatMax(f32) };
    var prng = std.Random.DefaultPrng.init(0xbad);
    const rnd = prng.random();
    var planned: usize = 0;
    for (0..20_000) |_| {
        var accept: [40]f32 = undefined;
        var row_cost: [40]f32 = undefined;
        for (&accept) |*v| v.* = values[rnd.uintLessThan(usize, values.len)];
        for (&row_cost) |*c| c.* = values[rnd.uintLessThan(usize, values.len)];
        const p = Problem{
            .accept = accept[0..rnd.uintLessThan(usize, accept.len + 1)],
            .row_cost = row_cost[0..rnd.uintLessThan(usize, row_cost.len + 1)],
            .gamma = values[rnd.uintLessThan(usize, values.len)],
            .hit_value = values[rnd.uintLessThan(usize, values.len)],
            .min_branches = rnd.uintLessThan(usize, 9),
            .max_branches = if (rnd.boolean()) rnd.uintLessThan(usize, 9) else std.math.maxInt(usize),
            .concurrency = rnd.uintLessThan(u32, 4),
        };
        const plan = solve(p);
        try expectWellFormed(p, plan);
        if (plan.rows > 1) planned += 1;
    }
    // Not vacuous: a good share of these still have a plan.
    try std.testing.expect(planned > 5000);
}

test "a marginal cost is unknown until four pairs, then the median of the last five" {
    const key = Marginal.Key{ .ctx = 12, .rows = 5, .other = false };
    var l = Marginal{};
    // Each step from one unit to three makes one pair, worth half the difference per unit.
    for ([_]f32{ 2, 9, 4, 5, 3, 8, 7 }, [_]?f32{ null, null, null, 4.5, 4, 5, 5 }, 0..) |marginal, want, i| {
        l.ring = @splat(null);
        l.observe(2 * i, key, 1, 20);
        l.observe(2 * i + 1, key, 3, 20 + 2 * marginal);
        try std.testing.expectEqual(want, l.get());
    }
}

test "a stalled round does not move a marginal cost, and a lasting change does within three pairs" {
    const key = Marginal.Key{ .ctx = 12, .rows = 5, .other = false };
    var l = Marginal{};
    var round: u64 = 0;
    // One pair: a round without the unit, then one with it.
    const pair = struct {
        fn f(m: *Marginal, at: *u64, k: Marginal.Key, plain_ms: f32, unit_ms: f32) void {
            m.ring = @splat(null);
            m.observe(at.*, k, 0, plain_ms);
            m.observe(at.* + 1, k, 1, unit_ms);
            at.* += 2;
        }
    }.f;
    // A unit adds 3 ms to a 20 ms round.
    for (0..5) |_| pair(&l, &round, key, 20, 23);
    try std.testing.expectEqual(@as(?f32, 3), l.get());
    // Half a second lost in a round with the unit, twice, then in one without.
    for ([_][2]f32{ .{ 20, 523 }, .{ 20, 523 }, .{ 520, 23 } }) |ms| {
        pair(&l, &round, key, ms[0], ms[1]);
        try std.testing.expectEqual(@as(?f32, 3), l.get());
        pair(&l, &round, key, 20, 23);
        pair(&l, &round, key, 20, 23);
    }
    // The unit now costs 9 ms every time.
    for ([_]f32{ 3, 3, 9 }) |want| {
        pair(&l, &round, key, 20, 29);
        try std.testing.expectEqual(@as(?f32, want), l.get());
    }
}

test "a marginal cost is recovered from any interleaving of comparable rounds, within twice the noise" {
    var prng = std.Random.DefaultPrng.init(0x4d);
    const rnd = prng.random();
    for (0..200) |_| {
        const per_unit = 20 * rnd.float(f32) - 5; // negative when the unit saves time
        const noise = 0.5 * rnd.float(f32);
        var base: [4]f32 = undefined;
        for (&base) |*ms| ms.* = 30 + 40 * rnd.float(f32);
        var l = Marginal{};
        for (0..400) |round| {
            const which = rnd.uintLessThan(usize, base.len);
            const key = Marginal.Key{ .ctx = @intCast(10 + which / 2), .rows = 4, .other = which % 2 == 1 };
            const units = rnd.uintLessThan(u8, 4);
            const ms = base[which] + per_unit * @as(f32, @floatFromInt(units)) + noise * (2 * rnd.float(f32) - 1);
            l.observe(round, key, units, ms);
        }
        // Two rounds, each off by at most the noise, at least one unit apart.
        try std.testing.expectApproxEqAbs(per_unit, l.get().?, 2 * noise + 1e-3);
    }
}

test "a marginal cost pairs a round with the latest comparable one" {
    const key = Marginal.Key{ .ctx = 12, .rows = 5, .other = false };
    var l = Marginal{};
    l.observe(0, key, 0, 10);
    l.observe(1, key, 0, 20);
    l.observe(2, .{ .ctx = 12, .rows = 6, .other = false }, 0, 90);
    l.observe(3, key, 2, 30); // against round 1: (30 - 20) / 2
    try std.testing.expectEqual(@as(u32, 1), l.pairs);
    try std.testing.expectEqual(@as(f32, 5), l.ms);
    // A round it cannot use is not kept either: the next one still pairs with round 3.
    l.observe(4, key, 0, -1);
    l.observe(5, key, 0, std.math.inf(f32));
    l.observe(6, key, 1, 26); // (26 - 30) / (1 - 2)
    try std.testing.expectEqual(@as(u32, 2), l.pairs);
    try std.testing.expectEqual(@as(f32, 4.5), l.ms);
}

test "no stream of rounds breaks a marginal cost" {
    const inf = std.math.inf(f32);
    const times = [_]f32{ std.math.nan(f32), inf, -inf, -3, 0, 1e-30, 0.5, 7.3, 20, 250, 3e38, std.math.floatMax(f32) };
    var prng = std.Random.DefaultPrng.init(0xf022);
    const rnd = prng.random();
    for (0..300) |_| {
        var l = Marginal{};
        var round: u64 = rnd.int(u64);
        for (0..300) |_| {
            // Mostly forward, sometimes far ahead, back, or around the end of the counter.
            round = switch (rnd.uintLessThan(u8, 12)) {
                0 => round -% rnd.uintLessThan(u64, 100),
                1 => rnd.int(u64),
                2 => round,
                else => round +% 1,
            };
            const before = l.pairs;
            l.observe(round, .{ .ctx = rnd.uintLessThan(u8, 2), .rows = 2 + rnd.uintLessThan(u8, 2), .other = rnd.boolean() }, rnd.uintLessThan(u8, 3), times[rnd.uintLessThan(usize, times.len)]);
            try std.testing.expect(l.pairs == before or l.pairs == before + 1);
            try std.testing.expect(std.math.isFinite(l.ms));
            try std.testing.expectEqual(l.pairs >= Marginal.WARMUP, l.get() != null);
            try std.testing.expect(l.next < Marginal.WINDOW and l.next_recent < Marginal.RECENT);
        }
    }
    // The count of pairs stops at its limit, and the estimate keeps following.
    var l = Marginal{ .pairs = std.math.maxInt(u32) - 1 };
    const key = Marginal.Key{ .ctx = 1, .rows = 2, .other = false };
    for (0..6) |i| {
        l.observe(2 * i, key, 0, 10);
        l.observe(2 * i + 1, key, 1, 14);
    }
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), l.pairs);
    try std.testing.expectEqual(@as(?f32, 4), l.get());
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
