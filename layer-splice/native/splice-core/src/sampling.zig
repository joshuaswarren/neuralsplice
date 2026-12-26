//! Door-side sampling for a non-greedy request (temperature > 0): temperature,
//! then nucleus (top_p), over the full fp16 logits row a worker sends with
//! SEND_LOGITS. A greedy request never comes here: it keeps the worker's argmax
//! and every exactness gate that goes with it.
const std = @import("std");

pub const Params = struct {
    temperature: f64,
    top_p: f64 = 1,
    seed: u64,

    /// OpenAI's ranges. A value outside them is the client's to fix, never ours to clamp.
    pub fn valid(temperature: f64, top_p: f64) bool {
        return std.math.isFinite(temperature) and temperature >= 0 and temperature <= 2 and
            std.math.isFinite(top_p) and top_p > 0 and top_p <= 1;
    }
};

/// One sampled request: the vocabulary facts the door needs to stop on a sampled
/// end-of-generation token, and the sampler that draws every token.
pub const Request = struct {
    sampler: *Sampler,
    managed_k: usize = 0,
    /// End-of-generation ids, sorted ascending.
    eog: []const u32,

    pub fn isEog(self: Request, tok: u32) bool {
        return std.sort.binarySearch(u32, self.eog, tok, struct {
            fn order(t: u32, x: u32) std.math.Order {
                return std.math.order(t, x);
            }
        }.order) != null;
    }
};

pub const Sampler = struct {
    params: Params,
    prng: std.Random.DefaultPrng,
    weights: []f64,
    order: []u32,

    pub fn init(alloc: std.mem.Allocator, params: Params, n_vocab: usize) !Sampler {
        if (n_vocab == 0 or params.temperature <= 0) return error.BadSampling;
        const weights = try alloc.alloc(f64, n_vocab);
        errdefer alloc.free(weights);
        return .{ .params = params, .prng = .init(params.seed), .weights = weights, .order = try alloc.alloc(u32, n_vocab) };
    }

    pub fn deinit(self: *Sampler, alloc: std.mem.Allocator) void {
        alloc.free(self.weights);
        alloc.free(self.order);
    }

    /// Draw one token from a [n_vocab] fp16 logits row.
    pub fn sample(self: *Sampler, logits: []const u16) !u32 {
        if (logits.len != self.weights.len) return error.ProtocolViolation;
        var max: f64 = -std.math.inf(f64);
        for (logits) |bits| {
            const v = f16Value(bits);
            if (std.math.isNan(v)) return error.ProtocolViolation;
            max = @max(max, v);
        }
        if (!std.math.isFinite(max)) return error.ProtocolViolation;
        const inv_t = 1.0 / self.params.temperature;
        var sum: f64 = 0;
        for (logits, self.weights) |bits, *w| {
            w.* = @exp((f16Value(bits) - max) * inv_t);
            sum += w.*;
        }
        const random = self.prng.random();
        if (self.params.top_p >= 1) return pick(self.weights, null, random.float(f64) * sum);
        // The nucleus is the shortest prefix of the descending order whose mass reaches
        // top_p. Every weight below `floor` together holds at most (1 - top_p) of the mass,
        // so the prefix lies among the weights at or above it: sort only those.
        const floor = (1 - self.params.top_p) * sum / @as(f64, @floatFromInt(self.weights.len));
        var n: usize = 0;
        for (self.weights, 0..) |w, i| {
            if (w < floor) continue;
            self.order[n] = @intCast(i);
            n += 1;
        }
        const heavy = self.order[0..n];
        const nucleus = rankNucleus(self.weights, heavy, self.params.top_p * sum);
        return pick(self.weights, heavy[0..nucleus.len], random.float(f64) * nucleus.mass);
    }

    /// The token whose cumulative weight first passes `r`, over `ids` or the whole row.
    fn pick(weights: []const f64, ids: ?[]const u32, r: f64) u32 {
        var acc: f64 = 0;
        if (ids) |set| {
            for (set) |i| {
                acc += weights[i];
                if (r < acc) return i;
            }
            return set[set.len - 1];
        }
        var last: u32 = 0;
        for (weights, 0..) |w, i| {
            if (w == 0) continue;
            last = @intCast(i);
            acc += w;
            if (r < acc) return last;
        }
        return last;
    }
};

const bucket_count = 64;
const Bucket = struct { mass: f64 = 0, count: usize = 0 };
const Nucleus = struct { len: usize, mass: f64 };

fn weightBucket(w: f64) usize {
    // Nonnegative weights <= 1. Their IEEE exponents are ordered, so every
    // weight in a bucket outranks every weight in a lower bucket.
    const exponent: usize = @intCast((@as(u64, @bitCast(w)) >> 52) & 0x7ff);
    return @min(exponent -| (1023 - (bucket_count - 1)), bucket_count - 1);
}

fn candidateCutoff(weights: []const f64, ids: []const u32, target: f64) ?usize {
    // For short or diffuse rows, keep the single-sort path. Only partition
    // when the histogram predicts that at least a quarter of the sort is saved.
    if (ids.len < 1024 or !std.math.isFinite(target)) return null;
    var buckets: [bucket_count]Bucket = @splat(.{});
    for (ids) |id| {
        const w = weights[id];
        const bin = &buckets[weightBucket(w)];
        bin.mass += w;
        bin.count += 1;
    }
    var mass: f64 = 0;
    var count: usize = 0;
    var cutoff: usize = bucket_count - 1;
    while (cutoff > 0) : (cutoff -= 1) {
        mass += buckets[cutoff].mass;
        count += buckets[cutoff].count;
        if (count > ids.len - ids.len / 4) return null;
        if (mass >= target) return cutoff;
    }
    return null;
}

fn descending(weights: []const f64, a: u32, b: u32) bool {
    return weights[a] > weights[b] or (weights[a] == weights[b] and a < b);
}

fn sortedNucleus(weights: []const f64, ids: []u32, target: f64) Nucleus {
    std.mem.sort(u32, ids, weights, descending);
    var mass: f64 = 0;
    for (ids, 1..) |id, len| {
        mass += weights[id];
        if (mass >= target) return .{ .len = len, .mass = mass };
    }
    return .{ .len = ids.len, .mass = mass };
}

fn rankNucleus(weights: []const f64, ids: []u32, target: f64) Nucleus {
    if (candidateCutoff(weights, ids, target)) |cutoff| {
        var n: usize = 0;
        for (ids, 0..) |id, i| {
            if (weightBucket(weights[id]) < cutoff) continue;
            if (n != i) std.mem.swap(u32, &ids[n], &ids[i]);
            n += 1;
        }
        // No tie can straddle the partition. Sorting this prefix produces the
        // same ID order and FP additions as the full sort up to its boundary.
        // Histogram sums are only a hint: if rounding put the cutoff too high,
        // sort all IDs and recompute mass in the original order.
        const ranked = sortedNucleus(weights, ids[0..n], target);
        if (ranked.mass >= target) return ranked;
    }
    return sortedNucleus(weights, ids, target);
}

fn f16Value(bits: u16) f64 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

fn row(comptime vals: []const f16) [vals.len]u16 {
    var out: [vals.len]u16 = undefined;
    for (vals, &out) |v, *o| o.* = @bitCast(v);
    return out;
}

fn frequency(s: *Sampler, logits: []const u16, tok: u32, draws: usize) !f64 {
    var hits: usize = 0;
    for (0..draws) |_| hits += @intFromBool(try s.sample(logits) == tok);
    return @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(draws));
}

test "temperature 1 samples the softmax, and temperature 2 flattens it" {
    const alloc = std.testing.allocator;
    // ln 3: token 1 holds 3/4 of the mass at temperature 1, sqrt3/(1+sqrt3) at 2.
    const logits = row(&.{ 0, 1.0986328 });
    var s = try Sampler.init(alloc, .{ .temperature = 1, .seed = 7 }, 2);
    defer s.deinit(alloc);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), try frequency(&s, &logits, 1, 40_000), 0.01);
    var flat = try Sampler.init(alloc, .{ .temperature = 2, .seed = 7 }, 2);
    defer flat.deinit(alloc);
    try std.testing.expectApproxEqAbs(@as(f64, 0.634), try frequency(&flat, &logits, 1, 40_000), 0.01);
}

test "top_p keeps the shortest high-mass prefix and never draws the tail" {
    const alloc = std.testing.allocator;
    // Weights 0.3, 0.5, 0.2: top_p 0.75 keeps tokens 1 and 0 only.
    const logits = row(&.{ -1.2039728, -0.6931472, -1.6094379 });
    var s = try Sampler.init(alloc, .{ .temperature = 1, .top_p = 0.75, .seed = 3 }, 3);
    defer s.deinit(alloc);
    var seen: [3]usize = @splat(0);
    for (0..20_000) |_| seen[try s.sample(&logits)] += 1;
    try std.testing.expectEqual(@as(usize, 0), seen[2]);
    // Renormalized over the nucleus: 0.5 / 0.8 for token 1.
    try std.testing.expectApproxEqAbs(@as(f64, 0.625), @as(f64, @floatFromInt(seen[1])) / 20_000, 0.015);
    // A nucleus smaller than the top token's mass is the argmax alone.
    var tight = try Sampler.init(alloc, .{ .temperature = 1, .top_p = 0.1, .seed = 3 }, 3);
    defer tight.deinit(alloc);
    try std.testing.expectEqual(@as(f64, 1), try frequency(&tight, &logits, 1, 2_000));
}

test "a low temperature is the argmax, and a seed replays the same draws" {
    const alloc = std.testing.allocator;
    const logits = row(&.{ 2.0, 2.5, 1.0, -3.0 });
    var cold = try Sampler.init(alloc, .{ .temperature = 0.01, .seed = 1 }, 4);
    defer cold.deinit(alloc);
    try std.testing.expectEqual(@as(f64, 1), try frequency(&cold, &logits, 1, 2_000));
    var a = try Sampler.init(alloc, .{ .temperature = 1.5, .seed = 99 }, 4);
    defer a.deinit(alloc);
    var b = try Sampler.init(alloc, .{ .temperature = 1.5, .seed = 99 }, 4);
    defer b.deinit(alloc);
    for (0..200) |_| try std.testing.expectEqual(try a.sample(&logits), try b.sample(&logits));
}

test "a logits row of the wrong width or with no finite value is refused" {
    const alloc = std.testing.allocator;
    var s = try Sampler.init(alloc, .{ .temperature = 1, .seed = 1 }, 4);
    defer s.deinit(alloc);
    try std.testing.expectError(error.ProtocolViolation, s.sample(&row(&.{ 1, 2, 3 })));
    const nan: u16 = 0x7e00;
    try std.testing.expectError(error.ProtocolViolation, s.sample(&.{ 0, nan, 0, 0 }));
    try std.testing.expect(Params.valid(0, 1) and Params.valid(2, 0.01));
    try std.testing.expect(!Params.valid(-0.1, 1) and !Params.valid(2.5, 1) and !Params.valid(1, 0) and !Params.valid(1, 1.5));
}

fn expectNucleusMatchesFullSort(weights: []const f64, target: f64) !void {
    const alloc = std.testing.allocator;
    const baseline = try alloc.alloc(u32, weights.len);
    defer alloc.free(baseline);
    const candidate = try alloc.alloc(u32, weights.len);
    defer alloc.free(candidate);
    for (baseline, candidate, 0..) |*a, *b, i| {
        a.* = @intCast(i);
        b.* = @intCast(i);
    }

    const expected = sortedNucleus(weights, baseline, target);
    const actual = rankNucleus(weights, candidate, target);
    try std.testing.expectEqualSlices(u32, baseline[0..expected.len], candidate[0..actual.len]);
    try std.testing.expectEqual(@as(u64, @bitCast(expected.mass)), @as(u64, @bitCast(actual.mass)));
}

test "nucleus prefix preserves tie order and exact mass across exponent buckets" {
    var weights: [8192]f64 = undefined;
    var ids: [weights.len]u32 = undefined;
    var sum: f64 = 0;
    for (&weights, &ids, 0..) |*w, *id, i| {
        const j = (i * 277) % weights.len;
        w.* = if (j < 128)
            1.0 / @as(f64, @floatFromInt(1 + j % 8))
        else
            @as(f64, @floatFromInt(1 + j % 8)) / 32768.0;
        id.* = @intCast(i);
        sum += w.*;
    }
    try std.testing.expect(candidateCutoff(&weights, &ids, 0.95 * sum) != null);
    for ([_]f64{ 0.1, 0.9, 0.95, 0.99, 0.9999 }) |p| {
        try expectNucleusMatchesFullSort(&weights, p * sum);
    }
}

test "nucleus retains the full sort on diffuse logits" {
    const weights: [2048]f64 = @splat(0.5);
    var ids: [weights.len]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    try std.testing.expect(candidateCutoff(&weights, &ids, 0.95 * 1024) == null);
    try expectNucleusMatchesFullSort(&weights, 0.95 * 1024);
}

test "nucleus retries if approximate bucket mass crosses before exact sorted mass" {
    var weights: [2048]f64 = @splat(0x1p-60);
    @memset(weights[0..4], 1.0);
    @memset(weights[4..36], 0x1p-53);
    var ids: [weights.len]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    // The 32 tiny weights add enough in their own bin, but each rounds away
    // when added one at a time to the leading four weights.
    const target = 4.0 + 0x1p-49;
    try std.testing.expect(candidateCutoff(&weights, &ids, target) != null);
    try expectNucleusMatchesFullSort(&weights, target);
}

test "end-of-generation ids are found in the sorted list" {
    const r = Request{ .sampler = undefined, .eog = &.{ 2, 106, 151645 } };
    try std.testing.expect(r.isEog(106) and r.isEog(151645) and !r.isEog(105));
}
