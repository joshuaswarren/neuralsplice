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
    /// One per token, so its length is the vocabulary. The start of `table`.
    weights: []f64,
    /// Scratch, one entry per token or per fp16 pattern, whichever is more.
    table: []f64,
    order: []u32,

    pub fn init(alloc: std.mem.Allocator, params: Params, n_vocab: usize) !Sampler {
        if (n_vocab == 0 or params.temperature <= 0) return error.BadSampling;
        const size = if (n_vocab < histogram_from) n_vocab else @max(n_vocab, patterns);
        const table = try alloc.alloc(f64, size);
        errdefer alloc.free(table);
        return .{
            .params = params,
            .prng = .init(params.seed),
            .weights = table[0..n_vocab],
            .table = table,
            .order = try alloc.alloc(u32, size),
        };
    }

    pub fn deinit(self: *Sampler, alloc: std.mem.Allocator) void {
        alloc.free(self.table);
        alloc.free(self.order);
    }

    /// Draw one token from a [n_vocab] fp16 logits row.
    pub fn sample(self: *Sampler, logits: []const u16) !u32 {
        if (logits.len != self.weights.len) return error.ProtocolViolation;
        return if (logits.len < histogram_from) self.sampleSorted(logits) else self.sampleHistogram(logits);
    }

    /// The reference: weigh every token, sort the heavy ones. `sampleHistogram` draws the same token.
    fn sampleSorted(self: *Sampler, logits: []const u16) !u32 {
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
        if (self.params.top_p >= 1) {
            const r = random.float(f64) * sum;
            var acc: f64 = 0;
            var last: u32 = 0;
            for (self.weights, 0..) |w, i| {
                if (w == 0) continue;
                last = @intCast(i);
                acc += w;
                if (r < acc) break;
            }
            return last;
        }
        const nucleus = self.sortedNucleus(sum);
        const r = random.float(f64) * nucleus.mass;
        var acc: f64 = 0;
        for (nucleus.ids) |id| {
            acc += self.weights[id];
            if (r < acc) return id;
        }
        return nucleus.ids[nucleus.ids.len - 1];
    }

    /// The nucleus is the shortest prefix of the descending order whose mass reaches
    /// top_p. Every weight below `massFloor` together holds at most (1 - top_p) of the
    /// mass, so the prefix lies among the weights at or above it: sort only those.
    fn sortedNucleus(self: *Sampler, sum: f64) struct { ids: []const u32, mass: f64 } {
        const floor = self.massFloor(sum);
        var n: usize = 0;
        for (self.weights, 0..) |w, i| {
            if (w < floor) continue;
            self.order[n] = @intCast(i);
            n += 1;
        }
        const heavy = self.order[0..n];
        std.mem.sort(u32, heavy, self.weights, struct {
            fn desc(ws: []const f64, a: u32, b: u32) bool {
                return ws[a] > ws[b] or (ws[a] == ws[b] and a < b);
            }
        }.desc);
        var mass: f64 = 0;
        for (heavy, 1..) |id, len| {
            mass += self.weights[id];
            if (mass >= self.params.top_p * sum) return .{ .ids = heavy[0..len], .mass = mass };
        }
        return .{ .ids = heavy, .mass = mass };
    }

    fn massFloor(self: *const Sampler, sum: f64) f64 {
        return (1 - self.params.top_p) * sum / @as(f64, @floatFromInt(self.weights.len));
    }

    /// The same draw without a sort. An fp16 row has few distinct values, and its descending
    /// order is known: by value, and by token id within a value. So weigh each value once, walk
    /// the values from the top, and look for the token only when its value is known. All sums add
    /// the same numbers in the same order as `sampleSorted`, so they are equal to the last bit.
    fn sampleHistogram(self: *Sampler, logits: []const u16) !u32 {
        const row_facts = try self.weigh(logits);
        const random = self.prng.random();
        const weight = self.table[0..patterns];
        if (self.params.top_p >= 1) {
            const r = random.float(f64) * row_facts.sum;
            var acc: f64 = 0;
            var last: u32 = 0;
            for (logits, 0..) |bits, i| {
                const w = weight[bits];
                if (w == 0) continue;
                last = @intCast(i);
                acc += w;
                if (r < acc) break;
            }
            return last;
        }
        const end = self.nucleusEnd(row_facts);
        const r = random.float(f64) * end.mass;
        var acc: f64 = 0;
        var bins = Bins.init(self.order, row_facts.top);
        while (bins.next()) |rank| {
            const bits = patternAt(rank);
            const n = if (rank == end.rank) end.nth + 1 else self.order[bits];
            for (0..n) |nth| {
                acc += weight[bits];
                if (r < acc) return nthToken(logits, bits, nth);
            }
            if (rank == end.rank) break;
        }
        return nthToken(logits, patternAt(end.rank), end.nth);
    }

    const Row = struct { top: usize, sum: f64 };
    /// A place in the descending order: token `nth` (from 0) of the value at `rank`, and the mass up to there.
    const Place = struct { rank: usize, nth: usize, mass: f64 };

    /// Count each value into `order` and put its weight into `table`, both indexed by the fp16
    /// pattern. Returns the rank of the largest value, and the weights summed in token order.
    fn weigh(self: *Sampler, logits: []const u16) !Row {
        const counts = self.order[0..patterns];
        const weight = self.table[0..patterns];
        @memset(counts, 0);
        for (logits) |bits| counts[bits] += 1;
        // +inf and the NaNs of both signs.
        if (!std.mem.allEqual(u32, counts[0x7c00..0x8000], 0) or !std.mem.allEqual(u32, counts[0xfc01..], 0))
            return error.ProtocolViolation;
        counts[0] += counts[0x8000]; // -0 is the same value as 0
        counts[0x8000] = 0;

        var bins = Bins.init(counts, 0);
        const top = bins.next().?; // a validated, nonempty logits row
        if (top == ranks - 1) return error.ProtocolViolation; // nothing but -inf
        const top_bits = patternAt(top);
        const max = f16Value(top_bits);
        const inv_t = 1.0 / self.params.temperature;
        weight[top_bits] = @exp((f16Value(top_bits) - max) * inv_t);
        while (bins.next()) |rank| {
            const bits = patternAt(rank);
            weight[bits] = @exp((f16Value(bits) - max) * inv_t);
        }
        weight[0x8000] = weight[0];

        var sum: f64 = 0;
        for (logits) |bits| sum += weight[bits];
        return .{ .top = top, .sum = sum };
    }

    fn nucleusEnd(self: *const Sampler, of: Row) Place {
        const floor = self.massFloor(of.sum);
        const target = self.params.top_p * of.sum;
        var end = Place{ .rank = of.top, .nth = 0, .mass = 0 };
        var bins = Bins.init(self.order, of.top);
        while (bins.next()) |rank| {
            const bits = patternAt(rank);
            const n = self.order[bits];
            const w = self.table[bits];
            if (w < floor) break;
            for (0..n) |nth| {
                end = .{ .rank = rank, .nth = nth, .mass = end.mass + w };
                if (end.mass >= target) return end;
            }
        }
        return end;
    }
};

const patterns = 1 << 16; // of an fp16
const ranks = 0xf800; // values from the largest finite one down to -inf, without -0
/// Smaller vocabularies are sorted: the histogram walks all patterns, however short the row is.
const histogram_from = 1 << 14;

/// The fp16 pattern of the value at `rank` in descending order: 0x7bff to 0, then 0x8001 to 0xfc00.
fn patternAt(rank: usize) u16 {
    return @intCast(if (rank < 0x7c00) 0x7bff - rank else rank + 0x401);
}

/// Nonempty histogram bins in descending rank order, skipping 16 counters at a time.
const Bins = struct {
    const lanes = 16;
    const Block = @Vector(lanes, u32);

    counts: []const u32,
    end: usize,
    occupied: u16 = 0,

    // The first rank of interest is the highest logit, or zero before it is known.
    fn init(counts: []const u32, top: usize) Bins {
        return .{ .counts = counts, .end = top & ~@as(usize, lanes - 1) };
    }

    fn next(self: *Bins) ?usize {
        while (self.occupied == 0) {
            if (self.end == ranks) return null;
            const reverse = self.end < 0x7c00;
            const first = patternAt(self.end + if (reverse) @as(usize, lanes - 1) else 0);
            const counters: Block = self.counts[first..][0..lanes].*;
            const mask: u16 = @bitCast(counters != @as(Block, @splat(0)));
            self.occupied = if (reverse) @bitReverse(mask) else mask;
            self.end += lanes;
        }
        const rank = self.end - lanes + @ctz(self.occupied);
        self.occupied &= self.occupied - 1;
        return rank;
    }
};

/// The id of token `nth` (from 0) among those with the logit `bits`; -0 counts as 0.
fn nthToken(logits: []const u16, bits: u16, nth: usize) u32 {
    const lanes = 32;
    const V = @Vector(lanes, u16);
    const mask: u16 = if (bits == 0) 0x7fff else 0xffff;
    var left = nth;
    var at: usize = 0;
    while (at + lanes <= logits.len) : (at += lanes) {
        const block: V = logits[at..][0..lanes].*;
        const n = std.simd.countTrues((block & @as(V, @splat(mask))) == @as(V, @splat(bits)));
        if (n > left) break;
        left -= n;
    }
    for (logits[at..], at..) |x, id| {
        if (x & mask != bits) continue;
        if (left == 0) return @intCast(id);
        left -= 1;
    }
    unreachable; // the histogram counted it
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

const TestRow = enum { gaussian, flat, spike, signed_zeros, masked, sparse };

/// Rows that differ in what the histogram sees: many values, one value, one token with all the
/// mass, both zeros with equal weight, and tokens that a mask took out.
fn fillRow(shape: TestRow, random: std.Random, logits: []u16) void {
    for (logits, 0..) |*out, i| {
        const g = random.floatNorm(f64);
        const v: f16 = switch (shape) {
            .gaussian => @floatCast(2.5 * g),
            .flat => 3.25,
            .spike => if (i == logits.len / 3) 30 else @floatCast(g),
            .signed_zeros => ([_]f16{ 0, -0.0, -1, 0.5 })[i * 7 % 4],
            .masked => if (i % 3 != 0) -std.math.inf(f16) else @floatCast(-20 + g),
            .sparse => @bitCast(([_]u16{ 0x3c00, 0x3bff, 0x0001, 0x0000, 0x8000, 0x8001, 0x8010, 0x8011 })[i % 8]),
        };
        out.* = @bitCast(v);
    }
}

test "the histogram draws the token that the sort draws" {
    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(42);
    for ([_]usize{ histogram_from, histogram_from + 33, patterns + 7 }) |n_vocab| {
        const logits = try alloc.alloc(u16, n_vocab);
        defer alloc.free(logits);
        for (std.enums.values(TestRow)) |shape| {
            fillRow(shape, rng.random(), logits);
            for ([_]f64{ 0.05, 1.3 }) |temperature| {
                for ([_]f64{ 0.1, 0.95, 1 }) |top_p| {
                    const params = Params{ .temperature = temperature, .top_p = top_p, .seed = 5 };
                    var a = try Sampler.init(alloc, params, n_vocab);
                    defer a.deinit(alloc);
                    var b = try Sampler.init(alloc, params, n_vocab);
                    defer b.deinit(alloc);
                    for (0..2) |_| {
                        const drawn = try b.sampleHistogram(logits);
                        try std.testing.expectEqual(try a.sampleSorted(logits), drawn);
                    }
                }
            }
        }
    }
}

test "the histogram nucleus has the order and the mass bits of the sorted one" {
    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(43);
    const n_vocab = histogram_from + 5;
    const logits = try alloc.alloc(u16, n_vocab);
    defer alloc.free(logits);
    for (std.enums.values(TestRow)) |shape| {
        fillRow(shape, rng.random(), logits);
        for ([_]f64{ 0.3, 0.9, 0.9999 }) |top_p| {
            const params = Params{ .temperature = 1, .top_p = top_p, .seed = 1 };
            var a = try Sampler.init(alloc, params, n_vocab);
            defer a.deinit(alloc);
            var b = try Sampler.init(alloc, params, n_vocab);
            defer b.deinit(alloc);
            _ = try a.sampleSorted(logits); // leaves the weights
            const facts = try b.weigh(logits);
            var sum: f64 = 0;
            for (a.weights) |w| sum += w;
            try std.testing.expectEqual(@as(u64, @bitCast(sum)), @as(u64, @bitCast(facts.sum)));
            const sorted = a.sortedNucleus(sum);
            const end = b.nucleusEnd(facts);
            try std.testing.expectEqual(@as(u64, @bitCast(sorted.mass)), @as(u64, @bitCast(end.mass)));
            var len: usize = 0;
            for (facts.top..end.rank + 1) |rank| {
                const bits = patternAt(rank);
                const n = if (rank == end.rank) end.nth + 1 else b.order[bits];
                if (n != 0) {
                    try std.testing.expectEqual(sorted.ids[len], nthToken(logits, bits, 0));
                    try std.testing.expectEqual(sorted.ids[len + n - 1], nthToken(logits, bits, n - 1));
                }
                len += n;
            }
            try std.testing.expectEqual(sorted.ids.len, len);
        }
    }
}

test "the ranks run through every value once, in descending order" {
    for (1..ranks) |rank| try std.testing.expect(f16Value(patternAt(rank - 1)) > f16Value(patternAt(rank)));
    try std.testing.expectEqual(@as(f64, 65504), f16Value(patternAt(0)));
    try std.testing.expectEqual(-std.math.inf(f64), f16Value(patternAt(ranks - 1)));
}

test "a large row with a NaN, +inf or no finite value is refused" {
    const alloc = std.testing.allocator;
    const logits = try alloc.alloc(u16, histogram_from);
    defer alloc.free(logits);
    var s = try Sampler.init(alloc, .{ .temperature = 1, .seed = 1 }, logits.len);
    defer s.deinit(alloc);
    for ([_]u16{ 0x7c00, 0x7c01, 0x7fff, 0xfc01, 0xffff }) |bad| {
        @memset(logits, 0);
        logits[77] = bad;
        try std.testing.expectError(error.ProtocolViolation, s.sample(logits));
    }
    @memset(logits, 0xfc00);
    try std.testing.expectError(error.ProtocolViolation, s.sample(logits));
}

test "end-of-generation ids are found in the sorted list" {
    const r = Request{ .sampler = undefined, .eog = &.{ 2, 106, 151645 } };
    try std.testing.expect(r.isEog(106) and r.isEog(151645) and !r.isEog(105));
}
