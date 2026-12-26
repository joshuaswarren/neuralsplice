//! Matched ABBA for the splice-core SEND_LOGITS sampler (not model tok/s).
//! The base_sampling module must be the exact base commit's sampling.zig.
const std = @import("std");
const base = @import("base_sampling");
const candidate = @import("sampling.zig");
const clock = @import("os_compat.zig");

const row_count = 8;
const draws = 40;
const cycles = 5;
const Shape = enum { head, diffuse, gaussian };
const Params = struct { label: []const u8, vocab: usize, temperature: f64, top_p: f64, shape: Shape = .head };
const Sample = struct { ns_per_draw: f64, checksum: u64 };

fn newRows(alloc: std.mem.Allocator, c: Params) ![]u16 {
    const rows = try alloc.alloc(u16, c.vocab * row_count);
    var rng = std.Random.DefaultPrng.init(781);
    const random = rng.random();
    for (0..row_count) |r| {
        for (rows[r * c.vocab ..][0..c.vocab], 0..) |*out, i| {
            const u = random.float(f64);
            // Spread a concentrated head over the vocabulary, rather than
            // handing the sorter an already ordered range of hot token IDs.
            const head = (i * 277 + r * 313) % c.vocab < c.vocab / 100;
            const logit = switch (c.shape) {
                .diffuse => -0.5 * u,
                .head => if (head) -2.0 * u else -6.0 - 7.0 * u,
                // Values around zero, where fp16 is finest: the most distinct values per row.
                .gaussian => 2.5 * random.floatNorm(f64) + if ((i * 277 + r * 313) % c.vocab < 16) 8 + 4 * u else 0,
            };
            const half: f16 = @floatCast(logit);
            out.* = @bitCast(half);
        }
    }
    return rows;
}

fn checkTokens(alloc: std.mem.Allocator, rows: []const u16, c: Params) !void {
    for ([_]u64{ 7, 319, 1234 }) |seed| {
        var a = try base.Sampler.init(alloc, .{ .temperature = c.temperature, .top_p = c.top_p, .seed = seed }, c.vocab);
        defer a.deinit(alloc);
        var b = try candidate.Sampler.init(alloc, .{ .temperature = c.temperature, .top_p = c.top_p, .seed = seed }, c.vocab);
        defer b.deinit(alloc);
        for (0..draws) |i| {
            const row = rows[(i % row_count) * c.vocab ..][0..c.vocab];
            if (try a.sample(row) != try b.sample(row)) return error.SeededTokenMismatch;
        }
    }
}

fn run(comptime Sampler: type, alloc: std.mem.Allocator, rows: []const u16, c: Params) !Sample {
    var sampler = try Sampler.init(alloc, .{ .temperature = c.temperature, .top_p = c.top_p, .seed = 17 }, c.vocab);
    defer sampler.deinit(alloc);
    for (0..row_count) |r| _ = try sampler.sample(rows[r * c.vocab ..][0..c.vocab]);
    var checksum: u64 = 0;
    const start = clock.nowNs();
    for (0..draws) |i| {
        const tok = try sampler.sample(rows[(i % row_count) * c.vocab ..][0..c.vocab]);
        checksum = 31 *% checksum +% @as(u64, tok);
    }
    return .{ .ns_per_draw = @as(f64, @floatFromInt(clock.nowNs() - start)) / draws, .checksum = checksum };
}

fn benchmark(alloc: std.mem.Allocator, c: Params) !void {
    const rows = try newRows(alloc, c);
    defer alloc.free(rows);
    try checkTokens(alloc, rows, c);
    var ratios: [cycles]f64 = undefined;
    std.debug.print("\n{s}: V={d}, temperature={d:.2}, top_p={d:.2}, {d} seeded parity draws\n", .{
        c.label, c.vocab, c.temperature, c.top_p, 3 * draws,
    });
    for (&ratios, 0..) |*ratio, i| {
        const a0 = try run(base.Sampler, alloc, rows, c);
        const b0 = try run(candidate.Sampler, alloc, rows, c);
        const b1 = try run(candidate.Sampler, alloc, rows, c);
        const a1 = try run(base.Sampler, alloc, rows, c);
        if (a0.checksum != b0.checksum or a0.checksum != b1.checksum or a0.checksum != a1.checksum) {
            return error.BenchmarkTokenMismatch;
        }
        ratio.* = (a0.ns_per_draw + a1.ns_per_draw) / (b0.ns_per_draw + b1.ns_per_draw);
        std.debug.print("  cycle {d} ms/draw ABBA: {d:.4} {d:.4} {d:.4} {d:.4}\n", .{
            i + 1, a0.ns_per_draw / 1e6, b0.ns_per_draw / 1e6, b1.ns_per_draw / 1e6, a1.ns_per_draw / 1e6,
        });
    }
    std.mem.sort(f64, &ratios, {}, struct {
        fn less(_: void, a: f64, b: f64) bool {
            return a < b;
        }
    }.less);
    const paired = ratios[cycles / 2];
    std.debug.print("  median paired speedup: {d:.3}x ({d:.1}% less sampler time)\n", .{
        paired, 100 * (1 - 1 / paired),
    });
}

pub fn main() !void {
    for ([_]Params{
        .{ .label = "concentrated 152K", .vocab = 151936, .temperature = 1.0, .top_p = 0.95 },
        .{ .label = "concentrated 248K", .vocab = 248320, .temperature = 0.8, .top_p = 0.9 },
        .{ .label = "diffuse control", .vocab = 151936, .temperature = 1.0, .top_p = 0.95, .shape = .diffuse },
        .{ .label = "gaussian 152K", .vocab = 151936, .temperature = 0.7, .top_p = 0.95, .shape = .gaussian },
        .{ .label = "gaussian 32K", .vocab = 32000, .temperature = 0.7, .top_p = 0.95, .shape = .gaussian },
        .{ .label = "no nucleus control", .vocab = 151936, .temperature = 1.0, .top_p = 1.0 },
    }) |c| try benchmark(std.heap.page_allocator, c);
}
