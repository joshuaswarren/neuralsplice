//! CPU-side token-history proposals for splice-core's speculative verifier.
//! Matches are exact u32 token sequences; proposals borrow the input storage.
const std = @import("std");

/// Like std.mem.findLast, but scan u32 token positions in reverse SIMD blocks.
/// Only candidates with both matching edge tokens reach the interior compare.
fn findLast(haystack: []const u32, needle: []const u32) ?usize {
    if (needle.len > haystack.len) return null;
    if (needle.len == 0) return haystack.len;
    const last = needle.len - 1;
    var end = haystack.len - last; // exclusive candidate start index
    const lanes = std.simd.suggestVectorLength(u32) orelse 1;
    if (lanes > 1) {
        const V = @Vector(lanes, u32);
        const low: V = @splat(needle[0]);
        const high: V = @splat(needle[last]);
        const no_match: @Vector(lanes, bool) = @splat(false);
        while (end >= lanes) {
            end -= lanes;
            const starts: V = haystack[end..][0..lanes].*;
            var matches = starts == low;
            if (last != 0) {
                const ends: V = haystack[end + last ..][0..lanes].*;
                matches = @select(bool, matches, ends == high, no_match);
            }
            if (std.simd.lastTrue(matches)) |lane| {
                var at = end + @as(usize, lane);
                if (last < 2 or std.mem.eql(u32, haystack[at + 1 .. at + last], needle[1..last])) return at;
                // Edge collisions are uncommon. Finish this one block in
                // scalar order rather than mutating a runtime boolean lane.
                while (at > end) {
                    at -= 1;
                    if (std.mem.eql(u32, haystack[at..][0..needle.len], needle)) return at;
                }
            }
        }
    }
    while (end > 0) {
        end -= 1;
        if (std.mem.eql(u32, haystack[end..][0..needle.len], needle)) return end;
    }
    return null;
}

/// Longest suffix first; for ties keep the newest prior occurrence. The
/// matching span may overlap the current suffix but must have a continuation.
/// Use the returned slice before appending to or rewinding the history.
pub fn ngramDraft(history: []const u32, k: usize, max_n: usize) []const u32 {
    var n = @min(max_n, history.len -| 2);
    while (n > 0) : (n -= 1) {
        const at = findLast(history[0 .. history.len - 1], history[history.len - n ..]) orelse continue;
        const continuation = history[at + n ..];
        return continuation[0..@min(continuation.len, k)];
    }
    return &.{};
}

/// Borrow a known continuation until the next target commit; never match the suffix itself.
pub fn historyContinuation(history: []const u32, n: usize) []const u32 {
    const tail = history[history.len -| 8192..];
    if (tail.len <= n) return &.{};
    const at = findLast(tail[0 .. tail.len - 1], tail[tail.len - n ..]) orelse return &.{};
    return tail[at + n ..];
}

/// Search only immutable prompt tokens. The target still verifies every proposed row.
pub fn promptContinuation(prompt: []const u32, generated: []const u32) []const u32 {
    const n = 8;
    if (generated.len < n or prompt.len <= n) return &.{};
    const tail = prompt[prompt.len -| 8192..];
    const at = findLast(tail, generated[generated.len - n ..]) orelse return &.{};
    return tail[at + n ..];
}

fn referenceNgram(history: []const u32, k: usize, max_n: usize) []const u32 {
    var n = @min(max_n, history.len -| 2);
    while (n > 0) : (n -= 1) {
        const suffix = history[history.len - n ..];
        var i = history.len - n;
        while (i > 0) {
            i -= 1;
            if (std.mem.eql(u32, history[i..][0..n], suffix)) return history[i + n .. @min(i + n + k, history.len)];
        }
    }
    return &.{};
}

test "reverse search tests interior equality and selects the newest exact hit" {
    var haystack: [257]u32 = @splat(97);
    @memcpy(haystack[21..25], &[_]u32{ 1, 2, 3, 4 });
    @memcpy(haystack[201..205], &[_]u32{ 1, 2, 3, 4 });
    @memcpy(haystack[253..257], &[_]u32{ 1, 7, 3, 4 });
    try std.testing.expectEqual(@as(?usize, 201), findLast(&haystack, &.{ 1, 2, 3, 4 }));
    try std.testing.expectEqual(@as(?usize, 21), findLast(haystack[0..201], &.{ 1, 2, 3, 4 }));
    try std.testing.expectEqual(@as(?usize, 256), findLast(&haystack, &.{4}));
    try std.testing.expectEqual(@as(?usize, null), findLast(&haystack, &.{ 1, 7, 2, 4 }));
}

test "findLast and ngram agree with the prior scalar search across lengths and tails" {
    var rng = std.Random.DefaultPrng.init(1701);
    const rand = rng.random();
    var data: [541]u32 = undefined;
    var needle: [15]u32 = undefined;
    for (0..2400) |i| {
        const n = i * 47 % data.len;
        const hist = data[0..n];
        for (hist) |*token| token.* = rand.int(u32) % (2 + @as(u32, @intCast(i % 23)));
        const m = i * 7 % needle.len;
        const key = needle[0..m];
        for (key) |*token| token.* = rand.int(u32) % (2 + @as(u32, @intCast(i % 23)));
        try std.testing.expectEqual(std.mem.findLast(u32, hist, key), findLast(hist, key));
        const k = i % 20;
        const ngram = i % 10;
        try std.testing.expectEqualSlices(u32, referenceNgram(hist, k, ngram), ngramDraft(hist, k, ngram));
    }
}

test "ngram prefers a longer older hit, lends storage, and permits suffix overlap" {
    const hist = [_]u32{ 1, 2, 3, 71, 8, 2, 3, 72, 1, 2, 3 };
    const longest = ngramDraft(&hist, 2, 3);
    try std.testing.expectEqualSlices(u32, &.{ 71, 8 }, longest);
    try std.testing.expectEqual(@intFromPtr(&hist[3]), @intFromPtr(longest.ptr));
    try std.testing.expectEqualSlices(u32, &.{72}, ngramDraft(&hist, 1, 2));
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, ngramDraft(&.{ 1, 2, 1, 2, 1, 2 }, 8, 3));
}

test "history and prompt use the prior exact windows and continuation rules" {
    try std.testing.expectEqual(0, historyContinuation(&.{ 1, 2, 1, 2 }, 3).len);
    try std.testing.expectEqualSlices(u32, &.{ 4, 1, 2, 3 }, historyContinuation(&.{ 1, 2, 3, 4, 1, 2, 3 }, 3));
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    try std.testing.expectEqualSlices(u32, prompt[8..], promptContinuation(&prompt, prompt[0..8]));
    try std.testing.expectEqual(0, promptContinuation(&prompt, prompt[0..7]).len);
    try std.testing.expectEqual(0, promptContinuation(&prompt, &.{ 1, 2, 3, 0, 5, 6, 7, 8 }).len);
    try std.testing.expectEqual(0, promptContinuation(&prompt, prompt[3..]).len);
    var long: [8208]u32 = @splat(91);
    @memcpy(long[15..23], prompt[0..8]);
    @memcpy(long[long.len - 8 ..], prompt[0..8]);
    try std.testing.expectEqual(0, historyContinuation(&long, 8).len);
    try std.testing.expectEqual(0, promptContinuation(&long, prompt[0..8]).len);
}
