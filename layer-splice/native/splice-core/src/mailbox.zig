// mailbox.zig — LSP1 SPSC shared-memory mailbox, native Zig implementation.
//
// The record layout, seq ordering and spin/park contract are the frozen
// ABI in layer-splice/ABI.md §2-3, mirrored from native/lsp1.h. The C
// reference (lsp1.c) is not linked: it needs SDK headers on Darwin.
// lsp1.h arrives via translate-c (build.zig) so this file and the C impl
// can never disagree on flags/dtypes/layout.
const std = @import("std");
const os = @import("os_compat.zig");
pub const lsp1 = @import("lsp1");

// Header field offsets (ABI.md §2).
const OFF_MAGIC: usize = 0;
const OFF_ABI: usize = 4;
const OFF_DTYPE: usize = 8;
const OFF_NDIM: usize = 12;
const OFF_CAP: usize = 16;
const OFF_NAME: usize = 24;
const OFF_W_WAITERS: usize = 48;
const OFF_R_WAITERS: usize = 52;
const OFF_PROGRESS: usize = 56;
const OFF_WSEQ: usize = 64;
const OFF_RSEQ: usize = 128;
const OFF_SHAPE: usize = 192;
const OFF_FLAGS: usize = 204;
const HEADER: usize = lsp1.LSP1_HEADER_SIZE;

pub const FLAG_END: u32 = lsp1.LSP1_END_OF_SESSION;
pub const FLAG_SEND_LOGITS: u32 = lsp1.LSP1_SEND_LOGITS;
pub const FLAG_EXPORT_KV: u32 = lsp1.LSP1_EXPORT_KV;
pub const FLAG_VERIFY: u32 = lsp1.LSP1_VERIFY;
pub const FLAG_COMMIT: u32 = lsp1.LSP1_COMMIT;
pub const FLAG_DRAFT: u32 = lsp1.LSP1_DRAFT;
pub const FLAG_RESET: u32 = lsp1.LSP1_RESET;
pub const FLAG_NEXT_COMPANION: u32 = lsp1.LSP1_NEXT_COMPANION; // second record: post-attn residuals

pub const DTYPE_FP16: u32 = lsp1.LSP1_DTYPE_FP16;
pub const DTYPE_BF16: u32 = lsp1.LSP1_DTYPE_BF16;
pub const DTYPE_FP32: u32 = lsp1.LSP1_DTYPE_FP32;
pub const DTYPE_U32: u32 = lsp1.LSP1_DTYPE_U32;

const SPIN_NS: u64 = lsp1.LSP1_SPIN_NS;

fn nowNs() i128 {
    return os.nowNs();
}

fn sleepNs(ns: u64) void {
    os.sleepNs(ns);
}

fn wWaiters(ch: *const Channel) *std.atomic.Value(u32) {
    return @ptrCast(@alignCast(ch.mm.ptr + OFF_W_WAITERS));
}
fn rWaiters(ch: *const Channel) *std.atomic.Value(u32) {
    return @ptrCast(@alignCast(ch.mm.ptr + OFF_R_WAITERS));
}
fn wseq(ch: *const Channel) *std.atomic.Value(u32) {
    return @ptrCast(@alignCast(ch.mm.ptr + OFF_WSEQ));
}
fn rseq(ch: *const Channel) *std.atomic.Value(u32) {
    return @ptrCast(@alignCast(ch.mm.ptr + OFF_RSEQ));
}
fn rd32(ch: *const Channel, off: usize) u32 {
    return std.mem.readInt(u32, ch.mm[off..][0..4], .little);
}
fn wr32(ch: *Channel, off: usize, v: u32) void {
    std.mem.writeInt(u32, ch.mm[off..][0..4], v, .little);
}

fn ulockTimeout(timeout_ns: ?u64) u32 {
    return os.ulockTimeout(timeout_ns);
}

fn dtypeSize(dt: u32) u64 {
    return switch (dt) {
        DTYPE_FP16, DTYPE_BF16 => 2,
        DTYPE_FP32, DTYPE_U32 => 4,
        else => 0,
    };
}

pub const Rec = struct {
    /// Raw payload view into shm (full capacity). `nbytes` is the
    /// shape-derived record size; callers needing a raw slot (FLAG_DRAFT)
    /// may slice payload directly.
    payload: []const u8,
    nbytes: u64,
    shape: [3]u32,
    flags: u32,
    dtype: u32,
};

pub const Channel = struct {
    mm: []align(std.heap.page_size_min) u8,
    mapping: os.MappedFile = .{},
    events: os.CrossProcessEvents = .{},
    capacity: u64,
    seen: u32 = 0,
    /// Absolute MONOTONIC budget shared by all produces in a request.
    produce_deadline_us: ?i128 = null,

    /// Spin LSP1_SPIN_NS for the seq word at `word` to differ from
    /// `still_eq`, then park on the STALE observed value until deadline
    /// (deadline_ns < 0 = forever). Same lost-wake-safe pattern as lsp1.c.
    fn spinOrPark(
        self: *Channel,
        is_write_seq: bool,
        word: *const std.atomic.Value(u32),
        waiters: *std.atomic.Value(u32),
        still_eq: u32,
        deadline_ns: i128,
    ) bool {
        return self.events.waitWord(is_write_seq, word, waiters, still_eq, deadline_ns, SPIN_NS);
    }

    fn mapFile(path: [*:0]const u8, capacity: u64, is_create: bool) !Channel {
        if (capacity > std.math.maxInt(i64) - HEADER) return error.Truncate;
        const path_slice = std.mem.span(path);
        var mapping = if (is_create)
            os.MappedFile.create(path_slice, HEADER + @max(capacity, 1), false) catch |err| return switch (err) {
                error.TruncateFailed => error.Truncate,
                else => error.Open,
            }
        else
            os.MappedFile.openExisting(path_slice, HEADER + 1) catch |err| return switch (err) {
                error.NotFound, error.FileTooSmall, error.NotReady => error.NotReady,
                error.StatFailed => error.Stat,
                else => error.Open,
            };
        errdefer mapping.close();

        var events = try os.CrossProcessEvents.open(path_slice);
        errdefer events.close();

        const ch = Channel{
            .mm = mapping.bytes,
            .mapping = mapping,
            .events = events,
            .capacity = if (is_create) capacity else mapping.bytes.len - HEADER,
        };
        if (!is_create) {
            const magic: *const std.atomic.Value(u32) = @ptrCast(@alignCast(ch.mm.ptr + OFF_MAGIC));
            if (magic.load(.acquire) != lsp1.LSP1_MAGIC) return error.NotReady;
        }
        return ch;
    }

    /// Producer side: create/truncate `path`, write header, MAGIC last.
    pub fn create(path: [:0]const u8, name: []const u8, capacity: u64, dtype: u32, ndim: u32) !Channel {
        var ch = try mapFile(path, capacity, true);
        wr32(&ch, OFF_DTYPE, dtype);
        wr32(&ch, OFF_NDIM, ndim);
        @memset(ch.mm[OFF_NAME..][0..24], 0);
        @memcpy(ch.mm[OFF_NAME..][0..@min(name.len, 23)], name[0..@min(name.len, 23)]);
        wr32(&ch, OFF_PROGRESS, 0);
        wr32(&ch, OFF_W_WAITERS, 0);
        wr32(&ch, OFF_R_WAITERS, 0);
        std.mem.writeInt(u64, ch.mm[OFF_CAP..][0..8], capacity, .little);
        wr32(&ch, OFF_ABI, lsp1.LSP1_ABI_VERSION);
        const mg: *std.atomic.Value(u32) = @ptrCast(@alignCast(ch.mm.ptr + OFF_MAGIC));
        mg.store(lsp1.LSP1_MAGIC, .release); // last: header complete
        return ch;
    }

    /// Size and publication must refer to the same opened file.
    pub fn open(path: [:0]const u8, skip_existing: bool, timeout_s: f64) !Channel {
        const deadline: i128 = nowNs() + @as(i128, @intFromFloat(timeout_s * 1e9));
        while (true) {
            var ch = mapFile(path, 0, false) catch |err| {
                if (err != error.NotReady) return err;
                if (nowNs() >= deadline) return error.Timeout;
                sleepNs(std.time.ns_per_ms);
                continue;
            };
            ch.seen = (if (skip_existing) wseq(&ch) else rseq(&ch)).load(.acquire);
            return ch;
        }
    }

    pub fn dtypeCode(ch: *const Channel) u32 {
        return rd32(ch, OFF_DTYPE);
    }

    pub fn close(ch: *Channel) void {
        ch.events.close();
        ch.mapping.close();
        ch.mm = &.{};
    }

    /// Publish one record. Single-slot backpressure: block until the
    /// consumer acked the previous write.
    pub fn produce(ch: *Channel, payload: []const u8, shape: [3]u32, flags: u32, end: bool) !u32 {
        if (payload.len > ch.capacity) return error.RecordTooBig;
        const deadline: i128 = if (ch.produce_deadline_us) |dl| dl * 1000 else -1;
        while (true) {
            const w = wseq(ch).load(.acquire);
            const r = rseq(ch).load(.acquire);
            if (r == w) break;
            if (!ch.spinOrPark(false, rseq(ch), rWaiters(ch), r, deadline)) return error.Timeout;
        }
        const seq = wseq(ch).load(.acquire) + 1;
        wr32(ch, OFF_SHAPE + 0, shape[0]);
        wr32(ch, OFF_SHAPE + 4, shape[1]);
        wr32(ch, OFF_SHAPE + 8, shape[2]);
        wr32(ch, OFF_NDIM, if (shape[2] != 0) 3 else if (shape[1] != 0) 2 else if (shape[0] != 0) 1 else 0);
        wr32(ch, OFF_FLAGS, flags | (if (end) FLAG_END else 0));
        @memcpy(ch.mm[HEADER..][0..payload.len], payload);
        ch.events.publishAndWake(true, wseq(ch), wWaiters(ch), seq); // payload visible before seq
        return seq;
    }

    /// Wait for the next record (peek/ack then valid). timeout_s<0 = forever.
    pub fn wait(ch: *Channel, timeout_s: f64) !void {
        const deadline: i128 = if (timeout_s < 0) -1 else nowNs() + @as(i128, @intFromFloat(timeout_s * 1e9));
        if (!ch.spinOrPark(true, wseq(ch), wWaiters(ch), ch.seen, deadline)) return error.Timeout;
        ch.seen = wseq(ch).load(.acquire);
    }

    /// Zero-copy view of the current record (valid until ack()).
    pub fn peek(ch: *const Channel) Rec {
        const shape: [3]u32 = .{ rd32(ch, OFF_SHAPE), rd32(ch, OFF_SHAPE + 4), rd32(ch, OFF_SHAPE + 8) };
        var n: u64 = 1;
        for (shape) |d| {
            // Corrupt shape words (3 x u32) can overflow u64; nbytes clamps
            // to capacity anyway, so saturate on overflow instead of
            // tripping checked-arithmetic panics.
            if (d != 0) n = std.math.mul(u64, n, d) catch {
                n = ch.capacity;
                break;
            };
        }
        const dt = rd32(ch, OFF_DTYPE);
        var nb = std.math.mul(u64, n, dtypeSize(dt)) catch ch.capacity;
        if (nb > ch.capacity) nb = ch.capacity;
        return .{
            .payload = ch.mm[HEADER..][0..@intCast(ch.capacity)],
            .nbytes = nb,
            .shape = shape,
            .flags = rd32(ch, OFF_FLAGS),
            .dtype = dt,
        };
    }

    /// Copy the record into `dst` then ack. dst must fit rec.nbytes.
    pub fn consume(ch: *Channel, dst: []u8, shape: *[3]u32, flags: *u32, timeout_s: f64) !void {
        try ch.wait(timeout_s);
        const rec = ch.peek();
        if (rec.nbytes > dst.len) return error.RecordTooBig;
        shape.* = rec.shape;
        flags.* = rec.flags;
        @memcpy(dst[0..@intCast(rec.nbytes)], rec.payload[0..@intCast(rec.nbytes)]);
        ch.ack();
    }

    pub fn ack(ch: *Channel) void {
        ch.events.publishAndWake(false, rseq(ch), rWaiters(ch), ch.seen);
    }

    fn progressWord(ch: *const Channel) *std.atomic.Value(u32) {
        return @ptrCast(@alignCast(ch.mm.ptr + OFF_PROGRESS));
    }

    /// Prompt batches the producer has finished so far; stays 0 for one that does not report.
    pub fn progress(ch: *const Channel) u32 {
        return ch.progressWord().load(.acquire);
    }

    /// Producer side: say that a long prompt is still being read.
    pub fn noteProgress(ch: *Channel) void {
        _ = ch.progressWord().fetchAdd(1, .release);
    }
};

/// /dev/shm on Linux; /tmp on macOS; %TEMP% on Windows (LSP1_SHM_DIR overrides all) —
/// same mapping as lsp1.c / mailbox.py.
pub fn sessionDir(buf: []u8, session: []const u8) ![]u8 {
    var base_buf: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    const base = os.defaultShmDir(&base_buf);
    const path = try std.fmt.bufPrint(buf, "{s}/layersplice-{s}", .{ base, session });
    os.mkdir(path);
    return path;
}

pub fn channelPath(buf: []u8, session: []const u8, name: []const u8) ![]u8 {
    var d: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    const dir = try sessionDir(&d, session);
    return std.fmt.bufPrint(buf, "{s}/{s}.shm", .{ dir, name });
}

pub fn dtypeFromName(s: []const u8) !u32 {
    if (std.mem.eql(u8, s, "fp16")) return DTYPE_FP16;
    if (std.mem.eql(u8, s, "bf16")) return DTYPE_BF16;
    if (std.mem.eql(u8, s, "fp32")) return DTYPE_FP32;
    if (std.mem.eql(u8, s, "u32")) return DTYPE_U32;
    return error.BadDtype;
}

/// Create every channel in a "name:dtype:d0xd1x...;..." spec under
/// `session` (unlinks any stale file first). Mirrors the CLI --chans
/// format; used by the door's worker-respawn path to rebuild the
/// session's channels before reattaching.
fn createChannelEntry(alloc: std.mem.Allocator, session: []const u8, ent: []const u8) !void {
    var pbuf: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    var f = std.mem.tokenizeScalar(u8, ent, ':');
    const name = f.next() orelse return error.BadChanSpec;
    const dt = try dtypeFromName(f.next() orelse return error.BadChanSpec);
    const dspec = f.next() orelse return error.BadChanSpec;
    var cap: u64 = 1;
    var ndim: u32 = 0;
    var dit = std.mem.tokenizeScalar(u8, dspec, 'x');
    while (dit.next()) |d| {
        cap *= try std.fmt.parseInt(u64, d, 0);
        ndim += 1;
    }
    cap *= switch (dt) {
        DTYPE_FP16, DTYPE_BF16 => 2,
        else => 4,
    };
    const path = try channelPath(&pbuf, session, name);
    const pz = try alloc.dupeSentinel(u8, path, 0);
    defer alloc.free(pz);
    os.unlink(path);
    var ch = try Channel.create(pz, name, cap, dt, ndim);
    ch.close();
}

pub fn createChannelsSpec(alloc: std.mem.Allocator, session: []const u8, spec: []const u8) !void {
    var it = std.mem.tokenizeScalar(u8, spec, ';');
    while (it.next()) |ent| try createChannelEntry(alloc, session, ent);
}

/// Recreate only the `spec` entries whose channel name is in `names`.
/// Respawn uses this to reset just the crashed worker's pair — unlinking
/// another stage's channel would invalidate a live worker's mmap.
pub fn createChannelsNamed(alloc: std.mem.Allocator, session: []const u8, spec: []const u8, names: []const []const u8) !void {
    var it = std.mem.tokenizeScalar(u8, spec, ';');
    while (it.next()) |ent| {
        const ename = ent[0..(std.mem.indexOfScalar(u8, ent, ':') orelse
            return error.BadChanSpec)];
        for (names) |n| {
            if (std.mem.eql(u8, n, ename)) {
                try createChannelEntry(alloc, session, ent);
                break;
            }
        }
    }
}

/// Attach to an existing channel by name under `session`.
pub fn attachNamed(alloc: std.mem.Allocator, session: []const u8, name: []const u8, timeout_s: f64) !*Channel {
    var pbuf: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    const path = try channelPath(&pbuf, session, name);
    const pz = try alloc.dupeSentinel(u8, path, 0);
    const ch = try alloc.create(Channel);
    ch.* = try Channel.open(pz, false, timeout_s);
    return ch;
}

pub fn pathExists(path: [*:0]const u8) bool {
    return os.pathExists(std.mem.span(path));
}

/// Do not publish to a slot whose reader failed during model loading.
pub fn waitReady(child: *std.process.Child, path: ?[:0]const u8, timeout_s: f64) !void {
    const deadline = nowNs() + @as(i128, @intFromFloat(timeout_s * 1e9));
    while (true) {
        if (os.childHasExited(child)) return error.WorkerExited;
        if (path) |p| {
            if (pathExists(p)) return;
            if (nowNs() >= deadline) return error.WorkerNotReady;
        } else if (nowNs() >= deadline) return;
        sleepNs(10 * std.time.ns_per_ms);
    }
}

test "only an absent ulock deadline means forever" {
    try std.testing.expectEqual(0, ulockTimeout(null));
    try std.testing.expectEqual(1, ulockTimeout(1));
    try std.testing.expectEqual(1, ulockTimeout(999));
    try std.testing.expectEqual(0xffffffff, ulockTimeout(std.math.maxInt(u64)));
}

test "open waits for publication, not just ftruncate" {
    var tbuf: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    var buf: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&buf, "{s}/lsp-publish-{d}-{d}", .{ os.tempDir(&tbuf), os.getpid(), nowNs() }, 0);
    var ch = try Channel.mapFile(path, 4, true);
    defer os.unlink(path);
    defer ch.close();
    try std.testing.expectError(error.Timeout, Channel.open(path, false, 0.002));
    const writer = struct {
        fn publish(channel: *Channel) void {
            sleepNs(5 * std.time.ns_per_ms);
            wr32(channel, OFF_DTYPE, DTYPE_U32);
            const magic: *std.atomic.Value(u32) = @ptrCast(@alignCast(channel.mm.ptr + OFF_MAGIC));
            magic.store(lsp1.LSP1_MAGIC, .release);
        }
    };
    const thread = try std.Thread.spawn(.{}, writer.publish, .{&ch});
    defer thread.join();
    var reader = try Channel.open(path, false, 1);
    defer reader.close();
    try std.testing.expectEqual(DTYPE_U32, rd32(&reader, OFF_DTYPE));
}

test "replacement consumer resumes from the last ack, not sequence zero" {
    var tbuf: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    var buf: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&buf, "{s}/lsp-resume-{d}-{d}", .{ os.tempDir(&tbuf), os.getpid(), nowNs() }, 0);
    var prod = try Channel.create(path, "resume", 4, DTYPE_U32, 3);
    defer os.unlink(path);
    defer prod.close();
    _ = try prod.produce("prev", .{ 1, 1, 1 }, 0, false);
    var first = try Channel.open(path, false, 1);
    try first.wait(1);
    first.ack();
    first.close();
    var replacement = try Channel.open(path, false, 1);
    defer replacement.close();
    try std.testing.expectError(error.Timeout, replacement.wait(0.01));
}

test "progress is the word at offset 56, and nothing else in the header moves" {
    var tbuf: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    var buf: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&buf, "{s}/lsp-progress-{d}-{d}", .{ os.tempDir(&tbuf), os.getpid(), nowNs() }, 0);
    var ch = try Channel.create(path, "progress", 4, DTYPE_U32, 3);
    defer os.unlink(path);
    defer ch.close();
    var want: [HEADER]u8 = undefined;
    @memcpy(&want, ch.mm[0..HEADER]);
    // As lsp1_progress() writes it (test_lsp1py.py pins the C side to the same offset).
    std.mem.writeInt(u32, ch.mm[56..60], 41, .little);
    try std.testing.expectEqual(41, ch.progress());
    ch.noteProgress();
    std.mem.writeInt(u32, want[56..60], 42, .little);
    try std.testing.expectEqualSlices(u8, &want, ch.mm[0..HEADER]);
}

test "dtypeFromName maps the --chans vocabulary" {
    try std.testing.expectEqual(DTYPE_U32, try dtypeFromName("u32"));
    try std.testing.expectEqual(DTYPE_FP16, try dtypeFromName("fp16"));
    try std.testing.expectEqual(DTYPE_BF16, try dtypeFromName("bf16"));
    try std.testing.expectEqual(DTYPE_FP32, try dtypeFromName("fp32"));
    try std.testing.expectError(error.BadDtype, dtypeFromName("i8"));
}

test "createChannelsSpec rejects malformed specs before creating files" {
    const alloc = std.testing.allocator;
    try std.testing.expectError(error.BadChanSpec, createChannelsSpec(alloc, "zt-noexist", "nocolon"));
    try std.testing.expectError(error.BadDtype, createChannelsSpec(alloc, "zt-noexist", "a:bogus:1x1"));
    try std.testing.expectError(error.InvalidCharacter, createChannelsSpec(alloc, "zt-noexist", "a:u32:1xQ"));
}

test "channelPath composes the session shm path" {
    var b: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    const p = try channelPath(&b, "sess1", "drv2a");
    try std.testing.expect(std.mem.endsWith(u8, p, "layersplice-sess1/drv2a.shm"));
}

test "sessionDir honors LSP1_SHM_DIR on every OS" {
    var tbuf: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    var root_buf: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    const root = try std.fmt.bufPrintSentinel(&root_buf, "{s}/ns-test-shm", .{os.tempDir(&tbuf)}, 0);
    os.setEnv("LSP1_SHM_DIR", root);
    defer os.unsetEnv("LSP1_SHM_DIR");
    var b: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    const p = try sessionDir(&b, "envsess");
    var exp_buf: [lsp1.LSP1_PATH_MAX]u8 = undefined;
    const expected = try std.fmt.bufPrint(&exp_buf, "{s}/layersplice-envsess", .{root});
    try std.testing.expectEqualStrings(expected, p);
    os.rmdir(p);
}

test "peek saturates nbytes on a corrupt shape product" {
    const mm = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), HEADER + 256);
    defer std.heap.page_allocator.free(mm);
    var ch = Channel{ .mm = mm, .capacity = 256 };
    wr32(&ch, OFF_SHAPE, 0xFFFFFFFF);
    wr32(&ch, OFF_SHAPE + 4, 0xFFFFFFFF);
    wr32(&ch, OFF_SHAPE + 8, 0xFFFFFFFF);
    wr32(&ch, OFF_DTYPE, DTYPE_FP32);
    const rec = ch.peek();
    try std.testing.expectEqual(@as(u64, 256), rec.nbytes);
}
