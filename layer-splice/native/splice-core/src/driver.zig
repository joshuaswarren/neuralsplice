// driver.zig — the hot outer loop: feed token-id records, drain argmax
// records, plus the lossless speculative verify/commit cycle. Ports
// ls_bench.run_pipeline / run_spec_pipeline / ModelDrafter / ngram_draft
// wire-for-wire; no Python, no GIL, no asyncio on the hot path.
//
// Hooks let the door stream per-token output (SSE), a coherence
// watchdog observe token + draft-acceptance signals, and a wall-clock deadline
// stop generation early — all off the default path.
const std = @import("std");
const os = @import("os_compat.zig");
const mailbox = @import("mailbox.zig");
const coherence = @import("coherence.zig");
const telemetry = @import("telemetry.zig");
const metacontroller = @import("metacontroller.zig");
const component_router = @import("component_router.zig");
const sampling = @import("sampling.zig");
const Channel = mailbox.Channel;
const FLAG = mailbox;

pub const TargetChannels = struct {
    in_ch: *Channel,
    out_ch: *Channel,
};

fn nowUs() i128 {
    return os.nowUs();
}

/// Worker-side counters of one MANAGED round, in the record order lsp1.h fixes.
pub const ManagedStats = extern struct {
    offered: u32,
    accepted: u32,
    rows: u32,
    draft_us: u32,
    verify_us: u32,
    commit_us: u32,

    /// The reply must be the round it describes: at most k proposals, and one
    /// target token past every accepted one.
    fn check(self: ManagedStats, k: usize, emitted: usize) !void {
        if (self.offered > k or self.accepted > self.offered or emitted != self.accepted + 1 or
            self.rows < emitted or self.rows > self.offered + 1) return error.ProtocolViolation;
    }
};

pub const ManagedTotals = struct {
    rounds: u64 = 0,
    drafted: u64 = 0, // rounds in which the drafter offered something
    rows: u64 = 0,
    draft_us: u64 = 0,
    verify_us: u64 = 0,
    commit_us: u64 = 0,

    pub fn add(self: *ManagedTotals, o: ManagedTotals) void {
        self.rounds += o.rounds;
        self.drafted += o.drafted;
        self.rows += o.rows;
        self.draft_us += o.draft_us;
        self.verify_us += o.verify_us;
        self.commit_us += o.commit_us;
    }
};

/// Neural Reflex for managed decode: skip a draft that keeps losing to a plain step, and try it
/// again at growing intervals. It stays out of the way of a draft that pays: nothing is priced, and
/// no round is spent on it, until the proposals accepted fall short of one a round. Then one plain
/// step is priced and every draft round is charged what it cost beyond the tokens it emitted. A
/// change of row count costs the target a few milliseconds of re-warming, which that charge
/// includes. K only shapes the proposal; every emitted token is still the target's argmax.
/// Constants chosen on the held-out survey in receipts/2026-12-16-gb10-dflash2-base-quiet.
pub const ManagedReflex = struct {
    const shortfall_limit: f32 = 3; // accepted proposals short of one a round before a plain step is priced
    const debt_limit: f32 = 5; // plain steps a priced draft may lose before it is skipped
    pub const cool_first: u32 = 4; // plain rounds after that; doubles to cool_cap while the next draft loses too
    const cool_cap: u32 = 32;
    const newest: f32 = 0.25; // weight of the newest plain step in its price

    plain_us: f32 = 0, // a round without a draft; 0 until one is priced
    shortfall: f32 = 0, // unpriced, never below zero
    debt: f32 = 0, // plain steps lost to drafting, never below zero
    seen: u32 = 0,
    cool: u32 = 0,
    cool_len: u32 = cool_first,
    price: bool = false, // the next round is a plain step, to be priced

    /// Proposals to ask for this round: `ceiling` or none. Call once per round.
    pub fn pick(self: *ManagedReflex, ceiling: usize) usize {
        if (ceiling == 0 or self.price) return 0;
        if (self.cool > 0) {
            self.cool -= 1;
            return 0;
        }
        return ceiling;
    }

    /// A new request keeps the learned price, debt and cooldown length but restarts
    /// the round count, so its first plain step is again the unpriced warm-up. The
    /// cooldown left over from the last request is cut to cool_first: a new prompt may
    /// be one the draft pays on, so it probes within cool_first rounds instead of
    /// sitting out up to cool_cap. A draft that still loses parks again after that probe.
    pub fn beginRequest(self: *ManagedReflex) void {
        self.seen = 0;
        self.cool = @min(self.cool, cool_first);
    }

    /// The worker's counters for the round `pick` just sized.
    pub fn observe(self: *ManagedReflex, st: ManagedStats) void {
        self.seen += 1;
        const verify: f32 = @floatFromInt(@as(u64, st.verify_us) + st.commit_us);
        if (st.offered == 0) {
            // A plain step, asked for or not. The one after the prefill carries its warm-up: not a price.
            if (self.seen == 1) return;
            self.plain_us = if (self.plain_us == 0) verify else self.plain_us + newest * (verify - self.plain_us);
            if (!self.price) return;
            // Priced on suspicion: the draft starts half way to being skipped.
            self.price = false;
            self.debt = debt_limit / 2;
            return;
        }
        const accepted: f32 = @floatFromInt(st.accepted);
        if (self.plain_us == 0) {
            // shortcut: unpriced while a proposal a round lands, which pays where a draft round costs under two
            // plain steps (1.8 on the GB10); price at a fixed round on a host where VERIFY rows cost more.
            self.shortfall = @max(0, self.shortfall + 1 - accepted);
            if (self.shortfall > shortfall_limit) self.price = true;
            return;
        }
        // What the round cost beyond the tokens it emitted, in plain steps.
        const loss = (@as(f32, @floatFromInt(st.draft_us)) + verify) / self.plain_us - (accepted + 1);
        if (loss < 0) self.cool_len = cool_first;
        self.debt = @max(0, self.debt + loss);
        if (self.debt <= debt_limit) return;
        // Skip, and stay one losing round away from skipping again.
        self.cool = self.cool_len;
        self.cool_len = @min(self.cool_len * 2, cool_cap);
        self.debt = debt_limit;
    }
};

pub const Stats = struct {
    managed: ManagedTotals = .{},
    t_prefill_s: f64 = 0,
    t_decode_s: f64 = 0,
    offered: usize = 0,
    accepted: usize = 0,
    n_ingest: usize = 0,
    ingest_ms: f64 = 0,
    stopped_early: bool = false,
    stopped: bool = false, // model EOG or matched user stop
    sampled: bool = false,
    terminal_id: ?u32 = null, // verified model EOG, never sent to the text sink
    spec_disabled: bool = false,
    watch_events: usize = 0,
    anchor_len: usize = 0,
    // Astra #8 copy-span telemetry: rounds seen, accepted-depth histogram,
    // rollback cost, and the losing-round abort streak.
    spec_rounds: usize = 0,
    survial_hist: [17]usize = @splat(0),
    rollback_us: i128 = 0,
    abort_streak: usize = 0,
    // Per target-arm attribution for door-side per-engine telemetry
    // Committed tokens, offered/accepted drafts and net
    // decode time per engine arm. Arm 0 is the primary worker, arm 1 the
    // router's alternate.
    arm_toks: [component_router.MAX_ENGINES]u32 = @splat(0),
    arm_offered: [component_router.MAX_ENGINES]u32 = @splat(0),
    arm_accepted: [component_router.MAX_ENGINES]u32 = @splat(0),
    arm_decode_us: [component_router.MAX_ENGINES]u64 = @splat(0),
    last_arm: u8 = 0,
    arm_switches: usize = 0,
    // Greedy-parity probes (trace mode only): rounds where the target
    // argmax probe confirmed the splice path is lossless vs rounds where
    // it disagreed.
    parity_probes: usize = 0,
    parity_fails: usize = 0,

    pub fn finishReason(self: Stats) []const u8 {
        return if (self.stopped) "stop" else "length";
    }

    /// Committed IDs per microsecond of decode: accepted drafts plus the
    /// one target token every round commits.
    pub fn committedPerUs(self: Stats) f64 {
        if (self.t_decode_s <= 0) return 0;
        return @as(f64, @floatFromInt(self.accepted + self.spec_rounds)) / (self.t_decode_s * 1e6);
    }
};

/// CurveK-style instant abort: after this many consecutive full-reject
/// rounds the next round skips drafting (K=0 path, already lossless).
pub const losing_abort_streak: usize = 2;

/// Record one verify round: depth histogram + losing-streak update.
fn observeSpecRound(stats: *Stats, draft_len: usize, m: usize) void {
    stats.spec_rounds += 1;
    stats.survial_hist[@min(m, stats.survial_hist.len - 1)] += 1;
    stats.abort_streak = if (draft_len > 0 and m == 0) stats.abort_streak + 1 else 0;
}

/// Per-token observer (SSE deltas, watchdog feeds, callers' metrics).
/// emit() returning false stops generation at the next boundary.
pub const StepSink = struct {
    ctx: *anyopaque,
    emit: *const fn (ctx: *anyopaque, tok: u32, piece: ?[]const u8) anyerror!bool,
};

/// Whether whoever asked for this generation still wants it (the door: has the client hung up?).
pub const Cancel = struct {
    ctx: *anyopaque,
    gone: *const fn (ctx: *anyopaque) bool,
};

/// A request deadline that waits for the prompt. `--timeout` is meant to catch a worker that stopped
/// working, but a 240K-token prompt can take longer than that to read. A worker bumps its output
/// channel's progress word after each prompt batch (ABI.md §2). A wait that runs out renews the
/// deadline if the word has moved since the last renewal, and so does the end of the prompt, so the
/// answer gets the full budget. A stalled worker is caught within two budgets. A worker that never
/// reports keeps the fixed deadline.
pub const Lease = struct {
    deadline_us: i128,
    budget_us: i128,
    /// Output channels of every worker that reads the prompt: the target, a separate drafter and an
    /// alternate target. Each reports on its own channel, and a wait on one may be behind another.
    outs: [3]?*const Channel,
    /// Input channels whose produces share this deadline.
    inputs: [3]?*Channel = @splat(null),
    seen: u32 = 0,

    pub fn init(deadline_us: i128, budget_us: i128, outs: [3]?*const Channel) Lease {
        var lease = Lease{ .deadline_us = deadline_us, .budget_us = budget_us, .outs = outs };
        lease.seen = lease.progress();
        return lease;
    }

    fn progress(self: *const Lease) u32 {
        var sum: u32 = 0;
        for (self.outs) |out| if (out) |ch| {
            sum +%= ch.progress();
        };
        return sum;
    }

    fn renew(self: *Lease) bool {
        const now = self.progress();
        if (now == self.seen) return false;
        self.seen = now;
        self.deadline_us = nowUs() + self.budget_us;
        for (self.inputs) |input| if (input) |ch| {
            ch.produce_deadline_us = self.deadline_us;
        };
        return true;
    }
};

/// Optional pipeline behavior knobs. Zero-valued = current behavior.
pub const Hooks = struct {
    suffix: ?*component_router.ComponentRouter = null,
    sink: ?*const StepSink = null,
    stop_on_eog: bool = false,
    watch: ?*coherence.Watchdog = null,
    /// Honor watchdog interventions (COMMIT-trim rollback, spec kill)
    /// instead of only recording them.
    intervene: bool = false,
    /// MONOTONIC µs deadline; the loop stops early past it.
    deadline_us: ?i128 = null,
    /// Replaces `deadline_us` with one the worker's prompt progress renews.
    lease: ?*Lease = null,
    /// In-process stage schedule. Null keeps the single-slot channel interleave.
    chunk_pipe: ?*ChunkPipe = null,
    /// Optional stamps for the channel interleave. Null keeps the hot path quiet.
    live_trace: ?*LiveTrace = null,
    /// Asked between rounds, when no record is in flight: true ends the request with error.ClientGone.
    cancel: ?Cancel = null,

    fn pieceFlag(self: *const Hooks) u32 {
        return if (self.sink != null) mailbox.lsp1.LSP1_WANT_PIECES else 0;
    }

    fn deadline(self: *const Hooks) ?i128 {
        return if (self.lease) |l| l.deadline_us else self.deadline_us;
    }

    /// The prompt is read: the answer gets the full budget if reading it took long enough to report.
    fn promptDone(self: *const Hooks) void {
        if (self.lease) |l| _ = l.renew();
    }
};

fn u32s(payload: []const u8) []const u32 {
    return @as([*]const u32, @ptrCast(@alignCast(payload)))[0 .. payload.len / 4];
}

/// Produce a u32 record of token ids, shape (1,S).
fn feed(ch: *Channel, toks: []const u32, flags: u32, end: bool) !void {
    const bytes = std.mem.sliceAsBytes(toks);
    _ = try ch.produce(bytes, .{ 1, @intCast(toks.len), 0 }, flags, end);
}

/// Non-verify SEND_LOGITS responses carry the full vocab as fp16
/// (2*n_vocab bytes — ~497 KiB at n_vocab=248320). Requesting them on a
/// channel that cannot hold the record stalls the worker's produce.
/// Only set the flag when the channel provably fits a 256K-vocab record.
const LOGITS_REC_BYTES: u64 = 512 * 1024;
fn fitsLogits(ch: *const Channel) bool {
    return ch.capacity >= LOGITS_REC_BYTES;
}

/// COMMIT 0xFFFFFFFF (ABI.md §3): request-boundary session reset — the
/// worker drops all KV/recurrent state and re-bases at position 0.
/// Resident workers accumulate KV across requests otherwise, so every
/// request after the first would decode on the wrong context.
pub fn resetWorkerKv(ch: *Channel) !void {
    const rst = [_]u32{0xFFFFFFFF};
    try feed(ch, &rst, FLAG.FLAG_RESET | FLAG.FLAG_COMMIT, false);
}

/// The reset before a root seed. The root arrives as its own record, so the worker is told how long the
/// whole prompt is: it must cut the root into the batches an ordinary prompt gets, or greedy IDs change.
pub fn resetForSeed(ch: *Channel, prompt_n: usize) !void {
    const words = [_]u32{ 0xFFFFFFFF, @intCast(prompt_n) };
    try feed(ch, &words, FLAG.FLAG_RESET | FLAG.FLAG_COMMIT, false);
}

pub fn resetOwnedWorkerKv(ch: *Channel, owner: [32]u8, epoch: u64) !void {
    const words = [_]u32{0xFFFFFFFF} ++ @as([8]u32, @bitCast(owner)) ++ @as([2]u32, @bitCast(epoch));
    try feed(ch, &words, FLAG.FLAG_RESET | FLAG.FLAG_COMMIT | mailbox.lsp1.LSP1_RESET_OWNER, false);
}

const Step = struct {
    toks: []const u32,
    pieces: []const u32 = &.{},
    eog: usize = 0,
    verify_gaps: [16]u16 = @splat(0),
    verify_gaps_len: usize = 0,
    has_experts: bool = false,

    const stride = 1 + mailbox.lsp1.LSP1_PIECE_BYTES / 4;

    fn fromRecord(words: []const u32, shape: [3]u32, flags: u32) !Step {
        if (words.len == 0) return error.ProtocolViolation;
        // Legacy workers can echo hints. Never mask a bit that can encode a real EOG.
        var echoed: u32 = 0;
        if (flags & FLAG.FLAG_VERIFY != 0) {
            if (shape[1] < (1 << 14)) echoed |= mailbox.lsp1.LSP1_VERIFY_STABLE;
            if (shape[1] < (1 << 13)) echoed |= mailbox.lsp1.LSP1_VERIFY_PREFIX;
        }
        var st = Step{ .toks = words, .eog = (flags & ~echoed) >> mailbox.lsp1.LSP1_EOG_SHIFT };
        if (flags & mailbox.lsp1.LSP1_HAS_PIECES != 0) {
            const n: usize = shape[1];
            if (shape[0] != 1 or shape[2] != 1 + stride or words.len != n * (1 + stride)) return error.ProtocolViolation;
            st.toks = words[0..n];
            st.pieces = words[n..];
        }
        if (st.eog > st.toks.len) return error.ProtocolViolation;
        return st;
    }

    fn piece(self: *const Step, i: usize) !?[]const u8 {
        if (self.pieces.len == 0) return null;
        const slot = self.pieces[i * stride ..][0..stride];
        if (slot[0] > mailbox.lsp1.LSP1_PIECE_BYTES) return error.ProtocolViolation;
        return std.mem.sliceAsBytes(slot[1..])[0..slot[0]];
    }
};

/// Remaining channel-wait budget from the request deadline, capped at
/// the wire default. 0 = already past deadline.
pub fn waitBudget(hooks: *const Hooks) f64 {
    const dl = hooks.deadline() orelse return 600.0;
    const rem = dl - nowUs();
    if (rem <= 0) return 0;
    return @min(600.0, @as(f64, @floatFromInt(rem)) / 1e6);
}

fn observeExperts(mc: *metacontroller.MetaController, report: []const u32) !void {
    if (report.len < 4) return error.MissingExpertRoutes;
    var rows = report[1..];
    var routes: [512]?[]const u32 = @splat(null);
    while (rows.len != 0) {
        if (rows.len < 3) return error.ProtocolViolation;
        const layer = rows[0];
        const count = rows[1];
        if (layer >= mc.cfg.moe_layers or layer >= routes.len or routes[layer] != null or
            count == 0 or count > rows.len - 2 or count > mc.cfg.moe_experts) return error.ProtocolViolation;
        const ids = rows[2..][0..count];
        for (ids) |id| if (id >= mc.cfg.moe_experts) return error.ProtocolViolation;
        routes[layer] = ids;
        rows = rows[2 + count ..];
    }
    for (routes[0..mc.cfg.moe_layers], 0..) |route, layer| {
        if (route) |ids| mc.observeExpertRouting(layer, ids);
    }
    mc.stats.expert_prefetches += report[0];
}

test "malformed routing telemetry cannot partially train expert placement" {
    var mc = metacontroller.MetaController.init(std.testing.allocator, .{ .mode = .on, .moe_layers = 2, .moe_experts = 4 });
    defer mc.deinit();
    for ([_][]const u32{ &.{ 1, 0, 1, 2, 0, 1, 3 }, &.{ 1, 1, 2, 3 }, &.{ 1, 2, 1, 0 }, &.{ 1, 1, 1, 4 } }) |bad| {
        try std.testing.expectError(error.ProtocolViolation, observeExperts(&mc, bad));
    }
    try std.testing.expectEqual(0, mc.stats.heat_updates);
    try std.testing.expectEqual(0, mc.stats.expert_prefetches);
    try observeExperts(&mc, &.{ 3, 1, 2, 0, 3 });
    try std.testing.expectEqual(1, mc.stats.heat_updates);
    try std.testing.expectEqual(3, mc.stats.expert_prefetches);
}

fn applyExpertHeat(alloc: std.mem.Allocator, mc: *metacontroller.MetaController, input: *Channel, output: *Channel, hooks: *const Hooks) !void {
    try waitFor(output, hooks);
    {
        defer output.ack();
        const rec = output.peek();
        if (rec.flags != mailbox.lsp1.LSP1_HAS_EXPERTS or rec.shape[0] != 1 or rec.shape[2] != 0 or
            rec.shape[1] > rec.payload.len / 4) return error.ProtocolViolation;
        try observeExperts(mc, u32s(rec.payload)[0..rec.shape[1]]);
    }
    const layers = mc.cfg.moe_layers;
    const slots = mc.cfg.hot_slots;
    var budgets: [512]u32 = undefined;
    @memset(budgets[0..layers], slots);
    if (!try mc.replanExpertTiers(budgets[0..layers])) return;
    const plan = mc.expert_plan.?;
    const hot = try alloc.alloc(u32, layers * slots);
    defer alloc.free(hot);
    for (0..layers) |i| {
        @memcpy(hot[i * slots ..][0..slots], plan.perm[i * plan.n_experts ..][0..slots]);
    }
    _ = try input.produce(std.mem.sliceAsBytes(hot), .{ @intCast(layers), slots, 0 }, mailbox.lsp1.LSP1_EXPERT_PLAN, false);
}

fn waitFor(ch: *Channel, hooks: *const Hooks) !void {
    while (true) {
        const w = waitBudget(hooks);
        if (w > 0) {
            if (ch.wait(w)) |_| return else |_| {}
        }
        const lease = hooks.lease orelse return if (w > 0) error.Timeout else error.Deadline;
        if (!lease.renew()) return if (w > 0) error.Timeout else error.Deadline;
    }
}

fn hidden(ch: *Channel) !mailbox.Rec {
    const rec = ch.peek();
    if (rec.shape[0] != 1 or rec.shape[1] == 0 or rec.shape[2] == 0 or
        @as(u64, rec.shape[1]) * rec.shape[2] > ch.capacity / 4 or
        rec.flags & (FLAG.FLAG_COMMIT | FLAG.FLAG_END | FLAG.FLAG_NEXT_COMPANION) != 0)
        return error.ProtocolViolation;
    return rec;
}

// The final attention residual must survive both expert calls. Keep its
// source slot leased until the routed arm has received the companion.
fn routeSuffix(r: *component_router.ComponentRouter, source: *Channel, hooks: *const Hooks) !*Channel {
    defer source.ack();
    const original = try hidden(source);
    var prev = source;
    for ([_]component_router.Component{ .moe_shared, .moe_routed, .sampler }) |role| {
        if (r.armCount(role) == 0) continue;
        const ix = try r.selectStateless(role);
        if (!r.canServe(role, ix, 0)) return error.NoHealthyEngine;
        const arm = r.currentArm(role).?;
        const input = arm.in_ch.?;
        const output = arm.out_ch.?;
        const frame = try hidden(prev);
        if (frame.shape[1] != original.shape[1] or frame.shape[2] != original.shape[2] or
            frame.flags != original.flags) return error.ProtocolViolation;
        const companion = role == .moe_routed and prev != source;
        const flags = frame.flags | (if (companion) FLAG.FLAG_NEXT_COMPANION else 0);
        const start = nowUs();
        input.produce_deadline_us = hooks.deadline() orelse start + 600 * std.time.us_per_s;
        _ = try input.produce(frame.payload[0..@intCast(frame.nbytes)], frame.shape, flags, false);
        if (prev != source) prev.ack();
        if (companion) _ = try input.produce(original.payload[0..@intCast(original.nbytes)], original.shape, 0, false);
        try waitFor(output, hooks);
        const rec = output.peek();
        if (role == .sampler) {
            const required = FLAG.FLAG_VERIFY | FLAG.FLAG_SEND_LOGITS;
            const n = if (frame.flags & FLAG.FLAG_VERIFY != 0) frame.shape[1] else 1;
            if (rec.flags & required != frame.flags & required or rec.dtype != mailbox.DTYPE_U32 or
                rec.shape[0] != 1 or rec.shape[1] != n or rec.shape[2] > 1 or rec.nbytes != @as(u64, n) * 4)
                return error.ProtocolViolation;
        }
        r.record(role, ix, nowUs() - start, frame.shape[1]);
        r.noteOutput(role, ix, frame.payload[0..@intCast(frame.nbytes)], rec.payload[0..@intCast(rec.nbytes)]);
        if (ix != 0 and !r.outputEqual(role, ix)) {
            output.ack();
            r.deny(role, ix);
            return error.DivergentOutput;
        }
        prev = output;
    }
    return prev;
}

/// Drain both records before emitting: even a stop must leave the slot empty.
fn consumeStep(alloc: std.mem.Allocator, scratch: *std.ArrayList(u32), source: *Channel, tap: ?*telemetry.TelemetryTap, hooks: *const Hooks) !Step {
    try waitFor(source, hooks);
    const ch = if (hooks.suffix) |r| try routeSuffix(r, source, hooks) else source;
    const rec = ch.peek();
    const flags = rec.flags;
    const shape = rec.shape;
    // One reusable copy per pipeline: the next logits frame can overwrite the slot after ack.
    scratch.clearRetainingCapacity();
    try scratch.appendSlice(alloc, u32s(rec.payload[0..@intCast(rec.nbytes)]));
    ch.ack();
    var st = try Step.fromRecord(scratch.items, shape, flags);
    st.has_experts = flags & mailbox.lsp1.LSP1_HAS_EXPERTS != 0;
    if (flags & FLAG.FLAG_SEND_LOGITS != 0) {
        try waitFor(ch, hooks);
        defer ch.ack();
        const lg = ch.peek();
        // fp16 record on a u32 slot: use shape, not the nominal dtype size.
        const verify = flags & FLAG.FLAG_VERIFY != 0;
        const count = if (verify) lg.shape[1] else lg.shape[2];
        if (count == 0 or count > lg.payload.len / 2) return error.ProtocolViolation;
        const f16s = @as([*]const u16, @ptrCast(@alignCast(lg.payload.ptr)))[0..count];
        if (verify) {
            const n = @min(count, st.verify_gaps.len);
            @memcpy(st.verify_gaps[0..n], f16s[0..n]);
            st.verify_gaps_len = n;
            return st;
        }
        if (tap) |t| {
            _ = t.observeLogitsF16(f16s);
            return st;
        }
    }
    return st;
}

pub const PipeResult = struct {
    tokens: []u32,
    stats: Stats,
};

/// One boundary for prefill, monolith and VERIFY. Return the KV tail to
/// rewind *after* the ordinary verify/commit, including unobserved accepts.
fn emitBatch(alloc: std.mem.Allocator, hooks: *const Hooks, stats: *Stats, tokens: *std.ArrayList(u32), limit: usize, step: Step, count: usize, offered: usize) !usize {
    for (step.toks[0..@min(count, limit - tokens.items.len)], 0..) |tok, i| {
        if (hooks.stop_on_eog and step.eog == i + 1) {
            stats.stopped = true;
            stats.terminal_id = tok;
            break;
        }
        try tokens.append(alloc, tok);
        if (i + 1 < count) stats.accepted += 1;
        if (hooks.watch) |w| {
            const action = w.observe(alloc, .{
                .token = tok,
                .draft_accepted = if (i < offered) i + 1 < count else null,
            });
            stats.watch_events = w.events.items.len;
            switch (action) {
                .disable_spec_shortcut => stats.spec_disabled = true,
                .rollback_anchor => |requested| {
                    const n = @min(requested, tokens.items.len -| stats.anchor_len);
                    // A stream cannot retract bytes already sent to the client.
                    if (hooks.intervene and hooks.sink == null and n > 0 and n <= w.filled and tokens.items.len > n) {
                        stats.accepted -= w.rewind(n);
                        tokens.shrinkRetainingCapacity(tokens.items.len - n);
                        return n + count - i - 1;
                    }
                },
                else => {},
            }
        }
        if (hooks.sink) |sink| {
            if (!try sink.emit(sink.ctx, tok, try step.piece(i))) {
                stats.stopped = true;
                break;
            }
        }
    }
    return 0;
}

fn trimKv(ch: *Channel, n: usize) !void {
    if (n > 0) try feed(ch, &.{@intCast(n)}, FLAG.FLAG_COMMIT, false);
}

/// Root-image control ops (ABI.md CONTROL): a flag-only frame whose reply is a
/// {1,2,1} u32 record = {status, pos}. status: 0 ok, 1 no live root, 2 snap
/// write failed, 4 restore failed, 9 unsupported (no HAVE_LLAMA_STATE_SEQ).
pub const RootAck = struct { status: u32, pos: u32 };

pub fn rootOp(inp: *Channel, out: *Channel, flag: u32, hooks: *const Hooks) !RootAck {
    try feed(inp, &.{0}, flag, false);
    try waitFor(out, hooks);
    const rec = out.peek();
    defer out.ack();
    if (rec.shape[0] != 1 or rec.shape[1] != 2 or rec.shape[2] != 1 or rec.nbytes != 8)
        return error.ProtocolViolation;
    const w = u32s(rec.payload[0..8]);
    return .{ .status = w[0], .pos = w[1] };
}

/// Reseed + freeze a managed root: ingest the root prefix on the live seq
/// (draining its probe reply — the token a one-shot prefill would emit at the
/// boundary), then ROOT_SNAP parks an owned host image at the causal
/// boundary. The caller feeds only the suffix afterwards.
pub fn rootSeed(alloc: std.mem.Allocator, scratch: *std.ArrayList(u32), drv_in: *Channel, stage_out: *Channel, root_ids: []const u32, tap: ?*telemetry.TelemetryTap, hooks: *const Hooks) !RootAck {
    try feed(drv_in, root_ids, hooks.pieceFlag(), false);
    _ = try consumeStep(alloc, scratch, stage_out, tap, hooks);
    return rootOp(drv_in, stage_out, mailbox.lsp1.LSP1_ROOT_SNAP, hooks);
}

fn deadlineHit(hooks: *const Hooks) bool {
    if (hooks.deadline()) |dl| return nowUs() > dl;
    return false;
}

/// Only at a round boundary: a reply still in flight would be read as the next request's.
fn checkCancel(hooks: *const Hooks) !void {
    if (hooks.cancel) |c| if (c.gone(c.ctx)) return error.ClientGone;
}

/// Pipe-clock visit. Not a wall-clock measurement.
pub const StageStamp = struct {
    stage: u16,
    chunk: u32,
    /// 0 = prefill chunk, 1 = dependent decode token.
    kind: u8,
    writer: u32,
    ready_us: i128,
    finish_us: i128 = 0,
};

/// One granted credit admits one stage visit. A full pool backpressures.
pub const CreditPool = struct {
    bound: u32,
    held: u32 = 0,
    max_held: u32 = 0,
    backpressure: u32 = 0,

    fn tryGrant(self: *CreditPool) bool {
        if (self.held >= self.bound) return false;
        self.held += 1;
        if (self.held > self.max_held) self.max_held = self.held;
        return true;
    }

    fn release(self: *CreditPool) void {
        self.held -= 1;
    }
};

/// Exactly one writer owns a stage's state.
pub const StageSlot = struct {
    writer: u32 = 0,

    pub fn enter(self: *StageSlot, writer: u32) !void {
        if (writer == 0 or self.writer != 0) return error.StageBusy;
        self.writer = writer;
    }

    pub fn leave(self: *StageSlot, writer: u32) !void {
        if (self.writer != writer) return error.StageOwner;
        self.writer = 0;
    }
};

pub const StageApply = *const fn (ctx: *anyopaque, stage: u16, state: u32, ids: []const u32) u32;

/// gLLM prefill throttle. Integer division floors. A KV fraction of 1 keeps MaxP exact.
/// #P = min(min(max(#WP/#T, #MinP), #MaxP), max(#MaxP * KV_free, #MinP)).
pub fn prefillTokenCredit(waiting: u32, target_iters: u32, min_p: u32, max_p: u32, kv_free: f32) !u32 {
    if (target_iters == 0 or min_p == 0 or max_p < min_p) return error.InvalidLimit;
    if (!(kv_free >= 0 and kv_free <= 1)) return error.InvalidLimit;
    const per = waiting / target_iters;
    const raised = if (per > min_p) per else min_p;
    const p_wait = if (raised < max_p) raised else max_p;
    const p_mem = if (kv_free == 1) max_p else blk: {
        const scaled: u32 = @intFromFloat(@floor(@as(f32, @floatFromInt(max_p)) * kv_free));
        break :blk if (scaled > min_p) scaled else min_p;
    };
    return if (p_wait < p_mem) p_wait else p_mem;
}

/// Empty means the caller did not name a codec. f16 and bf16 are the only named forms.
pub fn refuseLossyActivation(codec: []const u8) !void {
    if (codec.len == 0 or std.mem.eql(u8, codec, "f16") or std.mem.eql(u8, codec, "bf16")) return;
    return error.LossyActivation;
}

/// Cross-stage schedule for independent prefill chunks.
/// Fixed chunk length. Same-bus stages do not overlap. No lossy activation codec.
/// shortcut: in-flight width cannot exceed n_stages, add stages before raising the credit bound.
pub const ChunkPipe = struct {
    n_stages: u16,
    credits: CreditPool,
    serial: bool,
    slots: []StageSlot,
    state: []u32,
    stamps: std.ArrayList(StageStamp),
    apply: StageApply,
    apply_ctx: *anyopaque,
    alloc: std.mem.Allocator,
    clock: i128 = 0,
    next_writer: u32 = 0,
    decode_n: u32 = 0,
    /// NanoFlow: stages that share one DRAM bus must not overlap.
    same_bus: bool = false,
    /// gLLM token cap for one prefill wave. Null does not throttle tokens.
    token_credit: ?u32 = null,
    /// "" | "f16" | "bf16". Any other name is lossy and refused.
    codec: []const u8 = "",
    tokens_open: u32 = 0,

    pub fn init(alloc: std.mem.Allocator, n_stages: u16, bound: u32, serial: bool, apply: StageApply, ctx: *anyopaque) !ChunkPipe {
        if (n_stages == 0 or bound == 0) return error.InvalidLimit;
        const slots = try alloc.alloc(StageSlot, n_stages);
        errdefer alloc.free(slots);
        @memset(slots, .{});
        const state = try alloc.alloc(u32, n_stages);
        errdefer alloc.free(state);
        @memset(state, 0);
        return .{
            .n_stages = n_stages,
            .credits = .{ .bound = bound },
            .serial = serial,
            .slots = slots,
            .state = state,
            .stamps = .empty,
            .apply = apply,
            .apply_ctx = ctx,
            .alloc = alloc,
        };
    }

    pub fn deinit(self: *ChunkPipe) void {
        self.stamps.deinit(self.alloc);
        self.alloc.free(self.slots);
        self.alloc.free(self.state);
    }

    pub fn committed(self: *const ChunkPipe) u32 {
        return self.state[self.n_stages - 1];
    }

    fn reset(self: *ChunkPipe) void {
        self.stamps.deinit(self.alloc);
        self.stamps = .empty;
        @memset(self.slots, .{});
        @memset(self.state, 0);
        self.credits.held = 0;
        self.credits.max_held = 0;
        self.credits.backpressure = 0;
        self.clock = 0;
        self.next_writer = 0;
        self.decode_n = 0;
        self.tokens_open = 0;
    }

    fn takeWriter(self: *ChunkPipe) u32 {
        self.next_writer += 1;
        return self.next_writer;
    }

    fn tick(self: *ChunkPipe) i128 {
        self.clock += 1;
        return self.clock;
    }

    const Visit = struct {
        stage: u16,
        chunk: u32,
        writer: u32,
        stamp_i: usize,
    };
    const Pick = struct { stage: u16, chunk: u32 };

    fn at(stage: usize, chunk: usize, n: usize) usize {
        return stage * n + chunk;
    }

    fn prefillReady(self: *const ChunkPipe, cells: []const u8, n: usize, stage: usize, chunk: usize) bool {
        if (cells[at(stage, chunk, n)] != 0) return false;
        if (stage > 0 and cells[at(stage - 1, chunk, n)] != 2) return false;
        if (chunk > 0 and cells[at(stage, chunk - 1, n)] != 2) return false;
        if (self.serial and chunk > 0) {
            for (0..self.n_stages) |s| if (cells[at(s, chunk - 1, n)] != 2) return false;
        }
        return true;
    }

    fn vScore(heavy_stage: ?u16, heavy_chunk: ?u32, stage: usize, chunk: usize) i32 {
        if (heavy_stage == null) return @intCast(stage);
        const dist = @as(i32, @intCast(stage)) - @as(i32, heavy_stage.?);
        const gap: i32 = if (dist < 0) -dist else dist;
        const other: i32 = if (heavy_chunk != null and @as(u32, @intCast(chunk)) != heavy_chunk.?) 100 else 0;
        return other + gap;
    }

    /// Prefer a heavy late stage paired with a light early stage of another chunk.
    fn nextPrefill(self: *const ChunkPipe, cells: []const u8, n: usize, flight: []const Visit) ?Pick {
        var heavy_stage: ?u16 = null;
        var heavy_chunk: ?u32 = null;
        for (flight) |v| {
            if (heavy_stage == null or v.stage > heavy_stage.?) {
                heavy_stage = v.stage;
                heavy_chunk = v.chunk;
            }
        }
        var best: ?Pick = null;
        var best_score: i32 = -1;
        var chunk: usize = 0;
        while (chunk < n) : (chunk += 1) {
            var stage: usize = 0;
            while (stage < self.n_stages) : (stage += 1) {
                if (!self.prefillReady(cells, n, stage, chunk)) continue;
                const score = vScore(heavy_stage, heavy_chunk, stage, chunk);
                const cand: Pick = .{ .stage = @intCast(stage), .chunk = @intCast(chunk) };
                const tie = best != null and score == best_score and (cand.chunk < best.?.chunk or
                    (cand.chunk == best.?.chunk and cand.stage < best.?.stage));
                if (best == null or score > best_score or tie) {
                    best = cand;
                    best_score = score;
                }
            }
        }
        return best;
    }

    pub fn schedulePrefill(self: *ChunkPipe, chunks: []const []const u32) !void {
        try refuseLossyActivation(self.codec);
        if (chunks.len == 0) return error.InvalidLimit;
        const width = chunks[0].len;
        if (width == 0) return error.InvalidLimit;
        for (chunks) |c| {
            if (c.len == 0) return error.InvalidLimit;
            if (c.len != width) return error.UnequalChunks;
        }
        if (self.token_credit) |cap| {
            if (cap == 0 or width > cap) return error.InvalidLimit;
        }
        self.reset();
        const n = chunks.len;
        const cells = try self.alloc.alloc(u8, @as(usize, self.n_stages) * n);
        defer self.alloc.free(cells);
        @memset(cells, 0);
        var flight: std.ArrayList(Visit) = .empty;
        defer flight.deinit(self.alloc);
        var head: usize = 0;
        while (true) {
            while (flight.items.len - head < self.credits.bound) {
                const open = flight.items[head..];
                if ((self.serial or self.same_bus) and open.len != 0) {
                    if (self.nextPrefill(cells, n, open) != null) self.credits.backpressure += 1;
                    break;
                }
                const found = self.nextPrefill(cells, n, open) orelse break;
                if (found.stage == 0) {
                    if (self.token_credit) |cap| {
                        if (self.tokens_open + @as(u32, @intCast(width)) > cap) {
                            self.credits.backpressure += 1;
                            break;
                        }
                    }
                }
                const writer = self.takeWriter();
                try self.slots[found.stage].enter(writer);
                if (!self.credits.tryGrant()) {
                    try self.slots[found.stage].leave(writer);
                    self.credits.backpressure += 1;
                    break;
                }
                const ready = self.tick();
                const ids = chunks[found.chunk];
                const prior = self.state[found.stage];
                self.state[found.stage] = self.apply(self.apply_ctx, found.stage, prior, ids);
                try self.stamps.append(self.alloc, .{
                    .stage = found.stage,
                    .chunk = found.chunk,
                    .kind = 0,
                    .writer = writer,
                    .ready_us = ready,
                });
                cells[at(found.stage, found.chunk, n)] = 1;
                if (found.stage == 0 and self.token_credit != null) self.tokens_open += @intCast(width);
                try flight.append(self.alloc, .{
                    .stage = found.stage,
                    .chunk = found.chunk,
                    .writer = writer,
                    .stamp_i = self.stamps.items.len - 1,
                });
            }
            if (head == flight.items.len) break;
            const inflight = flight.items[head..];
            if (self.nextPrefill(cells, n, inflight) != null and inflight.len >= self.credits.bound) {
                self.credits.backpressure += 1;
            }
            const done = flight.items[head];
            head += 1;
            try self.slots[done.stage].leave(done.writer);
            self.credits.release();
            self.stamps.items[done.stamp_i].finish_us = self.tick();
            cells[at(done.stage, done.chunk, n)] = 2;
            if (done.stage + 1 == self.n_stages and self.token_credit != null) {
                self.tokens_open -= @intCast(width);
            }
        }
        for (cells) |c| if (c != 2) return error.Deadlock;
        if (self.credits.held != 0) return error.Deadlock;
    }

    /// One dependent token. Every decode step is one id, so microbatch counts stay uniform.
    /// Refuses to start before the previous visit commits.
    pub fn decodeStep(self: *ChunkPipe, prev: u32) !u32 {
        if (self.credits.held != 0 or self.stamps.items.len == 0) return error.CausalOrder;
        const gate = self.stamps.items[self.stamps.items.len - 1].finish_us;
        if (gate == 0) return error.CausalOrder;
        const ids = [_]u32{prev};
        var stage: usize = 0;
        while (stage < self.n_stages) : (stage += 1) {
            const writer = self.takeWriter();
            const st: u16 = @intCast(stage);
            try self.slots[stage].enter(writer);
            if (!self.credits.tryGrant()) {
                try self.slots[stage].leave(writer);
                return error.Backpressure;
            }
            const ready = self.tick();
            if (ready <= gate) {
                self.credits.release();
                try self.slots[stage].leave(writer);
                return error.CausalOrder;
            }
            const prior = self.state[stage];
            self.state[stage] = self.apply(self.apply_ctx, st, prior, &ids);
            const finish = self.tick();
            try self.slots[stage].leave(writer);
            self.credits.release();
            try self.stamps.append(self.alloc, .{
                .stage = st,
                .chunk = self.decode_n,
                .kind = 1,
                .writer = writer,
                .ready_us = ready,
                .finish_us = finish,
            });
        }
        self.decode_n += 1;
        return self.committed();
    }
};

/// Driver-side stamps for the channel interleave. Not a wall-clock measurement.
pub const LiveTrace = struct {
    stamps: std.ArrayList(StageStamp),
    alloc: std.mem.Allocator,
    clock: i128 = 0,
    credits: CreditPool,

    pub fn init(alloc: std.mem.Allocator, bound: u32) LiveTrace {
        return .{ .stamps = .empty, .alloc = alloc, .credits = .{ .bound = bound } };
    }

    pub fn deinit(self: *LiveTrace) void {
        self.stamps.deinit(self.alloc);
    }

    fn tick(self: *LiveTrace) i128 {
        self.clock += 1;
        return self.clock;
    }

    pub fn admit(self: *LiveTrace, chunk: u32, kind: u8) !void {
        const granted = self.credits.tryGrant();
        if (!granted) self.credits.backpressure += 1;
        try self.stamps.append(self.alloc, .{
            .stage = 0,
            .chunk = chunk,
            .kind = kind,
            .writer = if (granted) 1 else 0,
            .ready_us = self.tick(),
        });
    }

    pub fn commit(self: *LiveTrace, chunk: u32, kind: u8) !void {
        const t = self.tick();
        var ready: i128 = 0;
        var found = false;
        var i = self.stamps.items.len;
        while (i > 0) {
            i -= 1;
            const s = &self.stamps.items[i];
            if (s.stage == 0 and s.chunk == chunk and s.kind == kind and s.finish_us == 0) {
                s.finish_us = t;
                ready = s.ready_us;
                if (s.writer != 0) self.credits.release();
                found = true;
                break;
            }
        }
        if (!found) return error.CausalOrder;
        try self.stamps.append(self.alloc, .{
            .stage = 1,
            .chunk = chunk,
            .kind = kind,
            .writer = 2,
            .ready_us = ready,
            .finish_us = t,
        });
    }
};

fn noteAdmit(hooks: *const Hooks, chunk: u32, kind: u8) !void {
    if (hooks.live_trace) |tr| try tr.admit(chunk, kind);
}

fn noteCommit(hooks: *const Hooks, chunk: u32, kind: u8) !void {
    if (hooks.live_trace) |tr| try tr.commit(chunk, kind);
}

fn prefill(alloc: std.mem.Allocator, scratch: *std.ArrayList(u32), drv_in: *Channel, stage_out: *Channel, chunks: []const []const u32, drafter: ?*Drafter, tap: ?*telemetry.TelemetryTap, hooks: *const Hooks, stats: *Stats, tokens: *std.ArrayList(u32), limit: usize) !void {
    if (limit == 0) return error.InvalidLimit;
    if (hooks.chunk_pipe) |pipe| {
        try pipe.schedulePrefill(chunks);
        try tokens.append(alloc, pipe.committed());
        return;
    }
    if (drafter) |d| {
        d.deadline_us = hooks.deadline_us;
        d.lease = hooks.lease;
    }
    try noteAdmit(hooks, 0, 0);
    try feed(drv_in, chunks[0], hooks.pieceFlag(), false);
    if (drafter) |d| try d.prefillSend(chunks[0]);
    for (chunks, 0..) |_, i| {
        if (i + 1 < chunks.len) {
            try noteAdmit(hooks, @intCast(i + 1), 0);
            try feed(drv_in, chunks[i + 1], hooks.pieceFlag(), false);
            if (drafter) |d| try d.prefillSend(chunks[i + 1]);
        }
        if (drafter) |d| try d.prefillDrain();
        const st = try consumeStep(alloc, scratch, stage_out, tap, hooks);
        try noteCommit(hooks, @intCast(i), 0);
        if (i + 1 == chunks.len) _ = try emitBatch(alloc, hooks, stats, tokens, limit, st, 1, 0);
    }
    hooks.promptDone();
}

/// run_pipeline port: chunk-interleaved prefill, then single-token decode.
/// Feeding chunk i+1 before consuming output i is required — single-slot
/// channels deadlock otherwise. `hooks.chunk_pipe` schedules independent
/// chunks across stages; that path does not touch the channels.
pub fn runPipeline(alloc: std.mem.Allocator, drv_in: *Channel, stage_out: *Channel, chunks: []const []const u32, n_decode: usize, want_logits: bool, end_last: bool, hooks: Hooks) !PipeResult {
    if (hooks.chunk_pipe) |pipe| {
        if (want_logits) return error.ProtocolViolation;
        return runChunkPipe(alloc, pipe, chunks, n_decode, end_last, &hooks);
    }
    var tokens = std.ArrayList(u32).empty;
    errdefer tokens.deinit(alloc);
    var stats = Stats{};
    const t0 = nowUs();
    var scratch = std.ArrayList(u32).empty;
    defer scratch.deinit(alloc);
    try prefill(alloc, &scratch, drv_in, stage_out, chunks, null, null, &hooks, &stats, &tokens, n_decode);
    const t1 = nowUs();
    while (!stats.stopped and tokens.items.len < n_decode) {
        if (deadlineHit(&hooks)) {
            if (!end_last) return error.Deadline;
            stats.stopped_early = true;
            break;
        }
        try checkCancel(&hooks);
        const last = tokens.items[tokens.items.len - 1];
        const send_lg = want_logits and fitsLogits(stage_out);
        const step: u32 = @intCast(tokens.items.len);
        try noteAdmit(&hooks, step, 1);
        try feed(drv_in, &.{last}, hooks.pieceFlag() | (if (send_lg) FLAG.FLAG_SEND_LOGITS else 0), tokens.items.len + 1 >= n_decode and end_last);
        const st = try consumeStep(alloc, &scratch, stage_out, null, &hooks);
        try noteCommit(&hooks, step, 1);
        try trimKv(drv_in, try emitBatch(alloc, &hooks, &stats, &tokens, n_decode, st, 1, 0));
    }
    stats.t_prefill_s = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
    stats.t_decode_s = @as(f64, @floatFromInt(nowUs() - t1)) / 1e6;
    const exact = try alloc.dupe(u32, tokens.items);
    tokens.deinit(alloc);
    return .{ .tokens = exact, .stats = stats };
}

fn runChunkPipe(alloc: std.mem.Allocator, pipe: *ChunkPipe, chunks: []const []const u32, n_decode: usize, end_last: bool, hooks: *const Hooks) !PipeResult {
    if (n_decode == 0) return error.InvalidLimit;
    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(alloc);
    var stats = Stats{};
    try pipe.schedulePrefill(chunks);
    try tokens.append(alloc, pipe.committed());
    while (tokens.items.len < n_decode) {
        if (deadlineHit(hooks)) {
            if (!end_last) return error.Deadline;
            stats.stopped_early = true;
            break;
        }
        try checkCancel(hooks);
        const next = try pipe.decodeStep(tokens.items[tokens.items.len - 1]);
        try tokens.append(alloc, next);
    }
    const exact = try alloc.dupe(u32, tokens.items);
    tokens.deinit(alloc);
    return .{ .tokens = exact, .stats = stats };
}

/// Only a worker that advertises rejection sampling on the prefill reply
/// can replace the subsequent SEND_LOGITS steps with managed windows.
pub fn runSampledPipeline(alloc: std.mem.Allocator, drv_in: *Channel, stage_out: *Channel, chunks: []const []const u32, n_decode: usize, req: sampling.Request, hooks: Hooks) !PipeResult {
    if (hooks.chunk_pipe != null or hooks.suffix != null) return error.ProtocolViolation;
    if (n_decode == 0) return error.InvalidLimit;
    var tokens = std.ArrayList(u32).empty;
    errdefer tokens.deinit(alloc);
    var stats = Stats{ .sampled = true };
    var scratch = std.ArrayList(u32).empty;
    defer scratch.deinit(alloc);
    const t0 = nowUs();
    var tok: u32 = 0;
    var can_sample = false;
    for (chunks, 0..) |chunk, i| {
        const last = i + 1 == chunks.len;
        try feed(drv_in, chunk, if (last) FLAG.FLAG_SEND_LOGITS else 0, false);
        if (last) tok = try sampleStep(stage_out, req.sampler, &hooks, &can_sample) else {
            try waitFor(stage_out, &hooks);
            stage_out.ack();
        }
    }
    hooks.promptDone();
    const t1 = nowUs();
    const managed = can_sample and req.managed_k > 0 and drv_in.capacity >= 9 * 4;
    var batch: []const u32 = (&tok)[0..1];
    decode: while (true) {
        for (batch, 0..) |id, i| {
            if (id >= req.sampler.weights.len) return error.ProtocolViolation;
            if (req.isEog(id)) {
                stats.stopped = true;
                stats.terminal_id = id;
                break :decode;
            }
            try tokens.append(alloc, id);
            if (i + 1 < batch.len) stats.accepted += 1;
            if (hooks.sink) |sink| {
                if (!try sink.emit(sink.ctx, id, null)) {
                    stats.stopped = true;
                    break :decode;
                }
            }
        }
        if (tokens.items.len >= n_decode) break;
        if (deadlineHit(&hooks)) return error.Deadline;
        try checkCancel(&hooks);
        if (managed) {
            const k = @min(req.managed_k, 7, n_decode - tokens.items.len - 1);
            const p = req.sampler.params;
            const seed = req.sampler.prng.random().int(u64);
            const words = [_]u32{ tokens.items[tokens.items.len - 1], @intCast(k) } ++
                @as([2]u32, @bitCast(p.temperature)) ++ @as([2]u32, @bitCast(p.top_p)) ++
                @as([2]u32, @bitCast(seed)) ++ [_]u32{@intCast(req.sampler.weights.len)};
            try feed(drv_in, &words, mailbox.lsp1.LSP1_MANAGED | mailbox.lsp1.LSP1_SAMPLE_MANAGED, false);
            const got = try consumeManaged(alloc, &scratch, stage_out, k, &hooks);
            recordManaged(&stats, got.stats);
            batch = got.step.toks;
        } else {
            try feed(drv_in, &.{tok}, FLAG.FLAG_SEND_LOGITS, false);
            tok = try sampleStep(stage_out, req.sampler, &hooks, &can_sample);
        }
    }
    stats.t_prefill_s = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
    stats.t_decode_s = @as(f64, @floatFromInt(nowUs() - t1)) / 1e6;
    const exact = try alloc.dupe(u32, tokens.items);
    tokens.deinit(alloc);
    return .{ .tokens = exact, .stats = stats };
}

/// Drain one SEND_LOGITS step: the argmax record, then the [1,1,V] fp16 row.
fn sampleStep(ch: *Channel, sampler: *sampling.Sampler, hooks: *const Hooks, can_sample: *bool) !u32 {
    try waitFor(ch, hooks);
    const head = ch.peek();
    const asked = head.flags & FLAG.FLAG_SEND_LOGITS != 0 and head.flags & FLAG.FLAG_VERIFY == 0;
    can_sample.* = head.flags & mailbox.lsp1.LSP1_CAN_SAMPLE_MANAGED != 0;
    ch.ack();
    if (!asked) return error.ProtocolViolation;
    try waitFor(ch, hooks);
    defer ch.ack();
    const lg = ch.peek();
    const n = sampler.weights.len;
    if (lg.shape[0] != 1 or lg.shape[1] != 1 or lg.shape[2] != n or lg.nbytes < 2 * n) return error.ProtocolViolation;
    return sampler.sample(@as([*]const u16, @ptrCast(@alignCast(lg.payload.ptr)))[0..n]);
}

/// ngram_draft port: longest prior occurrence of the tail pattern.
fn ngramDraft(alloc: std.mem.Allocator, history: []const u32, k: usize, max_n: usize) ![]u32 {
    const n0 = @min(max_n, if (history.len >= 2) history.len - 2 else 0);
    var n = n0;
    while (n > 0) : (n -= 1) {
        const pat = history[history.len - n ..];
        var j: isize = @intCast(history.len - n - 1);
        while (j >= 0) : (j -= 1) {
            const jj: usize = @intCast(j);
            if (std.mem.eql(u32, history[jj .. jj + n], pat)) {
                const end = @min(jj + n + k, history.len);
                const out = try alloc.dupe(u32, history[jj + n .. end]);
                return out;
            }
        }
    }
    return try alloc.dupe(u32, &.{});
}

/// Borrow a known continuation until the next target commit; never match the suffix itself.
fn historyContinuation(history: []const u32, n: usize) []const u32 {
    if (history.len <= n) return &.{};
    const tail = history[history.len -| 8192 ..];
    const idx = std.mem.findLast(u32, tail[0 .. tail.len - 1], tail[tail.len - n ..]) orelse return &.{};
    return tail[idx + n ..];
}

test "online suffix lookup skips the current suffix and ignores one-token coincidences" {
    try std.testing.expectEqual(0, historyContinuation(&.{ 1, 2, 1, 2 }, 3).len);
    try std.testing.expectEqualSlices(u32, &.{ 4, 1, 2, 3 }, historyContinuation(&.{ 1, 2, 3, 4, 1, 2, 3 }, 3));
}

// Search only immutable prompt tokens. The target still verifies every proposed row.
fn promptContinuation(prompt: []const u32, generated: []const u32) []const u32 {
    const n = 8;
    if (generated.len < n or prompt.len <= n) return &.{};
    const tail = prompt[prompt.len -| 8192 ..];
    const idx = std.mem.findLast(u32, tail, generated[generated.len - n ..]) orelse return &.{};
    return tail[idx + n ..];
}

test "prompt lookup requires an exact long suffix and a known continuation" {
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    try std.testing.expectEqualSlices(u32, prompt[8..], promptContinuation(&prompt, prompt[0..8]));
    try std.testing.expectEqual(0, promptContinuation(&prompt, prompt[0..7]).len);
    try std.testing.expectEqual(0, promptContinuation(&prompt, &.{ 1, 2, 3, 0, 5, 6, 7, 8 }).len);
    try std.testing.expectEqual(0, promptContinuation(&prompt, prompt[3..]).len);
}

/// ModelDrafter port: a second channel pair driving a small model worker.
/// Ingests are plain u32 records; COMMIT-flagged records carry KV trims.
pub const Drafter = struct {
    inp: *Channel,
    out: *Channel,
    deadline_us: ?i128 = null,
    /// The request's, set with `deadline_us` before the prompt is sent.
    lease: ?*Lease = null,
    draft_op: bool = false,
    pair_ok: bool = false,
    shared_gpu: bool = false,
    draft_us: i128 = 0,
    proposed: usize = 0,
    alloc: std.mem.Allocator,

    pub fn prefillSend(self: *Drafter, chunk: []const u32) !void {
        self.pair_ok = false;
        try feed(self.inp, chunk, 0, false);
    }

    fn waitReply(self: *Drafter) !void {
        try waitFor(self.out, &.{ .deadline_us = self.deadline_us, .lease = self.lease });
    }

    pub fn prefillDrain(self: *Drafter) !void {
        try self.waitReply();
        self.out.ack();
    }

    fn ingest(self: *Drafter, toks: []const u32) !u32 {
        const t0 = nowUs();
        try feed(self.inp, toks, 0, false);
        try self.waitReply();
        const rec = self.out.peek();
        const arr = u32s(rec.payload[0..@intCast(rec.nbytes)]);
        const t = arr[arr.len - 1];
        self.out.ack();
        self.draft_us += nowUs() - t0;
        return t;
    }

    /// After a full accept the worker is missing the last accepted ID. Batch
    /// it with the new anchor only after negotiating support on this session.
    pub fn draft(self: *Drafter, t_last: u32, k: usize, adjusted: ?*u64, prior: ?u32, adaptive: bool) ![]u32 {
        if (prior != null and (!self.pair_ok or k > 512)) return error.ProtocolViolation;
        // The llama worker caps an internal chain (including lookahead) at 512.
        if (self.draft_op and k <= 512) {
            if (k == 0 or k > self.out.capacity / 4) return error.ProtocolViolation;
            const t0 = nowUs();
            const rec_in = [_]u32{ t_last, @intCast(k), prior orelse 0 };
            const pair: u32 = if (prior != null) mailbox.lsp1.LSP1_DRAFT_PAIR else 0;
            const penalty: u32 = if (adjusted != null) mailbox.lsp1.LSP1_DRAFT_PENALTY else 0;
            const cap: u32 = if (adaptive and self.pair_ok) mailbox.lsp1.LSP1_DRAFT_ADAPTIVE else 0;
            const words: usize = if (prior != null) 3 else 2;
            try feed(self.inp, rec_in[0..words], FLAG.FLAG_DRAFT | penalty | pair | cap, false);
            try self.waitReply();
            const rec = self.out.peek();
            defer self.out.ack();
            const count_out: usize = rec.shape[1];
            if (count_out == 0 or count_out > k or (cap == 0 and count_out != k) or
                rec.nbytes != count_out * 4) return error.ProtocolViolation;
            self.pair_ok = self.shared_gpu and self.inp.capacity >= 12 and rec.flags & mailbox.lsp1.LSP1_DRAFT_PAIR != 0;
            if (adjusted) |count| {
                if (rec.flags & mailbox.lsp1.LSP1_PENALTY_APPLIED != 0) count.* += 1;
            }
            const toks = try self.alloc.dupe(u32, u32s(rec.payload)[0..count_out]);
            self.draft_us += nowUs() - t0;
            self.proposed += toks.len;
            return toks;
        }
        var out = try std.ArrayList(u32).initCapacity(self.alloc, k);
        var t = t_last;
        for (0..k) |_| {
            const one = [_]u32{t};
            t = try self.ingest(&one);
            out.appendAssumeCapacity(t);
        }
        self.proposed += out.items.len;
        return out.items;
    }

    /// commit port: draft KV ends at drafts[-2]; desired tail = anchor +
    /// m accepted drafts.
    pub fn commit(self: *Drafter, m: usize, drafts: []const u32, done: bool) !void {
        // `done` is both bookkeeping (commit-0 vs ingest) and END flag;
        // callers pass done and end_last so a resident worker never sees END
        if (m < drafts.len) {
            const trim = [_]u32{@intCast(drafts.len - 1 - m)};
            try feed(self.inp, &trim, FLAG.FLAG_COMMIT, done);
        } else if (done) {
            const z = [_]u32{0};
            try feed(self.inp, &z, FLAG.FLAG_COMMIT, true);
        } else {
            const one = [_]u32{drafts[drafts.len - 1]};
            _ = try self.ingest(&one);
        }
    }

    pub fn commitTrim(self: *Drafter, trim: usize, done: bool) !void {
        const t = [_]u32{@intCast(trim)};
        try feed(self.inp, &t, FLAG.FLAG_COMMIT, done);
    }
};

// feed copies into SHM before consumeStep reuses this buffer for the reply.
fn sendVerify(alloc: std.mem.Allocator, scratch: *std.ArrayList(u32), ch: *Channel, last: u32, draft: []const u32, flags: u32) !void {
    scratch.clearRetainingCapacity();
    try scratch.append(alloc, last);
    try scratch.appendSlice(alloc, draft);
    const hint: u32 = if (scratch.items.len < (1 << 13)) mailbox.lsp1.LSP1_VERIFY_PREFIX else 0;
    try feed(ch, scratch.items, flags | hint, false);
}

fn matchedPrefix(draft: []const u32, target: []const u32) !usize {
    if (target.len == 0 or target.len > draft.len + 1) return error.ProtocolViolation;
    const m = std.mem.findDiff(u32, draft, target) orelse return error.ProtocolViolation;
    if (target.len != draft.len + 1 and m + 1 != target.len) return error.ProtocolViolation;
    return m;
}

/// run_spec_pipeline port: draft -> VERIFY batch -> accept prefix ->
/// COMMIT trim. Emitted tokens are always target argmaxes (lossless).
pub fn runSpecPipeline(alloc: std.mem.Allocator, drv_in: *Channel, stage_out: *Channel, chunks: []const []const u32, prompt_ids: []const u32, n_decode: usize, n_draft: usize, drafter: ?*Drafter, want_gaps: bool, end_last: bool, hooks: Hooks) !PipeResult {
    if (hooks.chunk_pipe != null) return error.ProtocolViolation;
    var tokens = std.ArrayList(u32).empty;
    var history = std.ArrayList(u32).empty;
    try history.appendSlice(alloc, prompt_ids);
    var stats = Stats{};

    const t0 = nowUs();
    var scratch = std.ArrayList(u32).empty;
    defer scratch.deinit(alloc);
    try prefill(alloc, &scratch, drv_in, stage_out, chunks, drafter, null, &hooks, &stats, &tokens, n_decode);
    stats.t_prefill_s = @as(f64, @floatFromInt(nowUs() - t0)) / 1e6;
    if (stats.stopped) return .{ .tokens = tokens.items, .stats = stats };
    var last = tokens.items[0];
    try history.append(alloc, last);
    const t1 = nowUs();

    var previous_full_accept = false;
    var pending: ?[]u32 = null; // optimistic CPU prefetch for next round
    var prior: ?u32 = null;
    var pending_anchor: u32 = 0;
    var lose_streak: usize = 0;
    while (tokens.items.len < n_decode) {
        if (deadlineHit(&hooks)) {
            if (!end_last) return error.Deadline;
            stats.stopped_early = true;
            break;
        }
        try checkCancel(&hooks);
        if (stats.spec_disabled) {
            // Watchdog killed the shortcut: plain single-token decode.
            const nxt = [_]u32{last};
            try feed(drv_in, &nxt, hooks.pieceFlag() | (if (want_gaps and fitsLogits(stage_out)) FLAG.FLAG_SEND_LOGITS else 0), false);
            const st = try consumeStep(alloc, &scratch, stage_out, null, &hooks);
            try trimKv(drv_in, try emitBatch(alloc, &hooks, &stats, &tokens, n_decode, st, 1, 0));
            if (stats.stopped) break;
            last = tokens.items[tokens.items.len - 1];
            continue;
        }
        // VERIFY contributes one target token beyond the accepted proposals.
        const rem = n_decode - tokens.items.len;
        const k = if (lose_streak >= losing_abort_streak) 0 else @min(n_draft, rem - 1);
        const anchor = last;
        var draft: []u32 = undefined;
        if (k == 0) {
            draft = &.{};
        } else if (pending != null and pending_anchor == tokens.items[tokens.items.len - 1]) {
            draft = pending.?;
            pending = null;
        } else if (drafter) |d| {
            pending = null;
            draft = try d.draft(last, k, null, prior, false);
            prior = null;
        } else {
            pending = null;
            draft = try ngramDraft(alloc, history.items, k, 3);
        }
        const s = 1 + draft.len;
        try sendVerify(alloc, &scratch, drv_in, last, draft, hooks.pieceFlag() | FLAG.FLAG_VERIFY | (if (want_gaps) FLAG.FLAG_SEND_LOGITS else 0));

        // A rejection discards the entire K+1 lookahead. Resume after a full hit,
        // and only if a full hit this round would leave more tokens to generate.
        var pref: ?[]u32 = null;
        if (drafter) |d| {
            if (!d.shared_gpu and previous_full_accept and rem > s + 1 and draft.len > 0) {
                pref = try d.draft(draft[draft.len - 1], @min(n_draft + 1, rem - s), null, null, false);
            }
        }
        const st = try consumeStep(alloc, &scratch, stage_out, null, &hooks);
        const m = try matchedPrefix(draft, st.toks);
        observeSpecRound(&stats, draft.len, m);
        lose_streak = stats.abort_streak;
        previous_full_accept = m == draft.len;
        const emit = st.toks[0 .. m + 1];
        stats.offered += draft.len;
        const rewind = try emitBatch(alloc, &hooks, &stats, &tokens, n_decode, st, emit.len, draft.len);
        try history.appendSlice(alloc, emit);
        last = emit[emit.len - 1];
        const done = stats.stopped or tokens.items.len >= n_decode;
        const trim = [_]u32{@intCast(st.toks.len - emit.len)};
        try feed(drv_in, &trim, FLAG.FLAG_COMMIT, done and end_last);

        if (drafter) |d| {
            if (pref == null) {
                if (!done and draft.len == 0) {
                    // A watchdog rewind can reopen a target-only final round.
                    _ = try d.ingest(&.{anchor});
                } else if (d.pair_ok and rewind == 0 and m == draft.len and !done and rem > s + 1) {
                    prior = draft[draft.len - 1];
                } else if (!done or end_last) try d.commit(m, draft, done and end_last);
            } else {
                var trim_n: usize = undefined;
                if (m < draft.len) {
                    trim_n = draft.len - 1 - m + pref.?.len;
                } else if (pref.?[0] == last) {
                    trim_n = 0;
                    pending = pref.?[1..];
                    pending_anchor = last;
                } else {
                    trim_n = pref.?.len - 1;
                }
                if (trim_n > 0 or done) try d.commitTrim(trim_n, done and end_last);
            }
        }
        if (rewind > 0) {
            const rb0 = nowUs();
            try trimKv(drv_in, rewind);
            if (drafter) |d| try d.commitTrim(rewind + if (pending) |p| p.len else 0, false);
            last = tokens.items[tokens.items.len - 1];
            history.shrinkRetainingCapacity(tokens.items.len + prompt_ids.len);
            pending = null;
            stats.rollback_us += nowUs() - rb0;
        }
        if (done) break;
    }
    stats.t_decode_s = @as(f64, @floatFromInt(nowUs() - t1)) / 1e6;
    return .{ .tokens = tokens.items, .stats = stats };
}

/// A MANAGED reply is the token record, acknowledged by MANAGED_DONE, then the counters.
fn consumeManaged(alloc: std.mem.Allocator, scratch: *std.ArrayList(u32), out: *Channel, k: usize, hooks: *const Hooks) !struct { step: Step, stats: ManagedStats } {
    try waitFor(out, hooks);
    const rec = out.peek();
    const flags = rec.flags;
    const shape = rec.shape;
    scratch.clearRetainingCapacity();
    try scratch.appendSlice(alloc, u32s(rec.payload[0..@intCast(rec.nbytes)]));
    out.ack();
    // A worker without the op answers its two-token payload with a plain argmax.
    const done = mailbox.lsp1.LSP1_MANAGED_DONE;
    if (flags & done != done) return error.ProtocolViolation;
    const step = try Step.fromRecord(scratch.items, shape, flags);
    try waitFor(out, hooks);
    const tail = out.peek();
    defer out.ack();
    const n = mailbox.lsp1.LSP1_MANAGED_STATS;
    if (tail.shape[1] < n or tail.nbytes < n * 4) return error.ProtocolViolation;
    const stats = std.mem.bytesToValue(ManagedStats, tail.payload[0 .. n * 4]);
    try stats.check(k, step.toks.len);
    return .{ .step = step, .stats = stats };
}

fn recordManaged(stats: *Stats, round: ManagedStats) void {
    observeSpecRound(stats, round.offered, round.accepted);
    stats.offered += round.offered;
    stats.managed.add(.{
        .rounds = 1,
        .drafted = @intFromBool(round.offered > 0),
        .rows = round.rows,
        .draft_us = round.draft_us,
        .verify_us = round.verify_us,
        .commit_us = round.commit_us,
    });
}

/// One MANAGED record per round: the worker drafts in process, verifies and
/// commits. Emitted tokens are target argmaxes, as in runSpecPipeline; the
/// draft RTT, the VERIFY RTT and the COMMIT collapse into one round trip.
/// `reflex` carries the draft/park decision across requests on this door:
/// a short low-acceptance prompt parks the draft once instead of every
/// request re-paying the losing rounds (Wiktor RTX 3090 short panel).
pub fn runManagedPipeline(alloc: std.mem.Allocator, drv_in: *Channel, stage_out: *Channel, chunks: []const []const u32, n_decode: usize, n_draft: usize, end_last: bool, hooks: Hooks, reflex: *ManagedReflex) !PipeResult {
    if (hooks.chunk_pipe != null or hooks.suffix != null) return error.ProtocolViolation;
    var tokens = std.ArrayList(u32).empty;
    errdefer tokens.deinit(alloc);
    var stats = Stats{};
    const t0 = nowUs();
    var scratch = std.ArrayList(u32).empty;
    defer scratch.deinit(alloc);
    try prefill(alloc, &scratch, drv_in, stage_out, chunks, null, null, &hooks, &stats, &tokens, n_decode);
    const t1 = nowUs();
    reflex.beginRequest();
    // LS_MANAGED_REFLEX=0 opts out: every round asks for the ceiling.
    const fixed_k = os.getEnvEq("LS_MANAGED_REFLEX", "0");
    while (!stats.stopped and tokens.items.len < n_decode) {
        if (deadlineHit(&hooks)) {
            if (!end_last) return error.Deadline;
            stats.stopped_early = true;
            break;
        }
        try checkCancel(&hooks);
        // Every round adds one target token past the accepted proposals. K = 0 is a plain step.
        const rem = n_decode - tokens.items.len;
        const ceiling = @min(n_draft, rem - 1);
        const k = if (stats.spec_disabled) 0 else if (fixed_k) ceiling else reflex.pick(ceiling);
        try feed(drv_in, &.{ tokens.items[tokens.items.len - 1], @intCast(k) }, hooks.pieceFlag() | mailbox.lsp1.LSP1_MANAGED, false);
        const got = try consumeManaged(alloc, &scratch, stage_out, k, &hooks);
        reflex.observe(got.stats);
        recordManaged(&stats, got.stats);
        try trimKv(drv_in, try emitBatch(alloc, &hooks, &stats, &tokens, n_decode, got.step, got.step.toks.len, got.stats.offered));
    }
    // The last round is not known in advance: END rides an empty COMMIT.
    if (end_last) try feed(drv_in, &.{0}, FLAG.FLAG_COMMIT, true);
    stats.t_prefill_s = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
    stats.t_decode_s = @as(f64, @floatFromInt(nowUs() - t1)) / 1e6;
    const exact = try alloc.dupe(u32, tokens.items);
    tokens.deinit(alloc);
    return .{ .tokens = exact, .stats = stats };
}

/// Catch up a worker's KV state by feeding any missed token slice in one batched record.
fn syncWorkerKv(in_ch: *Channel, out_ch: *Channel, missed: []const u32, hooks: *const Hooks) !void {
    if (missed.len == 0) return;
    try feed(in_ch, missed, 0, false);
    try waitFor(out_ch, hooks);
    out_ch.ack();
}

/// Trace-only parity oracle. Rewind the candidate span and re-commit the
/// same inputs one at a time, comparing each target greedy ID (not draft hits).
fn probeGreedy(in: *Channel, out: *Channel, anchor: u32, span: usize, candidates: []const u32, end: bool, hooks: *const Hooks) !bool {
    try trimKv(in, span);
    var ok = true;
    var prev = anchor;
    for (candidates, 0..) |tok, i| {
        try feed(in, &.{prev}, 0, end and i + 1 == candidates.len);
        try waitFor(out, hooks);
        defer out.ack();
        const rec = out.peek();
        if (rec.nbytes != 4) return error.ProtocolViolation;
        if (u32s(rec.payload[0..4])[0] != tok) ok = false;
        prev = tok;
    }
    return ok;
}

/// Lossless metacontroller-steered pipeline (Pillars A & B).
/// Dynamically steers:
///   1. Draft depth K in 0..12
///   2. Specsplit (model drafter / n-gram self-draft) vs monolith direct decode with bounded probes
///   3. Optimistic prefetch overlap toggle & primary/alternate target route failover
///
/// With `router` attached (Pillar F.2), per-step target engine selection is
/// router-owned: the bandit scores healthy arms and checkSwap forces a live
/// step-to-step swap on unhealthy/drift/jitter/anomaly, with KV carried
/// losslessly via the same trim/sync path. Metacontroller worker_route then
/// only feeds its own stats — the router is the component engine layer.
///
/// Guarantees 100% bit-exact target argmax parity and exact KV alignment across
/// primary target, optional alternate target, and optional draft worker.
pub fn runSteeredSpecPipeline(
    alloc: std.mem.Allocator,
    drv_in: *Channel,
    stage_out: *Channel,
    chunks: []const []const u32,
    prompt_ids: []const u32,
    n_decode: usize,
    drafter: ?*Drafter,
    alt_target: ?TargetChannels,
    router: ?*component_router.ComponentRouter,
    mc: *metacontroller.MetaController,
    end_last: bool,
    hooks: Hooks,
) !PipeResult {
    if (hooks.chunk_pipe != null) return error.ProtocolViolation;
    mc.resetSession(prompt_ids.len);
    var tokens = std.ArrayList(u32).empty;
    var history = std.ArrayList(u32).empty;
    try history.appendSlice(alloc, prompt_ids);
    var stats = Stats{};

    // Never dispatch even the prompt to an ineligible target.
    var previous_alt = false;
    if (router) |r| {
        if (r.armCount(.dense_ffn) > 0) {
            const routed = r.armCount(.prefill) > 0;
            const first = if (routed) r.pick(.prefill) catch return error.NoHealthyEngine else 0;
            for ([_]usize{ first, 1 - first }) |arm| {
                if (arm == 1 and alt_target == null) continue;
                if (!r.canServe(.dense_ffn, arm, 0) or (routed and !r.canServe(.prefill, arm, 0))) continue;
                previous_alt = arm == 1;
                break;
            } else return error.NoHealthyEngine;
        }
    }
    const initial = if (previous_alt) alt_target.? else TargetChannels{ .in_ch = drv_in, .out_ch = stage_out };
    const t0 = nowUs();
    var scratch = std.ArrayList(u32).empty;
    defer scratch.deinit(alloc);
    try prefill(alloc, &scratch, initial.in_ch, initial.out_ch, chunks, drafter, &mc.tap, &hooks, &stats, &tokens, n_decode);
    const prefill_us = nowUs() - t0;
    stats.t_prefill_s = @as(f64, @floatFromInt(prefill_us)) / 1e6;
    mc.tap.observeStageLatency(.prefill, @as(f32, @floatFromInt(prefill_us)) / 1000.0);
    if (router) |r| r.record(.prefill, @intFromBool(previous_alt), prefill_us, prompt_ids.len);

    if (stats.stopped) return .{ .tokens = tokens.items, .stats = stats };
    var last = tokens.items[0];
    try history.append(alloc, last);

    // Exact KV token counts held by each worker (target always excludes `last` before next step).
    var prim_kv_len: usize = if (previous_alt) 0 else prompt_ids.len;
    var alt_kv_len: usize = if (previous_alt) prompt_ids.len else 0;
    var drafter_kv_len: usize = if (drafter != null) prompt_ids.len else 0;
    if (router) |r| {
        if (r.armCount(.dense_ffn) > 0) r.setKvLen(.dense_ffn, @intFromBool(previous_alt), prompt_ids.len);
    }

    var pending: ?[]u32 = null; // optimistic next-round drafts already in drafter KV
    var pending_anchor: u32 = 0;
    var checkpoint_seq: u64 = 0;
    var lose_streak: usize = 0;
    const t1 = nowUs();

    while (tokens.items.len < n_decode) {
        if (hooks.deadline()) |dl| {
            if (nowUs() >= dl) {
                if (!end_last) return error.Deadline;
                stats.stopped_early = true;
                break;
            }
        }
        try checkCancel(&hooks);
        const round_t0 = nowUs();
        if (mc.cfg.tier2_bridge) |b| {
            b.prefix = if (hooks.watch) |w| w.prefix() else .{};
        }
        // Without a drafter, shorter matches are mostly coincidences in code and prose: a replay of exact
        // RTX 5060 Ti panel streams keeps every prompt above plain decode at 5 tokens, not at 3 or 4.
        const learned = mc.cfg.mode == .online or mc.cfg.mode == .adaptive;
        const copy: []const u32 = if (!mc.pairedPolicy() and !learned)
            &.{}
        else if (mc.pairedPolicy())
            historyContinuation(history.items, 3)
        else if (drafter == null)
            historyContinuation(history.items, 5)
        else if (mc.cfg.shared_gpu) blk: {
            const prompt = promptContinuation(prompt_ids, tokens.items);
            break :blk if (prompt.len > 0) prompt else historyContinuation(tokens.items, 4);
        }
        else
            &.{};
        mc.remaining_tokens = n_decode - tokens.items.len;
        mc.copy_len = copy.len;
        const dec = mc.decideWithCopy(copy.len > 0);
        if (dec.checkpoint_seq > checkpoint_seq and hooks.watch != null and hooks.intervene and hooks.sink == null) {
            checkpoint_seq = dec.checkpoint_seq;
            stats.anchor_len = tokens.items.len;
            mc.stats.tier2_overrides += 1;
        }
        const tracing = mc.tracer != null;
        const anchor = last;
        const want_len = history.items.len - 1; // KV tokens needed before feeding `last`

        // Select target worker route (primary vs alternate) and sync KV if
        // switching. With a component router attached (Pillar F.2), engine
        // selection is router-owned: forced swap on symptom first, then the
        // bandit picks among healthy arms — arm 0 is primary, arm 1 the
        // alternate target.
        var use_alt = (dec.worker_route == .alternate) and (alt_target != null);
        var spill = false;
        if (router) |r| {
            const comp: component_router.Component = .dense_ffn;
            if (r.armCount(comp) >= 2) {
                const verify_spike = mc.tap.stages[@intFromEnum(telemetry.StageId.verify)].spikeRatio();
                if (r.checkSwap(comp, .{ .drift_ratio = verify_spike })) |reason| {
                    if (reason == .unhealthy or reason == .anomaly) {
                        _ = r.forceSwap(comp, reason);
                    } else if (r.bestAlt(comp)) |cand| {
                        // mid_sequence economics: drift/jitter swaps
                        // fire only if projected saving beats resync cost.
                        const sync_toks = if (r.specUnverified(comp, cand)) want_len else want_len -| r.kvLen(comp, cand);
                        const remaining = n_decode -| tokens.items.len;
                        if (r.midSequenceWorthIt(comp, cand, sync_toks, remaining)) {
                            r.swapTo(comp, cand);
                        }
                    }
                }
                // A full-model llama worker has one immutable KV layout. Replay
                // to a host worker instead of reinterpreting live KV at lower precision.
                if (r.host_kv_arm) |host| {
                    spill = mc.cfg.mode != .shadow and alt_target != null and
                        dec.kv_policy.placement_hint == .vram_ram_ssd and
                        dec.kv_policy.eviction_priority == .low_demand_first and r.canServe(comp, host, want_len);
                    if (spill and r.currentArm(comp).?.id != host) r.swapTo(comp, host);
                }
                // Fail-closed: only arms that can serve KV at want_len may
                // take the step; denied arms are dropped from rotation.
                var sel: ?usize = if (spill) r.host_kv_arm.? else null;
                var tries: usize = 0;
                while (sel == null and tries < r.armCount(comp)) : (tries += 1) {
                    const cand = r.pick(comp) catch break;
                    if (r.canServe(comp, cand, want_len)) {
                        sel = cand;
                        break;
                    }
                    r.deny(comp, cand);
                    if (r.forceSwap(comp, .unhealthy) == null) break;
                }
                if (sel == null) return error.NoHealthyEngine;
                use_alt = sel.? != 0;
            }
        }
        const active_in: *Channel = if (use_alt) alt_target.?.in_ch else drv_in;
        const active_out: *Channel = if (use_alt) alt_target.?.out_ch else stage_out;
        const active_kv: *usize = if (use_alt) &alt_kv_len else &prim_kv_len;

        // An unknown descriptor cannot justify reuse across a switch. The
        // current worker's own uninterrupted prefix needs no such transfer.
        const arm_i: usize = @intFromBool(use_alt);
        if (router) |r| {
            if (r.armCount(.dense_ffn) > arm_i and
                (r.kvStale(.dense_ffn, arm_i) or (use_alt != previous_alt and r.specUnverified(.dense_ffn, arm_i))))
            {
                resetWorkerKv(active_in) catch |e| {
                    r.deny(.dense_ffn, arm_i);
                    return e;
                };
                active_kv.* = 0;
            }
        }

        // After an intervention even the inactive route may be ahead of the anchor.
        if (active_kv.* > want_len) {
            trimKv(active_in, active_kv.* - want_len) catch |e| {
                if (router) |r| r.deny(.dense_ffn, if (use_alt) 1 else 0);
                return e;
            };
            active_kv.* = want_len;
        }
        if (pending == null and drafter_kv_len > want_len) {
            try drafter.?.commitTrim(drafter_kv_len - want_len, false);
            drafter_kv_len = want_len;
        }
        if (active_kv.* < want_len) {
            syncWorkerKv(active_in, active_out, history.items[active_kv.*..want_len], &hooks) catch |e| {
                if (router) |r| r.deny(.dense_ffn, if (use_alt) 1 else 0);
                return e;
            };
            active_kv.* = want_len;
        }
        if (spill) {
            mc.stats.kv_host_steps += 1;
            const cold_len = if (use_alt) &prim_kv_len else &alt_kv_len;
            if (cold_len.* != 0 and router.?.canServe(.dense_ffn, 1 - arm_i, 0)) {
                // Discard the old history only after the host acknowledged the prefix.
                try resetWorkerKv(if (use_alt) drv_in else alt_target.?.in_ch);
                cold_len.* = 0;
                router.?.setKvLen(.dense_ffn, 1 - arm_i, 0);
                mc.stats.kv_evictions += 1;
            }
        }
        if (use_alt != previous_alt) stats.arm_switches += 1;
        previous_alt = use_alt;
        defer if (router) |r| {
            if (r.armCount(.dense_ffn) > arm_i) r.setKvLen(.dense_ffn, arm_i, active_kv.*);
        };

        // A single-row VERIFY gives K=0 the same compact margin and atomic
        // commit boundary as speculation, even on a tiny output mailbox.
        const rem = n_decode - tokens.items.len;
        const target_k = if (lose_streak >= losing_abort_streak) 0 else @min(@as(usize, dec.draft_k), rem - 1);
        const mono = stats.spec_disabled or target_k == 0 or dec.route_mode == .monolith_direct;
        var draft: []const u32 = undefined;
        var used_model_drafter = false;
        var draft_ms: f32 = 0.0;
        var probe_us: i128 = 0;

        if (!mono and dec.route_mode == .spec_model_draft and drafter != null) {
            const d = drafter.?;
            used_model_drafter = true;
            if (pending != null and pending_anchor == last and !dec.adjust_draft) {
                // Free already-prefetched drafts (already resident in drafter KV).
                draft = pending.?;
                pending = null;
            } else {
                if (pending) |p| {
                    try d.commitTrim(p.len, false);
                    drafter_kv_len -= p.len;
                    pending = null;
                }
                // Catch up drafter KV if we returned from monolith or n-gram fallback.
                const pair = d.pair_ok and target_k <= 512 and want_len - drafter_kv_len == 1;
                while (!pair and drafter_kv_len < want_len) {
                    const count = @min(want_len - drafter_kv_len, d.inp.capacity / 4, 512);
                    if (count == 0) return error.ProtocolViolation;
                    try d.prefillSend(history.items[drafter_kv_len..][0..count]);
                    try d.prefillDrain();
                    drafter_kv_len += count;
                }
                const td0 = nowUs();
                const prior = if (pair) history.items[drafter_kv_len] else null;
                draft = try d.draft(last, target_k, if (dec.adjust_draft) &mc.stats.tier2_overrides else null, prior, dec.price_descendants);
                draft_ms = @as(f32, @floatFromInt(nowUs() - td0)) / 1000.0;
                drafter_kv_len = want_len + draft.len;
                mc.tap.observeStageLatency(.draft, draft_ms);
            }
        } else {
            // Zero-latency local n-gram self-draft (discard any pending model prefetch first).
            if (drafter) |d| {
                if (pending) |p| {
                    try d.commitTrim(p.len, false);
                    drafter_kv_len -= p.len;
                    pending = null;
                }
            }
            draft = if (mono) &.{} else if (copy.len > 0)
                copy[0..@min(copy.len, target_k)]
            else
                try ngramDraft(alloc, history.items, target_k, 3);
        }

        // If n-gram found no match, fall back cleanly to 1-token verify (or direct decode).
        const s = 1 + draft.len;

        const tv0 = nowUs();
        if (dec.scalar_target) {
            // Bypass compact VERIFY: native llama uses full-vocabulary fp32 argmax.
            try feed(active_in, &.{last}, hooks.pieceFlag(), false);
        } else {
            const heat: u32 = if (mc.cfg.hot_slots != 0 and mc.heat_prof != null) mailbox.lsp1.LSP1_WANT_EXPERTS else 0;
            const stable: u32 = if (!mono and mc.cfg.shared_gpu and mc.cfg.max_k == 3 and learned)
                mailbox.lsp1.LSP1_VERIFY_STABLE
            else
                0;
            try sendVerify(alloc, &scratch, active_in, last, draft, hooks.pieceFlag() | FLAG.FLAG_VERIFY | FLAG.FLAG_SEND_LOGITS | heat | stable);
        }

        // Optimistic next-round draft prefetch overlap — gated by metacontroller!
        var pref: ?[]u32 = null;
        var k_pref: usize = 0;
        if (used_model_drafter and dec.prefetch_enabled and draft.len >= 1 and rem > s + 1) {
            const d = drafter.?;
            k_pref = @min(@as(usize, dec.draft_k) + 1, rem - s);
            const tp0 = nowUs();
            pref = try d.draft(draft[draft.len - 1], k_pref, null, null, false);
            const pref_ms = @as(f32, @floatFromInt(nowUs() - tp0)) / 1000.0;
            drafter_kv_len += k_pref;
            mc.tap.observeStageLatency(.draft, draft_ms + pref_ms);
        }

        const step_out = try consumeStep(alloc, &scratch, active_out, &mc.tap, &hooks);
        if (step_out.has_experts) {
            if (mc.cfg.hot_slots == 0 or mc.heat_prof == null) return error.ProtocolViolation;
            try applyExpertHeat(alloc, mc, active_in, active_out, &hooks);
        }
        const verify_ms = @as(f32, @floatFromInt(nowUs() - tv0)) / 1000.0;
        if (use_alt) {
            mc.tap.observeAltRouteLatency(verify_ms);
        } else {
            mc.tap.observeStageLatency(.verify, verify_ms);
        }

        const m = try matchedPrefix(draft, step_out.toks);
        observeSpecRound(&stats, draft.len, m);
        lose_streak = stats.abort_streak;
        const emit = step_out.toks[0 .. m + 1];
        const before = tokens.items.len;
        const acc_before = stats.accepted;
        stats.offered += draft.len;
        stats.arm_offered[arm_i] += @intCast(draft.len);
        const rewind = try emitBatch(alloc, &hooks, &stats, &tokens, n_decode, step_out, emit.len, draft.len);
        const retained = emit[0 .. tokens.items.len -| before];
        stats.arm_toks[arm_i] += @intCast(retained.len);
        stats.arm_accepted[arm_i] += @intCast(stats.accepted - acc_before);
        const prior = before -| tokens.items.len;
        if (prior > 0) {
            history.shrinkRetainingCapacity(history.items.len - prior);
            mc.tap.rewind(prior);
        }
        try history.appendSlice(alloc, retained);
        last = tokens.items[tokens.items.len - 1];
        active_kv.* += emit.len;
        if (router) |r| {
            if (r.armCount(.dense_ffn) >= 2) {
                r.record(.dense_ffn, arm_i, @intFromFloat(verify_ms * 1000.0), retained.len);
            }
        }
        if (step_out.verify_gaps_len > 0 and retained.len > 0) {
            _ = mc.tap.observeVerifyGapsF16(step_out.verify_gaps[0..step_out.verify_gaps_len], retained.len - 1);
        }

        const done = stats.stopped or tokens.items.len >= n_decode;
        const end = done and end_last and !use_alt;
        var parity_ok = false;
        if (tracing) {
            const probe_start = nowUs();
            parity_ok = try probeGreedy(active_in, active_out, anchor, step_out.toks.len, emit, end, &hooks);
            probe_us = nowUs() - probe_start; // diagnostic work is not action cost
            stats.parity_probes += 1;
            if (!parity_ok) stats.parity_fails += 1;
        } else {
            try feed(active_in, &.{@intCast(step_out.toks.len - emit.len)}, FLAG.FLAG_COMMIT, end);
        }

        var anchor_hit = false;
        if (rewind > 0) {
            const rb0 = nowUs();
            try trimKv(active_in, rewind);
            active_kv.* -= rewind;
            const keep = history.items.len - 1;
            if (drafter_kv_len > keep) {
                try drafter.?.commitTrim(drafter_kv_len - keep, false);
                drafter_kv_len = keep;
            }
            pending = null;
            stats.rollback_us += nowUs() - rb0;
        } else if (used_model_drafter) {
            const d = drafter.?;
            if (pref == null) {
                if (m < draft.len) {
                    const trim_d = draft.len - 1 - m;
                    try d.commitTrim(trim_d, done and end_last);
                    drafter_kv_len -= trim_d;
                } else if (done) {
                    if (end_last) try d.commitTrim(0, true);
                } else if (!d.pair_ok) {
                    const one = [_]u32{draft[draft.len - 1]};
                    _ = try d.ingest(&one);
                    drafter_kv_len += 1;
                }
            } else {
                const k = draft.len;
                var trim_n: usize = 0;
                if (m < k) {
                    trim_n = k + k_pref - 1 - m;
                } else if (pref.?[0] == emit[emit.len - 1]) {
                    anchor_hit = true;
                    if (done) {
                        // End of generation: trim unused prefetched tokens cleanly.
                        trim_n = k_pref - 1;
                    } else {
                        trim_n = 0;
                        pending = pref.?[1..k_pref];
                        pending_anchor = emit[emit.len - 1];
                    }
                } else {
                    trim_n = k_pref - 1;
                }
                if (trim_n > 0 or (done and end_last)) {
                    try d.commitTrim(trim_n, done and end_last);
                    drafter_kv_len -= trim_n;
                }
            }
        } else if (done and end_last) {
            if (drafter) |d| try d.commitTrim(0, true);
        }

        const round_us_net = @max(@as(i128, 1), (nowUs() - round_t0) - probe_us);
        stats.arm_decode_us[arm_i] += @intCast(round_us_net);
        stats.last_arm = @intCast(arm_i);
        const round_ms = @as(f32, @floatFromInt(round_us_net)) / 1000.0;
        mc.recordOutcome(
            retained,
            draft.len,
            @min(m, retained.len),
            if (mono) .monolith_direct else if (used_model_drafter) .spec_model_draft else .spec_ngram_draft,
            pref != null,
            anchor_hit,
            round_ms,
            parity_ok,
        );

        if (done) {
            if (end_last) {
                const z = [_]u32{0};
                if (use_alt) {
                    try feed(drv_in, &z, FLAG.FLAG_COMMIT, true);
                    try feed(alt_target.?.in_ch, &z, FLAG.FLAG_COMMIT, true);
                } else if (alt_target) |at| {
                    try feed(at.in_ch, &z, FLAG.FLAG_COMMIT, true);
                }
            }
            break;
        }
    }

    stats.t_decode_s = @as(f64, @floatFromInt(nowUs() - t1)) / 1e6;
    return .{ .tokens = tokens.items, .stats = stats };
}

test "inline verify pieces retain contiguous IDs, reject truncation and allow legacy echo" {
    const ids = [_]u32{ 7, 42 };
    const legacy = try Step.fromRecord(&ids, .{ 1, 2, 1 }, mailbox.lsp1.LSP1_WANT_PIECES);
    try std.testing.expect(try legacy.piece(0) == null);
    const width = 1 + Step.stride;
    const shape = [3]u32{ 1, 2, width };
    const flags = mailbox.lsp1.LSP1_HAS_PIECES | FLAG.FLAG_VERIFY;
    try std.testing.expectError(error.ProtocolViolation, Step.fromRecord(&ids, shape, flags));
    var packet: [2 * width]u32 = @splat(0);
    @memcpy(packet[0..2], &ids);
    const second = 2 + Step.stride;
    packet[second] = 2;
    @memcpy(std.mem.sliceAsBytes(packet[second + 1 ..])[0..2], "ok");
    const step = try Step.fromRecord(&packet, shape, flags);
    try std.testing.expectEqualSlices(u32, &ids, step.toks);
    try std.testing.expectEqualStrings("ok", (try step.piece(1)).?);
    packet[second] = mailbox.lsp1.LSP1_PIECE_BYTES + 1;
    try std.testing.expectError(error.ProtocolViolation, step.piece(1));
}

test "short VERIFY must end on the first mismatch before trimming actual rows" {
    const draft = [_]u32{ 5, 6, 7 };
    try std.testing.expectEqual(1, try matchedPrefix(&draft, &.{ 5, 9 }));
    try std.testing.expectEqual(1, try matchedPrefix(&draft, &.{ 5, 9, 2, 4 }));
    try std.testing.expectEqual(3, try matchedPrefix(&draft, &.{ 5, 6, 7, 8 }));
    try std.testing.expectError(error.ProtocolViolation, matchedPrefix(&draft, &.{}));
    try std.testing.expectError(error.ProtocolViolation, matchedPrefix(&draft, &.{ 5, 6 }));
    try std.testing.expectError(error.ProtocolViolation, matchedPrefix(&draft, &.{ 1, 2 }));
    try std.testing.expectError(error.ProtocolViolation, matchedPrefix(&draft, &.{ 1, 2, 3, 4, 5 }));
}

test "copy-span round observer tracks depth histogram and losing streak" {
    var stats = Stats{};
    observeSpecRound(&stats, 3, 3); // full accept: streak resets
    observeSpecRound(&stats, 3, 0); // full reject: streak 1
    observeSpecRound(&stats, 3, 0); // full reject: streak 2 -> abort threshold
    try std.testing.expectEqual(3, stats.spec_rounds);
    try std.testing.expectEqual(2, stats.abort_streak);
    try std.testing.expectEqual(1, stats.survial_hist[3]);
    try std.testing.expectEqual(2, stats.survial_hist[0]);
    observeSpecRound(&stats, 0, 0); // no draft offered: not a loss, streak resets
    try std.testing.expectEqual(0, stats.abort_streak);
}

test "only a verified EOG stops emission, including position one and the token limit" {
    const alloc = std.testing.allocator;
    var tokens = std.ArrayList(u32).empty;
    defer tokens.deinit(alloc);
    var ids = [_]u32{ 11, 12, 13 };
    const hooks = Hooks{ .stop_on_eog = true };
    var stats = Stats{};
    const shift = mailbox.lsp1.LSP1_EOG_SHIFT;
    try std.testing.expectError(error.ProtocolViolation, Step.fromRecord(&ids, .{ 1, 3, 1 }, 4 << shift));
    var step = try Step.fromRecord(&ids, .{ 1, 3, 1 }, FLAG.FLAG_VERIFY | (1 << 30) | (3 << shift));
    _ = try emitBatch(alloc, &hooks, &stats, &tokens, 2, step, 1, 2);
    try std.testing.expect(!stats.stopped);
    _ = try emitBatch(alloc, &hooks, &stats, &tokens, 2, step, 3, 2);
    try std.testing.expectEqualStrings("length", stats.finishReason());
    try std.testing.expectEqual(null, stats.terminal_id);
    try std.testing.expectEqualSlices(u32, &.{ 11, 11 }, tokens.items);
    tokens.clearRetainingCapacity();
    _ = try emitBatch(alloc, &hooks, &stats, &tokens, 3, step, 3, 2);
    try std.testing.expectEqualStrings("stop", stats.finishReason());
    try std.testing.expectEqual(@as(?u32, 13), stats.terminal_id);
    try std.testing.expectEqualSlices(u32, &.{ 11, 12 }, tokens.items);
    tokens.clearRetainingCapacity();
    stats = .{};
    step.eog = 1;
    _ = try emitBatch(alloc, &hooks, &stats, &tokens, 1, step, 1, 0);
    try std.testing.expect(stats.stopped and tokens.items.len == 0);
    try std.testing.expectEqual(@as(?u32, 11), stats.terminal_id);
}

test "checkpoint protects a verified prefix when a loop straddles its boundary" {
    const alloc = std.testing.allocator;
    var w = try coherence.Watchdog.init(alloc, .{});
    defer w.deinit(alloc);
    var tokens = std.ArrayList(u32).empty;
    defer tokens.deinit(alloc);
    const hooks = Hooks{ .watch = &w, .intervene = true };
    var stats = Stats{};
    const step = Step{ .toks = &.{9} };
    for (0..2) |_| _ = try emitBatch(alloc, &hooks, &stats, &tokens, 3, step, 1, 0);
    stats.anchor_len = tokens.items.len;
    try std.testing.expectEqual(1, try emitBatch(alloc, &hooks, &stats, &tokens, 3, step, 1, 0));
    try std.testing.expectEqualSlices(u32, &.{9, 9}, tokens.items);
    try std.testing.expectEqual(2, w.filled);
}

/// Reads its prompt in 20 ms batches, then answers every frame with token 7 after 10 ms.
const SlowPrompt = struct {
    in_ch: *Channel,
    out_ch: *Channel,
    batches: u32,
    reports: bool,
    stalls: bool,

    fn loop(self: *SlowPrompt) void {
        var prompt = true;
        while (true) {
            self.in_ch.wait(2) catch return;
            const flags = self.in_ch.peek().flags;
            self.in_ch.ack();
            if (flags & mailbox.FLAG_END != 0) return;
            if (prompt) {
                for (0..self.batches) |_| {
                    os.sleepNs(20 * std.time.ns_per_ms);
                    if (self.reports) self.out_ch.noteProgress();
                }
                if (self.stalls) return;
                prompt = false;
            } else os.sleepNs(10 * std.time.ns_per_ms);
            const tok = [_]u32{7};
            _ = self.out_ch.produce(std.mem.sliceAsBytes(&tok), .{ 1, 1, 0 }, 0, false) catch return;
        }
    }
};

/// Twenty prompt batches, so a loaded machine cannot turn one slow step into a timeout.
const slow_prompt_budget = 400 * std.time.us_per_ms;

/// Asks that worker for eight tokens under that budget; returns how many came back.
fn runSlowPrompt(name: []const u8, batches: u32, reports: bool, stalls: bool, elapsed_us: *i128) !usize {
    const alloc = std.testing.allocator;
    var inn = try openLiveChan(alloc, name, "in");
    defer {
        inn.ch.close();
        os.unlink(inn.path);
        alloc.free(inn.path);
    }
    var out = try openLiveChan(alloc, name, "out");
    defer {
        out.ch.close();
        os.unlink(out.path);
        alloc.free(out.path);
    }
    // The worker holds its own view of each channel, as a second process would.
    var worker_in = try Channel.open(inn.path, false, 1);
    defer worker_in.close();
    var worker_out = try Channel.open(out.path, false, 1);
    defer worker_out.close();
    var stage = SlowPrompt{ .in_ch = &worker_in, .out_ch = &worker_out, .batches = batches, .reports = reports, .stalls = stalls };
    const budget = slow_prompt_budget;
    const start = nowUs();
    var lease = Lease.init(start + budget, budget, .{ &out.ch, null, null });
    lease.inputs[0] = &inn.ch;
    inn.ch.produce_deadline_us = start + budget;
    const thread = try std.Thread.spawn(.{}, SlowPrompt.loop, .{&stage});
    const chunks = [_][]const u32{&.{ 1, 2, 3 }};
    const res = runPipeline(alloc, &inn.ch, &out.ch, &chunks, 8, false, false, .{ .deadline_us = start + budget, .lease = &lease });
    elapsed_us.* = nowUs() - start;
    inn.ch.produce_deadline_us = nowUs() + 2 * std.time.us_per_s;
    _ = inn.ch.produce(&.{ 0, 0, 0, 0 }, .{ 1, 1, 0 }, FLAG.FLAG_COMMIT | FLAG.FLAG_END, true) catch {};
    thread.join();
    const got = try res;
    defer alloc.free(got.tokens);
    return got.tokens.len;
}

test "a prompt that outlasts the deadline finishes while the worker reports progress" {
    var us: i128 = 0;
    try std.testing.expectEqual(8, try runSlowPrompt("lease-long", 50, true, false, &us));
    try std.testing.expect(us > 2 * slow_prompt_budget); // 50 batches sleep for 1 s
}

test "a worker that reports no progress keeps the fixed deadline" {
    // Without the deadline this prompt would finish: it takes 1 s and the worker answers.
    var us: i128 = 0;
    try std.testing.expectError(error.Timeout, runSlowPrompt("lease-silent", 50, false, false, &us));
}

test "a worker that stalls in the middle of a prompt is still caught" {
    // Without the deadline this wait would outlast the worker, which is gone.
    var us: i128 = 0;
    try std.testing.expectError(error.Timeout, runSlowPrompt("lease-stall", 4, true, true, &us));
}

test "the end of a reported prompt renews the deadline for the answer, on every channel" {
    const alloc = std.testing.allocator;
    var out = try openLiveChan(alloc, "lease-done", "out");
    defer {
        out.ch.close();
        os.unlink(out.path);
        alloc.free(out.path);
    }
    var inn = try openLiveChan(alloc, "lease-done", "in");
    defer {
        inn.ch.close();
        os.unlink(inn.path);
        alloc.free(inn.path);
    }
    const old = nowUs() - 1;
    const budget = 60 * std.time.us_per_s;
    var lease = Lease.init(old, budget, .{ &out.ch, null, null });
    lease.inputs[0] = &inn.ch;
    inn.ch.produce_deadline_us = old;
    const hooks = Hooks{ .deadline_us = old, .lease = &lease };
    hooks.promptDone(); // nothing reported: a short prompt keeps the deadline it started with
    try std.testing.expectEqual(old, hooks.deadline().?);
    out.ch.noteProgress();
    const before = nowUs();
    hooks.promptDone();
    const renewed = hooks.deadline().?;
    try std.testing.expect(renewed >= before + budget);
    try std.testing.expectEqual(renewed, inn.ch.produce_deadline_us.?);
    hooks.promptDone(); // one report renews it once
    try std.testing.expectEqual(renewed, hooks.deadline().?);
}

test "every worker that reads the prompt keeps the request alive, a drafter's wait included" {
    const alloc = std.testing.allocator;
    var chans: [4]LiveChan = undefined;
    var opened: usize = 0;
    defer for (chans[0..opened]) |*c| {
        c.ch.close();
        os.unlink(c.path);
        alloc.free(c.path);
    };
    for (&chans, [_][]const u8{ "out", "dout", "aout", "din" }) |*c, name| {
        c.* = try openLiveChan(alloc, "lease-all", name);
        opened += 1;
    }
    const budget = 60 * std.time.us_per_s;
    // Counters never reset between requests: what an earlier one reported must not renew this one.
    chans[1].ch.noteProgress();
    for (0..3) |i| {
        const old = nowUs() - 1;
        var lease = Lease.init(old, budget, .{ &chans[0].ch, &chans[1].ch, &chans[2].ch });
        try std.testing.expect(!lease.renew());
        chans[i].ch.noteProgress();
        const before = nowUs();
        try std.testing.expect(lease.renew());
        try std.testing.expect(lease.deadline_us >= before + budget);
        try std.testing.expect(!lease.renew());
    }

    // The drafter has answered, but only after the deadline the request started with.
    const tok = [_]u32{7};
    var worker = try Channel.open(chans[1].path, false, 1);
    defer worker.close();
    _ = try worker.produce(std.mem.sliceAsBytes(&tok), .{ 1, 1, 0 }, 0, false);
    const old = nowUs() - 1;
    var lease = Lease.init(old, budget, .{ &chans[0].ch, &chans[1].ch, null });
    var d = Drafter{ .inp = &chans[3].ch, .out = &chans[1].ch, .deadline_us = old, .lease = &lease, .alloc = alloc };
    try std.testing.expectError(error.Deadline, d.prefillDrain()); // no worker reported
    chans[0].ch.noteProgress(); // the target is still reading
    try d.prefillDrain();
}

test "waitBudget honors the remaining deadline" {
    var h = Hooks{};
    // no deadline -> full default budget
    try std.testing.expectEqual(@as(f64, 600.0), waitBudget(&h));
    // deadline past the default cap -> still the cap
    h.deadline_us = nowUs() + 700 * std.time.us_per_s;
    try std.testing.expectEqual(@as(f64, 600.0), waitBudget(&h));
    // deadline 50ms out -> ~0.05s remains
    h.deadline_us = nowUs() + 50 * std.time.us_per_ms;
    const w = waitBudget(&h);
    try std.testing.expect(w > 0 and w <= 0.06);
    // deadline past -> floor, consume fails fast rather than wedging
    h.deadline_us = nowUs() - 1;
    try std.testing.expect(waitBudget(&h) <= 0.05);
}

const suffix_residual = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
const suffix_good = [_]u8{ 9, 0, 0, 0 };
const suffix_bad = [_]u8{ 8, 0, 0, 0 };

fn openSuffix(path: *[256:0]u8, tag: u8, name: []const u8) !Channel {
    var tbuf: [256]u8 = undefined;
    const z = try std.fmt.bufPrintSentinel(path, "{s}/lsp-m10-{d}-{c}-{s}", .{ os.tempDir(&tbuf), os.getpid(), tag, name }, 0);
    os.unlink(z);
    return mailbox.Channel.create(z, name, 256, mailbox.DTYPE_U32, 3);
}

test "routeSuffix payback stays pinned and refuses a divergent sampler" {
    const tags = [_]u8{ 'p', 's', 'd' };
    var paths: [5][256:0]u8 = undefined;
    for (tags, 0..) |tag, case| {
        var src = try openSuffix(&paths[0], tag, "src");
        defer src.close();
        defer os.unlink(std.mem.sliceTo(&paths[0], 0));
        var a_in = try openSuffix(&paths[1], tag, "ain");
        defer a_in.close();
        defer os.unlink(std.mem.sliceTo(&paths[1], 0));
        var a_out = try openSuffix(&paths[2], tag, "aout");
        defer a_out.close();
        defer os.unlink(std.mem.sliceTo(&paths[2], 0));
        var b_in = try openSuffix(&paths[3], tag, "bin");
        defer b_in.close();
        defer os.unlink(std.mem.sliceTo(&paths[3], 0));
        var b_out = try openSuffix(&paths[4], tag, "bout");
        defer b_out.close();
        defer os.unlink(std.mem.sliceTo(&paths[4], 0));

        var r = component_router.ComponentRouter.init();
        r.transfer_us = 500;
        r.hysteresis_ratio = 1.15;
        r.sustain_need = if (case == 0) 4 else 1;
        r.horizon_steps[@intFromEnum(component_router.Component.sampler)] = 20;
        _ = try r.register(.sampler, 10, &a_in, &a_out);
        _ = try r.register(.sampler, 20, &b_in, &b_out);
        r.noteOutput(.sampler, 0, &suffix_residual, &suffix_good);
        r.noteOutput(.sampler, 1, &suffix_residual, &suffix_good);
        for (0..6) |_| {
            r.record(.sampler, 0, 2000, 1);
            r.record(.sampler, 1, 500, 1);
        }
        _ = try src.produce(&suffix_residual, .{ 1, 4, 1 }, 0, false);
        const live = if (case == 2) &suffix_bad else &suffix_good;
        _ = try a_out.produce(&suffix_good, .{ 1, 1, 1 }, 0, false);
        _ = try b_out.produce(live, .{ 1, 1, 1 }, 0, false);
        const hooks = Hooks{};
        if (case == 2) {
            try std.testing.expectError(error.DivergentOutput, routeSuffix(&r, &src, &hooks));
            try std.testing.expect(!r.outputEqual(.sampler, 1));
        } else {
            const got = try routeSuffix(&r, &src, &hooks);
            const want = if (case == 0) &a_out else &b_out;
            try std.testing.expectEqual(want, got);
            try std.testing.expectEqual(@as(u16, if (case == 0) 10 else 20), r.currentArm(.sampler).?.id);
        }
    }
}

fn foldStage(_: *anyopaque, stage: u16, state: u32, ids: []const u32) u32 {
    var s = state;
    for (ids) |id| s = s *% 16777619 +% id +% @as(u32, stage) +% 1;
    return s;
}

fn overlaps(a: StageStamp, b: StageStamp) bool {
    return a.ready_us < b.finish_us and b.ready_us < a.finish_us;
}

fn expectNoOverlap(stamps: []const StageStamp) !void {
    for (stamps, 0..) |a, i| {
        try std.testing.expect(a.finish_us > a.ready_us);
        for (stamps[i + 1 ..]) |b| if (overlaps(a, b)) return error.Overlap;
    }
}

fn expectSomeOverlap(stamps: []const StageStamp) !void {
    for (stamps, 0..) |a, i| {
        for (stamps[i + 1 ..]) |b| {
            if (a.stage != b.stage and overlaps(a, b)) return;
        }
    }
    return error.NoOverlap;
}

fn expectSingleWriter(stamps: []const StageStamp) !void {
    for (stamps, 0..) |a, i| {
        try std.testing.expect(a.writer != 0);
        for (stamps[i + 1 ..]) |b| {
            if (a.stage == b.stage and overlaps(a, b)) return error.StageBusy;
        }
    }
}

fn expectCausal(stamps: []const StageStamp) !void {
    for (stamps) |a| {
        for (stamps) |b| {
            if (a.kind != b.kind) continue;
            const same_chunk = a.chunk == b.chunk and a.stage > 0 and a.stage - 1 == b.stage;
            const prev_chunk = a.stage == b.stage and a.chunk > 0 and a.chunk - 1 == b.chunk;
            if ((same_chunk or prev_chunk) and a.ready_us < b.finish_us) return error.CausalOrder;
        }
    }
    var last_prefill: i128 = 0;
    var prev_decode: i128 = 0;
    var saw_decode = false;
    for (stamps) |s| {
        if (s.kind == 0) {
            if (saw_decode) return error.CausalOrder;
            if (s.finish_us > last_prefill) last_prefill = s.finish_us;
        } else {
            if (!saw_decode and s.ready_us < last_prefill) return error.CausalOrder;
            if (saw_decode and s.ready_us < prev_decode) return error.CausalOrder;
            saw_decode = true;
            prev_decode = s.finish_us;
        }
    }
    try std.testing.expect(saw_decode);
}

test "stage slot rejects a second writer" {
    var slot = StageSlot{};
    try slot.enter(1);
    try std.testing.expectError(error.StageBusy, slot.enter(2));
    try std.testing.expectError(error.StageOwner, slot.leave(2));
    try slot.leave(1);
    try slot.enter(2);
}

test "chunk pipe matches serial split at 1/2/4/8 chunks" {
    const alloc = std.testing.allocator;
    var ctx: u8 = 0;
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var saved: ?[]u32 = null;
    defer if (saved) |t| alloc.free(t);
    var saved_state = [_]u32{ 0, 0 };
    var have = false;
    for ([_]usize{ 1, 2, 4, 8 }) |n_chunks| {
        var buf: [8][]const u32 = undefined;
        const width = prompt.len / n_chunks;
        for (0..n_chunks) |i| buf[i] = prompt[i * width ..][0..width];
        const chunks = buf[0..n_chunks];
        var serial = try ChunkPipe.init(alloc, 2, 1, true, foldStage, &ctx);
        defer serial.deinit();
        var ch: Channel = undefined;
        const serial_res = try runPipeline(alloc, &ch, &ch, chunks, 4, false, false, .{ .chunk_pipe = &serial });
        defer alloc.free(serial_res.tokens);
        try expectCausal(serial.stamps.items);
        try expectSingleWriter(serial.stamps.items);
        try expectNoOverlap(serial.stamps.items);
        try std.testing.expectEqual(@as(u32, 0), serial.credits.held);
        try std.testing.expectEqual(@as(usize, 4), serial_res.tokens.len);
        try std.testing.expect(serial_res.tokens[0] != serial_res.tokens[1]);
        if (!have) {
            saved = try alloc.dupe(u32, serial_res.tokens);
            saved_state = .{ serial.state[0], serial.state[1] };
            have = true;
        } else {
            try std.testing.expectEqualSlices(u32, saved.?, serial_res.tokens);
            try std.testing.expectEqual(saved_state[0], serial.state[0]);
            try std.testing.expectEqual(saved_state[1], serial.state[1]);
        }
        for ([_]u32{ 1, 2, 4, 8 }) |bound| {
            var pipe = try ChunkPipe.init(alloc, 2, bound, false, foldStage, &ctx);
            defer pipe.deinit();
            const res = try runPipeline(alloc, &ch, &ch, chunks, 4, false, false, .{ .chunk_pipe = &pipe });
            defer alloc.free(res.tokens);
            try std.testing.expectEqualSlices(u32, serial_res.tokens, res.tokens);
            try std.testing.expectEqual(serial.state[0], pipe.state[0]);
            try std.testing.expectEqual(serial.state[1], pipe.state[1]);
            try std.testing.expect(pipe.credits.max_held <= @min(bound, 2));
            try std.testing.expectEqual(@as(u32, 0), pipe.credits.held);
            try expectCausal(pipe.stamps.items);
            try expectSingleWriter(pipe.stamps.items);
            if (bound >= 2 and n_chunks >= 2) {
                try std.testing.expectEqual(@as(u32, 2), pipe.credits.max_held);
                try expectSomeOverlap(pipe.stamps.items);
                try std.testing.expectEqual(@as(u32, 0), pipe.credits.backpressure);
            } else {
                try expectNoOverlap(pipe.stamps.items);
            }
            if (bound == 1 and n_chunks > 1) try std.testing.expect(pipe.credits.backpressure > 0);
            var decodes: usize = 0;
            for (pipe.stamps.items) |s| {
                if (s.kind == 1) decodes += 1;
            }
            try std.testing.expectEqual(@as(usize, 6), decodes);
        }
    }
}

test "prefill chunk pipe does not read the channel" {
    const alloc = std.testing.allocator;
    var ctx: u8 = 0;
    var pipe = try ChunkPipe.init(alloc, 2, 2, false, foldStage, &ctx);
    defer pipe.deinit();
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(alloc);
    var scratch: std.ArrayList(u32) = .empty;
    defer scratch.deinit(alloc);
    var stats = Stats{};
    var ch: Channel = undefined;
    const ids = [_]u32{ 4, 5, 6, 7 };
    const chunks = [_][]const u32{ids[0..2], ids[2..]};
    const hooks = Hooks{ .chunk_pipe = &pipe };
    try prefill(alloc, &scratch, &ch, &ch, &chunks, null, null, &hooks, &stats, &tokens, 1);
    try std.testing.expectEqual(pipe.committed(), tokens.items[0]);
    try std.testing.expectEqual(@as(usize, 4), pipe.stamps.items.len);
    try expectSingleWriter(pipe.stamps.items);
    const none: [0]u32 = .{};
    const empty = [_][]const u32{&none};
    try std.testing.expectError(error.InvalidLimit, prefill(
        alloc, &scratch, &ch, &ch, &empty, null, null, &hooks, &stats, &tokens, 1,
    ));
}

test "spec paths refuse an in-process chunk pipe" {
    const alloc = std.testing.allocator;
    var ctx: u8 = 0;
    var pipe = try ChunkPipe.init(alloc, 1, 1, true, foldStage, &ctx);
    defer pipe.deinit();
    const ids = [_]u32{1};
    const chunks = [_][]const u32{&ids};
    var ch: Channel = undefined;
    const hooks = Hooks{ .chunk_pipe = &pipe };
    try std.testing.expectError(error.ProtocolViolation, runPipeline(alloc, &ch, &ch, &chunks, 1, true, false, hooks));
    try std.testing.expectError(error.ProtocolViolation, runSpecPipeline(alloc, &ch, &ch, &chunks, &ids, 1, 1, null, false, false, hooks));
    var mc = metacontroller.MetaController.init(alloc, .{});
    defer mc.deinit();
    try std.testing.expectError(error.ProtocolViolation, runSteeredSpecPipeline(alloc, &ch, &ch, &chunks, &ids, 1, null, null, null, &mc, false, hooks));
}
test "prefill token credit follows the wait and memory floors" {
    try std.testing.expectEqual(@as(u32, 10), try prefillTokenCredit(100, 10, 4, 16, 1));
    try std.testing.expectEqual(@as(u32, 4), try prefillTokenCredit(10, 10, 4, 16, 1));
    try std.testing.expectEqual(@as(u32, 16), try prefillTokenCredit(1000, 1, 4, 16, 1));
    try std.testing.expectEqual(@as(u32, 4), try prefillTokenCredit(100, 10, 4, 16, 0));
    try std.testing.expectEqual(@as(u32, 4), try prefillTokenCredit(100, 10, 4, 16, 0.1));
    try std.testing.expectError(error.InvalidLimit, prefillTokenCredit(100, 0, 4, 16, 1));
    try std.testing.expectError(error.InvalidLimit, prefillTokenCredit(100, 10, 4, 16, 1.1));
}

test "lossy activation names are refused" {
    try refuseLossyActivation("");
    try refuseLossyActivation("f16");
    try refuseLossyActivation("bf16");
    try std.testing.expectError(error.LossyActivation, refuseLossyActivation("int4"));
    try std.testing.expectError(error.LossyActivation, refuseLossyActivation("pipeaxes"));
}

test "fixed chunks, same bus, and token cap keep serial ids" {
    const alloc = std.testing.allocator;
    var ctx: u8 = 0;
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var buf: [4][]const u32 = undefined;
    for (0..4) |i| buf[i] = prompt[i * 2 ..][0..2];
    const chunks = buf[0..4];
    var serial = try ChunkPipe.init(alloc, 4, 1, true, foldStage, &ctx);
    defer serial.deinit();
    var ch: Channel = undefined;
    const serial_res = try runPipeline(alloc, &ch, &ch, chunks, 3, false, false, .{ .chunk_pipe = &serial });
    defer alloc.free(serial_res.tokens);

    var vpipe = try ChunkPipe.init(alloc, 4, 2, false, foldStage, &ctx);
    defer vpipe.deinit();
    const vres = try runPipeline(alloc, &ch, &ch, chunks, 3, false, false, .{ .chunk_pipe = &vpipe });
    defer alloc.free(vres.tokens);
    try std.testing.expectEqualSlices(u32, serial_res.tokens, vres.tokens);
    try expectCausal(vpipe.stamps.items);
    try expectSingleWriter(vpipe.stamps.items);
    try expectVOverlap(vpipe.stamps.items, 4);

    var bus = try ChunkPipe.init(alloc, 4, 8, false, foldStage, &ctx);
    defer bus.deinit();
    bus.same_bus = true;
    const bres = try runPipeline(alloc, &ch, &ch, chunks, 3, false, false, .{ .chunk_pipe = &bus });
    defer alloc.free(bres.tokens);
    try std.testing.expectEqualSlices(u32, serial_res.tokens, bres.tokens);
    try expectNoOverlap(bus.stamps.items);
    try std.testing.expect(bus.credits.backpressure > 0);
    try std.testing.expectEqual(@as(u32, 1), bus.credits.max_held);

    var serial2 = try ChunkPipe.init(alloc, 2, 1, true, foldStage, &ctx);
    defer serial2.deinit();
    const s2 = try runPipeline(alloc, &ch, &ch, chunks, 3, false, false, .{ .chunk_pipe = &serial2 });
    defer alloc.free(s2.tokens);
    var capped = try ChunkPipe.init(alloc, 2, 8, false, foldStage, &ctx);
    defer capped.deinit();
    capped.token_credit = 2;
    const cres = try runPipeline(alloc, &ch, &ch, chunks, 3, false, false, .{ .chunk_pipe = &capped });
    defer alloc.free(cres.tokens);
    try std.testing.expectEqualSlices(u32, s2.tokens, cres.tokens);
    try expectNoOverlap(capped.stamps.items);

    var wide = try ChunkPipe.init(alloc, 2, 8, false, foldStage, &ctx);
    defer wide.deinit();
    wide.token_credit = 8;
    const wres = try runPipeline(alloc, &ch, &ch, chunks, 3, false, false, .{ .chunk_pipe = &wide });
    defer alloc.free(wres.tokens);
    try std.testing.expectEqualSlices(u32, s2.tokens, wres.tokens);
    try expectSomeOverlap(wide.stamps.items);

    var bad = try ChunkPipe.init(alloc, 2, 1, true, foldStage, &ctx);
    defer bad.deinit();
    const uneven = [_][]const u32{ prompt[0..2], prompt[2..5] };
    try std.testing.expectError(error.UnequalChunks, bad.schedulePrefill(&uneven));
    bad.codec = "int4";
    try std.testing.expectError(error.LossyActivation, bad.schedulePrefill(chunks));
}

fn expectVOverlap(stamps: []const StageStamp, n_stages: u16) !void {
    const mid = n_stages / 2;
    for (stamps) |a| {
        if (a.kind != 0 or a.stage < mid) continue;
        for (stamps) |b| {
            if (b.kind != 0 or b.chunk == a.chunk or b.stage >= mid) continue;
            if (overlaps(a, b)) return;
        }
    }
    return error.NoOverlap;
}
const LiveStage = struct {
    in_ch: *Channel,
    out_ch: *Channel,
    hop: bool,
    kv: [32]u32 = @splat(0),
    kv_len: usize = 0,
    failed: bool = false,
};

fn liveNextToken(kv: []const u32) u32 {
    const n = kv.len;
    const prev = if (n > 0) kv[n - 1] else 7;
    const prev2 = if (n > 1) kv[n - 2] else 13;
    return ((prev *% 31 +% prev2 *% 17 +% @as(u32, @intCast(n * 13 + 5))) % 997) + 1;
}

fn liveStageLoop(ctx: *LiveStage) void {
    var buf: [256]u8 align(4) = undefined;
    while (true) {
        ctx.in_ch.wait(8.0) catch {
            ctx.failed = true;
            return;
        };
        const rec = ctx.in_ch.peek();
        const end = rec.flags & mailbox.FLAG_END != 0;
        const flags = rec.flags;
        const nb: usize = @intCast(@min(rec.nbytes, buf.len));
        @memcpy(buf[0..nb], rec.payload[0..nb]);
        ctx.in_ch.ack();
        if (flags & mailbox.FLAG_COMMIT != 0) {
            if (end) return;
            continue;
        }
        const ids = @as([*]const u32, @ptrCast(@alignCast(&buf)))[0 .. nb / 4];
        if (ids.len == 0 or ids.len > 32 or ctx.kv_len + ids.len > ctx.kv.len) {
            ctx.failed = true;
            return;
        }
        if (ctx.hop) {
            var out: [32]u32 = undefined;
            for (ids, 0..) |id, i| out[i] = id +% 1;
            _ = ctx.out_ch.produce(std.mem.sliceAsBytes(out[0..ids.len]), .{ 1, @intCast(ids.len), 0 }, 0, end) catch {
                ctx.failed = true;
                return;
            };
        } else {
            var last: u32 = 0;
            for (ids) |id| {
                ctx.kv[ctx.kv_len] = id -% 1;
                ctx.kv_len += 1;
                last = liveNextToken(ctx.kv[0..ctx.kv_len]);
            }
            const one = [_]u32{last};
            _ = ctx.out_ch.produce(std.mem.sliceAsBytes(&one), .{ 1, 1, 0 }, 0, end) catch {
                ctx.failed = true;
                return;
            };
        }
        if (end) return;
    }
}

const LiveChan = struct { ch: Channel, path: [:0]u8 };

fn openLiveChan(alloc: std.mem.Allocator, session: []const u8, name: []const u8) !LiveChan {
    var buf: [mailbox.lsp1.LSP1_PATH_MAX]u8 = undefined;
    const path = try alloc.dupeSentinel(u8, try mailbox.channelPath(&buf, session, name), 0);
    errdefer alloc.free(path);
    os.unlink(path);
    const ch = try mailbox.Channel.create(path, name, 4096, mailbox.DTYPE_U32, 2);
    return .{ .ch = ch, .path = path };
}

fn runTwoStage(alloc: std.mem.Allocator, chunks: []const []const u32, trace: *LiveTrace) ![]u32 {
    var sbuf: [48]u8 = undefined;
    const session = try std.fmt.bufPrint(&sbuf, "m6{d}{d}", .{ os.getpid(), chunks.len });
    var inn = try openLiveChan(alloc, session, "in");
    defer {
        inn.ch.close();
        os.unlink(inn.path);
        alloc.free(inn.path);
    }
    var mid = try openLiveChan(alloc, session, "mid");
    defer {
        mid.ch.close();
        os.unlink(mid.path);
        alloc.free(mid.path);
    }
    var out = try openLiveChan(alloc, session, "out");
    defer {
        out.ch.close();
        os.unlink(out.path);
        alloc.free(out.path);
    }
    var hop = LiveStage{ .in_ch = &inn.ch, .out_ch = &mid.ch, .hop = true };
    var tail = LiveStage{ .in_ch = &mid.ch, .out_ch = &out.ch, .hop = false };
    const t_hop = try std.Thread.spawn(.{}, liveStageLoop, .{&hop});
    const t_tail = try std.Thread.spawn(.{}, liveStageLoop, .{&tail});
    const hooks = Hooks{ .live_trace = trace, .deadline_us = nowUs() + 8 * std.time.us_per_s };
    const res = runPipeline(alloc, &inn.ch, &out.ch, chunks, 3, false, true, hooks) catch |e| {
        _ = inn.ch.produce(&.{}, .{ 0, 0, 0 }, mailbox.FLAG_END, true) catch {};
        t_hop.join();
        t_tail.join();
        return e;
    };
    t_hop.join();
    t_tail.join();
    if (hop.failed or tail.failed) return error.ProtocolViolation;
    return res.tokens;
}

test "two-stage mailbox pipe matches serial chunks and stamps the overlap" {
    const alloc = std.testing.allocator;
    const prompt = [_]u32{ 3, 5, 7, 9, 11, 13, 15, 17 };
    var saved: ?[]u32 = null;
    defer if (saved) |t| alloc.free(t);
    for ([_]usize{ 1, 2, 4, 8 }) |n_chunks| {
        var buf: [8][]const u32 = undefined;
        const width = prompt.len / n_chunks;
        for (0..n_chunks) |i| buf[i] = prompt[i * width ..][0..width];
        var trace = LiveTrace.init(alloc, 2);
        defer trace.deinit();
        const tokens = try runTwoStage(alloc, buf[0..n_chunks], &trace);
        defer alloc.free(tokens);
        try std.testing.expectEqual(@as(usize, 3), tokens.len);
        try std.testing.expectEqual(@as(u32, 0), trace.credits.held);
        try std.testing.expect(trace.credits.max_held <= 2);
        if (saved == null) {
            saved = try alloc.dupe(u32, tokens);
        } else {
            try std.testing.expectEqualSlices(u32, saved.?, tokens);
        }
        if (n_chunks >= 2) {
            try std.testing.expectEqual(@as(u32, 2), trace.credits.max_held);
            var early: ?i128 = null;
            var late: ?i128 = null;
            for (trace.stamps.items) |s| {
                if (s.kind != 0) continue;
                if (s.stage == 0 and s.chunk == 1) early = s.ready_us;
                if (s.stage == 1 and s.chunk == 0) late = s.finish_us;
            }
            try std.testing.expect(early != null and late != null and early.? < late.?);
        }
    }
}

/// A whole-model target with an in-process drafter that knows the target but
/// errs on purpose: rounds cycle full accept, a wrong second proposal, no draft.
const ManagedStage = struct {
    in_ch: *Channel,
    out_ch: *Channel,
    kv: [256]u32 = @splat(0),
    kv_len: usize = 0,
    rounds: usize = 0,
    offered: usize = 0,
    accepted: usize = 0,
    /// Report one accepted proposal more than the tokens sent.
    lie: bool = false,
    /// Miss the first proposal of every round.
    hopeless: bool = false,
    plain_rounds: usize = 0,
    failed: bool = false,

    fn step(self: *ManagedStage, id: u32) u32 {
        self.kv[self.kv_len] = id;
        self.kv_len += 1;
        return liveNextToken(self.kv[0..self.kv_len]);
    }

    fn managed(self: *ManagedStage, anchor: u32, k: usize) !void {
        var draft: [16]u32 = undefined;
        const base = self.kv_len;
        var t = self.step(anchor);
        const n = if (self.rounds % 3 == 2 and !self.hopeless) 0 else k;
        self.plain_rounds += @intFromBool(k == 0);
        for (0..n) |i| {
            draft[i] = if ((self.rounds % 3 == 1 and i == 1) or self.hopeless) t +% 1 else t;
            t = self.step(t);
        }
        // Verify as the wire op would: the argmax after every row of [anchor, draft...].
        self.kv_len = base;
        var argmax: [17]u32 = undefined;
        argmax[0] = self.step(anchor);
        var m: usize = 0;
        while (m < n and draft[m] == argmax[m]) : (m += 1) argmax[m + 1] = self.step(draft[m]);
        self.rounds += 1;
        self.offered += n;
        self.accepted += m;
        _ = try self.out_ch.produce(std.mem.sliceAsBytes(argmax[0 .. m + 1]), .{ 1, @intCast(m + 1), 1 }, mailbox.lsp1.LSP1_MANAGED_DONE, false);
        // Priced like the GB10 worker: a plain step, a flat draft, and a cheaper row per proposal.
        const stats = ManagedStats{ .offered = @intCast(n), .accepted = @intCast(m + @intFromBool(self.lie)), .rows = @intCast(m + 1), .draft_us = if (n > 0) 4 else 0, .verify_us = @intCast(18 + 3 * n), .commit_us = 0 };
        _ = try self.out_ch.produce(std.mem.asBytes(&stats), .{ 1, mailbox.lsp1.LSP1_MANAGED_STATS, 1 }, 0, false);
    }

    fn loop(self: *ManagedStage) void {
        self.serve() catch {
            self.failed = true;
        };
    }

    fn serve(self: *ManagedStage) !void {
        var words: [64]u32 = undefined;
        while (true) {
            try self.in_ch.wait(8.0);
            const rec = self.in_ch.peek();
            const flags = rec.flags;
            const n: usize = @intCast(rec.nbytes / 4);
            if (n == 0 or n > words.len) return error.ProtocolViolation;
            @memcpy(std.mem.sliceAsBytes(words[0..n]), rec.payload[0 .. n * 4]);
            self.in_ch.ack();
            if (flags & mailbox.FLAG_COMMIT != 0) {
                if (words[0] > self.kv_len) return error.ProtocolViolation;
                self.kv_len -= words[0];
            } else if (flags & mailbox.lsp1.LSP1_MANAGED != 0) {
                if (n != 2 or words[1] > 15) return error.ProtocolViolation;
                try self.managed(words[0], words[1]);
            } else {
                var last: u32 = 0;
                for (words[0..n]) |id| last = self.step(id);
                _ = try self.out_ch.produce(std.mem.asBytes(&last), .{ 1, 1, 0 }, 0, false);
            }
            if (flags & mailbox.FLAG_END != 0) return;
        }
    }
};

const ManagedRun = struct { tokens: []u32, stats: Stats, stage: ManagedStage };

fn runManagedStage(alloc: std.mem.Allocator, tag: u8, k: ?usize, fault: enum { none, lie, hopeless }, reflex: *ManagedReflex) !ManagedRun {
    var sbuf: [48]u8 = undefined;
    const session = try std.fmt.bufPrint(&sbuf, "mg{d}{c}", .{ os.getpid(), tag });
    var inn = try openLiveChan(alloc, session, "in");
    defer {
        inn.ch.close();
        os.unlink(inn.path);
        alloc.free(inn.path);
    }
    var out = try openLiveChan(alloc, session, "out");
    defer {
        out.ch.close();
        os.unlink(out.path);
        alloc.free(out.path);
    }
    var stage = ManagedStage{ .in_ch = &inn.ch, .out_ch = &out.ch, .lie = fault == .lie, .hopeless = fault == .hopeless };
    const thread = try std.Thread.spawn(.{}, ManagedStage.loop, .{&stage});
    const chunks = [_][]const u32{&.{ 3, 5, 7, 9, 11, 13, 15, 17 }};
    const hooks = Hooks{ .deadline_us = nowUs() + 8 * std.time.us_per_s };
    const res = (if (k) |n_draft|
        runManagedPipeline(alloc, &inn.ch, &out.ch, &chunks, 40, n_draft, true, hooks, reflex)
    else
        runPipeline(alloc, &inn.ch, &out.ch, &chunks, 40, false, true, hooks)) catch |e| {
        _ = inn.ch.produce(&.{ 0, 0, 0, 0 }, .{ 1, 1, 0 }, mailbox.FLAG_COMMIT, true) catch {};
        thread.join();
        return e;
    };
    thread.join();
    if (stage.failed) {
        alloc.free(res.tokens);
        return error.ProtocolViolation;
    }
    return .{ .tokens = res.tokens, .stats = res.stats, .stage = stage };
}

test "managed rounds emit the plain decode's tokens and report the worker's own counts" {
    const alloc = std.testing.allocator;
    var plain_reflex = ManagedReflex{};
    const plain = try runManagedStage(alloc, 'p', null, .none, &plain_reflex);
    defer alloc.free(plain.tokens);
    try std.testing.expectEqual(@as(usize, 40), plain.tokens.len);
    for ([_]usize{ 0, 1, 3, 8 }) |k| {
        var reflex = ManagedReflex{};
        const got = try runManagedStage(alloc, 'm', k, .none, &reflex);
        defer alloc.free(got.tokens);
        try std.testing.expectEqualSlices(u32, plain.tokens, got.tokens);
        try std.testing.expectEqual(got.stage.offered, got.stats.offered);
        try std.testing.expectEqual(got.stage.accepted, got.stats.accepted);
        try std.testing.expectEqual(@as(u64, got.stage.rounds), got.stats.managed.rounds);
        try std.testing.expectEqual(got.stats.accepted + got.stage.rounds, got.stats.managed.rows);
        try std.testing.expectEqual(@as(u64, 18 * got.stage.rounds + 3 * got.stage.offered), got.stats.managed.verify_us);
        // One target token per round plus the prefill token account for every emitted ID.
        try std.testing.expectEqual(@as(usize, 40), 1 + got.stage.rounds + got.stats.accepted);
        if (k == 0) try std.testing.expectEqual(@as(usize, 0), got.stats.offered);
        if (k == 3) try std.testing.expect(got.stats.accepted > 0 and got.stats.accepted < got.stats.offered);
    }
    // A drafter that never matches is priced out: four rounds short of a proposal each, one plain step to
    // price, four more losing rounds, then one try after 4 and after 8 plain rounds.
    var lost_reflex = ManagedReflex{};
    const lost = try runManagedStage(alloc, 'h', 3, .hopeless, &lost_reflex);
    defer alloc.free(lost.tokens);
    try std.testing.expectEqualSlices(u32, plain.tokens, lost.tokens);
    try std.testing.expectEqual(@as(usize, 0), lost.stats.accepted);
    try std.testing.expectEqual(@as(usize, 39), lost.stage.rounds);
    try std.testing.expectEqual(@as(usize, 29), lost.stage.plain_rounds);
    try std.testing.expectEqual(@as(u64, 10), lost.stats.managed.drafted);
}

test "managed reflex memory parks the draft for the next request, not just this one" {
    const alloc = std.testing.allocator;
    // Two identical short requests against a drafter that never lands. The
    // first pays the learning rounds; the second starts already parked.
    var reflex = ManagedReflex{};
    const first = try runManagedStage(alloc, 'r', 3, .hopeless, &reflex);
    defer alloc.free(first.tokens);
    const second = try runManagedStage(alloc, 's', 3, .hopeless, &reflex);
    defer alloc.free(second.tokens);
    try std.testing.expectEqual(@as(usize, 0), second.stats.accepted);
    try std.testing.expect(second.stats.managed.drafted < first.stats.managed.drafted);
    // The parked request still probes: a cooldown that never expires would
    // hide a draft that starts paying.
    try std.testing.expect(second.stats.managed.drafted > 0);
    try std.testing.expect(second.stage.plain_rounds > first.stage.plain_rounds);
}

test "a paying request after parked ones probes within cool_first rounds and recovers" {
    const alloc = std.testing.allocator;
    var fresh_reflex = ManagedReflex{};
    const fresh = try runManagedStage(alloc, 'f', 3, .none, &fresh_reflex);
    defer alloc.free(fresh.tokens);
    try std.testing.expectEqual(@as(usize, 0), fresh.stage.plain_rounds);

    // Two losing requests grow the cooldown to its cap and leave rounds of it unspent.
    var reflex = ManagedReflex{};
    for ("uv") |tag| {
        const lost = try runManagedStage(alloc, tag, 3, .hopeless, &reflex);
        alloc.free(lost.tokens);
    }
    try std.testing.expectEqual(ManagedReflex.cool_cap, reflex.cool_len);

    const paid = try runManagedStage(alloc, 'w', 3, .none, &reflex);
    defer alloc.free(paid.tokens);
    try std.testing.expectEqualSlices(u32, fresh.tokens, paid.tokens);
    // The carried park costs the new request at most cool_first plain rounds, then the
    // draft pays again: the reflex is back to its first cooldown and nearly every
    // accepted proposal of the fresh run is still accepted.
    try std.testing.expect(paid.stage.plain_rounds <= ManagedReflex.cool_first);
    try std.testing.expectEqual(ManagedReflex.cool_first, reflex.cool_len);
    try std.testing.expect(paid.stats.accepted + 2 * ManagedReflex.cool_first >= fresh.stats.accepted);
}

test "a client that hung up ends the decode between rounds, with nothing left in flight" {
    const alloc = std.testing.allocator;
    for ([_]?usize{ null, 3 }) |k| {
        var sbuf: [48]u8 = undefined;
        const session = try std.fmt.bufPrint(&sbuf, "gone{d}k{d}", .{ os.getpid(), k orelse 0 });
        var inn = try openLiveChan(alloc, session, "in");
        defer {
            inn.ch.close();
            os.unlink(inn.path);
            alloc.free(inn.path);
        }
        var out = try openLiveChan(alloc, session, "out");
        defer {
            out.ch.close();
            os.unlink(out.path);
            alloc.free(out.path);
        }
        var stage = ManagedStage{ .in_ch = &inn.ch, .out_ch = &out.ch };
        const thread = try std.Thread.spawn(.{}, ManagedStage.loop, .{&stage});
        // The client hangs up after three rounds of a 40-token reply.
        const Hangup = struct {
            asked: usize = 0,
            fn gone(ctx: *anyopaque) bool {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.asked += 1;
                return self.asked > 3;
            }
        };
        var hangup = Hangup{};
        const chunks = [_][]const u32{&.{ 3, 5, 7, 9 }};
        const hooks = Hooks{ .deadline_us = nowUs() + 8 * std.time.us_per_s, .cancel = .{ .ctx = &hangup, .gone = Hangup.gone } };
        var hangup_reflex = ManagedReflex{};
        const res = if (k) |n_draft|
            runManagedPipeline(alloc, &inn.ch, &out.ch, &chunks, 40, n_draft, false, hooks, &hangup_reflex)
        else
            runPipeline(alloc, &inn.ch, &out.ch, &chunks, 40, false, false, hooks);
        _ = try inn.ch.produce(&.{ 0, 0, 0, 0 }, .{ 1, 1, 0 }, mailbox.FLAG_COMMIT, true);
        thread.join();
        if (res) |r| {
            alloc.free(r.tokens);
            return error.TestUnexpectedResult;
        } else |e| try std.testing.expectEqual(error.ClientGone, e);
        try std.testing.expect(!stage.failed);
        // Stopped at a round boundary: no reply waits for the next request to read as its own.
        try std.testing.expectError(error.Timeout, out.ch.wait(0.02));
        try std.testing.expectEqual(@as(usize, 4), hangup.asked);
    }
}

/// One round as the GB10 worker prices it: 18.3 ms plain, 4.2 ms draft, 3.2 ms a proposal row.
/// The drafter lands `accept` proposals if it is asked for that many.
fn reflexRound(r: *ManagedReflex, ceiling: usize, accept: usize) usize {
    const k: u32 = @intCast(r.pick(ceiling));
    r.observe(.{ .offered = k, .accepted = @min(k, @as(u32, @intCast(accept))), .rows = k + 1, .draft_us = if (k > 0) 4200 else 0, .verify_us = 18300 + 3200 * k, .commit_us = 0 });
    return k;
}

test "managed reflex leaves a draft that pays alone" {
    // Every proposal lands: the ceiling every round, and nothing is ever priced.
    var good = ManagedReflex{};
    for (0..200) |_| try std.testing.expectEqual(@as(usize, 3), reflexRound(&good, 3, 3));
    try std.testing.expectEqual(@as(f32, 0), good.plain_us);
    // The end of a generation lowers the ceiling; the pick never exceeds it.
    try std.testing.expectEqual(@as(usize, 1), reflexRound(&good, 1, 3));
    try std.testing.expectEqual(@as(usize, 0), reflexRound(&good, 0, 3));
    // One proposal a round, or none and then three, or none and then two: still not worth a plain step.
    for ([_][2]usize{ .{ 1, 1 }, .{ 0, 3 }, .{ 0, 2 } }) |pattern| {
        var r = ManagedReflex{};
        for (0..200) |i| try std.testing.expectEqual(@as(usize, 3), reflexRound(&r, 3, pattern[i % 2]));
        try std.testing.expectEqual(@as(f32, 0), r.plain_us);
    }
}

test "managed reflex skips a draft that keeps losing and tries it again" {
    // Nothing lands: four rounds a proposal short, a plain step to price (round 4), four more losing rounds,
    // then the draft is tried once after 4, 8, 16 and from there every 32 plain rounds.
    var bad = ManagedReflex{};
    var drafted: [32]usize = undefined;
    var n: usize = 0;
    for (0..400) |i| {
        if (reflexRound(&bad, 3, 0) == 0) continue;
        drafted[n] = i;
        n += 1;
    }
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2, 3, 5, 6, 7, 8, 13, 22, 39, 72, 105, 138, 171, 204, 237, 270, 303, 336, 369 }, drafted[0..n]);
    try std.testing.expectEqual(@as(f32, 18300), bad.plain_us);
    // The text turns predictable: the next try wins, the cooldown is back to its start and the draft stays.
    var waited: usize = 0;
    while (reflexRound(&bad, 3, 3) == 0) waited += 1;
    try std.testing.expect(waited < 32);
    try std.testing.expectEqual(ManagedReflex.cool_first, bad.cool_len);
    for (0..40) |_| try std.testing.expectEqual(@as(usize, 3), reflexRound(&bad, 3, 3));
}

/// A whole-model target whose logits row and argmax record disagree on purpose:
/// the logits put all their mass on one token, the argmax record always says 5.
/// After six context tokens the certain token is the end-of-generation id 0.
const SampledStage = struct {
    in_ch: *Channel,
    out_ch: *Channel,
    kv: [32]u32 = @splat(0),
    kv_len: usize = 0,
    failed: bool = false,

    const n_vocab = 8;

    fn loop(self: *SampledStage) void {
        self.serve() catch {
            self.failed = true;
        };
    }

    fn serve(self: *SampledStage) !void {
        var words: [16]u32 = undefined;
        while (true) {
            try self.in_ch.wait(8.0);
            const rec = self.in_ch.peek();
            const flags = rec.flags;
            const n: usize = @intCast(rec.nbytes / 4);
            if (n == 0 or n > words.len or self.kv_len + n > self.kv.len) return error.ProtocolViolation;
            @memcpy(std.mem.sliceAsBytes(words[0..n]), rec.payload[0 .. n * 4]);
            self.in_ch.ack();
            if (flags & FLAG.FLAG_COMMIT != 0) {
                if (flags & FLAG.FLAG_END != 0) return;
                continue;
            }
            @memcpy(self.kv[self.kv_len..][0..n], words[0..n]);
            self.kv_len += n;
            const lie = [_]u32{5};
            _ = try self.out_ch.produce(std.mem.sliceAsBytes(&lie), .{ 1, 1, 1 }, flags & ~FLAG.FLAG_END, false);
            if (flags & FLAG.FLAG_SEND_LOGITS == 0) continue;
            const last = self.kv[self.kv_len - 1];
            const sure: u32 = if (self.kv_len >= 6) 0 else (last * 3 + 1) % 7 + 1;
            var row: [n_vocab]u16 = @splat(@bitCast(@as(f16, -10)));
            row[sure] = @bitCast(@as(f16, 10));
            _ = try self.out_ch.produce(std.mem.sliceAsBytes(&row), .{ 1, 1, n_vocab }, 0, false);
        }
    }
};

test "a sampled request decodes from the logits row, feeds its own draws back, and stops on a sampled EOG" {
    const alloc = std.testing.allocator;
    var inn = try openLiveChan(alloc, "smp-in", "in");
    defer {
        inn.ch.close();
        os.unlink(inn.path);
        alloc.free(inn.path);
    }
    var out = try openLiveChan(alloc, "smp-out", "out");
    defer {
        out.ch.close();
        os.unlink(out.path);
        alloc.free(out.path);
    }
    var stage = SampledStage{ .in_ch = &inn.ch, .out_ch = &out.ch };
    const thread = try std.Thread.spawn(.{}, SampledStage.loop, .{&stage});
    var sampler = try sampling.Sampler.init(alloc, .{ .temperature = 1, .seed = 11 }, SampledStage.n_vocab);
    defer sampler.deinit(alloc);
    const chunks = [_][]const u32{&.{ 3, 5 }};
    const hooks = Hooks{ .deadline_us = nowUs() + 8 * std.time.us_per_s };
    const res = runSampledPipeline(alloc, &inn.ch, &out.ch, &chunks, 40, .{ .sampler = &sampler, .eog = &.{0} }, hooks);
    _ = try inn.ch.produce(&.{ 0, 0, 0, 0 }, .{ 1, 1, 0 }, FLAG.FLAG_COMMIT | FLAG.FLAG_END, true);
    thread.join();
    const got = try res;
    defer alloc.free(got.tokens);
    try std.testing.expect(!stage.failed);
    try std.testing.expectEqualSlices(u32, &.{ 3, 4, 7, 2 }, got.tokens);
    try std.testing.expect(got.stats.stopped);
    try std.testing.expectEqual(@as(?u32, 0), got.stats.terminal_id);
    try std.testing.expectEqual(@as(usize, 0), got.stats.offered);
    // The worker's context is the prompt and the sampled tokens, never its argmax.
    try std.testing.expectEqualSlices(u32, &.{ 3, 5, 3, 4, 7, 2 }, stage.kv[0..stage.kv_len]);

    // A worker that answers without a logits row is refused, not trusted for its argmax.
    var legacy = LiveStage{ .in_ch = &inn.ch, .out_ch = &out.ch, .hop = false };
    const t2 = try std.Thread.spawn(.{}, liveStageLoop, .{&legacy});
    try std.testing.expectError(error.ProtocolViolation, runSampledPipeline(alloc, &inn.ch, &out.ch, &chunks, 8, .{ .sampler = &sampler, .eog = &.{0} }, hooks));
    _ = try inn.ch.produce(&.{ 0, 0, 0, 0 }, .{ 1, 1, 0 }, FLAG.FLAG_COMMIT | FLAG.FLAG_END, true);
    t2.join();
}

test "a sampled request stops between draws when the client hangs up" {
    const alloc = std.testing.allocator;
    var inn = try openLiveChan(alloc, "smpg-in", "in");
    defer {
        inn.ch.close();
        os.unlink(inn.path);
        alloc.free(inn.path);
    }
    var out = try openLiveChan(alloc, "smpg-out", "out");
    defer {
        out.ch.close();
        os.unlink(out.path);
        alloc.free(out.path);
    }
    var stage = SampledStage{ .in_ch = &inn.ch, .out_ch = &out.ch };
    const thread = try std.Thread.spawn(.{}, SampledStage.loop, .{&stage});
    var sampler = try sampling.Sampler.init(alloc, .{ .temperature = 1, .seed = 11 }, SampledStage.n_vocab);
    defer sampler.deinit(alloc);
    const Hangup = struct {
        fn gone(_: *anyopaque) bool {
            return true;
        }
    };
    var ctx: u8 = 0;
    const chunks = [_][]const u32{&.{ 3, 5 }};
    const hooks = Hooks{ .deadline_us = nowUs() + 8 * std.time.us_per_s, .cancel = .{ .ctx = &ctx, .gone = Hangup.gone } };
    const res = runSampledPipeline(alloc, &inn.ch, &out.ch, &chunks, 40, .{ .sampler = &sampler, .eog = &.{0} }, hooks);
    _ = try inn.ch.produce(&.{ 0, 0, 0, 0 }, .{ 1, 1, 0 }, FLAG.FLAG_COMMIT | FLAG.FLAG_END, true);
    thread.join();
    if (res) |r| {
        alloc.free(r.tokens);
        return error.TestUnexpectedResult;
    } else |e| try std.testing.expectEqual(error.ClientGone, e);
    try std.testing.expect(!stage.failed);
    try std.testing.expectError(error.Timeout, out.ch.wait(0.02));
    // The first draw came from the prompt's row; nothing more went to the worker.
    try std.testing.expectEqualSlices(u32, &.{ 3, 5 }, stage.kv[0..stage.kv_len]);
}

test "a managed reply without the ack or with counts that contradict its tokens is refused" {
    const alloc = std.testing.allocator;
    var lie_reflex = ManagedReflex{};
    try std.testing.expectError(error.ProtocolViolation, runManagedStage(alloc, 'l', 3, .lie, &lie_reflex));

    // A worker that predates the op decodes {anchor, K} as two tokens and answers a bare argmax.
    var inn = try openLiveChan(alloc, "mglegacy", "in");
    defer {
        inn.ch.close();
        os.unlink(inn.path);
        alloc.free(inn.path);
    }
    var out = try openLiveChan(alloc, "mglegacy", "out");
    defer {
        out.ch.close();
        os.unlink(out.path);
        alloc.free(out.path);
    }
    var legacy = LiveStage{ .in_ch = &inn.ch, .out_ch = &out.ch, .hop = false };
    const thread = try std.Thread.spawn(.{}, liveStageLoop, .{&legacy});
    const chunks = [_][]const u32{&.{ 3, 5, 7 }};
    const hooks = Hooks{ .deadline_us = nowUs() + 8 * std.time.us_per_s };
    var legacy_reflex = ManagedReflex{};
    try std.testing.expectError(error.ProtocolViolation, runManagedPipeline(alloc, &inn.ch, &out.ch, &chunks, 8, 3, true, hooks, &legacy_reflex));
    _ = try inn.ch.produce(&.{ 0, 0, 0, 0 }, .{ 1, 1, 0 }, mailbox.FLAG_COMMIT, true);
    thread.join();

    const ok = ManagedStats{ .offered = 3, .accepted = 2, .rows = 4, .draft_us = 0, .verify_us = 0, .commit_us = 0 };
    try ok.check(3, 3);
    try std.testing.expectError(error.ProtocolViolation, ok.check(2, 3)); // more proposals than K
    try std.testing.expectError(error.ProtocolViolation, ok.check(3, 4)); // a token no row verified
    var bad = ok;
    bad.accepted = 4;
    try std.testing.expectError(error.ProtocolViolation, bad.check(3, 5));
    bad = ok;
    bad.rows = 2;
    try std.testing.expectError(error.ProtocolViolation, bad.check(3, 3));
    bad.rows = 5;
    try std.testing.expectError(error.ProtocolViolation, bad.check(3, 3));
}
