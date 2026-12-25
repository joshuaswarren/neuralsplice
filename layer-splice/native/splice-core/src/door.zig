// door.zig — OpenAI-compatible door over the splice pipeline.
//
//   GET  /health                liveness
//   GET  /v1/splice/ready       readiness for splice doctor
//   GET  /v1/models             model list (single-entry)
//   GET  /v1/splice/stats       live counters: requests, tokens, spec accept, SPLM
//   POST /v1/chat/completions   "stream":true -> SSE chunks, else buffered
//   POST /v1/completions        same, plain prompt
//
// Token boundary stays engine-side, mirroring spec-fabric's front_door:
// requests may carry "prompt_token_ids" directly; otherwise --tokenize-url
// (and --template-url for chat) point at the owning engine's HTTP surface
// (llamacpp /tokenize, /apply-template, /detokenize).
//
// Requests carry an optional wall-clock deadline (cfg.timeout_s) enforced
// inside the decode loop; buffered timeouts fail 504, streaming timeouts
// close the SSE with an error frame and [DONE].
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os_compat.zig");
const w32 = os.w32;
const mailbox = @import("mailbox.zig");
const driver = @import("driver.zig");
const coherence = @import("coherence.zig");
const metacontroller = @import("metacontroller.zig");
const component_router = @import("component_router.zig");
const sampling = @import("sampling.zig");
const strata_vision = @import("strata_vision.zig");
const slowerThanNative = @import("component_profiler.zig").slowerThanNative;
const Channel = mailbox.Channel;

pub const Config = struct {
    listen: []const u8 = "127.0.0.1",
    port: u16 = 8000,
    tokenize_url: ?[]const u8 = null, // POST {"content":str} -> {"tokens":[..]}
    template_url: ?[]const u8 = null, // POST {"messages":[..]} -> {"prompt":str}
    detokenize_url: ?[]const u8 = null, // POST {"tokens":[..]} -> {"content":str}
    spec_k: usize = 0, // 0 = plain decode
    /// One LSP1_MANAGED record per round: the worker drafts in process.
    managed: bool = false,
    want_logits: bool = false,
    model_name: []const u8 = "splice",
    /// The engine whose worker the door drives (adapters.SPECS key, e.g. mlx-lm);
    /// stats and health name it so each engine's mode and counters are attributable.
    engine_name: []const u8 = "",
    strata_chat: bool = false,
    strata_vision_url: ?[]const u8 = null,
    /// Wall-clock cap per generation request; 0 = no limit.
    timeout_s: f64 = 300,
    /// Enable the coherence watchdog.
    watchdog: bool = false,
    /// Let the watchdog apply COMMIT-trim rollbacks on buffered requests.
    intervene: bool = false,
    /// Session name the door's channels live under (for respawn re-attach).
    session_name: []const u8 = "splice-core",
    /// The --chans spec used to create the session's channels; the door
    /// recreates them when it respawns a crashed worker.
    chans: ?[]const u8 = null,
    /// Shell-quoted argv used to respawn the resident worker after a
    /// crash (e.g. the same command plan/launch scripts start it with;
    /// include --ready-file <path> for load-aware readiness).
    worker_cmd: ?[]const u8 = null,
    /// Max seconds to wait for a respawned worker's ready file.
    respawn_wait_s: f64 = 120,
    /// Respawn+retry attempts per request before failing it.
    respawn_max: usize = 2,
    native_us_per_token: u64 = 0,
    /// The --host-profile path, for re-reading on USR1 when the power mode
    /// changes. It is the door's own setting and is set whenever the flag is
    /// given, independently of the metacontroller: a door with
    /// `--metacontroller off` still handles USR1 rather than being killed by it.
    host_profile_path: ?[]const u8 = null,
};

const ChatReq = struct {
    model: ?[]const u8 = null,
    /// Kept as the client sent them: content parts, null content and tool
    /// turns are the chat template's to render, not the door's to parse.
    messages: ?std.json.Value = null,
    tools: ?std.json.Value = null,
    tool_choice: ?std.json.Value = null,
    reasoning_effort: ?[]const u8 = null,
    chat_template_kwargs: ?std.json.Value = null,
    prompt: ?std.json.Value = null, // string or [int]
    prompt_token_ids: ?[]const u32 = null,
    max_tokens: ?usize = null,
    max_completion_tokens: ?usize = null, // the name current OpenAI clients send
    stream: bool = false,
    ignore_eos: bool = false,
    temperature: f64 = 0,
    top_p: f64 = 1,
    seed: ?u64 = null,
    n: usize = 1,
    stop: ?std.json.Value = null,
    // Managed root lease (xkv-bridge session contract): `session` names the
    // lease owner, `root_prefix` counts prompt rows that form the frozen
    // causal root, `root_epoch` is the router's generation stamp.
    session: ?[]const u8 = null,
    root_prefix: ?usize = null,
    root_epoch: ?u64 = null,
};

/// True when the client offered tools the model may call.
/// shortcut: tool_choice "required" or a named function reaches the template but is not
/// enforced, because the door decodes greedily with no grammar; constrain the decode to enforce it.
fn offersTools(req: ChatReq) bool {
    const tools = req.tools orelse return false;
    if (tools != .array or tools.array.items.len == 0) return false;
    if (req.tool_choice) |choice| {
        if (choice == .string and std.mem.eql(u8, choice.string, "none")) return false;
    }
    return true;
}

/// The body both /apply-template and /parse-chat read: the client's own
/// messages and tools, plus the generated text when there is a reply to parse.
fn templatePayload(alloc: std.mem.Allocator, req: ChatReq, reply: ?[]const u8) ![]const u8 {
    var b = std.Io.Writer.Allocating.init(alloc);
    try b.writer.print("{{\"messages\":{f}", .{std.json.fmt(req.messages.?, .{})});
    if (req.tools) |tools| try b.writer.print(",\"tools\":{f}", .{std.json.fmt(tools, .{})});
    if (req.tool_choice) |choice| try b.writer.print(",\"tool_choice\":{f}", .{std.json.fmt(choice, .{})});
    if (req.reasoning_effort) |effort| try b.writer.print(",\"reasoning_effort\":{f}", .{std.json.fmt(effort, .{})});
    if (req.chat_template_kwargs) |kw| try b.writer.print(",\"chat_template_kwargs\":{f}", .{std.json.fmt(kw, .{})});
    if (reply) |text| try b.writer.print(",\"content\":{f}", .{std.json.fmt(text, .{})});
    try b.writer.writeAll("}");
    return b.written();
}

/// What the client asked to generate. Unset means until the model stops or the
/// context is full, as OpenAI and llama-server read it: admit() caps it.
fn asked(req: ChatReq) usize {
    return req.max_completion_tokens orelse req.max_tokens orelse std.math.maxInt(usize);
}

/// Tokens this request may generate, or null when the prompt leaves no room.
/// A prompt past the context cannot be sent to the worker at all, and one
/// that decodes past it kills the worker: both are the client's to shorten.
fn admit(n_prompt: usize, n_max: usize, n_ctx: usize) ?usize {
    if (n_prompt >= n_ctx) return null;
    return @min(n_max, n_ctx - n_prompt);
}

/// How many calls an assistant message from /parse-chat carries.
fn toolCalls(message: std.json.Value) usize {
    if (message != .object) return 0;
    const calls = message.object.get("tool_calls") orelse return 0;
    return if (calls == .array) calls.array.items.len else 0;
}

fn hasReasoning(message: std.json.Value) bool {
    if (message != .object) return false;
    const text = message.object.get("reasoning_content") orelse return false;
    return text == .string and text.string.len != 0;
}

/// A complete reply that carries tool calls ends with "tool_calls"; a cut-off or plain one keeps its reason.
fn finishReason(decoded: []const u8, message: ?std.json.Value) []const u8 {
    const m = message orelse return decoded;
    return if (toolCalls(m) != 0 and std.mem.eql(u8, decoded, "stop")) "tool_calls" else decoded;
}

const RootReq = struct {
    n: usize,
    digest: [32]u8,
    epoch: u64,
    owner: [32]u8,
};

/// What the parked worker root image did for this request, measured.
const RootEvidence = struct {
    n: usize = 0,
    restored: bool = false,
    snapped: bool = false,
    status: u32 = 0,
    ms: ?i128 = null, // set only when a RESTORE was actually attempted
    prompt_n: usize = 0,
};

fn rootDigest(ids: []const u32) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (ids) |t| h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, t)));
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn rootOwner(name: []const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(name);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn nowUs() i128 {
    return os.nowUs();
}

/// POST `url` with JSON `payload`, return the response body (arena-owned).
fn postJson(alloc: std.mem.Allocator, io: std.Io, client: *std.http.Client, url: []const u8, payload: []const u8) ![]u8 {
    _ = io;
    var body = std.Io.Writer.Allocating.init(alloc);
    const r = try client.fetch(.{
        .location = .{ .url = url },
        .payload = payload,
        .response_writer = &body.writer,
        .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }},
    });
    if (@backingInt(r.status) >= 300) return error.HttpStatus;
    return body.written();
}

/// Tokenize prompt text as llama-server does for its own completions: the
/// model's BOS is added when its vocabulary asks for one (Llama, Gemma,
/// Mistral) and nothing is added when it does not (Qwen). The chat template
/// service strips the BOS its template renders, so a chat prompt carries one.
fn tokenize(alloc: std.mem.Allocator, io: std.Io, client: *std.http.Client, cfg: *const Config, text: []const u8) ![]u32 {
    const url = cfg.tokenize_url orelse return error.NoTokenizer;
    const payload = try std.fmt.allocPrint(alloc, "{{\"content\":{f},\"add_special\":true,\"parse_special\":true}}", .{std.json.fmt(text, .{})});
    const body = try postJson(alloc, io, client, url, payload);
    const parsed = try std.json.parseFromSliceLeaky(struct { tokens: []const u32 }, alloc, body, .{ .ignore_unknown_fields = true });
    return @constCast(parsed.tokens);
}

/// What a sampled request needs from the vocabulary: the width every logits
/// row must have, and the ids that end a generation (sorted).
const Vocab = struct { n_vocab: usize, eog: []u32 };

/// GET /vocab beside /tokenize on the tokenizer service (ls-tokenizer).
fn fetchVocab(alloc: std.mem.Allocator, client: *std.http.Client, cfg: *const Config) !Vocab {
    const tok = cfg.tokenize_url orelse return error.NoTokenizer;
    const suffix = "/tokenize";
    if (!std.mem.endsWith(u8, tok, suffix)) return error.NoVocab;
    const url = try std.fmt.allocPrint(alloc, "{s}/vocab", .{tok[0 .. tok.len - suffix.len]});
    var body = std.Io.Writer.Allocating.init(alloc);
    const r = try client.fetch(.{ .location = .{ .url = url }, .response_writer = &body.writer });
    if (@backingInt(r.status) >= 300) return error.HttpStatus;
    const v = try std.json.parseFromSliceLeaky(Vocab, alloc, body.written(), .{ .ignore_unknown_fields = true });
    if (v.n_vocab == 0) return error.NoVocab;
    std.mem.sort(u32, v.eog, {}, std.sort.asc(u32));
    return v;
}

/// Why this door cannot sample, or null when it can. A sampled step reads the
/// target's own full logits row and detokenizes every drawn token itself.
fn samplingRefusal(cfg: *const Config, session: *const Session, vocab: ?Vocab) ?[]const u8 {
    if (session.comp_router) |r| if (r.armCount(.sampler) != 0)
        return "temperature > 0 needs the target's own logits, and this door routes sampling to another engine: send temperature 0";
    if (cfg.detokenize_url == null) return "temperature > 0 needs --detokenize-url: send temperature 0";
    const v = vocab orelse return "temperature > 0 needs the tokenizer's GET /vocab (rebuild ls-tokenizer from this checkout): send temperature 0";
    if (session.stage_out.capacity < 2 * v.n_vocab) return "temperature > 0 needs an output channel that holds a full logits row: send temperature 0";
    return null;
}

const Templated = struct {
    prompt: []const u8,
    /// Whether the prompt ends inside a <think> block. Null when the template has none, or the
    /// tokenizer service is too old to say: the reply is then returned as one text.
    thinking_open: ?bool = null,
};

fn applyTemplate(alloc: std.mem.Allocator, io: std.Io, client: *std.http.Client, cfg: *const Config, req: ChatReq) !Templated {
    const msgs = req.messages.?;
    if (msgs != .array) return error.BadPrompt;
    if (cfg.template_url) |url| {
        const body = try postJson(alloc, io, client, url, try templatePayload(alloc, req, null));
        return std.json.parseFromSliceLeaky(Templated, alloc, body, .{ .ignore_unknown_fields = true });
    }
    return .{ .prompt = try naivePrompt(alloc, msgs.array.items) };
}

/// No template endpoint: concatenate the plain-text turns (documented fallback).
fn naivePrompt(alloc: std.mem.Allocator, msgs: []const std.json.Value) ![]const u8 {
    var b = std.Io.Writer.Allocating.init(alloc);
    for (msgs) |m| {
        if (m != .object) return error.BadPrompt;
        const role = m.object.get("role") orelse std.json.Value{ .string = "user" };
        const content = m.object.get("content") orelse std.json.Value{ .string = "" };
        if (role != .string or content != .string) return error.BadPrompt;
        try b.writer.print("{s}: {s}\n", .{ role.string, content.string });
    }
    try b.writer.writeAll("assistant:");
    return b.written();
}

const think_open = "<think>";
const think_close = "</think>";

/// The assistant message the model's text encodes, tool calls and reasoning
/// split out by the same template that rendered the prompt. Null unless it
/// carries either: with an older tokenizer or a plain answer the caller keeps
/// the text. Also null when tools were offered and none was called: the lenient
/// parser drops a call it cannot read, and splitThought keeps that text.
fn parseChat(alloc: std.mem.Allocator, io: std.Io, client: *std.http.Client, cfg: *const Config, req: ChatReq, thinking: ?bool, reply: []const u8) ?std.json.Value {
    const url = parseChatUrl(alloc, cfg.template_url orelse return null) orelse return null;
    // The parser takes an opener that repeats the prompt's for thinking.
    const repeated = !cfg.strata_chat and (thinking orelse false) and std.mem.startsWith(u8, reply, think_open);
    const payload = templatePayload(alloc, req, if (repeated) reply[think_open.len..] else reply) catch return null;
    const body = postJson(alloc, io, client, url, payload) catch return null;
    const parsed = std.json.parseFromSliceLeaky(struct { message: std.json.Value }, alloc, body, .{ .ignore_unknown_fields = true }) catch return null;
    if (parsed.message != .object) return null;
    if (cfg.strata_chat or toolCalls(parsed.message) != 0) return parsed.message;
    return if (hasReasoning(parsed.message) and (thinking == null or !offersTools(req))) parsed.message else null;
}

/// The split a stream makes, for a reply parseChat returned nothing for: thinking up to the first </think>, or to
/// the end when max_tokens or a stop came first, then the answer. Null when the reply has no <think> block.
fn splitThought(alloc: std.mem.Allocator, thinking: ?bool, reply: []const u8) !?std.json.Value {
    const repeated = std.mem.startsWith(u8, reply, think_open); // a few models do, even when the prompt ends with it
    const open = thinking orelse return null;
    if (reply.len == 0 or !(open or repeated)) return null;
    const text = if (repeated) reply[think_open.len..] else reply;
    const end = std.mem.indexOf(u8, text, think_close) orelse text.len;
    const thought = std.mem.trim(u8, text[0..end], " \t\r\n");
    const answer = std.mem.trim(u8, text[@min(text.len, end + think_close.len)..], " \t\r\n");
    var message: std.json.ObjectMap = .empty;
    try message.put(alloc, "role", .{ .string = "assistant" });
    try message.put(alloc, "content", .{ .string = answer });
    if (thought.len != 0) try message.put(alloc, "reasoning_content", .{ .string = thought });
    return .{ .object = message };
}

/// /parse-chat lives beside /apply-template on the tokenizer service.
fn parseChatUrl(alloc: std.mem.Allocator, template_url: []const u8) ?[]const u8 {
    const suffix = "/apply-template";
    if (!std.mem.endsWith(u8, template_url, suffix)) return null;
    return std.fmt.allocPrint(alloc, "{s}/parse-chat", .{template_url[0 .. template_url.len - suffix.len]}) catch null;
}

fn detokenize(alloc: std.mem.Allocator, io: std.Io, client: *std.http.Client, cfg: *const Config, toks: []const u32) ![]const u8 {
    const url = cfg.detokenize_url orelse return error.NoDetokenizer;
    var payload = std.Io.Writer.Allocating.init(alloc);
    try payload.writer.writeAll("{\"tokens\":[");
    for (toks, 0..) |t, i| {
        if (i > 0) try payload.writer.writeAll(",");
        try payload.writer.print("{d}", .{t});
    }
    try payload.writer.writeAll("]}");
    const body = try postJson(alloc, io, client, url, payload.written());
    const parsed = try std.json.parseFromSliceLeaky(struct { content: []const u8 }, alloc, body, .{ .ignore_unknown_fields = true });
    return parsed.content;
}

const EncodedChat = struct {
    token_ids: []u32,
    template_meta: struct { thinking_prefilled_open: bool },
};

// Tokenize protocol delimiters separately from untrusted message text. A flat
// prompt would interpret literal special-token spellings in tool results as roles.
fn encodeStrataChat(alloc: std.mem.Allocator, io: std.Io, client: *std.http.Client, cfg: *const Config, req: ChatReq) !EncodedChat {
    const url = cfg.template_url orelse return error.NoTokenizer;
    const suffix = "/apply-template";
    if (!std.mem.endsWith(u8, url, suffix)) return error.NoTokenizer;
    const endpoint = try std.mem.concat(alloc, u8, &.{ url[0 .. url.len - suffix.len], "/encode-chat" });
    const body = try postJson(alloc, io, client, endpoint, try templatePayload(alloc, req, null));
    return std.json.parseFromSliceLeaky(EncodedChat, alloc, body, .{ .ignore_unknown_fields = true });
}

/// `thinking` is set from the chat template when the request carries messages (see Templated).
fn chatIds(alloc: std.mem.Allocator, io: std.Io, client: *std.http.Client, cfg: *const Config, req: ChatReq, thinking: *?bool) ![]u32 {
    if (req.prompt_token_ids) |ids| return @constCast(ids);
    if (req.prompt) |p| {
        switch (p) {
            .string => |s| return tokenize(alloc, io, client, cfg, s),
            .array => |a| {
                var ids = try alloc.alloc(u32, a.items.len);
                for (a.items, 0..) |v, i| {
                    if (v != .integer) return error.BadPrompt;
                    ids[i] = std.math.cast(u32, v.integer) orelse return error.BadPrompt;
                }
                return ids;
            },
            else => return error.BadPrompt,
        }
    }
    if (req.messages != null) {
        const templated = try applyTemplate(alloc, io, client, cfg, req);
        thinking.* = templated.thinking_open;
        return tokenize(alloc, io, client, cfg, templated.prompt);
    }
    return error.BadPrompt;
}

pub const Session = struct {
    drv_in: *Channel,
    stage_out: *Channel,
    drafter: ?*driver.Drafter = null,
    alt_target: ?driver.TargetChannels = null,
    mc: ?*metacontroller.MetaController = null,
    comp_router: ?*component_router.ComponentRouter = null,
    /// Per-box component-router bandit checkpoint (JSON), written after
    /// each completed request and on shutdown alongside mc state.
    router_state_path: ?[]const u8 = null,
    disconnected: std.atomic.Value(bool) = .init(false),
    /// Channel names for respawn re-attach.
    in_name: []const u8 = "drv2a",
    out_name: []const u8 = "b2drv",
    draft_in_name: []const u8 = "d2w",
    draft_out_name: []const u8 = "w2d",
    /// The worker's parked root image as last SNAP'd under Door.mu: digest of
    /// the root prefix ids, its boundary, and the router's epoch. Null when
    /// nothing is parked (never snapped, dropped, or the worker respawned).
    root_digest: ?[32]u8 = null,
    root_n: usize = 0,
    root_epoch: u64 = 0,
    root_owner: ?[32]u8 = null,
    /// Neural Reflex draft/park memory across requests (managed decode).
    managed_reflex: driver.ManagedReflex = .{},
};

/// Per-engine-arm live counters surfaced on /v1/splice/stats
/// A request's committed tokens, draft offered/accepted
/// and decode time are attributed to the arm that served each round; the
/// request itself counts toward the arm that served its last round.
/// native_equiv_us = committed tokens * cfg.native_us_per_token — the
/// decode time the same tokens would have cost the native engine.
const EngineTelem = struct {
    requests: u64 = 0,
    prompt_toks: u64 = 0,
    completion_toks: u64 = 0,
    offered: u64 = 0,
    accepted: u64 = 0,
    decode_us: u64 = 0,
    native_equiv_us: u64 = 0,

    fn acceptRate(self: *const EngineTelem) f64 {
        if (self.offered == 0) return 0;
        return @as(f64, @floatFromInt(self.accepted)) / @as(f64, @floatFromInt(self.offered));
    }

    fn decodeTokS(self: *const EngineTelem) f64 {
        if (self.decode_us == 0) return 0;
        return @as(f64, @floatFromInt(self.completion_toks)) /
            (@as(f64, @floatFromInt(self.decode_us)) / 1e6);
    }
};

/// Request wall-latency ring for p50/p95 on /v1/splice/stats. A rolling
/// window keeps a slow hour from hiding the live picture (observe-only;
/// exact over the last LAT_WIN requests).
const LAT_WIN = 512;

/// What /v1/splice/stats reports of the metacontroller: a copy taken after each
/// request, because the live controller belongs to the decode in flight.
const MetaSnap = struct {
    stats: metacontroller.ControllerStats = .{},
    last_action_id: ?u16 = null,
    tier2_polls: u64 = 0,
    tier2_stale: u64 = 0,
};

/// Shared door state across connection threads. `mu` serializes the
/// SPSC mailbox (one decode at a time on the resident worker); health
/// and /v1/models never take it, so they answer even while a
/// generation request is in flight or wedged on a dead worker.
const Door = struct {
    io: std.Io,
    cfg: *const Config,
    session: *Session,
    mu: std.Io.Mutex = std.Io.Mutex.init,
    respawn_fails: std.atomic.Value(u32) = .init(0),
    connections: std.atomic.Value(u32) = .init(0),
    started_us: i128 = 0,
    telem_requests: u64 = 0,
    telem_prompt_toks: u64 = 0,
    telem_completion_toks: u64 = 0,
    telem_offered: u64 = 0,
    telem_accepted: u64 = 0,
    telem_decode_us: u64 = 0,
    telem_engines: [component_router.MAX_ENGINES]EngineTelem = @splat(.{}),
    telem_active_arm: u8 = 0,
    telem_arm_switches: u64 = 0,
    telem_parity_probes: u64 = 0,
    telem_parity_fails: u64 = 0,
    /// Requests drawn from the target distribution (temperature > 0).
    telem_sampled: u64 = 0,
    telem_managed: driver.ManagedTotals = .{},
    /// Guards the telem_* counters, the latency window and `meta`; recordRequest
    /// writes them under mu as well, so stats never wait for a decode.
    telem_mu: std.Io.Mutex = std.Io.Mutex.init,
    meta: MetaSnap = .{},
    lat_win: [LAT_WIN]u64 = @splat(0),
    lat_head: usize = 0,
    lat_n: usize = 0,
    draining: std.atomic.Value(bool) = .init(false),
    in_flight: std.atomic.Value(u32) = .init(0),
    /// Accepted connections that have sent no complete request head yet, or are being told to retry.
    arriving: std.atomic.Value(u32) = .init(0),
    /// When `draining` was set. Written before it.
    drain_start_us: std.atomic.Value(i64) = .init(0),
    listen_fd: ?std.posix.socket_t = null,
    /// Windows Job Object for respawned workers: KILL_ON_JOB_CLOSE means a
    /// door exit or crash never leaves a worker decoding on its channels.
    /// Empty (handle == null) on POSIX, where reapSessionWorkersPosix and
    /// SIGKILL do the equivalent.
    job: os.Job = .{},

    /// One generation runs at a time. A request that holds the lock or waits for it is live.
    fn lockGeneration(self: *Door) void {
        if (self.session.mc) |mc| _ = mc.live_requests.fetchAdd(1, .monotonic);
        self.mu.lockUncancelable(self.io);
    }

    fn unlockGeneration(self: *Door) void {
        self.mu.unlock(self.io);
        if (self.session.mc) |mc| _ = mc.live_requests.fetchSub(1, .monotonic);
    }

    // Under mu, after the final HTTP frame, including tokenization and queue time.
    fn checkFloor(self: *Door, start: i128, n_prompt: usize, tokens: usize) void {
        const elapsed = nowUs() - start;
        if (slowerThanNative(self.cfg.native_us_per_token, @intCast(elapsed), n_prompt, tokens)) {
            if (!self.draining.load(.seq_cst)) std.debug.print(
                "door: slower than native; switching (last request: {d} prompt tokens, {d} generated in {d} us; native needs {d} us per token)\n",
                .{ n_prompt, tokens, elapsed, self.cfg.native_us_per_token },
            );
            self.startDrain(nowUs());
        }
    }

    fn startDrain(self: *Door, now: i128) void {
        if (self.draining.load(.seq_cst)) return;
        self.drain_start_us.store(@intCast(now), .seq_cst);
        self.draining.store(true, .seq_cst);
    }

    /// A request being answered is never cut off. A client that has not finished sending one gets drain_wait_us.
    fn canHandoff(self: *const Door, now: i128) bool {
        if (!self.draining.load(.seq_cst) or self.in_flight.load(.seq_cst) != 0) return false;
        return self.arriving.load(.seq_cst) == 0 or now - self.drain_start_us.load(.seq_cst) > drain_wait_us;
    }

    /// A client waits in the kernel's queue: exiting now would reset it.
    fn clientQueued(self: *const Door) bool {
        if (builtin.os.tag == .windows) return false;
        var fds = [_]std.posix.pollfd{.{ .fd = self.listen_fd orelse return false, .events = std.posix.POLL.IN, .revents = 0 }};
        return (std.posix.poll(&fds, 0) catch return false) != 0;
    }

    fn recordRequest(self: *Door, n_prompt: usize, res: driver.PipeResult, wall_us: u64) void {
        if (self.session.mc) |mc| {
            mc.checkpoint();
            if (mc.tracer) |tr| tr.flushOnce() catch |err| {
                std.debug.print("trace: request drain failed: {s}\n", .{@errorName(err)});
            };
        }
        const st = &res.stats;
        if (self.session.router_state_path) |p| {
            if (self.session.comp_router) |r| r.saveState(self.io, p) catch |err|
                std.debug.print("router-state: checkpoint '{s}' failed: {s}\n", .{ p, @errorName(err) });
        }
        self.telem_mu.lockUncancelable(self.io);
        defer self.telem_mu.unlock(self.io);
        self.snapMeta();
        self.telem_sampled += @intFromBool(res.stats.sampled);
        const decode_us: u64 = @intFromFloat(@max(st.t_decode_s, 0) * 1e6);
        self.telem_requests += 1;
        self.telem_prompt_toks += n_prompt;
        self.telem_completion_toks += res.tokens.len;
        self.telem_offered += st.offered;
        self.telem_accepted += st.accepted;
        self.telem_decode_us += decode_us;
        const arm = @min(st.last_arm, component_router.MAX_ENGINES - 1);
        var has_arm_stats = false;
        for (0..component_router.MAX_ENGINES) |i| {
            if (st.arm_toks[i] != 0 or st.arm_offered[i] != 0 or st.arm_accepted[i] != 0 or st.arm_decode_us[i] != 0) {
                has_arm_stats = true;
                break;
            }
        }
        if (has_arm_stats) {
            for (0..component_router.MAX_ENGINES) |i| {
                self.telem_engines[i].completion_toks += st.arm_toks[i];
                self.telem_engines[i].offered += st.arm_offered[i];
                self.telem_engines[i].accepted += st.arm_accepted[i];
                self.telem_engines[i].decode_us += st.arm_decode_us[i];
                self.telem_engines[i].native_equiv_us += @as(u64, st.arm_toks[i]) * self.cfg.native_us_per_token;
            }
        } else {
            self.telem_engines[arm].completion_toks += res.tokens.len;
            self.telem_engines[arm].offered += st.offered;
            self.telem_engines[arm].accepted += st.accepted;
            self.telem_engines[arm].decode_us += decode_us;
            self.telem_engines[arm].native_equiv_us += @as(u64, res.tokens.len) * self.cfg.native_us_per_token;
        }
        self.telem_active_arm = arm;
        self.telem_engines[arm].requests += 1;
        self.telem_engines[arm].prompt_toks += n_prompt;
        self.telem_arm_switches += st.arm_switches;
        self.telem_parity_probes += st.parity_probes;
        self.telem_parity_fails += st.parity_fails;
        self.telem_managed.add(st.managed);
        if (wall_us > 0) {
            self.lat_win[self.lat_head] = wall_us;
            self.lat_head = (self.lat_head + 1) % LAT_WIN;
            self.lat_n = @min(self.lat_n + 1, LAT_WIN);
        }
    }

    /// The controller as it stood after the last request. Callers hold mu (or
    /// run before serving), so no decode is moving it.
    fn snapMeta(self: *Door) void {
        const mc = self.session.mc orelse return;
        self.meta = .{
            .stats = mc.stats,
            .last_action_id = if (mc.last_decision) |d| d.action_id else null,
            .tier2_polls = if (mc.cfg.tier2_bridge) |b| b.local_polls else 0,
            .tier2_stale = if (mc.cfg.tier2_bridge) |b| b.local_stale else 0,
        };
    }

    /// Nearest-rank percentile over the last LAT_WIN request wall times,
    /// in milliseconds. Callers hold telem_mu.
    fn latPercentileMs(self: *const Door, p: f64) f64 {
        if (self.lat_n == 0) return 0;
        var buf: [LAT_WIN]u64 = undefined;
        @memcpy(buf[0..self.lat_n], self.lat_win[0..self.lat_n]);
        std.mem.sort(u64, buf[0..self.lat_n], {}, std.sort.asc(u64));
        const rank: usize = @intFromFloat(@ceil(p * @as(f64, @floatFromInt(self.lat_n))));
        const idx = @min(self.lat_n - 1, rank -| 1);
        return @as(f64, @floatFromInt(buf[idx])) / 1000.0;
    }
};

fn sleepNs(ns: u64) void {
    os.sleepNs(ns);
}

var terminating = std.atomic.Value(bool).init(false);

fn requestShutdown(_: std.posix.SIG) callconv(.c) void {
    terminating.store(true, .release);
}

/// Set by the supervisor (USR1) when this machine's power mode changed and the
/// host profile on disk was rewritten. Read only on the accept thread, like
/// `terminating`: a handler never does I/O and never races an in-flight decode.
var reloading_host = std.atomic.Value(bool).init(false);

fn requestHostReload(_: std.posix.SIG) callconv(.c) void {
    reloading_host.store(true, .release);
}

/// Apply a pending USR1: re-read the host profile and swap it in. Called only
/// from the accept thread and only with the lock free, so a step never sees a
/// half-applied profile; a busy lock leaves the flag set to retry next pass.
/// A profile that vanished or broke is not fatal: the last good one stands.
fn reloadHostProfile(door: *Door, io: std.Io, session: *Session, path: []const u8) void {
    if (!reloading_host.load(.acquire) or !door.mu.tryLock()) return;
    defer door.mu.unlock(io);
    reloading_host.store(false, .release);
    // Only the controller consumes a profile; with none there is nothing to apply.
    if (session.mc == null) return;
    if (metacontroller.loadHostProfile(std.heap.page_allocator, io, path)) |parsed| {
        if (session.mc) |m| _ = m.reloadHostProfile(parsed);
    } else |err| {
        std.debug.print("host profile reload '{s}' failed ({s}); keeping the last one\n", .{ path, @errorName(err) });
    }
}

/// Whether the door handles USR1 (re-read the host profile). Decided from the
/// door's own config and never from the metacontroller: `--host-profile` is
/// handed to the door directly, so a door with `--metacontroller off` must
/// still handle the signal. If it did not, USR1 would keep its default action
/// and the supervisor's first power-mode change would terminate the serve.
fn armsHostReload(cfg: *const Config) bool {
    return cfg.host_profile_path != null;
}

/// Windows stand-in for the SIGTERM handler: console control events (Ctrl+C,
/// Ctrl+Break, console close, logoff, shutdown) only set the flag. All
/// shutdown work stays on the monitor thread, never inside the handler.
fn consoleCtrl(dwCtrlType: w32.DWORD) callconv(.winapi) w32.BOOL {
    return switch (dwCtrlType) {
        // CTRL_C_EVENT, CTRL_BREAK_EVENT, CTRL_CLOSE_EVENT,
        // CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT
        0, 1, 2, 5, 6 => blk: {
            terminating.store(true, .release);
            break :blk 1;
        },
        else => 0,
    };
}

/// One pass of the accept-side periodic checks: shutdown checkpoint, host
/// profile reload, native handoff. Runs on the accept thread on POSIX and on
/// a monitor thread on Windows — never inside a signal/console handler, and
/// only with the door lock free so an in-flight decode is never raced.
fn servePass(door: *Door, io: std.Io, session: *Session, persist: bool, host_profile_path: ?[]const u8) void {
    if (persist and terminating.load(.acquire)) {
        if (door.mu.tryLock()) {
            session.mc.?.checkpoint();
            if (session.router_state_path) |p| {
                if (session.comp_router) |r| r.saveState(io, p) catch {};
            }
        }
        std.process.exit(0);
    }
    // Re-read the host profile after a reload request. Like shutdown, only
    // here and only with the lock free: a step never sees a half-applied
    // profile, and a busy lock leaves the flag set to retry next pass. A
    // profile that vanished or broke is not fatal; the last good one stands.
    if (host_profile_path) |hp| reloadHostProfile(door, io, session, hp);
    // The supervisor releases the model before exec'ing the measured server.
    if (door.canHandoff(nowUs()) and !door.clientQueued()) std.process.exit(75);
}

/// Windows has no accept timeout (AFD handles, no ws2_32 poll), so the
/// periodic checks run on this monitor thread at the same 250ms cadence the
/// POSIX poll(2) wake provides.
const ServeTick = struct {
    door: *Door,
    io: std.Io,
    session: *Session,
    persist: bool,
    host_profile_path: ?[]const u8,

    fn run(self: ServeTick) void {
        while (true) {
            sleepNs(250 * std.time.ns_per_ms);
            servePass(self.door, self.io, self.session, self.persist, self.host_profile_path);
        }
    }
};

/// Serve forever: one thread per accepted connection. The mailbox is
/// SPSC so pipeline work serializes on Door.mu; liveness endpoints stay
/// concurrent and never block behind an in-flight or wedged request.
pub fn serve(_: std.mem.Allocator, io: std.Io, cfg: *const Config, session: *Session) !void {
    const addr = try std.Io.net.IpAddress.parseIp4(cfg.listen, cfg.port);
    var server = try @import("listen.zig").listenFree(io, &addr);
    var door = Door{ .io = io, .cfg = cfg, .session = session, .started_us = nowUs() };
    if (builtin.os.tag == .windows) {
        // KILL_ON_JOB_CLOSE takes every assigned worker down when the door exits.
        door.job = try os.Job.create();
    }
    defer if (builtin.os.tag == .windows) door.job.close();
    door.listen_fd = server.socket.handle;
    door.snapMeta();
    const persist = session.mc != null and session.mc.?.cfg.mc_state_path != null;
    if (persist) {
        try session.mc.?.saveOnlineState(session.mc.?.cfg.mc_state_path.?);
        if (builtin.os.tag == .windows) {
            _ = w32.SetConsoleCtrlHandler(consoleCtrl, 1);
        } else {
            std.posix.sigaction(.TERM, &.{
                .handler = .{ .handler = requestShutdown },
                .mask = std.posix.sigemptyset(),
                .flags = std.posix.SA.RESTART,
            }, null);
        }
    }
    // A host profile is re-read on reload, so a change of power mode adapts
    // the spill threshold without a restart: no teardown, no dropped request.
    // Taken from the door's own config, so it holds with --metacontroller off.
    // On POSIX the supervisor sends USR1; on Windows there is no signal
    // equivalent and the flag is simply never set (reload stays dormant).
    const host_profile_path = cfg.host_profile_path;
    if (armsHostReload(cfg) and builtin.os.tag != .windows) {
        std.posix.sigaction(.USR1, &.{
            .handler = .{ .handler = requestHostReload },
            .mask = std.posix.sigemptyset(),
            .flags = std.posix.SA.RESTART,
        }, null);
    }
    std.debug.print("splice-core door on {s}:{d}\n", .{ cfg.listen, cfg.port });
    // State the mode at startup the way the engine door
    // does, so nobody reads a managed door as plain or the reverse.
    const start_path = pipePath(cfg, session);
    std.debug.print("splice-core door mode={s} engine={s}: {s}\n", .{
        modeLabel(start_path),
        if (cfg.engine_name.len > 0) cfg.engine_name else "unnamed",
        if (start_path == .plain) "engine-native decode only, no Splice spec-decode active" else "Splice spec-decode active",
    });
    const ticking = persist or cfg.native_us_per_token != 0 or host_profile_path != null;
    if (builtin.os.tag == .windows and ticking) {
        // ServeTick is passed by value: its fields point at serve's frame,
        // which never returns, and a by-value arg keeps LLVM from reusing
        // a dead stack slot for the thread's `self`.
        const tick = ServeTick{ .door = &door, .io = io, .session = session, .persist = persist, .host_profile_path = host_profile_path };
        if (std.Thread.spawn(.{}, ServeTick.run, .{tick})) |t| {
            t.detach();
        } else |_| {}
    }
    while (true) {
        if (builtin.os.tag != .windows and ticking) {
            servePass(&door, io, session, persist, host_profile_path);
            var fds = [_]std.posix.pollfd{.{ .fd = server.socket.handle, .events = std.posix.POLL.IN, .revents = 0 }};
            // While draining, look often: the switch must fit between two retries of the same client.
            if (std.posix.poll(&fds, if (door.draining.load(.seq_cst)) 10 else 250) catch continue == 0) continue;
        }
        const stream = server.accept(io) catch continue;
        if (door.connections.fetchAdd(1, .monotonic) >= 32) {
            _ = door.connections.fetchSub(1, .monotonic);
            stream.close(io);
            continue;
        }
        // Counted before the thread starts, so a handoff cannot exit between the two.
        _ = door.arriving.fetchAdd(1, .seq_cst);
        const t = std.Thread.spawn(.{}, connThread, .{ &door, stream }) catch {
            _ = door.arriving.fetchSub(1, .seq_cst);
            _ = door.connections.fetchSub(1, .monotonic);
            stream.close(io);
            continue;
        };
        t.detach();
    }
}

fn connThread(door: *Door, stream: std.Io.net.Stream) void {
    defer _ = door.connections.fetchSub(1, .monotonic);
    handleConn(std.heap.page_allocator, door.io, door.cfg, door, stream);
}

pub fn targetRouter(input: *Channel, output: *Channel, alt: driver.TargetChannels) !component_router.ComponentRouter {
    var r = component_router.ComponentRouter.init();
    for ([_]component_router.Component{ .prefill, .dense_ffn }) |comp| {
        _ = try r.registerSpec(comp, 0, input, output, envSpecHash("SPLICE_SPECHASH_PRIMARY"));
        _ = try r.registerSpec(comp, 1, alt.in_ch, alt.out_ch, envSpecHash("SPLICE_SPECHASH_ALT"));
    }
    return r;
}

fn envSpecHash(name: [*:0]const u8) u64 {
    var buf: [256]u8 = undefined;
    const raw = os.getEnvBuf(std.mem.sliceTo(name, 0), &buf) orelse return 0;
    const t = std.mem.trim(u8, raw, " \t\n");
    const bare = if (std.mem.startsWith(u8, t, "0x")) t[2..] else t;
    return std.fmt.parseInt(u64, bare, 16) catch 0;
}

fn epochSec() i64 {
    return @intCast(@divTrunc(os.realUs(), 1_000_000));
}

fn handleConn(alloc: std.mem.Allocator, io: std.Io, cfg: *const Config, door: *Door, stream: std.Io.net.Stream) void {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var rbuf: [32 * 1024]u8 = undefined;
    var wbuf: [16 * 1024]u8 = undefined;
    var reader = stream.reader(io, &rbuf);
    var writer = stream.writer(io, &wbuf);
    defer stream.close(io);
    // AFD handles on Windows take no ws2_32 setsockopt — engine_door.zig
    // sets the same precedent (no RCVTIMEO/SNDTIMEO/NODELAY there either).
    if (builtin.os.tag != .windows) {
        const idle: std.c.timeval = .{ .sec = 30, .usec = 0 };
        inline for (.{ std.posix.SO.RCVTIMEO, std.posix.SO.SNDTIMEO }) |option| {
            std.posix.setsockopt(stream.socket.handle, std.posix.SOL.SOCKET, option, std.mem.asBytes(&idle)) catch return;
        }
        const nodelay: c_int = 1;
        std.posix.setsockopt(stream.socket.handle, std.posix.IPPROTO.TCP, std.posix.TCP.NODELAY, std.mem.asBytes(&nodelay)) catch {};
    }
    // Reuse tokenizer connections across keep-alive requests on this client connection.
    var client: std.http.Client = .{ .io = io, .allocator = alloc };
    defer client.deinit();
    var hs = std.http.Server.init(&reader.interface, &writer.interface);
    // The accept loop counted this connection. Between two requests it does not hold up a handoff.
    var arriving = true;
    defer if (arriving) {
        _ = door.arriving.fetchSub(1, .seq_cst);
    };
    while (true) {
        const req = hs.receiveHead() catch return;
        // Admitted first, then checked: a handoff that starts in between waits for this request.
        _ = door.in_flight.fetchAdd(1, .seq_cst);
        if (door.draining.load(.seq_cst)) {
            if (!arriving) _ = door.arriving.fetchAdd(1, .seq_cst);
            arriving = true;
            _ = door.in_flight.fetchSub(1, .seq_cst);
            writeJson(@constCast(&req), .service_unavailable, "{\"error\":\"switching to native; retry\"}") catch {};
            return;
        }
        defer _ = door.in_flight.fetchSub(1, .seq_cst);
        if (arriving) _ = door.arriving.fetchSub(1, .seq_cst);
        arriving = false;
        route(a, io, cfg, door, &client, @constCast(&req), stream.socket.handle) catch return;
        _ = arena.reset(.free_all);
        if (!req.head.keep_alive) return;
    }
}

/// How long a handoff waits for connected clients that have not sent their request.
const drain_wait_us = 5 * std.time.us_per_s;

const max_body_bytes = 32 << 20;

/// The OpenAI error clients key on to compact a conversation and try again.
fn contextError(alloc: std.mem.Allocator, n_prompt: usize, n_ctx: usize) ![]const u8 {
    return std.fmt.allocPrint(
        alloc,
        "{{\"error\":{{\"message\":\"the prompt is {d} tokens and the context is {d}: shorten it, or serve with `splice up MODEL --n-ctx N`\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}}}",
        .{ n_prompt, n_ctx },
    );
}

/// True once the client closed its end. Pipelined bytes mean it is still there. A
/// half-closed client counts as gone, as llama-server's is_socket_alive reads it.
fn peerGone(fd: std.posix.socket_t) bool {
    // Zig 0.17 std.Io.net sockets are AFD device handles on Windows: no
    // poll(2) and no recv(MSG_PEEK) without ws2_32 (both banned by the
    // guardrails). Client-gone detection is POSIX-only; a disconnected
    // client still fails the next response write with
    // ConnectionResetByPeer and the connection is cleaned up there.
    if (builtin.os.tag == .windows) return false;
    var fds = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
    if ((std.posix.poll(&fds, 0) catch return false) == 0) return false;
    if (fds[0].revents & (std.posix.POLL.ERR | std.posix.POLL.NVAL) != 0) return true;
    var byte: [1]u8 = undefined;
    const n = std.c.recv(fd, &byte, 1, std.c.MSG.PEEK | std.c.MSG.DONTWAIT);
    return n == 0 or (n < 0 and std.c.errno(n) != .AGAIN and std.c.errno(n) != .INTR);
}

/// The operator's log says why a request ended without an answer.
fn clientGone() void {
    std.debug.print("door: the client closed the connection; decoding stopped\n", .{});
}

fn writeJson(req: *std.http.Server.Request, status: std.http.Status, body: []const u8) !void {
    try req.respond(body, .{ .status = status, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
}

fn parseStops(alloc: std.mem.Allocator, value: ?std.json.Value) ![]const []const u8 {
    const v = value orelse return &.{};
    const items = switch (v) {
        .string => @as([]const std.json.Value, &.{v}),
        .array => v.array.items,
        else => return error.InvalidStop,
    };
    if (items.len == 0 or items.len > 4) return error.InvalidStop;
    const stops = try alloc.alloc([]const u8, items.len);
    for (items, stops) |item, *stop| {
        if (item != .string or item.string.len == 0) return error.InvalidStop;
        stop.* = item.string;
    }
    return stops;
}

/// Never flush a suffix which could be the beginning of a stop string.
fn boundary(text: []const u8, stops: []const []const u8) struct { len: usize, stop: bool } {
    var match = text.len;
    var safe = text.len;
    for (stops) |stop| {
        if (std.mem.find(u8, text, stop)) |at| match = @min(match, at);
        var n = @min(text.len, stop.len - 1);
        while (n > 0) : (n -= 1) {
            if (std.mem.endsWith(u8, text, stop[0..n])) {
                safe = @min(safe, text.len - n);
                break;
            }
        }
    }
    return if (match < text.len) .{ .len = match, .stop = true } else .{ .len = safe, .stop = false };
}

/// token_ids is the full generated sequence: native raw-token comparisons
/// (llama.cpp return_tokens) include the verified stop token, not its text.
fn tokenIds(alloc: std.mem.Allocator, visible: []const u32, terminal_id: ?u32) ![]const u32 {
    const tid = terminal_id orelse return visible;
    return try std.mem.concat(alloc, u32, &.{ visible, &.{tid} });
}

// completion_tokens counts the ids the client received: buffered replies
// report len(token_ids); streams carry no token_ids, so every generated id
// including the verified terminal id is counted (llama.cpp accounting).
const Usage = struct {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,

    fn init(prompt: usize, completion: usize) Usage {
        return .{ .prompt_tokens = prompt, .completion_tokens = completion, .total_tokens = prompt + completion };
    }
};

const TextSink = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    client: *std.http.Client,
    cfg: *const Config,
    stops: []const []const u8,
    bw: ?*std.http.BodyWriter = null,
    is_chat: bool = false,
    id: i64,
    text: std.ArrayList(u8) = .empty,
    ends: std.ArrayList(usize) = .empty,
    sent: usize = 0,
    streamed: bool = false,
    pending: [4]u32 = undefined,
    pending_len: usize = 0,
    piece_start: usize = 0,
    from_worker: bool = true,
    /// Keep the text back from the stream: a reply that may be a tool call is
    /// sent once, parsed, when it is complete.
    hold: bool = false,
    // For a stream of a model with a <think> block only. Keep a delimiter prefix
    // between token pieces, not an ever-growing copy of a long reasoning trace.
    reasoning: ?bool = null,
    prefix_checked: bool = false,
    writing_reasoning: bool = false,
    /// The client's connection: a reply nobody waits for stops decoding.
    peer: ?std.posix.socket_t = null,
    /// Sampled requests read full logits and ignore worker pieces.
    sampled: bool = false,
    /// Buffered non-stop fallback: a worker that omitted a piece falls back to
    /// one batch /detokenize call at the end instead of per-token HTTP calls.
    batch_detok: bool = false,

    fn gone(ctx: *anyopaque) bool {
        const self: *TextSink = @ptrCast(@alignCast(ctx));
        return peerGone(self.peer.?);
    }

    fn needsPieces(self: *const TextSink) bool {
        return !self.sampled or self.bw != null or self.stops.len != 0 or self.cfg.detokenize_url == null;
    }

    fn emit(ctx: *anyopaque, tok: u32, piece: ?[]const u8) anyerror!bool {
        const self: *TextSink = @ptrCast(@alignCast(ctx));
        if (self.batch_detok) return true;
        if (self.pending_len == 0) {
            self.piece_start = self.text.items.len;
            self.from_worker = true;
        }
        self.pending[self.pending_len] = tok;
        self.pending_len += 1;
        self.from_worker = self.from_worker and piece != null;
        if (self.from_worker) {
            try self.text.appendSlice(self.alloc, piece.?);
            if (!std.unicode.utf8ValidateSlice(self.text.items[self.piece_start..])) {
                if (self.pending_len < self.pending.len) return true;
                self.from_worker = false;
            }
        }
        if (!self.from_worker) {
            self.text.shrinkRetainingCapacity(self.piece_start);
            if (self.cfg.detokenize_url == null) {
                if (self.stops.len != 0) return error.Detokenize;
                self.pending_len = 0;
                return true;
            }
            if (self.bw == null and self.stops.len == 0) {
                // Buffered call without stops: defer to one batch /detokenize at the end.
                self.batch_detok = true;
                self.pending_len = 0;
                return true;
            }
            // Legacy workers and oversized pieces use the request's pooled HTTP client.
            const delta = detokenize(self.alloc, self.io, self.client, self.cfg, self.pending[0..self.pending_len]) catch return error.Detokenize;
            try self.text.appendSlice(self.alloc, delta);
            if (self.pending_len < self.pending.len and std.mem.endsWith(u8, delta, "\u{fffd}")) return true;
        }
        if (self.bw == null and self.stops.len != 0) try self.ends.appendNTimes(self.alloc, self.text.items.len, self.pending_len);
        self.pending_len = 0;
        const b = boundary(self.text.items[self.sent..], self.stops);
        const end = self.sent + b.len;
        if (b.stop) {
            self.text.shrinkRetainingCapacity(end);
            while (self.ends.getLastOrNull()) |offset| {
                if (offset <= end) break;
                _ = self.ends.pop();
            }
        }
        try self.flush(end);
        if (self.bw != null and !self.hold and self.sent == self.text.items.len) {
            self.text.clearRetainingCapacity();
            self.sent = 0;
        }
        return !b.stop;
    }

    fn finish(self: *TextSink) !void {
        if (self.pending_len != 0 and self.from_worker) {
            self.text.shrinkRetainingCapacity(self.piece_start);
            try self.text.appendSlice(self.alloc, "\u{fffd}");
        }
        try self.flush(self.text.items.len);
        if (self.bw != null and !self.hold and self.reasoning != null and self.sent < self.text.items.len) {
            try self.emitField(self.text.items[self.sent..], self.reasoning.?);
            self.sent = self.text.items.len;
        }
    }

    fn emitField(self: *TextSink, data: []const u8, reasoning: bool) !void {
        if (data.len == 0) return;
        self.writing_reasoning = reasoning;
        defer self.writing_reasoning = false;
        self.streamed = true;
        self.chunk(data, null, null) catch return error.Stop;
    }

    fn flush(self: *TextSink, end: usize) !void {
        if (self.hold) return;
        if (self.bw != null and self.reasoning != null) {
            // A few models repeat the opener even when the prompt prefills it.
            const opener = think_open;
            var data = self.text.items[self.sent..end];
            if (!self.prefix_checked) {
                if (data.len < opener.len and std.mem.startsWith(u8, opener, data)) return;
                self.prefix_checked = true;
                if (std.mem.startsWith(u8, data, opener)) {
                    self.reasoning = true;
                    self.sent += opener.len;
                    data = data[opener.len..];
                }
            }
            if (self.reasoning.?) {
                const close = think_close;
                const b = boundary(data, &.{close});
                try self.emitField(data[0..b.len], true);
                self.sent += b.len;
                if (!b.stop) return;
                self.reasoning = false;
                self.sent += close.len;
            }
            try self.emitField(self.text.items[self.sent..end], false);
            self.sent = end;
            return;
        }
        const delta = self.text.items[self.sent..end];
        self.sent = end;
        if (self.bw == null or delta.len == 0) return;
        self.streamed = true;
        self.chunk(delta, null, null) catch return error.Stop;
    }

    fn beginChoice(self: *const TextSink, w: *std.Io.Writer) !void {
        const object = if (!self.is_chat) "text_completion" else if (self.bw != null) "chat.completion.chunk" else "chat.completion";
        try w.print("{{\"id\":\"splice-{d}\",\"object\":\"{s}\",\"created\":{d},\"model\":{f},\"choices\":[{{\"index\":0,", .{
            self.id, object, self.id, std.json.fmt(self.cfg.model_name, .{}),
        });
    }

    fn chunk(self: *TextSink, delta: ?[]const u8, reason: ?[]const u8, usage: ?Usage) !void {
        return self.frame(delta, null, reason, usage);
    }

    /// One SSE frame. `message` is a whole assistant delta (content and
    /// tool_calls) and wins over the plain-text `delta`.
    fn frame(self: *TextSink, delta: ?[]const u8, message: ?std.json.Value, reason: ?[]const u8, usage: ?Usage) !void {
        const bw = self.bw.?;
        const w = &bw.writer;
        try w.writeAll("data: ");
        try self.beginChoice(w);
        if (!self.is_chat) {
            try w.print("\"text\":{f}", .{std.json.fmt(delta orelse "", .{})});
        } else if (message) |m| {
            try w.print("\"delta\":{f}", .{std.json.fmt(m, .{})});
        } else if (delta) |content| {
            try w.print("\"delta\":{{\"{s}\":{f}}}", .{ if (self.writing_reasoning) "reasoning_content" else "content", std.json.fmt(content, .{}) });
        } else {
            try w.writeAll(if (reason == null) "\"delta\":{\"role\":\"assistant\"}" else "\"delta\":{}");
        }
        try w.print(",\"finish_reason\":{f}}}]", .{std.json.fmt(reason, .{})});
        if (usage) |u| try w.print(",\"usage\":{f}", .{std.json.fmt(u, .{})});
        try w.writeAll("}\n\n");
        try bw.writer.flush();
        try bw.flush();
    }
};

fn runPipelineHooked(
    alloc: std.mem.Allocator,
    cfg: *const Config,
    session: *Session,
    ids: []const u32,
    n_max: usize,
    sink: ?*const driver.StepSink,
    cancel: ?driver.Cancel,
    deadline_us: i128,
    root: ?RootReq,
    ev: ?*RootEvidence,
    sampled: ?sampling.Request,
    ignore_eos: bool,
) !driver.PipeResult {
    // A client that left while queued behind another request costs no decode at all.
    if (cancel) |c| if (c.gone(c.ctx)) return error.ClientGone;
    var chunks = [_][]const u32{ids};
    // Default draft depth 2, not 4: the only K sweep in the tree (RTX 3090
    // Qwen4 DFlash2) had K=2 as its sole winning depth — 1.060x vs 0.995x
    // at K=3 and 0.959x at the old K=4 default
    // (receipts/2026-12-16-rtx3090-qwen4-dflash2-managed). No other card has
    // a K comparison yet; --spec-k overrides.
    const spec_k = if (cfg.spec_k > 0) cfg.spec_k else 2;
    var wd: ?coherence.Watchdog = null;
    if (cfg.watchdog) {
        wd = try coherence.Watchdog.init(alloc, .{});
    }
    if (session.disconnected.load(.acquire)) return error.NoHealthyEngine;
    var suffix: ?*component_router.ComponentRouter = null;
    var draft_arm: ?usize = null;
    const q4_managed = cfg.managed and std.mem.eql(u8, cfg.engine_name, "strata");
    const router = if (sampled == null) session.comp_router else null;
    if (router) |r| {
        r.beginRequest();
        if (r.armCount(.sampler) != 0) suffix = r;
        // Draft KV stays on one arm until the next request's reset.
        if (r.armCount(.draft) != 0) {
            const ix = try r.pick(.draft);
            if (!r.canServe(.draft, ix, 0)) return error.NoHealthyEngine;
            const arm = r.currentArm(.draft).?;
            const d = session.drafter.?;
            d.inp = arm.in_ch.?;
            d.out = arm.out_ch.?;
            d.draft_us = 0;
            d.proposed = 0;
            draft_arm = ix;
        }
    }
    var lease = driver.Lease.init(deadline_us, @intFromFloat(cfg.timeout_s * 1e6), .{
        session.stage_out,
        if (session.drafter) |d| d.out else null,
        if (session.alt_target) |at| at.out_ch else null,
    });
    lease.inputs = .{
        session.drv_in,
        if (session.drafter) |d| d.inp else null,
        if (session.alt_target) |at| at.in_ch else null,
    };
    const hooks = driver.Hooks{
        .suffix = suffix,
        .sink = sink,
        .stop_on_eog = !ignore_eos,
        .watch = if (wd) |*w| w else null,
        .intervene = interveneOk(cfg, session),
        .deadline_us = if (cfg.timeout_s > 0) deadline_us else null,
        .lease = if (cfg.timeout_s > 0) &lease else null,
        .cancel = cancel,
    };
    // Bound every produce on this attempt's deadline: a dead consumer
    // leaves the slot un-acked, and an unbounded produce would park
    // forever here instead of erroring into driveWithRecovery's respawn.
    const deadline = hooks.deadline_us orelse nowUs() + 600 * std.time.us_per_s;
    session.drv_in.produce_deadline_us = deadline;
    if (session.drafter) |d| {
        d.inp.produce_deadline_us = deadline;
        d.alloc = alloc;
    }
    if (session.alt_target) |at| at.in_ch.produce_deadline_us = deadline;
    // Request boundary: resident workers keep KV across requests, so each
    // request must reset every channel it may decode on — otherwise the
    // prompt lands mid-sequence and output depends on request history.
    var feed_ids = ids;
    var scratch: std.ArrayList(u32) = .empty;
    defer scratch.deinit(alloc);
    if (root) |r| {
        // Managed root lease: the parked image is a lease hit only when the
        // digest, boundary, epoch and owner session all match.
        const parked = if (session.root_digest) |d|
            std.mem.eql(u8, &d, &r.digest) and session.root_n == r.n and session.root_epoch == r.epoch and
                session.root_owner != null and std.mem.eql(u8, &session.root_owner.?, &r.owner)
        else
            false;
        var hit = false;
        if (parked) {
            const t0 = nowUs();
            const ack = try driver.rootOp(session.drv_in, session.stage_out, mailbox.lsp1.LSP1_ROOT_RESTORE, &hooks);
            if (ev) |e| {
                e.status = ack.status;
                e.ms = @divTrunc(nowUs() - t0, 1000);
            }
            if (ack.status == 0) {
                hit = true;
                if (ev) |e| e.restored = true;
            } else {
                // Refused restore: the image is dead, drop it and reseed.
                session.root_digest = null;
                session.root_owner = null;
                _ = driver.rootOp(session.drv_in, session.stage_out, mailbox.lsp1.LSP1_ROOT_DROP, &hooks) catch {};
            }
        }
        if (!hit) {
            if (session.root_digest != null) {
                if (!q4_managed)
                    _ = driver.rootOp(session.drv_in, session.stage_out, mailbox.lsp1.LSP1_ROOT_DROP, &hooks) catch {};
                session.root_digest = null;
                session.root_owner = null;
            }
            if (q4_managed)
                try driver.resetOwnedWorkerKv(session.drv_in, r.owner, r.epoch)
            else
                try driver.resetForSeed(session.drv_in, ids.len);
            const ack = try driver.rootSeed(alloc, &scratch, session.drv_in, session.stage_out, ids[0..r.n], null, &hooks);
            if (ev) |e| {
                e.status = ack.status;
                e.snapped = ack.status == 0;
            }
            if (ack.status == 0) {
                session.root_digest = r.digest;
                session.root_n = r.n;
                session.root_epoch = r.epoch;
                session.root_owner = r.owner;
            }
        }
        // The live seq sits at the root boundary either way (restored or
        // just seeded): only the suffix reaches the pipeline.
        feed_ids = ids[r.n..];
        if (ev) |e| {
            e.n = r.n;
            e.prompt_n = if (hit) feed_ids.len else ids.len;
        }
        if (session.drafter) |d| try driver.resetWorkerKv(d.inp);
        if (session.alt_target) |at| try driver.resetWorkerKv(at.in_ch);
    } else {
        // Unmanaged request: the worker RESET below drops its parked image,
        // so the door's lease bookkeeping goes with it.
        session.root_digest = null;
        session.root_owner = null;
        try driver.resetWorkerKv(session.drv_in);
        if (session.drafter) |d| try driver.resetWorkerKv(d.inp);
        if (session.alt_target) |at| try driver.resetWorkerKv(at.in_ch);
    }
    chunks[0] = feed_ids;
    if (sampled) |s| {
        var request = s;
        if (q4_managed) request.managed_k = spec_k;
        return driver.runSampledPipeline(alloc, session.drv_in, session.stage_out, &chunks, n_max, request, hooks);
    }
    switch (pipePath(cfg, session)) {
        .managed => return driver.runManagedPipeline(alloc, session.drv_in, session.stage_out, &chunks, n_max, spec_k, false, hooks, &session.managed_reflex),
        .steered => {
            const result = try driver.runSteeredSpecPipeline(alloc, session.drv_in, session.stage_out, &chunks, ids, n_max, session.drafter, session.alt_target, session.comp_router, session.mc.?, false, hooks);
            if (draft_arm) |ix| {
                const d = session.drafter.?;
                if (d.proposed != 0) session.comp_router.?.record(.draft, ix, d.draft_us, d.proposed);
            }
            return result;
        },
        .fixed_k => return driver.runSpecPipeline(alloc, session.drv_in, session.stage_out, &chunks, ids, n_max, spec_k, session.drafter, cfg.want_logits, false, hooks),
        // end_last=false: the worker must stay resident for later requests
        .plain => return driver.runPipeline(alloc, session.drv_in, session.stage_out, &chunks, n_max, cfg.want_logits, false, hooks),
    }
}

/// Retry a pipeline run around worker crashes. The caller holds Door.mu.
/// On a pipeline error the door respawns the resident worker (recreating
/// the channel files so a zombie can't hold the shared memory), sleeps a
/// bounded exponential backoff, and retries — up to cfg.respawn_max.
/// Only retry before any stream bytes have been sent.
fn driveWithRecovery(door: *Door, alloc: std.mem.Allocator, io: std.Io, cfg: *const Config, ids: []const u32, n_max: usize, text: *TextSink, root: ?RootReq, ev: ?*RootEvidence, sampled: ?sampling.Request, ignore_eos: bool) !driver.PipeResult {
    const sink = driver.StepSink{ .ctx = text, .emit = TextSink.emit };
    const use_sink = text.needsPieces();
    const cancel: ?driver.Cancel = if (text.peer != null) .{ .ctx = text, .gone = TextSink.gone } else null;
    const reasoning = text.reasoning; // what the prompt left open; the sink clears it when the block closes
    var attempt: usize = 0;
    while (true) {
        // each attempt gets the full request budget: a respawned worker's
        // model reload must not be charged against the failed attempt's
        // deadline
        const deadline = nowUs() + @as(i128, @intFromFloat(cfg.timeout_s * 1e6));
        return runPipelineHooked(alloc, cfg, door.session, ids, n_max, if (use_sink) &sink else null, cancel, deadline, root, ev, sampled, ignore_eos) catch |e| {
            // A disconnected session has no healthy channel to restart into: refuse at once.
            // A client that hung up stopped the decode between rounds: the worker is idle and sound.
            if (e == error.Stop or e == error.Detokenize or e == error.NoHealthyEngine or e == error.ClientGone) return e;
            // A late component reply cannot cross requests. Sink errors above consumed the reply.
            if (door.session.comp_router) |r| {
                if (r.armCount(.sampler) != 0 or r.armCount(.draft) != 0) {
                    door.session.disconnected.store(true, .release);
                    return e;
                }
            }
            // A failed round may still be in flight, and its late reply would be read as the
            // next request's: the worker restarts even when this request cannot be re-run.
            // A request that ran out of time would only run out again (504 once, as documented).
            const retryable = !text.streamed and e != error.Timeout and e != error.Deadline;
            if (cfg.worker_cmd == null) return e;
            if (attempt >= cfg.respawn_max) {
                // No attempt left to spend, but the worker that failed still holds a round in
                // flight. Replace its channel before the error leaves, or its late reply is
                // read as the next request's.
                hygieneRestart(door, alloc, io);
                return e;
            }
            // The worker is about to be killed: its own log will not say why.
            std.debug.print("door: request failed ({s}); restarting the worker\n", .{@errorName(e)});
            if (retryable) text.* = .{ .alloc = alloc, .io = io, .client = text.client, .cfg = cfg, .stops = text.stops, .id = text.id, .bw = text.bw, .is_chat = text.is_chat, .hold = text.hold, .reasoning = reasoning, .peer = text.peer, .sampled = text.sampled };
            while (attempt < cfg.respawn_max) {
                attempt += 1;
                const backoff_ns = @min(
                    @as(u64, 500_000_000) << @intCast(@min(attempt - 1, 6)),
                    30 * std.time.ns_per_s,
                );
                sleepNs(backoff_ns);
                respawnWorker(door, alloc, io) catch |err| {
                    _ = door.respawn_fails.fetchAdd(1, .monotonic);
                    std.debug.print("door: worker restart {d}/{d} failed ({s})\n", .{ attempt, cfg.respawn_max, @errorName(err) });
                    if (attempt == cfg.respawn_max) {
                        // The restart failed after killing the old worker: the door's handles
                        // still map the unlinked channels, and a child it spawned may be alive.
                        hygieneRestart(door, alloc, io);
                        return err;
                    }
                    continue;
                };
                // A respawned worker carries no parked image.
                door.session.root_digest = null;
                door.session.root_owner = null;
                break;
            }
            if (!retryable) return e;
            continue;
        };
    }
}

/// Replace a failed worker's channel when its request is being returned as an
/// error and no retry attempt is left. The worker that failed still has a round
/// in flight: without this, its late reply lands on the reply channel and the
/// next request reads it as its own. This spends no retry attempt. If the
/// replacement itself fails, the session is marked disconnected, so the next
/// request is refused instead of reading a channel a dead worker may still
/// write to.
fn hygieneRestart(door: *Door, alloc: std.mem.Allocator, io: std.Io) void {
    respawnWorker(door, alloc, io) catch |err| {
        _ = door.respawn_fails.fetchAdd(1, .monotonic);
        std.debug.print("door: cleanup restart failed ({s}); marking the session disconnected\n", .{@errorName(err)});
        door.session.disconnected.store(true, .release);
        return;
    };
    // A respawned worker carries no parked image.
    door.session.root_digest = null;
    door.session.root_owner = null;
}

const WorkerCmd = struct {
    argv: []const []const u8,
    ready_file: ?[]const u8,
    chan_in: ?[]const u8,
};

pub const WorkerArgDialect = enum { posix, windows };

/// Parse `--worker-cmd` into argv without running a shell or expanding variables.
/// Uses the host OS quoting dialect (`shlex.join` on POSIX, Win32 CreateProcess /
/// `subprocess.list2cmdline` on Windows) so POSIX escapes and Windows paths never collide.
pub fn workerArgs(alloc: std.mem.Allocator, cmd: []const u8) ![]const []const u8 {
    return workerArgsDialect(alloc, cmd, if (builtin.os.tag == .windows) .windows else .posix);
}

pub fn workerArgsDialect(alloc: std.mem.Allocator, cmd: []const u8, dialect: WorkerArgDialect) ![]const []const u8 {
    return switch (dialect) {
        .posix => workerArgsPosix(alloc, cmd),
        .windows => workerArgsWindows(alloc, cmd),
    };
}

/// POSIX shlex-compatible splitter (matches Python `shlex.join`).
fn workerArgsPosix(alloc: std.mem.Allocator, cmd: []const u8) ![]const []const u8 {
    var argv = std.ArrayList([]const u8).empty;
    const text = try alloc.alloc(u8, cmd.len);
    var n: usize = 0;
    var i: usize = 0;
    while (i < cmd.len) : (i += 1) {
        if (std.ascii.isWhitespace(cmd[i])) continue;
        const start = n;
        var quote: u8 = 0;
        while (i < cmd.len) : (i += 1) {
            const c = cmd[i];
            if (quote == 0 and std.ascii.isWhitespace(c)) break;
            if (quote == 0 and (c == '\'' or c == '"')) {
                quote = c;
                continue;
            }
            if (quote != 0 and c == quote) {
                quote = 0;
                continue;
            }
            if (c == '\\' and quote != '\'') {
                if (i + 1 == cmd.len) return error.BadWorkerCmd;
                if (quote == 0 or cmd[i + 1] == '"' or cmd[i + 1] == '\\') i += 1;
            }
            text[n] = cmd[i];
            n += 1;
        }
        if (quote != 0) return error.BadWorkerCmd;
        try argv.append(alloc, text[start..n]);
    }
    if (argv.items.len == 0 or argv.items[0].len == 0) return error.BadWorkerCmd;
    return argv.items;
}

/// Win32 CreateProcess / CommandLineToArgvW splitter (matches Python `subprocess.list2cmdline`).
/// Single quotes are ordinary characters; backslashes are literal unless `N`
/// consecutive backslashes immediately precede `"` (2n -> n backslashes + quote
/// toggle; 2n+1 -> n backslashes + literal `"`).
fn workerArgsWindows(alloc: std.mem.Allocator, cmd: []const u8) ![]const []const u8 {
    var argv = std.ArrayList([]const u8).empty;
    const text = try alloc.alloc(u8, cmd.len);
    var n: usize = 0;
    var i: usize = 0;
    while (i < cmd.len) : (i += 1) {
        if (std.ascii.isWhitespace(cmd[i])) continue;
        const start = n;
        var in_quotes = false;
        while (i < cmd.len) : (i += 1) {
            const c = cmd[i];
            if (!in_quotes and std.ascii.isWhitespace(c)) break;
            if (c == '\\') {
                var bs: usize = 0;
                while (i + bs < cmd.len and cmd[i + bs] == '\\') : (bs += 1) {}
                if (i + bs < cmd.len and cmd[i + bs] == '"') {
                    for (0..bs / 2) |_| {
                        text[n] = '\\';
                        n += 1;
                    }
                    if (bs % 2 == 1) {
                        text[n] = '"';
                        n += 1;
                        i += bs;
                    } else {
                        i += bs - 1;
                    }
                } else {
                    for (0..bs) |_| {
                        text[n] = '\\';
                        n += 1;
                    }
                    i += bs - 1;
                }
                continue;
            }
            if (c == '"') {
                in_quotes = !in_quotes;
                continue;
            }
            text[n] = c;
            n += 1;
        }
        if (in_quotes) return error.BadWorkerCmd;
        try argv.append(alloc, text[start..n]);
    }
    if (argv.items.len == 0 or argv.items[0].len == 0) return error.BadWorkerCmd;
    return argv.items;
}

fn splitWorkerCmd(alloc: std.mem.Allocator, cmd: []const u8) !WorkerCmd {
    return splitWorkerCmdDialect(alloc, cmd, if (builtin.os.tag == .windows) .windows else .posix);
}

fn splitWorkerCmdDialect(alloc: std.mem.Allocator, cmd: []const u8, dialect: WorkerArgDialect) !WorkerCmd {
    const argv = try workerArgsDialect(alloc, cmd, dialect);
    var wc = WorkerCmd{ .argv = argv, .ready_file = null, .chan_in = null };
    var i: usize = 1;
    while (i < argv.len) : (i += 1) {
        const ready = std.mem.eql(u8, argv[i], "--ready-file");
        if (!ready and !std.mem.eql(u8, argv[i], "--chan-in")) continue;
        i += 1;
        if (i == argv.len or argv[i].len == 0) return error.BadWorkerCmd;
        if (ready) wc.ready_file = argv[i] else wc.chan_in = argv[i];
    }
    return wc;
}

fn matchesWorker(argv: []const u8, session: []const u8, channel: []const u8) bool {
    var session_hit = false;
    var chan_hit = false;
    var it = std.mem.splitScalar(u8, argv, 0);
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--session")) {
            session_hit = std.mem.eql(u8, it.next() orelse return false, session);
        } else if (std.mem.eql(u8, arg, "--chan-in")) {
            chan_hit = std.mem.eql(u8, it.next() orelse return false, channel);
        }
    }
    return session_hit and chan_hit;
}

/// KERN_PROCARGS2: argc, executable path, padding, argv, then environment.
fn darwinArgv(data: []const u8) ?[]const u8 {
    if (data.len < 4) return null;
    const argc = std.mem.readInt(u32, data[0..4], .little);
    if (argc == 0 or argc > data.len) return null;
    const path_end = std.mem.indexOfScalarPos(u8, data, 4, 0) orelse return null;
    const start = std.mem.indexOfNonePos(u8, data, path_end, "\x00") orelse return null;
    var end = start;
    for (0..argc) |_| end = (std.mem.indexOfScalarPos(u8, data, end, 0) orelse return null) + 1;
    return data[start..end];
}

extern "c" fn proc_listallpids(buffer: ?*anyopaque, buffersize: c_int) c_int;

/// A surviving consumer would race the replacement on the SPSC mailbox.
/// Never match a supervisor or a draft/alternate with the same session.
fn reapSessionWorkers(alloc: std.mem.Allocator, session_name: []const u8, chan_in: []const u8, job: *os.Job) !void {
    if (builtin.os.tag == .windows) {
        // Workers this door spawned die with the job; the sweep below
        // covers workers a supervisor started before the door took over.
        job.terminateAll();
        // A terminated job is not reused for the next respawn cycle:
        // close it and open a fresh one; fail respawn if creation fails so no
        // worker can be spawned without KILL_ON_JOB_CLOSE ownership.
        job.close();
        job.* = try os.Job.create();
        return reapSessionWorkersWindows(session_name, chan_in);
    } else {
        return reapSessionWorkersPosix(alloc, session_name, chan_in);
    }
}

fn reapSessionWorkersPosix(alloc: std.mem.Allocator, session_name: []const u8, chan_in: []const u8) !void {
    const self_pid = os.getpid();
    const ppid = std.c.getppid();
    const cbuf = try alloc.alloc(u8, 256 * 1024);
    if (builtin.os.tag == .macos) {
        const count = proc_listallpids(null, 0);
        if (count <= 0) return error.ProcessList;
        const pids = try alloc.alloc(std.c.pid_t, @as(usize, @intCast(count)) + 128);
        const n = proc_listallpids(pids.ptr, @intCast(std.mem.sliceAsBytes(pids).len));
        if (n <= 0 or n >= pids.len) return error.ProcessList;
        for (pids[0..@intCast(n)]) |pid| {
            if (pid <= 1 or pid == self_pid or pid == ppid) continue;
            const mib = [_]c_int{ 1, 49, pid }; // CTL_KERN, KERN_PROCARGS2
            var len = cbuf.len;
            if (std.c.sysctl(&mib, mib.len, cbuf.ptr, &len, null, 0) != 0) continue;
            const argv = darwinArgv(cbuf[0..len]) orelse continue;
            if (matchesWorker(argv, session_name, chan_in)) _ = std.c.kill(pid, std.c.SIG.KILL);
        }
        return;
    }
    if (builtin.os.tag != .linux) return;
    const dp = std.c.opendir("/proc") orelse return error.ProcessList;
    defer _ = std.c.closedir(dp);
    var pbuf: [280]u8 = undefined;
    while (std.c.readdir(dp)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        const pid = std.fmt.parseInt(std.c.pid_t, name, 10) catch continue;
        if (pid <= 1 or pid == self_pid or pid == ppid) continue;
        const path = std.fmt.bufPrintSentinel(&pbuf, "/proc/{d}/cmdline", .{pid}, 0) catch continue;
        const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) continue;
        const n = std.c.read(fd, cbuf.ptr, cbuf.len);
        _ = std.c.close(fd);
        if (n <= 0 or n >= cbuf.len) continue;
        if (matchesWorker(cbuf[0..@intCast(n)], session_name, chan_in)) _ = std.c.kill(pid, std.c.SIG.KILL);
    }
}

/// Next whitespace-delimited token of a Windows command line. Quotes group
/// (they are stripped from the returned token); `i` resumes after it.
fn nextWinToken(cmdline: []const u8, i: *usize) ?[]const u8 {
    while (i.* < cmdline.len and std.ascii.isWhitespace(cmdline[i.*])) i.* += 1;
    if (i.* >= cmdline.len) return null;
    const start = i.*;
    var quoted = false;
    while (i.* < cmdline.len) : (i.* += 1) {
        const c = cmdline[i.*];
        if (c == '"') {
            quoted = !quoted;
            continue;
        }
        if (!quoted and std.ascii.isWhitespace(c)) break;
    }
    var tok = cmdline[start..i.*];
    if (tok.len >= 2 and tok[0] == '"' and tok[tok.len - 1] == '"') tok = tok[1 .. tok.len - 1];
    return tok;
}

/// Windows command lines are one quoted string, not NUL-separated argv.
/// Same match rule as matchesWorker: --session <name> and --chan-in <chan>
/// as whole tokens. Best-effort on embedded \" escapes — our own worker_cmd
/// values never contain them.
fn matchesWorkerCmdline(cmdline: []const u8, session: []const u8, channel: []const u8) bool {
    var session_hit = false;
    var chan_hit = false;
    var i: usize = 0;
    _ = nextWinToken(cmdline, &i); // argv[0]: the image path
    while (nextWinToken(cmdline, &i)) |tok| {
        if (std.mem.eql(u8, tok, "--session")) {
            session_hit = std.mem.eql(u8, nextWinToken(cmdline, &i) orelse return false, session);
        } else if (std.mem.eql(u8, tok, "--chan-in")) {
            chan_hit = std.mem.eql(u8, nextWinToken(cmdline, &i) orelse return false, channel);
        }
    }
    return session_hit and chan_hit;
}

/// Windows has no /proc cmdline scan. A Toolhelp snapshot enumerates every
/// pid in-kernel; each live process's command line is then read back through
/// its PEB — the same field the Win32_Process CIM class exposed — so the
/// sweep needs no spawned shell. Best-effort parity with the POSIX sweep: a
/// failed enumeration is an error, not a kill — the job teardown above
/// already covered every worker this door spawned.
fn reapSessionWorkersWindows(session_name: []const u8, chan_in: []const u8) !void {
    const snap = os.w32.CreateToolhelp32Snapshot(os.w32.TH32CS_SNAPPROCESS, 0);
    if (snap == null or snap == os.w32.INVALID_HANDLE_VALUE) return error.ProcessList;
    defer _ = os.w32.CloseHandle(snap);
    const self_pid = os.getpid();
    var pe: os.w32.PROCESSENTRY32W = std.mem.zeroes(os.w32.PROCESSENTRY32W);
    pe.dwSize = @sizeOf(os.w32.PROCESSENTRY32W);
    var wbuf: [4096]u16 = undefined;
    var cbuf: [3 * 4096]u8 = undefined;
    var more = os.w32.Process32FirstW(snap, &pe) != 0;
    while (more) : (more = os.w32.Process32NextW(snap, &pe) != 0) {
        const pid = pe.th32ProcessID;
        if (pid == 0 or pid == self_pid) continue;
        const cmdline = os.processCmdline(pid, &wbuf, &cbuf) orelse continue;
        if (matchesWorkerCmdline(cmdline, session_name, chan_in)) _ = os.terminatePid(pid);
    }
}

/// Collect exited children. respawnWorker's kill leaves corpses behind;
/// without waitpid they linger as zombies across repeated
/// crash-respawn cycles.
fn reapDeadChildren() void {
    switch (builtin.os.tag) {
        .windows, .wasi => return,
        else => {},
    }
    while (true) {
        var status: c_int = 0;
        if (std.c.waitpid(-1, &status, std.c.W.NOHANG) <= 0) break;
    }
}

/// Spawn a replacement worker, optionally bind it to the door job before
/// waitReady, and kill the child on any failure so an unowned worker can never
/// survive door teardown holding the mailbox.
fn spawnManagedWorker(
    io: std.Io,
    argv: []const []const u8,
    ready: ?[:0]const u8,
    wait_s: f64,
    job: anytype,
    comptime enforce_job: bool,
) !std.process.Child {
    var child = try std.process.spawn(io, .{ .argv = argv });
    errdefer child.kill(io);
    // Assign before waitReady: a worker that dies during bring-up still
    // joins the job, so door teardown can never orphan it. Child.id is the
    // process HANDLE on Windows and a pid_t elsewhere.
    if (enforce_job) {
        const h = child.id orelse return error.JobAssign;
        if (!job.assign(h)) return error.JobAssign;
    }
    try mailbox.waitReady(&child, ready, wait_s);
    return child;
}

/// Recreate the session's channel files, re-attach the door's handles,
/// spawn the resident worker, and wait for its ready file (or a fixed
/// settle delay when the argv carries no --ready-file).
fn respawnWorker(door: *Door, alloc: std.mem.Allocator, io: std.Io) !void {
    const cfg = door.cfg;
    const cmd = cfg.worker_cmd orelse return error.NoWorkerCmd;
    const session = door.session;
    const wc = try splitWorkerCmd(alloc, cmd);
    try reapSessionWorkers(alloc, cfg.session_name, wc.chan_in orelse session.in_name, &door.job);
    reapDeadChildren();
    // Unlinking a channel leaves the old mapping valid until we commit both replacements.
    if (cfg.chans) |spec| {
        const pair = [_][]const u8{ session.in_name, session.out_name };
        try mailbox.createChannelsNamed(alloc, cfg.session_name, spec, &pair);
    }
    // Session handles must outlive this request's arena, including on retry.
    const input = try mailbox.attachNamed(alloc, cfg.session_name, session.in_name, 30);
    errdefer input.close();
    const output = try mailbox.attachNamed(alloc, cfg.session_name, session.out_name, 30);
    errdefer output.close();
    const ready = if (wc.ready_file) |p| try alloc.dupeSentinel(u8, p, 0) else null;
    if (ready) |p| {
        os.unlink(p);
        if (mailbox.pathExists(p)) return error.StaleReadyFile;
    }
    _ = try spawnManagedWorker(io, wc.argv, ready, cfg.respawn_wait_s, &door.job, builtin.os.tag == .windows);
    session.drv_in.close();
    session.stage_out.close();
    session.drv_in.* = input.*;
    session.stage_out.* = output.*;
}

/// The /v1/splice/stats body.
fn statsJson(door: *Door, alloc: std.mem.Allocator) ![]const u8 {
    const cfg = door.cfg;
    const io = door.io;
    var b = std.Io.Writer.Allocating.init(alloc);
    // Never mu: a generation holds it until its last token, and stats must answer meanwhile.
    door.telem_mu.lockUncancelable(io);
    defer door.telem_mu.unlock(io);
    const up_s = @as(f64, @floatFromInt(nowUs() - door.started_us)) / 1e6;
    const decode_tok_s = if (door.telem_decode_us > 0)
        @as(f64, @floatFromInt(door.telem_completion_toks)) /
            (@as(f64, @floatFromInt(door.telem_decode_us)) / 1e6)
    else
        0.0;
    const accept_rate = if (door.telem_offered > 0)
        @as(f64, @floatFromInt(door.telem_accepted)) /
            @as(f64, @floatFromInt(door.telem_offered))
    else
        0.0;
    // State what actually runs — same predicate as
    // the steering. Spec counters are real either way; the acceleration
    // claim is only true when the steered/fixed-k spec path is taken.
    const serve_path = pipePath(cfg, door.session);
    const spec_active = serve_path != .plain;
    try b.writer.print(
        "{{\"mode\":\"{s}\",\"engine\":{f},\"spec_decode_active\":{},\"acceleration\":{},\"uptime_s\":{d:.1},\"requests\":{d},\"prompt_tokens\":{d},\"completion_tokens\":{d},\"decode_tok_s\":{d:.2},\"spec\":{{\"offered\":{d},\"accepted\":{d},\"accept_rate\":{d:.4}}}",
        .{ modeLabel(serve_path), std.json.fmt(cfg.engine_name, .{}), spec_active, spec_active, up_s, door.telem_requests, door.telem_prompt_toks, door.telem_completion_toks, decode_tok_s, door.telem_offered, door.telem_accepted, accept_rate },
    );
    // Per-engine lossless savings + active engine.
    try b.writer.writeAll(",\"engines\":[");
    var native_equiv_us: u64 = 0;
    for (door.telem_engines, 0..) |e, i| {
        native_equiv_us += e.native_equiv_us;
        if (i != 0) try b.writer.writeAll(",");
        const rate = e.acceptRate();
        try b.writer.print(
            "{{\"arm\":{d},\"role\":\"{s}\",\"requests\":{d},\"prompt_tokens\":{d},\"completion_tokens\":{d},\"decode_tok_s\":{d:.2},\"draft_offered\":{d},\"draft_accepted\":{d},\"accept_rate\":{d:.4},\"acceptance_rate\":{d:.4},\"native_equiv_us\":{d},\"saved_us\":{d}}}",
            .{ i, if (i == 0) "primary" else "alternate", e.requests, e.prompt_toks, e.completion_toks, e.decodeTokS(), e.offered, e.accepted, rate, rate, e.native_equiv_us, e.native_equiv_us -| e.decode_us },
        );
    }
    try b.writer.print(
        "],\"active_engine\":{{\"arm\":{d},\"role\":\"{s}\"}},\"engine_switches\":{d}",
        .{ door.telem_active_arm, if (door.telem_active_arm == 0) "primary" else "alternate", door.telem_arm_switches },
    );
    try b.writer.print(
        ",\"parity\":{{\"probes\":{d},\"fails\":{d}}}",
        .{ door.telem_parity_probes, door.telem_parity_fails },
    );
    // Requests with temperature > 0 decode on the target alone and offer no drafts.
    try b.writer.print(",\"sampled\":{{\"requests\":{d}}}", .{door.telem_sampled});
    try b.writer.print(
        ",\"latency\":{{\"samples\":{d},\"p50_ms\":{d:.2},\"p95_ms\":{d:.2}}}",
        .{ door.lat_n, door.latPercentileMs(0.5), door.latPercentileMs(0.95) },
    );
    if (cfg.managed) {
        const m = door.telem_managed;
        try b.writer.print(
            ",\"managed\":{{\"rounds\":{d},\"drafted\":{d},\"verify_rows\":{d},\"draft_us\":{d},\"verify_us\":{d},\"commit_us\":{d}}}",
            .{ m.rounds, m.drafted, m.rows, m.draft_us, m.verify_us, m.commit_us },
        );
    }
    const saved_us = native_equiv_us -| door.telem_decode_us;
    const savings_pct = if (native_equiv_us > 0)
        @as(f64, @floatFromInt(saved_us)) / @as(f64, @floatFromInt(native_equiv_us)) * 100.0
    else
        0.0;
    try b.writer.print(
        ",\"savings\":{{\"native_equiv_us\":{d},\"splice_decode_us\":{d},\"saved_us\":{d},\"savings_pct\":{d:.2}}}",
        .{ native_equiv_us, door.telem_decode_us, saved_us, savings_pct },
    );
    if (door.session.mc) |mc| {
        const st = &door.meta.stats;
        try b.writer.print(
            ",\"metacontroller\":{{\"mode\":\"{s}\",\"steps\":{d},\"mean_k\":{d:.2},\"k_range\":[{d},{d}],\"mean_decide_us\":{d:.1},\"monolith_steps\":{d},\"route_switches\":{d}",
            .{ mc.cfg.mode.name(), st.steps, st.meanK(), st.k_min, st.k_max, st.meanDecideUs(), st.monolith_steps, st.route_switches },
        );
        try b.writer.print(",\"probes_issued\":{d}", .{st.probes_issued});
        try b.writer.print(",\"kv_host_steps\":{d},\"kv_evictions\":{d}", .{ st.kv_host_steps, st.kv_evictions });
        if (mc.cfg.hot_slots != 0) try b.writer.print(
            ",\"heat_updates\":{d},\"heat_plans\":{d},\"expert_prefetches\":{d},\"hot_hit_ema\":{d:.4}",
            .{ st.heat_updates, st.heat_plans_emitted, st.expert_prefetches, st.hot_hit_ema },
        );
        if (door.meta.last_action_id) |id| try b.writer.print(",\"last_action_id\":{d}", .{id});
        if (mc.cfg.tier2_bridge != null) try b.writer.print(
            ",\"tier2_polls\":{d},\"tier2_stale\":{d},\"tier2_overrides\":{d}",
            .{ door.meta.tier2_polls, door.meta.tier2_stale, st.tier2_overrides },
        );
        try b.writer.writeAll("}");
    }
    try b.writer.print(",\"respawn_fails\":{d}}}", .{door.respawn_fails.load(.monotonic)});
    return b.written();
}

fn route(alloc: std.mem.Allocator, io: std.Io, cfg: *const Config, door: *Door, client: *std.http.Client, req: *std.http.Server.Request, peer: std.posix.socket_t) !void {
    const path = req.head.target;
    const ready = std.mem.eql(u8, path, "/v1/splice/ready");
    if (req.head.method == .GET and (ready or std.mem.eql(u8, path, "/health"))) {
        var b = std.Io.Writer.Allocating.init(alloc);
        if (door.session.disconnected.load(.acquire))
            return writeJson(req, .service_unavailable, "{\"ready\":false,\"status\":\"component unavailable\"}");
        if (ready) {
            if (cfg.worker_cmd) |cmd| {
                const wc = try splitWorkerCmd(alloc, cmd);
                if (wc.ready_file) |file| {
                    if (!mailbox.pathExists(try alloc.dupeSentinel(u8, file, 0)))
                        return writeJson(req, .service_unavailable, "{\"ready\":false,\"status\":\"worker loading\"}");
                }
            }
            try b.writer.print("{{\"ready\":true,\"model\":{f}}}", .{std.json.fmt(cfg.model_name, .{})});
            return writeJson(req, .ok, b.written());
        }
        // The exact mode expression /v1/splice/stats
        // prints, so a managed door with --spec-k 0 can never answer plain
        // here while the stats and the banner say decode.
        const hp = pipePath(cfg, door.session);
        if (hp == .plain) {
            try b.writer.print("{{\"status\":\"ok\",\"mode\":\"{s}\",\"engine\":{f},\"spec_decode_active\":false,\"warning\":\"metacontroller off and spec_k=0: plain engine-native decode, no managed spec acceleration\",\"respawn_fails\":{d}}}", .{ modeLabel(hp), std.json.fmt(cfg.engine_name, .{}), door.respawn_fails.load(.monotonic) });
        } else {
            try b.writer.print("{{\"status\":\"ok\",\"mode\":\"{s}\",\"engine\":{f},\"respawn_fails\":{d}}}", .{ modeLabel(hp), std.json.fmt(cfg.engine_name, .{}), door.respawn_fails.load(.monotonic) });
        }
        return writeJson(req, .ok, b.written());
    }
    if (req.head.method == .GET and std.mem.eql(u8, path, "/v1/models")) {
        var b = std.Io.Writer.Allocating.init(alloc);
        try b.writer.print(
            "{{\"object\":\"list\",\"data\":[{{\"id\":{f},\"object\":\"model\",\"created\":{d},\"owned_by\":\"splice-core\"}}]}}",
            .{ std.json.fmt(cfg.model_name, .{}), epochSec() },
        );
        return writeJson(req, .ok, b.written());
    }
    if (req.head.method == .GET and std.mem.eql(u8, path, "/v1/splice/stats")) {
        return writeJson(req, .ok, try statsJson(door, alloc));
    }
    const is_chat = std.mem.eql(u8, path, "/v1/chat/completions");
    const is_comp = std.mem.eql(u8, path, "/v1/completions");
    if (!(is_chat or is_comp)) return writeJson(req, .not_found, "{\"error\":\"not found\"}");
    if (req.head.method != .POST) return writeJson(req, .method_not_allowed, "{\"error\":\"post only\"}");

    const body_buf = try alloc.alloc(u8, 64 * 1024);
    const rd = req.readerExpectNone(body_buf);
    // A long agent transcript is megabytes of JSON; a cut-off read used to be reported as "bad json".
    const body = rd.allocRemaining(alloc, .limited(max_body_bytes)) catch |e| {
        if (e != error.StreamTooLong) return writeJson(req, .bad_request, "{\"error\":\"body read\"}");
        // Read the rest so the client gets the answer, not a reset mid-upload.
        _ = rd.discardRemaining() catch {};
        return writeJson(req, .payload_too_large, "{\"error\":\"request body over 32 MiB\"}");
    };

    const parsed = std.json.parseFromSliceLeaky(ChatReq, alloc, body, .{ .ignore_unknown_fields = true }) catch
        return writeJson(req, .bad_request, "{\"error\":\"bad json\"}");

    if (is_chat and cfg.strata_chat) {
        switch (strata_vision.classifyMessages(parsed.messages)) {
            .unsupported_media => return writeJson(req, .bad_request, "{\"error\":\"unsupported multimodal content (video/audio); only image_url handoff is supported\"}"),
            .image => {
                strata_vision.handoffVision(alloc, io, cfg.strata_vision_url, cfg.listen, cfg.port, req, body, parsed.stream) catch |e| switch (e) {
                    error.VisionNotConfigured => return writeJson(req, .bad_request, "{\"error\":\"strata vision handoff not configured; pass --strata-vision-url to a loopback endpoint\"}"),
                    error.BadVisionUrl, error.RemoteVisionUrl, error.VisionRecursion => return writeJson(req, .bad_request, "{\"error\":\"invalid --strata-vision-url\"}"),
                    error.VisionRelayFailed, error.WriteFailed => return writeJson(req, .bad_gateway, "{\"error\":\"strata vision handoff failed\"}"),
                    error.OutOfMemory => return writeJson(req, .internal_server_error, "{\"error\":\"out of memory\"}"),
                };
                return;
            },
            .text_only => {},
        }
    }

    if (parsed.n != 1) return writeJson(req, .bad_request, "{\"error\":\"n must be 1\"}");
    if (!sampling.Params.valid(parsed.temperature, parsed.top_p))
        return writeJson(req, .bad_request, "{\"error\":\"temperature must be in [0, 2] and top_p in (0, 1]\"}");
    const stops = parseStops(alloc, parsed.stop) catch
        return writeJson(req, .bad_request, "{\"error\":\"stop must be one to four non-empty strings\"}");
    const started = nowUs();
    const structured = cfg.strata_chat and is_chat and parsed.messages != null;
    if (structured and (parsed.prompt != null or parsed.prompt_token_ids != null))
        return writeJson(req, .bad_request, "{\"error\":\"send messages or prompt tokens, not both\"}");
    const encoded: ?EncodedChat = if (structured) encodeStrataChat(alloc, io, client, cfg, parsed) catch
        return writeJson(req, .bad_request, "{\"error\":\"invalid Strata chat request or unavailable tokenizer\"}") else null;
    var thinking: ?bool = if (encoded) |enc| enc.template_meta.thinking_prefilled_open else null;
    const ids = if (encoded) |enc| enc.token_ids else chatIds(alloc, io, client, cfg, parsed, &thinking) catch
        return writeJson(req, .bad_request, "{\"error\":\"cannot resolve prompt to token ids (send prompt_token_ids or configure --tokenize-url)\"}");
    const n_asked = asked(parsed);
    const req_id = epochSec();

    if (n_asked == 0 or ids.len == 0)
        return writeJson(req, .bad_request, "{\"error\":\"empty prompt or zero max_tokens\"}");
    // The prompt channel holds one context of token ids: the plan sizes it and the worker's --n-ctx together.
    const n_ctx = door.session.drv_in.capacity / @sizeOf(u32);
    const n_max = admit(ids.len, n_asked, n_ctx) orelse
        return writeJson(req, .bad_request, try contextError(alloc, ids.len, n_ctx));
    // Managed root lease: session+root_prefix mark the frozen causal prefix.
    var root: ?RootReq = null;
    if (parsed.root_prefix != null or parsed.session != null) {
        const s = parsed.session orelse
            return writeJson(req, .bad_request, "{\"error\":\"session required with root_prefix\"}");
        const rn = parsed.root_prefix orelse
            return writeJson(req, .bad_request, "{\"error\":\"root_prefix required with session\"}");
        if (s.len == 0 or rn == 0 or rn >= ids.len)
            return writeJson(req, .bad_request, "{\"error\":\"bad session or root_prefix\"}");
        if (cfg.managed and std.mem.eql(u8, cfg.engine_name, "strata") and n_ctx < 11)
            return writeJson(req, .bad_request, "{\"error\":\"session reset needs an 11-word channel\"}");
        root = .{ .n = rn, .digest = rootDigest(ids[0..rn]), .epoch = parsed.root_epoch orelse 0, .owner = rootOwner(s) };
    }
    // Temperature 0 is the greedy, exactness-gated path whatever top_p says: the
    // argmax is in every nucleus. Above it the target defines the distribution.
    var sampler: sampling.Sampler = undefined;
    var sampled: ?sampling.Request = null;
    if (parsed.temperature > 0) {
        const vocab = fetchVocab(alloc, client, cfg) catch null;
        if (samplingRefusal(cfg, door.session, vocab)) |why| {
            var b = std.Io.Writer.Allocating.init(alloc);
            try b.writer.print("{{\"error\":{{\"message\":{f},\"type\":\"invalid_request_error\"}}}}", .{std.json.fmt(why, .{})});
            return writeJson(req, .bad_request, b.written());
        }
        var seed: u64 = undefined;
        if (parsed.seed) |s| seed = s else io.random(std.mem.asBytes(&seed));
        sampler = try sampling.Sampler.init(alloc, .{ .temperature = parsed.temperature, .top_p = parsed.top_p, .seed = seed }, vocab.?.n_vocab);
        sampled = .{ .sampler = &sampler, .eog = if (parsed.ignore_eos) &.{} else vocab.?.eog };
    }
    var rev: RootEvidence = .{};
    const root_ev: ?*RootEvidence = if (root != null) &rev else null;
    var sink = TextSink{ .alloc = alloc, .io = io, .client = client, .cfg = cfg, .stops = stops, .id = req_id, .is_chat = is_chat, .peer = peer, .sampled = sampled != null };
    const tools: ?ChatReq = if (is_chat and parsed.messages != null and offersTools(parsed)) parsed else null;
    if (parsed.stream and is_chat) sink.reasoning = thinking;
    if (parsed.stream) return streamRespond(alloc, io, cfg, door, &sink, req, ids, n_max, started, root, tools, sampled, parsed.ignore_eos);

    door.lockGeneration();
    defer door.unlockGeneration();
    const res = driveWithRecovery(door, alloc, io, cfg, ids, n_max, &sink, root, root_ev, sampled, parsed.ignore_eos) catch |e| switch (e) {
        error.ClientGone => return clientGone(),
        error.Timeout, error.Deadline => return writeJson(req, .gateway_timeout, "{\"error\":\"deadline\"}"),
        error.Detokenize => return writeJson(req, .bad_gateway, "{\"error\":\"detokenize\"}"),
        else => return writeJson(req, .internal_server_error, "{\"error\":\"pipeline\"}"),
    };
    door.recordRequest(ids.len, res, @intCast(nowUs() - started));

    const use_inline = sink.needsPieces() and !sink.batch_detok;
    if (use_inline) try sink.finish();
    const text = if (use_inline) sink.text.items else if (res.tokens.len > 0)
        detokenize(alloc, io, client, cfg, res.tokens) catch return writeJson(req, .bad_gateway, "{\"error\":\"detokenize\"}")
    else
        "";
    const visible = if (stops.len > 0) res.tokens[0..sink.ends.items.len] else res.tokens;
    const returned = try tokenIds(alloc, visible, res.stats.terminal_id);
    const message: ?std.json.Value = if (structured) parseChat(alloc, io, client, cfg, parsed, thinking, text) orelse
        return writeJson(req, .bad_gateway, "{\"error\":\"Strata response parser failed\"}") else if (tools != null or (is_chat and thinking != null))
        parseChat(alloc, io, client, cfg, parsed, thinking, text) orelse try splitThought(alloc, thinking, text)
    else
        null;
    var out = std.Io.Writer.Allocating.init(alloc);
    try sink.beginChoice(&out.writer);
    if (message) |m|
        try out.writer.print("\"message\":{f}", .{std.json.fmt(m, .{})})
    else if (is_chat)
        try out.writer.print("\"message\":{{\"role\":\"assistant\",\"content\":{f}}}", .{std.json.fmt(text, .{})})
    else
        try out.writer.print("\"text\":{f}", .{std.json.fmt(text, .{})});
    try out.writer.print(",\"finish_reason\":\"{s}\",\"token_ids\":{f}}}],\"usage\":{f}", .{
        finishReason(res.stats.finishReason(), message), std.json.fmt(returned, .{}), std.json.fmt(Usage.init(ids.len, returned.len), .{}),
    });
    if (root != null) {
        try out.writer.print(",\"timings\":{{\"root_n\":{d},\"restored\":{s},\"snapped\":{s},\"root_status\":{d},\"prompt_n\":{d}", .{
            rev.n, if (rev.restored) "true" else "false", if (rev.snapped) "true" else "false", rev.status, rev.prompt_n,
        });
        if (rev.ms) |ms| try out.writer.print(",\"root_restore_ms\":{d}", .{ms});
        try out.writer.writeAll("}");
    }
    try out.writer.writeAll("}");
    try writeJson(req, .ok, out.written());
    door.checkFloor(started, ids.len, res.tokens.len);
}

fn streamRespond(alloc: std.mem.Allocator, io: std.Io, cfg: *const Config, door: *Door, sink: *TextSink, req: *std.http.Server.Request, ids: []const u32, n_max: usize, started: i128, root: ?RootReq, tools: ?ChatReq, sampled: ?sampling.Request, ignore_eos: bool) !void {
    var sbuf: [8 * 1024]u8 = undefined;
    var bw = req.respondStreaming(&sbuf, .{ .respond_options = .{
        .extra_headers = &.{
            .{ .name = "content-type", .value = "text/event-stream" },
            .{ .name = "cache-control", .value = "no-cache" },
        },
    } }) catch return;

    sink.bw = &bw;
    // shortcut: a reply that may be a tool call is sent whole at the end, so a tools request
    // streams no partial text; parse incrementally in the tokenizer if time-to-first-token matters there.
    sink.hold = tools != null;
    if (sink.is_chat) sink.chunk(null, null, null) catch return;

    door.lockGeneration();
    defer door.unlockGeneration();
    const res = driveWithRecovery(door, alloc, io, cfg, ids, n_max, sink, root, null, sampled, ignore_eos) catch |e| {
        if (e == error.ClientGone) return clientGone();
        // mid-stream failure: terminal error frame, then DONE
        bw.writer.writeAll("data: {\"error\":{\"message\":\"pipeline\",\"type\":\"server_error\"}}\n\n") catch {};
        bw.writer.writeAll("data: [DONE]\n\n") catch {};
        bw.end() catch {};
        return;
    };
    door.recordRequest(ids.len, res, @intCast(nowUs() - started));
    try sink.finish();
    var message: ?std.json.Value = null;
    if (tools) |t| {
        message = parseChat(alloc, io, sink.client, cfg, t, sink.reasoning, sink.text.items);
        if (cfg.strata_chat and message == null) {
            try bw.writer.writeAll("data: {\"error\":{\"message\":\"Strata response parser failed\"}}\n\ndata: [DONE]\n\n");
            try bw.end();
            return;
        }
        // OpenAI stream deltas identify parallel calls by index, unlike buffered messages.
        if (cfg.strata_chat) if (message) |m| {
            if (m.object.get("tool_calls")) |calls| {
                if (calls == .array) for (calls.array.items, 0..) |*call, i| {
                    if (call.* == .object) try call.object.put(alloc, "index", .{ .integer = @intCast(i) });
                };
            }
        };
        sink.hold = false;
        // No call: send it as a tool-free stream would.
        if (message) |m| sink.frame(null, m, null, null) catch return else try sink.finish();
    }

    sink.chunk(null, finishReason(res.stats.finishReason(), message), Usage.init(ids.len, res.tokens.len + @intFromBool(res.stats.terminal_id != null))) catch return;
    try bw.writer.writeAll("data: [DONE]\n\n");
    try bw.end();
    door.checkFloor(started, ids.len, res.tokens.len);
}

test "handoff cannot cut off an admitted response" {
    const cfg = Config{ .native_us_per_token = 100 };
    var input: Channel = undefined;
    var output: Channel = undefined;
    var session = Session{ .drv_in = &input, .stage_out = &output };
    var door = Door{ .io = std.testing.io, .cfg = &cfg, .session = &session };
    try std.testing.expect(!door.canHandoff(nowUs()));
    _ = door.in_flight.fetchAdd(1, .seq_cst);
    door.checkFloor(nowUs() - 100000, 10, 16);
    try std.testing.expect(door.draining.load(.seq_cst));
    // An admitted request holds the handoff however long it takes; a silent client only for a while.
    const start: i128 = door.drain_start_us.load(.seq_cst);
    _ = door.arriving.fetchAdd(1, .seq_cst);
    try std.testing.expect(!door.canHandoff(start + 2 * drain_wait_us));
    _ = door.in_flight.fetchSub(1, .seq_cst);
    try std.testing.expect(!door.canHandoff(start + drain_wait_us));
    try std.testing.expect(door.canHandoff(start + drain_wait_us + 1));
    _ = door.arriving.fetchSub(1, .seq_cst);
    try std.testing.expect(door.canHandoff(start));
}

test "completed HTTP requests drain the trace before an immediate supervisor exit" {
    const alloc = std.testing.allocator;
    const path = try std.fmt.allocPrint(alloc, "/tmp/door-trace-{d}.jsonl", .{os.getpid()});
    defer alloc.free(path);
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, path) catch {};
    var mc = metacontroller.MetaController.init(alloc, .{ .mode = .on });
    defer mc.deinit();
    mc.tracer = try @import("trace.zig").Trace.init(alloc, path, .{ .spawn_flusher = false });
    var ch: Channel = undefined;
    var session = Session{ .drv_in = &ch, .stage_out = &ch, .mc = &mc };
    var door = Door{ .io = std.testing.io, .cfg = &.{}, .session = &session };
    for (1..3) |request| {
        mc.resetSession(8);
        _ = mc.decide();
        mc.recordOutcome(&.{42}, 0, 0, .monolith_direct, false, false, 1, true);
        door.recordRequest(8, .{ .tokens = &.{}, .stats = .{} }, 0);
        const data = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, alloc, .limited(4096));
        defer alloc.free(data);
        try std.testing.expectEqual(request, std.mem.countScalar(u8, data, '\n'));
    }
}

test "the door arms USR1 whenever it was given a host profile, with or without a metacontroller" {
    const path = "/tmp/door-hostprofile-armed.json";
    // A door handed --host-profile must handle USR1 even when --metacontroller is
    // off: otherwise the signal keeps its default action and the first power-mode
    // change (a laptop unplugged) terminates the serve.
    // The door's own config decides, never the metacontroller: the profile is
    // handed to the door by --host-profile whether or not a controller exists.
    try std.testing.expect(armsHostReload(&.{ .host_profile_path = path }));
    // No profile: nothing to re-read, so USR1 is left alone.
    try std.testing.expect(!armsHostReload(&.{}));
}

test "a USR1 with no metacontroller is harmless: the flag clears and nothing else moves" {
    var ch: Channel = undefined;
    var session = Session{ .drv_in = &ch, .stage_out = &ch, .mc = null };
    var door = Door{ .io = std.testing.io, .cfg = &.{}, .session = &session };
    const path = "/tmp/door-hostprofile-nomc.json";
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, path) catch {};
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = path, .data = "{\"version\":1,\"power\":\"low_power\",\"ram_read_Bps\":50000000000.0}" });
    reloading_host.store(true, .release);
    reloadHostProfile(&door, std.testing.io, &session, path);
    try std.testing.expect(!reloading_host.load(.acquire));
    try std.testing.expect(session.mc == null);
}

test "a pending USR1 re-reads the host profile in place and a broken one keeps the last" {
    const alloc = std.testing.allocator;
    const path = try std.fmt.allocPrint(alloc, "/tmp/door-hostprofile-{d}.json", .{os.getpid()});
    defer alloc.free(path);
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, path) catch {};

    const config = metacontroller.Config{ .mode = .on, .host_profile_path = path, .io = std.testing.io };
    var mc = metacontroller.MetaController.init(alloc, config);
    defer mc.deinit();
    var ch: Channel = undefined;
    var session = Session{ .drv_in = &ch, .stage_out = &ch, .mc = &mc };
    var door = Door{ .io = std.testing.io, .cfg = &.{}, .session = &session };

    // No signal pending: a changed file on disk changes nothing by itself.
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = path, .data = "{\"version\":1,\"ram_read_Bps\":50000000000.0,\"ssd_seq_read_Bps\":14000000000.0}" });
    reloading_host.store(false, .release);
    reloadHostProfile(&door, std.testing.io, &session, path);
    try std.testing.expect(mc.host_profile == null);

    // Signal pending: the profile is swapped in, in place, and the flag clears.
    reloading_host.store(true, .release);
    reloadHostProfile(&door, std.testing.io, &session, path);
    try std.testing.expect(mc.host_profile != null);
    try std.testing.expect(mc.spillSpikeThreshold() < 1.25);
    try std.testing.expect(!reloading_host.load(.acquire));

    // The power mode changes on disk (a laptop unplugged): the next signal
    // raises the threshold, so the same demand is now held in RAM.
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = path, .data = "{\"version\":1,\"power\":\"low_power\",\"ram_read_Bps\":50000000000.0,\"ssd_seq_read_Bps\":14000000000.0}" });
    reloading_host.store(true, .release);
    reloadHostProfile(&door, std.testing.io, &session, path);
    try std.testing.expect(mc.spillSpikeThreshold() > 1.25);
    const kept = mc.spillSpikeThreshold();

    // A profile that broke on disk is not fatal: the last good one stands and
    // the flag still clears, so the door is not stuck reloading every pass.
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = path, .data = "{\"version\":99}" });
    reloading_host.store(true, .release);
    reloadHostProfile(&door, std.testing.io, &session, path);
    try std.testing.expectEqual(kept, mc.spillSpikeThreshold());
    try std.testing.expect(!reloading_host.load(.acquire));
    // And one that vanished entirely.
    std.Io.Dir.cwd().deleteFile(std.testing.io, path) catch {};
    reloading_host.store(true, .release);
    reloadHostProfile(&door, std.testing.io, &session, path);
    try std.testing.expectEqual(kept, mc.spillSpikeThreshold());
    try std.testing.expect(!reloading_host.load(.acquire));
}

test "completed requests checkpoint online state before teardown" {
    const alloc = std.testing.allocator;
    const path = try std.fmt.allocPrint(alloc, "/tmp/door-state-{d}.json", .{os.getpid()});
    defer alloc.free(path);
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, path) catch {};
    const config = metacontroller.Config{ .mode = .online, .mc_state_path = path, .io = std.testing.io };
    var mc = metacontroller.MetaController.init(alloc, config);
    defer mc.deinit();
    var ch: Channel = undefined;
    var session = Session{ .drv_in = &ch, .stage_out = &ch, .mc = &mc };
    var door = Door{ .io = std.testing.io, .cfg = &.{}, .session = &session };
    for (1..3) |round| {
        mc.bandit.observe(0, 42);
        door.recordRequest(1, .{ .tokens = &.{}, .stats = .{} }, 0);
        var restored = metacontroller.MetaController.init(alloc, config);
        defer restored.deinit();
        try std.testing.expectEqual(round, restored.bandit.rounds);
    }
}

test "buffered native pieces need no HTTP; legacy IDs cannot silently bypass a stop" {
    const alloc = std.testing.allocator;
    var client: std.http.Client = .{ .allocator = alloc, .io = std.testing.io };
    defer client.deinit();
    var sink = TextSink{ .alloc = alloc, .io = std.testing.io, .client = &client, .cfg = &.{}, .id = 0, .stops = &.{} };
    defer sink.text.deinit(alloc);
    defer sink.ends.deinit(alloc);
    try std.testing.expect(sink.needsPieces());
    try std.testing.expect(try TextSink.emit(&sink, 1, "hello"));
    try std.testing.expect(try TextSink.emit(&sink, 2, " world"));
    try sink.finish();
    try std.testing.expectEqualStrings("hello world", sink.text.items);
    sink.stops = &.{"!"};
    try std.testing.expectError(error.Detokenize, TextSink.emit(&sink, 3, null));
}

test "buffered inline pieces skip detokenize_url; missing piece defers to batch detokenize" {
    const alloc = std.testing.allocator;
    var client: std.http.Client = .{ .allocator = alloc, .io = std.testing.io };
    defer client.deinit();
    const cfg = Config{ .detokenize_url = "http://127.0.0.1:1/detokenize" };
    var sink = TextSink{ .alloc = alloc, .io = std.testing.io, .client = &client, .cfg = &cfg, .id = 0, .stops = &.{} };
    defer sink.text.deinit(alloc);
    defer sink.ends.deinit(alloc);
    try std.testing.expect(sink.needsPieces());
    try std.testing.expect(try TextSink.emit(&sink, 1, "hi"));
    try std.testing.expect(!sink.batch_detok);
    try std.testing.expect(try TextSink.emit(&sink, 2, null));
    try std.testing.expect(sink.batch_detok);
}

test "native pieces join split UTF-8 before matching a stop, without HTTP" {
    const alloc = std.testing.allocator;
    var client: std.http.Client = .{ .io = std.testing.io, .allocator = alloc };
    defer client.deinit();
    var sink = TextSink{ .alloc = alloc, .io = std.testing.io, .client = &client, .cfg = &.{}, .id = 0, .stops = &.{"é!"} };
    defer sink.text.deinit(alloc);
    defer sink.ends.deinit(alloc);
    try std.testing.expect(try TextSink.emit(&sink, 1, "hi"));
    try std.testing.expect(try TextSink.emit(&sink, 2, "\xc3"));
    try std.testing.expect(try TextSink.emit(&sink, 3, "\xa9"));
    try std.testing.expect(!try TextSink.emit(&sink, 4, "!tail"));
    try sink.finish();
    try std.testing.expectEqualStrings("hi", sink.text.items);
    try std.testing.expectEqual(@as(usize, 1), sink.ends.items.len);
}

test "stop strings: earliest complete match, hold partial suffixes, release false prefixes" {
    const stops = [_][]const u8{ "END", "ND", "exit" };
    const held = boundary("abcEN", &stops);
    try std.testing.expect(!held.stop and held.len == 3);
    const match = boundary("END exit", &stops);
    try std.testing.expect(match.stop and match.len == 0);
    const miss = boundary("ENx", &stops);
    try std.testing.expect(!miss.stop and miss.len == 3);
}

test "token_ids appends the verified terminal id once, matching native return_tokens" {
    const alloc = std.testing.allocator;
    const visible = [_]u32{ 10, 20, 30 };
    const ids = try tokenIds(alloc, &visible, 151645);
    defer alloc.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30, 151645 }, ids);
    const plain = try tokenIds(alloc, &visible, null);
    try std.testing.expectEqualSlices(u32, &visible, plain);
}

test "buffered and streamed usage.completion_tokens count the same ids" {
    const alloc = std.testing.allocator;
    const tokens = [_]u32{ 10, 20, 30 };
    const terminal: ?u32 = 151645;
    const returned = try tokenIds(alloc, &tokens, terminal);
    defer alloc.free(returned);
    const buffered = Usage.init(5, returned.len);
    const streamed = Usage.init(5, tokens.len + @intFromBool(terminal != null));
    try std.testing.expectEqual(buffered.completion_tokens, streamed.completion_tokens);
    try std.testing.expectEqual(@as(usize, 4), buffered.completion_tokens);
    try std.testing.expectEqual(@as(usize, 9), buffered.total_tokens);
}

fn sessionMcOn(s: anytype) bool {
    // Mirror runPipelineHooked's steered-spec gate exactly (agent #74 r2).
    return s.mc != null and s.mc.?.cfg.mode != .off;
}

/// Which pipeline runPipelineHooked takes, in the order it tests them. The
/// stats label, spec_decode_active, acceleration and the startup banner all
/// read this one decision, so the wire can never disagree with the path that
/// actually ran. cfg.managed drafts with spec_k
/// defaulted to 2, so a managed door is never plain even when --spec-k is 0.
const PipePath = enum { managed, steered, fixed_k, plain };

fn pipePath(cfg: *const Config, s: anytype) PipePath {
    if (cfg.managed) return .managed;
    if (sessionMcOn(s)) return .steered;
    if (cfg.spec_k > 0) return .fixed_k;
    return .plain;
}

/// Rollback intervention rewrites emitted tokens and then trims the worker's
/// KV with a COMMIT record. Managed rounds commit KV inside the worker and
/// the managed wire op has no verify-then-trim phase: the strata-q4 loop
/// cannot rewind committed KV at all, and the NextN worker only within its
/// last window. On the managed path the watchdog still observes (and can
/// still price out a losing drafter via disable_spec_shortcut), but it must
/// never roll back — a rewind the worker cannot honor leaves door text and
/// worker KV permanently diverged.
fn interveneOk(cfg: *const Config, s: anytype) bool {
    return cfg.intervene and pipePath(cfg, s) != .managed;
}

fn modeLabel(p: PipePath) []const u8 {
    // The acceleration label is only honest when the door actually
    // takes a spec path, so it is derived from the path, not from one input.
    return if (p == .plain) "managed-plain" else "managed-decode";
}

test "serve mode follows actual steering" {
    // Real Session values: the label derives from the same sessionMcOn
    // predicate runPipelineHooked steers on, not a test-local copy (agent r2).
    const alloc = std.testing.allocator;
    var ch: Channel = undefined;

    const plain_cfg = Config{};
    const fixed_cfg = Config{ .spec_k = 4 };
    const managed_cfg = Config{ .managed = true };

    // mc on + spec_k=0: the controller still drafts (ngram k=4 default),
    // so the steered-spec gate is taken and the label must say decode.
    var mc = metacontroller.MetaController.init(alloc, .{ .mode = .on });
    defer mc.deinit();
    var mc_session = Session{ .drv_in = &ch, .stage_out = &ch, .mc = &mc };
    try std.testing.expect(sessionMcOn(&mc_session));
    try std.testing.expectEqual(PipePath.steered, pipePath(&plain_cfg, &mc_session));
    try std.testing.expectEqualStrings("managed-decode", modeLabel(pipePath(&plain_cfg, &mc_session)));

    // mc off + spec_k=0: plain engine-native decode, no acceleration.
    var plain_session = Session{ .drv_in = &ch, .stage_out = &ch, .mc = null };
    try std.testing.expect(!sessionMcOn(&plain_session));
    try std.testing.expectEqual(PipePath.plain, pipePath(&plain_cfg, &plain_session));
    try std.testing.expectEqualStrings("managed-plain", modeLabel(pipePath(&plain_cfg, &plain_session)));

    // mc off + spec_k=4: fixed-k spec path (no controller needed).
    try std.testing.expectEqual(PipePath.fixed_k, pipePath(&fixed_cfg, &plain_session));
    try std.testing.expectEqualStrings("managed-decode", modeLabel(pipePath(&fixed_cfg, &plain_session)));

    // mc present but toggled .off: the predicate reads the controller's mode,
    // not just its presence — same plain decode as no controller (agent r2).
    var mc_off = metacontroller.MetaController.init(alloc, .{ .mode = .off });
    defer mc_off.deinit();
    var off_session = Session{ .drv_in = &ch, .stage_out = &ch, .mc = &mc_off };
    try std.testing.expect(!sessionMcOn(&off_session));
    try std.testing.expectEqualStrings("managed-plain", modeLabel(pipePath(&plain_cfg, &off_session)));

    // --managed-decode with --spec-k 0: runPipelineHooked takes the managed
    // path and drafts with spec_k defaulted to 2, so the wire must say decode.
    // The old label read this as managed-plain with spec_decode_active=false
    // while the door drafted for real.
    try std.testing.expectEqual(PipePath.managed, pipePath(&managed_cfg, &plain_session));
    try std.testing.expectEqualStrings("managed-decode", modeLabel(pipePath(&managed_cfg, &plain_session)));
    try std.testing.expectEqual(PipePath.managed, pipePath(&managed_cfg, &mc_session));

    // Watchdog rollback intervention needs a worker that honors mid-sequence
    // COMMIT trims; managed workers commit KV in-round and cannot rewind.
    // --intervene on a managed door must never arm emitBatch's rewind, or a
    // repetition-loop fire silently desyncs door text from worker KV.
    const intervene_managed = Config{ .managed = true, .intervene = true };
    const intervene_fixed = Config{ .spec_k = 4, .intervene = true };
    const intervene_plain = Config{ .intervene = true };
    try std.testing.expect(!interveneOk(&intervene_managed, &plain_session));
    try std.testing.expect(!interveneOk(&intervene_managed, &mc_session));
    try std.testing.expect(!interveneOk(&intervene_managed, &off_session));
    try std.testing.expect(interveneOk(&intervene_fixed, &plain_session));
    try std.testing.expect(interveneOk(&intervene_plain, &plain_session));
    // No --intervene: nothing arms on any path.
    try std.testing.expect(!interveneOk(&managed_cfg, &plain_session));
    try std.testing.expect(!interveneOk(&plain_cfg, &plain_session));

    // agent #102: /health printed mc_on|spec_k>0 while stats printed pipePath —
    // managed + spec_k=0 disagreed. Both now print modeLabel(pipePath(...)),
    // so the mode answers identically on every config.
    for ([_]*const Config{ &managed_cfg, &fixed_cfg, &plain_cfg }) |c|
        for ([_]*Session{ &plain_session, &mc_session, &off_session }) |s| {
            const p = pipePath(c, s);
            try std.testing.expectEqualStrings(modeLabel(p), if (p == .plain) "managed-plain" else "managed-decode");
        };
}

test "splitWorkerCmd parses argv and ready file" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const wc = try splitWorkerCmd(alloc, "ls-worker-llamacpp --model m.gguf --ready-file /tmp/r --layers 0:28");
    try std.testing.expectEqualStrings("ls-worker-llamacpp", wc.argv[0]);
    try std.testing.expectEqual(@as(usize, 7), wc.argv.len);
    try std.testing.expectEqualStrings("/tmp/r", wc.ready_file.?);
    // flag value preserved in argv so the respawned worker writes it
    try std.testing.expectEqualStrings("/tmp/r", wc.argv[4]);
    try std.testing.expect(wc.chan_in == null);

    const spec = try splitWorkerCmd(alloc, "w --model t.gguf --chan-in drv2a --chan-out b2drv --session s1");
    try std.testing.expectEqualStrings("drv2a", spec.chan_in.?);

    const bare = try splitWorkerCmd(alloc, "w --flag");
    try std.testing.expect(bare.ready_file == null);
    try std.testing.expect(bare.chan_in == null);
    try std.testing.expectEqual(@as(usize, 2), bare.argv.len);
}

test "worker argv round trips shell quoting without shell expansion" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const wc = try splitWorkerCmdDialect(a, "'/bin/a worker' --model 'Qwen'\"'\"'s model' --ready-file \"/tmp/$x r\" a\\ b ''", .posix);
    try std.testing.expectEqualStrings("/bin/a worker", wc.argv[0]);
    try std.testing.expectEqualStrings("Qwen's model", wc.argv[2]);
    try std.testing.expectEqualStrings("/tmp/$x r", wc.ready_file.?);
    try std.testing.expectEqualStrings("a b", wc.argv[5]);
    try std.testing.expectEqualStrings("", wc.argv[6]);

    // POSIX doubled backslash collapses to one literal backslash (no regression vs main).
    const bs = try workerArgsDialect(a, "worker /tmp/a\\\\b /tmp/my\\ dir/ls-worker foo\\'bar foo\\\"baz", .posix);
    try std.testing.expectEqual(@as(usize, 5), bs.len);
    try std.testing.expectEqualStrings("/tmp/a\\b", bs[1]);
    try std.testing.expectEqualStrings("/tmp/my dir/ls-worker", bs[2]);
    try std.testing.expectEqualStrings("foo'bar", bs[3]);
    try std.testing.expectEqualStrings("foo\"baz", bs[4]);

    try std.testing.expectError(error.BadWorkerCmd, splitWorkerCmdDialect(a, "worker 'bad", .posix));
    try std.testing.expectError(error.BadWorkerCmd, splitWorkerCmdDialect(a, "worker trailing\\", .posix));
    try std.testing.expectError(error.BadWorkerCmd, splitWorkerCmdDialect(a, "worker --chan-in", .posix));
}

test "workerArgsWindows round trips list2cmdline and Windows paths" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Unquoted Windows executable path + trailing backslash followed by another flag.
    const trailing = try splitWorkerCmdDialect(a, "C:\\Users\\joshu\\python.exe --dir C:\\Temp\\ --chan-in drv2a", .windows);
    try std.testing.expectEqual(@as(usize, 5), trailing.argv.len);
    try std.testing.expectEqualStrings("C:\\Users\\joshu\\python.exe", trailing.argv[0]);
    try std.testing.expectEqualStrings("--dir", trailing.argv[1]);
    try std.testing.expectEqualStrings("C:\\Temp\\", trailing.argv[2]);
    try std.testing.expectEqualStrings("--chan-in", trailing.argv[3]);
    try std.testing.expectEqualStrings("drv2a", trailing.argv[4]);
    try std.testing.expectEqualStrings("drv2a", trailing.chan_in.?);

    // Apostrophes in Windows paths are ordinary characters, never quote openers.
    const apos = try workerArgsDialect(a, "worker --model C:\\O'Brien\\foo.gguf --dir C:\\Temp\\", .windows);
    try std.testing.expectEqual(@as(usize, 5), apos.len);
    try std.testing.expectEqualStrings("C:\\O'Brien\\foo.gguf", apos[2]);
    try std.testing.expectEqualStrings("C:\\Temp\\", apos[4]);

    // Double-quoted Windows path with spaces, list2cmdline trailing backslash, and embedded quotes.
    const quoted = try workerArgsDialect(a, "\"C:\\Program Files\\Python\\python.exe\" --dir \"C:\\My Dir\\\\\" --msg \"say \\\"hi\\\"\" \"\" a\\\"b a\\\\\\\"c", .windows);
    try std.testing.expectEqual(@as(usize, 8), quoted.len);
    try std.testing.expectEqualStrings("C:\\Program Files\\Python\\python.exe", quoted[0]);
    try std.testing.expectEqualStrings("--dir", quoted[1]);
    try std.testing.expectEqualStrings("C:\\My Dir\\", quoted[2]);
    try std.testing.expectEqualStrings("--msg", quoted[3]);
    try std.testing.expectEqualStrings("say \"hi\"", quoted[4]);
    try std.testing.expectEqualStrings("", quoted[5]);
    try std.testing.expectEqualStrings("a\"b", quoted[6]);
    try std.testing.expectEqualStrings("a\\\"c", quoted[7]);

    // UNC paths (unquoted and double-quoted) keep their leading double backslash.
    const unc = try workerArgsDialect(a, "\\\\fileserver\\share\\python.exe \"\\\\fileserver\\share\\My Worker\\run.py\"", .windows);
    try std.testing.expectEqual(@as(usize, 2), unc.len);
    try std.testing.expectEqualStrings("\\\\fileserver\\share\\python.exe", unc[0]);
    try std.testing.expectEqualStrings("\\\\fileserver\\share\\My Worker\\run.py", unc[1]);

    // splitWorkerCmd extracts --ready-file and --chan-in from Windows command lines.
    const wc = try splitWorkerCmdDialect(a, "C:\\Users\\joshu\\python.exe C:\\Users\\joshu\\worker.py --ready-file \"C:\\Program Files\\NeuralSplice\\ready.json\" --chan-in drv2a", .windows);
    try std.testing.expectEqualStrings("C:\\Users\\joshu\\python.exe", wc.argv[0]);
    try std.testing.expectEqualStrings("C:\\Users\\joshu\\worker.py", wc.argv[1]);
    try std.testing.expectEqualStrings("C:\\Program Files\\NeuralSplice\\ready.json", wc.ready_file.?);
    try std.testing.expectEqualStrings("drv2a", wc.chan_in.?);

    // Unterminated double quotes (including escaped trailing quote) and empty argv[0] fail.
    try std.testing.expectError(error.BadWorkerCmd, workerArgsDialect(a, "worker \"unterminated\\\"", .windows));
    try std.testing.expectError(error.BadWorkerCmd, workerArgsDialect(a, "worker \"unterminated", .windows));
    try std.testing.expectError(error.BadWorkerCmd, workerArgsDialect(a, "\"\"", .windows));
}

test "failed respawn leaves resident mailbox mappings usable" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const name = try std.fmt.allocPrint(a, "respawn-{d}-{d}", .{ os.getpid(), nowUs() });
    var buf: [mailbox.lsp1.LSP1_PATH_MAX]u8 = undefined;
    const dir = try mailbox.sessionDir(&buf, name);
    defer std.Io.Dir.cwd().deleteTree(std.testing.io, dir) catch {};
    const spec = "drv2a:u32:1x8;b2drv:u32:1x8";
    try mailbox.createChannelsSpec(a, name, spec);
    const input = try mailbox.attachNamed(a, name, "drv2a", 1);
    defer input.close();
    const output = try mailbox.attachNamed(a, name, "b2drv", 1);
    defer output.close();
    var session = Session{ .drv_in = input, .stage_out = output };
    var cfg = Config{
        .session_name = name,
        .worker_cmd = try std.fmt.allocPrint(a, "/usr/bin/false --chan-in drv2a --ready-file {s}/ready", .{dir}),
        .chans = "drv2a:bad:1x1",
        .respawn_wait_s = 1,
    };
    var door = Door{ .io = std.testing.io, .cfg = &cfg, .session = &session };
    const old_in = input.mm;
    const old_out = output.mm;
    try std.testing.expectError(error.BadDtype, respawnWorker(&door, a, std.testing.io));
    try std.testing.expect(input.mm.len > 0 and output.mm.len > 0);
    cfg.chans = spec;
    try std.testing.expectError(error.WorkerExited, respawnWorker(&door, a, std.testing.io));
    try std.testing.expect(old_in.ptr == input.mm.ptr and old_out.ptr == output.mm.ptr);
    for ([_]*Channel{ input, output }) |ch| {
        _ = try ch.produce("test", .{ 1, 1, 0 }, 0, false);
        var data: [4]u8 = undefined;
        var shape: [3]u32 = undefined;
        var flags: u32 = 0;
        try ch.consume(&data, &shape, &flags, 1);
        try std.testing.expectEqualStrings("test", &data);
    }
}

/// A door whose worker never answers: every request runs out of time. Each
/// replacement worker logs one line to `spawns` and stays up past the test.
const SilentWorker = struct {
    session: Session,
    cfg: Config,
    door: Door,
    client: std.http.Client,
    /// The first worker's handle on the reply channel, as it was before any restart.
    old_out: *Channel,
    spawns: []const u8,

    fn init(self: *SilentWorker, a: std.mem.Allocator) !void {
        const name = try std.fmt.allocPrint(a, "silent-{d}-{d}", .{ os.getpid(), nowUs() });
        var buf: [mailbox.lsp1.LSP1_PATH_MAX]u8 = undefined;
        const dir = try a.dupe(u8, try mailbox.sessionDir(&buf, name));
        const spec = "drv2a:u32:1x64;b2drv:u32:1x64";
        try mailbox.createChannelsSpec(a, name, spec);
        self.spawns = try std.fmt.allocPrint(a, "{s}/spawns", .{dir});
        self.session = .{
            .drv_in = try mailbox.attachNamed(a, name, "drv2a", 1),
            .stage_out = try mailbox.attachNamed(a, name, "b2drv", 1),
        };
        self.old_out = try mailbox.attachNamed(a, name, "b2drv", 1);
        self.cfg = .{
            .session_name = name,
            .worker_cmd = try std.fmt.allocPrint(a, "/bin/sh -c 'echo x >> {s} && touch {s}/ready && exec sleep 3' --chan-in drv2a --ready-file {s}/ready", .{ self.spawns, dir, dir }),
            .chans = spec,
            .respawn_wait_s = 5,
            .timeout_s = 0.05,
        };
        self.client = .{ .allocator = a, .io = std.testing.io };
        self.door = .{ .io = std.testing.io, .cfg = &self.cfg, .session = &self.session };
    }

    fn deinit(self: *SilentWorker) void {
        self.old_out.close();
        var buf: [mailbox.lsp1.LSP1_PATH_MAX]u8 = undefined;
        const dir = mailbox.sessionDir(&buf, self.cfg.session_name) catch return;
        std.Io.Dir.cwd().deleteTree(std.testing.io, dir) catch {};
    }

    fn request(self: *SilentWorker, a: std.mem.Allocator, streamed: bool) !void {
        return self.requestPrompt(a, streamed, &.{ 1, 2, 3 });
    }

    /// `ids` is the prompt. One longer than the input channel holds makes the first
    /// produce fail with RecordTooBig before it waits, with no worker involved.
    fn requestPrompt(self: *SilentWorker, a: std.mem.Allocator, streamed: bool, ids: []const u32) !void {
        var sink = TextSink{ .alloc = a, .io = std.testing.io, .client = &self.client, .cfg = &self.cfg, .id = 1, .stops = &.{}, .streamed = streamed };
        _ = try driveWithRecovery(&self.door, a, std.testing.io, &self.cfg, ids, 4, &sink, null, null, null, false);
    }

    fn spawnCount(self: *SilentWorker, a: std.mem.Allocator) !usize {
        const text = std.Io.Dir.cwd().readFileAlloc(std.testing.io, self.spawns, a, .limited(4096)) catch |e|
            return if (e == error.FileNotFound) 0 else e;
        return std.mem.count(u8, text, "\n");
    }
};

test "a reply that lands after a streamed request failed never reaches the next request" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: SilentWorker = undefined;
    try w.init(a);
    defer w.deinit();
    // The client already has stream bytes, so the request cannot be re-run.
    if (w.request(a, true)) |_| return error.TestUnexpectedResult else |_| {}
    // The first worker finishes its round late and answers on the channel it was given.
    _ = try w.old_out.produce(std.mem.asBytes(&@as(u32, 7)), .{ 1, 1, 1 }, 0, false);
    // The next request must read a reply channel that reply cannot reach.
    try std.testing.expectError(error.Timeout, w.session.stage_out.wait(0.02));
    try std.testing.expectEqual(1, try w.spawnCount(a));
}

/// A connected socket pair: the door's end and the client's.
fn clientPair() ![2]std.c.fd_t {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var fds: [2]std.c.fd_t = undefined;
    if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds) != 0) return error.SocketPair;
    return fds;
}

test "a client is gone once it closed its end, not while it waits or sends" {
    if (builtin.os.tag == .windows) return;
    const fds = try clientPair();
    defer _ = std.c.close(fds[0]);
    try std.testing.expect(!peerGone(fds[0]));
    // A keep-alive client may already have sent its next request.
    try std.testing.expectEqual(@as(isize, 3), std.c.write(fds[1], "GET", 3));
    try std.testing.expect(!peerGone(fds[0]));
    var got: [3]u8 = undefined;
    try std.testing.expectEqual(@as(isize, 3), std.c.read(fds[0], &got, 3));
    _ = std.c.close(fds[1]);
    try std.testing.expect(peerGone(fds[0]));
}

test "a client that hung up is not decoded for, and the worker is not restarted" {
    if (builtin.os.tag == .windows) return;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: SilentWorker = undefined;
    try w.init(a);
    defer w.deinit();
    // The client gave up while its request waited behind another one.
    const fds = try clientPair();
    defer _ = std.c.close(fds[0]);
    _ = std.c.close(fds[1]);
    var sink = TextSink{ .alloc = a, .io = std.testing.io, .client = &w.client, .cfg = &w.cfg, .id = 1, .stops = &.{}, .peer = fds[0] };
    try std.testing.expectError(error.ClientGone, driveWithRecovery(&w.door, a, std.testing.io, &w.cfg, &.{ 1, 2, 3 }, 4, &sink, null, null, null, false));
    // No record went to the worker, so there is no round in flight and nothing to restart.
    try std.testing.expectEqual(0, try w.spawnCount(a));
    try std.testing.expectError(error.Timeout, w.session.drv_in.wait(0.02));
}

test "a root seed tells the worker how long the whole prompt is" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: SilentWorker = undefined;
    try w.init(a);
    defer w.deinit();
    // No restart: the reset must still be in the channel when the request gives up.
    w.cfg.worker_cmd = null;
    var sink = TextSink{ .alloc = a, .io = std.testing.io, .client = &w.client, .cfg = &w.cfg, .id = 1, .stops = &.{} };
    const root = RootReq{ .n = 2, .digest = rootDigest(&.{ 1, 2 }), .epoch = 0, .owner = rootOwner("s") };
    if (driveWithRecovery(&w.door, a, std.testing.io, &w.cfg, &.{ 1, 2, 3 }, 4, &sink, root, null, null, false)) |_| return error.TestUnexpectedResult else |_| {}
    try w.session.drv_in.wait(0.02);
    const rec = w.session.drv_in.peek();
    try std.testing.expect(rec.flags & mailbox.FLAG_RESET != 0);
    try std.testing.expectEqual([3]u32{ 1, 2, 0 }, rec.shape);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&[_]u32{ 0xFFFFFFFF, 3 }), rec.payload[0..8]);
}

test "a buffered request that runs out of time is answered 504 once, not re-run" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: SilentWorker = undefined;
    try w.init(a);
    defer w.deinit();
    const failed = if (w.request(a, false)) |_| return error.TestUnexpectedResult else |e| e;
    try std.testing.expect(failed == error.Timeout or failed == error.Deadline);
    // One restart drops the round still in flight; re-running it would only time out again.
    try std.testing.expectEqual(1, try w.spawnCount(a));
}

/// Reads its prompt for longer than the request's limit without a report, then answers it.
fn answerLate(in_ch: *mailbox.Channel, out_ch: *mailbox.Channel) void {
    while (true) {
        in_ch.wait(2) catch return;
        const reset = in_ch.peek().flags & mailbox.FLAG_RESET != 0;
        in_ch.ack();
        if (!reset) break;
    }
    sleepNs(900 * std.time.ns_per_ms);
    _ = out_ch.produce(std.mem.sliceAsBytes(&[_]u32{7}), .{ 1, 1, 0 }, 0, false) catch return;
}

fn reportFor(out_ch: *mailbox.Channel) void {
    for (0..100) |_| {
        out_ch.noteProgress();
        sleepNs(10 * std.time.ns_per_ms);
    }
}

test "a request outlasts its limit while any of its workers reports, and only then" {
    // The one that reports: the target, the separate drafter, the alternate target, nobody.
    for (0..4) |reporter| {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var w: SilentWorker = undefined;
        try w.init(a);
        defer w.deinit();
        w.cfg.timeout_s = 0.3;
        w.cfg.spec_k = 2;
        try mailbox.createChannelsSpec(a, w.cfg.session_name, "d2w:u32:1x64;w2d:u32:1x64;d2t:u32:1x64;t2d:u32:1x64");
        // The door's end of each channel, then the worker's, as a second process would map it.
        const names = [_][]const u8{ "drv2a", "b2drv", "d2w", "w2d", "d2t", "t2d" };
        var ours: [names.len]*mailbox.Channel = undefined;
        var theirs: [names.len]*mailbox.Channel = undefined;
        for (names, 0..) |name, i| {
            ours[i] = try mailbox.attachNamed(a, w.cfg.session_name, name, 1);
            theirs[i] = try mailbox.attachNamed(a, w.cfg.session_name, name, 1);
        }
        defer for (ours, theirs) |x, y| {
            x.close();
            y.close();
        };
        var drafter = driver.Drafter{ .inp = ours[2], .out = ours[3], .alloc = a };
        w.session.drafter = &drafter;
        w.session.alt_target = .{ .in_ch = ours[4], .out_ch = ours[5] };

        const target = try std.Thread.spawn(.{}, answerLate, .{ theirs[0], theirs[1] });
        defer target.join();
        const draft = try std.Thread.spawn(.{}, answerLate, .{ theirs[2], theirs[3] });
        defer draft.join();
        const reports: ?std.Thread = if (reporter < 3) try std.Thread.spawn(.{}, reportFor, .{theirs[2 * reporter + 1]}) else null;
        defer if (reports) |t| t.join();
        const limit = nowUs() + 300 * std.time.us_per_ms;
        const res = runPipelineHooked(a, &w.cfg, &w.session, &.{ 1, 2, 3 }, 1, null, null, limit, null, null, null, false);
        if (reporter < 3)
            try std.testing.expectEqualSlices(u32, &.{7}, (try res).tokens)
        else
            try std.testing.expectError(error.Timeout, res);
    }
}

test "a retry-exhausted failure leaves no round in flight for the next request" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: SilentWorker = undefined;
    try w.init(a);
    defer w.deinit();
    // A retryable failure that needs no worker: the input channel holds 64 tokens and the
    // prompt has one more, so the first produce fails before it ever waits. RecordTooBig
    // is not one of the errors that returns before the retry accounting.
    w.cfg.respawn_max = 0;
    const too_long: [65]u32 = @splat(1);
    const failed = if (w.requestPrompt(a, false, &too_long)) |_| return error.TestUnexpectedResult else |e| e;
    try std.testing.expectEqual(error.RecordTooBig, failed);
    // The first worker's own handle on the reply channel the door read when the error left.
    // It finishes its round late and answers on the channel it was given.
    _ = try w.old_out.produce(std.mem.asBytes(&@as(u32, 7)), .{ 1, 1, 1 }, 0, false);
    // The next request must read a reply channel that reply cannot reach.
    try std.testing.expectError(error.Timeout, w.session.stage_out.wait(0.02));
    // The cleanup restart spends no attempt: exactly one replacement.
    try std.testing.expectEqual(1, try w.spawnCount(a));
}

test "a retried reply still keeps its thinking out of the answer" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: SilentWorker = undefined;
    try w.init(a);
    defer w.deinit();
    w.cfg.respawn_max = 1;
    const too_long: [65]u32 = @splat(1); // as above: fails before a byte is sent, so the door retries
    for ([_]?bool{ true, false, null }) |thinking| {
        var sink = TextSink{ .alloc = a, .io = std.testing.io, .client = &w.client, .cfg = &w.cfg, .id = 1, .stops = &.{}, .is_chat = true, .reasoning = thinking };
        try std.testing.expectError(error.RecordTooBig, driveWithRecovery(&w.door, a, std.testing.io, &w.cfg, &too_long, 4, &sink, null, null, null, false));
        try std.testing.expectEqual(thinking, sink.reasoning);
    }
}

test "a final restart that fails leaves the session refused, not reading a dead worker's channel" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: SilentWorker = undefined;
    try w.init(a);
    defer w.deinit();
    // One retry, and the restart it depends on never becomes ready: the replacement's
    // command does not touch the ready file, so the wait for it times out.
    w.cfg.respawn_max = 1;
    w.cfg.respawn_wait_s = 0.2;
    var buf: [mailbox.lsp1.LSP1_PATH_MAX]u8 = undefined;
    const dir = try a.dupe(u8, try mailbox.sessionDir(&buf, w.cfg.session_name));
    w.cfg.worker_cmd = try std.fmt.allocPrint(a, "/bin/sh -c 'echo x >> {s}/spawns && exec sleep 3' --chan-in drv2a --ready-file {s}/ready", .{ dir, dir });
    const too_long: [65]u32 = @splat(1);
    const failed = if (w.requestPrompt(a, false, &too_long)) |_| return error.TestUnexpectedResult else |e| e;
    // The request fails because its last restart failed, not with the round's own error.
    try std.testing.expectEqual(error.WorkerNotReady, failed);
    // The cleanup restart cannot succeed either, so the session is marked disconnected:
    // the next request is refused instead of reading a channel a dead worker may write to.
    try std.testing.expect(w.session.disconnected.load(.acquire));
    const refused = if (w.requestPrompt(a, false, &.{ 1, 2, 3 })) |_| return error.TestUnexpectedResult else |e| e;
    try std.testing.expectEqual(error.NoHealthyEngine, refused);
}

test "Darwin worker matching excludes environment and sibling channels" {
    const data = "\x05\x00\x00\x00/bin/w\x00\x00w\x00--session\x00s 1\x00--chan-in\x00a\x00--chan-in\x00b\x00";
    const argv = darwinArgv(data).?;
    try std.testing.expect(matchesWorker(argv, "s 1", "a"));
    try std.testing.expect(!matchesWorker(argv, "s 1", "b"));
    try std.testing.expect(!matchesWorker(argv, "s", "a"));
    try std.testing.expect(darwinArgv(data[0..30]) == null);
    try std.testing.expect(darwinArgv(data[0..3]) == null);
}

test "Windows worker matching needs session and channel as whole tokens" {
    const worker = "\"C:\\tools\\splice-worker.exe\" --session alpha --chan-in req-0 --chan-out rsp-0";
    try std.testing.expect(matchesWorkerCmdline(worker, "alpha", "req-0"));
    try std.testing.expect(!matchesWorkerCmdline(worker, "alpha", "req-1")); // another channel
    try std.testing.expect(!matchesWorkerCmdline(worker, "beta", "req-0")); // another session
    // a supervisor on the same session carries no --chan-in: never matched
    try std.testing.expect(!matchesWorkerCmdline("\"C:\\door.exe\" --session alpha", "alpha", "req-0"));
    // --session=alpha and suffix-glued values are not the token
    try std.testing.expect(!matchesWorkerCmdline("w.exe --session=alpha --chan-in req-0", "alpha", "req-0"));
    try std.testing.expect(!matchesWorkerCmdline("w.exe --session alpha2 --chan-in req-0", "alpha", "req-0"));
    // quoted values still tokenize as one arg
    try std.testing.expect(matchesWorkerCmdline("w.exe --session \"alpha\" --chan-in \"req-0\"", "alpha", "req-0"));
}

test "Config respawn defaults" {
    const c = Config{};
    try std.testing.expectEqual(@as(usize, 2), c.respawn_max);
    try std.testing.expect(c.worker_cmd == null);
    try std.testing.expectEqual(@as(f64, 120), c.respawn_wait_s);
}

test "per-engine telemetry attributes rounds to the serving arm and tracks parity" {
    const cfg = Config{ .native_us_per_token = 100 };
    var input: Channel = undefined;
    var output: Channel = undefined;
    var session = Session{ .drv_in = &input, .stage_out = &output };
    var door = Door{ .io = std.testing.io, .cfg = &cfg, .session = &session };
    var st = driver.Stats{ .t_decode_s = 0.003 };
    st.arm_toks[0] = 10;
    st.arm_decode_us[0] = 500;
    st.arm_toks[1] = 40;
    st.arm_offered[1] = 80;
    st.arm_accepted[1] = 60;
    st.arm_decode_us[1] = 2500;
    st.last_arm = 1;
    st.arm_switches = 1;
    st.parity_probes = 4;
    st.parity_fails = 1;
    var toks = [_]u32{ 42, 43 };
    door.recordRequest(5, .{ .tokens = &toks, .stats = st }, 12_345);
    const e0 = &door.telem_engines[0];
    const e1 = &door.telem_engines[1];
    try std.testing.expectEqual(@as(u64, 10), e0.completion_toks);
    try std.testing.expectEqual(@as(u64, 500), e0.decode_us);
    try std.testing.expectEqual(@as(u64, 40), e1.completion_toks);
    try std.testing.expectEqual(@as(u64, 80), e1.offered);
    try std.testing.expectEqual(@as(u64, 60), e1.accepted);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), e1.acceptRate(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 16_000.0), e1.decodeTokS(), 1e-6);
    try std.testing.expectEqual(@as(u64, 4000), e1.native_equiv_us);
    // The request belongs to the arm that served its last round.
    try std.testing.expectEqual(@as(u64, 1), e1.requests);
    try std.testing.expectEqual(@as(u64, 5), e1.prompt_toks);
    try std.testing.expectEqual(@as(u8, 1), door.telem_active_arm);
    try std.testing.expectEqual(@as(u64, 1), door.telem_arm_switches);
    try std.testing.expectEqual(@as(u64, 4), door.telem_parity_probes);
    try std.testing.expectEqual(@as(u64, 1), door.telem_parity_fails);
    try std.testing.expectEqual(@as(usize, 1), door.lat_n);
}

test "single-arm managed requests populate primary per-engine telemetry matching top-level counters" {
    const cfg = Config{ .managed = true, .native_us_per_token = 100 };
    var input: Channel = undefined;
    var output: Channel = undefined;
    var session = Session{ .drv_in = &input, .stage_out = &output };
    var door = Door{ .io = std.testing.io, .cfg = &cfg, .session = &session };
    const st = driver.Stats{
        .t_decode_s = 0.5,
        .offered = 200,
        .accepted = 80,
    };
    var toks = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 };
    door.recordRequest(512, .{ .tokens = &toks, .stats = st }, 550_000);
    const e0 = &door.telem_engines[0];
    try std.testing.expectEqual(@as(u64, 1), e0.requests);
    try std.testing.expectEqual(@as(u64, 512), e0.prompt_toks);
    try std.testing.expectEqual(@as(u64, 10), e0.completion_toks);
    try std.testing.expectEqual(@as(u64, 200), e0.offered);
    try std.testing.expectEqual(@as(u64, 80), e0.accepted);
    try std.testing.expectEqual(@as(u64, 500_000), e0.decode_us);
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), e0.decodeTokS(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.4), e0.acceptRate(), 1e-6);
    try std.testing.expectEqual(@as(u64, 1000), e0.native_equiv_us);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const body = try statsJson(&door, arena.allocator());
    try std.testing.expect(std.mem.indexOf(u8, body, "\"role\":\"primary\",\"requests\":1,\"prompt_tokens\":512,\"completion_tokens\":10,\"decode_tok_s\":20.00,\"draft_offered\":200,\"draft_accepted\":80,\"accept_rate\":0.4000,\"acceptance_rate\":0.4000") != null);
}

test "stats answer while a generation holds the decode lock" {
    var ch: Channel = undefined;
    var session = Session{ .drv_in = &ch, .stage_out = &ch };
    var door = Door{ .io = std.testing.io, .cfg = &.{}, .session = &session };
    var toks = [_]u32{ 1, 2, 3 };
    door.recordRequest(8, .{ .tokens = &toks, .stats = .{} }, 1000);
    // A decode in flight holds mu for the whole generation, often minutes.
    door.mu.lockUncancelable(std.testing.io);
    const Probe = struct {
        answered: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This(), d: *Door) void {
            var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer arena.deinit();
            const body = statsJson(d, arena.allocator()) catch return;
            if (std.mem.indexOf(u8, body, "\"completion_tokens\":3") != null) self.answered.store(true, .release);
        }
    };
    var probe = Probe{};
    const t = try std.Thread.spawn(.{}, Probe.run, .{ &probe, &door });
    var waited: usize = 0;
    while (!probe.answered.load(.acquire) and waited < 200) : (waited += 1) sleepNs(10 * std.time.ns_per_ms);
    const answered = probe.answered.load(.acquire);
    door.mu.unlock(std.testing.io);
    t.join();
    try std.testing.expect(answered);
}

test "a request waiting for the decode lock is live to the controller before it decodes" {
    var ch: Channel = undefined;
    var mc = metacontroller.MetaController.init(std.testing.allocator, .{ .mode = .adaptive });
    defer mc.deinit();
    var session = Session{ .drv_in = &ch, .stage_out = &ch, .mc = &mc };
    var door = Door{ .io = std.testing.io, .cfg = &.{}, .session = &session };
    door.lockGeneration();
    try std.testing.expectEqual(@as(u32, 1), mc.live_requests.load(.monotonic));
    const Waiter = struct {
        fn run(d: *Door) void {
            d.lockGeneration();
            d.unlockGeneration();
        }
    };
    const t = try std.Thread.spawn(.{}, Waiter.run, .{&door});
    var waited: usize = 0;
    while (mc.live_requests.load(.monotonic) < 2 and waited < 200) : (waited += 1) sleepNs(10 * std.time.ns_per_ms);
    const live = mc.live_requests.load(.monotonic);
    door.unlockGeneration();
    t.join();
    try std.testing.expectEqual(@as(u32, 2), live);
    try std.testing.expectEqual(@as(u32, 0), mc.live_requests.load(.monotonic));
}

test "latency percentiles are nearest-rank over the rolling window" {
    const cfg = Config{};
    var input: Channel = undefined;
    var output: Channel = undefined;
    var session = Session{ .drv_in = &input, .stage_out = &output };
    var door = Door{ .io = std.testing.io, .cfg = &cfg, .session = &session };
    try std.testing.expectEqual(@as(f64, 0), door.latPercentileMs(0.5));
    for (1..101) |i| {
        door.recordRequest(1, .{ .tokens = &.{}, .stats = .{} }, @intCast(i * 1000));
    }
    try std.testing.expectEqual(@as(usize, 100), door.lat_n);
    try std.testing.expectApproxEqAbs(@as(f64, 50.0), door.latPercentileMs(0.5), 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 95.0), door.latPercentileMs(0.95), 0.01);
}

test "latency window wraps at LAT_WIN and drops the oldest samples" {
    const cfg = Config{};
    var input: Channel = undefined;
    var output: Channel = undefined;
    var session = Session{ .drv_in = &input, .stage_out = &output };
    var door = Door{ .io = std.testing.io, .cfg = &cfg, .session = &session };
    for (0..LAT_WIN) |i| door.recordRequest(1, .{ .tokens = &.{}, .stats = .{} }, @intCast((i + 1) * 1000));
    door.recordRequest(1, .{ .tokens = &.{}, .stats = .{} }, 999_000);
    try std.testing.expectEqual(@as(usize, LAT_WIN), door.lat_n);
    try std.testing.expectEqual(@as(usize, 1), door.lat_head);
    try std.testing.expectEqual(@as(u64, 999_000), door.lat_win[0]);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), door.latPercentileMs(0), 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 999.0), door.latPercentileMs(1.0), 0.01);
}

fn chatReq(alloc: std.mem.Allocator, body: []const u8) !ChatReq {
    return std.json.parseFromSliceLeaky(ChatReq, alloc, body, .{ .ignore_unknown_fields = true });
}

test "a chat request parses in the shapes OpenAI clients send" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // content parts, a null-content assistant tool turn and a tool result were each 400 "bad json"
    const req = try chatReq(alloc,
        \\{"model":"m","max_completion_tokens":7,"max_tokens":null,"messages":[
        \\ {"role":"user","content":[{"type":"text","text":"weather?"}]},
        \\ {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"w","arguments":"{}"}}]},
        \\ {"role":"tool","tool_call_id":"c1","content":"18 C"}],
        \\ "tools":[{"type":"function","function":{"name":"w","parameters":{}}}]}
    );
    try std.testing.expectEqual(@as(?usize, 7), req.max_completion_tokens);
    try std.testing.expectEqual(@as(?usize, null), req.max_tokens);
    try std.testing.expect(offersTools(req));

    // the template service receives the turns and the tools as sent
    const sent = try std.json.parseFromSliceLeaky(std.json.Value, alloc, try templatePayload(alloc, req, null), .{});
    const turns = sent.object.get("messages").?.array.items;
    try std.testing.expectEqual(3, turns.len);
    try std.testing.expectEqualStrings("weather?", turns[0].object.get("content").?.array.items[0].object.get("text").?.string);
    try std.testing.expect(turns[1].object.get("content").? == .null);
    try std.testing.expectEqualStrings("c1", turns[1].object.get("tool_calls").?.array.items[0].object.get("id").?.string);
    try std.testing.expectEqualStrings("c1", turns[2].object.get("tool_call_id").?.string);
    try std.testing.expectEqualStrings("w", sent.object.get("tools").?.array.items[0].object.get("function").?.object.get("name").?.string);
    try std.testing.expect(sent.object.get("content") == null);

    // the reply to parse rides the same body
    const parse = try std.json.parseFromSliceLeaky(std.json.Value, alloc, try templatePayload(alloc, req, "<tool_call>"), .{});
    try std.testing.expectEqualStrings("<tool_call>", parse.object.get("content").?.string);
}

test "tools are offered only when there are some and tool_choice allows them" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const tool = "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"w\"}}]";
    try std.testing.expect(offersTools(try chatReq(alloc, "{" ++ tool ++ "}")));
    try std.testing.expect(offersTools(try chatReq(alloc, "{" ++ tool ++ ",\"tool_choice\":\"auto\"}")));
    try std.testing.expect(!offersTools(try chatReq(alloc, "{" ++ tool ++ ",\"tool_choice\":\"none\"}")));
    try std.testing.expect(!offersTools(try chatReq(alloc, "{\"tools\":[]}")));
    try std.testing.expect(!offersTools(try chatReq(alloc, "{\"messages\":[]}")));
}

test "a prompt is admitted only with room to generate, and never past the context" {
    // 20,000 tokens into an 8192 context used to kill and reload the worker twice, then answer 500
    try std.testing.expectEqual(@as(?usize, null), admit(20000, 256, 8192));
    try std.testing.expectEqual(@as(?usize, null), admit(8192, 256, 8192));
    try std.testing.expectEqual(@as(?usize, 1), admit(8191, 256, 8192));
    try std.testing.expectEqual(@as(?usize, 192), admit(8000, 256, 8192));
    try std.testing.expectEqual(@as(?usize, 256), admit(31, 256, 8192));

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    // No max_tokens is OpenAI's and llama-server's "until the model stops or the context is full";
    // the door used to cut every such reply at 256 tokens with finish_reason "length".
    try std.testing.expectEqual(@as(?usize, 504), admit(8, asked(try chatReq(arena.allocator(), "{\"prompt\":\"hi\"}")), 512));
    try std.testing.expectEqual(@as(?usize, 40), admit(8, asked(try chatReq(arena.allocator(), "{\"max_tokens\":40}")), 512));
    try std.testing.expectEqual(@as(?usize, 7), admit(8, asked(try chatReq(arena.allocator(), "{\"max_tokens\":40,\"max_completion_tokens\":7}")), 512));

    const said = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), try contextError(arena.allocator(), 20000, 8192), .{});
    const err = said.object.get("error").?.object;
    try std.testing.expectEqualStrings("context_length_exceeded", err.get("code").?.string);
    try std.testing.expect(std.mem.indexOf(u8, err.get("message").?.string, "20000") != null);
    try std.testing.expect(std.mem.indexOf(u8, err.get("message").?.string, "8192") != null);
}

test "a complete reply with tool calls finishes as tool_calls" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const call = try std.json.parseFromSliceLeaky(std.json.Value, alloc,
        \\{"role":"assistant","content":"","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"w","arguments":"{}"}}]}
    , .{});
    const plain = try std.json.parseFromSliceLeaky(std.json.Value, alloc, "{\"role\":\"assistant\",\"content\":\"hi\"}", .{});
    try std.testing.expectEqualStrings("tool_calls", finishReason("stop", call));
    try std.testing.expectEqualStrings("length", finishReason("length", call)); // cut off: the call may be partial
    try std.testing.expectEqualStrings("stop", finishReason("stop", plain));
    try std.testing.expectEqualStrings("stop", finishReason("stop", null));
}

test "parse-chat is found beside apply-template, and nowhere else" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectEqualStrings("http://127.0.0.1:9/parse-chat", parseChatUrl(arena.allocator(), "http://127.0.0.1:9/apply-template").?);
    try std.testing.expect(parseChatUrl(arena.allocator(), "http://127.0.0.1:9/template") == null);
}

test "without a template service only plain-text turns make a prompt" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const plain = try chatReq(alloc, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    try std.testing.expectEqualStrings("user: hi\nassistant:", try naivePrompt(alloc, plain.messages.?.array.items));
    const parts = try chatReq(alloc, "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"}]}]}");
    try std.testing.expectError(error.BadPrompt, naivePrompt(alloc, parts.messages.?.array.items));
}

test "a held sink keeps its text for one parsed frame" {
    const alloc = std.testing.allocator;
    var out = std.Io.Writer.Allocating.init(alloc);
    defer out.deinit();
    var bw: std.http.BodyWriter = undefined;
    var sink = TextSink{ .alloc = alloc, .io = std.testing.io, .client = undefined, .cfg = &.{}, .stops = &.{}, .id = 1, .is_chat = true, .bw = &bw, .hold = true };
    defer sink.text.deinit(alloc);
    for ([_][]const u8{ "<tool_call>", "{}", "</tool_call>" }, 0..) |piece, i| {
        try std.testing.expect(try TextSink.emit(&sink, @intCast(i), piece));
    }
    try sink.finish();
    // nothing went to the stream, and nothing was dropped: a failed attempt is still retryable
    try std.testing.expect(!sink.streamed);
    try std.testing.expectEqualStrings("<tool_call>{}</tool_call>", sink.text.items);
    try std.testing.expectEqual(@as(usize, 0), sink.sent);
}

test "failed job assignment aborts respawn and kills the spawned worker" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const MockJob = struct {
        allow: bool,
        seen_id: ?std.process.Child.Id = null,
        pub fn assign(self: *@This(), id: std.process.Child.Id) bool {
            self.seen_id = id;
            return self.allow;
        }
    };

    var rejecting = MockJob{ .allow = false };
    try std.testing.expectError(
        error.JobAssign,
        spawnManagedWorker(std.testing.io, &.{ "/bin/sleep", "30" }, null, 1, &rejecting, true),
    );
    const dead_pid = rejecting.seen_id orelse return error.TestUnexpectedResult;
    // errdefer child.kill(io) must have terminated and reaped the child.
    try std.testing.expectEqual(@as(c_int, -1), std.c.kill(dead_pid, @fromBackingInt(@intCast(0))));

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ready = try std.fmt.allocPrintSentinel(a, "/tmp/door-job-assign-{d}-{d}.ready", .{ os.getpid(), nowUs() }, 0);
    defer os.unlink(ready);
    var accepting = MockJob{ .allow = true };
    var child = try spawnManagedWorker(
        std.testing.io,
        &.{ "/bin/sh", "-c", "touch \"$1\"; exec sleep 30", "_", ready },
        ready,
        5,
        &accepting,
        true,
    );
    defer child.kill(std.testing.io);
    try std.testing.expect(accepting.seen_id != null);
    try std.testing.expectEqual(accepting.seen_id, child.id);
}

test "ignore_eos defaults false and parses true on ChatReq" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const def_req = try chatReq(alloc, "{\"prompt\":\"hi\",\"max_tokens\":8}");
    try std.testing.expect(!def_req.ignore_eos);
    const ign_req = try chatReq(alloc, "{\"prompt\":\"hi\",\"max_tokens\":8,\"ignore_eos\":true}");
    try std.testing.expect(ign_req.ignore_eos);
}
