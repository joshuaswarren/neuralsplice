//! Multi-engine passthrough door: the native replacement for the Python
//! splice_server's serving hot path.
//!
//! Reads the same route.json the Python door renders (engines keyed by
//! name, each with url + model), then serves the stock OpenAI surface:
//!
//!   GET  /health              liveness
//!   GET  /v1/splice/ready     readiness for the watchdog (config only)
//!   GET  /v1/splice/engines   live probe of each served engine, for splice doctor
//!   GET  /v1/models           every engine's served model id
//!   POST /v1/chat/completions served-model routing -> the engine's native
//!                             chat endpoint, body forwarded wholesale
//!                             (tools / tool_choice / response_format
//!                             survive; --jinja templating happens at the
//!                             engine); stream:true relays the engine's
//!                             SSE per-frame with text/event-stream
//!   POST /v1/completions      same routing, raw prompt
//!
//! Every request logs one line to stdout: ts, method, path, model,
//! engine, status, wall_us, plus zero-overhead paired-workload telemetry
//! (ttft_us, completion tokens, chunks, decode tok/s, mechanism hit rate;
//! -1/0.0 sentinels when the upstream reports nothing). `--telemetry <path>`
//! additionally appends the same record as JSONL for fleet ingestion.
//!
//! Routing contract (mirrors the Python door contract): a model field
//! naming a served model id pins the one engine that serves it; an
//! unknown model is a 404, never a silent AUTO fall-back. Streaming and
//! buffered paths share one engine selection, so a retry sees the same
//! route.

const std = @import("std");
const builtin = @import("builtin");
const os = @import("os_compat.zig");
const listen = @import("listen.zig");
const cxl = @import("oecp_shm_bridge.zig");
const sched = @import("door_scheduler.zig");
const MlxAdmission = @import("mlx_admission.zig");

const Engine = struct {
    name: []const u8,
    url: []const u8, // base url, trailing slash trimmed (the /v1 strip
    // lives in chatUrl/completionsUrl at URL build time)
    model: []const u8,
    /// Optional engine family from route.json (e.g. "omarchy-mlx", "mlx-lm").
    family: []const u8 = "",
    /// Optional extra caller-facing ids that route to this engine
    /// (route.json "aliases": [...]); the wire model stays `model`.
    aliases: []const []const u8 = &.{},
    /// Optional route.json "replicas": names of other engines serving the
    /// SAME canonical model id, declared interchangeable with this one.
    /// Consulted ONLY for models whose route resolves to a pool with
    /// prefix-hash affinity configured; pinned routing, aliases and every
    /// unpooled path ignore it entirely.
    replicas: []const []const u8 = &.{},
    /// Interchangeable pool resolved after loadEngines by
    /// resolveAffinityPools: this engine plus its same-model `replicas`,
    /// deduped and sorted by name so every member of a declared set
    /// computes the same pool and therefore the same affinity pick.
    /// Empty or one-entry pools leave the engine pinned-only.
    pool: []*const Engine = &.{},
    /// Optional route.json "default_body_fields": keys injected into the
    /// forwarded JSON body when the caller did not supply them (caller wins).
    default_body_fields: ?std.json.ObjectMap = null,
    /// Optional route.json "authorization": the credential the door sends when
    /// it probes the engine itself (/v1/models in /v1/splice/engines). Relayed
    /// requests still use the caller's per-request Authorization header.
    authorization: ?[]const u8 = null,
    /// Per-engine admission controller (priority queue + token budget +
    /// single-flight prefix warmup + adaptive overload clamp).
    scheduler: ?*sched.EngineScheduler = null,
    mlx_admission: ?*MlxAdmission = null,
};

pub const Engines = struct {
    list: []Engine,

    pub fn find_by_model(self: *const Engines, model: []const u8) ?*const Engine {
        // empty matches nothing (router.py's unknown-model 404 contract);
        // ambiguous names route to the first (authors keep model ids unique)
        if (model.len == 0) return null;
        for (self.list) |*e| {
            if (std.mem.eql(u8, e.model, model)) return e;
            for (e.aliases) |a| {
                if (std.mem.eql(u8, a, model)) return e;
            }
        }
        return null;
    }

    pub fn find_by_name(self: *const Engines, name: []const u8) ?*const Engine {
        for (self.list) |*e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }
};

/// Parse the Python door's route.json: {"engines": {"<name>": {"url": ...,
/// "model": ..., "aliases": [...], "default_body_fields": {...},
/// "authorization": "...", ...}, ...}.
/// Unknown keys are ignored; engines without an
/// http(s) url are skipped (in-process engines have no HTTP surface).
/// `alloc` must be an arena: the returned Engines borrows the parse's
/// allocations and the caller frees everything with the arena.
pub fn loadEngines(alloc: std.mem.Allocator, route_json: []const u8) !Engines {
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, alloc, route_json, .{
        .max_value_len = route_json.len,
    });
    const root = switch (parsed) {
        .object => |o| o,
        else => return error.BadRoute,
    };
    const engines_val = root.get("engines") orelse return error.BadRoute;
    const engines_obj = switch (engines_val) {
        .object => |o| o,
        else => return error.BadRoute,
    };
    var list = std.ArrayList(Engine).empty;
    var admission_by_url: std.StringHashMapUnmanaged(*MlxAdmission) = .empty;
    var it = engines_obj.iterator();
    while (it.next()) |entry| {
        const ep = entry.value_ptr.*;
        if (ep != .object) continue;
        const url_val = ep.object.get("url") orelse continue;
        if (url_val != .string) continue;
        const url = url_val.string;
        if (!std.mem.startsWith(u8, url, "http://") and !std.mem.startsWith(u8, url, "https://")) continue;
        var model: []const u8 = "";
        if (ep.object.get("model")) |mv| {
            if (mv == .string) model = mv.string;
        }
        var aliases: []const []const u8 = &.{};
        if (ep.object.get("aliases")) |av| {
            if (av == .array) {
                var al = std.ArrayList([]const u8).empty;
                for (av.array.items) |item| {
                    if (item == .string) try al.append(alloc, try alloc.dupe(u8, item.string));
                }
                aliases = try al.toOwnedSlice(alloc);
            }
        }
        var replicas: []const []const u8 = &.{};
        if (ep.object.get("replicas")) |rv| {
            if (rv == .array) {
                var rl = std.ArrayList([]const u8).empty;
                for (rv.array.items) |item| {
                    if (item == .string and item.string.len > 0) try rl.append(alloc, try alloc.dupe(u8, item.string));
                }
                replicas = try rl.toOwnedSlice(alloc);
            }
        }
        var defaults: ?std.json.ObjectMap = null;
        if (ep.object.get("default_body_fields")) |dv| {
            if (dv == .object) defaults = dv.object;
        }
        var authorization: ?[]const u8 = null;
        if (ep.object.get("authorization")) |av| {
            if (av == .string) authorization = try alloc.dupe(u8, av.string);
        }
        var family: []const u8 = "";
        if (ep.object.get("family")) |fv| {
            if (fv == .string) family = try alloc.dupe(u8, fv.string);
        }
        var sched_cfg = sched.SchedulerConfig{};
        if (std.ascii.eqlIgnoreCase(family, "omarchy-mlx") or std.ascii.eqlIgnoreCase(family, "mlx-lm")) {
            sched_cfg.max_inflight = 4;
        }
        if (ep.object.get("max_inflight")) |v| {
            if (v == .integer and v.integer >= 0) sched_cfg.max_inflight = @intCast(@min(v.integer, std.math.maxInt(u32)));
        }
        if (ep.object.get("max_inflight_tokens")) |v| {
            if (v == .integer and v.integer >= 0) sched_cfg.max_inflight_tokens = @intCast(v.integer);
        }
        if (ep.object.get("max_prefill")) |v| {
            if (v == .integer and v.integer >= 0) sched_cfg.max_prefill = @intCast(@min(v.integer, std.math.maxInt(u32)));
        }
        if (ep.object.get("prefix_warmup")) |v| {
            switch (v) {
                .bool => |b| sched_cfg.prefix_warmup = if (b) .prefill else .off,
                .string => |s| {
                    if (sched.parseWarmupMode(s)) |m| sched_cfg.prefix_warmup = m;
                },
                else => {},
            }
        }
        const explicit_scheduler_config = ep.object.get("max_inflight") != null or
            ep.object.get("max_inflight_tokens") != null or
            ep.object.get("max_prefill") != null or
            ep.object.get("prefix_warmup") != null;
        const trimmed_url = try alloc.dupe(u8, std.mem.trimEnd(u8, url, "/"));
        const declared_mlx = std.mem.eql(u8, family, "omarchy-mlx") or
            std.mem.eql(u8, entry.key_ptr.*, "omarchy-mlx");
        const admission_option = ep.object.get("mlx_lm_admission") orelse .null;
        const admission = if (admission_option == .bool) admission_option.bool else declared_mlx;
        // An explicit mlx_lm_admission=false restores the legacy unmanaged
        // path: no slot permit, no retrying scheduler, and no token budget.
        // Explicit scheduler keys still opt back in independently.
        const scheduler: ?*sched.EngineScheduler = if (admission_option == .bool and
            !admission_option.bool and !explicit_scheduler_config)
            null
        else blk: {
            const engine_scheduler = try alloc.create(sched.EngineScheduler);
            engine_scheduler.* = sched.EngineScheduler.init(sched_cfg);
            break :blk engine_scheduler;
        };
        const mlx_admission: ?*MlxAdmission = if (admission) blk: {
            const backend_url = if (std.mem.endsWith(u8, trimmed_url, "/v1")) trimmed_url[0 .. trimmed_url.len - 3] else trimmed_url;
            const found = try admission_by_url.getOrPut(alloc, backend_url);
            if (!found.found_existing) {
                found.value_ptr.* = try alloc.create(MlxAdmission);
                found.value_ptr.*.* = .{};
            }
            break :blk found.value_ptr.*;
        } else null;
        try list.append(alloc, .{
            .name = try alloc.dupe(u8, entry.key_ptr.*),
            .url = trimmed_url,
            .model = try alloc.dupe(u8, model),
            .family = family,
            .aliases = aliases,
            .replicas = replicas,
            .default_body_fields = defaults,
            .authorization = authorization,
            .scheduler = scheduler,
            .mlx_admission = mlx_admission,
        });
    }
    return .{ .list = try list.toOwnedSlice(alloc) };
}

/// An engine's /v1 endpoint: base + /v1/<tail>. The pool and engine
/// convention is a bare base, so strip a redundant suffix.
fn v1Url(alloc: std.mem.Allocator, base: []const u8, tail: []const u8) ![]const u8 {
    const trimmed = std.mem.trimEnd(u8, base, "/");
    const stripped = if (std.mem.endsWith(u8, trimmed, "/v1"))
        trimmed[0 .. trimmed.len - 3]
    else
        trimmed;
    return std.mem.concat(alloc, u8, &.{ stripped, "/v1/", tail });
}

pub fn chatUrl(alloc: std.mem.Allocator, base: []const u8) ![]const u8 {
    return v1Url(alloc, base, "chat/completions");
}

pub fn completionsUrl(alloc: std.mem.Allocator, base: []const u8) ![]const u8 {
    return v1Url(alloc, base, "completions");
}

test "loadEngines reads the python route.json shape" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const json = "{\"plan\": \"plan.json\", \"ledger\": \"ledger\", " ++
        "\"engines\": {\"spark\": {\"url\": \"http://127.0.0.1:8090\", \"model\": \"swift-g32\", \"slot_dir\": \"/x\"}, " ++
        "\"core\": {\"url\": \"http://127.0.0.1:8091/v1/\", \"model\": \"qwen3.8-27b-64k\"}, " ++
        "\"local\": {\"url\": \"/models/weights.gguf\", \"model\": \"in-process\"}, " ++
        "\"nourl\": {\"model\": \"x\"}}}";

    const engines = try loadEngines(alloc, json);
    try std.testing.expectEqual(@as(usize, 2), engines.list.len);
    const spark = engines.find_by_model("swift-g32").?;
    try std.testing.expectEqualStrings("spark", spark.name);
    try std.testing.expectEqualStrings("http://127.0.0.1:8090", spark.url);
    const core = engines.find_by_name("core").?;
    try std.testing.expectEqualStrings("http://127.0.0.1:8091/v1", core.url); // trailing slash trimmed, /v1 stripped at URL build
    try std.testing.expect(engines.find_by_model("in-process") == null);
    try std.testing.expect(engines.find_by_model("nobody") == null);
}

test "chatUrl strips a /v1 suffix and never doubles it" {
    const alloc = std.testing.allocator;
    const a = try chatUrl(alloc, "http://127.0.0.1:8090");
    defer alloc.free(a);
    try std.testing.expectEqualStrings("http://127.0.0.1:8090/v1/chat/completions", a);
    const b = try chatUrl(alloc, "http://127.0.0.1:8091/v1/");
    defer alloc.free(b);
    try std.testing.expectEqualStrings("http://127.0.0.1:8091/v1/chat/completions", b);
}

test "find_by_model empty string matches nothing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const engines = try loadEngines(alloc, "{\"engines\": {\"spark\": {\"url\": \"http://127.0.0.1:8090\", \"model\": \"\"}}}");
    try std.testing.expect(engines.find_by_model("") == null);
}

test "aliases route to the engine while wire_model stays the backend id" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const engines = try loadEngines(alloc, "{\"engines\": {\"dh\": {\"url\": \"http://127.0.0.1:8090\", \"model\": \"swift-g32\"," ++
        " \"aliases\": [\"darkhorse/assistant\", \"dh-alt\"]}}}");
    const r = try resolveRoute(alloc, &engines, "darkhorse/assistant", true);
    try std.testing.expectEqualStrings("dh", r.engine_name);
    try std.testing.expectEqualStrings("swift-g32", r.wire_model);
    const r2 = try resolveRoute(alloc, &engines, "dh-alt", true);
    try std.testing.expectEqualStrings("dh", r2.engine_name);
    try std.testing.expectError(RouteError.UnknownModel, resolveRoute(alloc, &engines, "darkhorse/other", true));
}

test "loadEngines parses default_body_fields into the engine" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const engines = try loadEngines(alloc, "{\"engines\": {\"dh\": {\"url\": \"http://x\", \"model\": \"m\"," ++
        " \"default_body_fields\": {\"enable_thinking\": false, \"temperature\": 0.1}}," ++
        " \"plain\": {\"url\": \"http://y\", \"model\": \"n\"}}}");
    const dh = engines.find_by_model("m").?;
    const defaults = dh.default_body_fields.?;
    try std.testing.expectEqual(@as(usize, 2), defaults.count());
    try std.testing.expect(defaults.get("enable_thinking").?.bool == false);
    try std.testing.expect(engines.find_by_model("n").?.default_body_fields == null);
}

test "completionsUrl same convention" {
    const alloc = std.testing.allocator;
    const a = try completionsUrl(alloc, "http://127.0.0.1:8090/v1");
    defer alloc.free(a);
    try std.testing.expectEqualStrings("http://127.0.0.1:8090/v1/completions", a);
}

// ---------------------------------------------------------------- serve ----
// The multi-engine passthrough loop. One arena per connection; the access
// log prints one line per request (the gap the dogfood cutover found).

const AccessLine = struct {
    ts_us: i128,
    method: []const u8,
    path: []const u8,
    model: []const u8,
    engine: []const u8,
    status: u16,
    wall_us: i128,
    /// Paired workload telemetry (zero-overhead: one tail scan of an
    /// already-buffered reply, no extra upstream call). -1 = not measured.
    ttft_us: i128 = -1, // first upstream head (buffered) or first SSE frame
    completion_toks: i64 = -1, // usage.completion_tokens / timings.predicted_n
    chunks: i64 = 0, // SSE data frames forwarded (approx. tokens)
    decode_tok_s: f64 = 0, // upstream predicted_per_second, else toks/decode_s
    hit_rate: f64 = -1, // upstream draft_accepted/draft_n or hit_rate field
};

/// Finds `"key"` and parses the numeric value after the colon. O(n) over an
/// already-held reply body — no allocation, no JSON DOM.
fn scanJsonInt(body: []const u8, key: []const u8) ?i64 {
    var pat: [72]u8 = undefined;
    if (key.len + 2 > pat.len) return null;
    pat[0] = '"';
    @memcpy(pat[1 .. key.len + 1], key);
    pat[key.len + 1] = '"';
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, body, at, pat[0 .. key.len + 2])) |hit| {
        var i = hit + key.len + 2;
        while (i < body.len and (body[i] == ':' or body[i] == ' ' or body[i] == '\t' or body[i] == '\n' or body[i] == '\r')) i += 1;
        if (i >= body.len) return null;
        var j = i;
        if (body[j] == '-' or body[j] == '+') j += 1;
        const s = j;
        while (j < body.len and body[j] >= '0' and body[j] <= '9') j += 1;
        if (j == s) {
            at = hit + 1;
            continue; // a string/object value or a same-prefix key - keep looking
        }
        return std.fmt.parseInt(i64, body[i..j], 10) catch null;
    }
    return null;
}

fn scanJsonFloat(body: []const u8, key: []const u8) ?f64 {
    var pat: [72]u8 = undefined;
    if (key.len + 2 > pat.len) return null;
    pat[0] = '"';
    @memcpy(pat[1 .. key.len + 1], key);
    pat[key.len + 1] = '"';
    const at = std.mem.indexOf(u8, body, pat[0 .. key.len + 2]) orelse return null;
    var i = at + key.len + 2;
    while (i < body.len and (body[i] == ':' or body[i] == ' ' or body[i] == '\t' or body[i] == '\n' or body[i] == '\r')) i += 1;
    var j = i;
    while (j < body.len and (std.ascii.isDigit(body[j]) or body[j] == '-' or body[j] == '+' or body[j] == '.' or body[j] == 'e' or body[j] == 'E')) j += 1;
    if (j == i) return null;
    return std.fmt.parseFloat(f64, body[i..j]) catch null;
}

/// Mechanism hit rate from whatever the upstream reports: an explicit
/// hit_rate field, or llama.cpp speculative timings draft_accepted/draft_n.
fn upstreamHitRate(body: []const u8) f64 {
    if (scanJsonFloat(body, "hit_rate")) |h| return h;
    const accepted = scanJsonInt(body, "draft_accepted") orelse return -1;
    const offered = scanJsonInt(body, "draft_n") orelse return -1;
    if (offered <= 0) return -1;
    return @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(offered));
}

fn writeJson(req: *std.http.Server.Request, status: std.http.Status, body: []const u8) !void {
    try req.respond(body, .{ .status = status, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
}

fn nowUs() i128 {
    return os.nowUs();
}

fn realUs() i128 {
    return os.realUs();
}

const w32 = os.w32;

var log_mutex: std.Io.Mutex = .init;
var telem_mutex: std.Io.Mutex = .init;

fn printAccess(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, telem_fd: ?std.posix.fd_t, line: AccessLine) void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const text = accessLineBody(arena.allocator(), line) catch return;
    log_mutex.lock(io) catch return;
    defer log_mutex.unlock(io);
    out.print("{s}\n", .{text}) catch {};
    out.flush() catch {};
    if (telem_fd) |fd| {
        const json = accessLineJson(arena.allocator(), line) catch return;
        telem_mutex.lock(io) catch return;
        defer telem_mutex.unlock(io);
        var nl: [1]u8 = .{'\n'};
        if (builtin.os.tag == .windows) {
            // fd is a file HANDLE opened FILE_APPEND_DATA: WriteFile appends
            // at EOF. Write the whole json+newline, looping on partial
            // writes and checking BOOL and written count (no truncation
            // cap: a telemetry file is never silently short).
            var line_buf = arena.allocator().alloc(u8, json.len + nl.len) catch return;
            @memcpy(line_buf[0..json.len], json);
            line_buf[json.len] = nl[0];
            var off: usize = 0;
            while (off < line_buf.len) {
                var written: w32.DWORD = 0;
                if (w32.WriteFile(fd, line_buf.ptr + off, @intCast(line_buf.len - off), &written, null) == 0 or written == 0) return;
                off += written;
            }
        } else {
            var bufs = [_]std.posix.iovec_const{
                .{ .base = json.ptr, .len = json.len },
                .{ .base = &nl, .len = 1 },
            };
            if (builtin.os.tag == .linux) {
                _ = std.os.linux.writev(fd, @ptrCast(&bufs), bufs.len);
            } else {
                _ = std.c.writev(fd, @ptrCast(&bufs), @intCast(bufs.len));
            }
        }
    }
}

pub const ServeConfig = struct {
    route_json_path: []const u8,
    listen: []const u8 = "127.0.0.1",
    port: u16 = 18092,
    /// Optional JSONL file (O_APPEND, one object per request): the paired
    /// workload telemetry needed for fleet capacity
    /// proofs. Unset = zero file I/O on the hot path.
    telemetry_path: ?[]const u8 = null,
    /// Optional OECP-1 cxl_shm fabric region path (POSIX only). When set the
    /// door opens + validates the region at startup and advertises its live
    /// header state on /v1/splice/stats, matching the transports.cxl_shm
    /// contract the Python adapter advertises. Fail-open: a missing or
    /// invalid region never stops the door.
    cxl_shm_path: ?[]const u8 = null,
    /// Optional global admission overrides (apply to every engine when set).
    max_inflight: ?u32 = null,
    max_inflight_tokens: ?u64 = null,
    max_prefill: ?u32 = null,
    prefix_warmup: ?sched.PrefixWarmupMode = null,
};

/// One attached cxl_shm region shared across connection threads. The C
/// region carries no process-local lock, so header reads are serialized
/// here (flock discipline inside the transport covers cross-process only).
const CxlFabric = struct {
    path: []const u8,
    region: cxl.Region,
    mutex: std.Io.Mutex = .init,
};

pub fn serveMultiEngine(alloc: std.mem.Allocator, io: std.Io, cfg: *const ServeConfig, log: *std.Io.Writer) !void {
    const telem_fd: ?std.posix.fd_t = if (cfg.telemetry_path) |p| blk: {
        if (builtin.os.tag == .windows) {
            // UTF-16 path, append-only handle; INVALID_HANDLE_VALUE -> null
            const wpath_len = std.unicode.utf8ToUtf16LeAllocZ(alloc, p) catch break :blk null;
            defer alloc.free(wpath_len);
            const handle = w32.CreateFileW(
                wpath_len.ptr,
                w32.FILE_APPEND_DATA,
                w32.FILE_SHARE_READ,
                null,
                w32.OPEN_ALWAYS,
                w32.FILE_ATTRIBUTE_NORMAL,
                null,
            );
            if (handle == null or handle == w32.INVALID_HANDLE_VALUE) {
                log.print("engine-door: telemetry open {s}: continuing without it\n", .{p}) catch {};
                break :blk null;
            }
            // std.posix.fd_t on windows+libc is the HANDLE itself
            break :blk handle;
        }
        const fd = std.posix.openat(std.posix.AT.FDCWD, p, .{
            .ACCMODE = .WRONLY,
            .CREAT = true,
            .APPEND = true,
            .CLOEXEC = true,
        }, 0o644) catch |e| {
            log.print("engine-door: telemetry open {s}: {s} — continuing without it\n", .{ p, @errorName(e) }) catch {};
            break :blk null;
        };
        break :blk fd;
    } else null;
    defer if (telem_fd) |fd| {
        if (builtin.os.tag == .windows) {
            _ = w32.CloseHandle(fd);
        } else if (builtin.os.tag == .linux) {
            _ = std.os.linux.close(fd);
        } else {
            _ = std.c.close(fd);
        }
    };
    var route_file = try std.Io.Dir.cwd().openFile(io, cfg.route_json_path, .{});
    defer route_file.close(io);
    var fr = route_file.reader(io, &.{});
    const route_json = fr.interface.allocRemaining(alloc, .limited(8 << 20)) catch |e| {
        log.print("engine-door: cannot read {s}: {s}\n", .{ cfg.route_json_path, @errorName(e) }) catch {};
        return e;
    };
    defer alloc.free(route_json);
    var routes = std.heap.ArenaAllocator.init(alloc);
    defer routes.deinit();
    const engines = try loadEngines(routes.allocator(), route_json);
    // Apply CLI / env global admission overrides if configured.
    for (engines.list) |*e| {
        if (e.scheduler) |s| {
            if (cfg.max_inflight) |v| s.cfg.max_inflight = v;
            if (cfg.max_inflight_tokens) |v| s.cfg.max_inflight_tokens = v;
            if (cfg.max_prefill) |v| s.cfg.max_prefill = v;
            if (cfg.prefix_warmup) |v| s.cfg.prefix_warmup = v;
        }
    }
    // Shared keep-alive upstream HTTP client pool (thread-safe connection_pool,
    // 32 KiB write buffer avoids fragmenting 32K prompts into 1 KiB writes).
    const upstream_client = try routes.allocator().create(std.http.Client);
    upstream_client.* = .{
        .io = io,
        .allocator = std.heap.c_allocator,
        .read_buffer_size = 16 * 1024,
        .write_buffer_size = 32 * 1024,
    };
    // Opt-in replica affinity pools (route.json "replicas"): resolved once
    // here, read-only per request. Pinned routing never consults them.
    try resolveAffinityPools(routes.allocator(), &engines);
    // --cxl-shm: attach to a live OECP-1 cxl_shm region the KV producer owns.
    // Fail-open like --telemetry — a bad path dims the stats advert to null.
    var cxl_fabric: ?*CxlFabric = null;
    defer if (cxl_fabric) |f| {
        f.region.close();
        alloc.destroy(f);
    };
    if (builtin.os.tag != .windows) {
        if (cfg.cxl_shm_path) |p| blk: {
            const f = alloc.create(CxlFabric) catch break :blk;
            const path_z = alloc.dupeSentinel(u8, p, 0) catch {
                alloc.destroy(f);
                break :blk;
            };
            defer alloc.free(path_z);
            if (cxl.Region.open(path_z, true)) |region| {
                f.* = .{ .path = p, .region = region };
                cxl_fabric = f;
                const h = f.region.header() catch null;
                if (h) |hdr| {
                    log.print("engine-door: cxl_shm attached {s} (epoch={d} slots={d}/{d} cap={d})\n", .{ p, hdr.publish_epoch, hdr.active_slots, hdr.max_slots, hdr.data_capacity }) catch {};
                }
            } else |e| {
                alloc.destroy(f);
                log.print("engine-door: cxl_shm open {s}: {s} — continuing without it\n", .{ p, @errorName(e) }) catch {};
            }
        }
    }
    var connections = std.atomic.Value(u32).init(0);
    const addr = try std.Io.net.IpAddress.parseIp4(cfg.listen, cfg.port);
    var server = try listen.listenFree(io, &addr);
    log.print("engine-door serving {d} engines on {s}:{d}\n", .{
        engines.list.len, cfg.listen, cfg.port,
    }) catch {};
    // State the mode so nobody reads a plain proxy as
    // NeuralSplice-accelerated decode.
    log.print("engine-door mode=http-proxy: engine-native decode only, no Splice spec-decode active, acceleration=false\n", .{}) catch {};
    // The log is a 4KB-buffered stdout writer; flush the banner now or an
    // operator sees nothing until enough access lines fill the buffer.
    log.flush() catch {};
    while (true) {
        const stream = server.accept(io) catch continue;
        if (connections.fetchAdd(1, .monotonic) >= 64) {
            _ = connections.fetchSub(1, .monotonic);
            stream.close(io);
            continue;
        }
        const t = std.Thread.spawn(.{}, connThreadME, .{ alloc, io, &engines, stream, log, telem_fd, cxl_fabric, upstream_client, &connections }) catch {
            _ = connections.fetchSub(1, .monotonic);
            stream.close(io);
            continue;
        };
        t.detach();
    }
}

fn connThreadME(alloc: std.mem.Allocator, io: std.Io, engines: *const Engines, stream: std.Io.net.Stream, log: *std.Io.Writer, telem_fd: ?std.posix.fd_t, cxl_fabric: ?*CxlFabric, upstream_client: ?*std.http.Client, connections: *std.atomic.Value(u32)) void {
    defer _ = connections.fetchSub(1, .monotonic);
    defer stream.close(io);
    if (builtin.os.tag == .windows) {
        // std.Io on Windows creates sockets via NtCreateFile (AFD handles),
        // not Winsock SOCKETs: ws2_32.setsockopt is mismatched there, and
        // std.Io 0.17 exposes no per-socket option surface. The idle
        // -timeout knob is POSIX-only; the relay/probe paths enforce their
        // own deadlines on every platform.
    } else {
        const idle: std.c.timeval = .{ .sec = 30, .usec = 0 };
        inline for (.{ std.posix.SO.RCVTIMEO, std.posix.SO.SNDTIMEO }) |option| {
            std.posix.setsockopt(stream.socket.handle, std.posix.SOL.SOCKET, option, std.mem.asBytes(&idle)) catch return;
        }
        // Disable Nagle so small SSE token frames flush immediately without 40 ms delayed-ACK stalls.
        const nodelay: c_int = 1;
        std.posix.setsockopt(stream.socket.handle, std.posix.IPPROTO.TCP, std.posix.TCP.NODELAY, std.mem.asBytes(&nodelay)) catch {};
    }
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    var rbuf: [32 * 1024]u8 = undefined;
    var wbuf: [16 * 1024]u8 = undefined;
    var reader = stream.reader(io, &rbuf);
    var writer = stream.writer(io, &wbuf);
    var hs = std.http.Server.init(&reader.interface, &writer.interface);
    while (true) {
        var req = hs.receiveHead() catch return;
        handleReqME(arena.allocator(), io, engines, log, telem_fd, cxl_fabric, upstream_client, &req) catch return;
        _ = arena.reset(.free_all);
        if (!req.head.keep_alive) return;
    }
}

/// The routing decision, extracted so the tests pin it without a live
/// listener: the engine, the wire URL, and the model id the engine sees.
pub const Route = struct {
    engine_name: []const u8,
    url: []const u8,
    wire_model: []const u8,
    engine: *const Engine,
};

pub const RouteError = error{UnknownModel};

pub fn resolveRoute(
    alloc: std.mem.Allocator,
    engines: *const Engines,
    caller_model: []const u8,
    is_chat: bool,
) !Route {
    // Pinned contract: no affinity digest, so the route is exactly the
    // first-match engine the model id (or alias) pins.
    return resolveRouteAffinity(alloc, engines, caller_model, is_chat, null);
}

/// The pinned routing contract with one opt-in extension: when the matched
/// engine declares an interchangeable pool (route.json "replicas" — the
/// operator's opt-in; no request marker, so stock OpenAI clients get the
/// configured affinity), the pick is `pool[digest % pool.len]` with the
/// digest of the request's prompt prefix — deterministic for a given
/// prefix and route file, so turns and retries of one conversation land
/// on the replica that already holds their prompt cache. When the engine
/// declares no usable pool this is byte-for-byte the pinned first-match
/// route, and the digest is never even computed.
pub fn resolveRouteAffinity(
    alloc: std.mem.Allocator,
    engines: *const Engines,
    caller_model: []const u8,
    is_chat: bool,
    parsed_body: ?std.json.ObjectMap,
) !Route {
    const engine = engines.find_by_model(caller_model) orelse return RouteError.UnknownModel;
    if (engine.pool.len > 1) {
        if (parsed_body) |body| {
            const pick = engine.pool[prefixAffinityHash(body, is_chat) % engine.pool.len];
            const url = if (is_chat) try chatUrl(alloc, pick.url) else try completionsUrl(alloc, pick.url);
            return .{ .engine_name = pick.name, .url = url, .wire_model = pick.model, .engine = pick };
        }
    }
    const url = if (is_chat) try chatUrl(alloc, engine.url) else try completionsUrl(alloc, engine.url);
    return .{ .engine_name = engine.name, .url = url, .wire_model = engine.model, .engine = engine };
}

// ------------------------------------------------------------- affinity ----
// Deterministic prefix-hash affinity across explicitly declared
// interchangeable replicas (route.json "replicas"). Declaring replicas is
// the opt-in: engines without a pool keep the pinned routing, alias
// behavior and the unknown-model 404, and no new endpoint exists — the
// affinity applies to the existing chat/completions POST.

/// Bounds on the digest scan, so an agent transcript costs a fixed tiny
/// pass no matter its length: at most this many bytes of content and at
/// most this many leading messages searched for the first user turn.
const AFFINITY_PREFIX_BYTES: usize = 512;
const AFFINITY_MAX_LEADING_MESSAGES: usize = 16;

/// Resolve `replicas` declarations into pools. Edges run between an engine
/// and the names it declares, kept only when the named engine serves the
/// SAME canonical model id (the interchangeability proof); unknown names,
/// self-references and model mismatches are skipped — the same fail-open
/// rule loadEngines applies to the rest of the route file. The pool of an
/// engine is its whole connected component within that graph, sorted by
/// name, so the affinity set is identical no matter which member a model
/// id (or alias) happens to first-match, and symmetric declarations are
/// not required. A component under two entries (an engine nobody declared
/// and that declares nobody) leaves that engine pinned-only. Call once
/// after loadEngines, from the serving thread, before any request is
/// handled; engines.list must not grow afterwards (pool entries point
/// into it).
pub fn resolveAffinityPools(alloc: std.mem.Allocator, engines: *const Engines) !void {
    const n = engines.list.len;
    if (n == 0) return;
    const parent = try alloc.alloc(usize, n);
    defer alloc.free(parent);
    for (parent, 0..) |*p, i| p.* = i;
    const W = struct {
        fn find(set: []usize, at: usize) usize {
            var root = at;
            while (set[root] != root) root = set[root];
            var at2 = at;
            while (set[at2] != at2) {
                const next = set[at2];
                set[at2] = root;
                at2 = next;
            }
            return root;
        }
        fn lt(_: void, a: *const Engine, b: *const Engine) bool {
            return std.mem.order(u8, a.name, b.name) == .lt;
        }
    };
    for (engines.list, 0..) |*e, i| {
        if (e.model.len == 0) continue;
        for (e.replicas) |name| {
            const r = engines.find_by_name(name) orelse continue;
            if (r.model.len == 0 or !std.mem.eql(u8, r.model, e.model)) continue;
            const ri = (@intFromPtr(r) - @intFromPtr(engines.list.ptr)) / @sizeOf(Engine);
            const a = W.find(parent, i);
            const b = W.find(parent, ri);
            if (a != b) parent[a] = b;
        }
    }
    var components = std.AutoHashMap(usize, std.ArrayList(*Engine)).init(alloc);
    defer {
        var it = components.valueIterator();
        while (it.next()) |v| v.deinit(alloc);
        components.deinit();
    }
    for (engines.list) |*e| {
        const root = W.find(parent, (@intFromPtr(e) - @intFromPtr(engines.list.ptr)) / @sizeOf(Engine));
        const got = try components.getOrPut(root);
        if (!got.found_existing) got.value_ptr.* = .empty;
        try got.value_ptr.append(alloc, e);
    }
    const Sorter = struct {
        fn lt(_: void, a: *const Engine, b: *const Engine) bool {
            return std.mem.order(u8, a.name, b.name) == .lt;
        }
    };
    var cit = components.valueIterator();
    while (cit.next()) |pool| {
        if (pool.items.len < 2) continue;
        std.mem.sort(*Engine, pool.items, {}, Sorter.lt);
        const owned = try alloc.alloc(*const Engine, pool.items.len);
        for (pool.items, owned) |pe, *slot| slot.* = pe;
        for (pool.items) |pe| pe.pool = owned;
    }
}

/// The affinity digest: Wyhash over a schema tag plus the request's
/// conversation anchor. Chat keys on the stable head of the conversation:
/// the first message's role and bounded textual content, plus — bounded
/// search over the leading messages — the first user turn's content when
/// one leads. The system prompt alone would pin every ordinary chat that
/// shares it to one replica; the first user turn is what actually
/// distinguishes them. Completions keys on the prompt (string, string
/// array or token array) under the same bound. Content-only and bounded,
/// so sampling params, tools and trailing turns never change the pick,
/// and one conversation keeps landing on the replica that holds its
/// prompt cache. Supported shapes only, iterated flat — no general
/// recursion, and nothing is walked once the budget is spent. A
/// nonstandard shape (no leading user turn, first entry not an object)
/// falls back to whatever leading content it has: still deterministic.
pub fn prefixAffinityHash(body: std.json.ObjectMap, is_chat: bool) u64 {
    var h = std.hash.Wyhash.init(0);
    h.update("pk06/aff1");
    var budget: usize = AFFINITY_PREFIX_BYTES;
    if (is_chat) {
        const mv = body.get("messages") orelse return h.final();
        if (mv != .array or mv.array.items.len == 0) return h.final();
        const m0 = mv.array.items[0];
        if (m0 != .object) return h.final();
        if (m0.object.get("role")) |rv| {
            if (stringValue(rv)) |s| h.update(s);
        }
        const cv = m0.object.get("content") orelse return h.final();
        hashContent(&h, &budget, cv);
        // The differentiating turn: the first leading user message.
        // Found within AFFINITY_MAX_LEADING_MESSAGES; absent (or the same
        // message as above), the head alone is the anchor. It gets its own
        // byte budget: a system prompt that exhausts the head's budget
        // must not starve the turn that actually distinguishes the chat.
        const lead = @min(mv.array.items.len, AFFINITY_MAX_LEADING_MESSAGES);
        for (mv.array.items[0..lead], 0..) |m, idx| {
            if (m != .object) continue;
            const rv = m.object.get("role") orelse continue;
            const role = stringValue(rv) orelse continue;
            if (!std.ascii.eqlIgnoreCase(role, "user")) continue;
            if (idx != 0) {
                var user_budget: usize = AFFINITY_PREFIX_BYTES;
                if (m.object.get("content")) |uc| hashContent(&h, &user_budget, uc);
            }
            break;
        }
    } else {
        const pv = body.get("prompt") orelse return h.final();
        switch (pv) {
            .array => |prompt_list| {
                for (prompt_list.items) |item| {
                    if (budget == 0) break;
                    if (stringValue(item)) |s| {
                        hashBounded(&h, &budget, s);
                    } else if (item == .integer) {
                        // token-array prompt: fixed-width encoding so
                        // digit boundaries cannot alias across tokens
                        var buf: [8]u8 = undefined;
                        std.mem.writeInt(i64, &buf, item.integer, .little);
                        hashBounded(&h, &budget, &buf);
                    }
                }
            },
            else => {
                if (stringValue(pv)) |s| hashBounded(&h, &budget, s);
            },
        }
    }
    return h.final();
}

fn stringValue(v: std.json.Value) ?[]const u8 {
    return switch (v) {
        .string, .number_string => |s| s,
        else => null,
    };
}

fn hashBounded(h: *std.hash.Wyhash, budget: *usize, bytes: []const u8) void {
    const n = @min(bytes.len, budget.*);
    if (n == 0) return;
    h.update(bytes[0..n]);
    budget.* -= n;
}

/// Hashes a chat "content" value under `budget`: a plain string hashes
/// its bytes; a content-part array hashes each part's text or image url.
/// Content-part shape: {"type","text",...} or
/// {"type","image_url":{"url":...}}. Text and image URLs hash their
/// bytes; other payloads contribute nothing and every text-less part of
/// one message hashes the same. Shared by messages[0] and the first
/// leading user turn so structured (multimodal) parts anchor both.
fn hashContent(h: *std.hash.Wyhash, budget: *usize, cv: std.json.Value) void {
    switch (cv) {
        .array => |parts| {
            for (parts.items) |part| {
                if (budget.* == 0) break;
                if (stringValue(part)) |s| {
                    hashBounded(h, budget, s);
                } else if (part == .object) {
                    if (part.object.get("text")) |tv| {
                        if (stringValue(tv)) |s| hashBounded(h, budget, s);
                    } else if (part.object.get("image_url")) |iv| {
                        if (iv == .object) {
                            if (iv.object.get("url")) |uv| {
                                if (stringValue(uv)) |s| hashBounded(h, budget, s);
                            }
                        }
                    }
                }
            }
        },
        else => {
            if (stringValue(cv)) |s| hashBounded(h, budget, s);
        },
    }
}

pub fn modelsBody(alloc: std.mem.Allocator, engines: *const Engines) ![]const u8 {
    var b = std.Io.Writer.Allocating.init(alloc);
    try b.writer.writeAll("{\"object\":\"list\",\"data\":[");
    var first = true;
    for (engines.list) |e| {
        if (e.model.len == 0) continue;
        if (!first) try b.writer.writeAll(",");
        first = false;
        try b.writer.print("{{\"id\":{f},\"object\":\"model\",\"owned_by\":\"engine-door\"}}", .{std.json.fmt(e.model, .{})});
        for (e.aliases) |a| {
            try b.writer.writeAll(",");
            try b.writer.print("{{\"id\":{f},\"object\":\"model\",\"owned_by\":\"engine-door\",\"alias_of\":{f}}}", .{ std.json.fmt(a, .{}), std.json.fmt(e.model, .{}) });
        }
    }
    try b.writer.writeAll("]}");
    return b.written();
}

/// Replace \r and \n with a space so a crafted model/path string cannot
/// inject lines into the access log. Returns `s` unchanged when clean.
fn logSafe(alloc: std.mem.Allocator, s: []const u8) ![]const u8 {
    if (std.mem.indexOfAny(u8, s, "\r\n") == null) return s;
    const out = try alloc.dupe(u8, s);
    for (out) |*c| {
        if (c.* == '\r' or c.* == '\n') c.* = ' ';
    }
    return out;
}

pub fn accessLineBody(alloc: std.mem.Allocator, line: AccessLine) ![]const u8 {
    const sec: i64 = @intCast(@divTrunc(line.ts_us, 1_000_000));
    var buf: [32]u8 = undefined;
    const ts = std.time.epoch.EpochSeconds{ .secs = @intCast(sec) };
    const day = ts.getEpochDay().calculateYearDay();
    const md = day.calculateMonthDay();
    const dsec = ts.getDaySeconds();
    const tstr = std.fmt.bufPrint(&buf, "{:0>2}-{:0>2}-{:0>2}T{:0>2}:{:0>2}:{:0>2}", .{
        day.year,               md.month.numeric(),        md.day_index + 1,
        dsec.getHoursIntoDay(), dsec.getMinutesIntoHour(), dsec.getSecondsIntoMinute(),
    }) catch return "";
    return std.fmt.allocPrint(alloc, "{s} {s} {s} model={s} engine={s} status={d} wall_us={d} ttft_us={d} ctoks={d} chunks={d} dtok={d:.2} hit={d:.3}", .{
        tstr,                           try logSafe(alloc, line.method), try logSafe(alloc, line.path),
        try logSafe(alloc, line.model), try logSafe(alloc, line.engine), line.status,
        line.wall_us,                   line.ttft_us,                    line.completion_toks,
        line.chunks,                    line.decode_tok_s,               line.hit_rate,
    });
}

/// JSONL variant of the access line, written to --telemetry <path> when set.
fn accessLineJson(alloc: std.mem.Allocator, line: AccessLine) ![]const u8 {
    return std.fmt.allocPrint(
        alloc,
        "{{\"ts_us\":{d},\"method\":{f},\"path\":{f},\"model\":{f},\"engine\":{f},\"status\":{d},\"wall_us\":{d},\"ttft_us\":{d},\"completion_toks\":{d},\"chunks\":{d},\"decode_tok_s\":{d:.2},\"hit_rate\":{d:.3}}}",
        .{ line.ts_us, std.json.fmt(line.method, .{}), std.json.fmt(line.path, .{}), std.json.fmt(line.model, .{}), std.json.fmt(line.engine, .{}), line.status, line.wall_us, line.ttft_us, line.completion_toks, line.chunks, line.decode_tok_s, line.hit_rate },
    );
}

const Readiness = struct {
    ready: bool,
    runnable: []const []const u8,
    engines: usize,
    engine_names: []const []const u8,
};

/// True when the engine's /v1/models answers 2xx right now: the health rule
/// discovery and the Python door use (not every OpenAI server has /health).
/// An auth-protected engine is only healthy for the probe when the route
/// configured its credential — otherwise the probe's 401 would report a
/// healthy backend as down. The probe runs under a wall-clock deadline: a
/// refused or blackholed engine must answer false, not wedge the caller
/// (and its thread) for as long as the OS connect retry lasts.
const PROBE_DEADLINE_US: i128 = 2_000_000;

/// Workers still running after their caller gave up on them (a probe or
/// relay blocked in the OS connect retry, unbounded on a blackholed host).
/// The spawn cap bounds thread accumulation under a dead engine: past it,
/// new probes/relays fail fast instead of spawning another stuck worker.
/// Incremented before spawn, decremented unconditionally at worker exit.
var in_flight_workers = std.atomic.Value(u32).init(0);
const MAX_IN_FLIGHT_WORKERS: u32 = 64;

/// The heap the probe/relay handoff frames come from: c_allocator in
/// production (avoids raw mmap/munmap syscalls per request; a detached worker
/// frees the frame from its own thread, so a scoped allocator is wrong there).
/// Tests swap in a failing allocator to pin the setup-failure paths; it must go
/// back before the test ends or a still-detached worker frees through the wrong heap.
var shared_frame_alloc: std.mem.Allocator = std.heap.c_allocator;

/// Reserve one worker slot atomically: compare-and-swap, not load-then-add,
/// so threads racing past a near-full cap cannot overshoot it. False = the
/// cap is hit; every true reservation pairs with exactly one fetchSub at
/// worker exit or on the caller's setup failure.
fn reserveWorkerSlot() bool {
    while (true) {
        const cur = in_flight_workers.load(.monotonic);
        if (cur >= MAX_IN_FLIGHT_WORKERS) return false;
        if (in_flight_workers.cmpxchgWeak(cur, cur + 1, .monotonic, .monotonic) == null) return true;
    }
}

/// Heap-owned probe handoff: a timed-out caller's stack frame dies while
/// the worker is still running, so nothing the worker writes may live
/// there — result/done/notify move off the caller's stack into refcounted state.
const ProbeShared = struct {
    result: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
    notify: std.Io.Event = .unset,
    refs: std.atomic.Value(u32) = .init(2),

    fn release(self: *ProbeShared) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) shared_frame_alloc.destroy(self);
    }
};

fn probeThread(io: std.Io, engine: *const Engine, shared: *ProbeShared) void {
    defer shared.release();
    defer _ = in_flight_workers.fetchSub(1, .monotonic);
    shared.result.store(engineAnswersUnbounded(std.heap.c_allocator, io, engine), .release);
    shared.done.store(true, .release);
    shared.notify.set(io);
}

fn engineAnswers(alloc: std.mem.Allocator, io: std.Io, engine: *const Engine) bool {
    // Fail closed: the sync fallback is unbounded (engineAnswersUnbounded has
    // no deadline), so a blackholed engine would stall the response — the
    // exact stall this thread+budget exists to prevent. Down is the honest
    // answer when we cannot afford the probe.
    _ = alloc;
    if (!reserveWorkerSlot()) return false;
    const shared = shared_frame_alloc.create(ProbeShared) catch {
        _ = in_flight_workers.fetchSub(1, .monotonic);
        return false;
    };
    shared.* = .{};
    const thread = std.Thread.spawn(.{}, probeThread, .{ io, engine, shared }) catch {
        _ = in_flight_workers.fetchSub(1, .monotonic);
        shared.release();
        shared.release();
        return false;
    };
    defer shared.release();
    const ns: i96 = @intCast(PROBE_DEADLINE_US * 1000);
    shared.notify.waitTimeout(io, .{
        .duration = .{
            .raw = std.Io.Duration.fromNanoseconds(ns),
            .clock = .awake,
        },
    }) catch {};
    if (shared.done.load(.acquire)) {
        thread.join();
        return shared.result.load(.acquire);
    }
    // Timed out: the worker may still be blocked in connect; report down and
    // let it finish (or not) without holding the request thread. It writes
    // only its heap ProbeShared — nothing of the caller's — and exits as
    // soon as the OS connect retry returns.
    thread.detach();
    return false;
}

fn engineAnswersUnbounded(alloc: std.mem.Allocator, io: std.Io, engine: *const Engine) bool {
    const uri = std.Uri.parse(v1Url(alloc, engine.url, "models") catch return false) catch return false;
    var client: std.http.Client = .{ .io = io, .allocator = alloc };
    defer client.deinit();
    var req = client.request(.GET, uri, .{
        .headers = .{
            .authorization = if (engine.authorization) |value| .{ .override = value } else .default,
        },
        .redirect_behavior = .not_allowed,
        .keep_alive = false,
    }) catch return false;
    defer req.deinit();
    req.sendBodiless() catch return false;
    const resp = req.receiveHead(&.{}) catch return false;
    return resp.head.status.class() == .success;
}

const EngineLive = struct { name: []const u8, model: []const u8, answers: bool };

/// Every engine that serves a model, with whether it answers right now. A
/// route entry proves neither; /v1/splice/ready stays config-only because the
/// watchdog restarts the door on it and a busy engine must not trigger that.
/// Each probe is deadline-bounded (PROBE_DEADLINE_US) so a dead engine
/// reports `answers: false` instead of stalling the response.
fn probeEngines(alloc: std.mem.Allocator, io: std.Io, engines: *const Engines) ![]EngineLive {
    var live = std.ArrayList(EngineLive).empty;
    for (engines.list) |*e| {
        if (e.model.len == 0) continue;
        try live.append(alloc, .{ .name = e.name, .model = e.model, .answers = engineAnswers(alloc, io, e) });
    }
    return live.items;
}

fn readiness(alloc: std.mem.Allocator, engines: *const Engines) !Readiness {
    const names = try alloc.alloc([]const u8, engines.list.len);
    var runnable = std.ArrayList([]const u8).empty;
    for (engines.list, names) |e, *name| {
        name.* = e.name;
        if (e.model.len != 0) try runnable.append(alloc, try std.fmt.allocPrint(alloc, "single:{s}", .{e.name}));
    }
    return .{ .ready = runnable.items.len > 0, .runnable = runnable.items, .engines = names.len, .engine_names = names };
}

/// Assemble the upstream body: the caller's JSON with `model` rewritten to
/// the engine's wire id plus route defaults the caller left out. Content
/// blocks (text, image_url, ...) pass through untouched: only the top-level
/// model/stream keys are touched, never the messages array. Multimodal
/// bodies (array content with image blocks) therefore survive verbatim.
fn forwardBody(alloc: std.mem.Allocator, body: []const u8, wire_model: []const u8, defaults: ?std.json.ObjectMap, wants_stream: bool) ![]u8 {
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, alloc, body, .{
        .max_value_len = body.len,
    });
    var forward = std.Io.Writer.Allocating.init(alloc);
    errdefer forward.deinit();
    if (parsed == .object) {
        var obj = parsed;
        if (obj.object.getPtr("model")) |mv| mv.* = .{ .string = wire_model };
        if (wants_stream) try obj.object.put(alloc, "stream", .{ .bool = true });
        if (defaults) |dv| {
            var dit = dv.iterator();
            while (dit.next()) |d| {
                if (!obj.object.contains(d.key_ptr.*)) {
                    try obj.object.put(alloc, d.key_ptr.*, d.value_ptr.*);
                }
            }
        }
        try std.json.Stringify.value(obj, .{}, &forward.writer);
    } else {
        try forward.writer.writeAll(body);
    }
    return forward.toOwnedSlice();
}

test "forwardBody preserves multimodal content blocks" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const body =
        "{\"model\":\"v41\",\"messages\":[{\"role\":\"user\",\"content\":[" ++
        "{\"type\":\"text\",\"text\":\"describe this\"}," ++
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,iVBORw0KGgo=\"}}]}]," ++
        "\"max_tokens\":8}";
    const out = try forwardBody(alloc, body, "wire-v41", null, false);
    const re = try std.json.parseFromSliceLeaky(std.json.Value, alloc, out, .{});
    try std.testing.expectEqualStrings("wire-v41", re.object.get("model").?.string);
    const content = re.object.get("messages").?.array.items[0].object.get("content").?.array;
    try std.testing.expectEqual(2, content.items.len);
    try std.testing.expectEqualStrings("text", content.items[0].object.get("type").?.string);
    try std.testing.expectEqualStrings("image_url", content.items[1].object.get("type").?.string);
    try std.testing.expectEqualStrings(
        "data:image/png;base64,iVBORw0KGgo=",
        content.items[1].object.get("image_url").?.object.get("url").?.string,
    );
}

/// Live cxl_shm fabric advert for /v1/splice/stats — mirrors the
/// transports.cxl_shm fields the Python adapter declares (path, supported,
/// version) plus the header counters a fabric consumer needs. null when the
/// door was started without --cxl-shm or the region failed to attach.
fn writeCxlStats(io: std.Io, w: *std.Io.Writer, fabric: ?*CxlFabric) !void {
    if (builtin.os.tag == .windows) {
        try w.writeAll("null");
        return;
    }
    const f = fabric orelse {
        try w.writeAll("null");
        return;
    };
    f.mutex.lockUncancelable(io);
    defer f.mutex.unlock(io);
    const h = f.region.header() catch {
        try w.writeAll("null");
        return;
    };
    try w.print("{{\"supported\":true,\"version\":{d},\"path\":{f},\"mode\":\"0600\",\"publish_epoch\":{d},\"fabric_lease_owner\":{d},\"write_cursor\":{d},\"active_slots\":{d},\"max_slots\":{d},\"data_capacity\":{d}}}", .{
        h.version, std.json.fmt(f.path, .{}), h.publish_epoch, h.fabric_lease_owner, h.write_cursor, h.active_slots, h.max_slots, h.data_capacity,
    });
}

fn handleReqME(
    alloc: std.mem.Allocator,
    io: std.Io,
    engines: *const Engines,
    log: *std.Io.Writer,
    telem_fd: ?std.posix.fd_t,
    cxl_fabric: ?*CxlFabric,
    upstream_client: ?*std.http.Client,
    req: *std.http.Server.Request,
) !void {
    const started = nowUs();
    const path = try alloc.dupe(u8, req.head.target);
    const method = @tagName(req.head.method);
    if (req.head.method == .GET and std.mem.eql(u8, path, "/health")) {
        try writeJson(req, .ok, "{\"status\":\"ok\",\"door\":\"engine\",\"mode\":\"http-proxy\"}");
        printAccess(alloc, io, log, telem_fd, .{ .ts_us = realUs(), .method = method, .path = path, .model = "-", .engine = "-", .status = 200, .wall_us = nowUs() - started });
        return;
    }
    if (req.head.method == .GET and std.mem.eql(u8, path, "/v1/splice/ready")) {
        const state = try readiness(alloc, engines);
        const ok = state.ready;
        try writeJson(req, if (ok) .ok else .service_unavailable, try std.json.Stringify.valueAlloc(alloc, state, .{}));
        printAccess(alloc, io, log, telem_fd, .{ .ts_us = realUs(), .method = method, .path = path, .model = "-", .engine = "-", .status = if (ok) 200 else 503, .wall_us = nowUs() - started });
        return;
    }
    // splice doors proxy engine-native decode; no Splice spec-decode runs
    // here, so the counters are honestly zero and mode is
    // stated so stats consumers never infer acceleration from this door.
    if (req.head.method == .GET and std.mem.eql(u8, path, "/v1/splice/stats")) {
        var sb = std.Io.Writer.Allocating.init(alloc);
        try sb.writer.print(
            "{{\"mode\":\"http-proxy\",\"acceleration\":false,\"spec\":{{\"offered\":0,\"accepted\":0,\"accept_rate\":0.0}},\"engines\":[",
            .{},
        );
        var first = true;
        for (engines.list) |e| {
            if (!first) try sb.writer.writeAll(",");
            first = false;
            try sb.writer.print("{{\"name\":{f},\"model\":{f}", .{ std.json.fmt(e.name, .{}), std.json.fmt(e.model, .{}) });
            if (e.scheduler) |s| {
                const st = s.snapshot(io);
                try sb.writer.print(
                    ",\"admission\":{{\"active\":{d},\"active_tokens\":{d},\"prefilling\":{d},\"queued\":{d},\"max_inflight\":{d},\"max_inflight_tokens\":{d},\"effective_max_tokens\":{d},\"max_prefill\":{d},\"admitted_total\":{d},\"queued_total\":{d},\"retries_total\":{d},\"overload_clamps\":{d},\"prefix_waits_total\":{d}}}",
                    .{ st.active, st.active_tokens, st.prefilling, st.queued, st.max_inflight, st.max_inflight_tokens, st.effective_max_tokens, st.max_prefill, st.admitted_total, st.queued_total, st.retries_total, st.overload_clamps, st.prefix_waits_total },
                );
            }
            try sb.writer.writeAll("}");
        }
        try sb.writer.writeAll("],\"spec_decode_active\":false,\"cxl_shm\":");
        try writeCxlStats(io, &sb.writer, cxl_fabric);
        try sb.writer.writeAll("}");
        try writeJson(req, .ok, sb.written());
        printAccess(alloc, io, log, telem_fd, .{ .ts_us = realUs(), .method = method, .path = path, .model = "-", .engine = "-", .status = 200, .wall_us = nowUs() - started });
        return;
    }
    if (req.head.method == .GET and std.mem.eql(u8, path, "/v1/models")) {
        try writeJson(req, .ok, try modelsBody(alloc, engines));
        printAccess(alloc, io, log, telem_fd, .{ .ts_us = realUs(), .method = method, .path = path, .model = "-", .engine = "-", .status = 200, .wall_us = nowUs() - started });
        return;
    }
    if (req.head.method == .GET and std.mem.eql(u8, path, "/v1/splice/engines")) {
        const live = try probeEngines(alloc, io, engines);
        try writeJson(req, .ok, try std.json.Stringify.valueAlloc(alloc, .{ .engines = live }, .{}));
        printAccess(alloc, io, log, telem_fd, .{ .ts_us = realUs(), .method = method, .path = path, .model = "-", .engine = "-", .status = 200, .wall_us = nowUs() - started });
        return;
    }
    const is_chat = std.mem.eql(u8, path, "/v1/chat/completions");
    const is_comp = std.mem.eql(u8, path, "/v1/completions");
    if (!(is_chat or is_comp)) {
        try writeJson(req, .not_found, "{\"error\":{\"message\":\"not found\"}}");
        printAccess(alloc, io, log, telem_fd, .{ .ts_us = realUs(), .method = method, .path = path, .model = "-", .engine = "-", .status = 404, .wall_us = nowUs() - started });
        return;
    }
    if (req.head.method != .POST) {
        try writeJson(req, .method_not_allowed, "{\"error\":{\"message\":\"post only\"}}");
        printAccess(alloc, io, log, telem_fd, .{ .ts_us = realUs(), .method = method, .path = path, .model = "-", .engine = "-", .status = 405, .wall_us = nowUs() - started });
        return;
    }

    // Reading the body invalidates header slices. Forward only this request's credential and priority.
    var authorization: ?[]const u8 = null;
    var priority: ?[]const u8 = null;
    var headers = req.iterateHeaders();
    while (headers.next()) |header| {
        if (std.ascii.eqlIgnoreCase(header.name, "authorization")) {
            if (authorization != null) return writeJson(req, .bad_request, "{\"error\":{\"message\":\"duplicate authorization\"}}");
            authorization = try alloc.dupe(u8, header.value);
        } else if (std.ascii.eqlIgnoreCase(header.name, "x-darkhorse-priority")) {
            if (priority != null) return writeJson(req, .bad_request, "{\"error\":{\"message\":\"duplicate x-darkhorse-priority\"}}");
            priority = try alloc.dupe(u8, header.value);
        }
    }

    // Prefix-hash affinity needs no request marker: the route decides.
    // Whether the matched engine declares an interchangeable pool is
    // checked inside resolveRouteAffinity, and nothing here runs for a
    // pinned engine.

    var body_buf: [8192]u8 = undefined;
    const rd = req.readerExpectNone(&body_buf);
    // A base64 image or an agent transcript is megabytes of JSON.
    const body = rd.allocRemaining(alloc, .limited(32 << 20)) catch |err| {
        const too_long = err == error.StreamTooLong;
        // Read the rest so the client gets the answer, not a reset mid-upload.
        if (too_long) _ = rd.discardRemaining() catch {};
        try writeJson(req, if (too_long) .payload_too_large else .bad_request, if (too_long)
            "{\"error\":{\"message\":\"request body over 32 MiB\"}}"
        else
            "{\"error\":{\"message\":\"body read\"}}");
        printAccess(alloc, io, log, telem_fd, .{ .ts_us = realUs(), .method = method, .path = path, .model = "-", .engine = "-", .status = if (too_long) 413 else 400, .wall_us = nowUs() - started });
        return;
    };

    // Single-pass zero-DOM JSON validation + routing / token-budget / prefix extraction.
    const meta = sched.inspectRequestBody(body) catch {
        try writeJson(req, .bad_request, "{\"error\":{\"message\":\"bad json\"}}");
        printAccess(alloc, io, log, telem_fd, .{ .ts_us = realUs(), .method = method, .path = path, .model = "-", .engine = "-", .status = 400, .wall_us = nowUs() - started });
        return;
    };
    const caller_model: []const u8 = if (!meta.has_model)
        ""
    else if (!meta.model_has_escapes)
        meta.model_raw
    else
        std.json.parseFromSliceLeaky([]const u8, alloc, body[meta.model_quote_start..meta.model_quote_end], .{}) catch {
            try writeJson(req, .bad_request, "{\"error\":{\"message\":\"bad json\"}}");
            printAccess(alloc, io, log, telem_fd, .{ .ts_us = realUs(), .method = method, .path = path, .model = "-", .engine = "-", .status = 400, .wall_us = nowUs() - started });
            return;
        };
    const wants_stream = meta.wants_stream;
    var route = resolveRoute(alloc, engines, caller_model, is_chat) catch |e| switch (e) {
        RouteError.UnknownModel => {
            var b = std.Io.Writer.Allocating.init(alloc);
            const message = try std.fmt.allocPrint(alloc, "unknown model {s}; use a served model id", .{caller_model});
            try std.json.Stringify.value(.{ .@"error" = .{ .message = message } }, .{}, &b.writer);
            try writeJson(req, .not_found, b.written());
            printAccess(alloc, io, log, telem_fd, .{ .ts_us = realUs(), .method = method, .path = path, .model = caller_model, .engine = "-", .status = 404, .wall_us = nowUs() - started });
            return;
        },
        else => return e,
    };

    // Opt-in replica affinity (route.json "replicas"): only a matched engine
    // that declared same-model replicas pays one DOM parse, to digest the
    // prompt prefix and pick a warm pool member; pinned and unpooled engines
    // keep the zero-DOM route above. Any failure falls back to that route —
    // the one the null-body affinity path returns.
    affinity: {
        if (route.engine.pool.len <= 1 or !meta.is_object) break :affinity;
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, alloc, body, .{
            .max_value_len = body.len,
        }) catch break :affinity;
        if (parsed != .object) break :affinity;
        route = resolveRouteAffinity(alloc, engines, caller_model, is_chat, parsed.object) catch break :affinity;
    }
    // Zero-copy fast path when wire_model matches and no default_body_fields
    // need merging; zero-DOM alias splice when only `model` changes; full DOM
    // merge only when route.json sets default_body_fields.
    const zero_copy = route.engine.default_body_fields == null and
        meta.is_object and !meta.model_has_escapes and
        std.mem.eql(u8, meta.model_raw, route.wire_model) and
        (!wants_stream or meta.has_stream_key);
    const fwd: []u8 = if (zero_copy)
        body
    else if (route.engine.default_body_fields == null and meta.is_object and meta.has_model and (!wants_stream or meta.has_stream_key))
        try sched.spliceModelFast(alloc, body, meta, route.wire_model)
    else
        try forwardBody(alloc, body, route.wire_model, route.engine.default_body_fields, wants_stream);
    defer if (!zero_copy) alloc.free(fwd);

    const prio = sched.parsePriority(priority);
    const queue_timeout_us = headDeadlineUs(fwd.len);
    var res = RelayResult{};
    var answered = false;
    var attempt: u8 = 0;
    while (attempt < 3) : (attempt += 1) {
        // The shared stock MLX gate must grant its permit before we occupy a
        // per-route scheduler slot. Otherwise background waiters can hold
        // every scheduler slot and prevent interactive work reaching the gate.
        const permit = if (route.engine.mlx_admission) |gate|
            gate.acquire(io, fwd.len, priority) catch {
                try req.respond("{\"error\":{\"message\":\"MLX-LM admission queue busy\"}}", .{
                    .status = .too_many_requests,
                    .extra_headers = &.{
                        .{ .name = "content-type", .value = "application/json" },
                        .{ .name = "retry-after", .value = "1" },
                    },
                });
                res = .{ .status = 429 };
                answered = true;
                break;
            }
        else
            null;
        var lease = sched.Lease{};
        var has_lease = false;
        if (route.engine.scheduler) |engine_sched| {
            lease = engine_sched.acquire(io, .{
                .priority = prio,
                .est_tokens = meta.est_prompt_tokens,
                .prefix_hash = meta.prefix_hash,
                .is_retry = attempt > 0,
            }, queue_timeout_us) catch {
                if (permit) |p| p.release(io);
                try writeJson(req, .service_unavailable, "{\"error\":{\"message\":\"engine admission queue timeout\"}}");
                res = .{ .status = 503 };
                answered = true;
                break;
            };
            has_lease = true;
        }
        // Lease ownership moves into the relay: relayWithDeadlineEx copies the
        // acquired lease into the heap RelayShared and either releases it on a
        // pre-spawn failure or hands it to the worker, whose exit is the one
        // release — including after a head timeout, where the detached worker
        // may still be consuming the engine long after this handler answered
        // 502. The handler never releases, records overloads, or touches its
        // stack copy once relayWithDeadlineEx is entered.
        const attempt_res = relayWithDeadlineEx(
            alloc,
            io,
            req,
            route,
            fwd,
            wants_stream,
            authorization,
            priority,
            started,
            upstream_client,
            if (has_lease) route.engine.scheduler else null,
            lease,
            has_lease and attempt < 2,
            permit,
        ) catch |err| switch (err) {
            error.UpstreamOverload => {
                // The worker already clamped (recordOverload) and released
                // before this error surfaced; just retry with a fresh lease.
                continue;
            },
            else => {
                try writeJson(req, .bad_gateway, "{\"error\":{\"message\":\"engine unreachable\"}}");
                res = .{};
                answered = true;
                break;
            },
        };
        res = attempt_res;
        answered = true;
        break;
    }
    if (!answered) {
        try writeJson(req, .service_unavailable, "{\"error\":{\"message\":\"engine overloaded after retries\"}}");
        res = .{ .status = 503 };
    }
    printAccess(alloc, io, log, telem_fd, .{
        .ts_us = realUs(),
        .method = method,
        .path = path,
        .model = caller_model,
        .engine = route.engine_name,
        .status = res.status,
        .wall_us = nowUs() - started,
        .ttft_us = res.ttft_us,
        .completion_toks = res.completion_toks,
        .chunks = res.chunks,
        .decode_tok_s = res.decode_tok_s,
        .hit_rate = res.hit_rate,
    });
}

/// Per-request metrics relayResponse measures on the wire it already owns.
pub const RelayResult = struct {
    status: u16 = 502,
    ttft_us: i128 = -1,
    completion_toks: i64 = -1,
    chunks: i64 = 0,
    decode_tok_s: f64 = 0,
    hit_rate: f64 = -1,
};

/// Buffers upstream bytes until an SSE frame boundary (blank line), then
/// forwards whole frames downstream with a flush per frame.
/// Complete frames inside a single read chunk pass through zero-copy without
/// copying into `feed_buf`.
pub const FrameRelay = struct {
    down: *std.Io.Writer,
    gpa: std.mem.Allocator,
    done: bool = false,
    feed_buf: std.ArrayList(u8) = .empty,
    /// Hard cap on one buffered SSE frame: an upstream that never emits a
    /// blank-line boundary must not grow memory without bound.
    max_frame_bytes: usize = 8 * 1024 * 1024,
    start_us: i128 = 0, // request start for first-frame TTFT
    first_us: i128 = 0, // µs since start of first completed data frame
    frames: i64 = 0, // data frames forwarded ([DONE] excluded)
    usage_tail: [4096]u8 = undefined, // last frame carrying "usage" for token scan
    usage_len: usize = 0,

    /// Zero-copy frame scan: complete frames inside one read chunk are
    /// forwarded straight from the chunk without entering feed_buf; a
    /// partial tail frame accumulates in feed_buf across feeds and
    /// flushes exactly at its "\n\n" (or "\n\r\n") tail, [DONE] drops the
    /// rest of the feed, and a frame that would pass max_frame_bytes
    /// fails with error.FrameTooLarge before any buffering.
    fn feed(self: *FrameRelay, bytes: []const u8) !void {
        var pos: usize = 0;
        while (pos < bytes.len and !self.done) {
            if (self.feed_buf.items.len == 0) {
                // Zero-copy fast path: scan for blank-line boundary directly inside `bytes`.
                var scan = pos;
                var emitted = false;
                while (std.mem.indexOfScalarPos(u8, bytes, scan, '\n')) |nl| {
                    const frame_end = nl + 1;
                    if (frame_end - pos > self.max_frame_bytes) return error.FrameTooLarge;
                    if (complete(bytes[pos..frame_end])) {
                        try self.emitFrame(bytes[pos..frame_end]);
                        pos = frame_end;
                        emitted = true;
                        break;
                    }
                    scan = frame_end;
                }
                if (emitted) continue;
                const rem = bytes[pos..];
                if (rem.len > self.max_frame_bytes) return error.FrameTooLarge;
                try self.feed_buf.appendSlice(self.gpa, rem);
                return;
            }
            // Partial frame already buffered: append up to the next '\n' in bulk.
            const nl = std.mem.indexOfScalarPos(u8, bytes, pos, '\n');
            const seg_end = if (nl) |idx| idx + 1 else bytes.len;
            const seg = bytes[pos..seg_end];
            if (self.feed_buf.items.len + seg.len > self.max_frame_bytes) return error.FrameTooLarge;
            try self.feed_buf.appendSlice(self.gpa, seg);
            pos = seg_end;
            if (nl != null and complete(self.feed_buf.items)) {
                try self.flushTail();
            }
        }
    }

    fn complete(frame: []const u8) bool {
        return std.mem.endsWith(u8, frame, "\n\n") or std.mem.endsWith(u8, frame, "\n\r\n");
    }

    fn emitFrame(self: *FrameRelay, frame: []const u8) !void {
        if (frame.len == 0) return;
        self.done = std.mem.startsWith(u8, frame, "data:") and
            std.mem.eql(u8, std.mem.trim(u8, frame[5..], " \t\r\n"), "[DONE]");
        try self.down.writeAll(frame);
        if (!complete(frame)) {
            try self.down.writeAll("\n\n");
        }
        try self.down.flush();
        if (std.mem.startsWith(u8, frame, "data:") and !self.done) {
            if (self.first_us == 0) self.first_us = nowUs() - self.start_us;
            self.frames += 1;
            if (std.mem.indexOf(u8, frame, "\"usage\"") != null) {
                const n = @min(frame.len, self.usage_tail.len);
                @memcpy(self.usage_tail[0..n], frame[0..n]);
                self.usage_len = n;
            }
        }
    }

    fn flushTail(self: *FrameRelay) !void {
        if (self.feed_buf.items.len > 0) {
            try self.emitFrame(self.feed_buf.items);
            self.feed_buf.clearRetainingCapacity();
        }
    }

    fn deinit(self: *FrameRelay) void {
        self.feed_buf.deinit(self.gpa);
    }
};

/// Relay with a wall-clock deadline (headDeadlineUs) on the
/// *pre-response* phase only:
/// upstream connect + sendBodyComplete + receiveHead. Client-socket
/// ownership is decided by a single CAS: worker pending→head_ready vs
/// caller pending→abandoned — the loser never writes to req, so the
/// client always gets exactly one response. While the engine stays
/// silent the worker only touches the upstream socket, so the caller
/// may answer 502 and abandon it; a late head is dropped. Once the
/// head wins, the caller joins the worker for the rest of the exchange
/// — buffered bodies and SSE streams legitimately run far past the head
/// deadline — and the worker answers its own post-head failure (502 if
/// it wrote nothing yet, else the exchange just closes).
///
/// All caller↔worker shared state lives in a heap RelayShared: on
/// abandonment the caller's frame and request arena die while the
/// worker is still running, so url/body/authorization are worker-owned
/// copies. `req` is the one caller-owned object the worker uses — only
/// after head_ready, which the caller can only observe while joined.
///
/// The admission lease is part of that shared state: relayWithDeadlineEx
/// takes ownership by value at entry (the handler's stack copy is dead
/// weight from then on) and copies it into the heap RelayShared, so the
/// worker's late onFirstByte/prefill release never touches the handler's
/// stack. Release is exactly-once: pre-spawn error paths and the worker's
/// exit both funnel through RelayShared.releaseLease's CAS. On abandonment
/// the release happens when the detached worker's late exchange ends — the
/// slot stays held while the abandoned request still consumes the engine,
/// so admission never over-books a hung upstream.
///
/// The head deadline must cover a buffered backend's whole generation —
/// a non-streaming engine sends response headers only after the last
/// token, and a long prefill on a single GPU is legitimately tens of
/// seconds. The 2 s constant this used to be 502'd exactly those
/// requests (Wiktor's RTX 3090 retest). A silent engine looks the same
/// whether it is dead or still reading, so the default grows with the
/// request: 300 s, plus a second for every 400 bytes, up to an hour.
/// 400 bytes is about 100 tokens of plain text, a quarter of what the
/// slowest arm of that retest read in a second. Composer's router.py
/// uses the same rate.
const DEFAULT_RELAY_HEAD_DEADLINE_US: i128 = 300_000_000;
const MAX_RELAY_HEAD_DEADLINE_US: i128 = 3_600_000_000;
const RELAY_US_PER_BODY_BYTE: i128 = 2_500;
/// The operator's own limit, used as given: --head-timeout <seconds> or
/// SPLICE_RELAY_HEAD_TIMEOUT_S. Set once in main before any request
/// thread spawns, then read-only.
var relay_head_deadline_us: ?i128 = null;

fn headDeadlineUs(body_len: usize) i128 {
    return relay_head_deadline_us orelse
        @min(DEFAULT_RELAY_HEAD_DEADLINE_US + body_len * RELAY_US_PER_BODY_BYTE, MAX_RELAY_HEAD_DEADLINE_US);
}

const RelayPhase = enum(u8) { pending, head_ready, done, failed, overload, abandoned };

const RelayShared = struct {
    res: RelayResult = .{},
    phase: std.atomic.Value(RelayPhase) = .init(.pending),
    notify: std.Io.Event = .unset,
    // Set by the worker right before its first write to req. An error
    // after head_ready but before this lets the worker answer a clean
    // 502 itself; after it, the exchange is committed and only closed.
    client_opened: std.atomic.Value(bool) = .init(false),
    refs: std.atomic.Value(u32) = .init(2), // caller + worker
    permit: ?MlxAdmission.Permit = null,
    url: []u8 = "",
    body: []u8 = "",
    authorization: ?[]u8 = null,
    priority: ?[]u8 = null,
    upstream_client: ?*std.http.Client = null,
    scheduler: ?*sched.EngineScheduler = null,
    // The admission lease lives here by value: relayWithDeadlineEx takes
    // ownership from the handler at entry (the handler's stack copy is
    // never read again), so a detached worker keeps a valid lease no
    // matter when the handler's frame dies. Release is exactly-once via
    // `lease_released`: pre-spawn error paths and the worker's exit both
    // funnel through releaseLease, and only the first caller acts.
    lease: sched.Lease = .{},
    lease_released: std.atomic.Value(bool) = .init(false),
    can_retry_overload: bool = false,

    fn release(self: *RelayShared) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const gpa = shared_frame_alloc;
            if (self.url.len > 0) gpa.free(self.url);
            if (self.body.len > 0) gpa.free(self.body);
            if (self.authorization) |a| gpa.free(a);
            if (self.priority) |p| gpa.free(p);
            gpa.destroy(self);
        }
    }

    /// Drop the owned admission slot exactly once. `succeeded` reports the
    /// relay outcome for AIMD recovery; the guard makes handler-side and
    /// worker-side cleanup racing on the same RelayShared (or repeated
    /// error-path calls) impossible to double-count.
    fn releaseLease(self: *RelayShared, io: std.Io, succeeded: bool) void {
        const eng = self.scheduler orelse return;
        if (self.lease_released.cmpxchgStrong(false, true, .acq_rel, .monotonic) != null) return;
        eng.release(io, &self.lease, succeeded);
    }
};

fn relayThread(io: std.Io, req: *std.http.Server.Request, shared: *RelayShared, wants_stream: bool, start_us: i128) void {
    defer shared.release();
    defer if (shared.permit) |permit| permit.release(io);
    defer _ = in_flight_workers.fetchSub(1, .monotonic);
    // The worker owns the admission lease: release it exactly once with the
    // relay's outcome (releaseLease registered after the ones above runs
    // first, while shared is still alive). After a head timeout this is the
    // only release: the slot stays held — admission stays honest — while the
    // abandoned upstream request keeps consuming the engine, and drops when
    // the late exchange finally ends. lease_ok is false on every error path.
    var lease_ok = false;
    defer shared.releaseLease(io, lease_ok);
    const out = relayResponse(std.heap.c_allocator, io, req, shared.url, shared.body, wants_stream, shared.authorization, shared.priority, start_us, shared) catch |err| {
        if (err == error.Abandoned) {
            shared.notify.set(io);
            return;
        }
        if (err == error.UpstreamOverload) {
            if (shared.phase.cmpxchgStrong(.pending, .overload, .seq_cst, .seq_cst) == null) {
                shared.notify.set(io);
                return;
            }
        }
        switch (shared.phase.load(.seq_cst)) {
            .pending => {
                shared.phase.store(.failed, .seq_cst);
                shared.notify.set(io);
            },
            // The worker won the socket: the caller joins on head_ready and
            // never writes, so the failure must be answered here — a clean
            // 502 if nothing went out yet, else the stream stays truncated.
            .head_ready => {
                if (!shared.client_opened.load(.seq_cst)) {
                    writeJson(req, .bad_gateway, "{\"error\":{\"message\":\"engine unreachable\"}}") catch {};
                }
                shared.phase.store(.done, .seq_cst);
                shared.notify.set(io);
            },
            else => shared.notify.set(io),
        }
        return;
    };
    lease_ok = out.status >= 200 and out.status < 500;
    shared.res = out;
    shared.phase.store(.done, .seq_cst);
    shared.notify.set(io);
}

fn relayWithDeadline(alloc: std.mem.Allocator, io: std.Io, req: *std.http.Server.Request, route: Route, forward_body: []u8, wants_stream: bool, authorization: ?[]const u8, priority: ?[]const u8, start_us: i128) !RelayResult {
    return relayWithDeadlineEx(alloc, io, req, route, forward_body, wants_stream, authorization, priority, start_us, null, null, .{}, false, null);
}

/// Lease ownership moves in with `lease`: from here on the handler never
/// reads, releases, or records overloads on its (stack) copy. Before the
/// worker exists, every error path releases the slot exactly once via the
/// local copy; after spawn, relayThread's releaseLease defer is the single
/// release — including the abandoned path, where the slot stays held while
/// the detached worker still consumes the engine.
fn relayWithDeadlineEx(
    alloc: std.mem.Allocator,
    io: std.Io,
    req: *std.http.Server.Request,
    route: Route,
    forward_body: []u8,
    wants_stream: bool,
    authorization: ?[]const u8,
    priority: ?[]const u8,
    start_us: i128,
    upstream_client: ?*std.http.Client,
    scheduler: ?*sched.EngineScheduler,
    lease: sched.Lease,
    can_retry_overload: bool,
    mlx_permit: ?MlxAdmission.Permit,
) !RelayResult {
    // Fail closed (error.PreResponse -> the caller's 502): the sync fallback
    // relayResponse is unbounded, and a setup failure under memory pressure
    // must not turn into an unkillable request. The slot reservation is
    // first, so every path below owns exactly one slot to drop.
    _ = alloc;
    // Parameters are immutable in Zig; the pre-spawn release paths take the
    // lease's address, so ownership lands in this mutable local first.
    var owned_lease = lease;
    var permit = mlx_permit;
    defer if (permit) |p| p.release(io);
    if (!reserveWorkerSlot()) {
        if (scheduler) |eng| eng.release(io, &owned_lease, false);
        return error.PreResponse;
    }
    const gpa = shared_frame_alloc;
    const shared = gpa.create(RelayShared) catch {
        _ = in_flight_workers.fetchSub(1, .monotonic);
        if (scheduler) |eng| eng.release(io, &owned_lease, false);
        return error.PreResponse;
    };
    shared.* = .{
        .permit = permit,
        .upstream_client = upstream_client,
        .scheduler = scheduler,
        .lease = owned_lease,
        .can_retry_overload = can_retry_overload,
    };
    // refs=2 covers caller+worker upfront; on pre-spawn failure both are
    // dropped here and the request fails closed. The lease heap-copy is
    // released exactly once through releaseLease before the struct dies.
    shared.url = gpa.dupe(u8, route.url) catch {
        _ = in_flight_workers.fetchSub(1, .monotonic);
        shared.releaseLease(io, false);
        shared.release();
        shared.release();
        return error.PreResponse;
    };
    shared.body = gpa.dupe(u8, forward_body) catch {
        _ = in_flight_workers.fetchSub(1, .monotonic);
        shared.releaseLease(io, false);
        shared.release();
        shared.release();
        return error.PreResponse;
    };
    shared.authorization = if (authorization) |a| (gpa.dupe(u8, a) catch {
        _ = in_flight_workers.fetchSub(1, .monotonic);
        shared.releaseLease(io, false);
        shared.release();
        shared.release();
        return error.PreResponse;
    }) else null;
    shared.priority = if (priority) |p| (gpa.dupe(u8, p) catch {
        _ = in_flight_workers.fetchSub(1, .monotonic);
        shared.releaseLease(io, false);
        shared.release();
        shared.release();
        return error.PreResponse;
    }) else null;
    const thread = std.Thread.spawn(.{}, relayThread, .{ io, req, shared, wants_stream, start_us }) catch {
        _ = in_flight_workers.fetchSub(1, .monotonic);
        shared.releaseLease(io, false);
        shared.release();
        shared.release();
        return error.PreResponse;
    };
    permit = null; // worker owns the engine slot, even if the client times out
    defer shared.release();
    const deadline_us = headDeadlineUs(forward_body.len);
    const ns: i96 = @intCast(@min(@as(i128, std.math.maxInt(i64)), @max(@as(i128, 1_000), deadline_us * 1000)));
    shared.notify.waitTimeout(io, .{
        .duration = .{
            .raw = std.Io.Duration.fromNanoseconds(ns),
            .clock = .awake,
        },
    }) catch {};

    switch (shared.phase.load(.seq_cst)) {
        .head_ready, .done => {
            thread.join();
            return shared.res;
        },
        .overload => {
            thread.join();
            return error.UpstreamOverload;
        },
        .failed => {
            thread.join();
            return error.PreResponse;
        },
        .pending => {},
        .abandoned => unreachable,
    }

    // Deadline reached with the engine still silent. CAS pending→abandoned:
    // exactly one side wins this transition — if the worker already
    // signaled head_ready it owns the client writes, so join it and keep
    // the response rather than double-writing a 502 over the live stream.
    const prev = shared.phase.cmpxchgStrong(.pending, .abandoned, .seq_cst, .seq_cst);
    if (prev == null) {
        thread.detach();
        return error.PreResponse;
    }
    switch (prev.?) {
        .head_ready, .done => {
            thread.join();
            return shared.res;
        },
        .overload => {
            thread.join();
            return error.UpstreamOverload;
        },
        .failed => {
            thread.join();
            return error.PreResponse;
        },
        .pending, .abandoned => unreachable,
    }
}

fn upstreamPool(client: ?*std.http.Client, uri: std.Uri) ?*std.http.Client {
    // MSG_PEEK cannot see plaintext already buffered in a TLS reader.
    if (builtin.os.tag == .windows or std.http.Client.Protocol.fromUri(uri) != .plain) return null;
    return client;
}

test "only plain HTTP can enter the idle socket probe" {
    var client: std.http.Client = .{ .io = std.testing.io, .allocator = std.testing.allocator };
    defer client.deinit();
    try std.testing.expect(upstreamPool(&client, try std.Uri.parse("https://localhost/")) == null);
    if (builtin.os.tag != .windows)
        try std.testing.expect(upstreamPool(&client, try std.Uri.parse("http://localhost/")) == &client);
}

/// request(null) searches its client's pool again. Only an explicitly acquired
/// socket may use the shared client; a miss must dial through an empty pool.
fn upstreamPost(pool: ?*std.http.Client, local: *std.http.Client, uri: std.Uri, options: std.http.Client.RequestOptions) !std.http.Client.Request {
    if (options.connection) |conn| {
        const client = pool.?;
        errdefer {
            conn.closing = true;
            client.connection_pool.release(conn, client.io);
        }
        return try client.request(.POST, uri, options);
    }

    const client = pool orelse return local.request(.POST, uri, options);
    // Keep cold starts reusable. Zig sizes/frees a plain connection through
    // its owning client, so match its allocation settings before dialing.
    local.allocator = client.allocator;
    local.read_buffer_size = client.read_buffer_size;
    local.write_buffer_size = client.write_buffer_size;
    var req = try local.request(.POST, uri, options);
    const conn = req.connection.?;
    // The local pool is private. Transfer the still-acquired socket before
    // sending; only Request.deinit may publish it for another worker.
    local.connection_pool.used.remove(&conn.pool_node);
    conn.client = client;
    errdefer conn.destroy(client.io);
    try client.connection_pool.addUsed(client.io, conn);
    req.client = client;
    return req;
}

test "a pool miss cannot acquire a socket returned just before request" {
    const io = std.testing.io;
    const addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try addr.listen(io, .{});
    defer server.deinit(io);
    const port = server.socket.address.getPort();
    const host = try std.Io.net.HostName.init("127.0.0.1");
    var uri = try std.Uri.parse("http://127.0.0.1/");
    uri.port = port;
    var pool: std.http.Client = .{ .io = io, .allocator = std.testing.allocator };
    defer pool.deinit();
    var local: std.http.Client = .{ .io = io, .allocator = std.testing.allocator };
    defer local.deinit();

    const late = try pool.connectTcp(host, port, .plain);
    const miss = try pool.connection_pool.findConnection(io, .{ .host = host, .port = port, .protocol = .plain });
    pool.connection_pool.release(late, io);
    try std.testing.expect(miss == null);
    {
        var req = try upstreamPost(&pool, &local, uri, .{ .connection = miss });
        defer req.deinit();
        try std.testing.expect(req.connection.? != late);
        try std.testing.expectEqual(1, pool.connection_pool.free_len);
    }
    // A fresh plain connection must still seed the shared keep-alive pool.
    try std.testing.expectEqual(2, pool.connection_pool.free_len);
}

/// A reused socket has left its quick-ACK window: an engine with Nagle on holds its body until our
/// ACK of the head, about 40 ms. Linux clears QUICKACK by itself, so callers set it before each wait.
fn setTcpFlag(sock: std.Io.net.Socket.Handle, flag: enum { nodelay, quickack }) void {
    if (builtin.os.tag == .windows or (flag == .quickack and builtin.os.tag != .linux)) return;
    const opt: u32 = switch (flag) {
        .nodelay => std.posix.TCP.NODELAY,
        .quickack => if (builtin.os.tag == .linux) std.posix.TCP.QUICKACK else unreachable,
    };
    const one: c_int = 1;
    std.posix.setsockopt(sock, std.posix.IPPROTO.TCP, opt, std.mem.asBytes(&one)) catch {};
}

/// Both modes use the same redirect policy and bounded JSON path before any SSE.
fn relayResponse(
    alloc: std.mem.Allocator,
    io: std.Io,
    req: *std.http.Server.Request,
    url: []const u8,
    forward_body: []u8,
    wants_stream: bool,
    authorization: ?[]const u8,
    priority: ?[]const u8,
    start_us: i128,
    shared: ?*RelayShared,
) !RelayResult {
    var result = RelayResult{};
    const uri = std.Uri.parse(url) catch return error.PreResponse;
    var extra_headers: [1]std.http.Header = undefined;
    const extra_len: usize = if (priority) |value| blk: {
        extra_headers[0] = .{ .name = "X-Darkhorse-Priority", .value = value };
        break :blk 1;
    } else 0;

    // Cull stale idle sockets before sending. Once we attempt the POST, a
    // missing head cannot tell us whether the engine ran the request.
    var local_client: std.http.Client = .{
        .io = io,
        .allocator = alloc,
        .read_buffer_size = 16 * 1024,
        .write_buffer_size = 32 * 1024,
    };
    defer local_client.deinit();
    var pool = upstreamPool(if (shared) |s| s.upstream_client else null, uri);
    var conn: ?*std.http.Client.Connection = null;
    if (builtin.os.tag != .windows) {
        if (pool) |pclient| {
            var host_buf: [std.Io.net.HostName.max_len]u8 = undefined;
            const host = std.Io.net.HostName.fromUri(uri, &host_buf) catch return error.PreResponse;
            for (0..8) |_| {
                const idle = (pclient.connection_pool.findConnection(io, .{
                    .host = host,
                    .port = uri.port orelse 80,
                    .protocol = .plain,
                }) catch return error.PreResponse) orelse break;
                const sock = idle.stream_writer.stream.socket.handle;
                var probe: [1]u8 = undefined;
                var n = std.c.recv(sock, &probe, 1, std.c.MSG.PEEK | std.c.MSG.DONTWAIT);
                while (n < 0 and std.c.errno(n) == .INTR)
                    n = std.c.recv(sock, &probe, 1, std.c.MSG.PEEK | std.c.MSG.DONTWAIT);
                if (n < 0 and std.c.errno(n) == .AGAIN) {
                    conn = idle;
                    break;
                }
                idle.closing = true;
                pclient.connection_pool.release(idle, io);
            } else {
                // A pool of stale sockets must not delay the request indefinitely.
                pool = null;
            }
        }
    }

    var up_req = upstreamPost(pool, &local_client, uri, .{
        .headers = .{
            .content_type = .{ .override = "application/json" },
            .accept_encoding = .{ .override = "identity" },
            .authorization = if (authorization) |value| .{ .override = value } else .default,
        },
        .extra_headers = extra_headers[0..extra_len],
        .redirect_behavior = .not_allowed,
        .keep_alive = pool != null,
        .connection = conn,
    }) catch return error.PreResponse;
    defer up_req.deinit();
    const up_sock = up_req.connection.?.stream_writer.stream.socket.handle;
    setTcpFlag(up_sock, .nodelay);
    up_req.sendBodyComplete(forward_body) catch {
        if (up_req.connection) |c| c.closing = true;
        return error.PreResponse;
    };
    setTcpFlag(up_sock, .quickack);
    var resp = up_req.receiveHead(&.{}) catch {
        if (up_req.connection) |c| c.closing = true;
        return error.PreResponse;
    };

    setTcpFlag(up_sock, .quickack);
    result.ttft_us = nowUs() - start_us;
    const up_status: u16 = @backingInt(resp.head.status);
    result.status = up_status;
    var transfer_buffer: [16 * 1024]u8 = undefined;
    const up_reader = resp.reader(&transfer_buffer);
    const can_retry = if (shared) |s|
        s.can_retry_overload and s.scheduler != null and s.scheduler.?.isConcurrent(io, &s.lease)
    else
        false;

    if (!wants_stream or resp.head.status.class() != .success) {
        if (resp.head.status.class() != .success) {
            // Read small error body BEFORE taking client socket ownership so
            // overload errors (500/503 generation_failed/OOM) can clamp & retry cleanly.
            const body = up_reader.allocRemaining(alloc, .limited(1 << 20)) catch {
                if (up_req.connection) |c| c.closing = true;
                return error.PreResponse;
            };
            defer alloc.free(body);
            if (can_retry and sched.isOverloadError(up_status, body)) {
                // The worker owns the lease now: clamp before the retry
                // error propagates, while the lease snapshot is still valid.
                if (shared) |s| if (s.scheduler) |eng| eng.recordOverload(io, &s.lease);
                return error.UpstreamOverload;
            }
            if (shared) |s| {
                if (s.phase.cmpxchgStrong(.pending, .head_ready, .seq_cst, .seq_cst) != null)
                    return error.Abandoned;
                s.notify.set(io);
                s.client_opened.store(true, .seq_cst);
            }
            try writeJson(req, resp.head.status, body);
            return result;
        }
        // Buffered 2xx: release prefill permit immediately once headers arrive,
        // then claim client socket ownership before streaming the buffered body.
        if (shared) |s| {
            if (s.scheduler) |eng| {
                eng.onFirstByte(io, &s.lease);
            }
            if (s.phase.cmpxchgStrong(.pending, .head_ready, .seq_cst, .seq_cst) != null)
                return error.Abandoned;
            s.notify.set(io);
        }
        const body = up_reader.allocRemaining(alloc, .limited(8 << 20)) catch {
            if (up_req.connection) |c| c.closing = true;
            return error.PreResponse;
        };
        defer alloc.free(body);
        if (shared) |s| s.client_opened.store(true, .seq_cst);
        try writeJson(req, resp.head.status, body);
        // upstream-reported tokens + rate preferred over wall math
        result.completion_toks = scanJsonInt(body, "completion_tokens") orelse scanJsonInt(body, "predicted_n") orelse -1;
        if (scanJsonFloat(body, "predicted_per_second")) |pps| {
            result.decode_tok_s = pps;
        } else if (result.completion_toks > 0) {
            const decode_s = @as(f64, @floatFromInt(nowUs() - start_us - result.ttft_us)) / 1e6;
            if (decode_s > 0) result.decode_tok_s = @as(f64, @floatFromInt(result.completion_toks)) / decode_s;
            if (scanJsonInt(body, "predicted_ms")) |ms| {
                if (ms > 0) result.decode_tok_s = @as(f64, @floatFromInt(result.completion_toks)) / (@as(f64, @floatFromInt(ms)) / 1e3);
            }
        }
        result.hit_rate = upstreamHitRate(body);
        return result;
    }

    // Streaming 2xx: peek the first chunk before committing client headers so an
    // upstream emitting an immediate `generation_failed` SSE error frame under
    // concurrency can be clamped and retried transparently.
    var first_eof = false;
    var first_read_failed = false;
    up_reader.fill(1) catch |err| switch (err) {
        error.EndOfStream => first_eof = true,
        error.ReadFailed => first_read_failed = true,
    };
    if (!first_eof and !first_read_failed) {
        const first_bytes = up_reader.buffered();
        if (can_retry and sched.isStreamOverloadChunk(first_bytes)) {
            // Worker-owned lease: clamp before the retry error propagates.
            if (shared) |s| if (s.scheduler) |eng| eng.recordOverload(io, &s.lease);
            if (up_req.connection) |c| c.closing = true;
            return error.UpstreamOverload;
        }
    }

    if (shared) |s| {
        if (s.scheduler) |eng| {
            eng.onFirstByte(io, &s.lease);
        }
        if (s.phase.cmpxchgStrong(.pending, .head_ready, .seq_cst, .seq_cst) != null) {
            if (up_req.connection) |c| c.closing = true;
            return error.Abandoned;
        }
        s.notify.set(io);
    }

    // Past this point the SSE response is committed; any failure closes
    // the stream with an error frame + [DONE] (never a bare drop).
    var sbuf: [8 * 1024]u8 = undefined;
    if (shared) |s| s.client_opened.store(true, .seq_cst);
    var bw = req.respondStreaming(&sbuf, .{ .respond_options = .{
        .extra_headers = &.{
            .{ .name = "content-type", .value = "text/event-stream" },
            .{ .name = "cache-control", .value = "no-cache" },
        },
    } }) catch {
        if (up_req.connection) |c| c.closing = true;
        return error.PreResponse;
    };
    var relay = FrameRelay{ .down = &bw.writer, .gpa = alloc, .start_us = start_us };
    defer relay.deinit();
    var fed = false;
    var reached_eof = first_eof;
    if (first_eof) {
        try bw.writer.writeAll("data: {\"error\":{\"message\":\"upstream closed without frames\"}}\n\n");
    } else if (first_read_failed) {
        try bw.writer.writeAll("data: {\"error\":{\"message\":\"relay failed mid-stream\"}}\n\n");
    } else {
        fed = true;
        var stream_aborted = false;
        relay.feed(up_reader.buffered()) catch |err| switch (err) {
            error.FrameTooLarge => {
                try bw.writer.writeAll("data: {\"error\":{\"message\":\"upstream frame exceeded relay bound\"}}\n\n");
                stream_aborted = true;
            },
            else => {
                if (up_req.connection) |c| c.closing = true;
                return err;
            },
        };
        up_reader.tossBuffered();
        // Flush headers + all frames emitted from the first read chunk to the TCP socket immediately.
        try bw.flush();
        while (!relay.done and !stream_aborted) {
            setTcpFlag(up_sock, .quickack);
            up_reader.fill(1) catch |err| switch (err) {
                error.EndOfStream => {
                    reached_eof = true;
                    try relay.flushTail();
                    break;
                },
                error.ReadFailed => {
                    try bw.writer.writeAll("data: {\"error\":{\"message\":\"relay failed mid-stream\"}}\n\n");
                    stream_aborted = true;
                    break;
                },
            };
            relay.feed(up_reader.buffered()) catch |err| switch (err) {
                error.FrameTooLarge => {
                    try bw.writer.writeAll("data: {\"error\":{\"message\":\"upstream frame exceeded relay bound\"}}\n\n");
                    stream_aborted = true;
                    break;
                },
                else => {
                    if (up_req.connection) |c| c.closing = true;
                    return err;
                },
            };
            up_reader.tossBuffered();
            try bw.flush();
        }
    }
    // Never leave an unread SSE tail on a pooled keep-alive connection,
    // while allowing cleanly drained HTTP/1.1 responses (.ready) to return to the pool.
    if (!reached_eof and up_req.reader.state != .ready) {
        if (up_req.connection) |c| c.closing = true;
    }
    if (!relay.done) try bw.writer.writeAll("data: [DONE]\n\n");
    try bw.end();
    result.ttft_us = if (relay.first_us != 0) relay.first_us else result.ttft_us;
    result.chunks = relay.frames;
    if (relay.usage_len > 0) {
        const tail = relay.usage_tail[0..relay.usage_len];
        result.completion_toks = scanJsonInt(tail, "completion_tokens") orelse -1;
        result.hit_rate = upstreamHitRate(tail);
    }
    const decode_s = @as(f64, @floatFromInt(nowUs() - start_us - result.ttft_us)) / 1e6;
    const counted: f64 = @floatFromInt(if (result.completion_toks > 0) result.completion_toks else relay.frames);
    if (decode_s > 0 and counted > 0) result.decode_tok_s = counted / decode_s;
    return result;
}

test "probe fails closed when the shared frame cannot be allocated" {
    var failing = std.testing.FailingAllocator.init(std.heap.page_allocator, .{ .fail_index = 0 });
    const old_alloc = shared_frame_alloc;
    shared_frame_alloc = failing.allocator();
    defer shared_frame_alloc = old_alloc;
    const engine = Engine{ .name = "t", .url = "http://127.0.0.1:9", .model = "m" };
    // No upstream call: the allocation fails before spawn or socket work.
    try std.testing.expectEqual(false, engineAnswers(std.testing.allocator, std.testing.io, &engine));
    try std.testing.expectEqual(@as(u32, 0), in_flight_workers.load(.monotonic));
}

test "a long prompt gets longer to answer, an operator's own limit is used as given" {
    const s: i128 = std.time.us_per_s;
    // A dead engine behind a short request is still noticed as soon as before.
    try std.testing.expect(headDeadlineUs(200) < 301 * s);
    // 240K tokens is about 1 MB of text. The slowest arm of the RTX 3090 retest would read that in 632 s.
    try std.testing.expect(headDeadlineUs(983_040) > 2 * 632 * s);
    // Inline images make large bodies without long prompts.
    try std.testing.expectEqual(3600 * s, headDeadlineUs(64 << 20));
    relay_head_deadline_us = 2 * s;
    defer relay_head_deadline_us = null;
    try std.testing.expectEqual(2 * s, headDeadlineUs(983_040));
}

test "relay fails closed on shared allocation failure and drops its slot" {
    var failing = std.testing.FailingAllocator.init(std.heap.page_allocator, .{ .fail_index = 0 });
    const old_alloc = shared_frame_alloc;
    shared_frame_alloc = failing.allocator();
    defer shared_frame_alloc = old_alloc;
    const engine = Engine{ .name = "t", .url = "http://127.0.0.1:9", .model = "m" };
    const route = Route{ .engine_name = "t", .url = engine.url, .wire_model = "m", .engine = &engine };
    const body = try std.testing.allocator.alloc(u8, 0);
    defer std.testing.allocator.free(body);
    // req is never touched on this path: the allocation fails first.
    try std.testing.expectError(error.PreResponse, relayWithDeadline(std.testing.allocator, std.testing.io, undefined, route, body, false, null, null, 0));
    try std.testing.expectEqual(@as(u32, 0), in_flight_workers.load(.monotonic));
}

test "worker slots reserve atomically and saturate exactly at the cap" {
    var reserved: u32 = 0;
    while (reserveWorkerSlot()) reserved += 1;
    try std.testing.expectEqual(MAX_IN_FLIGHT_WORKERS, reserved);
    try std.testing.expectEqual(MAX_IN_FLIGHT_WORKERS, in_flight_workers.load(.monotonic));
    while (reserved > 0) : (reserved -= 1) _ = in_flight_workers.fetchSub(1, .monotonic);
    try std.testing.expectEqual(@as(u32, 0), in_flight_workers.load(.monotonic));
}

test "pre-spawn relay failure releases the owned admission lease exactly once" {
    const io = std.testing.io;
    var engine_sched = sched.EngineScheduler.init(.{ .prefix_warmup = .off });
    const engine = Engine{ .name = "t", .url = "http://127.0.0.1:9", .model = "m", .scheduler = &engine_sched };
    const route = Route{ .engine_name = "t", .url = engine.url, .wire_model = "m", .engine = &engine };
    const acquired = try engine_sched.acquire(io, .{ .est_tokens = 4096 }, 0);
    try std.testing.expectEqual(@as(u32, 1), engine_sched.snapshot(io).active);

    // RelayShared allocation fails before any worker exists: the relay owns
    // the lease now, so its pre-spawn error path must drop the slot exactly
    // once — active drains to 0 and the next request is not stuck queued
    // behind a leaked slot.
    var failing = std.testing.FailingAllocator.init(std.heap.page_allocator, .{ .fail_index = 0 });
    const old_alloc = shared_frame_alloc;
    shared_frame_alloc = failing.allocator();
    defer shared_frame_alloc = old_alloc;
    const body = try std.testing.allocator.alloc(u8, 0);
    defer std.testing.allocator.free(body);
    try std.testing.expectError(error.PreResponse, relayWithDeadlineEx(std.testing.allocator, io, undefined, route, body, false, null, null, 0, null, &engine_sched, acquired, false, null));
    try std.testing.expectEqual(@as(u32, 0), engine_sched.snapshot(io).active);
    try std.testing.expectEqual(@as(u32, 0), in_flight_workers.load(.monotonic));
}

pub fn main(init: std.process.Init) !void {
    const alloc = std.heap.page_allocator;
    const io = init.io;
    var log_buf: [4096]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(io, &log_buf);
    // POSIX start hands main a []const [*:0]const u8 argv; Windows start
    // hands the whole WTF-16 command line. std's iterator splits both
    // (quote-aware on Windows) into UTF-8 args — collect the ones we use.
    var argv_buf: [32][:0]const u8 = undefined;
    var argv: []const [:0]const u8 = argv_buf[0..0];
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc);
    defer it.deinit();
    while (it.next()) |a| {
        if (argv.len == argv_buf.len) break;
        argv_buf[argv.len] = a;
        argv = argv_buf[0 .. argv.len + 1];
    }
    if (argv.len < 4) {
        std.Io.File.stderr().writeStreamingAll(io, "usage: splice-engine-door <route.json> <listen> <port> [--telemetry <path.jsonl>] [--cxl-shm <path.shm>] [--head-timeout <seconds>] [--max-inflight <n>] [--max-inflight-tokens <n>] [--max-prefill <n>] [--prefix-warmup <off|prefill|complete>]\n") catch {};
        return error.MissingArgs;
    }
    var cfg = ServeConfig{
        .route_json_path = argv[1],
        .listen = argv[2],
        .port = listen.parsePort(argv[3]) orelse
            fail("engine-door: bad port {s}: use 1 to 65535\n", .{argv[3]}),
    };
    var head_timeout_from_flag = false;
    var i: usize = 4;
    while (i < argv.len) : (i += 1) {
        if (std.mem.eql(u8, argv[i], "--telemetry")) {
            if (i + 1 >= argv.len) fail("engine-door: --telemetry needs a value\n", .{});
            cfg.telemetry_path = argv[i + 1];
        } else if (std.mem.eql(u8, argv[i], "--cxl-shm")) {
            if (i + 1 >= argv.len) fail("engine-door: --cxl-shm needs a value\n", .{});
            cfg.cxl_shm_path = argv[i + 1];
        } else if (std.mem.eql(u8, argv[i], "--head-timeout")) {
            if (i + 1 >= argv.len) fail("engine-door: --head-timeout needs a value\n", .{});
            relay_head_deadline_us = parseHeadTimeout(argv[i + 1]) orelse
                fail("engine-door: bad --head-timeout {s}: seconds > 0\n", .{argv[i + 1]});
            head_timeout_from_flag = true;
        } else if (std.mem.eql(u8, argv[i], "--max-inflight")) {
            if (i + 1 >= argv.len) fail("engine-door: --max-inflight needs a value\n", .{});
            cfg.max_inflight = std.fmt.parseInt(u32, argv[i + 1], 10) catch
                fail("engine-door: bad --max-inflight {s}: integer >= 0\n", .{argv[i + 1]});
        } else if (std.mem.eql(u8, argv[i], "--max-inflight-tokens")) {
            if (i + 1 >= argv.len) fail("engine-door: --max-inflight-tokens needs a value\n", .{});
            cfg.max_inflight_tokens = std.fmt.parseInt(u64, argv[i + 1], 10) catch
                fail("engine-door: bad --max-inflight-tokens {s}: integer >= 0\n", .{argv[i + 1]});
        } else if (std.mem.eql(u8, argv[i], "--max-prefill")) {
            if (i + 1 >= argv.len) fail("engine-door: --max-prefill needs a value\n", .{});
            cfg.max_prefill = std.fmt.parseInt(u32, argv[i + 1], 10) catch
                fail("engine-door: bad --max-prefill {s}: integer >= 0\n", .{argv[i + 1]});
        } else if (std.mem.eql(u8, argv[i], "--prefix-warmup")) {
            if (i + 1 >= argv.len) fail("engine-door: --prefix-warmup needs a value\n", .{});
            cfg.prefix_warmup = sched.parseWarmupMode(argv[i + 1]) orelse
                fail("engine-door: bad --prefix-warmup {s}: use off, prefill, or complete\n", .{argv[i + 1]});
        } else {
            fail("engine-door: unknown flag {s}\n", .{argv[i]});
        }
        i += 1;
    }
    // Env fallbacks (CLI flags always win).
    if (!head_timeout_from_flag) {
        if (headTimeoutEnv()) |us| relay_head_deadline_us = us;
    }
    if (cfg.max_inflight == null) cfg.max_inflight = parseEnvU32("SPLICE_DOOR_MAX_INFLIGHT");
    if (cfg.max_inflight_tokens == null) cfg.max_inflight_tokens = parseEnvU64("SPLICE_DOOR_MAX_INFLIGHT_TOKENS");
    if (cfg.max_prefill == null) cfg.max_prefill = parseEnvU32("SPLICE_DOOR_MAX_PREFILL");
    if (cfg.prefix_warmup == null) {
        if (std.c.getenv("SPLICE_DOOR_PREFIX_WARMUP")) |v| {
            cfg.prefix_warmup = sched.parseWarmupMode(std.mem.span(v));
        }
    }
    serveMultiEngine(alloc, io, &cfg, &stdout_writer.interface) catch |err| switch (err) {
        error.AddressInUse => fail("engine-door: {s}:{d} is already serving; stop that door or pick another --port\n", .{ cfg.listen, cfg.port }),
        error.AccessDenied => fail("engine-door: no permission to listen on {s}:{d}; pick a port above 1023\n", .{ cfg.listen, cfg.port }),
        else => return err,
    };
    try stdout_writer.interface.flush();
}

fn parseEnvU32(name: [*:0]const u8) ?u32 {
    const v = std.c.getenv(name) orelse return null;
    return std.fmt.parseInt(u32, std.mem.span(v), 10) catch null;
}

fn parseEnvU64(name: [*:0]const u8) ?u64 {
    const v = std.c.getenv(name) orelse return null;
    return std.fmt.parseInt(u64, std.mem.span(v), 10) catch null;
}

fn parseHeadTimeout(text: []const u8) ?i128 {
    const s = std.fmt.parseFloat(f64, text) catch return null;
    if (!(s > 0) or s > 86400) return null;
    return @intFromFloat(s * 1e6);
}

fn headTimeoutEnv() ?i128 {
    const v = std.c.getenv("SPLICE_RELAY_HEAD_TIMEOUT_S") orelse return null;
    return parseHeadTimeout(std.mem.span(v));
}

/// One line the operator can act on, then exit 1: no error-return trace.
fn fail(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print(fmt, args);
    std.process.exit(1);
}

test "resolveRoute pins the served engine and 404s the unknown" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const engines = try loadEngines(alloc, "{\"engines\": {\"spark\": {\"url\": \"http://127.0.0.1:8090\", \"model\": \"swift-g32\"}}}");
    const r = try resolveRoute(alloc, &engines, "swift-g32", true);
    try std.testing.expectEqualStrings("spark", r.engine_name);
    try std.testing.expectEqualStrings("http://127.0.0.1:8090/v1/chat/completions", r.url);
    try std.testing.expectEqualStrings("swift-g32", r.wire_model);
    try std.testing.expectError(RouteError.UnknownModel, resolveRoute(alloc, &engines, "", true));
    try std.testing.expectError(RouteError.UnknownModel, resolveRoute(alloc, &engines, "nobody", true));
}

test "modelsBody lists every served model" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const engines = try loadEngines(alloc, "{\"engines\": {\"a\": {\"url\": \"http://x\", \"model\": \"m1\"}, \"b\": {\"url\": \"http://y\", \"model\": \"m2\"}}}");
    const body = try modelsBody(alloc, &engines);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"id\":\"m1\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"id\":\"m2\"") != null);
}

test "discovery lists only loaded models and preserves their exact IDs" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var list = [_]Engine{
        .{ .name = "offline", .url = "http://x", .model = "" },
        .{ .name = "local", .url = "http://y", .model = "m\"1" },
    };
    const body = try modelsBody(alloc, &.{ .list = &list });
    const models = (try std.json.parseFromSliceLeaky(std.json.Value, alloc, body, .{})).object.get("data").?.array;
    try std.testing.expectEqual(1, models.items.len);
    try std.testing.expectEqualStrings("m\"1", models.items[0].object.get("id").?.string);
}

test "accessLineBody shapes the contract fields" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // 2026-12-13T20:50:14Z = 1797195014 s
    const line = try accessLineBody(alloc, .{
        .ts_us = 1797195014 * 1_000_000,
        .method = "POST",
        .path = "/v1/chat/completions",
        .model = "swift-g32",
        .engine = "spark",
        .status = 200,
        .wall_us = 908690,
        .ttft_us = 301_442,
        .completion_toks = 96,
        .chunks = 96,
        .decode_tok_s = 17.8,
        .hit_rate = 0.625,
    });
    try std.testing.expectEqualStrings(
        "2026-12-13T20:50:14 POST /v1/chat/completions model=swift-g32 engine=spark status=200 wall_us=908690 ttft_us=301442 ctoks=96 chunks=96 dtok=17.80 hit=0.625",
        line,
    );
}

test "scanJsonInt and upstreamHitRate read the metrics keys" {
    const body = "{\"usage\":{\"completion_tokens\":42},\"timings\":{\"predicted_n\":40,\"predicted_ms\":2000}}";
    try std.testing.expectEqual(@as(?i64, 42), scanJsonInt(body, "completion_tokens"));
    try std.testing.expectEqual(@as(?i64, 40), scanJsonInt(body, "predicted_n"));
    try std.testing.expectEqual(@as(?i64, null), scanJsonInt(body, "missing"));
    try std.testing.expectEqual(@as(f64, -1), upstreamHitRate(body));
    const spec = "{\"timings\":{\"draft_n\":8,\"draft_accepted\":5}}";
    try std.testing.expectApproxEqAbs(@as(f64, 0.625), upstreamHitRate(spec), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), upstreamHitRate("{\"hit_rate\":0.5}"), 1e-9);
}

test "accessLineJson emits the telemetry contract" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const json = try accessLineJson(alloc, .{
        .ts_us = 1797195014 * 1_000_000,
        .method = "POST",
        .path = "/v1/chat/completions",
        .model = "swift-g32",
        .engine = "spark",
        .status = 200,
        .wall_us = 908690,
        .ttft_us = 301_442,
        .completion_toks = 96,
        .chunks = 96,
        .decode_tok_s = 17.8,
        .hit_rate = 0.625,
    });
    try std.testing.expectEqualStrings(
        "{\"ts_us\":1797195014000000,\"method\":\"POST\",\"path\":\"/v1/chat/completions\",\"model\":\"swift-g32\",\"engine\":\"spark\",\"status\":200,\"wall_us\":908690,\"ttft_us\":301442,\"completion_toks\":96,\"chunks\":96,\"decode_tok_s\":17.80,\"hit_rate\":0.625}",
        json,
    );
}

test "FrameRelay forwards whole frames verbatim across split feeds" {
    var down = std.Io.Writer.Allocating.init(std.testing.allocator);
    var relay = FrameRelay{ .down = &down.writer, .gpa = std.testing.allocator };
    const frames = "data: {\"a\":1}\n\ndata: {\"b\":2}\n\ndata: [DONE]\n\n";
    try relay.feed(frames[0..9]);
    try relay.feed(frames[9..23]);
    try relay.feed(frames[23..]);
    try relay.flushTail();
    try std.testing.expectEqualStrings(frames, down.written());
    relay.deinit();
    down.deinit();
}

test "FrameRelay flushes per frame before the next frame arrives" {
    var down = std.Io.Writer.Allocating.init(std.testing.allocator);
    var relay = FrameRelay{ .down = &down.writer, .gpa = std.testing.allocator };
    try relay.feed("data: {\"x\":1}\n\n");
    try std.testing.expectEqualStrings("data: {\"x\":1}\n\n", down.written());
    try relay.feed("data: [DONE]\n\n");
    try relay.flushTail();
    try std.testing.expectEqualStrings("data: {\"x\":1}\n\ndata: [DONE]\n\n", down.written());
    relay.deinit();
    down.deinit();
}

test "FrameRelay holds a partial frame until its boundary" {
    var down = std.Io.Writer.Allocating.init(std.testing.allocator);
    var relay = FrameRelay{ .down = &down.writer, .gpa = std.testing.allocator };
    try relay.feed("data: {\"par");
    try std.testing.expectEqual(@as(usize, 0), down.written().len);
    try relay.feed("tial\":1}\n\n");
    try std.testing.expectEqualStrings("data: {\"partial\":1}\n\n", down.written());
    relay.deinit();
    down.deinit();
}

test "ready payload builder shape" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const engines = try loadEngines(alloc, "{\"engines\": {\"spark\": {\"url\": \"http://127.0.0.1:8090\", \"model\": \"swift-g32\"}, \"bare\": {\"url\": \"http://127.0.0.1:9\"}}}");
    const state = try readiness(alloc, &engines);
    try std.testing.expectEqualStrings(
        "{\"ready\":true,\"runnable\":[\"single:spark\"],\"engines\":2,\"engine_names\":[\"spark\",\"bare\"]}",
        try std.json.Stringify.valueAlloc(alloc, state, .{}),
    );
}

test "accessLineBody strips CR/LF from requester-controlled fields" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const body = try accessLineBody(alloc, .{
        .ts_us = 1_800_000_000 * 1_000_000,
        .method = "POST",
        .path = "/v1/chat/completions",
        .model = "m\nspoofed-admin admin=true",
        .engine = "spark\r",
        .status = 200,
        .wall_us = 42,
        .ttft_us = -1,
        .completion_toks = 0,
        .chunks = 0,
        .decode_tok_s = 0.0,
        .hit_rate = 0.0,
    });
    try std.testing.expect(std.mem.indexOfScalar(u8, body, '\n') == null);
    try std.testing.expect(std.mem.indexOfScalar(u8, body, '\r') == null);
    try std.testing.expect(std.mem.indexOf(u8, body, "model=m spoofed-admin admin=true") != null);
}

test "FrameRelay refuses a frame that never terminates" {
    var down = std.Io.Writer.Allocating.init(std.testing.allocator);
    var relay = FrameRelay{ .down = &down.writer, .gpa = std.testing.allocator, .max_frame_bytes = 64 };
    defer relay.deinit();
    defer down.deinit();
    const chunk = "data: no-boundary-ever-xxxx";
    var fed: usize = 0;
    while (fed < 128) : (fed += chunk.len) {
        relay.feed(chunk) catch |err| {
            try std.testing.expectEqual(error.FrameTooLarge, err);
            return;
        };
    }
    return error.TestExpectedError; // cap must fire before 128 bytes
}
// ------------------------------------------------- affinity + hot path ----
// PR: door-to-engine SSE hot-path speedup + opt-in prefix-hash affinity.

test "resolveAffinityPools pools only same-model engines, deduped and sorted" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // replica-b lists replica-a too (symmetric declaration) and unknown
    // names, mismatched models and duplicates must be skipped.
    const engines = try loadEngines(alloc, "{\"engines\": {" ++
        "\"replica-c\": {\"url\": \"http://127.0.0.1:8092\", \"model\": \"swift-g32\", \"replicas\": [\"replica-a\", \"replica-b\"]}, " ++
        "\"replica-a\": {\"url\": \"http://127.0.0.1:8090\", \"model\": \"swift-g32\", \"replicas\": [\"replica-b\", \"replica-c\", \"ghost\", \"replica-a\", \"other-model\"]}, " ++
        "\"replica-b\": {\"url\": \"http://127.0.0.1:8091\", \"model\": \"swift-g32\", \"replicas\": [\"replica-a\"]}, " ++
        "\"other-model\": {\"url\": \"http://127.0.0.1:8093\", \"model\": \"qwen3\", \"replicas\": [\"replica-a\"]}}}");
    try resolveAffinityPools(alloc, &engines);
    const a = engines.find_by_name("replica-a").?;
    const b = engines.find_by_name("replica-b").?;
    const c = engines.find_by_name("replica-c").?;
    try std.testing.expectEqual(@as(usize, 3), a.pool.len);
    try std.testing.expectEqual(@as(usize, 3), b.pool.len);
    try std.testing.expectEqual(@as(usize, 3), c.pool.len);
    // other-model's only replica serves a different model: pinned-only.
    try std.testing.expectEqual(@as(usize, 0), engines.find_by_name("other-model").?.pool.len);
    // Every member computes the same sorted pool, so the pick cannot
    // depend on which entry the model id happened to match.
    for ([_]*const Engine{ a, b, c }) |e| {
        try std.testing.expect(e.pool[0] == a and e.pool[1] == b and e.pool[2] == c);
    }
}

test "pinned routing wins without a pool and with no parsed body" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // solo declares nothing and nobody declares it: same model, but
    // pinned-only. Its alias routes to it, the way real routes do.
    const engines = try loadEngines(alloc, "{\"engines\": {" ++
        "\"pin\": {\"url\": \"http://127.0.0.1:8090\", \"model\": \"m\", \"replicas\": [\"alt\"]}, " ++
        "\"alt\": {\"url\": \"http://127.0.0.1:8091\", \"model\": \"m\"}, " ++
        "\"solo\": {\"url\": \"http://127.0.0.1:8092\", \"model\": \"m\", \"aliases\": [\"solo-alias\"]}}}");
    try resolveAffinityPools(alloc, &engines);
    const pin = engines.find_by_name("pin").?;
    const alt = engines.find_by_name("alt").?;
    const solo = engines.find_by_name("solo").?;
    // pin and alt form one component; solo stays out of it.
    try std.testing.expectEqual(@as(usize, 2), pin.pool.len);
    try std.testing.expectEqual(@as(usize, 2), alt.pool.len);
    try std.testing.expectEqual(@as(usize, 0), solo.pool.len);
    // No parsed body (a hypothetical parse failure) cannot afford a pick:
    // the pinned engine answers.
    const r = try resolveRouteAffinity(alloc, &engines, "m", true, null);
    try std.testing.expectEqualStrings("pin", r.engine_name);
    try std.testing.expectEqualStrings("http://127.0.0.1:8090/v1/chat/completions", r.url);
    const r2 = try resolveRouteAffinity(alloc, &engines, "m", false, null);
    try std.testing.expectEqualStrings("http://127.0.0.1:8090/v1/completions", r2.url);
    // An id that first-matches the unaffiliated engine is pinned even
    // with a parsed body: no pool, no affinity.
    const body = try std.json.parseFromSliceLeaky(std.json.Value, alloc, "{\"model\":\"solo-alias\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
    const r4 = try resolveRouteAffinity(alloc, &engines, "solo-alias", true, body.object);
    try std.testing.expectEqualStrings("solo", r4.engine_name);
    try std.testing.expectEqualStrings("m", r4.wire_model);
    // And the plain pinned entry point is unchanged.
    const r3 = try resolveRoute(alloc, &engines, "m", true);
    try std.testing.expectEqualStrings("pin", r3.engine_name);
}

test "prefix-hash affinity is deterministic, pooled, and stable across turns" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const engines = try loadEngines(alloc, "{\"engines\": {" ++
        "\"pin\": {\"url\": \"http://127.0.0.1:8090\", \"model\": \"m\", \"replicas\": [\"r2\", \"r3\"]}, " ++
        "\"r2\": {\"url\": \"http://127.0.0.1:8091\", \"model\": \"m\", \"replicas\": [\"pin\", \"r3\"]}, " ++
        "\"r3\": {\"url\": \"http://127.0.0.1:8092\", \"model\": \"m\", \"replicas\": [\"pin\", \"r2\"]}}}");
    try resolveAffinityPools(alloc, &engines);
    const turn1 = "{\"model\":\"m\",\"stream\":true,\"messages\":[{\"role\":\"system\",\"content\":\"You are a helpful assistant.\"},{\"role\":\"user\",\"content\":\"question one\"}]}";
    const turn2 = "{\"model\":\"m\",\"stream\":true,\"messages\":[{\"role\":\"system\",\"content\":\"You are a helpful assistant.\"},{\"role\":\"user\",\"content\":\"question one\"},{\"role\":\"assistant\",\"content\":\"answer\"},{\"role\":\"user\",\"content\":\"follow-up\"}]}";
    const t1 = try std.json.parseFromSliceLeaky(std.json.Value, alloc, turn1, .{});
    const t2 = try std.json.parseFromSliceLeaky(std.json.Value, alloc, turn2, .{});
    const anchor = "{\"model\":\"m\",\"stream\":true,\"messages\":[{\"role\":\"system\",\"content\":\"You are a helpful assistant.\"},{\"role\":\"user\",\"content\":\"different conversation\"}]}";
    const anc = try std.json.parseFromSliceLeaky(std.json.Value, alloc, anchor, .{});
    // Sampling params and trailing turns never change the pick.
    const varied = "{\"stream\":false,\"temperature\":0.9,\"model\":\"m\",\"messages\":[{\"role\":\"system\",\"content\":\"You are a helpful assistant.\"},{\"role\":\"user\",\"content\":\"question one\"}]}";
    const vard = try std.json.parseFromSliceLeaky(std.json.Value, alloc, varied, .{});
    const r1 = try resolveRouteAffinity(alloc, &engines, "m", true, t1.object);
    const r1b = try resolveRouteAffinity(alloc, &engines, "m", true, t1.object);
    const r2 = try resolveRouteAffinity(alloc, &engines, "m", true, t2.object);
    const rv = try resolveRouteAffinity(alloc, &engines, "m", true, vard.object);
    try std.testing.expectEqualStrings(r1.engine_name, r1b.engine_name);
    try std.testing.expectEqualStrings(r1.engine_name, r2.engine_name); // turn 2 keeps the anchor's replica
    try std.testing.expectEqualStrings(r1.engine_name, rv.engine_name); // params dropped from the key
    // A generic system prompt must not pin every chat to one replica:
    // chats sharing it but differing in the first user turn spread over
    // the pool. Sixteen distinct anchors have to reach more than one.
    var distinct = std.ArrayList([]const u8).empty;
    var seen_three = false;
    for (0..16) |k| {
        const chat = try std.fmt.allocPrint(alloc, "{{\"model\":\"m\",\"messages\":[{{\"role\":\"system\",\"content\":\"You are a helpful assistant.\"}},{{\"role\":\"user\",\"content\":\"distinct question {d}\"}}]}}", .{k});
        const parsed_chat = try std.json.parseFromSliceLeaky(std.json.Value, alloc, chat, .{});
        const rr = try resolveRouteAffinity(alloc, &engines, "m", true, parsed_chat.object);
        var already = false;
        for (distinct.items) |name| {
            if (std.mem.eql(u8, name, rr.engine_name)) already = true;
        }
        if (!already) try distinct.append(alloc, rr.engine_name);
        if (distinct.items.len == 3) seen_three = true;
    }
    try std.testing.expect(distinct.items.len >= 2);
    try std.testing.expect(seen_three); // distinct anchors do use multiple replicas
    const ra = try resolveRouteAffinity(alloc, &engines, "m", true, anc.object);
    try std.testing.expect(ra.engine == engines.find_by_name("pin").? or
        ra.engine == engines.find_by_name("r2").? or
        ra.engine == engines.find_by_name("r3").?);
    // The pick is a pool member and the wire model stays canonical.
    try std.testing.expectEqualStrings("m", ra.wire_model);
    // Completions prompts key on the bounded prompt prefix: a distinct
    // anchor is still deterministic and still a pool member.
    const comp_body = "{\"model\":\"m\",\"prompt\":\"completions anchor\"}";
    const comp = try std.json.parseFromSliceLeaky(std.json.Value, alloc, comp_body, .{});
    const pc = try resolveRouteAffinity(alloc, &engines, "m", false, comp.object);
    const pc2 = try resolveRouteAffinity(alloc, &engines, "m", false, comp.object);
    try std.testing.expectEqualStrings(pc.engine_name, pc2.engine_name);
    try std.testing.expect(pc.engine == engines.find_by_name("pin").? or
        pc.engine == engines.find_by_name("r2").? or
        pc.engine == engines.find_by_name("r3").?);
}

test "prefixAffinityHash keys on the anchor text and honors the budget" {
    const mk = struct {
        fn chat(a: std.mem.Allocator, content: []const u8) !std.json.ObjectMap {
            const s = try std.fmt.allocPrint(a, "{{\"messages\":[{{\"role\":\"user\",\"content\":{f}}}]}}", .{std.json.fmt(content, .{})});
            return (try std.json.parseFromSliceLeaky(std.json.Value, a, s, .{})).object;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const a1 = try mk.chat(alloc, "hello");
    const a2 = try mk.chat(alloc, "hello");
    const b1 = try mk.chat(alloc, "jello");
    try std.testing.expectEqual(prefixAffinityHash(a1, true), prefixAffinityHash(a2, true));
    try std.testing.expect(prefixAffinityHash(a1, true) != prefixAffinityHash(b1, true));
    // Content parts hash their text: a plain string and a parts array with
    // the same text are the same anchor.
    const parts = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hel\"},{\"type\":\"text\",\"text\":\"lo\"}]}]}";
    const pp = try std.json.parseFromSliceLeaky(std.json.Value, alloc, parts, .{});
    try std.testing.expectEqual(prefixAffinityHash(a1, true), prefixAffinityHash(pp.object, true));
    // Different image URLs are different anchors; same URL is the same one.
    const img1 = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAAA\"}}]}]}";
    const img2 = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,BBBB\"}}]}]}";
    const img_a = try std.json.parseFromSliceLeaky(std.json.Value, alloc, img1, .{});
    const img_b = try std.json.parseFromSliceLeaky(std.json.Value, alloc, img2, .{});
    try std.testing.expect(prefixAffinityHash(img_a.object, true) != prefixAffinityHash(img_b.object, true));
    // Completions: whole-string, string-array and token-array prompts of
    // the same anchor agree; different prompts differ.
    const p1 = "{\"prompt\":\"anchored prompt\"}";
    const p2 = "{\"prompt\":[\"anchored \",\"prompt\"]}";
    const p3 = "{\"prompt\":[1,2,3]}";
    const q1 = try std.json.parseFromSliceLeaky(std.json.Value, alloc, p1, .{});
    const q2 = try std.json.parseFromSliceLeaky(std.json.Value, alloc, p2, .{});
    const q3 = try std.json.parseFromSliceLeaky(std.json.Value, alloc, p3, .{});
    const h1 = prefixAffinityHash(q1.object, false);
    try std.testing.expectEqual(h1, prefixAffinityHash(q2.object, false));
    try std.testing.expect(h1 != prefixAffinityHash(q3.object, false));
    // A megabyte prompt costs the same bounded scan and is deterministic.
    const big = try alloc.alloc(u8, 1 << 20);
    @memset(big, 'x');
    const big1 = try mk.chat(alloc, big);
    const big2 = try mk.chat(alloc, big);
    try std.testing.expectEqual(prefixAffinityHash(big1, true), prefixAffinityHash(big2, true));
    // Missing anchor shapes all hash the empty anchor: one fixed pick,
    // still deterministic.
    const none = try std.json.parseFromSliceLeaky(std.json.Value, alloc, "{}", .{});
    try std.testing.expectEqual(prefixAffinityHash(none.object, true), prefixAffinityHash(none.object, false));
    // No user turn (system-only head): the head alone is the anchor, and
    // equal shapes hash equal across parses.
    const sys_body = "{\"messages\":[{\"role\":\"system\",\"content\":\"You are a helpful assistant.\"}]}";
    const sys_1 = try std.json.parseFromSliceLeaky(std.json.Value, alloc, sys_body, .{});
    const sys_2 = try std.json.parseFromSliceLeaky(std.json.Value, alloc, sys_body, .{});
    try std.testing.expectEqual(prefixAffinityHash(sys_1.object, true), prefixAffinityHash(sys_2.object, true));
    // A system prompt >= AFFINITY_PREFIX_BYTES exhausts the head budget but
    // must not starve the first user turn — the user turn gets its own
    // budget, so chats sharing the big system prompt still split by it.
    const sys_pad = try alloc.alloc(u8, 600);
    @memset(sys_pad, 's');
    const mkSys = struct {
        fn chat(a: std.mem.Allocator, sys: []const u8, user: []const u8) !std.json.ObjectMap {
            const s = try std.fmt.allocPrint(a, "{{\"messages\":[{{\"role\":\"system\",\"content\":{f}}},{{\"role\":\"user\",\"content\":{f}}}]}}", .{ std.json.fmt(sys, .{}), std.json.fmt(user, .{}) });
            return (try std.json.parseFromSliceLeaky(std.json.Value, a, s, .{})).object;
        }
    };
    const su_a = try mkSys.chat(alloc, sys_pad, "turn-A");
    const su_b = try mkSys.chat(alloc, sys_pad, "turn-B");
    const su_a2 = try mkSys.chat(alloc, sys_pad, "turn-A");
    try std.testing.expect(prefixAffinityHash(su_a, true) != prefixAffinityHash(su_b, true));
    try std.testing.expectEqual(prefixAffinityHash(su_a, true), prefixAffinityHash(su_a2, true));
    // A structured (parts-array) user turn after the head anchors on its
    // part text too, not only on plain string content.
    const sysp = "{\"messages\":[{\"role\":\"system\",\"content\":\"sys\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"part-1\"}]}]}";
    const sysq = "{\"messages\":[{\"role\":\"system\",\"content\":\"sys\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"part-2\"}]}]}";
    const sys_p = try std.json.parseFromSliceLeaky(std.json.Value, alloc, sysp, .{});
    const sys_q = try std.json.parseFromSliceLeaky(std.json.Value, alloc, sysq, .{});
    try std.testing.expect(prefixAffinityHash(sys_p.object, true) != prefixAffinityHash(sys_q.object, true));
}

test "forwardBody rewrites the model and injects route defaults without overriding the caller" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const body = "{ \"model\" : \"wire-m\" , \"stream\":true, \"messages\":[{\"role\":\"user\",\"content\":\"hi\"}], \"temperature\":0.2 }";
    // A different wire model is rewritten and the caller's stream flag and
    // temperature survive the round-trip.
    const out2 = try forwardBody(alloc, body, "other", null, false);
    const re2 = try std.json.parseFromSliceLeaky(std.json.Value, alloc, out2, .{});
    try std.testing.expectEqualStrings("other", re2.object.get("model").?.string);
    try std.testing.expect(re2.object.get("stream").?.bool);
    try std.testing.expectEqual(@as(f64, 0.2), re2.object.get("temperature").?.float);
    // Route defaults are injected when missing and never override the caller.
    const defaults_val = try std.json.parseFromSliceLeaky(std.json.Value, alloc, "{\"temperature\":0.7,\"enable_thinking\":false}", .{});
    const out3 = try forwardBody(alloc, body, "wire-m", defaults_val.object, false);
    const re3 = try std.json.parseFromSliceLeaky(std.json.Value, alloc, out3, .{});
    try std.testing.expectEqual(@as(f64, 0.2), re3.object.get("temperature").?.float);
    try std.testing.expect(!re3.object.get("enable_thinking").?.bool);
}

test "FrameRelay bulk feed is byte-exact against the per-byte reference across split feeds" {
    // The reference is the old per-byte loop, kept here as the contract:
    // identical buffers out, identical [DONE] stops, identical caps.
    const Reference = struct {
        down: *std.Io.Writer,
        gpa: std.mem.Allocator,
        done: bool = false,
        feed_buf: std.ArrayList(u8) = .empty,
        max_frame_bytes: usize,
        fn feed(self: *@This(), bytes: []const u8) !void {
            for (bytes) |c| {
                if (self.done) return;
                if (self.feed_buf.items.len >= self.max_frame_bytes) return error.FrameTooLarge;
                try self.feed_buf.append(self.gpa, c);
                if (c != '\n') continue;
                if (std.mem.endsWith(u8, self.feed_buf.items, "\n\n") or std.mem.endsWith(u8, self.feed_buf.items, "\n\r\n")) {
                    self.done = std.mem.startsWith(u8, self.feed_buf.items, "data:") and
                        std.mem.eql(u8, std.mem.trim(u8, self.feed_buf.items[5..], " \t\r\n"), "[DONE]");
                    try self.down.writeAll(self.feed_buf.items);
                    self.feed_buf.clearRetainingCapacity();
                }
            }
        }
    };
    const stream = "data: {\"a\":1}\n\n" ++ "data: {\"b\":2}\n\r\n" ++ "data: tail\n\n" ++ "data: [DONE]\n\n" ++ "ignored after done";
    // One-shot, 1-byte splits, and odd splits must all agree.
    const ones = [_]usize{ 1, 1, 1, 1, 1, 1, 1, 1 };
    const splits = [_][]const usize{ &.{stream.len}, &ones, &.{ 3, 5, 17, 40, 1, 9, 64 } };
    for (splits) |plan| {
        var d1 = std.Io.Writer.Allocating.init(std.testing.allocator);
        defer d1.deinit();
        var d2 = std.Io.Writer.Allocating.init(std.testing.allocator);
        defer d2.deinit();
        var relay = FrameRelay{ .down = &d1.writer, .gpa = std.testing.allocator };
        defer relay.deinit();
        var ref = Reference{ .down = &d2.writer, .gpa = std.testing.allocator, .max_frame_bytes = relay.max_frame_bytes };
        defer ref.feed_buf.deinit(std.testing.allocator);
        var at: usize = 0;
        var i: usize = 0;
        while (at < stream.len) : (i += 1) {
            const n = @min(plan[i % plan.len], stream.len - at);
            const chunk = stream[at .. at + n];
            try relay.feed(chunk);
            try ref.feed(chunk);
            at += n;
        }
        try std.testing.expectEqual(ref.done, relay.done);
        try std.testing.expectEqualSlices(u8, d2.written(), d1.written());
    }
    // The cap fires before any buffering on the zero-copy scan: an
    // oversized frame is rejected outright and feed_buf stays empty.
    var d3 = std.Io.Writer.Allocating.init(std.testing.allocator);
    defer d3.deinit();
    var relay2 = FrameRelay{ .down = &d3.writer, .gpa = std.testing.allocator, .max_frame_bytes = 8 };
    defer relay2.deinit();
    const oversized = "data: 1234567890\n\n";
    try std.testing.expectError(error.FrameTooLarge, relay2.feed(oversized));
    try std.testing.expectEqual(@as(usize, 0), relay2.feed_buf.items.len);
    // The buffered path refuses before appending a segment that would
    // pass the cap: no partial frame accumulates there either.
    try relay2.feed("data:");
    try std.testing.expectEqualStrings("data:", relay2.feed_buf.items);
    try std.testing.expectError(error.FrameTooLarge, relay2.feed(" 123456\n\n"));
    try std.testing.expectEqualStrings("data:", relay2.feed_buf.items);
}
