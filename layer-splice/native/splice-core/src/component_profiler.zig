const std = @import("std");
const os = @import("os_compat.zig");
const mailbox = @import("mailbox.zig");
const metacontroller = @import("metacontroller.zig");
const router = @import("component_router.zig");

pub const Component = enum(u8) {
    prefill = 0,
    attention = 1,
    dense_ffn = 2,
    moe_shared = 3,
    moe_routed = 4,
    draft = 5,
    sampler = 6,
    decode = 7,

    pub const COUNT = 8;
    pub fn name(self: Component) []const u8 {
        return switch (self) {
            .prefill => "prefill",
            .attention => "attention",
            .dense_ffn => "dense_ffn",
            .moe_shared => "moe_shared",
            .moe_routed => "moe_routed",
            .draft => "draft",
            .sampler => "sampler",
            .decode => "decode",
        };
    }
    pub fn parse(s: []const u8) ?Component {
        const info = @typeInfo(Component).@"enum";
        inline for (info.field_names, info.field_values) |field_name, value| {
            if (std.mem.eql(u8, s, field_name)) return @enumFromInt(value);
        }
        return null;
    }
};

pub const TimingStats = struct {
    samples: u16 = 0,
    p50_us: f32 = 0.0,
    p95_us: f32 = 0.0,
    jitter: f32 = 0.0,
    mem_mib: f32 = 0.0,

    const MAX_SAMPLES = 128;
    pub fn summarize(samples_us: []const u64, mem_mib: f32) TimingStats {
        if (samples_us.len == 0) return .{ .mem_mib = mem_mib };
        var vals: [MAX_SAMPLES]u64 = undefined;
        const n: usize = @min(samples_us.len, vals.len);
        @memcpy(vals[0..n], samples_us[0..n]);
        std.mem.sort(u64, vals[0..n], {}, std.sort.asc(u64));
        const p50 = vals[(n - 1) / 2];
        const p95i = (95 * (n - 1) + 99) / 100;
        const p95 = vals[p95i];
        const p50f: f32 = @floatFromInt(p50);
        return .{
            .samples = @intCast(n),
            .p50_us = p50f,
            .p95_us = @floatFromInt(p95),
            .jitter = if (p50f > 0.0) @as(f32, @floatFromInt(p95)) / p50f else 0.0,
            .mem_mib = mem_mib,
        };
    }
};

pub const EngineAdapter = enum(u8) { llamacpp, generic, strata, python, unknown };

pub const Engine = struct {
    name: []const u8,
    path: []const u8,
    adapter: EngineAdapter,
};

fn engineLess(_: void, a: Engine, b: Engine) bool {
    if (a.adapter != b.adapter) return @intFromEnum(a.adapter) < @intFromEnum(b.adapter);
    return std.mem.order(u8, a.name, b.name) == .lt;
}

fn classifyEngine(name: []const u8) ?EngineAdapter {
    if (!std.mem.startsWith(u8, name, "ls-worker-") and !std.mem.startsWith(u8, name, "worker_")) return null;
    if (std.mem.indexOf(u8, name, "llamacpp") != null or
        std.mem.indexOf(u8, name, "ollama") != null or
        std.mem.indexOf(u8, name, "sandrune") != null) return .llamacpp;
    if (std.mem.indexOf(u8, name, "strata") != null) return .strata;
    if (std.mem.endsWith(u8, name, ".py")) return .python;
    if (std.mem.startsWith(u8, name, "ls-worker-")) return .generic;
    return .python;
}

pub fn discoverEngines(alloc: std.mem.Allocator, io: std.Io, dir_path: []const u8) ![]Engine {
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    var out = std.ArrayList(Engine).empty;
    errdefer freeEngines(alloc, out.items);
    while (try it.next(io)) |ent| {
        const adapter = classifyEngine(ent.name) orelse continue;
        if (ent.kind != .file and ent.kind != .sym_link) continue;
        const path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ dir_path, ent.name });
        errdefer alloc.free(path);
        std.Io.Dir.accessAbsolute(io, path, .{ .execute = true }) catch {
            alloc.free(path);
            continue;
        };
        try out.append(alloc, .{
            .name = try alloc.dupe(u8, ent.name),
            .path = path,
            .adapter = adapter,
        });
    }
    const items = try out.toOwnedSlice(alloc);
    std.mem.sort(Engine, items, {}, engineLess);
    return items;
}

pub fn freeEngines(alloc: std.mem.Allocator, engines: []Engine) void {
    for (engines) |e| {
        alloc.free(e.name);
        alloc.free(e.path);
    }
    alloc.free(engines);
}

pub const HardwareProfile = struct {
    engine_name: []const u8,
    engine_path: []const u8,
    model_id: []const u8,
    components: [Component.COUNT]TimingStats,

    pub fn init(engine_name: []const u8, engine_path: []const u8, model_id: []const u8) HardwareProfile {
        return .{
            .engine_name = engine_name,
            .engine_path = engine_path,
            .model_id = model_id,
            .components = @splat(.{}),
        };
    }

    pub fn get(self: *const HardwareProfile, c: Component) TimingStats {
        return self.components[@intFromEnum(c)];
    }

    pub fn set(self: *HardwareProfile, c: Component, s: TimingStats) void {
        self.components[@intFromEnum(c)] = s;
    }

    fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
        try w.writeByte('"');
        for (s) |ch| switch (ch) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => if (ch < 0x20) try w.print("\\u{x:0>4}", .{ch}) else try w.writeByte(ch),
        };
        try w.writeByte('"');
    }

    pub fn save(self: *const HardwareProfile, alloc: std.mem.Allocator, io: std.Io, path: []const u8) !void {
        var out = std.Io.Writer.Allocating.init(alloc);
        defer out.deinit();
        const w = &out.writer;
        try w.writeAll("{\"version\":1,\"engine_name\":");
        try writeJsonString(w, self.engine_name);
        try w.writeAll(",\"engine_path\":");
        try writeJsonString(w, self.engine_path);
        try w.writeAll(",\"model_id\":");
        try writeJsonString(w, self.model_id);
        try w.writeAll(",\"components\":{");
        const info = @typeInfo(Component).@"enum";
        inline for (info.field_names, 0..) |name, i| {
            if (i > 0) try w.writeByte(',');
            try w.print("\"{s}\":{{\"samples\":{d},\"p50_us\":{d:.3},\"p95_us\":{d:.3},\"jitter\":{d:.6},\"mem_mib\":{d:.3}}}", .{
                name,
                self.components[i].samples,
                self.components[i].p50_us,
                self.components[i].p95_us,
                self.components[i].jitter,
                self.components[i].mem_mib,
            });
        }
        try w.writeAll("}}");
        const tmp = try std.fmt.allocPrint(alloc, "{s}.tmp", .{path});
        defer alloc.free(tmp);
        const cwd = std.Io.Dir.cwd();
        try cwd.writeFile(io, .{ .sub_path = tmp, .data = out.written() });
        try std.Io.Dir.rename(cwd, tmp, cwd, path, io);
    }

    pub fn load(alloc: std.mem.Allocator, io: std.Io, path: []const u8) !HardwareProfile {
        const data = try std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(1024 * 1024));
        defer alloc.free(data);
        const File = struct {
            version: u32,
            engine_name: []const u8,
            engine_path: []const u8,
            model_id: []const u8,
            components: std.json.ArrayHashMap(TimingStats),
        };
        const parsed = try std.json.parseFromSlice(File, alloc, data, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const f = parsed.value;
        if (f.version != 1) return error.UnsupportedProfile;
        const name = try alloc.dupe(u8, f.engine_name);
        errdefer alloc.free(name);
        const engine = try alloc.dupe(u8, f.engine_path);
        errdefer alloc.free(engine);
        var profile = HardwareProfile.init(name, engine, try alloc.dupe(u8, f.model_id));
        var it = f.components.map.iterator();
        while (it.next()) |kv| {
            const comp = Component.parse(kv.key_ptr.*) orelse continue;
            profile.set(comp, kv.value_ptr.*);
        }
        return profile;
    }

    pub fn deinit(self: *HardwareProfile, alloc: std.mem.Allocator) void {
        alloc.free(self.engine_name);
        alloc.free(self.engine_path);
        alloc.free(self.model_id);
        self.* = undefined;
    }

    /// The profile measures the primary, not an unprobed alternate.
    pub fn seedComponentRouter(self: *const HardwareProfile, r: *router.ComponentRouter) void {
        inline for (@typeInfo(router.Component).@"enum".field_names, 0..) |name, i| {
            const s = self.get(@field(Component, name));
            if (r.n_arms[i] != 0 and s.samples > 0 and s.p50_us > 0) {
                const arm = &r.arms[i][0];
                const reward = 1e6 / s.p50_us;
                if (arm.pulls == 0 and std.math.isFinite(reward)) {
                    arm.reward_ema = reward;
                    arm.pulls = 1;
                    r.bandit[i].total_pulls += 1;
                }
            }
        }
    }

    /// Translate only measured component costs into arm priors. Unmeasured
    /// actions stay cold; no assumed acceptance rate or hardware class enters.
    pub fn seedOnlineBandit(self: *const HardwareProfile, bandit: *metacontroller.OnlineBandit) void {
        if (bandit.rounds != 0) return; // restored state already contains its priors
        // Old profiles have only a sampler residual, not a whole-token cost.
        const mono = self.get(.decode);
        if (mono.samples == 0 or mono.p50_us <= 0) return;
        const seedArm = struct {
            fn seed(b: *metacontroller.OnlineBandit, action: usize, reward: f32) void {
                if (action >= metacontroller.OnlineBandit.N_ARMS or !std.math.isFinite(reward) or reward <= 0.0) return;
                b.rew[action] += reward;
                b.cnt[action] += 1.0;
                b.rounds += 1;
            }
        }.seed;
        seedArm(bandit, 0, 1e6 / mono.p50_us);
        const draft = self.get(.draft);
        if (draft.samples > 0 and draft.p50_us > 0.0) {
            const r = 1e6 / (mono.p50_us + draft.p50_us);
            for (1..13) |a| seedArm(bandit, a, r);
            seedArm(bandit, 14, r);
        } else {
            seedArm(bandit, 13, 1e6 / mono.p50_us);
        }
    }
};

pub const CapabilityManifest = struct {
    n_layers: u32 = 0,
    n_embd: u32 = 0,
    n_vocab: u32 = 0,
    moe: bool = false,
    attn: bool = false,
    mlp: bool = false,
    shared_expert: bool = false,
    routed_experts: bool = false,
    draft: bool = false,
    sample: bool = false,

    pub fn parse(alloc: std.mem.Allocator, body: []const u8) !CapabilityManifest {
        const Report = struct {
            model: std.json.Value = .null,
            capabilities: CapabilityManifest = .{},
        };
        const opts = std.json.ParseOptions{ .ignore_unknown_fields = true };
        const parsed = try std.json.parseFromSlice(Report, alloc, body, opts);
        defer parsed.deinit();
        var m = parsed.value.capabilities;
        // MLX reports a model path, not the llama.cpp model-shape object.
        if (parsed.value.model == .object) {
            const shape = try std.json.parseFromValueLeaky(CapabilityManifest, alloc, parsed.value.model, opts);
            m.n_layers = shape.n_layers;
            m.n_embd = shape.n_embd;
            m.n_vocab = shape.n_vocab;
            m.moe = shape.moe;
        }
        return m;
    }

    pub fn supports(self: CapabilityManifest, comp: Component) bool {
        return switch (comp) {
            .prefill, .decode => true,
            .attention => self.attn,
            .dense_ffn => self.mlp and !self.moe,
            .moe_shared => self.shared_expert,
            .moe_routed => self.routed_experts or (self.mlp and self.moe),
            .draft => self.draft,
            .sampler => self.sample,
        };
    }
};

pub const ProbeOptions = struct {
    engine_dir: []const u8,
    model_path: []const u8,
    model_id: ?[]const u8 = null,
    samples: usize = 5,
    warmups: usize = 1,
    draft_k: u32 = 4,
    prompt_ids: []const u32 = &.{ 9707, 11, 1879, 330 },
    threads: ?u32 = null,
    n_gpu_layers: ?i32 = null,
    n_layers: ?u32 = null,
};

const SampleBuf = struct {
    data: [TimingStats.MAX_SAMPLES]u64 = undefined,
    len: usize = 0,

    fn push(self: *SampleBuf, us: u64) void {
        if (self.len < self.data.len) {
            self.data[self.len] = us;
            self.len += 1;
        }
    }

    fn slice(self: *const SampleBuf) []const u64 {
        return self.data[0..self.len];
    }
};

const FullStageResult = struct {
    manifest: CapabilityManifest,
    prefill: SampleBuf = .{},
    draft: SampleBuf = .{},
    decode: SampleBuf = .{},
    mem_mib: f32 = 0.0,
};

const WorkerRun = struct {
    session: []u8,
    report_path: ?[]u8,
    child: std.process.Child,
    in: *mailbox.Channel,
    out: *mailbox.Channel,

    fn deinit(self: *WorkerRun, alloc: std.mem.Allocator, io: std.Io) void {
        var dir_buf: [mailbox.lsp1.LSP1_PATH_MAX]u8 = undefined;
        const dir = mailbox.sessionDir(&dir_buf, self.session) catch null;
        const sess_dir = if (dir) |d| alloc.dupe(u8, d) catch null else null;
        defer if (sess_dir) |d| alloc.free(d);
        self.child.kill(io);
        self.in.close();
        self.out.close();
        alloc.destroy(self.in);
        alloc.destroy(self.out);
        alloc.free(self.session);
        if (self.report_path) |p| alloc.free(p);
        if (sess_dir) |d| std.Io.Dir.cwd().deleteTree(io, d) catch {};
        self.* = undefined;
    }
};

var probe_serial: u32 = 0;

fn nowUs() i128 {
    return os.nowUs();
}

fn attachChannel(alloc: std.mem.Allocator, session: []const u8, name: []const u8) !*mailbox.Channel {
    var pbuf: [mailbox.lsp1.LSP1_PATH_MAX]u8 = undefined;
    const path = try mailbox.channelPath(&pbuf, session, name);
    const pz = try alloc.dupeSentinel(u8, path, 0);
    defer alloc.free(pz);
    const ch = try alloc.create(mailbox.Channel);
    errdefer alloc.destroy(ch);
    ch.* = try mailbox.Channel.open(pz, false, 30.0);
    return ch;
}

fn startWorker(
    alloc: std.mem.Allocator,
    io: std.Io,
    engine: Engine,
    opts: ProbeOptions,
    label: []const u8,
    layers: []const u8,
    parts: ?[]const u8,
    last: bool,
    want_report: bool,
) !WorkerRun {
    probe_serial += 1;
    const pid = os.getpid();
    const session = try std.fmt.allocPrint(alloc, "prof-{d}-{d}-{s}", .{ pid, probe_serial, label });
    errdefer alloc.free(session);
    const out_spec = if (last) "in:u32:1x512;out:u32:1x512" else "in:u32:1x512;out:fp32:1x1x65536";
    try mailbox.createChannelsSpec(alloc, session, out_spec);

    var tbuf: [256]u8 = undefined;
    const report_path = if (want_report)
        try std.fmt.allocPrint(alloc, "{s}/component-profiler-report-{d}-{d}.json", .{ os.tempDir(&tbuf), pid, probe_serial })
    else
        null;
    errdefer if (report_path) |p| alloc.free(p);

    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(alloc);
    try argv.appendSlice(alloc, &.{
        engine.path,
        "--model", opts.model_path,
        "--layers", layers,
        "--first",
        "--session", session,
        "--chan-in", "in",
        "--chan-out", "out",
    });
    if (last) try argv.append(alloc, "--last");
    if (parts) |p| try argv.appendSlice(alloc, &.{ "--parts", p });
    if (report_path) |p| try argv.appendSlice(alloc, &.{ "--report", p });
    var dir_buf: [mailbox.lsp1.LSP1_PATH_MAX]u8 = undefined;
    const dir = try mailbox.sessionDir(&dir_buf, session);
    errdefer std.Io.Dir.cwd().deleteTree(io, dir) catch {};
    const ready = try std.fmt.allocPrintSentinel(alloc, "{s}/ready", .{dir}, 0);
    defer alloc.free(ready);
    os.unlink(ready);
    try argv.appendSlice(alloc, &.{ "--ready-file", ready });
    var threads: [16]u8 = undefined;
    var gpu: [16]u8 = undefined;
    if (engine.adapter != .python) {
        if (opts.threads) |n| try argv.appendSlice(alloc, &.{ "--threads", try std.fmt.bufPrint(&threads, "{d}", .{n}) });
        if (opts.n_gpu_layers) |n| try argv.appendSlice(alloc, &.{ "--n-gpu-layers", try std.fmt.bufPrint(&gpu, "{d}", .{n}) });
    }

    var child = try std.process.spawn(io, .{
        .argv = argv.items,
        .stdin = .ignore,
        .stdout = .inherit,
        .stderr = .inherit,
        .request_resource_usage_statistics = true,
    });
    errdefer child.kill(io);
    try mailbox.waitReady(&child, ready, 60);
    const in = try attachChannel(alloc, session, "in");
    errdefer {
        in.close();
        alloc.destroy(in);
    }
    const out = try attachChannel(alloc, session, "out");
    errdefer {
        out.close();
        alloc.destroy(out);
    }
    return .{
        .session = session,
        .report_path = report_path,
        .child = child,
        .in = in,
        .out = out,
    };
}

fn finishWorker(io: std.Io, run: *WorkerRun) !f32 {
    const term = try run.child.wait(io);
    if (!term.success()) return error.WorkerFailed;
    if (run.child.resource_usage_statistics.getMaxRss()) |bytes| {
        return @as(f32, @floatFromInt(bytes)) / (1024.0 * 1024.0);
    }
    return 0.0;
}

fn feedIds(ch: *mailbox.Channel, ids: []const u32, flags: u32, end: bool) !void {
    ch.produce_deadline_us = nowUs() + 60_000_000;
    const bytes = std.mem.sliceAsBytes(ids);
    _ = try ch.produce(bytes, .{ 1, @intCast(ids.len), 0 }, flags, end);
}

fn resetWorker(ch: *mailbox.Channel) !void {
    const rst = [_]u32{0xFFFFFFFF};
    try feedIds(ch, &rst, mailbox.FLAG_RESET | mailbox.FLAG_COMMIT, false);
}

fn consumeTimed(ch: *mailbox.Channel, started_us: i128, timeout_s: f64) !u64 {
    try ch.wait(timeout_s);
    const dt = nowUs() - started_us;
    if (dt < 0 or dt > std.math.maxInt(u64)) return error.BadTiming;
    ch.ack();
    return @intCast(dt);
}

const TimedToken = struct { us: u64, token: u32 };

fn consumeTimedToken(ch: *mailbox.Channel, started_us: i128, timeout_s: f64) !TimedToken {
    try ch.wait(timeout_s);
    const dt = nowUs() - started_us;
    if (dt < 0 or dt > std.math.maxInt(u64)) return error.BadTiming;
    defer ch.ack();
    const rec = ch.peek();
    if (rec.dtype != mailbox.DTYPE_U32 or rec.nbytes < 4) return error.ProtocolViolation;
    const n = @as(usize, @intCast(rec.nbytes)) / 4;
    const words = @as([*]const u32, @ptrCast(@alignCast(rec.payload.ptr)))[0..n];
    return .{ .us = @intCast(dt), .token = words[n - 1] };
}

fn runFullStage(alloc: std.mem.Allocator, io: std.Io, engine: Engine, opts: ProbeOptions) !FullStageResult {
    var buf: [32]u8 = undefined;
    const layers = if (engine.adapter == .generic or engine.adapter == .python)
        try std.fmt.bufPrint(&buf, "0:{d}", .{opts.n_layers orelse return error.MissingLayerCount})
    else
        "0:-1";
    var run = try startWorker(alloc, io, engine, opts, "full", layers, null, true, true);
    defer run.deinit(alloc, io);
    var res = FullStageResult{ .manifest = .{} };
    const prompt = opts.prompt_ids;
    const n = @min(opts.samples, TimingStats.MAX_SAMPLES);
    const rounds = opts.warmups + n;
    for (0..rounds) |i| {
        const record = i >= opts.warmups;
        try resetWorker(run.in);
        var t0 = nowUs();
        try feedIds(run.in, prompt, 0, false);
        const prefill_tok = try consumeTimedToken(run.out, t0, 60.0);
        if (record) res.prefill.push(prefill_tok.us);
        var last = prefill_tok.token;

        if (opts.draft_k > 0 and engine.adapter == .llamacpp) {
            const draft_req = [_]u32{ last, opts.draft_k };
            t0 = nowUs();
            try feedIds(run.in, &draft_req, mailbox.FLAG_DRAFT, false);
            const draft_tok = try consumeTimedToken(run.out, t0, 60.0);
            if (record) res.draft.push(draft_tok.us);
            last = draft_tok.token;
        }

        const tok = [_]u32{last};
        t0 = nowUs();
        try feedIds(run.in, &tok, 0, i + 1 == rounds);
        const decode_tok = try consumeTimedToken(run.out, t0, 60.0);
        if (record) res.decode.push(decode_tok.us);
    }
    res.mem_mib = try finishWorker(io, &run);
    if (run.report_path) |p| {
        const data = std.Io.Dir.cwd().readFileAlloc(io, p, alloc, .limited(256 * 1024)) catch null;
        defer if (data) |d| alloc.free(d);
        if (data) |d| res.manifest = CapabilityManifest.parse(alloc, d) catch .{};
        std.Io.Dir.deleteFileAbsolute(io, p) catch {};
    }
    return res;
}

fn runPartStage(
    alloc: std.mem.Allocator,
    io: std.Io,
    engine: Engine,
    opts: ProbeOptions,
    label: []const u8,
    part: []const u8,
    n_layers: u32,
) !TimingStats {
    if (n_layers == 0) return error.MissingLayerCount;
    const layers = try std.fmt.allocPrint(alloc, "0:{d}", .{n_layers});
    defer alloc.free(layers);
    var run = try startWorker(alloc, io, engine, opts, label, layers, part, false, false);
    defer run.deinit(alloc, io);
    var samples = SampleBuf{};
    const n = @min(opts.samples, TimingStats.MAX_SAMPLES);
    const rounds = opts.warmups + n;
    for (0..rounds) |i| {
        const tok = [_]u32{opts.prompt_ids[opts.prompt_ids.len - 1]};
        const t0 = nowUs();
        try feedIds(run.in, &tok, 0, i + 1 == rounds);
        const us = try consumeTimed(run.out, t0, 60.0);
        if (i >= opts.warmups) samples.push(us);
    }
    const mem = try finishWorker(io, &run);
    return TimingStats.summarize(samples.slice(), mem);
}

/// Run the local-engine probe. Each stage is a fresh worker process, so the
/// model resident set is charged to the same engine each time and a failed
/// cut never contaminates the next measurement.
pub fn profileLocalEngines(alloc: std.mem.Allocator, io: std.Io, opts: ProbeOptions) ![]HardwareProfile {
    if (opts.samples == 0 or opts.prompt_ids.len == 0 or opts.n_layers == 0) return error.InvalidProbe;
    const engines = try discoverEngines(alloc, io, opts.engine_dir);
    defer freeEngines(alloc, engines);
    var profiles = std.ArrayList(HardwareProfile).empty;
    errdefer {
        for (profiles.items) |*p| p.deinit(alloc);
        profiles.deinit(alloc);
    }
    var probe = opts;
    for (engines) |engine| {
        const full = runFullStage(alloc, io, engine, probe) catch |err| {
            if (err == error.OutOfMemory) return err;
            std.debug.print("profile: skip {s}: {s}\n", .{ engine.name, @errorName(err) });
            continue;
        };
        if (full.manifest.n_layers > 0) probe.n_layers = full.manifest.n_layers;
        const name = if (std.mem.startsWith(u8, engine.name, "ls-worker-")) engine.name["ls-worker-".len..] else engine.name;
        const model_id = opts.model_id orelse opts.model_path;
        const id = try alloc.dupe(u8, name);
        errdefer alloc.free(id);
        const path = try alloc.dupe(u8, engine.path);
        errdefer alloc.free(path);
        const model = try alloc.dupe(u8, model_id);
        errdefer alloc.free(model);
        var profile = HardwareProfile.init(id, path, model);
        profile.set(.prefill, TimingStats.summarize(full.prefill.slice(), full.mem_mib));
        if (full.manifest.supports(.draft)) {
            profile.set(.draft, TimingStats.summarize(full.draft.slice(), full.mem_mib));
        }
        const n_layers = probe.n_layers orelse 0;
        if (full.manifest.supports(.attention)) {
            const stats = runPartStage(alloc, io, engine, opts, "attn", "attn", n_layers) catch TimingStats{};
            if (stats.samples > 0) profile.set(.attention, stats);
        }
        if (full.manifest.supports(.moe_shared)) {
            const stats = runPartStage(alloc, io, engine, opts, "moe-shared", "shared_expert", n_layers) catch TimingStats{};
            if (stats.samples > 0) profile.set(.moe_shared, stats);
        }
        if (full.manifest.supports(.moe_routed)) {
            const part = if (full.manifest.routed_experts) "routed_experts" else "mlp";
            const stats = runPartStage(alloc, io, engine, opts, "moe-routed", part, n_layers) catch TimingStats{};
            if (stats.samples > 0) profile.set(.moe_routed, stats);
        } else if (full.manifest.supports(.dense_ffn)) {
            const stats = runPartStage(alloc, io, engine, opts, "mlp", "mlp", n_layers) catch TimingStats{};
            if (stats.samples > 0) profile.set(.dense_ffn, stats);
        }
        const decode = TimingStats.summarize(full.decode.slice(), full.mem_mib);
        profile.set(.decode, decode);
        if (full.manifest.supports(.sampler)) {
            const attn = profile.get(.attention).p50_us;
            const ffn = if (full.manifest.moe)
                profile.get(.moe_routed).p50_us + profile.get(.moe_shared).p50_us
            else
                profile.get(.dense_ffn).p50_us;
            const p50 = @max(0.0, decode.p50_us - attn - ffn);
            const p95 = @max(0.0, decode.p95_us - attn - ffn);
            profile.set(.sampler, .{
                .samples = decode.samples,
                .p50_us = p50,
                .p95_us = p95,
                .jitter = if (p50 > 0.0) p95 / p50 else 0.0,
                .mem_mib = decode.mem_mib,
            });
        }
        try profiles.append(alloc, profile);
    }
    if (profiles.items.len == 0) return error.NoSupportedEngine;
    return profiles.toOwnedSlice(alloc);
}

const Completion = struct { elapsed_us: u64, tokens: u32, text: []const u8 };
const ServingProfile = struct { samples: [3]Completion, us_per_token: u64 };
const probe_tokens = 16;

fn servingProfile(samples: [3]Completion) !ServingProfile {
    var costs: [3]u64 = undefined;
    for (samples, &costs) |s, *cost| {
        if (s.tokens == 0 or s.tokens > probe_tokens or s.elapsed_us == 0 or
            std.mem.trim(u8, s.text, " \r\n\t").len == 0) return error.InvalidCompletion;
        cost.* = @max(1, s.elapsed_us / s.tokens);
    }
    std.mem.sort(u64, &costs, {}, std.sort.asc(u64));
    return .{ .samples = samples, .us_per_token = costs[1] };
}

/// Measure the same public API for a standalone engine and a complete Splice plan.
/// Include prefill, sampling, detokenization and framing, but not model loading.
pub fn profileHttp(alloc: std.mem.Allocator, io: std.Io, port: u16) !ServingProfile {
    var client: std.http.Client = .{ .allocator = alloc, .io = io };
    defer client.deinit();
    const url = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}/v1/completions", .{port});
    const prompts = [_][]const u8{
        "Once upon a time", // warmup
        "The first step in baking a loaf of bread is",
        "When sunlight passes through a prism, the light",
        "On a quiet morning the train left the station and",
    };
    var samples: [3]Completion = undefined;
    for (prompts, 0..) |prompt, i| {
        const payload = try std.json.Stringify.valueAlloc(alloc, .{
            .prompt = prompt, .max_tokens = probe_tokens, .temperature = 0, .cache_prompt = false,
        }, .{});
        var body = std.Io.Writer.Allocating.init(alloc);
        const start = nowUs();
        const res = try client.fetch(.{
            .location = .{ .url = url },
            .payload = payload,
            .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }},
            .response_writer = &body.writer,
        });
        const elapsed = nowUs() - start;
        if (res.status != .ok or elapsed <= 0) return error.InvalidCompletion;
        const reply = try std.json.parseFromSliceLeaky(struct {
            choices: []const struct { text: []const u8 },
            usage: struct { completion_tokens: u32 },
        }, alloc, body.written(), .{ .ignore_unknown_fields = true });
        if (reply.choices.len != 1) return error.InvalidCompletion;
        if (i != 0) samples[i - 1] = .{
            .elapsed_us = @intCast(elapsed),
            .tokens = reply.usage.completion_tokens,
            .text = reply.choices[0].text,
        };
    }
    return servingProfile(samples);
}

/// Longest prompt compared with the native pace: one prompt batch of the worker. A longer one
/// slows generation on every engine.
pub const floor_prompt_max = 512;

/// Whether a completed response took at least the native pace; a tie favors direct. The pace is
/// the whole wall time of profileHttp's requests, about 10 prompt tokens for 16 generated ones.
/// Reading a prompt that outweighs its answer would count as slow generation, so those are skipped.
pub fn slowerThanNative(native_us_per_token: u64, elapsed_us: u64, n_prompt: usize, tokens: usize) bool {
    if (native_us_per_token == 0 or tokens < probe_tokens or n_prompt > @min(tokens, floor_prompt_max)) return false;
    return elapsed_us >= @as(u128, native_us_per_token) * tokens;
}

test "native floor uses complete HTTP token cost, not peak worker throughput" {
    const p = try servingProfile(.{
        .{ .elapsed_us = 32000, .tokens = 16, .text = "a" },
        .{ .elapsed_us = 12000, .tokens = 8, .text = "b" },
        .{ .elapsed_us = 80000, .tokens = 16, .text = "c" },
    });
    try std.testing.expectEqual(@as(u64, 2000), p.us_per_token);
    var invalid = p.samples;
    invalid[0].text = "  ";
    try std.testing.expectError(error.InvalidCompletion, servingProfile(invalid));
    invalid[0].text = "a";
    invalid[1].tokens = 0;
    try std.testing.expectError(error.InvalidCompletion, servingProfile(invalid));
}

test "native handoff on tie or live slowdown, with no unmeasured floor" {
    try std.testing.expect(!slowerThanNative(0, 1000000, 10, 16));
    try std.testing.expect(!slowerThanNative(2000, 1000000, 0, 0));
    try std.testing.expect(!slowerThanNative(2000, 31999, 10, 16));
    try std.testing.expect(slowerThanNative(2000, 32000, 10, 16));
}

test "a prompt that outweighs its answer is not compared with the native pace" {
    try std.testing.expect(!slowerThanNative(2000, 1000000, 10, probe_tokens - 1));
    try std.testing.expect(!slowerThanNative(2000, 1000000, 17, 16));
    try std.testing.expect(slowerThanNative(2000, 1000000, 16, 16));
    try std.testing.expect(slowerThanNative(2000, 10000000, floor_prompt_max, 1024));
    try std.testing.expect(!slowerThanNative(2000, 10000000, floor_prompt_max + 1, 1024));
}

test "component stats summarize p50 p95 jitter and memory" {
    const samples = [_]u64{ 300, 100, 200, 130, 140, 110, 120 };
    const s = TimingStats.summarize(&samples, 42.5);
    try std.testing.expectEqual(@as(u16, 7), s.samples);
    try std.testing.expectApproxEqAbs(@as(f32, 130.0), s.p50_us, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 300.0), s.p95_us, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 300.0 / 130.0), s.jitter, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 42.5), s.mem_mib, 1e-4);
}

test "engine discovery finds only executable local workers" {
    const alloc = std.testing.allocator;
    var th = std.Io.Threaded.init(alloc, .{});
    defer th.deinit();
    const io = th.io();

    var tbuf: [256]u8 = undefined;
    const root = try std.fmt.allocPrint(alloc, "{s}/component-profiler-test-{d}", .{ os.tempDir(&tbuf), os.getpid() });
    defer alloc.free(root);
    const cwd = std.Io.Dir.cwd();
    cwd.deleteTree(io, root) catch {};
    defer cwd.deleteTree(io, root) catch {};
    try cwd.createDirPath(io, root);

    const llama = try std.fmt.allocPrint(alloc, "{s}/ls-worker-llamacpp", .{root});
    defer alloc.free(llama);
    const generic = try std.fmt.allocPrint(alloc, "{s}/ls-worker-generic", .{root});
    defer alloc.free(generic);
    const stray = try std.fmt.allocPrint(alloc, "{s}/not-a-worker", .{root});
    defer alloc.free(stray);
    const nonexec = try std.fmt.allocPrint(alloc, "{s}/ls-worker-strata", .{root});
    defer alloc.free(nonexec);

    for ([_][]const u8{ llama, generic, stray, nonexec }) |path| {
        try cwd.writeFile(io, .{ .sub_path = path, .data = "#!/bin/sh\nexit 0\n" });
    }
    try cwd.setFilePermissions(io, llama, .executable_file, .{});
    try cwd.setFilePermissions(io, generic, .executable_file, .{});
    try cwd.setFilePermissions(io, stray, .executable_file, .{});

    const engines = try discoverEngines(alloc, io, root);
    defer freeEngines(alloc, engines);
    try std.testing.expectEqual(@as(usize, 2), engines.len);
    // Discover the self-describing engine first: generic workers need a concrete hi.
    try std.testing.expectEqual(EngineAdapter.llamacpp, engines[0].adapter);
    try std.testing.expectEqual(EngineAdapter.generic, engines[1].adapter);
    try std.testing.expectError(error.NoSupportedEngine, profileLocalEngines(alloc, io, .{
        .engine_dir = root,
        .model_path = "missing.gguf",
    }));
}

test "hardware profile persists atomically and round-trips" {
    const alloc = std.testing.allocator;
    var th = std.Io.Threaded.init(alloc, .{});
    defer th.deinit();
    const io = th.io();

    var profile = HardwareProfile.init("llamacpp", "/engines/ls-worker-llamacpp", "qwen3-0.6b");
    profile.components[@intFromEnum(Component.prefill)] = .{ .samples = 5, .p50_us = 1200.0, .p95_us = 1500.0, .jitter = 1.25, .mem_mib = 900.0 };
    profile.components[@intFromEnum(Component.attention)] = .{ .samples = 5, .p50_us = 80.0, .p95_us = 95.0, .jitter = 1.1875, .mem_mib = 900.0 };

    var tbuf: [256]u8 = undefined;
    const path = try std.fmt.allocPrint(alloc, "{s}/component-profile-{d}.json", .{ os.tempDir(&tbuf), os.getpid() });
    defer alloc.free(path);
    defer std.Io.Dir.deleteFileAbsolute(io, path) catch {};
    const tmp_path = try std.fmt.allocPrint(alloc, "{s}.tmp", .{path});
    defer alloc.free(tmp_path);
    defer std.Io.Dir.deleteFileAbsolute(io, tmp_path) catch {};

    try profile.save(alloc, io, path);
    var loaded = try HardwareProfile.load(alloc, io, path);
    defer loaded.deinit(alloc);
    try std.testing.expectEqualStrings("llamacpp", loaded.engine_name);
    try std.testing.expectApproxEqAbs(@as(f32, 1200.0), loaded.get(.prefill).p50_us, 1e-4);
    try std.testing.expectEqual(@as(u16, 0), loaded.get(.moe_routed).samples);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data =
        \\{"version":2,"engine_name":"llamacpp","engine_path":"worker","model_id":"q","components":{}}
    });
    try std.testing.expectError(error.UnsupportedProfile, HardwareProfile.load(alloc, io, path));
}

test "whole decode, not a 29us sampler residual, seeds the monolith" {
    var profile = HardwareProfile.init("llamacpp", "worker", "qwen");
    profile.set(.sampler, .{ .samples = 5, .p50_us = 29 });
    var cold = metacontroller.OnlineBandit{};
    profile.seedOnlineBandit(&cold);
    try std.testing.expectEqual(@as(f32, 0), cold.cnt[0]);
    const decode = Component.parse("decode") orelse return error.MissingDecode;
    profile.set(decode, .{ .samples = 5, .p50_us = 20000 });
    var seeded = metacontroller.OnlineBandit{};
    profile.seedOnlineBandit(&seeded);
    try std.testing.expectEqual(@as(f32, 50), seeded.rew[0]);
}

test "component scores seed online bandit without hardware priors" {
    var profile = HardwareProfile.init("llamacpp", "/engines/ls-worker-llamacpp", "qwen3-0.6b");
    profile.components[@intFromEnum(Component.attention)] = .{ .samples = 5, .p50_us = 100.0 };
    profile.components[@intFromEnum(Component.dense_ffn)] = .{ .samples = 5, .p50_us = 200.0 };
    profile.components[@intFromEnum(Component.draft)] = .{ .samples = 5, .p50_us = 50.0 };
    profile.components[@intFromEnum(Component.sampler)] = .{ .samples = 5, .p50_us = 400.0 };
    profile.set(.decode, .{ .samples = 5, .p50_us = 700 });

    var mc = metacontroller.MetaController.init(std.testing.allocator, .{ .mode = .online, .has_drafter = true });
    defer mc.deinit();
    profile.seedOnlineBandit(&mc.bandit);

    try std.testing.expect(mc.bandit.cnt[0] > 0.0);
    try std.testing.expect(mc.bandit.rew[0] > 0.0);
    try std.testing.expect(mc.bandit.cnt[4] > 0.0);
    try std.testing.expect(mc.bandit.rew[4] > 0.0);
    try std.testing.expectEqual(@as(f32, 0.0), mc.bandit.cnt[13]);
    try std.testing.expect(mc.bandit.score(4) > 0.0);
    const rounds = mc.bandit.rounds;
    profile.seedOnlineBandit(&mc.bandit);
    try std.testing.expectEqual(rounds, mc.bandit.rounds);
}

test "F.1 seeds only measured primary F.2 arms, once" {
    var profile = HardwareProfile.init("llamacpp", "/engines/ls-worker-llamacpp", "qwen3");
    profile.set(.dense_ffn, .{ .samples = 5, .p50_us = 200 });
    profile.set(.sampler, .{ .samples = 0, .p50_us = 1 });
    var r = router.ComponentRouter.init();
    _ = try r.register(.dense_ffn, 0, null, null);
    _ = try r.register(.dense_ffn, 1, null, null);
    _ = try r.register(.sampler, 0, null, null);
    profile.seedComponentRouter(&r);
    profile.seedComponentRouter(&r);
    try std.testing.expectEqual(@as(u64, 1), r.bandit[0].total_pulls);
    try std.testing.expectEqual(@as(f32, 5000), r.currentArm(.dense_ffn).?.reward_ema);
    try std.testing.expectEqual(@as(u64, 0), r.arms[0][1].pulls);
    try std.testing.expectEqual(@as(u64, 0), r.currentArm(.sampler).?.pulls);
}

test "workers reporting model paths still support whole-token probes" {
    const manifest = try CapabilityManifest.parse(std.testing.allocator,
        \\{"model":"/models/qwen","layers_owned":[0,28],"cut_points":{"attn":{}}}
    );
    try std.testing.expect(manifest.supports(.decode));
    try std.testing.expect(!manifest.supports(.attention));
    try std.testing.expect(!manifest.supports(.draft));
}

test "capability manifest exposes model shape and real cut points" {
    const alloc = std.testing.allocator;
    const body =
        \\{"engine":"llamacpp","layers":[0,-1],"pos":7,"model":{"n_layers":28,"n_embd":1024,"n_vocab":151936},"capabilities":{"layer_range":true,"embed":true,"attn":true,"mlp":true,"shared_expert":false,"routed_experts":false,"lm_head":true,"hop":true,"draft":true,"verify":true,"commit":true,"sample":true}}
    ;
    const manifest = try CapabilityManifest.parse(alloc, body);
    try std.testing.expectEqual(@as(u32, 28), manifest.n_layers);
    try std.testing.expectEqual(@as(u32, 1024), manifest.n_embd);
    try std.testing.expect(manifest.supports(.attention));
    try std.testing.expect(manifest.supports(.dense_ffn));
    try std.testing.expect(!manifest.supports(.moe_shared));
    try std.testing.expect(!manifest.supports(.moe_routed));
    try std.testing.expect(manifest.supports(.draft));
    try std.testing.expect(manifest.supports(.sampler));
}
