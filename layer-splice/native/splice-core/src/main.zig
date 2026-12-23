// splice-core — native Zig hot outer loop for LayerSplice (lsp1.h ABI).
//
//   splice-core drive  --session S --prompt-ids "1,2,3" --n-decode 32
//                      [--spec-k 4] [--drafter d2w:w2d] [--draft-op]
//                      [--managed-decode]  one LSP1_MANAGED record per round;
//                                          the worker drafts in process
//                      [--chans "drv2a:u32:1x128;b2drv:u32:1x1;..."]
//   splice-core serve  --session S --chans ... --listen :8000
//                      [--tokenize-url U] [--detokenize-url U]
//                      [--template-url U] [--spec-k 4]
//                      [--engine NAME]  named in /health and /v1/splice/stats
//   splice-core rtt    --session S [--iters 300] — produce/consume RTT
//   splice-core plan   --file plan.json — create channels + spawn stages
//
// The driver creates channels as producer/consumer endpoints; workers
// attach by channel name. Channel spec: name:dtype:d0xd1xd2
const std = @import("std");
const os = @import("os_compat.zig");

fn nowNs() i128 {
    return os.nowNs();
}
const mailbox = @import("mailbox.zig");
const driver = @import("driver.zig");
const door = @import("door.zig");
const strata_vision = @import("strata_vision.zig");
const coherence = @import("coherence.zig");
const telemetry = @import("telemetry.zig");
const metacontroller = @import("metacontroller.zig");
const Tier2Bridge = @import("tier2_bridge.zig").Tier2Bridge;
const component_profiler = @import("component_profiler.zig");
const routing = @import("component_router.zig");

fn die(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print(fmt ++ "\n", args);
    std.process.exit(1);
}

fn parseIds(alloc: std.mem.Allocator, s: []const u8) ![]u32 {
    var out = std.ArrayList(u32).empty;
    var it = std.mem.tokenizeScalar(u8, s, ',');
    while (it.next()) |t| try out.append(alloc, try std.fmt.parseInt(u32, t, 0));
    return out.items;
}

fn dtypeCode(s: []const u8) u32 {
    if (std.mem.eql(u8, s, "fp16")) return mailbox.DTYPE_FP16;
    if (std.mem.eql(u8, s, "bf16")) return mailbox.DTYPE_BF16;
    if (std.mem.eql(u8, s, "fp32")) return mailbox.DTYPE_FP32;
    if (std.mem.eql(u8, s, "u32")) return mailbox.DTYPE_U32;
    die("bad dtype {s}", .{s});
}

/// Create all channels named in `spec` under `session`; returns nothing —
/// handles are kept by callers through attach().
fn createChannels(alloc: std.mem.Allocator, session: []const u8, spec: []const u8) !void {
    var pbuf: [mailbox.lsp1.LSP1_PATH_MAX]u8 = undefined;
    var it = std.mem.tokenizeScalar(u8, spec, ';');
    while (it.next()) |ent| {
        var f = std.mem.tokenizeScalar(u8, ent, ':');
        const name = f.next() orelse die("chan spec {s}", .{ent});
        const dt = dtypeCode(f.next() orelse die("chan dtype {s}", .{ent}));
        const dspec = f.next() orelse die("chan shape {s}", .{ent});
        var cap: u64 = 1;
        var ndim: u32 = 0;
        var dit = std.mem.tokenizeScalar(u8, dspec, 'x');
        while (dit.next()) |d| {
            cap *= try std.fmt.parseInt(u64, d, 0);
            ndim += 1;
        }
        cap *= switch (dt) {
            mailbox.DTYPE_FP16, mailbox.DTYPE_BF16 => 2,
            else => 4,
        };
        const path = try mailbox.channelPath(&pbuf, session, name);
        const pz = try alloc.dupeSentinel(u8, path, 0);
        os.unlink(pz);
        var ch = try mailbox.Channel.create(pz, name, cap, dt, ndim);
        ch.close();
        std.debug.print("chan {s} dtype={d} cap={d}\n", .{ name, dt, cap });
    }
}

fn attach(alloc: std.mem.Allocator, session: []const u8, name: []const u8) !*mailbox.Channel {
    var pbuf: [mailbox.lsp1.LSP1_PATH_MAX]u8 = undefined;
    const path = try mailbox.channelPath(&pbuf, session, name);
    const pz = try alloc.dupeSentinel(u8, path, 0);
    const ch = try alloc.create(mailbox.Channel);
    ch.* = try mailbox.Channel.open(pz, false, 120.0);
    return ch;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.arena.allocator();
    const io = init.io;

    // POSIX start hands main a []const [*:0]const u8 argv; Windows start
    // hands the whole WTF-16 command line. std's iterator splits both
    // (quote-aware on Windows) into UTF-8 args — same pattern as
    // engine_door.zig.
    // splice-core takes 30+ flag/value pairs, so collect into a list on
    // the arena — a fixed buffer would silently drop trailing arguments.
    var argv_list = std.ArrayList([:0]const u8).empty;
    defer argv_list.deinit(gpa);
    var arg_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    defer arg_it.deinit();
    while (arg_it.next()) |a| try argv_list.append(gpa, a);
    const args: []const [:0]const u8 = argv_list.items;
    if (args.len < 2) die("usage: splice-core drive|serve|rtt|plan ...", .{});
    const cmd: []const u8 = args[1];

    var session: []const u8 = "splice-core";
    var chans: ?[]const u8 = null;
    var prompt_ids_s: []const u8 = "";
    var n_decode: usize = 32;
    var spec_k: usize = 0;
    var drafter_chans: ?[]const u8 = null;
    var draft_op = false;
    var managed = false;
    var shared_gpu = false;
    var listen: []const u8 = "127.0.0.1:8000";
    var tok_url: ?[]const u8 = null;
    var detok_url: ?[]const u8 = null;
    var tmpl_url: ?[]const u8 = null;
    var in_name: []const u8 = "drv2a";
    var out_name: []const u8 = "b2drv";
    var iters: usize = 300;
    var plan_file: ?[]const u8 = null;
    var want_logits = false;
    var watchdog = false;
    var intervene = false;
    var timeout_s: f64 = 300;
    var model_name: []const u8 = "splice";
    var engine_name: []const u8 = "";
    var model_id: ?[]const u8 = null;
    var engine_dir: ?[]const u8 = null;
    var profile_out: ?[]const u8 = null;
    var component_profile: ?[]const u8 = null;
    var host_profile: ?[]const u8 = null;
    var profile_port: u16 = 0;
    var native_us: u64 = 0;
    var profile_samples: usize = 5;
    var profile_warmups: usize = 1;
    var profile_draft_k: u32 = 4;
    var profile_threads: ?u32 = null;
    var profile_n_gpu_layers: ?i32 = null;
    var profile_n_layers: ?u32 = null;
    var meta_mode: metacontroller.Mode = .off;
    var stop_on_eog = false; // drive: end at a verified end-of-generation token, as a server does
    var meta_weights: ?[]const u8 = null;
    var meta_trace: ?[]const u8 = null;
    var mc_state: ?[]const u8 = null;
    var router_state: ?[]const u8 = null;
    var tier2_path: ?[]const u8 = null;
    var meta_max_k: u8 = metacontroller.MAX_K;
    var prefix_sched = false;
    var draft_budget = false;
    var alt_target_chans: ?[]const u8 = null;
    var host_kv_arm: ?u1 = null;
    var n_ctx: usize = 8192;
    var moe_layers: usize = 0;
    var moe_experts: usize = 0;
    var hot_slots: u32 = 0;
    var worker_cmd: ?[]const u8 = null;
    var respawn_wait: f64 = 120;
    var respawn_max: usize = 2;
    var strata_chat = false;
    var strata_vision_url: ?[]const u8 = null;
    var spawns = std.ArrayList([]const u8).empty;
    var arms = std.ArrayList([]const u8).empty;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const val = struct {
            fn get(ai: *usize, argv: []const [:0]const u8) []const u8 {
                ai.* += 1;
                return argv[ai.*];
            }
        };
        if (std.mem.eql(u8, a, "--session")) {
            session = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--chans")) {
            chans = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--prompt-ids")) {
            prompt_ids_s = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--n-decode")) {
            n_decode = try std.fmt.parseInt(usize, val.get(&i, args), 0);
        } else if (std.mem.eql(u8, a, "--spec-k")) {
            spec_k = try std.fmt.parseInt(usize, val.get(&i, args), 0);
        } else if (std.mem.eql(u8, a, "--component-arm")) {
            if (i + 1 == args.len) return error.MissingArm;
            try arms.append(gpa, val.get(&i, args));
        } else if (std.mem.eql(u8, a, "--drafter")) {
            drafter_chans = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--draft-op")) {
            draft_op = true;
        } else if (std.mem.eql(u8, a, "--managed-decode")) {
            managed = true;
        } else if (std.mem.eql(u8, a, "--expert-heat")) {
            var dims = std.mem.splitScalar(u8, val.get(&i, args), ':');
            moe_layers = try std.fmt.parseInt(usize, dims.next() orelse return error.BadMoeDims, 10);
            moe_experts = try std.fmt.parseInt(usize, dims.next() orelse return error.BadMoeDims, 10);
            hot_slots = try std.fmt.parseInt(u32, dims.next() orelse return error.BadMoeDims, 10);
            if (dims.next() != null or moe_layers == 0 or moe_layers > 512 or moe_experts > 4096 or
                hot_slots == 0 or hot_slots > moe_experts) return error.BadMoeDims;
        } else if (std.mem.eql(u8, a, "--kv-host-arm")) {
            host_kv_arm = try std.fmt.parseInt(u1, val.get(&i, args), 10);
        } else if (std.mem.eql(u8, a, "--n-ctx")) {
            n_ctx = try std.fmt.parseInt(usize, val.get(&i, args), 10);
            if (n_ctx == 0) die("--n-ctx must be positive", .{});
        } else if (std.mem.eql(u8, a, "--shared-gpu")) {
            shared_gpu = true;
        } else if (std.mem.eql(u8, cmd, "profile-http") and std.mem.eql(u8, a, "--port")) {
            profile_port = try std.fmt.parseInt(u16, val.get(&i, args), 10);
        } else if (std.mem.eql(u8, cmd, "serve") and std.mem.eql(u8, a, "--native-us-per-token")) {
            native_us = try std.fmt.parseInt(u64, val.get(&i, args), 10);
            if (native_us == 0) die("expected a measured positive native cost", .{});
        } else if (std.mem.eql(u8, a, "--listen")) {
            listen = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--tokenize-url")) {
            tok_url = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--detokenize-url")) {
            detok_url = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--template-url")) {
            tmpl_url = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--in")) {
            in_name = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--out")) {
            out_name = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--iters")) {
            iters = try std.fmt.parseInt(usize, val.get(&i, args), 0);
        } else if (std.mem.eql(u8, a, "--file")) {
            plan_file = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--send-logits")) {
            want_logits = true;
        } else if (std.mem.eql(u8, a, "--watchdog")) {
            watchdog = true;
        } else if (std.mem.eql(u8, a, "--intervene")) {
            intervene = true;
        } else if (std.mem.eql(u8, a, "--stop-on-eog")) {
            stop_on_eog = true;
        } else if (std.mem.eql(u8, a, "--timeout")) {
            timeout_s = try std.fmt.parseFloat(f64, val.get(&i, args));
        } else if (std.mem.eql(u8, a, "--model")) {
            model_name = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--engine")) {
            engine_name = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--model-id")) {
            model_id = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--engine-dir")) {
            engine_dir = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--profile-out")) {
            profile_out = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--component-profile")) {
            component_profile = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--host-profile")) {
            host_profile = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--samples")) {
            profile_samples = try std.fmt.parseInt(usize, val.get(&i, args), 0);
        } else if (std.mem.eql(u8, a, "--warmups")) {
            profile_warmups = try std.fmt.parseInt(usize, val.get(&i, args), 0);
        } else if (std.mem.eql(u8, a, "--draft-k")) {
            profile_draft_k = try std.fmt.parseInt(u32, val.get(&i, args), 0);
        } else if (std.mem.eql(u8, a, "--threads")) {
            profile_threads = try std.fmt.parseInt(u32, val.get(&i, args), 0);
        } else if (std.mem.eql(u8, a, "--n-layers")) {
            profile_n_layers = try std.fmt.parseInt(u32, val.get(&i, args), 0);
        } else if (std.mem.eql(u8, a, "--n-gpu-layers")) {
            profile_n_gpu_layers = try std.fmt.parseInt(i32, val.get(&i, args), 0);
        } else if (std.mem.eql(u8, a, "--metacontroller")) {
            meta_mode = try metacontroller.Mode.parse(val.get(&i, args));
        } else if (std.mem.startsWith(u8, a, "--metacontroller=")) {
            meta_mode = try metacontroller.Mode.parse(a["--metacontroller=".len..]);
        } else if (std.mem.eql(u8, a, "--meta-weights")) {
            meta_weights = val.get(&i, args);
        } else if (std.mem.startsWith(u8, a, "--meta-weights=")) {
            meta_weights = a["--meta-weights=".len..];
        } else if (std.mem.eql(u8, a, "--meta-trace")) {
            meta_trace = val.get(&i, args);
        } else if (std.mem.startsWith(u8, a, "--meta-trace=")) {
            meta_trace = a["--meta-trace=".len..];
        } else if (std.mem.eql(u8, a, "--meta-max-k")) {
            meta_max_k = try std.fmt.parseInt(u8, val.get(&i, args), 0);
        } else if (std.mem.eql(u8, a, "--prefix-scheduler")) {
            prefix_sched = true;
        } else if (std.mem.startsWith(u8, a, "--prefix-scheduler=")) {
            prefix_sched = std.mem.eql(u8, a["--prefix-scheduler=".len..], "on");
        } else if (std.mem.eql(u8, a, "--draft-budget")) {
            draft_budget = true;
        } else if (std.mem.startsWith(u8, a, "--meta-max-k=")) {
            meta_max_k = try std.fmt.parseInt(u8, a["--meta-max-k=".len..], 0);
        } else if (std.mem.eql(u8, a, "--tier2-shm")) {
            tier2_path = val.get(&i, args);
        } else if (std.mem.startsWith(u8, a, "--tier2-shm=")) {
            tier2_path = a["--tier2-shm=".len..];
        } else if (std.mem.eql(u8, a, "--mc-state")) {
            mc_state = val.get(&i, args);
        } else if (std.mem.startsWith(u8, a, "--mc-state=")) {
            mc_state = a["--mc-state=".len..];
        } else if (std.mem.eql(u8, a, "--router-state")) {
            router_state = val.get(&i, args);
        } else if (std.mem.startsWith(u8, a, "--router-state=")) {
            router_state = a["--router-state=".len..];
        } else if (std.mem.eql(u8, a, "--alt-target")) {
            alt_target_chans = val.get(&i, args);
        } else if (std.mem.startsWith(u8, a, "--alt-target=")) {
            alt_target_chans = a["--alt-target=".len..];
        } else if (std.mem.eql(u8, a, "--worker-cmd")) {
            worker_cmd = val.get(&i, args);
        } else if (std.mem.eql(u8, a, "--respawn-wait")) {
            respawn_wait = try std.fmt.parseFloat(f64, val.get(&i, args));
        } else if (std.mem.eql(u8, a, "--respawn-max")) {
            respawn_max = try std.fmt.parseInt(usize, val.get(&i, args), 0);
        } else if (std.mem.eql(u8, a, "--spawn")) {
            try spawns.append(gpa, val.get(&i, args));
        } else if (std.mem.eql(u8, a, "--strata-chat")) {
            strata_chat = true;
        } else if (std.mem.eql(u8, a, "--strata-vision-url")) {
            strata_vision_url = val.get(&i, args);
        } else die("unknown arg {s}", .{a});
    }

    if (std.mem.eql(u8, cmd, "meta-bench")) {
        const res = try metacontroller.runMicroBench(gpa, if (iters == 300) 20000 else iters, meta_weights);
        std.debug.print(
            "meta-bench iters={d} telemetry={d:.3}us/step heuristic={d:.3}us/step splm_bandit={d:.3}us/step weight_load={d:.1}us\n",
            .{ res.iters, res.telemetry_mean_us, res.heuristic_mean_us, res.splm_bandit_mean_us, res.weight_load_us },
        );
        return;
    }

    if (std.mem.eql(u8, cmd, "profile-http")) {
        if (profile_port == 0) die("profile-http requires --port", .{});
        const profile = try component_profiler.profileHttp(gpa, io, profile_port);
        try std.Io.File.stdout().writeStreamingAll(io, try std.json.Stringify.valueAlloc(gpa, profile, .{}));
        return;
    }

    if (std.mem.eql(u8, cmd, "profile")) {
        const dir = engine_dir orelse die("--engine-dir required", .{});
        if (std.mem.eql(u8, model_name, "splice")) die("--model path required", .{});
        const ids = if (prompt_ids_s.len == 0) null else try parseIds(gpa, prompt_ids_s);
        const profiles = try component_profiler.profileLocalEngines(gpa, io, .{
            .engine_dir = dir,
            .model_path = model_name,
            .model_id = model_id,
            .samples = profile_samples,
            .warmups = profile_warmups,
            .draft_k = profile_draft_k,
            .prompt_ids = ids orelse &.{ 9707, 11, 1879, 330 },
            .threads = profile_threads,
            .n_gpu_layers = profile_n_gpu_layers,
            .n_layers = profile_n_layers,
        });
        defer {
            for (profiles) |*p| p.deinit(gpa);
            gpa.free(profiles);
        }
        for (profiles, 0..) |*profile, engine_index| {
            std.debug.print("profile: {s}\n", .{profile.engine_path});
            if (profile_out) |base| {
                const path = if (engine_index == 0) base else try std.fmt.allocPrint(gpa, "{s}.{s}.json", .{ base, profile.engine_name });
                try profile.save(gpa, io, path);
                std.debug.print("profile: wrote {s}\n", .{path});
            }
            for (profile.components, 0..) |s, j| {
                if (s.samples == 0) continue;
                const c: component_profiler.Component = @enumFromInt(j);
                std.debug.print(
                    "component {s} samples={d} p50_us={d:.1} p95_us={d:.1} jitter={d:.3} mem_mib={d:.1}\n",
                    .{ c.name(), s.samples, s.p50_us, s.p95_us, s.jitter, s.mem_mib },
                );
            }
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "plan")) {
        const f = plan_file orelse die("--file required", .{});
        var fbuf: [1 << 20]u8 = undefined;
        const body = try std.Io.Dir.cwd().readFile(io, f, &fbuf);
        const ChanSpec = struct { name: []const u8, dtype: []const u8, shape: []u32 };
        const Stage = struct { argv: []const []const u8 };
        const Plan = struct {
            session: []const u8,
            channels: []const ChanSpec,
            stages: []const Stage = &.{},
        };
        const p = try std.json.parseFromSliceLeaky(Plan, gpa, body, .{ .ignore_unknown_fields = true });
        var pb: [mailbox.lsp1.LSP1_PATH_MAX]u8 = undefined;
        for (p.channels) |cs| {
            const path = try mailbox.channelPath(&pb, p.session, cs.name);
            const pz = try gpa.dupeSentinel(u8, path, 0);
            os.unlink(pz);
            var cap: u64 = 1;
            for (cs.shape) |d| cap *= d;
            cap *= switch (dtypeCode(cs.dtype)) {
                mailbox.DTYPE_FP16, mailbox.DTYPE_BF16 => 2,
                else => 4,
            };
            var ch = try mailbox.Channel.create(pz, cs.name, cap, dtypeCode(cs.dtype), @intCast(cs.shape.len));
            ch.close();
            std.debug.print("chan {s}\n", .{cs.name});
        }
        var procs = try std.ArrayList(std.process.Child).initCapacity(gpa, p.stages.len);
        for (p.stages) |st| {
            const proc = try std.process.spawn(io, .{ .argv = st.argv });
            procs.appendAssumeCapacity(proc);
        }
        std.debug.print("{d} stages up\n", .{procs.items.len});
        return;
    }

    if (draft_budget and meta_mode != .adaptive) die("--draft-budget requires --metacontroller adaptive", .{});
    if (chans) |spec| try createChannels(gpa, session, spec);
    for (spawns.items) |sargv| {
        _ = try std.process.spawn(io, .{ .argv = try door.workerArgs(gpa, sargv) });
        std.debug.print("spawned: {s}\n", .{sargv});
    }

    const drv_in = try attach(gpa, session, in_name);
    defer drv_in.close();
    const out_ch = try attach(gpa, session, out_name);
    defer out_ch.close();

    if (std.mem.eql(u8, cmd, "rtt")) {
        var ping = [_]u32{1};
        var tmin: u64 = std.math.maxInt(u64);
        var tsum: u64 = 0;
        var dst: [4096]u8 = undefined;
        var shape: [3]u32 = undefined;
        var flags: u32 = 0;
        for (0..iters) |_| {
            const t0 = nowNs();
            _ = try drv_in.produce(std.mem.sliceAsBytes(&ping), .{ 1, 1, 0 }, 0, false);
            try out_ch.consume(&dst, &shape, &flags, 600.0);
            const dt: u64 = @intCast(nowNs() - t0);
            tsum += dt;
            if (dt < tmin) tmin = dt;
        }
        std.debug.print("rtt iters={d} min={d}us mean={d}us\n", .{ iters, tmin / 1000, tsum / iters / 1000 });
        return;
    }

    // In managed decode the worker owns the drafter: a second one would only desync.
    if (managed and (drafter_chans != null or arms.items.len != 0 or meta_mode != .off or alt_target_chans != null))
        die("--managed-decode replaces --drafter, --component-arm, --metacontroller and --alt-target", .{});
    var drafter: ?driver.Drafter = null;
    var din: []const u8 = "d2w";
    var dout: []const u8 = "w2d";
    if (drafter_chans) |spec| {
        var f = std.mem.tokenizeScalar(u8, spec, ':');
        din = f.next() orelse die("--drafter in:out", .{});
        dout = f.next() orelse die("--drafter in:out", .{});
        drafter = .{ .inp = try attach(gpa, session, din), .out = try attach(gpa, session, dout), .draft_op = draft_op, .shared_gpu = shared_gpu, .alloc = gpa };
    }

    var alt_target: ?driver.TargetChannels = null;
    if (alt_target_chans) |spec| {
        var f = std.mem.tokenizeScalar(u8, spec, ':');
        const ain = f.next() orelse die("--alt-target in:out", .{});
        const aout = f.next() orelse die("--alt-target in:out", .{});
        alt_target = .{ .in_ch = try attach(gpa, session, ain), .out_ch = try attach(gpa, session, aout) };
    }

    var bridge: ?Tier2Bridge = null;
    if (tier2_path) |path| {
        if (meta_mode != .on and meta_mode != .online) die("--tier2-shm requires --metacontroller on or online", .{});
        if (std.mem.eql(u8, path, mc_state orelse "") or std.mem.eql(u8, path, meta_trace orelse ""))
            die("--tier2-shm needs a distinct, fresh path", .{});
    }
    defer if (bridge) |*b| b.close();

    if (hot_slots > 0 and (moe_layers * hot_slots > drv_in.capacity / 4 or alt_target != null or
        (meta_mode != .on and meta_mode != .online))) return error.BadMoeDims;
    var mc: ?metacontroller.MetaController = null;
    var router = if (alt_target) |alt| try door.targetRouter(drv_in, out_ch, alt) else null;
    if (arms.items.len > 0) {
        if (!std.mem.eql(u8, cmd, "serve") or (meta_mode != .on and meta_mode != .online) or
            alt_target != null or worker_cmd != null or host_kv_arm != null or hot_slots != 0)
            return error.IncompatibleArmMode;
        router = routing.ComponentRouter.init();
        const r = &router.?;
        var seen = std.StringHashMapUnmanaged(void).empty;
        try seen.put(gpa, in_name, {});
        try seen.put(gpa, out_name, {});
        if (drafter != null) {
            try seen.put(gpa, din, {});
            try seen.put(gpa, dout, {});
        }
        for (arms.items) |spec| {
            var fields = std.mem.splitScalar(u8, spec, ':');
            const role = std.meta.stringToEnum(routing.Component, fields.first()) orelse return error.BadArm;
            const input = fields.next() orelse return error.BadArm;
            const output = fields.next() orelse return error.BadArm;
            if (fields.next() != null or role == .dense_ffn or role == .prefill or
                (role == .draft and drafter_chans != null)) return error.BadArm;
            for ([_][]const u8{ input, output }) |name| {
                if (name.len == 0 or std.mem.indexOfScalar(u8, name, '/') != null or
                    (try seen.getOrPut(gpa, name)).found_existing) return error.BadArm;
            }
            const a = try attach(gpa, session, input);
            const b = try attach(gpa, session, output);
            if (a.dtypeCode() != (if (role == .draft) mailbox.DTYPE_U32 else mailbox.DTYPE_FP32) or
                b.dtypeCode() != (if (role == .draft or role == .sampler) mailbox.DTYPE_U32 else mailbox.DTYPE_FP32))
                return error.BadDtype;
            const ix = try r.register(role, @intCast(r.armCount(role)), a, b);
            if (role == .draft and ix == 0)
                drafter = .{ .inp = a, .out = b, .draft_op = draft_op, .shared_gpu = shared_gpu, .alloc = gpa };
        }
        const hidden = r.armCount(.sampler) != 0;
        if ((r.armCount(.moe_shared) > 0 and r.armCount(.moe_routed) == 0) or
            (r.armCount(.moe_routed) > 0 and !hidden) or
            out_ch.dtypeCode() != (if (hidden) mailbox.DTYPE_FP32 else mailbox.DTYPE_U32)) return error.BadArm;
    }
    const router_ptr = if (router) |*r| r else null;
    // Restore per-box router bandits before the first pick; a missing or
    // foreign-shaped file cold-starts (loadState validates structure).
    if (router_ptr != null and router_state != null) {
        router_ptr.?.loadState(gpa, io, router_state.?);
    }
    // Drive/serve teardown checkpoint for non-door exits (door.serve
    // checkpoints per request and on shutdown itself).
    defer if (router_ptr != null and router_state != null)
        router_ptr.?.saveState(io, router_state.?) catch {};
    if (host_kv_arm) |arm| {
        if (router_ptr == null) die("--kv-host-arm requires --alt-target", .{});
        router_ptr.?.host_kv_arm = arm;
    }
    var hw_profile: ?component_profiler.HardwareProfile = null;
    defer if (hw_profile) |*p| p.deinit(gpa);
    if (meta_mode != .off) {
        const base_k_u8: u8 = @intCast(@min(if (spec_k > 0) spec_k else 2, @as(usize, metacontroller.MAX_K)));
        mc = metacontroller.MetaController.init(gpa, .{
            .mode = meta_mode,
            .base_k = base_k_u8,
            .max_k = meta_max_k,
            .has_drafter = drafter != null,
            .has_self_draft = metacontroller.servesSelfDraft(model_name, model_id),
            .shared_gpu = shared_gpu,
            .has_alt_route = alt_target != null,
            .max_context_len = n_ctx,
            .moe_layers = moe_layers,
            .moe_experts = moe_experts,
            .hot_slots = hot_slots,
            .weights_path = meta_weights,
            .trace_path = meta_trace,
            .mc_state_path = mc_state,
            .io = io,
            .prefix_sched = prefix_sched,
            .draft_budget = draft_budget,
        });
        // Open trace outputs first: even a path alias must not truncate a mapped page.
        if (tier2_path) |path| {
            bridge = Tier2Bridge.create(path, 16) catch |err| blk: {
                std.debug.print("Tier-2 unavailable ({s}); continuing with Tier-1\n", .{@errorName(err)});
                break :blk null;
            };
            if (bridge) |*b| mc.?.cfg.tier2_bridge = b;
        }
        if (component_profile) |p| {
            hw_profile = try component_profiler.HardwareProfile.load(gpa, io, p);
            hw_profile.?.seedOnlineBandit(&mc.?.bandit);
            if (router_ptr) |r| hw_profile.?.seedComponentRouter(r);
        }
        // The host profile is an optimisation, not a requirement: unprofiled is a
        // fully supported state that prices every tier as before. So a missing
        // or unreadable profile warns and continues, where a bad component
        // profile above aborts: that one seeds the learned router.
        if (host_profile) |hp| {
            // The controller keeps the path whether or not it loads now, so a
            // profile that appears later is picked up on the door's USR1 reload.
            // The door keeps its own copy from the flag, with or without a controller.
            mc.?.cfg.host_profile_path = hp;
            if (metacontroller.loadHostProfile(gpa, io, hp)) |parsed| {
                _ = mc.?.setHostProfile(parsed);
            } else |err| {
                const why = if (err == error.FileNotFound) "missing" else "unreadable";
                std.debug.print("host profile '{s}' {s} ({s}); continuing unprofiled\n", .{ hp, why, @errorName(err) });
            }
        }
    }
    defer if (mc) |*m| m.deinit();

    if (std.mem.eql(u8, cmd, "serve")) {
        var sess = door.Session{
            .drv_in = drv_in,
            .stage_out = out_ch,
            .drafter = if (drafter) |*d| d else null,
            .alt_target = alt_target,
            .comp_router = router_ptr,
            .mc = if (mc) |*m| m else null,
            .router_state_path = router_state,
            .in_name = in_name,
            .out_name = out_name,
            .draft_in_name = din,
            .draft_out_name = dout,
        };
        var cfg = door.Config{ .tokenize_url = tok_url, .detokenize_url = detok_url, .template_url = tmpl_url, .spec_k = spec_k, .want_logits = want_logits, .timeout_s = timeout_s, .watchdog = watchdog, .intervene = intervene, .model_name = model_name, .session_name = session, .chans = chans, .worker_cmd = worker_cmd, .respawn_wait_s = respawn_wait, .respawn_max = respawn_max };
        cfg.native_us_per_token = native_us;
        cfg.managed = managed;
        cfg.engine_name = engine_name;
        // The door re-reads the host profile on USR1. This is the door's own
        // setting, so it is set whenever --host-profile is given, including
        // with --metacontroller off (where there is no controller to hold it).
        cfg.host_profile_path = host_profile;
        cfg.strata_chat = strata_chat;
        cfg.strata_vision_url = strata_vision_url;
        if (std.mem.indexOfScalar(u8, listen, ':')) |ci| {
            cfg.listen = listen[0..ci];
            cfg.port = try std.fmt.parseInt(u16, listen[ci + 1 ..], 0);
        }
        if (strata_vision_url) |u| {
            strata_vision.validateVisionTarget(u, cfg.listen, cfg.port) catch |err| switch (err) {
                error.RemoteVisionUrl => die("--strata-vision-url must be a loopback http(s) origin", .{}),
                error.BadVisionUrl => die("--strata-vision-url invalid (no credentials; http(s) loopback only)", .{}),
                error.VisionRecursion => die("--strata-vision-url must not target this door's listen port", .{}),
                else => die("--strata-vision-url invalid", .{}),
            };
        }
        return door.serve(gpa, io, &cfg, &sess);
    }

    if (std.mem.eql(u8, cmd, "drive")) {
        const ids = try parseIds(gpa, prompt_ids_s);
        if (ids.len == 0) die("--prompt-ids required", .{});
        const chunks = [_][]const u32{ids};
        var wd: ?coherence.Watchdog = if (watchdog) try coherence.Watchdog.init(gpa, .{}) else null;
        const hooks = driver.Hooks{ .watch = if (wd) |*w| w else null, .intervene = intervene, .stop_on_eog = stop_on_eog, .deadline_us = if (timeout_s > 0) @divTrunc(nowNs(), 1000) + @as(i128, @intFromFloat(timeout_s * 1e6)) else null };
        // LS_DRIVE_NO_END keeps the worker resident across drive legs:
        // the last produce carries no END_OF_SESSION, and the caller must
        // re-base KV itself (RESET|COMMIT 0xFFFFFFFF) before the next leg.
        var drive_env: [256]u8 = undefined;
        const end_last = os.getEnvBuf("LS_DRIVE_NO_END", &drive_env) == null;
        var res: driver.PipeResult = undefined;
        var drive_reflex = driver.ManagedReflex{};
        if (managed) {
            res = try driver.runManagedPipeline(gpa, drv_in, out_ch, &chunks, n_decode, if (spec_k > 0) spec_k else 2, end_last, hooks, &drive_reflex);
        } else if (mc) |*m| {
            res = try driver.runSteeredSpecPipeline(gpa, drv_in, out_ch, &chunks, ids, n_decode, if (drafter) |*d| d else null, alt_target, router_ptr, m, end_last, hooks);
        } else if (spec_k > 0) {
            res = try driver.runSpecPipeline(gpa, drv_in, out_ch, &chunks, ids, n_decode, spec_k, if (drafter) |*d| d else null, want_logits, end_last, hooks);
        } else {
            res = try driver.runPipeline(gpa, drv_in, out_ch, &chunks, n_decode, want_logits, end_last, hooks);
        }
        std.debug.print("tokens:", .{});
        for (res.tokens) |t| std.debug.print(" {d}", .{t});
        std.debug.print("\nprefill {d:.3}s  decode {d:.3}s ({d:.1} tok/s)\n", .{ res.stats.t_prefill_s, res.stats.t_decode_s, if (res.stats.t_decode_s > 0) @as(f64, @floatFromInt(res.tokens.len)) / res.stats.t_decode_s else 0 });
        if (res.stats.offered > 0) std.debug.print("spec: {d}/{d} drafts accepted\n", .{ res.stats.accepted, res.stats.offered });
        if (managed) std.debug.print("managed: rounds={d} verify_rows={d} draft_us={d} verify_us={d} commit_us={d} drafted={d}\n", .{ res.stats.managed.rounds, res.stats.managed.rows, res.stats.managed.draft_us, res.stats.managed.verify_us, res.stats.managed.commit_us, res.stats.managed.drafted });
        if (res.stats.watch_events > 0) std.debug.print("watchdog: {d} events spec_disabled={}\n", .{ res.stats.watch_events, res.stats.spec_disabled });
        if (res.stats.stopped_early) std.debug.print("stopped early (deadline/abort)\n", .{});
        if (mc) |*m| {
            std.debug.print(
                "meta: mode={s} steps={d} decide_mean={d:.2}us mean_k={d:.2} (min={d} max={d}) model={d} ngram={d} mono={d} pref={d}/{d} probes={d} switches={d}\n",
                .{
                    m.cfg.mode.name(),
                    m.stats.steps,
                    m.stats.meanDecideUs(),
                    m.stats.meanK(),
                    m.stats.k_min,
                    m.stats.k_max,
                    m.stats.model_draft_steps,
                    m.stats.ngram_steps,
                    m.stats.monolith_steps,
                    m.stats.prefetch_on_steps,
                    m.stats.prefetch_on_steps + m.stats.prefetch_off_steps,
                    m.stats.probes_issued,
                    m.stats.route_switches,
                },
            );
        }
        return;
    }
    die("unknown cmd {s}", .{cmd});
}

test {
    // pulls every file (and its tests) into the test compilation
    _ = coherence;
    _ = mailbox;
    _ = driver;
    _ = door;
    _ = component_profiler;
}
