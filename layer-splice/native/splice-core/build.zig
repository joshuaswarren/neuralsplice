const std = @import("std");

// splice-core — native Zig hot outer loop for LayerSplice.
//   zig build                          host binary
//   zig build -Dtarget=aarch64-macos   macOS arm64
//   zig build -Dtarget=aarch64-linux   Linux arm64
//   zig build -Dtarget=x86_64-linux    Linux x86_64
// The mailbox is implemented natively (mailbox.zig) honoring the frozen
// lsp1.h layout; lsp1.h is translate-c'd into a module for the ABI
// constants. The seqlock uses only compiler-provided C11 headers so all three targets
// cross-compile from any host.
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const lsp1 = b.addTranslateC(.{
        .root_source_file = b.path("../lsp1.h"),
        .target = target,
        .optimize = optimize,
    });
    const tier2_shm = b.addTranslateC(.{
        .root_source_file = b.path("../../tier2-ane/include/tier2_shm.h"),
        .target = target,
        .optimize = optimize,
    });
    const seqlock: std.Build.Module.CSourceFile = .{ .file = b.path("../../tier2-ane/tier2_ane/seqlock.c") };

    // OECP-1 cxl_shm zero-copy fabric (oecp/c, merged #279): ISO C99 + POSIX
    // mmap/flock/msync — compiled only on POSIX targets. The Zig bridge
    // declares the ABI as externs (no translateC) so standalone
    // `zig build-exe src/engine_door.zig` works; engine_door.zig gates every
    // call site on `builtin.os.tag != .windows` so dead-branch analysis
    // keeps the Windows build clean with no C objects.
    const oecp_posix = target.result.os.tag != .windows;
    const oecp_flags: []const []const u8 = &.{ "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic" };
    const oecp_src: std.Build.Module.CSourceFile = .{ .file = b.path("../../../oecp/c/oecp.c"), .flags = oecp_flags };
    const oecp_shm_src: std.Build.Module.CSourceFile = .{ .file = b.path("../../../oecp/c/oecp_shm.c"), .flags = oecp_flags };

    const mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true, // __ulock_wait/__ulock_wake resolve via libSystem on Darwin
    });
    mod.addImport("lsp1", lsp1.createModule());
    mod.addImport("tier2_shm", tier2_shm.createModule());
    mod.addCSourceFile(seqlock);

    const exe = b.addExecutable(.{
        .name = "splice-core",
        .root_module = mod,
    });
    b.installArtifact(exe);

    const run = b.addRunArtifact(exe);
    run.step.dependOn(b.getInstallStep());
    b.step("run", "run splice-core").dependOn(&run.step);

    // splm-dump: SPLM blob inspector used by the Python/Zig round-trip
    // loader test (tools/test_metacontroller.py). Not installed by default.
    const dump_mod = b.createModule(.{
        .root_source_file = b.path("src/splm_dump.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const dump = b.addExecutable(.{
        .name = "splm-dump",
        .root_module = dump_mod,
    });
    b.installArtifact(dump);

    // tier2-shm-tool: CLI helper for cross-language Zig <-> Python SHM tests
    // and <50 ns lock-free pollAdvisory microbenchmarking.
    const t2_mod = b.createModule(.{
        .root_source_file = b.path("src/tier2_shm_tool.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    t2_mod.addImport("tier2_shm", tier2_shm.createModule());
    t2_mod.addCSourceFile(seqlock);
    const t2_exe = b.addExecutable(.{
        .name = "tier2-shm-tool",
        .root_module = t2_mod,
    });
    b.installArtifact(t2_exe);

    // oecp-shm-tool: CLI helper for cross-language C99 <-> Zig <-> Python
    // cxl_shm round-trip parity tests (one JSON object per invocation).
    if (oecp_posix) {
        const oecp_tool_mod = b.createModule(.{
            .root_source_file = b.path("src/oecp_shm_tool.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        oecp_tool_mod.addCSourceFile(oecp_src);
        oecp_tool_mod.addCSourceFile(oecp_shm_src);
        const oecp_tool = b.addExecutable(.{
            .name = "oecp-shm-tool",
            .root_module = oecp_tool_mod,
        });
        b.installArtifact(oecp_tool);
    }

    // splice-heat-replay: offline equal-byte static/EMA/oracle replay of routed
    // expert traces (Astra #4), emits per-policy telemetry JSON for receipts.
    const hr_mod = b.createModule(.{
        .root_source_file = b.path("src/heat_replay.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const hr_exe = b.addExecutable(.{
        .name = "splice-heat-replay",
        .root_module = hr_mod,
    });
    b.installArtifact(hr_exe);

    // `zig build test` — unit tests for trace.zig, splm.zig (Pillar D),
    // coherence.zig (Pillar C), telemetry.zig (Pillar A), metacontroller.zig (Pillar B),
    // mailbox/driver/door helpers, and e2e SHM parity/ABBA tests.
    const test_step = b.step("test", "run unit and e2e metacontroller tests");
    for ([_][]const u8{ "src/os_compat.zig", "src/trace.zig", "src/splm.zig", "src/coherence.zig", "src/adaptive_k.zig", "src/expert_heat.zig", "src/heat_replay.zig", "src/mailbox.zig", "src/driver.zig", "src/door.zig", "src/door_scheduler.zig", "src/strata_vision.zig", "src/sampling.zig", "src/engine_door.zig", "src/component_router.zig", "src/component_profiler.zig", "src/tier2_bridge.zig", "src/listen.zig", "src/prefix_scheduler.zig", "src/helios_cost.zig", "src/oecp_shm_bridge.zig" }) |src| {
        const tmod = b.createModule(.{
            .root_source_file = b.path(src),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        tmod.addImport("lsp1", lsp1.createModule());
        tmod.addImport("tier2_shm", tier2_shm.createModule());
        tmod.addCSourceFile(seqlock);
        if (oecp_posix) {
            tmod.addCSourceFile(oecp_src);
            tmod.addCSourceFile(oecp_shm_src);
        }
        const t = b.addTest(.{ .root_module = tmod });
        test_step.dependOn(&b.addRunArtifact(t).step);
    }
    const e2e_mod = b.createModule(.{
        .root_source_file = b.path("src/meta_e2e_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    e2e_mod.addImport("lsp1", lsp1.createModule());
    e2e_mod.addImport("tier2_shm", tier2_shm.createModule());
    e2e_mod.addCSourceFile(seqlock);
    const e2e_tests = b.addTest(.{ .root_module = e2e_mod });
    test_step.dependOn(&b.addRunArtifact(e2e_tests).step);

    // engine-door: the multi-engine passthrough door.
    const door_mod = b.createModule(.{
        .root_source_file = b.path("src/engine_door.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (oecp_posix) {
        door_mod.addCSourceFile(oecp_src);
        door_mod.addCSourceFile(oecp_shm_src);
    }
    const door_exe = b.addExecutable(.{
        .name = "splice-engine-door",
        .root_module = door_mod,
    });
    b.installArtifact(door_exe);
    const door_test = b.addTest(.{ .root_module = door_mod });
    test_step.dependOn(&b.addRunArtifact(door_test).step);

    // `zig build aarch64-linux` — ReleaseFast cross-compile of the engine
    // door for arm64 hosts (M5 Max replaces its Python door with the native
    // Zig one). Artifact lands in zig-out/aarch64-linux/.
    const aarch64_linux = b.step("aarch64-linux", "ReleaseFast aarch64-linux-gnu build of splice-engine-door");
    const cross_target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .linux, .abi = .gnu });
    const cross_door_mod = b.createModule(.{
        .root_source_file = b.path("src/engine_door.zig"),
        .target = cross_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
    });
    const cross_door = b.addExecutable(.{
        .name = "splice-engine-door",
        .root_module = cross_door_mod,
    });
    const cross_install = b.addInstallArtifact(cross_door, .{
        .dest_dir = .{ .override = .{ .custom = "aarch64-linux" } },
    });
    aarch64_linux.dependOn(&cross_install.step);

    // `zig build windows` — ReleaseFast x86_64-windows-gnu cross-compile of
    // all five binaries (splice-engine-door, splm-dump, splice-heat-replay,
    // tier2-shm-tool, splice-core) plus compile-check of all os_compat-ported
    // Zig modules. Artifacts land in zig-out/windows/.
    const windows_step = b.step("windows", "ReleaseFast x86_64-windows-gnu build of ported native tools and modules");
    const win_target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .windows, .abi = .gnu });
    const win_lsp1 = b.addTranslateC(.{
        .root_source_file = b.path("../lsp1.h"),
        .target = win_target,
        .optimize = .ReleaseFast,
    });
    const win_tier2_shm = b.addTranslateC(.{
        .root_source_file = b.path("../../tier2-ane/include/tier2_shm.h"),
        .target = win_target,
        .optimize = .ReleaseFast,
    });

    const win_lsp1_mod = win_lsp1.createModule();
    const win_tier2_mod = win_tier2_shm.createModule();

    const win_bins = [_]struct { name: []const u8, src: []const u8, needs_t2: bool, needs_lsp1: bool }{
        .{ .name = "splice-engine-door", .src = "src/engine_door.zig", .needs_t2 = false, .needs_lsp1 = false },
        .{ .name = "splm-dump", .src = "src/splm_dump.zig", .needs_t2 = false, .needs_lsp1 = false },
        .{ .name = "splice-heat-replay", .src = "src/heat_replay.zig", .needs_t2 = false, .needs_lsp1 = false },
        .{ .name = "tier2-shm-tool", .src = "src/tier2_shm_tool.zig", .needs_t2 = true, .needs_lsp1 = false },
        .{ .name = "splice-core", .src = "src/main.zig", .needs_t2 = true, .needs_lsp1 = true },
    };
    for (win_bins) |spec| {
        const wmod = b.createModule(.{
            .root_source_file = b.path(spec.src),
            .target = win_target,
            .optimize = .ReleaseFast,
            .link_libc = true,
        });
        if (spec.needs_lsp1) wmod.addImport("lsp1", win_lsp1_mod);
        if (spec.needs_t2) {
            wmod.addImport("tier2_shm", win_tier2_mod);
            wmod.addCSourceFile(seqlock);
        }
        const wexe = b.addExecutable(.{
            .name = spec.name,
            .root_module = wmod,
        });
        const winst = b.addInstallArtifact(wexe, .{
            .dest_dir = .{ .override = .{ .custom = "windows" } },
        });
        windows_step.dependOn(&winst.step);
    }

    // Compile-check all os_compat-ported modules (and their unit tests) for x86_64-windows-gnu.
    for ([_][]const u8{
        "src/os_compat.zig",
        "src/mailbox.zig",
        "src/tier2_bridge.zig",
        "src/trace.zig",
        "src/splm.zig",
        "src/heat_replay.zig",
        "src/component_profiler.zig",
        "src/component_router.zig",
        "src/driver.zig",
        "src/metacontroller.zig",
        "src/telemetry.zig",
        "src/prefix_scheduler.zig",
        "src/door_scheduler.zig",
        "src/engine_door.zig",
        "src/door.zig",
        "src/listen.zig",
        "src/strata_vision.zig",
        "src/sampling.zig",
    }) |src| {
        const wtmod = b.createModule(.{
            .root_source_file = b.path(src),
            .target = win_target,
            .optimize = .ReleaseFast,
            .link_libc = true,
        });
        wtmod.addImport("lsp1", win_lsp1_mod);
        wtmod.addImport("tier2_shm", win_tier2_mod);
        wtmod.addCSourceFile(seqlock);
        const wt = b.addTest(.{ .root_module = wtmod });
        windows_step.dependOn(&wt.step);
    }
}
