const std = @import("std");

// The kernels are built for the x86-64-v3 baseline (AVX2 + FMA + BMI2 + F16C):
// every Intel Core CPU since Haswell and every current Intel CPU supports it,
// so one binary is safe everywhere and still gets 256-bit SIMD.
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{
        .default_target = .{ .cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64_v3 } },
    });
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });

    const lib = b.addLibrary(.{
        .name = "llz_kernels",
        .linkage = .static,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(lib);

    // Shared build for the Goose runtime, which loads it by name at startup.
    // The kernels keep per-thread scratch, and thread-local storage in a DLL is
    // only set up when a C runtime is linked in; on Windows that is MSVC's.
    var query = target.query;
    if (target.result.os.tag == .windows) query.abi = .msvc;
    const shared = b.addLibrary(.{
        .name = "llz_kernels_g",
        .linkage = .dynamic,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = b.resolveTargetQuery(query),
            .optimize = optimize,
            .pic = true,
            .link_libc = true,
        }),
    });
    b.installArtifact(shared);

    const unit_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_tests = b.addRunArtifact(unit_tests);
    b.step("test", "Run kernel unit tests").dependOn(&run_tests.step);
}
