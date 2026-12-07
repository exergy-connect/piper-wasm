const std = @import("std");

pub fn build(b: *std.Build) void {
    const exe = b.addExecutable(.{
        .name = "piper",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/piper_wasm.untool.zig"),
            .target = b.resolveTargetQuery(.{
                .cpu_arch = .wasm32,
                .os_tag = .freestanding,
                .cpu_features_add = std.Target.wasm.featureSet(&.{.simd128}),
            }),
            .optimize = .ReleaseSafe,
        }),
    });
    exe.entry = .disabled;
    exe.rdynamic = true;
    exe.export_memory = true;
    exe.stack_size = 1024 * 1024;
    b.getInstallStep().dependOn(&b.addInstallFile(exe.getEmittedBin(), "piper.wasm").step);
}
