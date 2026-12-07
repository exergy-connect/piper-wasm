//! a * b + c for the vector kernels. x86-64 has a fused multiply-add
//! instruction. Baseline WebAssembly SIMD does not, and @mulAdd there
//! becomes a software fmaf call per lane, so Wasm multiplies, then adds.
const builtin = @import("builtin");

pub inline fn mulAdd(comptime T: type, a: T, b: T, c: T) T {
    if (comptime builtin.cpu.arch.isWasm()) return a * b + c;
    return @mulAdd(T, a, b, c);
}
