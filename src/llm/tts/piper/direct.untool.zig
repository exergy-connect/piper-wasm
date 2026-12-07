//! Direct stride-1 convolution for the encoder, the duration predictor and
//! the flow's 1x1 layers, with F32 weights packed once at load:
//! [out / lanes][kernel][in][lanes]. The inner loop broadcasts each input
//! value against two vectors of weights, as Kokoro's tiled convolution
//! does, without converting F16 weights on every step; the bias starts
//! the sums.
const std = @import("std");
const madd = @import("../../../compute/madd.untool.zig");
const gguf = @import("../kokoro/gguf.untool.zig");
const ops = @import("../kokoro/ops.untool.zig");
const parallel = @import("../../../compute/parallel.untool.zig");
const cpu = @import("../../../arch.untool.zig").cpu;
const Matrix = ops.Matrix;

const width = 8;
const V = @Vector(width, f32);
const lanes = 16;
/// Output rows in one register tile.
const tile_rows = 6;
/// Row tiles in one work item, which share the block's weights from L1/L2.
const group_tiles = 8;
/// Input channels in one panel: its weights take 16 KiB of L1.
const panel = 256;

var store: [40 * 1024 * 1024]u8 align(64) = undefined;
var store_used: usize = 0;
var cached: [192]struct { source: usize, w: []const f32 } = undefined;
var cached_len: usize = 0;

/// Forget every packed weight (a new voice is loading).
pub fn reset() void {
    store_used = 0;
    cached_len = 0;
}

pub fn handles(w: gguf.Tensor) bool {
    return w.rank == 3 and w.kind == .f16 and w.shape[2] % lanes == 0;
}

/// Pack `w` now, so that synthesis never waits for it.
pub fn prepare(w: gguf.Tensor) !void {
    if (handles(w)) _ = try packed_(w);
}

fn packed_(w: gguf.Tensor) ![]const f32 {
    const weights = try w.halves();
    const address = @intFromPtr(weights.ptr);
    for (cached[0..cached_len]) |c| if (c.source == address) return c.w;
    const in, const kernel, const out = w.shape;
    const size = out * kernel * in;
    if (cached_len == cached.len or store_used + size * 4 > store.len) return error.OutOfDirectStore;
    const p: []f32 = @as([*]f32, @ptrCast(@alignCast(&store[store_used])))[0..size];
    for (0..out) |o| {
        for (0..kernel) |k| {
            const dst = p[((o / lanes * kernel + k) * in) * lanes + o % lanes ..];
            const src = weights[(o * kernel + k) * in ..][0..in];
            for (src, 0..) |value, i| dst[i * lanes] = value;
        }
    }
    store_used += std.mem.alignForward(usize, size * 4, 64);
    cached[cached_len] = .{ .source = address, .w = p };
    cached_len += 1;
    return p;
}

/// conv(x) with the weights and bias under `prefix`, padded by `pad` rows
/// of zeros at each end; Kokoro's convolution for weights it does not
/// pack.
pub fn conv(o: ops.Ops, x: Matrix, prefix: []const u8, pad: usize, dilation: usize) !Matrix {
    const w = try o.tensor("{s}.weight", .{prefix});
    if (!handles(w)) return o.conv(x, prefix, 1, pad, dilation, true);
    const t0 = cpu.rdtsc();
    defer ops.op_stats.conv += cpu.rdtsc() -% t0;
    const in, const kernel, const out = w.shape;
    if (in != x.cols) return error.InvalidWeightShape;
    const window = dilation * (kernel - 1) + 1;
    if (x.rows + 2 * pad < window) return error.InvalidFrameCount;
    const rows = x.rows + 2 * pad - window + 1;
    ops.op_stats.conv_macs += @as(u64, rows) * out * kernel * in;
    const y = try o.matrix(rows, out);
    const saved = o.mark();
    defer o.rewind(saved);
    const zero = (try o.matrix(1, in)).data;
    @memset(zero, 0);
    const row_tiles = (rows + tile_rows - 1) / tile_rows;
    var job: Job = .{
        .job = .{ .run = Job.items, .n = out / lanes * ((row_tiles + group_tiles - 1) / group_tiles) },
        .x = x,
        .y = y,
        .weights = try packed_(w),
        .bias = try o.biasOf(prefix, out),
        .zero = zero,
        .kernel = kernel,
        .pad = pad,
        .dilation = dilation,
        .row_tiles = row_tiles,
        .blocks = out / lanes,
    };
    parallel.run(&job.job);
    return y;
}

const Job = struct {
    job: parallel.Job,
    x: Matrix,
    y: Matrix,
    weights: []const f32,
    bias: []const f32,
    zero: []const f32,
    kernel: usize,
    pad: usize,
    dilation: usize,
    row_tiles: usize,
    blocks: usize,

    /// An item is one block of channels over group_tiles row tiles;
    /// consecutive items take the next block of the same rows, so the
    /// cores share those rows while they are in cache. The item runs its
    /// taps and input channels a panel at a time, so that the panel's
    /// weights stay in L1 across its tiles, and keeps the partial sums in
    /// the output rows between panels.
    fn items(job: *parallel.Job, _: usize, first: usize, end: usize) void {
        const j: *Job = @fieldParentPtr("job", job);
        for (first..end) |item| {
            const group = item / j.blocks;
            const block = item % j.blocks;
            const last = @min((group + 1) * group_tiles, j.row_tiles);
            switch (j.x.cols) {
                inline 96, 192, 384, 768 => |in| j.panels(in, block, group * group_tiles, last),
                else => j.panels(null, block, group * group_tiles, last),
            }
        }
    }

    fn panels(j: *const Job, comptime fixed: ?usize, block: usize, first: usize, last: usize) void {
        const in = fixed orelse j.x.cols;
        for (0..j.kernel) |k| {
            var from: usize = 0;
            while (from < in) : (from += panel) {
                const to = @min(from + panel, in);
                const begin = k == 0 and from == 0;
                for (first..last) |tile| j.run(block, tile * tile_rows, k, from, to, begin);
            }
        }
    }

    /// Adds tap k's input channels [from, to) to output rows t.. of the
    /// block; `begin` starts the sums at the bias.
    fn run(j: *const Job, block: usize, t: usize, k: usize, from: usize, to: usize, begin: bool) void {
        @setFloatMode(.optimized);
        const rows = @min(tile_rows, j.y.rows - t);
        var acc: [tile_rows][2]V = undefined;
        if (begin) {
            const b0: V = j.bias[block * lanes ..][0..width].*;
            const b1: V = j.bias[block * lanes + width ..][0..width].*;
            acc = @splat(.{ b0, b1 });
        } else inline for (&acc, 0..) |*a, q| {
            if (q < rows) {
                const y = j.y.row(t + q)[block * lanes ..][0..lanes];
                a.* = .{ y[0..width].*, y[width..lanes].* };
            }
        }
        var r: [tile_rows][*]const f32 = undefined;
        inline for (&r, 0..) |*p, q| p.* = j.source(t + q, k) + from;
        const w = j.weights[((block * j.kernel + k) * j.x.cols + from) * lanes ..];
        for (0..to - from) |i| {
            const w0: V = w[i * lanes ..][0..width].*;
            const w1: V = w[i * lanes + width ..][0..width].*;
            inline for (&acc, r) |*a, p| {
                const b: V = @splat(p[i]);
                a[0] = madd.mulAdd(V, b, w0, a[0]);
                a[1] = madd.mulAdd(V, b, w1, a[1]);
            }
        }
        inline for (acc, 0..) |a, q| {
            if (q < rows) {
                const y = j.y.row(t + q)[block * lanes ..][0..lanes];
                y[0..width].* = a[0];
                y[width..lanes].* = a[1];
            }
        }
    }

    /// Input row for output row t and tap k; the zero row in the padding.
    fn source(j: *const Job, t: usize, k: usize) [*]const f32 {
        const s = t + k * j.dilation;
        if (t < j.y.rows and s >= j.pad and s - j.pad < j.x.rows) return j.x.row(s - j.pad).ptr;
        return j.zero.ptr;
    }
};
