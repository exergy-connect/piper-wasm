const std = @import("std");
const madd = @import("../../../compute/madd.untool.zig");
const ggml = @import("../../../compute/ggml/core.untool.zig");
const gguf = @import("gguf.untool.zig");
const cpu = @import("../../../arch.untool.zig").cpu;
const parallel = @import("../../../compute/parallel.untool.zig");

/// Output rows one core multiplies together (ggml.mulMatF16 blocks by four).
const rows_per_chunk = 4;

/// One convolution's output rows, split over the cores.
const ConvJob = struct {
    job: parallel.Job,
    x: Matrix,
    y: Matrix,
    weights: []const f16,
    columns: []f32,
    kernel: usize,
    stride: usize,
    pad: usize,
    dilation: usize,

    fn rows(job: *parallel.Job, worker: usize, first: usize, end: usize) void {
        const j: *ConvJob = @fieldParentPtr("job", job);
        const in = j.x.cols;
        const width = j.kernel * in;
        // im2col for up to rows_per_chunk output rows, multiplied as one block.
        const columns = j.columns[worker * rows_per_chunk * width ..][0 .. (end - first) * width];
        for (first..end, 0..) |t, r| {
            for (0..j.kernel) |k| {
                const source = t * j.stride + k * j.dilation;
                const dest = columns[r * width + k * in ..][0..in];
                if (source >= j.pad and source - j.pad < j.x.rows) {
                    @memcpy(dest, j.x.row(source - j.pad));
                } else {
                    @memset(dest, 0);
                }
            }
        }
        ggml.mulMatF16(j.y.data[first * j.y.cols .. end * j.y.cols], j.weights, columns, width);
    }
};

/// Output channels per tile: two 8-float vectors.
const lanes = 16;
/// Output rows per tile. An FMA takes 4 cycles and two retire per cycle, so
/// the tile needs about eight independent accumulators to keep both units busy.
/// x86-64: 6 rows x 16 channels hold 12 accumulators, 2 weight vectors and a
/// broadcast in the 16 vector registers, and 6 row pointers fit the general
/// registers: 2 weight conversions and 6 broadcasts feed 12 FMAs.
/// x86-32: 2 rows x 16 channels keep 4 accumulators, 2 broadcasts and a weight
/// vector in its 8 vector registers, and only two row pointers, the weight
/// pointer and the index in general registers, with nothing reloaded from the
/// stack.
const tile_rows = if (@sizeOf(usize) == 8) 6 else 2;
/// Conv weights already repacked by Ops.packed_ (in the engine's weight buffer).
var packed_tensors: [256]usize = undefined;
var packed_count: usize = 0;

/// Row tiles in one work item of TileJob.
const group_tiles = 8;

/// Convolution as tiles of tile_rows output rows by `lanes` output channels.
/// Each input value is broadcast against a vector of `lanes` channel weights,
/// so there is no im2col copy and no horizontal sum. A work item is one channel
/// block over group_tiles row tiles, so the block's weights stay in L1 or L2
/// across them; consecutive items take the next block of the same rows, so the
/// cores share those input rows while they are in cache.
const TileJob = struct {
    job: parallel.Job,
    x: Matrix,
    y: Matrix,
    weights: []const f16,
    zero: []const f32,
    kernel: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    row_tiles: usize,
    blocks: usize,
    /// Added to each output row when the conv has one.
    bias: ?[]const f32,

    fn items(job: *parallel.Job, _: usize, first: usize, end: usize) void {
        const j: *TileJob = @fieldParentPtr("job", job);
        for (first..end) |item| {
            const group = item / j.blocks;
            const block = item % j.blocks;
            for (group * group_tiles..@min((group + 1) * group_tiles, j.row_tiles)) |tile| j.run(block, tile * tile_rows);
        }
    }

    fn run(j: *TileJob, block: usize, t: usize) void {
        @setFloatMode(.optimized);
        const V = @Vector(8, f32);
        const H = @Vector(8, f16);
        const in = j.x.cols;
        var acc: [tile_rows][2]V = @splat(@splat(@splat(0)));
        for (0..j.kernel) |k| {
            var r: [tile_rows][*]const f32 = undefined;
            inline for (&r, 0..) |*p, q| p.* = j.source(t + q, k);
            var w: [*]const f16 = j.weights[(block * j.kernel + k) * in * lanes ..].ptr;
            for (0..in) |i| {
                const w0: V = @floatCast(@as(H, w[0..8].*));
                const w1: V = @floatCast(@as(H, w[8..16].*));
                inline for (&acc, r) |*a, p| {
                    const b: V = @splat(p[i]);
                    a[0] = madd.mulAdd(V, b, w0, a[0]);
                    a[1] = madd.mulAdd(V, b, w1, a[1]);
                }
                w += lanes;
            }
        }
        var b0: V = @splat(0);
        var b1: V = @splat(0);
        if (j.bias) |bias| {
            b0 = bias[block * lanes ..][0..8].*;
            b1 = bias[block * lanes + 8 ..][0..8].*;
        }
        inline for (acc, 0..) |a, q| {
            if (t + q < j.y.rows) {
                const y = j.y.row(t + q)[block * lanes ..][0..lanes];
                y[0..8].* = a[0] + b0;
                y[8..16].* = a[1] + b1;
            }
        }
    }

    /// Input row for output row t and tap k; the zero row in the padding.
    fn source(j: *const TileJob, t: usize, k: usize) [*]const f32 {
        const s = t * j.stride + k * j.dilation;
        if (t < j.y.rows and s >= j.pad and s - j.pad < j.x.rows) return j.x.row(s - j.pad).ptr;
        return j.zero.ptr;
    }
};

/// Ops.packed_'s repack, one block of `lanes` output channels per item.
const RepackJob = struct {
    job: parallel.Job,
    target: []f16,
    copy: []const f16,
    in: usize,
    kernel: usize,

    fn blocks(job: *parallel.Job, _: usize, first: usize, end: usize) void {
        const j: *RepackJob = @fieldParentPtr("job", job);
        for (first * lanes..end * lanes) |c| {
            for (0..j.kernel) |k| {
                for (0..j.in) |i| j.target[(((c / lanes) * j.kernel + k) * j.in + i) * lanes + c % lanes] = j.copy[(c * j.kernel + k) * j.in + i];
            }
        }
    }
};

/// Instance norm with a style scale and shift (AdaIN), split over the cores
/// by groups of `width` channels. Each channel sums its rows in order, as on
/// one core, so the result does not depend on the split.
const AdainJob = struct {
    job: parallel.Job,
    x: Matrix,
    y: Matrix,
    /// Scale (applied as 1 + scale) for each channel, then shift.
    affine: []const f32,

    const width = 16;

    fn groups(job: *parallel.Job, _: usize, first: usize, end: usize) void {
        const j: *AdainJob = @fieldParentPtr("job", job);
        for (first..end) |g| {
            const c0 = g * width;
            if (c0 + width <= j.x.cols) {
                j.group(width, c0);
            } else for (c0..j.x.cols) |c| j.group(1, c);
        }
    }

    fn group(j: *const AdainJob, comptime n: usize, c0: usize) void {
        const W = @Vector(n, f32);
        const count: W = @splat(@floatFromInt(j.x.rows));
        var sum: W = @splat(0);
        for (0..j.x.rows) |t| sum += j.x.row(t)[c0..][0..n].*;
        const mean = sum / count;
        var squares: W = @splat(0);
        for (0..j.x.rows) |t| {
            const d = @as(W, j.x.row(t)[c0..][0..n].*) - mean;
            squares += d * d;
        }
        const one: W = @splat(1);
        const scale = (one + @as(W, j.affine[c0..][0..n].*)) / @sqrt(squares / count + @as(W, @splat(1e-5)));
        const shift: W = j.affine[j.x.cols + c0 ..][0..n].*;
        for (0..j.x.rows) |t| {
            j.y.row(t)[c0..][0..n].* = (@as(W, j.x.row(t)[c0..][0..n].*) - mean) * scale + shift;
        }
    }
};

/// A matrix product's value rows, split over the cores in blocks of four.
const MatMulJob = struct {
    job: parallel.Job,
    out: []f32,
    weights: []const f16,
    values: []const f32,
    width: usize,
    outputs: usize,

    fn rows(job: *parallel.Job, _: usize, first: usize, end: usize) void {
        const j: *MatMulJob = @fieldParentPtr("job", job);
        ggml.mulMatF16(j.out[first * j.outputs .. end * j.outputs], j.weights, j.values[first * j.width .. end * j.width], j.width);
    }
};

/// ggml.mulMatF16 on every started core.
fn mulMat(out: []f32, weights: []const f16, values: []const f32, width: usize) void {
    var job: MatMulJob = .{
        .job = .{ .run = MatMulJob.rows, .n = values.len / width, .chunk = rows_per_chunk },
        .out = out,
        .weights = weights,
        .values = values,
        .width = width,
        .outputs = weights.len / width,
    };
    parallel.run(&job.job);
}

/// Time and multiply-adds spent in linear projections (either backend).
pub const LinearStats = struct { calls: u64 = 0, macs: u64 = 0, cycles: u64 = 0 };
pub var linear_stats: LinearStats = .{};
/// TSC cycles in the heavier CPU operations.
pub const OpStats = struct {
    conv: u64 = 0,
    conv_macs: u64 = 0,
    transpose_conv: u64 = 0,
    lstm: u64 = 0,
    // Single-core work outside the products; linear calls are not included.
    adain: u64 = 0,
    norm: u64 = 0,
    snake: u64 = 0,
    harmonics: u64 = 0,
    inverse: u64 = 0,
    /// Residual blocks run whole by the accelerator (Residual).
    blocks: u64 = 0,
};
pub var op_stats: OpStats = .{};

/// Activations are contiguous by channel, with one row per token or frame.
pub const Matrix = struct {
    data: []f32,
    rows: usize,
    cols: usize,

    pub fn row(m: Matrix, t: usize) []f32 {
        return m.data[t * m.cols ..][0..m.cols];
    }
};

/// An accelerator for convolutions (a linear projection is one with kernel
/// 1): y = conv(x, weights) with stride, padding and dilation; false when it
/// cannot run this one, and the CPU does.
pub const Convolution = *const fn (y: Matrix, x: Matrix, weights: []const f16, kernel: usize, stride: usize, pad: usize, dilation: usize) anyerror!bool;

/// One of a snake residual block's three dilations: AdaIN (style
/// projection `affine`, scale then shift) and snake (`alpha`) before each of
/// two convolutions, the second's bias added with the residual.
pub const SnakeStep = struct {
    affine1: []const f32,
    alpha1: []const f32,
    w1: []const f16,
    dilation: usize,
    affine2: []const f32,
    alpha2: []const f32,
    w2: []const f16,
    bias2: []const f32,
};

/// An accelerator for whole residual blocks, so their activations stay on
/// the device between convolutions: y = x + the three steps, each added to
/// the running sum. `pack` is scratch memory it may use for the block's
/// small parameters. False when it cannot run this one.
pub const Residual = struct {
    snake: *const fn (y: Matrix, x: Matrix, kernel: usize, steps: *const [3]SnakeStep, pack: []f32) anyerror!bool,
};

pub const Upsampling = struct {
    transpose: *const fn (y: Matrix, x: Matrix, weights: []const f16, taps: Matrix, stride: usize, pad: usize) anyerror!void,
    depthwise: *const fn (y: Matrix, x: Matrix, weights: []const f16, bias: []const f32) anyerror!void,
};

pub const Ops = struct {
    model: *const gguf.Model,
    scratch: *std.heap.FixedBufferAllocator,
    convolution: ?Convolution = null,
    upsampling: ?Upsampling = null,
    residual: ?Residual = null,

    pub fn mark(o: Ops) usize {
        return o.scratch.end_index;
    }

    pub fn rewind(o: Ops, saved: usize) void {
        o.scratch.end_index = saved;
    }

    pub fn matrix(o: Ops, rows: usize, cols: usize) !Matrix {
        const size = try std.math.mul(usize, rows, cols);
        return .{ .data = try o.scratch.allocator().alloc(f32, size), .rows = rows, .cols = cols };
    }

    pub fn tensor(o: Ops, comptime format: []const u8, args: anytype) !gguf.Tensor {
        var name: [128]u8 = undefined;
        return o.model.get(try std.fmt.bufPrint(&name, format, args));
    }

    pub fn linear(o: Ops, x: Matrix, prefix: []const u8) !Matrix {
        const w = try o.tensor("{s}.weight", .{prefix});
        if (w.shape[0] != x.cols or w.shape[2] != 1) return error.InvalidWeightShape;
        const y = try o.matrix(x.rows, w.shape[1]);
        const weights = try w.halves();
        const start = cpu.rdtsc();
        const offloaded = if (o.convolution) |convolve| try convolve(y, x, weights, 1, 1, 0, 1) else false;
        if (!offloaded) mulMat(y.data, weights, x.data, x.cols);
        linear_stats.cycles += cpu.rdtsc() -% start;
        linear_stats.calls += 1;
        linear_stats.macs += @as(u64, x.rows) * w.shape[1] * x.cols;
        try o.bias(y, prefix);
        return y;
    }

    pub fn biasOf(o: Ops, prefix: []const u8, cols: usize) ![]const f32 {
        const b = try (try o.tensor("{s}.bias", .{prefix})).floats();
        if (b.len != cols) return error.InvalidWeightShape;
        return b;
    }

    fn bias(o: Ops, x: Matrix, prefix: []const u8) !void {
        const b = try o.biasOf(prefix, x.cols);
        for (0..x.rows) |t| {
            for (x.row(t), b) |*v, offset| v.* += offset;
        }
    }

    pub fn conv(o: Ops, x: Matrix, prefix: []const u8, stride: usize, pad: usize, dilation: usize, use_bias: bool) !Matrix {
        const t0 = cpu.rdtsc();
        defer op_stats.conv += cpu.rdtsc() -% t0;
        const w = try o.tensor("{s}.weight", .{prefix});
        const in, const kernel, const out = w.shape;
        const weights = try w.halves();
        if (in != x.cols or kernel > 22) return error.InvalidWeightShape;
        const window = dilation * (kernel - 1) + 1;
        if (x.rows + 2 * pad < window) return error.InvalidFrameCount;
        const rows = (x.rows + 2 * pad - window) / stride + 1;
        op_stats.conv_macs += @as(u64, rows) * out * kernel * in;
        const y = try o.matrix(rows, out);
        if (o.convolution) |convolve| {
            if (try convolve(y, x, weights, kernel, stride, pad, dilation)) {
                if (use_bias) try o.bias(y, prefix);
                return y;
            }
        }
        const saved = o.mark();
        defer o.rewind(saved);
        if (out % lanes == 0) {
            const row_tiles = (rows + tile_rows - 1) / tile_rows;
            const zero = (try o.matrix(1, in)).data;
            @memset(zero, 0);
            var tiled: TileJob = .{
                .job = .{ .run = TileJob.items, .n = out / lanes * ((row_tiles + group_tiles - 1) / group_tiles) },
                .x = x,
                .y = y,
                .weights = try o.packed_(weights, in, kernel, out),
                .zero = zero,
                .kernel = kernel,
                .stride = stride,
                .pad = pad,
                .dilation = dilation,
                .row_tiles = row_tiles,
                .blocks = out / lanes,
                .bias = if (use_bias) try o.biasOf(prefix, out) else null,
            };
            parallel.run(&tiled.job);
            return y;
        }
        // Channel counts that are no multiple of `lanes`: one im2col buffer per core.
        const columns = (try o.matrix(parallel.workers() * rows_per_chunk * kernel, in)).data;
        var job: ConvJob = .{
            .job = .{ .run = ConvJob.rows, .n = rows, .chunk = rows_per_chunk },
            .x = x,
            .y = y,
            .weights = weights,
            .columns = columns,
            .kernel = kernel,
            .stride = stride,
            .pad = pad,
            .dilation = dilation,
        };
        parallel.run(&job.job);
        if (use_bias) try o.bias(y, prefix);
        return y;
    }

    /// Repacks conv weights [out][kernel][in] in place, once, into blocks of
    /// `lanes` output channels: [out / lanes][kernel][in][lanes].
    fn packed_(o: Ops, weights: []const f16, in: usize, kernel: usize, out: usize) ![]const f16 {
        const address = @intFromPtr(weights.ptr);
        for (packed_tensors[0..packed_count]) |p| if (p == address) return weights;
        if (packed_count == packed_tensors.len) return error.TooManyConvTensors;
        const saved = o.mark();
        defer o.rewind(saved);
        const copy: []f16 = @as([*]f16, @ptrCast((try o.matrix(1, (weights.len + 1) / 2)).data.ptr))[0..weights.len];
        @memcpy(copy, weights);
        var job: RepackJob = .{
            .job = .{ .run = RepackJob.blocks, .n = out / lanes },
            .target = @constCast(weights),
            .copy = copy,
            .in = in,
            .kernel = kernel,
        };
        parallel.run(&job.job);
        packed_tensors[packed_count] = address;
        packed_count += 1;
        return weights;
    }

    pub fn transposeConv(o: Ops, x: Matrix, prefix: []const u8, stride: usize, pad: usize) !Matrix {
        const t0 = cpu.rdtsc();
        defer op_stats.transpose_conv += cpu.rdtsc() -% t0;
        const w = try o.tensor("{s}.weight", .{prefix});
        const in, const out, const kernel = w.shape;
        const weights = try w.halves();
        if (in != x.cols or kernel != stride + 2 * pad) return error.InvalidWeightShape;
        const y = try o.matrix(x.rows * stride, out);
        const saved = o.mark();
        defer o.rewind(saved);
        if (o.upsampling) |gpu| {
            const taps = try o.matrix(x.rows, kernel * out);
            try gpu.transpose(y, x, weights, taps, stride, pad);
            try o.bias(y, prefix);
            return y;
        }
        @memset(y.data, 0);
        // Each tap k is one product over all input rows; input row s then adds
        // into output row s * stride + k - pad.
        const z = try o.matrix(x.rows, out);
        for (0..kernel) |k| {
            mulMat(z.data, weights[k * out * in ..][0 .. out * in], x.data, in);
            for (0..x.rows) |source| {
                const t = (source * stride + k) -% pad;
                if (t >= y.rows) continue;
                for (y.row(t), z.row(source)) |*v, contribution| v.* += contribution;
            }
        }
        try o.bias(y, prefix);
        return y;
    }

    fn depthwiseUp(o: Ops, x: Matrix, prefix: []const u8) !Matrix {
        const w = try o.tensor("{s}.pool.weight", .{prefix});
        if (w.shape[0] != 3 or w.shape[1] != x.cols or w.shape[2] != 1) return error.InvalidWeightShape;
        const weights = try w.halves();
        const b = try (try o.tensor("{s}.pool.bias", .{prefix})).floats();
        if (b.len != x.cols) return error.InvalidWeightShape;
        const y = try o.matrix(x.rows * 2, x.cols);
        if (o.upsampling) |gpu| {
            try gpu.depthwise(y, x, weights, b);
            return y;
        }
        for (0..x.rows) |t| {
            const input = x.row(t);
            for (y.row(t * 2), y.row(t * 2 + 1), input, b, 0..) |*even, *odd, value, bias_value, c| {
                const taps = weights[c * 3 ..][0..3];
                even.* = bias_value + value * @as(f32, taps[1]);
                odd.* = bias_value + value * @as(f32, taps[2]);
                if (t + 1 < x.rows) odd.* += x.row(t + 1)[c] * @as(f32, taps[0]);
            }
        }
        return y;
    }

    pub fn lstm(o: Ops, x: Matrix, prefix: []const u8) !Matrix {
        const t0 = cpu.rdtsc();
        defer op_stats.lstm += cpu.rdtsc() -% t0;
        const bias_ih = try (try o.tensor("{s}.bias_ih_l0", .{prefix})).floats();
        const hidden = bias_ih.len / 4;
        if (hidden == 0 or hidden > 512 or bias_ih.len != 4 * hidden) return error.InvalidWeightShape;
        const y = try o.matrix(x.rows, 2 * hidden);
        const saved = o.mark();
        defer o.rewind(saved);
        const gates = try o.matrix(x.rows, hidden * 4);
        const h = (try o.matrix(1, hidden)).data;
        const c = (try o.matrix(1, hidden)).data;
        const previous = (try o.matrix(1, hidden * 4)).data;
        for ([_][]const u8{ "", "_reverse" }, 0..) |suffix, direction| {
            const wih = try o.tensor("{s}.weight_ih_l0{s}", .{ prefix, suffix });
            const whh = try o.tensor("{s}.weight_hh_l0{s}", .{ prefix, suffix });
            const bih = try (try o.tensor("{s}.bias_ih_l0{s}", .{ prefix, suffix })).floats();
            const bhh = try (try o.tensor("{s}.bias_hh_l0{s}", .{ prefix, suffix })).floats();
            if (wih.shape[0] != x.cols or whh.shape[0] != hidden or wih.shape[1] != hidden * 4 or
                whh.shape[1] != hidden * 4 or wih.shape[2] != 1 or whh.shape[2] != 1 or
                bih.len != hidden * 4 or bhh.len != hidden * 4) return error.InvalidWeightShape;
            const weights = try whh.halves();
            mulMat(gates.data, try wih.halves(), x.data, x.cols);
            @memset(h, 0);
            @memset(c, 0);
            for (0..x.rows) |i| {
                const t = if (direction == 0) i else x.rows - 1 - i;
                ggml.mulMatF16(previous, weights, h, hidden);
                const g = gates.row(t);
                for (g, previous, bih, bhh) |*value, recurrent, a, b| value.* += recurrent + a + b;
                for (h, c, 0..) |*output, *cell, j| {
                    cell.* = sigmoid(g[j + hidden]) * cell.* + sigmoid(g[j]) * tanh(g[j + 2 * hidden]);
                    output.* = sigmoid(g[j + 3 * hidden]) * tanh(cell.*);
                }
                @memcpy(y.row(t)[direction * hidden ..][0..hidden], h);
            }
        }
        return y;
    }

    pub fn norm(o: Ops, x: Matrix, prefix: []const u8, weights: []const u8, biases: []const u8, epsilon: f32) !void {
        const w = try (try o.tensor("{s}.{s}", .{ prefix, weights })).floats();
        const b = try (try o.tensor("{s}.{s}", .{ prefix, biases })).floats();
        if (w.len != x.cols or b.len != x.cols) return error.InvalidWeightShape;
        layerNorm(x, w, b, epsilon);
    }

    pub fn adaLayerNorm(o: Ops, x: Matrix, style: Matrix, prefix: []const u8) !void {
        const saved = o.mark();
        defer o.rewind(saved);
        const affine = try o.linear(style, prefix);
        if (affine.cols != 2 * x.cols) return error.InvalidWeightShape;
        const scale = affine.data[0..x.cols];
        for (scale) |*s| s.* += 1;
        layerNorm(x, scale, affine.data[x.cols..], 1e-5);
    }

    fn adaInstance(o: Ops, x: Matrix, style: Matrix, prefix: []const u8) !Matrix {
        const y = try o.matrix(x.rows, x.cols);
        const saved = o.mark();
        defer o.rewind(saved);
        const affine = try o.linear(style, prefix);
        if (affine.cols != 2 * x.cols) return error.InvalidWeightShape;
        const t0 = cpu.rdtsc();
        defer op_stats.adain += cpu.rdtsc() -% t0;
        var job: AdainJob = .{
            .job = .{ .run = AdainJob.groups, .n = (x.cols + AdainJob.width - 1) / AdainJob.width },
            .x = x,
            .y = y,
            .affine = affine.data,
        };
        parallel.run(&job.job);
        return y;
    }

    pub fn adainResidual(o: Ops, x: Matrix, style: Matrix, prefix: []const u8, cols: usize, up: bool) !Matrix {
        var key: [128]u8 = undefined;
        const y = try o.matrix(x.rows * (if (up) @as(usize, 2) else 1), cols);
        const saved = o.mark();
        defer o.rewind(saved);
        var a = try o.adaInstance(x, style, try std.fmt.bufPrint(&key, "{s}.norm1.fc", .{prefix}));
        leaky(a, 0.2);
        if (up) a = try o.depthwiseUp(a, prefix);
        a = try o.conv(a, try std.fmt.bufPrint(&key, "{s}.conv1", .{prefix}), 1, 1, 1, true);
        a = try o.adaInstance(a, style, try std.fmt.bufPrint(&key, "{s}.norm2.fc", .{prefix}));
        leaky(a, 0.2);
        a = try o.conv(a, try std.fmt.bufPrint(&key, "{s}.conv2", .{prefix}), 1, 1, 1, true);
        var shortcut = x;
        if (up) {
            shortcut = try o.matrix(x.rows * 2, x.cols);
            for (0..shortcut.rows) |t| @memcpy(shortcut.row(t), x.row(t / 2));
        }
        if (cols != x.cols)
            shortcut = try o.conv(shortcut, try std.fmt.bufPrint(&key, "{s}.conv1x1", .{prefix}), 1, 0, 1, false);
        if (a.rows != y.rows or shortcut.rows != y.rows or a.cols != cols or shortcut.cols != cols)
            return error.InvalidWeightShape;
        for (y.data, a.data, shortcut.data) |*output, residual, skip| {
            output.* = (residual + skip) * (1.0 / @sqrt(@as(f32, 2.0)));
        }
        return y;
    }

    pub fn snakeResidual(o: Ops, x: Matrix, style: Matrix, prefix: []const u8, kernel: usize) !Matrix {
        const y = try o.matrix(x.rows, x.cols);
        if (o.residual) |residual| offload: {
            const saved = o.mark();
            defer o.rewind(saved);
            var key: [128]u8 = undefined;
            var steps: [3]SnakeStep = undefined;
            for ([_]usize{ 1, 3, 5 }, &steps, 0..) |dilation, *step, i| {
                const w1 = try o.tensor("{s}.convs1.{d}.weight", .{ prefix, i });
                const w2 = try o.tensor("{s}.convs2.{d}.weight", .{ prefix, i });
                if (w1.shape[0] != x.cols or w1.shape[1] != kernel or w1.shape[2] != x.cols or
                    w2.shape[0] != x.cols or w2.shape[1] != kernel or w2.shape[2] != x.cols) return error.InvalidWeightShape;
                step.* = .{
                    .affine1 = (try o.linear(style, try std.fmt.bufPrint(&key, "{s}.adain1.{d}.fc", .{ prefix, i }))).data,
                    .alpha1 = try (try o.tensor("{s}.alpha1.{d}", .{ prefix, i })).floats(),
                    .w1 = try w1.halves(),
                    .dilation = dilation,
                    .affine2 = (try o.linear(style, try std.fmt.bufPrint(&key, "{s}.adain2.{d}.fc", .{ prefix, i }))).data,
                    .alpha2 = try (try o.tensor("{s}.alpha2.{d}", .{ prefix, i })).floats(),
                    .w2 = try w2.halves(),
                    .bias2 = try (try o.tensor("{s}.convs2.{d}.bias", .{ prefix, i })).floats(),
                };
                if (step.affine1.len != 2 * x.cols or step.affine2.len != 2 * x.cols or step.alpha1.len != x.cols or
                    step.alpha2.len != x.cols or step.bias2.len != x.cols) return error.InvalidWeightShape;
            }
            const pack = (try o.matrix(1, 23 * x.cols)).data;
            const t0 = cpu.rdtsc();
            defer op_stats.blocks += cpu.rdtsc() -% t0;
            if (!try residual.snake(y, x, kernel, &steps, pack)) break :offload;
            op_stats.conv_macs += 6 * @as(u64, x.rows) * x.cols * kernel * x.cols;
            return y;
        }
        @memcpy(y.data, x.data);
        const saved = o.mark();
        var key: [128]u8 = undefined;
        for ([_]usize{ 1, 3, 5 }, 0..) |dilation, i| {
            defer o.rewind(saved);
            var z = try o.adaInstance(y, style, try std.fmt.bufPrint(&key, "{s}.adain1.{d}.fc", .{ prefix, i }));
            try snake(z, try (try o.tensor("{s}.alpha1.{d}", .{ prefix, i })).floats());
            z = try o.conv(z, try std.fmt.bufPrint(&key, "{s}.convs1.{d}", .{ prefix, i }), 1, (kernel / 2) * dilation, dilation, true);
            z = try o.adaInstance(z, style, try std.fmt.bufPrint(&key, "{s}.adain2.{d}.fc", .{ prefix, i }));
            try snake(z, try (try o.tensor("{s}.alpha2.{d}", .{ prefix, i })).floats());
            z = try o.conv(z, try std.fmt.bufPrint(&key, "{s}.convs2.{d}", .{ prefix, i }), 1, kernel / 2, 1, true);
            if (z.rows != y.rows or z.cols != y.cols) return error.InvalidWeightShape;
            add(y, z);
        }
        return y;
    }
};

pub fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

pub fn tanh(x: f32) f32 {
    return 2 * sigmoid(2 * x) - 1;
}

pub fn leaky(m: Matrix, slope: f32) void {
    for (m.data) |*v| v.* = if (v.* < 0) v.* * slope else v.*;
}

pub fn add(a: Matrix, b: Matrix) void {
    for (a.data, b.data) |*x, y| x.* += y;
}

fn layerNorm(x: Matrix, weight: []const f32, bias: []const f32, epsilon: f32) void {
    const t0 = cpu.rdtsc();
    defer op_stats.norm += cpu.rdtsc() -% t0;
    const n: f32 = @floatFromInt(x.cols);
    for (0..x.rows) |t| {
        const row = x.row(t);
        var sum: f32 = 0;
        for (row) |v| sum += v;
        const mean = sum / n;
        var variance: f32 = 0;
        for (row) |v| variance += (v - mean) * (v - mean);
        const inv = 1.0 / @sqrt(variance / n + epsilon);
        for (row, weight, bias) |*v, w, b| v.* = (v.* - mean) * inv * w + b;
    }
}

fn snake(x: Matrix, alpha: []const f32) !void {
    if (alpha.len != x.cols) return error.InvalidWeightShape;
    const t0 = cpu.rdtsc();
    defer op_stats.snake += cpu.rdtsc() -% t0;
    var job: SnakeJob = .{ .job = .{ .run = SnakeJob.rows, .n = x.rows, .chunk = 32 }, .x = x, .alpha = alpha };
    parallel.run(&job.job);
}

/// Snake activation rows, split over the cores.
const SnakeJob = struct {
    job: parallel.Job,
    x: Matrix,
    alpha: []const f32,

    fn rows(job: *parallel.Job, _: usize, first: usize, end: usize) void {
        const j: *SnakeJob = @fieldParentPtr("job", job);
        const n = 8;
        const W = @Vector(n, f32);
        const cols = j.x.cols;
        for (first..end) |t| {
            const row = j.x.row(t);
            var c: usize = 0;
            while (c + n <= cols) : (c += n) {
                const a: W = j.alpha[c..][0..n].*;
                const x: W = row[c..][0..n].*;
                row[c..][0..n].* = x + sinSquared(n, x * a) / a;
            }
            for (row[c..], j.alpha[c..]) |*value, a| value.* += sinSquared(1, @splat(value.* * a))[0] / a;
        }
    }
};

/// sin^2(y) within about 1.3e-7 (one ulp of 1) for |y| below 2^15: y less the
/// nearest multiple q of pi/2 (in three parts, Cody and Waite) is r in
/// [-pi/4, pi/4], whose sine comes from the Cephes sinf polynomial; sin^2(y) is
/// sin^2(r) for even q and 1 - sin^2(r) for odd q.
fn sinSquared(comptime n: usize, y: @Vector(n, f32)) @Vector(n, f32) {
    const W = @Vector(n, f32);
    const q = @round(y * @as(W, @splat(2.0 / std.math.pi)));
    var r = y - q * @as(W, @splat(1.5703125));
    r -= q * @as(W, @splat(4.837512969970703125e-4));
    r -= q * @as(W, @splat(7.54978995489188216e-8));
    const r2 = r * r;
    var p: W = @splat(-1.9515295891e-4);
    p = p * r2 + @as(W, @splat(8.3321608736e-3));
    p = p * r2 + @as(W, @splat(-1.6666654611e-1));
    const s = r + r * r2 * p;
    const square = s * s;
    const half = q * @as(W, @splat(0.5));
    return @select(f32, half != @floor(half), @as(W, @splat(1)) - square, square);
}
