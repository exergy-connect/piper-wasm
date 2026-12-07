//! Winograd minimal filtering for the stride-1 convolutions with kernels of
//! 3, 5 and 7 taps: F(8,3), F(6,5) and F(4,7) over the same ten points
//! (0, +-1, +-2, +-1/2, +-3 and infinity). A tile of m output rows (m + r - 1
//! = 10) costs ten channel products instead of m * r, so the three kernels
//! take 0.42, 0.33 and 0.36 of the direct multiply-adds.
//!
//! Each convolution is three passes: the input transform turns every
//! tile's ten input rows into ten rows, one per point (V = B^T x); ten
//! matrix products multiply each point's rows by its transformed weights
//! (M = V U); the output transform combines a tile's ten products into its
//! m output rows (y = A^T M), adds the bias, and finishes them as the
//! caller's epilogue says. With dilation d, a tile's rows are d apart, so
//! tiles of the d residues interleave. Small convolutions run the passes
//! fused per group of tiles, in buffers that stay in the core's caches.
//!
//! The transformed weights U = G w are F32 (from the F16 weights), so the
//! result differs from the direct convolution by about 1e-5 of its range,
//! twenty times less than the F16 weights' own rounding.
const std = @import("std");
const madd = @import("../../../compute/madd.zig");
const gguf = @import("gguf.zig");
const ops = @import("ops.zig");
const vector = @import("kernels.zig");
const parallel = @import("../../../compute/parallel.zig");
const smp = @import("../../../arch.zig").smp;
const cpu = @import("../../../arch.zig").cpu;
const Matrix = ops.Matrix;

const width = 8;
const V = @Vector(width, f32);

/// Points per tile: m + r - 1.
pub const points = 10;
/// Output channels per weight block in the products.
const lanes = 16;
/// Tiles per row group of the products' micro-kernel.
const tile_rows = 6;
/// Row groups per work item of the products.
const group_tiles = 8;

/// B^T for the ten points, rows scaled to integers (G carries the scales).
/// Rows 2k - 1 and 2k (points p and -p) differ only in the sign of the odd
/// columns.
const bt = [points][points]f32{
    .{ 36, 0, -193, 0, 210, 0, -57, 0, 4, 0 },
    .{ 0, -36, -36, 157, 157, -53, -53, 4, 4, 0 },
    .{ 0, 36, -36, -157, 157, 53, -53, -4, 4, 0 },
    .{ 0, 18, 9, -92, -46, 82, 41, -8, -4, 0 },
    .{ 0, -18, 9, 92, -46, -82, 41, 8, -4, 0 },
    .{ 0, 2304, 4608, -3136, -6272, 896, 1792, -64, -128, 0 },
    .{ 0, -2304, 4608, 3136, -6272, -896, 1792, 64, -128, 0 },
    .{ 0, -12, -4, 63, 21, -63, -21, 12, 4, 0 },
    .{ 0, 12, -4, -63, 21, 63, -21, -12, 4, 0 },
    .{ 0, 36, 0, -193, 0, 210, 0, -57, 0, 4 },
};
/// The finite points of the pairs (rows 2k - 1 and 2k are p and -p).
const pair_points = [4]f64{ 1, 2, 0.5, 3 };
/// The scales that make B^T's rows integers, divided out of G's.
const scales = [points]f64{ 36, 144, 144, 1800, 1800, 1575, 1575, 25200, 25200, 4 };

fn point(j: usize) f64 {
    if (j == 0) return 0;
    const p = pair_points[(j - 1) / 2];
    return if (j % 2 == 1) p else -p;
}

/// G[j][k] for r taps: p_j^k over the row's scale; the point at infinity
/// takes the last tap.
fn g(j: usize, k: usize, r: usize) f64 {
    if (j == points - 1) return if (k == r - 1) 1.0 / scales[j] else 0;
    return power(point(j), k) / scales[j];
}

fn power(p: f64, k: usize) f64 {
    var result: f64 = 1;
    for (0..k) |_| result *= p;
    return result;
}

/// Bytes of the transformed weights of a convolution from `in` to `out`
/// channels.
pub fn transformedBytes(in: usize, out: usize) usize {
    return points * in * out * 4;
}

/// Whether `conv` takes a convolution of `kernel` taps from `in` to `out`
/// channels.
pub fn handles(kernel: usize, in: usize, out: usize) bool {
    return (kernel == 3 or kernel == 5 or kernel == 7) and in % width == 0 and out % lanes == 0;
}

// --- Transformed weights -----------------------------------------------------

/// Transformed weights live here for as long as the engine runs, found by
/// the address of the F16 weights they came from.
var store: [144 * 1024 * 1024]u8 align(64) = undefined;
var store_used: usize = 0;
var cached: [128]struct { source: usize, u: []const f32 } = undefined;
var cached_len: usize = 0;

/// Forget every transformed weight (a new voice is loading).
pub fn reset() void {
    store_used = 0;
    cached_len = 0;
}

/// Transform `w` now if `conv` takes it, so that synthesis never waits for
/// it.
pub fn prepare(w: gguf.Tensor) !void {
    if (w.rank == 3 and w.kind == .f16 and handles(w.shape[1], w.shape[0], w.shape[2])) _ = try transformed(w);
}

/// Transform the weights of `content` now, found later by `key` instead:
/// for weights built in a temporary buffer, such as part of a wider
/// kernel's taps. `key` names bytes of its own (no other tensor starts
/// there) and has the shape of `content`.
pub fn prepareAs(content: gguf.Tensor, key: gguf.Tensor) !void {
    if (content.kind != .f16 or key.kind != .f16 or !std.mem.eql(usize, &content.shape, &key.shape) or
        !handles(content.shape[1], content.shape[0], content.shape[2])) return error.InvalidWeightShape;
    _ = try transformedAs(content, @intFromPtr(key.bytes.ptr));
}

/// U[point][out / lanes][in][lanes] for weights laid out [out][kernel][in].
fn transformed(w: gguf.Tensor) ![]const f32 {
    return transformedAs(w, @intFromPtr(w.bytes.ptr));
}

fn transformedAs(w: gguf.Tensor, address: usize) ![]const f32 {
    const weights = try w.halves();
    for (cached[0..cached_len]) |c| if (c.source == address) return c.u;
    const in, const kernel, const out = w.shape;
    const size = points * out * in;
    if (cached_len == cached.len or store_used + size * 4 > store.len) return error.OutOfWinogradStore;
    const u: []f32 = @as([*]f32, @ptrCast(@alignCast(&store[store_used])))[0..size];
    var job: WeightJob = .{ .u = u, .weights = weights, .in = in, .kernel = kernel, .out = out };
    vector.split(.winograd_weights, out, 1, &job, WeightJob.run);
    store_used += std.mem.alignForward(usize, size * 4, 64);
    cached[cached_len] = .{ .source = address, .u = u };
    cached_len += 1;
    return u;
}

const WeightJob = struct {
    u: []f32,
    weights: []const f16,
    in: usize,
    kernel: usize,
    out: usize,

    fn run(j: *WeightJob, first: usize, end: usize) void {
        for (first..end) |o| {
            for (0..points) |p| {
                const row = j.u[((p * (j.out / lanes) + o / lanes) * j.in) * lanes ..];
                for (0..j.in) |i| {
                    var sum: f64 = 0;
                    for (0..j.kernel) |k| sum += g(p, k, j.kernel) * @as(f64, j.weights[(o * j.kernel + k) * j.in + i]);
                    row[i * lanes + o % lanes] = @floatCast(sum);
                }
            }
        }
    }
};

// --- The convolution ---------------------------------------------------------

/// What the output transform does with each output row y = conv(x) + bias.
pub const Epilogue = union(enum) {
    /// Store y.
    store: Matrix,
    /// Store leaky(y).
    leaky: struct { y: Matrix, slope: f32 },
    /// WaveNet's gate over y's two halves: acts = tanh(y[:half]) * sigmoid(y[half:]).
    gate: struct { acts: Matrix },
    /// Store y, and leaky(y) into `activated`.
    activate: struct { y: Matrix, activated: Matrix, slope: f32 },
    /// Store y + add, and leaky(y + add) into `activated`: a residual
    /// block's x1 and the next convolution's input.
    residual: struct { y: Matrix, add: Matrix, activated: Matrix, slope: f32 },
    /// Join y + x1 into rows [offset, offset + sum.rows) of the stage sum,
    /// as vector.joinBlock does; other rows are dropped.
    join: struct { sum: Matrix, x1: Matrix, offset: usize, join: vector.Join },
};

/// y = conv(x) + bias with stride 1, zero padding `pad` at both ends, and
/// `dilation`; `scratch` holds the transforms until the caller rewinds it.
pub fn conv(o: ops.Ops, x: Matrix, w: gguf.Tensor, bias: ?[]const f32, pad: usize, dilation: usize) !Matrix {
    const y = try o.matrix(try outputRows(x, w, pad, dilation), w.shape[2]);
    try convInto(o, x, w, bias, pad, dilation, .{ .store = y });
    return y;
}

fn outputRows(x: Matrix, w: gguf.Tensor, pad: usize, dilation: usize) !usize {
    const in, const kernel, const out = w.shape;
    if (!handles(kernel, in, out) or in != x.cols) return error.InvalidWeightShape;
    const window = dilation * (kernel - 1) + 1;
    if (x.rows + 2 * pad < window) return error.InvalidFrameCount;
    return x.rows + 2 * pad - window + 1;
}

/// Transformed weights up to this size run fused: each work item takes a
/// group of tiles through all three passes in its own buffers, reading
/// all of U. Larger ones run each pass over all tiles, so that a product
/// item reads one point's block of U for many tiles.
const fused_weight_bytes = 1024 * 1024;
/// Floats of V and M in one worker's fused buffers.
const local_floats = 64 * 1024;
/// Bytes of V and M in one chunk of the three-pass convolution.
const three_pass_bytes = 4 * 1024 * 1024;
/// Bytes of V rows in one group of the three-pass products.
const multiply_panel_bytes = 128 * 1024;
/// Most tiles in one fused item: enough items to keep every core busy.
const most_group = 12;
/// Fused weights larger than this (a core's L2) stream from L3 once per
/// group, so their groups grow as far as the cores' balance allows.
const l2_bytes = 256 * 1024;
/// Most tiles in one group of a convolution with large fused weights.
const most_large_group = 48;
/// Each worker's TSC cycles in the fused convolution's input transform,
/// products and output transform (piper.profile).
pub var fused_cycles: [smp.MAX_CORES][3]u64 = @splat(@splat(0));
var locals: [smp.MAX_CORES][local_floats]f32 align(64) = undefined;

/// conv(x) + bias as `epilogue` says; every matrix it names has the
/// convolution's output rows and channels, but the stage sum.
pub fn convInto(o: ops.Ops, x: Matrix, w: gguf.Tensor, bias: ?[]const f32, pad: usize, dilation: usize, epilogue: Epilogue) !void {
    return convRows(o, x, w, bias, pad, try outputRows(x, w, pad, dilation), dilation, epilogue);
}

/// `rows` output rows of conv(x) + bias as `epilogue` says, where output
/// row r reads input rows r - pad + k * dilation and rows outside x are
/// zero: a range of a longer convolution when x holds the range's input
/// rows and padding only stands for the sequence's ends.
pub fn convRows(o: ops.Ops, x: Matrix, w: gguf.Tensor, bias: ?[]const f32, pad: usize, rows: usize, dilation: usize, epilogue: Epilogue) !void {
    const in, const kernel, const out = w.shape;
    if (!handles(kernel, in, out) or in != x.cols) return error.InvalidWeightShape;
    switch (epilogue) {
        .store => |y| if (y.rows != rows or y.cols != out) return error.InvalidWeightShape,
        .leaky => |e| if (e.y.rows != rows or e.y.cols != out) return error.InvalidWeightShape,
        .gate => |e| if (e.acts.rows != rows or 2 * e.acts.cols != out or e.acts.cols % width != 0) return error.InvalidWeightShape,
        .activate => |e| if (e.y.rows != rows or e.activated.rows != rows or e.y.cols != out or e.activated.cols != out) return error.InvalidWeightShape,
        .residual => |e| if (e.y.rows != rows or e.add.rows != rows or e.activated.rows != rows or e.y.cols != out) return error.InvalidWeightShape,
        .join => |e| if (e.x1.rows != rows or e.offset + e.sum.rows > rows or e.sum.cols != out) return error.InvalidWeightShape,
    }
    const m = points - kernel + 1;
    const tiles = (rows + dilation * m - 1) / (dilation * m) * dilation;
    var plan: Plan = .{
        .x = x,
        .u = try transformed(w),
        .bias = bias,
        .epilogue = epilogue,
        .rows = rows,
        .in = in,
        .out = out,
        .m = m,
        .dilation = dilation,
        .pad = pad,
        .tiles = tiles,
    };
    const group = fusedGroup(plan.u.len * 4, tiles, in, out);
    if (plan.u.len * 4 <= fused_weight_bytes and group >= tile_rows) {
        const start = cpu.rdtsc();
        defer vector.cycles.getPtr(.winograd_fused).* += cpu.rdtsc() -% start;
        var job: FusedJob = .{ .job = .{ .run = FusedJob.run, .n = (tiles + group - 1) / group }, .plan = &plan, .group = group };
        parallel.run(&job.job);
        return;
    }
    // Tiles a chunk at a time, so that V and M stay in the caches.
    const chunk = @max(tile_rows * group_tiles, three_pass_bytes / (points * (in + out) * 4) / (tile_rows * group_tiles) * (tile_rows * group_tiles));
    const saved = o.mark();
    defer o.rewind(saved);
    const v = try o.matrix(points * @min(chunk, tiles), in);
    const products = try o.matrix(points * @min(chunk, tiles), out);
    var first: usize = 0;
    while (first < tiles) : (first += chunk) {
        const part: Tiles = .{ .first = first, .count = @min(chunk, tiles - first), .plane = @min(chunk, tiles - first) };
        // As few groups as keep each group's rows of V in L2: every group
        // reads all of U, which large convolutions stream from memory.
        const most_tiles = @max(tile_rows, multiply_panel_bytes / (in * 4) / tile_rows * tile_rows);
        const groups = (part.count + most_tiles - 1) / most_tiles;
        const span = ((part.count + groups - 1) / groups + tile_rows - 1) / tile_rows * tile_rows;
        const pass: Pass = .{ .plan = &plan, .tiles = part, .v = v.data, .products = products.data, .groups = (part.count + span - 1) / span, .span = span };
        vector.split(.winograd_in, part.count, 8, pass, Pass.input);
        vector.split(.winograd_products, points * pass.groups * (out / lanes), 1, pass, Pass.multiply);
        vector.split(.winograd_out, part.count, 8, pass, Pass.output);
    }
}

/// Tiles in one item of the fused convolution: small enough for the
/// worker's buffers, and for weights beyond L2 as large as lets every
/// worker take an even share of items.
fn fusedGroup(weight_bytes: usize, tiles: usize, in: usize, out: usize) usize {
    const fits = local_floats / (points * (in + out)) / tile_rows * tile_rows;
    if (weight_bytes <= l2_bytes) return @min(most_group, fits);
    const limit = @min(most_large_group, fits);
    if (limit < tile_rows) return limit;
    const workers = @max(1, parallel.workers());
    var rounds: usize = 1;
    while (true) : (rounds += 1) {
        const group = (tiles + rounds * workers - 1) / (rounds * workers);
        const rounded = @max(tile_rows, (group + tile_rows - 1) / tile_rows * tile_rows);
        if (rounded <= limit) return rounded;
    }
}

/// One convolution.
const Plan = struct {
    x: Matrix,
    u: []const f32,
    bias: ?[]const f32,
    epilogue: Epilogue,
    rows: usize,
    in: usize,
    out: usize,
    m: usize,
    dilation: usize,
    pad: usize,
    tiles: usize,
};

/// Tiles [first, first + count) in buffers whose point planes hold `plane`
/// tiles each: V[point][plane][in] and M[point][plane][out], with tile
/// `first` in row 0 of each plane.
const Tiles = struct { first: usize, count: usize, plane: usize };

/// The three-pass convolution's passes, split over the cores.
const Pass = struct {
    plan: *const Plan,
    tiles: Tiles,
    v: []f32,
    products: []f32,
    groups: usize = 0,
    /// Tiles in one group of the products.
    span: usize = 0,

    fn input(p: Pass, first: usize, end: usize) void {
        transformTiles(p.plan, p.tiles, p.v, p.tiles.first + first, p.tiles.first + end);
    }

    fn multiply(p: Pass, first: usize, end: usize) void {
        const blocks = p.plan.out / lanes;
        for (first..end) |item| {
            const point_index = item / (p.groups * blocks);
            const group = item / blocks % p.groups;
            const block = item % blocks;
            const t = group * p.span;
            multiplyTiles(p.plan, p.tiles, p.v, p.products, point_index, block, t, @min(t + p.span, p.tiles.count));
        }
    }

    fn output(p: Pass, first: usize, end: usize) void {
        finishTiles(p.plan, p.tiles, p.products, p.tiles.first + first, p.tiles.first + end);
    }
};

/// The fused convolution: each item is a group of tiles through all three
/// passes in the worker's own buffers.
const FusedJob = struct {
    job: parallel.Job,
    plan: *const Plan,
    group: usize,

    fn run(job: *parallel.Job, worker: usize, first: usize, end: usize) void {
        const j: *FusedJob = @fieldParentPtr("job", job);
        const plan = j.plan;
        const local = &locals[worker];
        const v = local[0 .. points * j.group * plan.in];
        const products = local[v.len..][0 .. points * j.group * plan.out];
        for (first..end) |item| {
            const tiles: Tiles = .{ .first = item * j.group, .count = @min(j.group, plan.tiles - item * j.group), .plane = j.group };
            const c0 = cpu.rdtsc();
            transformTiles(plan, tiles, v, tiles.first, tiles.first + tiles.count);
            const c1 = cpu.rdtsc();
            for (0..points) |point_index| {
                for (0..plan.out / lanes) |block| multiplyTiles(plan, tiles, v, products, point_index, block, 0, tiles.count);
            }
            const c2 = cpu.rdtsc();
            finishTiles(plan, tiles, products, tiles.first, tiles.first + tiles.count);
            const c3 = cpu.rdtsc();
            const parts = &fused_cycles[worker];
            parts[0] +%= c1 -% c0;
            parts[1] +%= c2 -% c1;
            parts[2] +%= c3 -% c2;
        }
    }
};

/// Walks tiles [first, end) without dividing: each tile's first output row.
const Walk = struct {
    block_row: usize,
    residue: usize,
    dilation: usize,
    block_rows: usize,

    fn init(plan: *const Plan, first: usize) Walk {
        return .{
            .block_row = first / plan.dilation * plan.dilation * plan.m,
            .residue = first % plan.dilation,
            .dilation = plan.dilation,
            .block_rows = plan.dilation * plan.m,
        };
    }

    fn row(w: Walk) usize {
        return w.block_row + w.residue;
    }

    fn next(w: *Walk) void {
        w.residue += 1;
        if (w.residue == w.dilation) {
            w.residue = 0;
            w.block_row += w.block_rows;
        }
    }
};

/// V = B^T x for tiles [first, end), over each tile's ten input rows, zero
/// outside x.
fn transformTiles(plan: *const Plan, tiles: Tiles, v: []f32, first: usize, end: usize) void {
    switch (plan.in) {
        inline 32, 64, 128, 192, 256 => |in| transformIn(in, plan, tiles, v, first, end),
        else => transformIn(null, plan, tiles, v, first, end),
    }
}

fn transformIn(comptime fixed: ?usize, plan: *const Plan, tiles: Tiles, v: []f32, first: usize, end: usize) void {
    @setFloatMode(.optimized);
    const in = fixed orelse plan.in;
    const x = plan.x;
    const pad = plan.pad;
    const span = plan.dilation * in;
    const zero: [width]f32 = @splat(0);
    const plane = tiles.plane * in;
    var walk: Walk = .init(plan, first);
    for (first..end) |tile| {
        defer walk.next();
        const dst = v[(tile - tiles.first) * in ..];
        const row = walk.row();
        if (row >= pad and row - pad + (points - 1) * plan.dilation < x.rows) {
            // The whole window inside x: rows `span` floats apart.
            const base = x.data[(row - pad) * in ..];
            var c: usize = 0;
            while (c < in) : (c += width) {
                var d: [points]V = undefined;
                inline for (&d, 0..) |*e, p| e.* = base[p * span + c ..][0..width].*;
                var t: [points]V = undefined;
                transformInput(&d, &t);
                inline for (t, 0..) |e, p| dst[p * plane + c ..][0..width].* = e;
            }
            continue;
        }
        const start = @as(isize, @intCast(row)) - @as(isize, @intCast(pad));
        var src: [points][*]const f32 = undefined;
        var step: [points]usize = undefined;
        for (&src, &step, 0..) |*source, *n, p| {
            const r = start + @as(isize, @intCast(p * plan.dilation));
            if (r >= 0 and r < x.rows) {
                source.* = x.data[@as(usize, @intCast(r)) * in ..].ptr;
                n.* = width;
            } else {
                source.* = &zero;
                n.* = 0;
            }
        }
        var c: usize = 0;
        while (c < in) : (c += width) {
            var d: [points]V = undefined;
            inline for (&d, 0..) |*e, p| e.* = src[p][0..width].*;
            var t: [points]V = undefined;
            transformInput(&d, &t);
            inline for (t, 0..) |e, p| dst[p * plane + c ..][0..width].* = e;
            inline for (&src, step) |*source, n| source.* += n;
        }
    }
}

/// t = B^T d, with each pair of rows from shared even and odd sums.
inline fn transformInput(d: *const [points]V, t: *[points]V) void {
    inline for (.{ 0, points - 1 }) |row| {
        var sum: V = @splat(0);
        inline for (0..points) |col| {
            if (bt[row][col] != 0) sum += d[col] * @as(V, @splat(bt[row][col]));
        }
        t[row] = sum;
    }
    inline for (0..4) |pair| {
        const row = 2 * pair + 1;
        var odd: V = @splat(0);
        var even: V = @splat(0);
        inline for (1..points - 1) |col| {
            if (bt[row][col] != 0) {
                const term = d[col] * @as(V, @splat(bt[row][col]));
                if (col % 2 == 1) odd += term else even += term;
            }
        }
        t[row] = even + odd;
        t[row + 1] = even - odd;
    }
}

/// M[point] = V[point] U[point] for local tiles [first, end) by the
/// `lanes` channels of `block`, tile_rows tiles at a time, every V value
/// broadcast against a vector of weights. The usual channel counts get
/// their own unrolled copies.
fn multiplyTiles(plan: *const Plan, tiles: Tiles, v: []const f32, products: []f32, point_index: usize, block: usize, first: usize, end: usize) void {
    switch (plan.in) {
        inline 32, 64, 128, 192 => |in| multiplyIn(in, plan, tiles, v, products, point_index, block, first, end),
        else => multiplyIn(null, plan, tiles, v, products, point_index, block, first, end),
    }
}

fn multiplyIn(comptime fixed: ?usize, plan: *const Plan, tiles: Tiles, v: []const f32, products: []f32, point_index: usize, block: usize, first: usize, end: usize) void {
    @setFloatMode(.optimized);
    const in = fixed orelse plan.in;
    const out = plan.out;
    const u = plan.u[(point_index * (out / lanes) + block) * in * lanes ..][0 .. in * lanes];
    const plane = v[point_index * tiles.plane * in ..];
    const dst_plane = products[point_index * tiles.plane * out + block * lanes ..];
    var t = first;
    while (t < end) : (t += tile_rows) {
        var r: [tile_rows][*]const f32 = undefined;
        inline for (&r, 0..) |*row, q| row.* = plane[@min(t + q, end - 1) * in ..].ptr;
        var acc: [tile_rows][2]V = @splat(@splat(@splat(0)));
        for (0..in) |i| accumulate(&acc, r, u, i);
        inline for (acc, 0..) |a, q| {
            if (t + q < end) {
                const dst = dst_plane[(t + q) * out ..];
                dst[0..width].* = a[0];
                dst[width..lanes].* = a[1];
            }
        }
    }
}

inline fn accumulate(acc: *[tile_rows][2]V, r: [tile_rows][*]const f32, u: []const f32, i: usize) void {
    const w0: V = u[i * lanes ..][0..width].*;
    const w1: V = u[i * lanes + width ..][0..width].*;
    inline for (acc, r) |*a, row| {
        const b: V = @splat(row[i]);
        a[0] = madd.mulAdd(V, b, w0, a[0]);
        a[1] = madd.mulAdd(V, b, w1, a[1]);
    }
}

/// y = A^T M + bias for tiles [first, end), through the epilogue.
fn finishTiles(plan: *const Plan, tiles: Tiles, products: []const f32, first: usize, end: usize) void {
    switch (plan.epilogue) {
        inline else => |epilogue| switch (plan.m) {
            inline 8, 6, 4 => |m| finishM(m, epilogue, plan, tiles, products, first, end),
            else => unreachable,
        },
    }
}

fn finishM(comptime m: usize, epilogue: anytype, plan: *const Plan, tiles: Tiles, products: []const f32, first: usize, end: usize) void {
    switch (plan.out) {
        inline 32, 64, 128 => |out| finishOut(m, out, epilogue, plan, tiles, products, first, end),
        else => finishOut(m, null, epilogue, plan, tiles, products, first, end),
    }
}

fn finishOut(comptime m: usize, comptime fixed: ?usize, epilogue: anytype, plan: *const Plan, tiles: Tiles, products: []const f32, first: usize, end: usize) void {
    @setFloatMode(.optimized);
    const out = fixed orelse plan.out;
    const rows = plan.rows;
    const dilation = plan.dilation;
    var walk: Walk = .init(plan, first);
    for (first..end) |tile| {
        defer walk.next();
        const row0 = walk.row();
        const src = products[(tile - tiles.first) * out ..];
        // Tiles whose rows all land get the epilogue without row checks.
        const whole = row0 + (m - 1) * dilation < rows and inside(epilogue, row0, row0 + (m - 1) * dilation);
        if (comptime @hasField(@TypeOf(epilogue), "acts")) {
            const half = out / 2;
            var c: usize = 0;
            while (c < half) : (c += width) {
                const a = column(m, plan, tiles, src, out, c);
                const b = column(m, plan, tiles, src, out, half + c);
                inline for (0..m) |k| {
                    const row = row0 + k * dilation;
                    if (whole or row < rows) epilogue.acts.data[row * half + c ..][0..width].* = vector.tanh(a[k]) * vector.sigmoid(b[k]);
                }
            }
            continue;
        }
        var c: usize = 0;
        while (c < out) : (c += width) {
            const ys = column(m, plan, tiles, src, out, c);
            inline for (0..m) |k| {
                const row = row0 + k * dilation;
                if (whole or (row < rows and inside(epilogue, row, row))) finish(epilogue, out, row * out + c, ys[k]);
            }
        }
    }
}

/// A tile's m output rows of channels [c, c + width): A^T M + bias.
inline fn column(comptime m: usize, plan: *const Plan, tiles: Tiles, src: []const f32, out: usize, c: usize) [m]V {
    const plane = tiles.plane * out;
    var mv: [points]V = undefined;
    inline for (&mv, 0..) |*e, p| e.* = src[p * plane + c ..][0..width].*;
    // Pairs: p^k (M[+p] + (-1)^k M[-p]).
    var sum: [4]V = undefined;
    var diff: [4]V = undefined;
    inline for (0..4) |pair| {
        sum[pair] = mv[2 * pair + 1] + mv[2 * pair + 2];
        diff[pair] = mv[2 * pair + 1] - mv[2 * pair + 2];
    }
    const b: V = if (plan.bias) |values| values[c..][0..width].* else @splat(0);
    var ys: [m]V = undefined;
    inline for (&ys, 0..) |*y, k| {
        var acc: V = b;
        if (k == 0) acc += mv[0];
        if (k == m - 1) acc += mv[points - 1];
        inline for (0..4) |pair| {
            const scale: f32 = comptime @floatCast(power(pair_points[pair], k));
            acc += (if (k % 2 == 0) sum[pair] else diff[pair]) * @as(V, @splat(scale));
        }
        y.* = acc;
    }
    return ys;
}

/// Whether rows [first, last] all reach the epilogue's output.
inline fn inside(epilogue: anytype, first: usize, last: usize) bool {
    if (@hasField(@TypeOf(epilogue), "offset")) return first >= epilogue.offset and last < epilogue.offset + epilogue.sum.rows;
    return true;
}

/// The epilogue for the `width` channels at `at` (row * out + channel).
inline fn finish(epilogue: anytype, out: usize, at: usize, y: V) void {
    const E = @TypeOf(epilogue);
    if (E == Matrix) {
        epilogue.data[at..][0..width].* = y;
    } else if (@hasField(E, "offset")) {
        const block = y + @as(V, epilogue.x1.data[at..][0..width].*);
        const dst = epilogue.sum.data[at - epilogue.offset * out ..][0..width];
        dst.* = switch (epilogue.join) {
            .first => block,
            .middle => @as(V, dst.*) + block,
            .last => |l| vector.leakyV((@as(V, dst.*) + block) * @as(V, @splat(l.scale)), l.slope),
        };
    } else if (!@hasField(E, "activated")) {
        epilogue.y.data[at..][0..width].* = vector.leakyV(y, epilogue.slope);
    } else if (!@hasField(E, "add")) {
        epilogue.y.data[at..][0..width].* = y;
        epilogue.activated.data[at..][0..width].* = vector.leakyV(y, epilogue.slope);
    } else {
        const x1 = y + @as(V, epilogue.add.data[at..][0..width].*);
        epilogue.y.data[at..][0..width].* = x1;
        epilogue.activated.data[at..][0..width].* = vector.leakyV(x1, epilogue.slope);
    }
}
