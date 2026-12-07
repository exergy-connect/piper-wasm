//! Piper's vector kernels beside Kokoro's convolutions: elementwise passes
//! and self-attention, split over the cores (compute/parallel). Every item
//! writes its own outputs, so results do not depend on the split.
const std = @import("std");
const madd = @import("../../../compute/madd.untool.zig");
const ops = @import("../kokoro/ops.untool.zig");
const parallel = @import("../../../compute/parallel.untool.zig");
const cpu = @import("../../../arch.untool.zig").cpu;
const Matrix = ops.Matrix;

const width = 8;
const V = @Vector(width, f32);

/// Floats per work item of an elementwise pass.
const span = 4096;

/// The kernels, as piper.profile reports them.
pub const Kind = enum { leaky, add, join, interleave, gate, gelu, norm, output, attention, winograd_weights, winograd_in, winograd_products, winograd_out, winograd_fused, rows, prior };
/// TSC cycles each kind of kernel took, dispatch and waiting included.
pub var cycles: std.EnumArray(Kind, u64) = .initFill(0);

/// Run `body(context, first, end)` over [0, n) on every core, `chunk` at a time.
pub fn split(kind: Kind, n: usize, chunk: usize, context: anytype, comptime body: fn (@TypeOf(context), usize, usize) void) void {
    const start = cpu.rdtsc();
    defer cycles.getPtr(kind).* += cpu.rdtsc() -% start;
    const Context = @TypeOf(context);
    const Job = struct {
        job: parallel.Job,
        context: Context,

        fn run(job: *parallel.Job, _: usize, first: usize, end: usize) void {
            const self: *@This() = @alignCast(@fieldParentPtr("job", job));
            body(self.context, first, end);
        }
    };
    var job: Job = .{ .job = .{ .run = Job.run, .n = n, .chunk = chunk }, .context = context };
    parallel.run(&job.job);
}

/// Pieces of `len` floats, `span` at a time.
fn pieces(len: usize) usize {
    return (len + span - 1) / span;
}

pub fn leakyV(x: V, slope: f32) V {
    return @select(f32, x < @as(V, @splat(0)), x * @as(V, @splat(slope)), x);
}

/// dst = leaky(src).
pub fn leakyInto(dst: Matrix, src: Matrix, slope: f32) void {
    const C = struct { dst: []f32, src: []const f32, slope: f32 };
    split(.leaky, pieces(dst.data.len), 1, C{ .dst = dst.data, .src = src.data, .slope = slope }, struct {
        fn body(c: C, first: usize, end: usize) void {
            for (first..end) |p| {
                const from = p * span;
                const to = @min(from + span, c.dst.len);
                var i = from;
                while (i + width <= to) : (i += width) c.dst[i..][0..width].* = leakyV(c.src[i..][0..width].*, c.slope);
                while (i < to) : (i += 1) c.dst[i] = if (c.src[i] < 0) c.src[i] * c.slope else c.src[i];
            }
        }
    }.body);
}

/// dst += src.
pub fn add(dst: Matrix, src: Matrix) void {
    const C = struct { dst: []f32, src: []const f32 };
    split(.add, pieces(dst.data.len), 1, C{ .dst = dst.data, .src = src.data }, struct {
        fn body(c: C, first: usize, end: usize) void {
            for (first..end) |p| {
                const from = p * span;
                const to = @min(from + span, c.dst.len);
                var i = from;
                while (i + width <= to) : (i += width) c.dst[i..][0..width].* = @as(V, c.dst[i..][0..width].*) + @as(V, c.src[i..][0..width].*);
                while (i < to) : (i += 1) c.dst[i] += c.src[i];
            }
        }
    }.body);
}

/// How a residual block's output joins the stage sum.
pub const Join = union(enum) {
    /// sum = a + b
    first,
    /// sum += a + b
    middle,
    /// sum = leaky((sum + a + b) * scale, slope): the stage's average,
    /// activated for the next layer.
    last: struct { scale: f32, slope: f32 },
};

/// The stage sum with a residual block's output a + b, as `join` says.
pub fn joinBlock(sum: Matrix, a: Matrix, b: Matrix, join: Join) void {
    const C = struct { sum: []f32, a: []const f32, b: []const f32, join: Join };
    split(.join, pieces(sum.data.len), 1, C{ .sum = sum.data, .a = a.data, .b = b.data, .join = join }, struct {
        fn body(c: C, first: usize, end: usize) void {
            for (first..end) |p| {
                const from = p * span;
                const to = @min(from + span, c.sum.len);
                var i = from;
                while (i + width <= to) : (i += width) {
                    const block = @as(V, c.a[i..][0..width].*) + @as(V, c.b[i..][0..width].*);
                    const out = c.sum[i..][0..width];
                    out.* = switch (c.join) {
                        .first => block,
                        .middle => @as(V, out.*) + block,
                        .last => |l| leakyV((@as(V, out.*) + block) * @as(V, @splat(l.scale)), l.slope),
                    };
                }
                while (i < to) : (i += 1) {
                    const block = c.a[i] + c.b[i];
                    c.sum[i] = switch (c.join) {
                        .first => block,
                        .middle => c.sum[i] + block,
                        .last => |l| blk: {
                            const v = (c.sum[i] + block) * l.scale;
                            break :blk if (v < 0) v * l.slope else v;
                        },
                    };
                }
            }
        }
    }.body);
}

/// Output rows q * stride + phase of an upsampled matrix from rows q +
/// offset of one phase's convolution.
pub fn interleave(y: Matrix, phase_rows: Matrix, stride: usize, phase: usize, offset: usize) void {
    const C = struct { y: Matrix, p: Matrix, stride: usize, phase: usize, offset: usize };
    const rows = y.rows / stride;
    split(.interleave, rows, 64, C{ .y = y, .p = phase_rows, .stride = stride, .phase = phase, .offset = offset }, struct {
        fn body(c: C, first: usize, end: usize) void {
            for (first..end) |q| @memcpy(c.y.row(q * c.stride + c.phase), c.p.row(q + c.offset));
        }
    }.body);
}

/// WaveNet gates: acts = tanh(gates[:, :C]) * sigmoid(gates[:, C:]).
pub fn gate(acts: Matrix, gates: Matrix) void {
    const C = struct { acts: Matrix, gates: Matrix };
    split(.gate, acts.rows, 16, C{ .acts = acts, .gates = gates }, struct {
        fn body(c: C, first: usize, end: usize) void {
            const n = c.acts.cols;
            for (first..end) |f| {
                const g = c.gates.row(f);
                const out = c.acts.row(f);
                var i: usize = 0;
                while (i + width <= n) : (i += width) {
                    out[i..][0..width].* = tanh(g[i..][0..width].*) * sigmoid(g[n + i ..][0..width].*);
                }
                while (i < n) : (i += 1) out[i] = ops.tanh(g[i]) * ops.sigmoid(g[n + i]);
            }
        }
    }.body);
}

/// GELU (erf form) in place: x * (1 + erf(x / sqrt 2)) / 2.
pub fn gelu(m: Matrix) void {
    split(.gelu, pieces(m.data.len), 1, m.data, struct {
        fn body(data: []f32, first: usize, end: usize) void {
            for (first..end) |p| {
                const from = p * span;
                const to = @min(from + span, data.len);
                var i = from;
                while (i + width <= to) : (i += width) {
                    const x: V = data[i..][0..width].*;
                    data[i..][0..width].* = @as(V, @splat(0.5)) * x * (@as(V, @splat(1)) + erf(x * @as(V, @splat(std.math.sqrt1_2))));
                }
                while (i < to) : (i += 1) {
                    const x: V = @splat(data[i]);
                    data[i] = (@as(V, @splat(0.5)) * x * (@as(V, @splat(1)) + erf(x * @as(V, @splat(std.math.sqrt1_2)))))[0];
                }
            }
        }
    }.body);
}

/// erf within 1.2e-7 (Numerical Recipes' Chebyshev fit of erfc).
fn erf(x: V) V {
    const z = @abs(x);
    const t = @as(V, @splat(1)) / (@as(V, @splat(1)) + @as(V, @splat(0.5)) * z);
    const coefficients = [_]f32{ 0.17087277, -0.82215223, 1.48851587, -1.13520398, 0.27886807, -0.18628806, 0.09678418, 0.37409196, 1.00002368 };
    var poly: V = @splat(coefficients[0]);
    inline for (coefficients[1..]) |c| poly = poly * t + @as(V, @splat(c));
    const tail = t * exp(-z * z - @as(V, @splat(1.26551223)) + t * poly);
    return @select(f32, x >= @as(V, @splat(0)), @as(V, @splat(1)) - tail, tail - @as(V, @splat(1)));
}

/// Layer norm over each row's channels, in place.
pub fn layerNorm(x: Matrix, gamma: []const f32, beta: []const f32, epsilon: f32) void {
    const C = struct { x: Matrix, gamma: []const f32, beta: []const f32, epsilon: f32 };
    split(.norm, x.rows, 8, C{ .x = x, .gamma = gamma, .beta = beta, .epsilon = epsilon }, struct {
        fn body(c: C, first: usize, end: usize) void {
            @setFloatMode(.optimized);
            const n = c.x.cols;
            const count: f32 = @floatFromInt(n);
            for (first..end) |t| {
                const row = c.x.row(t);
                var acc: V = @splat(0);
                var i: usize = 0;
                while (i + width <= n) : (i += width) acc += @as(V, row[i..][0..width].*);
                var sum = @reduce(.Add, acc);
                while (i < n) : (i += 1) sum += row[i];
                const mean = sum / count;
                acc = @splat(0);
                i = 0;
                while (i + width <= n) : (i += width) {
                    const d = @as(V, row[i..][0..width].*) - @as(V, @splat(mean));
                    acc += d * d;
                }
                var squares = @reduce(.Add, acc);
                while (i < n) : (i += 1) squares += (row[i] - mean) * (row[i] - mean);
                const inverse = 1 / @sqrt(squares / count + c.epsilon);
                for (row, c.gamma, c.beta) |*v, g, b| v.* = (v.* - mean) * inverse * g + b;
            }
        }
    }.body);
}

/// e^x within a few ulp for x in [-87, 88] (the Cephes expf polynomial);
/// the bounds clamp.
pub fn exp(x: V) V {
    const clamped = @min(@max(x, @as(V, @splat(-87.0))), @as(V, @splat(88.0)));
    const n = @round(clamped * @as(V, @splat(std.math.log2e)));
    var r = clamped - n * @as(V, @splat(0.693359375));
    r -= n * @as(V, @splat(-2.12194440e-4));
    var p: V = @splat(1.9875691500e-4);
    p = p * r + @as(V, @splat(1.3981999507e-3));
    p = p * r + @as(V, @splat(8.3334519073e-3));
    p = p * r + @as(V, @splat(4.1665795894e-2));
    p = p * r + @as(V, @splat(1.6666665459e-1));
    p = p * r + @as(V, @splat(5.0000001201e-1));
    const y = p * r * r + r + @as(V, @splat(1));
    const exponent: @Vector(width, i32) = @intFromFloat(n);
    const scale: V = @bitCast((exponent + @as(@Vector(width, i32), @splat(127))) << @splat(23));
    return y * scale;
}

pub fn sigmoid(x: V) V {
    const one: V = @splat(1);
    return one / (one + exp(-x));
}

pub fn tanh(x: V) V {
    return @as(V, @splat(2)) * sigmoid(x * @as(V, @splat(2))) - @as(V, @splat(1));
}

fn dot(a: []const f32, b: []const f32) f32 {
    @setFloatMode(.optimized);
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + width <= a.len) : (i += width) acc = madd.mulAdd(V, a[i..][0..width].*, b[i..][0..width].*, acc);
    var sum = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// Rows of one attention: each query row of each head is a work item.
pub const max_rows = 512;

/// Multi-head self-attention over q, k, v (one row per position) with
/// relative key and value embeddings for offsets within `window`, shared
/// by the heads: out = softmax(q k^T / sqrt(depth) + rel) (v + rel_v).
/// `kt` (heads * depth * rows rounded up to `width`) holds k transposed per
/// head, so that a query's scores come out `width` keys at a time.
pub fn attention(out: Matrix, q: Matrix, k: Matrix, v: Matrix, rel_k: []const f32, rel_v: []const f32, depth: usize, window: usize, kt: []f32) void {
    switch (depth / width) {
        inline 1...16 => |n| if (depth == n * width) return attend(n * width, out, q, k, v, rel_k, rel_v, window, kt),
        else => {},
    }
    unreachable; // model.attention checks the depth
}

/// Whether `attention` takes heads of `depth`.
pub fn attends(depth: usize) bool {
    return depth % width == 0 and depth >= width and depth <= 16 * width;
}

fn attend(comptime depth: usize, out: Matrix, q: Matrix, k: Matrix, v: Matrix, rel_k: []const f32, rel_v: []const f32, window: usize, kt: []f32) void {
    const C = struct {
        out: Matrix,
        q: Matrix,
        k: Matrix,
        v: Matrix,
        rel_k: []const f32,
        rel_v: []const f32,
        window: usize,
        kt: []f32,
        padded: usize,
    };
    const rows = q.rows;
    const padded = (rows + width - 1) / width * width;
    const heads = q.cols / depth;
    const context: C = .{ .out = out, .q = q, .k = k, .v = v, .rel_k = rel_k, .rel_v = rel_v, .window = window, .kt = kt[0 .. heads * depth * padded], .padded = padded };
    // kt[head][d][key], zero past the last key.
    split(.attention, heads * depth, 8, context, struct {
        fn body(c: C, first: usize, end: usize) void {
            for (first..end) |line| {
                const dst = c.kt[line * c.padded ..][0..c.padded];
                const column = line / depth * depth + line % depth;
                for (dst[0..c.k.rows], 0..) |*e, j| e.* = c.k.data[j * c.k.cols + column];
                @memset(dst[c.k.rows..], 0);
            }
        }
    }.body);
    split(.attention, rows * heads, 2, context, struct {
        fn body(c: C, first: usize, end: usize) void {
            @setFloatMode(.optimized);
            var scores: [max_rows]f32 align(32) = undefined;
            const n = c.q.rows;
            const scale = 1.0 / @sqrt(@as(f32, depth));
            const vectors = depth / width;
            for (first..end) |item| {
                const i = item % n;
                const offset = (item / n) * depth;
                const query = c.q.row(i)[offset..][0..depth];
                const keys = c.kt[(item / n) * depth * c.padded ..];
                // Scores, eight blocks of `width` keys at a time.
                var block: usize = 0;
                while (block < c.padded) : (block += 8 * width) {
                    const count = @min(8, (c.padded - block) / width);
                    var acc: [8]V = @splat(@splat(0));
                    if (count == 8) {
                        for (0..depth) |d| {
                            const b: V = @splat(query[d]);
                            const line = keys[d * c.padded + block ..];
                            inline for (&acc, 0..) |*a, u| a.* = madd.mulAdd(V, b, line[u * width ..][0..width].*, a.*);
                        }
                    } else {
                        for (0..depth) |d| {
                            const b: V = @splat(query[d]);
                            const line = keys[d * c.padded + block ..];
                            for (acc[0..count], 0..) |*a, u| a.* = madd.mulAdd(V, b, line[u * width ..][0..width].*, a.*);
                        }
                    }
                    for (acc[0..count], 0..) |a, u| scores[block + u * width ..][0..width].* = a;
                }
                // Keys j with |j - i| <= window also see their relative embedding.
                const near_first = i -| c.window;
                const near_end = @min(i + c.window + 1, n);
                for (near_first..near_end) |j| scores[j] += dot(query, c.rel_k[(j + c.window - i) * depth ..][0..depth]);
                var top: f32 = -std.math.inf(f32);
                for (scores[0..n]) |*score| {
                    score.* *= scale;
                    top = @max(top, score.*);
                }
                var sum: f32 = 0;
                var j: usize = 0;
                while (j + width <= n) : (j += width) {
                    const e = exp(@as(V, scores[j..][0..width].*) - @as(V, @splat(top)));
                    scores[j..][0..width].* = e;
                    sum += @reduce(.Add, e);
                }
                while (j < n) : (j += 1) {
                    scores[j] = @exp(scores[j] - top);
                    sum += scores[j];
                }
                // Values, the head's row held in registers.
                var acc: [vectors]V = @splat(@splat(0));
                for (scores[0..n], 0..) |score, key| {
                    const p: V = @splat(score);
                    const value = c.v.row(key)[offset..];
                    inline for (&acc, 0..) |*a, u| a.* = madd.mulAdd(V, p, value[u * width ..][0..width].*, a.*);
                }
                for (near_first..near_end) |key| {
                    const p: V = @splat(scores[key]);
                    const value = c.rel_v[(key + c.window - i) * depth ..];
                    inline for (&acc, 0..) |*a, u| a.* = madd.mulAdd(V, p, value[u * width ..][0..width].*, a.*);
                }
                const inverse: V = @splat(1 / sum);
                const result = c.out.row(i)[offset..][0..depth];
                inline for (acc, 0..) |a, u| result[u * width ..][0..width].* = a * inverse;
            }
        }
    }.body);
}

// --- Row passes for the encoder, the prior and the flow -----------------------

/// Run `body(context, row)` for rows [0, n) on every core.
fn eachRow(kind: Kind, n: usize, context: anytype, comptime body: fn (@TypeOf(context), usize) void) void {
    const Context = @TypeOf(context);
    split(kind, n, 16, context, struct {
        fn run(c: Context, first: usize, end: usize) void {
            for (first..end) |r| body(c, r);
        }
    }.run);
}

/// m = max(m, 0).
pub fn relu(m: Matrix) void {
    split(.rows, pieces(m.data.len), 1, m.data, struct {
        fn body(data: []f32, first: usize, end: usize) void {
            const to = @min(end * span, data.len);
            var i = first * span;
            while (i + width <= to) : (i += width) data[i..][0..width].* = @max(@as(V, data[i..][0..width].*), @as(V, @splat(0)));
            while (i < to) : (i += 1) data[i] = @max(data[i], 0);
        }
    }.body);
}

/// dst[r][dst_first ..][0..cols] += scale * src[r][src_first ..][0..cols].
pub fn addColumns(dst: Matrix, dst_first: usize, src: Matrix, src_first: usize, cols: usize, scale: f32) void {
    const C = struct { dst: Matrix, dst_first: usize, src: Matrix, src_first: usize, cols: usize, scale: f32 };
    eachRow(.rows, dst.rows, C{ .dst = dst, .dst_first = dst_first, .src = src, .src_first = src_first, .cols = cols, .scale = scale }, struct {
        fn body(c: C, r: usize) void {
            @setFloatMode(.optimized);
            const d = c.dst.row(r)[c.dst_first..][0..c.cols];
            const s = c.src.row(r)[c.src_first..][0..c.cols];
            const k: V = @splat(c.scale);
            var i: usize = 0;
            while (i + width <= c.cols) : (i += width) d[i..][0..width].* = madd.mulAdd(V, k, s[i..][0..width].*, d[i..][0..width].*);
            while (i < c.cols) : (i += 1) d[i] += c.scale * s[i];
        }
    }.body);
}

/// dst[r] = src[r][first ..][0..dst.cols].
pub fn copyColumns(dst: Matrix, src: Matrix, first: usize) void {
    const C = struct { dst: Matrix, src: Matrix, first: usize };
    eachRow(.rows, dst.rows, C{ .dst = dst, .src = src, .first = first }, struct {
        fn body(c: C, r: usize) void {
            @memcpy(c.dst.row(r), c.src.row(r)[c.first..][0..c.dst.cols]);
        }
    }.body);
}

/// Reverse the channels of every row.
pub fn reverseRows(m: Matrix) void {
    eachRow(.rows, m.rows, m, struct {
        fn body(x: Matrix, r: usize) void {
            std.mem.reverse(f32, x.row(r));
        }
    }.body);
}

/// The prior's frames: z[f] = mean + n * exp(log_deviation) * scale with
/// the statistics of ID `ids[f]` (means, then log deviations, in `stats`)
/// and n standard normal, drawn from (seed, f, channel) so that any core
/// can draw any frame and the result stays the same.
pub fn sample(z: Matrix, stats: Matrix, ids: []const u16, scale: f32, seed: u64) void {
    const C = struct { z: Matrix, stats: Matrix, ids: []const u16, scale: f32, seed: u64 };
    eachRow(.prior, z.rows, C{ .z = z, .stats = stats, .ids = ids, .scale = scale, .seed = seed }, struct {
        fn body(c: C, f: usize) void {
            @setFloatMode(.optimized);
            const channels = c.z.cols;
            const row = c.stats.row(c.ids[f]);
            const out = c.z.row(f);
            const U = @Vector(width, u32);
            const lane: U = std.simd.iota(u32, width);
            const key: u32 = @truncate(c.seed ^ (c.seed >> 32));
            var i: usize = 0;
            while (i + width <= channels) : (i += width) {
                const counter = @as(U, @splat(@as(u32, @truncate((f * channels + i) * 2)))) + lane * @as(U, @splat(2));
                const n = normal(counter, key);
                const deviation = exp(@as(V, row[channels + i ..][0..width].*)) * @as(V, @splat(c.scale));
                out[i..][0..width].* = madd.mulAdd(V, n, deviation, row[i..][0..width].*);
            }
            while (i < channels) : (i += 1) {
                const n: [width]f32 = normal(@splat(@as(u32, @truncate((f * channels + i) * 2))), key);
                out[i] = row[i] + n[0] * @exp(row[channels + i]) * c.scale;
            }
        }
    }.body);
}

/// Standard normal values from counters (Box-Muller over two hashed
/// uniforms per lane: counter and counter + 1).
fn normal(counter: @Vector(width, u32), key: u32) V {
    @setFloatMode(.optimized);
    const a = hash(counter, key);
    const b = hash(counter + @as(@Vector(width, u32), @splat(1)), key);
    // Uniforms in (0, 1] and [0, 1) from the top 24 bits.
    const unit: V = @splat(1.0 / 16777216.0);
    const radius = (@as(V, @floatFromInt(a >> @splat(8))) + @as(V, @splat(1))) * unit;
    const turns = @as(V, @floatFromInt(b >> @splat(8))) * unit;
    return @sqrt(@as(V, @splat(-2)) * ln(radius)) * cosTurns(turns);
}

/// A 32-bit integer mix of each lane with `key` (lowbias32).
fn hash(counter: @Vector(width, u32), key: u32) @Vector(width, u32) {
    const U = @Vector(width, u32);
    var x = counter *% @as(U, @splat(0x9e3779b9)) +% @as(U, @splat(key));
    x ^= x >> @splat(16);
    x *%= @as(U, @splat(0x7feb352d));
    x ^= x >> @splat(15);
    x *%= @as(U, @splat(0x846ca68b));
    x ^= x >> @splat(16);
    return x;
}

/// ln(x) for x > 0: the exponent and a series for the mantissa in [1, 2).
fn ln(x: V) V {
    @setFloatMode(.optimized);
    const I = @Vector(width, i32);
    const bits: I = @bitCast(x);
    const exponent: V = @floatFromInt((bits >> @splat(23)) - @as(I, @splat(127)));
    const mantissa: V = @bitCast((bits & @as(I, @splat(0x007fffff))) | @as(I, @splat(0x3f800000)));
    const t = (mantissa - @as(V, @splat(1))) / (mantissa + @as(V, @splat(1)));
    const t2 = t * t;
    var p: V = @splat(1.0 / 9.0);
    p = p * t2 + @as(V, @splat(1.0 / 7.0));
    p = p * t2 + @as(V, @splat(1.0 / 5.0));
    p = p * t2 + @as(V, @splat(1.0 / 3.0));
    p = p * t2 + @as(V, @splat(1));
    return exponent * @as(V, @splat(std.math.ln2)) + @as(V, @splat(2)) * t * p;
}

/// cos(2 pi u): reduced to a quarter turn, then a series.
fn cosTurns(u: V) V {
    @setFloatMode(.optimized);
    const b = @abs(u - @round(u)); // [0, 0.5]
    const flip = b > @as(V, @splat(0.25));
    const c = @select(f32, flip, @as(V, @splat(0.5)) - b, b); // [0, 0.25]
    const x = c * @as(V, @splat(2 * std.math.pi));
    const x2 = x * x;
    var p: V = @splat(1.0 / 3628800.0);
    p = p * x2 - @as(V, @splat(1.0 / 40320.0));
    p = p * x2 + @as(V, @splat(1.0 / 720.0));
    p = p * x2 - @as(V, @splat(1.0 / 24.0));
    p = p * x2 + @as(V, @splat(0.5));
    const cosine = @as(V, @splat(1)) - p * x2;
    return @select(f32, flip, -cosine, cosine);
}

/// The decoder's last convolution, to one channel, and its tanh, for output
/// rows [from, to): out[t] = tanh(sum over taps k and channels i of
/// x[t + k - kernel / 2][i] w[k][i]) with zero padding, for weights laid
/// out [kernel][in] (F16).
pub fn waveform(out: []f32, x: Matrix, weights: []const f16, kernel: usize, from: usize, to: usize) void {
    const C = struct { out: []f32, x: Matrix, weights: []const f16, kernel: usize, from: usize, to: usize };
    split(.output, (to - from + 255) / 256, 1, C{ .out = out, .x = x, .weights = weights, .kernel = kernel, .from = from, .to = to }, struct {
        fn body(c: C, first: usize, end: usize) void {
            @setFloatMode(.optimized);
            var w: [32 * width * 8]f32 = undefined; // up to 8 taps of 256 channels
            const in = c.x.cols;
            if (in % width != 0 or in * c.kernel > w.len) unreachable; // model.decode checks the shape
            for (w[0 .. in * c.kernel], c.weights[0 .. in * c.kernel]) |*dst, h| dst.* = h;
            const half = c.kernel / 2;
            const stop = @min(c.from + end * 256, c.to);
            var t = c.from + first * 256;
            while (t < stop) : (t += width) {
                // Eight rows' sums, then their tanh as one vector.
                var sums: [width]f32 = @splat(0);
                for (&sums, t..) |*sum, row_index| {
                    if (row_index >= stop) break;
                    var acc: [4]V = @splat(@splat(0));
                    const lo = half -| row_index;
                    const hi = @min(c.kernel, c.x.rows + half - row_index);
                    for (lo..hi) |k| {
                        const row = c.x.row(row_index + k - half);
                        const taps = w[k * in ..];
                        var i: usize = 0;
                        while (i + 4 * width <= in) : (i += 4 * width) {
                            inline for (&acc, 0..) |*a, u| a.* = madd.mulAdd(V, row[i + u * width ..][0..width].*, taps[i + u * width ..][0..width].*, a.*);
                        }
                        while (i < in) : (i += width) acc[0] = madd.mulAdd(V, row[i..][0..width].*, taps[i..][0..width].*, acc[0]);
                    }
                    sum.* = @reduce(.Add, (acc[0] + acc[1]) + (acc[2] + acc[3]));
                }
                const y: [width]f32 = tanh(sums);
                const n = @min(width, stop - t);
                @memcpy(c.out[t..][0..n], y[0..n]);
            }
        }
    }.body);
}
