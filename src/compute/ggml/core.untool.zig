// The contiguous F32, two-dimensional subset used by simple-ctx.
const std = @import("std");

pub const Tensor = extern struct {
    data: [*]f32,
    ne: [4]i64,
    a: ?*Tensor = null,
    b: ?*Tensor = null,

    pub fn values(tensor: *const Tensor) []f32 {
        return tensor.data[0..@intCast(ggml_nelements(tensor))];
    }
};

pub const Context = struct {
    arena: std.heap.FixedBufferAllocator,
    owns_buffer: bool = false,

    pub fn init(buffer: []u8) ?*Context {
        var arena = std.heap.FixedBufferAllocator.init(buffer);
        const context = arena.allocator().create(Context) catch return null;
        context.* = .{ .arena = arena };
        return context;
    }
};

pub const Graph = struct {
    nodes: [32]*Tensor = undefined,
    len: usize = 0,
    complete: bool = true,

    fn add(graph: *Graph, tensor: *Tensor) bool {
        const a = tensor.a orelse return true; // Leaf data is already available.
        for (graph.nodes[0..graph.len]) |node| {
            if (node == tensor) return true;
        }
        if (!graph.add(a) or !graph.add(tensor.b.?)) return false;
        if (graph.len == graph.nodes.len) return false;
        graph.nodes[graph.len] = tensor;
        graph.len += 1;
        return true;
    }
};

pub const f32_type = 0;
pub const Status = enum(c_int) { failed = -1, success = 0 };

/// GGML CPU inner product for a row of F16 weights and F32 activations.
pub fn dotF16(weights: []const f16, values: []const f32) f32 {
    @setFloatMode(.optimized);
    const width = 8;
    var sum: @Vector(width, f32) = @splat(0);
    var i: usize = 0;
    while (i + width <= weights.len) : (i += width) {
        const half: @Vector(width, f16) = weights[i..][0..width].*;
        const row: @Vector(width, f32) = values[i..][0..width].*;
        sum = @mulAdd(@Vector(width, f32), @floatCast(half), row, sum);
    }
    var tail = @reduce(.Add, sum);
    for (weights[i..], values[i..]) |w, v| tail += @as(f32, w) * v;
    return tail;
}

/// Contiguous GGML mul_mat layout with F16 rows in the left operand. Four
/// value rows share each converted weight vector, so the weights stream from
/// memory once per four rows (four accumulators fit the 8 x86-32 registers).
pub fn mulMatF16(out: []f32, weights: []const f16, values: []const f32, width: usize) void {
    const outputs = weights.len / width;
    const rows = values.len / width;
    var t: usize = 0;
    while (t + 4 <= rows) : (t += 4) {
        const block = values[t * width ..][0 .. 4 * width];
        for (0..outputs) |c| {
            const sums = dotF16x4(weights[c * width ..][0..width], block, width);
            for (sums, 0..) |sum, r| out[(t + r) * outputs + c] = sum;
        }
    }
    while (t < rows) : (t += 1) {
        const row = values[t * width ..][0..width];
        for (out[t * outputs ..][0..outputs], 0..) |*value, c| {
            value.* = dotF16(weights[c * width ..][0..width], row);
        }
    }
}

fn dotF16x4(weights: []const f16, block: []const f32, width: usize) [4]f32 {
    @setFloatMode(.optimized);
    const lanes = 8;
    const V = @Vector(lanes, f32);
    var s0: V = @splat(0);
    var s1: V = @splat(0);
    var s2: V = @splat(0);
    var s3: V = @splat(0);
    var i: usize = 0;
    while (i + lanes <= width) : (i += lanes) {
        const half: @Vector(lanes, f16) = weights[i..][0..lanes].*;
        const w: V = @floatCast(half);
        s0 = @mulAdd(V, w, block[i..][0..lanes].*, s0);
        s1 = @mulAdd(V, w, block[width + i ..][0..lanes].*, s1);
        s2 = @mulAdd(V, w, block[2 * width + i ..][0..lanes].*, s2);
        s3 = @mulAdd(V, w, block[3 * width + i ..][0..lanes].*, s3);
    }
    var sums: [4]f32 = .{ @reduce(.Add, s0), @reduce(.Add, s1), @reduce(.Add, s2), @reduce(.Add, s3) };
    for (i..width) |k| {
        const w: f32 = weights[k];
        for (&sums, 0..) |*sum, r| sum.* += w * block[r * width + k];
    }
    return sums;
}

pub export fn ggml_type_size(tensor_type: c_int) usize {
    return if (tensor_type == f32_type) @sizeOf(f32) else 0;
}

pub export fn ggml_tensor_overhead() usize {
    return @sizeOf(Tensor) + @alignOf(Tensor) - 1 + @alignOf(f32) - 1;
}

pub export fn ggml_graph_overhead() usize {
    return @sizeOf(Graph) + @alignOf(Graph) - 1;
}

pub export fn ggml_nelements(tensor: *const Tensor) i64 {
    return tensor.ne[0] * tensor.ne[1];
}

pub export fn ggml_nbytes(tensor: *const Tensor) usize {
    return @as(usize, @intCast(ggml_nelements(tensor))) * @sizeOf(f32);
}

pub export fn ggml_new_tensor_2d(ctx: *Context, tensor_type: c_int, ne0: i64, ne1: i64) ?*Tensor {
    if (tensor_type != f32_type or ne0 <= 0 or ne1 <= 0) return null;
    const elements = std.math.mul(i64, ne0, ne1) catch return null;
    const count = std.math.cast(usize, elements) orelse return null;
    if (count > std.math.maxInt(usize) / @sizeOf(f32)) return null;

    const allocator = ctx.arena.allocator();
    const start = ctx.arena.end_index;
    const tensor = allocator.create(Tensor) catch return null;
    const data = allocator.alloc(f32, count) catch {
        ctx.arena.end_index = start;
        return null;
    };
    tensor.* = .{ .data = data.ptr, .ne = .{ ne0, ne1, 1, 1 } };
    return tensor;
}

pub export fn ggml_mul_mat(ctx: *Context, a: *Tensor, b: *Tensor) ?*Tensor {
    if (a.ne[0] != b.ne[0]) return null;
    const result = ggml_new_tensor_2d(ctx, f32_type, a.ne[1], b.ne[1]) orelse return null;
    result.a = a;
    result.b = b;
    return result;
}

pub export fn ggml_new_graph(ctx: *Context) ?*Graph {
    const graph = ctx.arena.allocator().create(Graph) catch return null;
    graph.* = .{};
    return graph;
}

pub export fn ggml_build_forward_expand(graph: *Graph, tensor: *Tensor) void {
    if (graph.complete) graph.complete = graph.add(tensor);
}

pub export fn ggml_graph_node(graph: *Graph, index: c_int) ?*Tensor {
    if (!graph.complete) return null;
    const len: c_int = @intCast(graph.len);
    const position = if (index < 0) len + index else index;
    if (position < 0 or position >= len) return null;
    return graph.nodes[@intCast(position)];
}

pub export fn ggml_graph_compute_with_ctx(_: *Context, graph: *Graph, n_threads: c_int) Status {
    if (!graph.complete or n_threads != 1) return .failed;
    for (graph.nodes[0..graph.len]) |node| {
        const a = node.a.?;
        const b = node.b.?;
        const width: usize = @intCast(a.ne[0]);
        const rows_a: usize = @intCast(a.ne[1]);
        const rows_b: usize = @intCast(b.ne[1]);

        for (0..rows_b) |j| {
            const row_b = b.data[j * width ..][0..width];
            for (0..rows_a) |i| {
                const row_a = a.data[i * width ..][0..width];
                var sum: f64 = 0;
                for (row_a, row_b) |x, y| sum += @as(f64, x * y);
                node.data[j * rows_a + i] = @floatCast(sum);
            }
        }
    }
    return .success;
}
